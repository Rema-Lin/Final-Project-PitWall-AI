"""Read local snapshots with an explicit completed-lap boundary."""
from __future__ import annotations

import json
import copy
from pathlib import Path
from threading import RLock

import numpy as np
import pandas as pd
from data_pipeline.strategy_scope import scope, event_rule
from data_pipeline.classification import distance_reference, load_classification
from data_pipeline.decision import DecisionContext, snapshot_frame, current_flag

ROOT = Path(__file__).resolve().parents[1]


def plain(value):
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


class RaceStore:
    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root is not None else ROOT
        self._frames: dict[str, pd.DataFrame] = {}
        self._catalogue_lock = RLock()
        self._catalogue_signature = None
        self._catalogue = []

    def list_races(self) -> list[dict]:
        path = self.root / "data" / "manifest.json"
        coverage = self.root / "reports/strategy_coverage.json"
        watched = [path, coverage, self.root / "configs/rules_dry.json"]
        signature = tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in watched)
        with self._catalogue_lock:
            if signature != self._catalogue_signature:
                defaults = {r["session_id"]: r["default"] for r in json.loads(coverage.read_text(encoding="utf-8"))["sessions"]} if coverage.exists() else {}
                self._catalogue = [{**r, **scope(r), "decision_default": defaults.get(r["session_id"])} for r in json.loads(path.read_text(encoding="utf-8"))] if path.exists() else []
                self._catalogue_signature = signature
            return copy.deepcopy(self._catalogue)

    def laps(self, session_id: str) -> pd.DataFrame:
        if not any(x["session_id"] == session_id for x in self.list_races()):
            raise ValueError(f"unknown_session: {session_id}")
        if session_id not in self._frames:
            self._frames[session_id] = pd.read_parquet(self.root / "data" / "processed" / f"{session_id}.parquet")
        return self._frames[session_id].copy()

    def history(self, session_id: str) -> dict:
        """DISPLAY ONLY: every car's observed laps and the real classification.

        Uses the complete race, so decision tools must never call it. The UI shows
        it next to simulations as the actual historical positions.
        """
        meta = next((x for x in self.list_races() if x["session_id"] == session_id), None)
        if not meta:
            raise ValueError(f"unknown_session: {session_id}")
        frame = self.laps(session_id).sort_values(["driver", "lap"])
        total = int(meta["total_laps"])
        finish_time = frame.loc[frame["lap"] == total, "lap_end_s"].min()
        fields = ["lap", "lap_time_s", "lap_start_s", "lap_end_s", "compound", "tyre_age", "pit_in", "position", "track_status",
                  "pit_in_time_s", "pit_out_time_s"]
        # Real pit-lane entry/exit times (session clock) from the raw snapshot, when it has them.
        frame["pit_in_time_s"] = frame["pit_out_time_s"] = np.nan
        raw_path = self.root / "data" / "raw" / f"{session_id}_laps.parquet"
        if raw_path.exists():
            raw = pd.read_parquet(raw_path, columns=["Driver", "LapNumber", "PitInTime", "PitOutTime"])
            seconds = lambda s: (s.dt.total_seconds() if pd.api.types.is_timedelta64_dtype(s) else pd.to_numeric(s, errors="coerce"))
            raw = pd.DataFrame({"driver": raw["Driver"].astype(str), "lap": pd.to_numeric(raw["LapNumber"], errors="coerce"),
                                "pit_in_time_s": seconds(raw["PitInTime"]), "pit_out_time_s": seconds(raw["PitOutTime"])}).dropna(subset=["lap"])
            raw["lap"] = raw["lap"].astype(int)
            frame = frame.drop(columns=["pit_in_time_s", "pit_out_time_s"]).merge(
                raw.drop_duplicates(["driver", "lap"]), on=["driver", "lap"], how="left").sort_values(["driver", "lap"])
        drivers = []
        for driver, group in frame.groupby("driver"):
            last = group.iloc[-1]
            laps_completed = int(last["lap"])
            finished = laps_completed >= total or (pd.notna(finish_time) and pd.notna(last["lap_end_s"]) and float(last["lap_end_s"]) >= float(finish_time) - 1.0)
            laps = json.loads(group[fields].to_json(orient="records"))
            for lap in laps:
                if lap["position"] is not None:
                    lap["position"] = int(lap["position"])
            drivers.append({"driver": driver, "team": plain(last["team"]), "laps": laps, "laps_completed": laps_completed,
                            "finished": bool(finished), "last_lap_end_s": plain(last["lap_end_s"]),
                            "pit_stops": int(group["pit_in"].astype(bool).sum())})
        drivers.sort(key=lambda d: (not d["finished"], -d["laps_completed"], d["last_lap_end_s"] if d["last_lap_end_s"] is not None else float("inf")))
        leader_laps = drivers[0]["laps_completed"] if drivers else total
        for index, car in enumerate(drivers, 1):
            car["final_position"] = index
            car["status"] = ("finished" if car["laps_completed"] >= leader_laps else f"+{leader_laps - car['laps_completed']} lap") if car["finished"] else f"retired_after_lap_{car['laps_completed']}"
        official = load_classification(self.root, session_id)
        if official is not None:
            by_driver = {car["driver"]: car for car in drivers}
            drivers = []
            for result in official["rows"]:
                car = by_driver.get(result["driver"], {"driver": result["driver"], "team": result["team"],
                    "laps": [], "laps_completed": 0, "last_lap_end_s": None, "pit_stops": 0})
                if result["laps_completed"] is not None:
                    car["laps_completed"] = result["laps_completed"]
                car.update(final_position=result["position"], display_order=result["official_order"],
                    finished=result["finished"], classified=result["classified"], official_status=result["status"],
                    official_position_text=result["position_text"], points=result["points"], penalty_s=result["penalty_s"],
                    penalties_included_in_result=True)
                # A car disqualified after the flag keeps its finishing time in the official table.
                car["status"] = "DSQ" if result["position_text"] in {"DQ", "DSQ"} else (("finished" if car["laps_completed"] >= total else f"+{total - car['laps_completed']} lap")
                    if car["finished"] else (result["status"] if result["status"] in {"DSQ", "DNS", "DQ"}
                    else f"retired_after_lap_{car['laps_completed']}"))
                drivers.append(car)
        from data_pipeline.race_control import race_control
        # Real per-lap weather (F1 timing weather feed via FastF1, backward-aligned to each lap start):
        # a lap counts as raining when any car on that lap started it with Rainfall = True.
        weather = []
        if "rainfall" in frame:
            for lap, group in frame.groupby("lap"):
                known = group["rainfall"].dropna()
                temps = {k: plain(round(float(group[k].median()), 1)) if k in group and group[k].notna().any() else None
                         for k in ("air_temp_c", "track_temp_c")}
                weather.append({"lap": int(lap), "rainfall": bool(known.astype(bool).any()) if len(known) else None, **temps})
        return {"session_id": session_id, "mode": "historical_display_only", "total_laps": total, "drivers": drivers,
                "weather": weather, "weather_source": "Formula 1 live-timing weather feed (Rainfall / AirTemp / TrackTemp) via FastF1 or its public archive",
                "classification_source": official["source"] if official else "timing_inferred_not_official",
                "classification_verified": official is not None,
                "classification_source_url": official["source_url"] if official else None,
                "classification_source_sha256": official["source_sha256"] if official else None,
                "race_control": race_control(self.root, session_id, self.laps(session_id)),
                "note": "Official final classification where verified; otherwise timing-inferred order. Lap positions are on-track observations and may precede penalties. Display only; never used by decision tools."}

    def state(self, session_id: str, driver: str, as_of_lap: int) -> dict:
        meta = next((x for x in self.list_races() if x["session_id"] == session_id), None)
        if not meta:
            raise ValueError("unsupported_session: choose a cached race")
        distance = distance_reference(session_id, self.root)
        decision_total = distance["decision_total_laps"] or meta["total_laps"]
        if isinstance(as_of_lap, bool) or int(as_of_lap) != as_of_lap or not 1 <= int(as_of_lap) < decision_total:
            raise ValueError("invalid_cutoff: choose a completed lap before race finish")
        frame = self.laps(session_id)
        history = frame.loc[(frame["driver"] == driver) & (frame["lap"] <= as_of_lap)].sort_values("lap")
        exact = history.loc[history["lap"] == as_of_lap]
        if exact.empty:
            raise ValueError(f"missing_state: {driver} has no completed lap {as_of_lap}")
        row = exact.iloc[-1]
        if row["compound"] not in {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}:
            raise ValueError("unsupported_weather: unknown tyre compound")
        if pd.isna(row["tyre_age"]):
            raise ValueError("insufficient_data: current tyre age unavailable")
        # At the END of t, the completed t-th lap is now available for the next-lap pace.
        # Restart/wet-to-dry transitions must acquire a new clean dry pace.
        wet = row["compound"] in {"INTERMEDIATE", "WET"}
        changed = history["compound"].isin({"INTERMEDIATE", "WET"}) != wet
        reset = history.loc[changed | history["track_status"].astype(str).str.contains("5", regex=False), "lap"].max()
        usable = (history["lap"] > (reset if pd.notna(reset) else 0)) & history["lap_time_s"].gt(20) & history["lap_time_s"].lt(300) & ~history["pit_in"].astype(bool) & ~history["pit_out"].astype(bool)
        normal = usable & history["track_status"].astype(str).eq("1")
        recent = history.loc[normal if wet else usable & history["clean"], "lap_time_s"].tail(3)
        pace_kind = "recent_wet_laps" if wet else "recent_clean_laps"
        if recent.empty:
            # Restart/SC-only snapshots: use known timed laps, flag the lower confidence.
            recent = history.loc[usable, "lap_time_s"].tail(3)
            pace_kind = "neutralised_lap_fallback"
        if recent.empty:
            raise ValueError("insufficient_data: no prior clean pace available")
        decision_time, prefix = snapshot_frame(frame, driver, int(as_of_lap))
        flag = current_flag(prefix, decision_time, self.root, session_id)
        static_reasons = [str(reason) for reason in meta.get("unsupported_reasons", [])
                          if not str(reason).startswith(("wet_tyres_used:", "red_flag:"))]
        observed_exception = bool(history["compound"].isin({"INTERMEDIATE", "WET"}).any()
                                  or history["track_status"].astype(str).str.contains("5", regex=False).any())
        decision_mode = "experimental" if static_reasons or observed_exception or int(meta["season"]) >= 2026 else "validated_dry"
        result = {str(k): plain(v) for k, v in row.to_dict().items()}
        result.update({
            "strategy_available": True, "strategy_mode": decision_mode,
            "pace_basis": pace_kind, "wet_reference": wet,
            "reference_compound": row["compound"], "reference_tyre_age": plain(row["tyre_age"]),
            "as_of_lap": int(as_of_lap), "data_cutoff_lap": int(as_of_lap),
            "total_laps": decision_total, "remaining_laps": decision_total - int(as_of_lap),
            "race_progress": int(as_of_lap) / decision_total,
            "scheduled_laps": distance["scheduled_laps"], "distance_verified": distance["distance_verified"],
            "distance_source": distance["distance_source"],
            "data_cutoff_time_s": decision_time, "current_flag": flag,
            "decision_context": DecisionContext(session_id, driver, int(as_of_lap), decision_time).to_dict(),
            "recent_pace_s": float(recent.median()),
            "used_compounds": sorted(history.loc[history["compound"].isin({"SOFT", "MEDIUM", "HARD"}), "compound"].unique().tolist()),
            "used_wet_tyres": bool(history["compound"].isin({"INTERMEDIATE", "WET"}).any()),
            "red_flag_seen": bool(history["track_status"].astype(str).str.contains("5", regex=False).any()),
            "completed_pit_stops": int(history["pit_in"].sum()),
            "source": meta["source"],
            "quality": {"observed_laps": len(history), "clean_laps": int(history["clean"].sum()),
                        "current_lap_clean": bool(row["clean"]),
                        "recent_pace_observations": len(recent),
                        "weather_alignment": meta.get("weather_alignment"),
                        "limitations": ["Timing synchronization does not exclude traffic or driving errors.",
                                        "Tyre-set inventory is not available; fresh replacement tyres are assumed."]},
        })
        # Coverage metadata can describe a whole historical race; do not disclose
        # its future rain/red flags as if known at this decision.
        result["strategy_note"] = "依決策時刻已完成的觀測試算；未來天氣與圈速情境須另行指定。"
        if decision_mode == "experimental":
            assumptions = ["實驗試算：目前條件未經乾地模型驗證，假設之後天氣維持決策圈狀況。"]
            if wet:
                assumptions.append("雨胎圈速使用近期實測圈速外推，胎齡影響與未觀測配方差異是明示假設，不是學得的雨胎模型。")
            elif result["used_wet_tyres"]:
                assumptions.append("截至決策圈已觀測到雨胎；目前圈速依決策圈狀況外推，不預測乾濕交叉時機。")
            if result["red_flag_seen"]:
                assumptions.append("截至決策圈已觀測到紅旗；之後的紅旗仍須由使用者指定情境，不引用實際未來旗號。")
            rule = event_rule(result)
            if rule.get("max_tyre_age"):
                assumptions.append(f"依已知賽事規定，每組輪胎最多 {rule['max_tyre_age']} 圈。")
            if rule.get("minimum_sets"):
                assumptions.append(f"依已知賽事規定，至少使用 {rule['minimum_sets']} 組輪胎。")
            if int(meta["season"]) >= 2026:
                assumptions.append("2026 新車規未經模型驗證；缺少賽道資料時採跨賽道胎齡與進站時間假設。")
            result["assumptions"] = assumptions
            result["strategy_note"] = "".join(assumptions) + result["strategy_note"]
        if not distance["distance_verified"]:
            result["quality"]["limitations"].append("Scheduled race distance is unverified; cached observed distance is a legacy assumption, not a verified pre-race fact.")
        return result
