"""Three short-horizon answers for one decision: rejoin position, rival stops, undercut.

Decision-time only. Every number comes from `snapshot_frame`: laps already completed on the selected
car's clock. What really happened afterwards lives in `simulator.blind_review`, never here.
Fitted values come from 2022-2024 (ml/short_term.py). Blind scores: scripts/blind_backtest.py.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from threading import RLock

import numpy as np
import pandas as pd

from data_pipeline.classification import announced_laps
from data_pipeline.decision import DecisionContext, current_flag, snapshot_frame
from data_pipeline.strategy_scope import event_rule
from ml.short_term import (ARTIFACT, DRY, MIN_LAP, NEUTRALISED, PIT_HORIZON, TRAFFIC_GAP_S, UNDERCUT_MAX_GAP_S,
                           UNDERCUT_RESPONSE_LAPS, WET, askable, field_at, fixed_loss_position, lap_features, pit_loss)

ROOT = Path(__file__).resolve().parents[1]
REASONS = {
    "early": f"前 {MIN_LAP - 1} 圈車距還沒拉開，不估。",
    "wet": "下雨或場上有人用雨胎：這三題只適用乾地。",
    "neutralised": "安全車、VSC 或紅旗期間車距會重排，不估。",
    "in_pit": "這一圈正在進站，出站後再看。",
    "unknown_tyre": "缺少輪胎資料，不估。",
    "no_pace": "還沒有可用的圈速，不估。",
    "too_late": "剩餘圈數太少，不估。",
    "no_car_in_range": f"前後 {UNDERCUT_MAX_GAP_S:g} 秒內沒有車。",
}


# The four functions below are shared with the blind test, so a score always describes this code.
def blocked(me: pd.Series, rivals: pd.DataFrame, flag_kind: str) -> str | None:
    """Why no short-term question can be asked now, or None. Uses only what is visible now."""
    if int(me["lap"]) < MIN_LAP:
        return "early"
    if bool(me["raining"]) or me["compound"] in WET or rivals["compound"].isin(WET).any():
        return "wet"
    if flag_kind in {"SC", "VSC", "RED"} or any(code in str(me["status"]) for code in NEUTRALISED.strip("[]")):
        return "neutralised"
    if bool(me["pit_in"]):
        return "in_pit"
    if me["compound"] not in DRY or not np.isfinite(me["tyre_age"]):
        return "unknown_tyre"
    return None if np.isfinite(me["pace_s"]) else "no_pace"


def rejoin_answer(model, me: pd.Series, rivals: pd.DataFrame, loss_s: float, max_tyre_age: int | None = None) -> dict:
    """Stop at the end of the next lap: the position when the out-lap is complete."""
    if int(me["laps_left"]) < 2:
        return {"available": False, "reason": "too_late"}
    guess = model.rejoin(me, rivals, loss_s, max_tyre_age)
    now = 1 + int(rivals["lap"].ge(int(me["lap"])).sum())
    chances = [{"position": i + 1, "probability": round(float(p), 4)} for i, p in enumerate(guess["probabilities"]) if p >= .02]
    rounded = lambda x: None if x is None else round(float(x), 2)
    return {"available": True, "pit_lap": int(me["lap"]) + 1, "position_known_after_lap": int(me["lap"]) + 2,
            "position_now": now, "position": guess["position"], "low": guess["low"], "high": guess["high"],
            "places_lost": guess["position"] - now, "chances": chances,
            "car_ahead": guess["car_ahead"], "gap_ahead_s": rounded(guess["gap_ahead_s"]),
            "car_behind": guess["car_behind"], "gap_behind_s": rounded(guess["gap_behind_s"]),
            "traffic_probability": round(guess["traffic_probability"], 4), "pit_loss_s": round(float(loss_s), 2),
            "simple_rule_position": fixed_loss_position(me, rivals)}


def stop_answer(model, cars: pd.DataFrame, max_tyre_age: int | None = None) -> list[dict]:
    """For each car's latest visible lap: the chance of a tyre change on its next five laps."""
    if not len(cars):
        return []
    chance, rule = model.stop_probability(cars, PIT_HORIZON, max_tyre_age), model.tyre_age_rule(cars)
    usable = askable(cars) & cars["laps_left"].gt(PIT_HORIZON)
    rows = []
    for i, car in enumerate(cars.itertuples(index=False)):
        row = {"driver": car.driver, "after_lap": int(car.lap), "compound": car.compound,
               "tyre_age": int(car.tyre_age) if np.isfinite(car.tyre_age) else None, "stops_done": int(car.stops_done), "probability": None}
        if car.pit_in:
            row["status"] = "in_pit"
        elif int(car.laps_left) <= PIT_HORIZON:
            row["status"] = "too_late"
        elif not usable.iloc[i] or not np.isfinite(chance[i]):
            row["status"] = "unknown_tyre" if car.compound not in DRY else "not_asked"
        else:
            row.update(status="ok", probability=round(float(chance[i]), 4), simple_rule_probability=round(float(rule[i]), 4))
        rows.append(row)
    return rows


def neighbours(me: pd.Series, rivals: pd.DataFrame) -> tuple[pd.Series | None, float | None, pd.Series | None, float | None]:
    """The car directly ahead (observed gap) and directly behind (gap projected from its last crossing)."""
    ahead = rivals.loc[rivals["lap"].ge(int(me["lap"]))]
    behind = rivals.loc[rivals["lap"].lt(int(me["lap"])) & ~rivals["pit_in"]]
    front = back = front_gap = back_gap = None
    if len(ahead):
        front = ahead.loc[ahead["end_s"].idxmax()]
        front_gap = float(me["end_s"] - front["end_s"])
    if len(behind):
        due = behind["end_s"] + (int(me["lap"]) - behind["lap"]) * behind["pace_s"]
        back = behind.loc[due.idxmin()]
        back_gap = float(max(due.min() - me["end_s"], .05))
    return front, front_gap, back, back_gap


def undercut_answer(model, me: pd.Series, front, front_gap, back, back_gap) -> dict:
    """Historical success of stopping first at this gap, for us on the car ahead and for the car behind on us."""
    out = {"available": False, "reason": "no_car_in_range", "attack": None, "threat": None}
    if int(me["laps_left"]) < 4:
        return {**out, "reason": "too_late"}
    for side, car, gap in (("attack", front, front_gap), ("threat", back, back_gap)):
        band = None if car is None or car["compound"] not in DRY or bool(car["pit_in"]) else model.undercut(gap)
        if band:
            out[side] = {"driver": str(car["driver"]), "gap_s": round(gap, 2), "success_rate": band["rate"], "cases": band["cases"],
                         "successes": band["successes"], "band_low_s": band["low_s"], "band_high_s": band["high_s"],
                         "gap_basis": "observed" if side == "attack" else "projected_from_last_crossing"}
    if out["attack"] or out["threat"]:
        out.update(available=True, reason=None, answer_within_laps=UNDERCUT_RESPONSE_LAPS)
    return out


class ShortTerm:
    """Loads the fitted tables once and answers one decision at a time."""

    def __init__(self, store, root: Path | str | None = None):
        self.store, self.root = store, Path(root) if root else ROOT
        self._lock, self._model = RLock(), None

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                import joblib
                path = self.root / "artifacts" / ARTIFACT
                if not path.exists():
                    raise ValueError("model_unavailable: run python -m ml.short_term")
                self._model = joblib.load(path)
                self._info = json.loads((self.root / "artifacts" / "short_term_metadata.json").read_text(encoding="utf-8"))
                self._rules = json.loads((self.root / "configs" / "rules_dry.json").read_text(encoding="utf-8"))
            return self._model

    @property
    def version(self) -> str:
        return self.model and self._info["version"]

    def loss(self, race: str) -> tuple[float, bool]:
        """Seconds lost by one green-flag stop, and whether this circuit has its own 2022-2024 estimate."""
        self.model
        return pit_loss(self._rules, race), pit_loss({"pit_loss_assumptions_s": {k: -1 for k in self._rules["pit_loss_assumptions_s"]}}, race) < 0

    def outlook(self, session_id: str, driver: str, as_of_lap: int) -> dict:
        started = time.perf_counter()
        meta = next((r for r in self.store.list_races() if r["session_id"] == session_id), None)
        if not meta:
            raise ValueError("unsupported_session: choose a cached race")
        root = Path(getattr(self.store, "root", self.root))
        total = announced_laps(meta, root)
        if isinstance(as_of_lap, bool) or not isinstance(as_of_lap, int) or not 1 <= as_of_lap < total:
            raise ValueError("invalid_cutoff: choose a completed lap before race finish")
        frame = self.store.laps(session_id)
        if not (frame["driver"].eq(driver) & frame["lap"].eq(as_of_lap)).any():
            raise ValueError(f"missing_state: {driver} has no completed lap {as_of_lap}")
        clock, prefix = snapshot_frame(frame, driver, as_of_lap)
        del frame  # everything below sees only the observable prefix
        flag = current_flag(prefix, clock, root, session_id)
        features = lap_features(prefix, total)
        me, rivals = field_at(features, driver, as_of_lap)
        loss_s, fitted_loss = self.loss(meta["race"])
        limit = event_rule(meta).get("max_tyre_age")
        reason = blocked(me, rivals, flag["kind"])
        front, front_gap, back, back_gap = neighbours(me, rivals)
        if reason:
            closed = {"available": False, "reason": reason}
            rejoin, stops, undercut = dict(closed), {**closed, "ahead": None, "behind": None, "cars": []}, {**closed, "attack": None, "threat": None}
        else:
            rejoin = rejoin_answer(self.model, me, rivals, loss_s, limit)
            rows = stop_answer(self.model, rivals.sort_values(["lap", "end_s"], ascending=[False, True]), limit)
            by_driver = {r["driver"]: r for r in rows}
            pick = lambda car: None if car is None else by_driver.get(str(car["driver"]))
            late = int(me["laps_left"]) <= PIT_HORIZON
            stops = {"available": bool(rows) and not late, "reason": "too_late" if late else None, "horizon_laps": PIT_HORIZON,
                     "ahead": pick(front), "behind": pick(back), "cars": rows}
            undercut = undercut_answer(self.model, me, front, front_gap, back, back_gap)
        for part in (rejoin, stops, undercut):
            part["reason_text"] = REASONS.get(part.get("reason"))
        finite = lambda x: round(float(x), 3) if x is not None and math.isfinite(float(x)) else None
        return {
            "session_id": session_id, "driver": driver, "data_cutoff_lap": as_of_lap, "data_cutoff_time_s": clock, "mode": "decision_time",
            "total_laps": total, "laps_left": total - as_of_lap, "current_flag": flag, "blocked": reason,
            "position_now": 1 + int(rivals["lap"].ge(as_of_lap).sum()), "compound": str(me["compound"]),
            "tyre_age": finite(me["tyre_age"]), "recent_pace_s": finite(me["pace_s"]),
            "car_ahead": None if front is None else {"driver": str(front["driver"]), "gap_s": finite(front_gap)},
            "car_behind": None if back is None else {"driver": str(back["driver"]), "gap_s": finite(back_gap), "basis": "projected_from_last_crossing"},
            "rejoin": rejoin, "rival_stops": stops, "undercut": undercut,
            "model_version": self._info["version"], "rules_version": f"{meta['season']}-short-term-{self._rules['version']}",
            "decision_context": DecisionContext(session_id, driver, as_of_lap, clock, model_version=self._info["version"]).to_dict(),
            "pit_loss_source": "this_track_2022_2024" if fitted_loss else "assumed_23_s", "max_tyre_age": limit,
            "assumptions": [
                f"假設在下一圈（第 {as_of_lap + 1} 圈）結束時進站換乾胎，名次算到出站圈跑完為止。",
                f"進站多花 {loss_s:.1f} 秒：" + ("用這條賽道 2022–2024 的綠旗進站估計。" if fitted_loss else "這條賽道沒有 2022–2024 資料，用 23 秒。"),
                "後方車距由它最後一次過線推算；其他車維持最近圈速，並計入它們也可能進站。",
                f"undercut 只統計對手在 {UNDERCUT_RESPONSE_LAPS} 圈內也進站的情況。",
                f"出站後前方 {TRAFFIC_GAP_S:g} 秒內有車，就算會卡車。",
                *([f"這場規定每組胎最多 {limit} 圈，快到上限的車當作一定會進站。"] if limit else []),
            ],
            "elapsed_s": round(time.perf_counter() - started, 3)}
