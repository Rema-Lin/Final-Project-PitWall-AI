"""HINDSIGHT ONLY: what really happened after a decision, next to what the system said at the time.

The prediction is asked again through `ShortTerm.outlook` (decision-time data only); this module then
reads the whole race to check it. Nothing here may be called by decision tools.
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from data_pipeline.classification import announced_laps
from ml.short_term import DRY, PIT_HORIZON, WET, lap_features, rejoin_cases, tyre_stops, undercut_pairs

NOTE = "對照用了賽後資料，不是預測，也不算進盲測成績。"
NAMES = {"SOFT": "軟胎", "MEDIUM": "中性胎", "HARD": "硬胎", "INTERMEDIATE": "半雨胎", "WET": "全雨胎"}


TIE_S = 10.0  # two cars' simulated gap misses their real gap by about 10 s (docs/功能與限制.md), so less than this is no difference
FLAG_NAMES = (("5", "紅旗"), ("4", "安全車"), ("[67]", "VSC"))  # codes in the lap-level track status


def flags_between(features, start_s: float, end_s: float) -> str:
    """Names of what `ml.short_term.neutralised_between` found in the same time window."""
    status = features.loc[features["end_s"].gt(start_s) & features["end_s"].le(end_s), "status"]
    return "、".join(name for code, name in FLAG_NAMES if status.str.contains(code, regex=True).any())


def plan_text(stops) -> str:
    return "、".join(f"第 {s['lap']} 圈換{NAMES.get(s['compound'], s['compound'])}" for s in stops) or "不再進站"


def compare_plans(same: bool, difference: float, blockers: list[str], name: str = "建議") -> tuple[str, str]:
    """Verdict and sentence; `difference` is the named plan minus the real plan in simulated seconds.

    The part before the colon is the short answer shown on screen."""
    gap = abs(difference)
    if same:
        return "same", f"{name}和當年策略相同。"
    if blockers:
        return "not_comparable", "這場不能比：" + "；".join(blockers) + "。"
    if gap < TIE_S:
        return "about_equal", f"{name}和當年差不多：在模擬裡差 {gap:.1f} 秒，不到 {TIE_S:.0f} 秒就分不出高下。"
    if difference < 0:
        return "system_faster", f"{name}比較快：在模擬裡快 {gap:.1f} 秒。只是模擬，不代表真的會贏。"
    return "actual_faster", f"當年比較快：在模擬裡快 {gap:.1f} 秒。只是模擬，不代表一定比較好。"


class BlindReview:
    def __init__(self, short_term, field):
        self.short_term, self.field, self.store = short_term, field, short_term.store

    def review(self, session_id: str, driver: str, as_of_lap: int, include_strategy: bool = False, own_stops: list[dict] | None = None) -> dict:
        started = time.perf_counter()
        said = self.short_term.outlook(session_id, driver, as_of_lap)
        frame = self.store.laps(session_id)
        meta = next(r for r in self.store.list_races() if r["session_id"] == session_id)
        features = lap_features(frame, announced_laps(meta, Path(getattr(self.store, "root", self.short_term.root))))
        stops = tyre_stops(frame)
        stops = stops.loc[stops["stop"]]
        by_driver = {d: g.set_index("lap")["new_compound"].to_dict() for d, g in stops.groupby("driver")}
        last_lap = features.groupby("driver")["lap"].max().to_dict()
        return {"session_id": session_id, "driver": driver, "data_cutoff_lap": as_of_lap, "data_cutoff_time_s": said["data_cutoff_time_s"],
                "mode": "hindsight_review", "blocked": said["blocked"], "model_version": said["model_version"], "note": NOTE,
                "rejoin": self._rejoin(session_id, driver, as_of_lap, said, frame, features, by_driver),
                "rival_stops": self._rivals(said, by_driver, last_lap),
                "undercut": self._undercut(driver, as_of_lap, said, undercut_pairs(frame, features)),
                "strategy": self.strategy(session_id, driver, as_of_lap, own_stops) if include_strategy else None,
                "elapsed_s": round(time.perf_counter() - started, 3)}

    # ------------------------------------------------------------------ the three short questions
    def _rejoin(self, session_id, driver, lap, said, frame, features, by_driver) -> dict:
        later = sorted(x for x in by_driver.get(driver, {}) if x > lap)
        if not later:
            return {"status": "no_stop", "real_stop_lap": None, "text": "當年這圈之後沒有再進站換胎。"}
        real = later[0]
        out = {"real_stop_lap": real, "new_compound": by_driver[driver][real]}
        if out["new_compound"] not in DRY:
            return {**out, "status": "wet_tyre", "text": f"當年第 {real} 圈換上{NAMES.get(out['new_compound'], '雨胎')}，這題只適用乾胎。"}
        # Asked one lap before the real stop, which may be later than the lap on screen.
        asked = said if real == lap + 1 else self._ask(session_id, driver, real - 1)
        prefix = "" if real == lap + 1 else f"當年第 {real} 圈才進站。改在第 {real - 1} 圈問："
        case = next((c for c in rejoin_cases(frame, features) if c["driver"] == driver and c["lap"] == real - 1), None)
        if case is None or asked is None or not asked["rejoin"]["available"]:
            why = (asked or {}).get("rejoin", {}).get("reason_text") or "沒有完整紀錄，無法對照。"
            return {**out, "status": "not_scored", "asked_after_lap": real - 1, "text": (prefix or f"當年第 {real} 圈進站。") + why}
        guess, actual = asked["rejoin"], case["actual_position"]
        error = abs(guess["position"] - actual)
        judged = "猜對" if error == 0 else f"差 {error} 名"
        text = f"{prefix}猜第 {guess['position']} 名，實際第 {actual} 名，{judged}。"
        if case["neutralised"]:
            asked_at = features.loc[features["driver"].eq(driver) & features["lap"].eq(real - 1), "end_s"].iloc[0]
            flags = flags_between(features, asked_at, case["actual_s"])
            text += f"途中出現{' ' if flags.startswith('VSC') else ''}{flags}，不列入成績。"
        return {**out, "status": "scored" if not case["neutralised"] else "neutralised", "asked_after_lap": real - 1, "asked_on_screen": real == lap + 1,
                "predicted": guess["position"], "low": guess["low"], "high": guess["high"], "simple_rule": guess["simple_rule_position"], "actual": actual,
                "error": error, "correct": error == 0, "within_range": guess["low"] <= actual <= guess["high"], "text": text}

    def _ask(self, session_id, driver, lap):
        try:
            return self.short_term.outlook(session_id, driver, lap)
        except ValueError:
            return None

    def _rivals(self, said, by_driver, last_lap) -> dict:
        checked = []
        for car in said["rival_stops"].get("cars", []):
            if car["status"] != "ok":
                continue
            start, end = car["after_lap"], car["after_lap"] + PIT_HORIZON
            real = next((x for x in sorted(by_driver.get(car["driver"], {})) if start < x <= end), None)
            row = {"driver": car["driver"], "probability": car["probability"], "stop_lap": real, "stopped": real is not None, "correct": None}
            if real is None and last_lap.get(car["driver"], 0) < end:
                row.update(stopped=None, text=f"{car['driver']}：{PIT_HORIZON} 圈內退賽，不計。")
            else:
                row["correct"] = (car["probability"] >= .5) == row["stopped"]
                happened = f"第 {real} 圈進站" if real else f" {PIT_HORIZON} 圈內沒進站"
                row["text"] = f"{car['driver']}：說 {car['probability']:.0%}，實際{happened}。"
            checked.append(row)
        judged = [r for r in checked if r["correct"] is not None]
        find = lambda side: next((r for r in checked if said["rival_stops"].get(side) and r["driver"] == said["rival_stops"][side]["driver"]), None)
        return {"status": "scored" if judged else "not_asked", "ahead": find("ahead"), "behind": find("behind"), "cars": checked,
                "asked": len(judged), "right": sum(r["correct"] for r in judged), "stopped": sum(bool(r["stopped"]) for r in judged),
                "text": f"全場 {len(judged)} 台：猜對 {sum(r['correct'] for r in judged)} 台（以 50% 為界），實際 {sum(bool(r['stopped']) for r in judged)} 台進站。" if judged else said["rival_stops"]["reason_text"]}

    def _undercut(self, driver, lap, said, pairs) -> dict:
        out = {}
        for side in ("attack", "threat"):
            duel = said["undercut"].get(side)
            if not duel:
                out[side] = None
                continue
            first, second = (driver, duel["driver"]) if side == "attack" else (duel["driver"], driver)
            laps = (lap,) if side == "attack" else (lap - 1, lap)
            found = pairs.loc[pairs["attacker"].eq(first) & pairs["rival"].eq(second) & pairs["lap"].isin(laps)]
            row = {"driver": duel["driver"], "success_rate": duel["success_rate"], "won": None}
            if found.empty:
                row.update(status="not_tried", text=f"當年 {first} 沒有在下一圈先進站，沒有結果可比。")
            else:
                pair = found.iloc[0]
                if not pair["scored"]:
                    row.update(status="not_scored", text=f"{first} 第 {int(pair['lap']) + 1} 圈先進站，" + ("但途中有安全車、VSC、紅旗或再次進站，不計。" if pair["answered"] else f"但 {second} 6 圈內沒進站，不計。"))
                else:
                    row.update(status="scored", won=bool(pair["won"]), text=f"{first} 第 {int(pair['lap']) + 1} 圈先進站，{'成功超前' if pair['won'] else '沒有超過'} {second}。")
            out[side] = row
        return out

    # ------------------------------------------------------------------ whole-race plan against the real one
    def _expected(self, session_id, driver, lap, stops) -> dict | None:
        """The same plan run with decision-time data only, or None when the simulator could not answer at the time."""
        field = self.field
        try:
            state = field.engine._state(session_id, driver, lap)
            key = tuple((s["lap"], s["compound"]) for s in field.engine._validate_stops(state, stops))
            ctx = field._context(session_id, lap, "model_best", None, "xgboost", anchor_driver=driver)
        except ValueError:
            return None
        race = field._race(ctx, {**ctx.policy_plans, driver: key}, keep=frozenset([driver]), detail=False)
        return {"position": race["finish"].index(driver) + 1, "simulated_s": round(race["crossings"][driver][-1] - ctx.cars[driver].t0, 3)}

    def strategy(self, session_id: str, driver: str, as_of_lap: int, own_stops: list[dict] | None = None) -> dict:
        """The plan suggested at the decision (and one picked by the user), replayed in the real race
        conditions, next to the plan really used."""
        field, out = self.field, {"available": False, "verdict": "not_comparable", "reasons": [], "note": NOTE}
        if own_stops is not None:  # an illegal plan is an error, never silently left out
            own_stops = field.engine._validate_stops(field.engine._state(session_id, driver, as_of_lap), own_stops)
        try:
            hindsight = field.optimize_time(session_id, driver, as_of_lap, "actual", detail=False)
        except ValueError as exc:
            return {**out, "text": "這一圈不能重跑整場，沒有得比。", "error": str(exc)}
        try:
            suggested, basis = field.optimize_time(session_id, driver, as_of_lap, "model_best", detail=False)["recommended"]["stops"], "decision_time"
        except ValueError as exc:
            suggested, basis = hindsight["recommended"]["stops"], "hindsight"
            out["decision_time_error"] = str(exc)
        actual = hindsight["references"]["actual"]
        ctx = field._context(session_id, as_of_lap, "actual", None, "xgboost", anchor_driver=driver)

        def replay(stops, detail=False):
            key = tuple((s["lap"], s["compound"]) for s in stops)
            race = field._race(ctx, {**ctx.policy_plans, driver: key}, keep=frozenset([driver]), detail=detail)
            laps = [round(end - ctx.cars[driver].t0, 3) for end in race["crossings"][driver]]
            return laps[-1], race["finish"].index(driver) + 1, laps

        system_s, system_position, _ = replay(suggested)
        actual_s, real_s = actual["race_time_from_cutoff_s"], actual["real_race_time_from_cutoff_s"]
        difference = round(system_s - actual_s, 3)
        error = None if real_s is None else round(actual_s - real_s, 3)
        frame = self.store.laps(session_id)
        later = frame.loc[frame["lap"].gt(as_of_lap)]
        reasons, same = [], suggested == actual["stops"]
        if actual["real_retired_after_lap"] is not None:
            reasons.append(f"這台車當年第 {actual['real_retired_after_lap']} 圈後退賽")
        if later["compound"].isin(WET).any():
            reasons.append("後來下雨換過雨胎")
        if later["track_status"].astype(str).str.contains("5", regex=False).any():
            reasons.append("後來出現紅旗")
        own = None
        if own_stops is not None:
            own_s, own_position, _ = replay(own_stops)
            own_verdict, own_text = compare_plans(own_stops == actual["stops"], own_s - actual_s, reasons, "你的")
            own = {"stops": own_stops, "text": plan_text(own_stops), "simulated_s": own_s, "position": own_position, "difference_s": round(own_s - actual_s, 3),
                   "verdict": own_verdict, "conclusion": own_text, "expected": self._expected(session_id, driver, as_of_lap, own_stops)}
        if basis == "hindsight" and not same:
            reasons.append("當下算不出整場建議，這裡的建議是看過結果才排的")
        # The simulation error of the whole race is reported but does not decide: both plans are the same car
        # in the same race, so most of that error is in both times and cancels in the difference.
        verdict, text = compare_plans(same, difference, reasons)
        return {**out, "available": True, "verdict": verdict, "reasons": reasons, "text": text, "basis": basis,
                "system": {"stops": suggested, "text": plan_text(suggested), "simulated_s": system_s, "position": system_position,
                           "expected": self._expected(session_id, driver, as_of_lap, suggested) if basis == "decision_time" else None},
                "actual": {"stops": actual["stops"], "text": plan_text(actual["stops"]), "simulated_s": actual_s, "real_s": real_s, "position": actual["position"],
                           # Seconds since the decision at the end of each lap: next to the real laps this is the simulator's own error.
                           "simulated_by_lap_s": replay(actual["stops"], detail=True)[2],
                           "expected": self._expected(session_id, driver, as_of_lap, actual["stops"]),
                           "real_position": None if actual["real_retired_after_lap"] is not None else ctx.future["classification"].index(driver) + 1,
                           "retired_after_lap": actual["real_retired_after_lap"]},
                "own": own, "difference_s": difference, "simulation_error_s": error}
