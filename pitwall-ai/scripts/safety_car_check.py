"""Told that a safety car is out, how well does the field simulator place the cars that really stopped under it?

Hindsight only: the real start lap, the real stop lap and the real tyre are given. The system never
predicts when a safety car comes. The same stops are also simulated without the safety car.

    python -m scripts.safety_car_check       # writes reports/blind/safety_car_check.json and SAFETY_CAR_CHECK.md
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")  # four workers share the machine

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import time

import pandas as pd

from ml.short_term import DRY, FIT_SEASONS, MIN_LAP
from scripts.blind_backtest import OUT, ROOT, WORKERS

LAPS_UNDER_SC = 4  # what the page fills in: laps X to X + 3
_simulator = None


def _start():
    global _simulator
    from agents.service import PitWallService
    _simulator = PitWallService().field


def events() -> list[dict]:
    """Every dry-race safety car with dry-tyre stops on its first two laps."""
    history = ROOT / "data" / "history"
    cars, stops = pd.read_parquet(history / "safety_cars.parquet"), pd.read_parquet(history / "pit_stops.parquet")
    cars = cars.loc[cars["flag"].eq("SC") & ~cars["rain"] & cars["lap"].ge(MIN_LAP)]
    stops = stops.loc[stops["flag"].eq("SC") & stops["compound"].isin(DRY) & stops["position_before"].notna() & stops["position_after"].notna()]
    found = []
    for car in cars.itertuples(index=False):
        mine = stops.loc[stops["session_id"].eq(car.session_id) & stops["lap"].between(car.lap, car.lap + 1)]
        if len(mine):
            found.append({"session_id": car.session_id, "start_lap": int(car.lap), "stops": [
                {"driver": s.driver, "lap": int(s.lap), "compound": s.compound, "before": int(s.position_before), "actual": int(s.position_after)} for s in mine.itertuples(index=False)]})
    return found


def simulate(event: dict) -> dict:
    """Decide one lap before the safety car, on the leader's clock, then read each car's place after its out-lap."""
    sid, start, field = event["session_id"], event["start_lap"], _simulator
    cutoff = start - 1
    try:
        frame = field.store.laps(sid)
        leader = frame.loc[frame["lap"].eq(cutoff)].sort_values("position")["driver"].iloc[0]
        state = field.engine._state(sid, leader, cutoff)
        scenario = field.engine._scenario(state, {"kind": "SC", "start_lap": start, "end_lap": min(start + LAPS_UNDER_SC - 1, int(state["total_laps"]))})
        contexts = {"told": field._context(sid, cutoff, "model_best", scenario, "xgboost", anchor_driver=leader),
                    "not_told": field._context(sid, cutoff, "model_best", None, "xgboost", anchor_driver=leader)}
        rows = []
        for stop in event["stops"]:
            if stop["driver"] not in contexts["told"].cars:
                continue
            place = {}
            for name, context in contexts.items():
                plans = {**context.policy_plans, stop["driver"]: ((stop["lap"], stop["compound"]),)}
                place[name] = int(field._race(context, plans, keep=frozenset([stop["driver"]]))["positions"][stop["driver"]][stop["lap"] + 1 - cutoff])
            rows.append({**stop, **place})
    except ValueError as exc:  # the simulator's own refusals, for example lapped cars
        return {"session_id": sid, "start_lap": start, "refused": str(exc)[:160], "stops": []}
    return {"session_id": sid, "start_lap": start, "refused": None, "stops": rows}


def summary(rows: pd.DataFrame) -> dict:
    off = lambda guess: round(float((guess - rows["actual"]).abs().mean()), 4)
    return {"events": rows.groupby(["session_id", "start_lap"]).ngroups, "stops": len(rows), "told": off(rows["told"]), "not_told": off(rows["not_told"]),
            "always_lose_one": off(rows["before"] + 1), "told_within_one": round(float((rows["told"] - rows["actual"]).abs().le(1).mean()), 4)}


def places_lost() -> dict:
    """What a stop really costs in dry races, by the flag it was made under."""
    stops = pd.read_parquet(ROOT / "data" / "history" / "pit_stops.parquet")
    stops = stops.loc[~stops["rain"] & stops["places_lost"].notna()]
    return {flag: {"stops": len(g), "places": round(float(g["places_lost"].mean()), 3)} for flag, g in stops.groupby("flag")}


def markdown(report: dict) -> str:
    names, lost = {"all": "全部", "2022-2024": "2022–2024", "2025-2026": "2025–2026"}, report["places_lost_dry_races"]
    return "\n".join([
        "# 有 Safety Car 時的準確度", "", "由 `python -m scripts.safety_car_check` 產生。用了賽後資料：Safety Car 從第幾圈開始、哪一圈進站、換什麼胎都是當年真實的。系統不會預測 Safety Car 什麼時候出現。", "",
        "數字是出站名次平均差幾名，越小越好。", "", "| 年 | Safety Car 次數 | 進站次數 | 告訴系統 | 沒告訴系統 | 每次都猜掉 1 名 |", "| --- | ---: | ---: | ---: | ---: | ---: |",
        *[f"| {names[k]} | {r['events']} | {r['stops']} | {r['told']:.2f} | {r['not_told']:.2f} | {r['always_lose_one']:.2f} |" for k, r in report["scores"].items()], "",
        f"另有 {len(report['refused'])} 次 Safety Car 算不出來，多半是有車被套圈。", "",
        f"乾地比賽真實的進站：平常平均掉 {lost['GREEN']['places']:.1f} 名（{lost['GREEN']['stops']:,} 次），Safety Car 時 {lost['SC']['places']:.1f} 名（{lost['SC']['stops']} 次），VSC 時 {lost['VSC']['places']:.1f} 名（{lost['VSC']['stops']} 次）。"
        f"{report['races']} 場中有 {report['races_with_safety_car']} 場出過 Safety Car。", ""])


def main() -> dict:
    started, found = time.perf_counter(), events()
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_start) as pool:
        done = list(pool.map(simulate, found))
    rows = pd.DataFrame([{"session_id": e["session_id"], "season": int(e["session_id"][:4]), "start_lap": e["start_lap"], **s} for e in done for s in e["stops"]])
    fitted, cars = rows["season"].isin(FIT_SEASONS), pd.read_parquet(ROOT / "data" / "history" / "safety_cars.parquet")
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "mode": "hindsight_review", "scores": {"all": summary(rows), "2022-2024": summary(rows.loc[fitted]), "2025-2026": summary(rows.loc[~fitted])},
              "refused": [{k: e[k] for k in ("session_id", "start_lap", "refused")} for e in done if e["refused"]], "places_lost_dry_races": places_lost(),
              "races": len(json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))), "races_with_safety_car": int(cars.loc[cars["flag"].eq("SC"), "session_id"].nunique()),
              "stops": rows.to_dict("records")}
    (OUT / "safety_car_check.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    (OUT / "SAFETY_CAR_CHECK.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))
    print(json.dumps({"elapsed_s": round(time.perf_counter() - started, 1)}))
    return report


if __name__ == "__main__":
    main()
