"""Suggested and hand-picked plans against the real ones, with the model's tyre limits and with the website's.

Three cars per race (finished 1st, 4th and 8th), asked one lap before their first tyre change.
Writes reports/strategy_check/strategy_check.json. No language model, no training.
    python -m scripts.strategy_check [--workers 12]
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache
import json
import os
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "strategy_check" / "strategy_check.json"
PLACES = (1, 4, 8)


@lru_cache(maxsize=1)  # one set per worker process
def simulators():
    from ml.models import PaceModels
    from data_pipeline.store import RaceStore
    from simulator.blind_review import BlindReview
    from simulator.engine import StrategyEngine
    from simulator.field import FieldSimulator
    from simulator.short_term import ShortTerm
    from simulator.site_limits import SiteEngine, SiteFieldEngine
    store, models = RaceStore(), PaceModels()
    short = ShortTerm(store, ROOT)
    return store, {"model": BlindReview(short, FieldSimulator(StrategyEngine(store, models))),
                   "site": BlindReview(short, FieldSimulator(SiteFieldEngine(SiteEngine(store, models))))}


def questions(store, session_id):
    from data_pipeline.classification import load_classification
    from ml.short_term import tyre_stops
    frame = store.laps(session_id)
    stops = tyre_stops(frame)
    first = stops.loc[stops["stop"]].groupby("driver")["lap"].min()
    order = [r["driver"] for r in sorted((load_classification(ROOT, session_id) or {"rows": []})["rows"], key=lambda r: r["position"] or 99)]
    return [(order[p - 1], int(first[order[p - 1]]) - 1) for p in PLACES if len(order) >= p and order[p - 1] in first and first[order[p - 1]] > 1]


def check(session_id):
    store, reviews = simulators()
    frame, rows = store.laps(session_id), []
    for driver, lap in questions(store, session_id):
        start = frame.loc[frame["driver"].eq(driver) & frame["lap"].eq(lap), "position"]
        row = {"session_id": session_id, "driver": driver, "lap": lap, "position_now": int(start.iloc[0]) if start.notna().any() else None}
        later = frame.loc[frame["lap"].gt(lap), "track_status"].astype(str)
        row["neutralised"], row["safety_car"] = bool(later.str.contains("[4567]").any()), bool(later.str.contains("4").any())
        for name, review in reviews.items():
            try:
                s = review.strategy(session_id, driver, lap)
            except ValueError as exc:
                s = {"available": False, "error": str(exc)}
            row[name] = {"available": False, "error": s.get("error")} if not s["available"] else {
                k: s[k] for k in ("available", "verdict", "basis", "reasons", "difference_s", "system", "actual")}
            row[name].get("actual", {}).pop("simulated_by_lap_s", None)
        rows.append(row)
    return rows


def share(part, whole):
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "0/0"


def summary(rows, name):
    from ml.short_term import WET
    done = [(r, r[name]) for r in rows if r[name]["available"]]
    # Like for like with what the team did: a suggestion made at the time, dry tyres only.
    dry = [s for _, s in done if s["basis"] == "decision_time" and s["actual"]["stops"] and not set(WET) & {x["compound"] for x in s["actual"]["stops"] + s["system"]["stops"]}]
    placed = [(r, s["actual"]) for r, s in done if s["actual"]["expected"] and s["actual"]["real_position"] and r["position_now"]]
    first = [s for s in dry if s["system"]["stops"]]
    return {
        "questions": len(rows), "answered": len(done), "verdicts": dict(Counter(s["verdict"] for _, s in done)),
        "like_the_team": {
            "questions": len(dry), "same_number_of_stops": share(sum(len(s["system"]["stops"]) == len(s["actual"]["stops"]) for s in dry), len(dry)),
            "same_first_tyre": share(sum(s["system"]["stops"][0]["compound"] == s["actual"]["stops"][0]["compound"] for s in first), len(dry)),
            "first_stop_laps_apart": round(statistics.mean(abs(s["system"]["stops"][0]["lap"] - s["actual"]["stops"][0]["lap"]) for s in first), 2),
            "suggestions_with_soft": sum(any(x["compound"] == "SOFT" for x in s["system"]["stops"]) for s in dry),
            "real_plans_with_soft": sum(any(x["compound"] == "SOFT" for x in s["actual"]["stops"]) for s in dry)},
        "real_plan_guessed_at_the_time": {
            group: {"questions": len(part), "places_off": round(statistics.mean(abs(a["expected"]["position"] - a["real_position"]) for _, a in part), 3),
                    "position_unchanged_rule": round(statistics.mean(abs(r["position_now"] - a["real_position"]) for r, a in part), 3),
                    "median_seconds_off": round(statistics.median(abs(a["expected"]["simulated_s"] - a["real_s"]) for _, a in part if a["real_s"]), 1)}
            for group, part in (("all", placed), ("no_flags", [x for x in placed if not x[0]["neutralised"]]), ("safety_car", [x for x in placed if x[0]["safety_car"]])) if part}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    from data_pipeline.store import RaceStore
    os.environ["OMP_NUM_THREADS"] = "1"
    sessions = [r["session_id"] for r in RaceStore().list_races()]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for part in pool.map(check, sessions) for row in part]
    report = {"made_at": datetime.now().astimezone().isoformat(timespec="seconds"),
              "site_limits": json.loads((ROOT / "configs/site_tyre_limits.json").read_text(encoding="utf-8")),
              "summary": {name: summary(rows, name) for name in ("model", "site")}, "rows": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
