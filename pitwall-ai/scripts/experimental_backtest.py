"""Hindsight accuracy for the experimental races (wet, red flag, one-off tyre rules, 2026).

Same check as scripts/field_backtest.py, applied to the races that are only "experimental":
every car runs its REAL later pit laps/compounds, retirements and SC/VSC/red-flag laps; only lap
pace comes from the frozen-cutoff model (wet compounds: the recent-pace extrapolation in
ml/weather.py). The simulated finishing order and time to the flag are compared with reality.

Grouped by why a race is experimental; a race can belong to several groups. A cutoff with a red
flag still to come has no comparable time to the flag (the real clock includes the suspension),
so only its finishing order is scored. Baselines: freeze the order at the cutoff, and the same
simulation without traffic. Nothing here is tuned: the field parameters are the ones the app uses.

Run: python -m scripts.experimental_backtest
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from statistics import mean

from data_pipeline.strategy_scope import experimental_groups
from simulator.field import FieldSimulator

ROOT = Path(__file__).resolve().parents[1]
WET = {"INTERMEDIATE", "WET"}
GROUPS = {
    "wet": "雨戰（用過半雨胎／全雨胎）",
    "red_flag": "出現紅旗",
    "special_rule": "特殊輪胎規定（卡達胎齡上限、摩納哥三組胎）",
    "season_2026": "2026 新車規",
}
METRICS = ("mae_positions", "exact_share", "within_one_share", "spearman")


def summary(cases, key):
    rows = [c[key] for c in cases]
    if not rows:
        return {"cases": 0}
    out = {m: round(mean(r[m] for r in rows), 4) for m in METRICS if all(r.get(m) is not None for r in rows)}
    timed = [r["mae_race_time_s"] for c, r in zip(cases, rows) if c["time_comparable"] and r.get("mae_race_time_s") is not None]
    out["mae_race_time_s"] = round(mean(timed), 3) if timed else None
    return out | {"cases": len(rows), "time_cases": len(timed)}


def block(cases):
    return {"races": len({c["session_id"] for c in cases}),
            "simulated": summary(cases, "simulated"), "frozen_order": summary(cases, "frozen_order"),
            "no_traffic": summary(cases, "no_traffic")}


def main():
    started = time.perf_counter()
    simulator = FieldSimulator()
    races = [r for r in simulator.store.list_races() if r.get("strategy_mode") == "experimental"]
    cases, skipped = [], []
    for race in sorted(races, key=lambda r: (r["season"], r["round"])):
        sid, total = race["session_id"], int(race["total_laps"])
        laps = simulator.store.laps(sid)
        red_laps = sorted(int(x) for x in laps.loc[laps["track_status"].astype(str).str.contains("5", regex=False), "lap"].unique())
        for cutoff in range(10, total - 5, 5):
            try:
                base = simulator.backtest(sid, cutoff, traffic=False)
                result = simulator.backtest(sid, cutoff)
            except ValueError as exc:
                skipped.append({"session_id": sid, "as_of_lap": cutoff, "reason": str(exc)})
                continue
            at_cutoff = laps.loc[laps["lap"] == cutoff, "compound"]
            cases.append({"session_id": sid, "season": race["season"], "track": race["track"], "as_of_lap": cutoff,
                          "groups": experimental_groups(race), "wet_at_cutoff": bool(at_cutoff.isin(WET).mean() > .5),
                          "time_comparable": not any(lap > cutoff for lap in red_laps),
                          "simulated": result["simulated"], "frozen_order": base["frozen_order"], "no_traffic": base["simulated"]})
    validated = json.loads((ROOT / "reports" / "field_backtest.json").read_text(encoding="utf-8"))
    by_group = {name: {"label": label, **block([c for c in cases if name in c["groups"]])} for name, label in GROUPS.items()}
    wet = [c for c in cases if "wet" in c["groups"]]
    report = {
        "purpose": "Hindsight accuracy of the multi-car simulator on experimental races; real strategies in, simulated vs real finish out.",
        "races": len(races), "cases": len(cases),
        "all_experimental": block(cases),
        "by_group": by_group,
        "wet_by_cutoff_state": {"on_wet_tyres_at_cutoff": block([c for c in wet if c["wet_at_cutoff"]]),
                                "on_slicks_at_cutoff": block([c for c in wet if not c["wet_at_cutoff"]])},
        "reference_validated_2025": validated["test_2025"],
        "reference_validated_development": validated["development"],
        "cases_detail": cases, "skipped": skipped,
        "limitations": [
            "Real strategies, retirements and neutralisations are hindsight inputs; this measures the field/pace model, not the strategy advice.",
            "Wet pace is the recent observed pace plus fixed assumptions (ml/weather.py); a drying or worsening track is not predicted.",
            "A red flag still to come makes the real time to the flag include the suspension, so those cutoffs score finishing order only.",
            "2026 cars are outside the pace model's training seasons.",
        ],
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    (ROOT / "reports" / "experimental_backtest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("races", "cases", "all_experimental", "by_group", "wet_by_cutoff_state", "reference_validated_2025", "elapsed_s")},
                     ensure_ascii=False, indent=2))
    if skipped:
        print("SKIPPED", json.dumps(skipped, ensure_ascii=False))


if __name__ == "__main__":
    main()
