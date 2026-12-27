"""Hindsight backtest of the multi-car simulator.

Every car runs its REAL later pit laps/compounds, retirements and SC/VSC laps;
only lap pace comes from the frozen-cutoff model. The simulated finishing order
is compared with the real classification. This checks the field/traffic model,
not strategy optimality.

Supported dry races only (every 2022-2025 Grand Prix that passes the dry-race rules in
configs/rules_dry.json; see data/manifest.json). The
overtaking threshold is selected on 2022-2024 (development seasons; the pace
model was also fitted on them, so these are in-sample for pace). 2025 is the
held-out season and is reported separately, also per track. Baselines: freeze
the order at the cutoff, and the same simulation without traffic interaction.
Besides finishing order, each car's simulated time to the flag is compared with
the real time (cars that really finished the full distance).

Run: python -m scripts.field_backtest
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from statistics import mean

from simulator.field import FIELD_PATH, FieldSimulator

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (0.0, 0.4, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0)
# Reported metrics use the threshold the app runs (configs/field_sim.json). The grid optimum is
# recorded next to it; the config is changed by hand only when the optimum is clearly better.
DEV, TEST = (2022, 2023, 2024), (2025,)


METRICS = ("mae_positions", "exact_share", "within_one_share", "spearman", "mae_race_time_s")


def summary(rows, key):
    values = [r[key] for r in rows]
    out = {m: round(mean(v[m] for v in values), 4) for m in METRICS if values and all(v.get(m) is not None for v in values)}
    return out | {"cases": len(values)}


def main():
    started = time.perf_counter()
    simulator = FieldSimulator()
    in_use = float(json.loads(FIELD_PATH.read_text(encoding="utf-8"))["overtake_pace_advantage_s"])
    thresholds = tuple(sorted(set(THRESHOLDS) | {in_use}))
    races = [(r["season"], r["session_id"], r["total_laps"], r.get("track", "")) for r in simulator.store.list_races() if r.get("supported")]
    cases, skipped = [], []
    for season, session_id, total_laps, track in sorted(races):
        for cutoff in range(10, total_laps - 5, 5):
            try:
                base = simulator.backtest(session_id, cutoff, traffic=False)
            except ValueError as exc:
                skipped.append({"session_id": session_id, "as_of_lap": cutoff, "reason": str(exc)})
                continue
            case = {"season": season, "session_id": session_id, "track": track, "as_of_lap": cutoff,
                    "frozen_order": base["frozen_order"], "no_traffic": base["simulated"], "by_threshold": {}}
            for threshold in thresholds:
                result = simulator.backtest(session_id, cutoff, params={"overtake_pace_advantage_s": threshold})
                case["by_threshold"][str(threshold)] = result["simulated"]
            cases.append(case)
    dev = [c for c in cases if c["season"] in DEV]
    test = [c for c in cases if c["season"] in TEST]
    grid = {str(t): {"development": summary([{"m": c["by_threshold"][str(t)]} for c in dev], "m"),
                     "test_2025": summary([{"m": c["by_threshold"][str(t)]} for c in test], "m")} for t in thresholds}
    chosen = min(thresholds, key=lambda t: (grid[str(t)]["development"]["mae_positions"], t))
    used = str(in_use)
    report = {
        "version": simulator.params["version"],
        "purpose": "Hindsight check of the multi-car field simulator: real strategies in, simulated vs real finishing order out.",
        "selection": {"parameter": "overtake_pace_advantage_s", "grid": list(thresholds), "chosen": chosen, "in_use": in_use,
                      "chosen_development": grid[str(chosen)]["development"], "in_use_development": grid[used]["development"],
                      "selected_on": "2022-2024 development seasons (pace model also fitted there: in-sample for pace)",
                      "reported_at": "in_use (configs/field_sim.json); the grid optimum is shown for reference"},
        "development": {"simulated": grid[used]["development"], "frozen_order": summary(dev, "frozen_order"), "no_traffic": summary(dev, "no_traffic")},
        "test_2025": {"simulated": grid[used]["test_2025"], "frozen_order": summary(test, "frozen_order"), "no_traffic": summary(test, "no_traffic")},
        "test_2025_by_track": {track: {"simulated": summary([{"m": c["by_threshold"][used]} for c in test if c["track"] == track], "m"),
                                       "frozen_order": summary([c for c in test if c["track"] == track], "frozen_order"),
                                       "no_traffic": summary([c for c in test if c["track"] == track], "no_traffic")}
                               for track in sorted({c["track"] for c in test})},
        "grid": grid,
        "cases": [{"season": c["season"], "track": c["track"], "as_of_lap": c["as_of_lap"], "simulated": c["by_threshold"][used],
                   "frozen_order": c["frozen_order"], "no_traffic": c["no_traffic"]} for c in cases],
        "skipped": skipped,
        "limitations": [
            "Real strategies, retirements and SC/VSC laps are hindsight inputs; this does not test strategy recommendations.",
            f"{len(races)} supported dry races on {len({r[3] for r in races})} circuits (2022-2025, wet/red-flag/special-rule races excluded); 2025 is the only season unseen by the pace model.",
            "Lap pace stays frozen at the cutoff; fresh-tyre and fuel effects are only what the XGBoost model learned.",
            "Penalties and lap-1 incidents are not simulated.",
        ],
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    (ROOT / "reports" / "field_backtest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("selection", "development", "test_2025", "test_2025_by_track", "elapsed_s")}, ensure_ascii=False, indent=2))
    if in_use != chosen:
        print(f"NOTE: configs/field_sim.json uses {in_use}; development optimum is {chosen} "
              f"(position MAE {grid[used]['development']['mae_positions']} vs {grid[str(chosen)]['development']['mae_positions']}). Metrics above use {in_use}.")


if __name__ == "__main__":
    main()
