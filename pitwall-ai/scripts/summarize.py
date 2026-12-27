"""Build a compact machine-readable pilot summary from measured reports."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from data_pipeline.strategy_scope import experimental_groups

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def main():
    ml = read("reports/ml_evaluation.json")
    bench = read("reports/integration_benchmark.json")
    manifest = read("data/manifest.json")
    metadata = read("artifacts/model_metadata.json")
    test = ml["test_macro_average"]
    b0, linear, xgb = (test[k]["mae_s"] for k in ("b0", "linear", "xgboost"))
    decision, next_lap = ml["test_decision_mae_s"], ml["test_next_lap_pooled_mae_s"]
    effect = ml["compound_effect"]["relative_to_medium_s"]
    experimental_path = ROOT / "reports/experimental_backtest.json"
    experimental = json.loads(experimental_path.read_text(encoding="utf-8")) if experimental_path.exists() else None
    summary = {
        "proposal": "F1_PitWall_AI_完整更新版計畫書_v2.pdf, 2026-11-06",
        "date_asia_taipei": datetime.now(timezone(timedelta(hours=8))).date().isoformat(), "runtime": "CPU", "gpu_used": False, "llm_used": False,
        "races": len(manifest), "supported_races": sum(bool(r.get("supported")) for r in manifest),
        "tracks": sorted({r["race"] for r in manifest}),
        "experimental_races": {r["session_id"]: experimental_groups(r) for r in manifest if not r.get("supported")},
        "test_races": test["xgboost"]["n_races"], "b0_mae_s": b0,
        "linear_mae_s": linear, "xgboost_mae_s": xgb,
        "improvement_pct": 100 * (linear-xgb)/linear,
        "improvement_vs_b0_pct": 100 * (b0-xgb)/b0,
        # 2025 decision pairs: every later clean lap predicted from the pace frozen at the decision lap.
        "decision_mae_s": decision["xgboost"]["all"], "decision_legacy_mae_s": decision["legacy_next_lap"]["all"],
        "decision_b0_mae_s": decision["b0"]["all"],
        "after_stop_mae_s": decision["xgboost"]["new_set"], "after_stop_legacy_mae_s": decision["legacy_next_lap"]["new_set"],
        "next_lap_mae_s": next_lap["xgboost"], "next_lap_legacy_mae_s": next_lap["legacy_next_lap"], "next_lap_b0_mae_s": next_lap["b0"],
        "compound_vs_medium_first_5_laps_s": {c: effect[c]["first_5_laps"] for c in ("SOFT", "HARD")},
        "experimental_backtest": {name: {"label": g["label"], "races": g["races"], "cases": g["simulated"]["cases"],
                                         "mae_positions": g["simulated"].get("mae_positions"),
                                         "frozen_mae_positions": g["frozen_order"].get("mae_positions"),
                                         "mae_race_time_s": g["simulated"].get("mae_race_time_s")}
                                  for name, g in experimental["by_group"].items()} if experimental else None,
        "analysis_runs": bench["analysis_runs"], "analysis_successes": bench["successes"],
        "analysis_p50_s": bench["analysis_p50_s"], "analysis_p95_s": bench["analysis_p95_s"],
        "process_sampled_rss_max_mib": bench["rss_sampled_max_mib"],
        "replay_features": ["historical_lap_time_clock", "real_own_and_system_cars_together", "pit_entry_tyre_change_exit", "play_pause_speed_seek", "fixed_SC_VSC_RED"],
        "training_elapsed_s": ml["elapsed_s"],
        "seasons": sorted({r["season"] for r in manifest}),
        "supported_tracks": sorted({r["track"] for r in manifest if r.get("supported")}),
        "conclusion": f"CPU end-to-end pilot works on {sum(bool(r.get('supported')) for r in manifest)} validated dry 2022-2025 races on {len({r['track'] for r in manifest if r.get('supported')})} circuits. The main answers are three short-term questions (rejoin position, rival stops, undercut), scored in reports/blind. The whole-race search for the shortest finish time, including traffic from a whole-field simulation, did not beat keeping the current order and is a scenario comparison, not a forecast; the pace model prices fresh SOFT/MEDIUM/HARD sets against the frozen decision-lap pace. Wet, red-flag, one-off tyre-rule and 2026 races run as labelled experimental trials with their own hindsight accuracy; future tyre ages beyond the model domain fail closed. Superiority over the actual historical strategy remains unproven.",
        "tyre_age_support": metadata.get("tyre_age_support"),
        "limitations": ["All 2022-2026 Grands Prix are cached, but 2025 is the only held-out season and each circuit has one to three development seasons; no claim for 2026 cars or 2026-only circuits.",
                        "RQ3 (model size) was measured with one agent only; RQ4 (Skills and four roles) has development-set results only (15 questions per agent type). The formal 720 runs and human ratings are not done. The numbers in this summary come from code, not from an LLM.",
                        "Pit loss is estimated from development-race in/out laps; SC/VSC parameters for user scenarios are assumed.",
                        "Verified Bahrain dry-rule/nominations subset; other circuits' Pirelli nominations, actual tyre stock and full regulatory compliance remain unverified.",
                        "Monte Carlo compares our plans inside the simulator; it gives no win probability. There are no true counterfactual race outcomes, and rivals do not react to our strategy.",
                        "Headless-browser checks on a temporary port; not a full visual QA across browsers."],
        "sources": ["reports/ml_evaluation.json", "reports/integration_benchmark.json", "reports/field_backtest.json",
                    "reports/experimental_backtest.json", "data/manifest.json"],
    }
    target = ROOT / "reports" / "prototype_summary.json"
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
