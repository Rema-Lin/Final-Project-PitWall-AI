"""Consistency of the saved RQ1/RQ2 reports (reads the files; does not recompute them)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    file = ROOT / path
    if not file.exists():
        pytest.skip(f"run the report script first: {path}")
    return json.loads(file.read_text(encoding="utf-8"))


def test_rq1_improvements_follow_the_proposal_formula_and_scopes_stay_separate():
    report = load("reports/rq1/rq1_evaluation.json")
    meta = json.loads((ROOT / "artifacts/model_metadata.json").read_text(encoding="utf-8"))
    assert report["model_version"] == meta["version"], "RQ1 must describe the deployed model"
    for group in report["held_out_2025"]["groups"].values():
        for scope in ("pooled", "race_mean"):
            b1, m1 = group[scope]["b1_linear"]["mae_s"], group[scope]["m1_xgboost"]["mae_s"]
            assert group[scope]["improvement_b1_to_m1"] == pytest.approx((b1 - m1) / b1, abs=1e-3)
    cv = report["cross_validation"]
    assert "2025 untouched" in cv["data"]
    for scheme, folds in (("group_kfold_5", 5), ("leave_one_race_out", 66)):
        assert cv[scheme]["folds"] == folds
        held = [race for fold in cv[scheme]["fold_results"] for race in fold["held_out_races"]]
        assert len(held) == len(set(held)) == 66 and not any(r.startswith("2025_") for r in held), "each 2022-2024 race held out exactly once"
    assert set(report["shap"]) >= {"same_set", "new_set", "note"} and "not causal" in report["shap"]["note"]


def test_rq2_regret_and_reproduction_are_internally_consistent():
    report = load("reports/rq2/rq2_evaluation.json")
    cases = [c for c in report["cases"] if "skipped" not in c]
    assert cases and report["summary"]["evaluated"] == len(cases)
    for case in cases:
        for evaluator, best in case["best_found_s"].items():
            for policy in case["regret_s"]:
                regret = case["regret_s"][policy][evaluator]
                if regret is not None:
                    assert regret >= -1e-6, "best_found is the minimum over every evaluated plan"
                    assert case["times_s"][policy][evaluator] - best == pytest.approx(regret, abs=1e-3)
        assert not case["session_id"].startswith(("2022_", "2023_", "2024_")), "RQ2 scores the held-out season"
        if "reproduction_error_s" in case:
            assert case["actual"]["green"] and case["actual"]["dry"]
    s = report["summary"]
    assert s["regret_s"]["S1"]["linear"]["self_evaluation"] and s["regret_s"]["S2"]["xgboost"]["self_evaluation"]
    # A model's own choice has zero regret under itself unless S0 or the actual plan (outside the search window) beat it.
    assert s["regret_s"]["S2"]["xgboost"]["median"] == pytest.approx(0, abs=1e-6)
    assert s["regret_s"]["S1"]["linear"]["median"] == pytest.approx(0, abs=1e-6)
