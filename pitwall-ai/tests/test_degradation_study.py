"""Long-run degradation experiment: data handling and decision rule, without fitting any model."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml import degradation_study as study
from ml.models import NUMERIC
from ml.train import MAX_ABS_DELTA_S, decision_pairs, delta

ROOT = Path(__file__).resolve().parents[1]


class Zero:
    """Stand-in for a fitted model: predicts no change from the frozen pace."""

    def predict(self, x):
        return np.zeros(len(x))


@pytest.fixture(scope="module")
def sample():
    events = pd.read_parquet(ROOT / "data" / "events.parquet")
    keep = ["2022_bahrain_R", "2022_spain_R", "2023_bahrain_R", "2023_spain_R", "2024_bahrain_R", "2024_spain_R"]
    events = events.loc[events["session_id"].isin(keep)]
    pairs = decision_pairs(events)
    return events, pairs.loc[delta(pairs).abs() <= MAX_ABS_DELTA_S].reset_index(drop=True)


def test_track_slopes_use_training_races_only_and_shrink(sample):
    events, _ = sample
    slopes = study.stint_slopes(events)
    assert len(slopes) > 50 and slopes["slope"].abs().max() < 5
    train = [s for s in slopes["session_id"].unique() if not s.startswith("2024")]
    table = study.slope_table(slopes, train)
    assert ("bahrain", "HARD") in table and ("*", "HARD") in table
    held_out = slopes.loc[slopes["session_id"].str.startswith("2024")].assign(slope=99.0)
    changed = pd.concat([slopes.loc[~slopes["session_id"].str.startswith("2024")], held_out])
    assert study.slope_table(changed, train) == table, "held-out races never reach the feature"
    own = slopes.loc[slopes["session_id"].isin(train) & (slopes["track"] == "bahrain") & (slopes["compound"] == "HARD"), "slope"].median()
    low, high = sorted((own, table[("*", "HARD")]))
    assert low <= table[("bahrain", "HARD")] <= high, "a circuit value sits between its own and the pooled slope"
    frame = pd.DataFrame({"race": ["Bahrain", "Nowhere"], "compound": ["HARD", "HARD"]})
    values = study.slope_feature(frame, table)
    assert values[0] == table[("bahrain", "HARD")] and values[1] == table[("*", "HARD")], "unseen circuit uses the pooled slope"


def test_fold_pipeline_runs_for_every_candidate_without_training(sample):
    events, pairs = sample
    slopes = study.stint_slopes(events)
    train, test = pairs.loc[pairs["season"] != 2024], pairs.loc[pairs["season"] == 2024]
    seen = []

    def fake_fit(x, y, selected, constraints, device):
        seen.append((x.shape[1], constraints))
        return Zero()

    selected = {"same_set": {}, "new_set": {}}
    for name, options in study.CANDIDATES.items():
        predicted = study.fold_predictions(train, test, slopes, selected, options, fake_fit, "cpu")
        assert np.allclose(predicted, test["recent_pace_s"].to_numpy()), "a zero model returns the frozen pace"
        scores = study.score(test, predicted)
        assert scores["all_rows"]["n"] == len(test) and scores["laps_ahead_16_plus"]["n"] > 0
        assert scores["same_set"]["n"] + scores["new_set"]["n"] == len(test)
    widths = {name: seen[2 * i][0] for i, name in enumerate(study.CANDIDATES)}
    assert widths["track_slope"] == widths["current"] + 1 == widths["both"]
    constraints = {name: seen[2 * i][1] for i, name in enumerate(study.CANDIDATES)}
    assert constraints["current"] is None and constraints["track_slope"] is None
    for name in ("monotone_age", "both"):
        assert sum(constraints[name]) == 1 and constraints[name][NUMERIC.index("tyre_age")] == 1
        assert len(constraints[name]) == widths[name]


def test_recommendation_rule_needs_every_fold_one_percent_and_no_overall_loss():
    def fold(primary, overall):
        return {"laps_ahead_16_plus": {"mae_s": primary}, "all_rows": {"mae_s": overall}}

    base = [fold(1.00, 0.70), fold(1.10, 0.72), fold(0.90, 0.68)]
    folds = {"current": base,
             "good": [fold(0.97, 0.70), fold(1.07, 0.72), fold(0.88, 0.68)],
             "better": [fold(0.95, 0.70), fold(1.05, 0.72), fold(0.86, 0.68)],
             "one_fold_worse": [fold(0.90, 0.70), fold(1.11, 0.72), fold(0.80, 0.68)],
             "too_small": [fold(0.999, 0.70), fold(1.099, 0.72), fold(0.899, 0.68)],
             "hurts_overall": [fold(0.90, 0.71), fold(1.00, 0.73), fold(0.80, 0.69)]}
    decision = study.decide(folds)
    assert decision["recommended"] == "better"
    passes = {name: v["passes"] for name, v in decision["candidates"].items()}
    assert passes == {"good": True, "better": True, "one_fold_worse": False, "too_small": False, "hurts_overall": False}
    assert study.decide({k: folds[k] for k in ("current", "too_small")})["recommended"] == "current"


def test_study_never_reads_2025_or_writes_artifacts():
    source = (ROOT / "ml" / "degradation_study.py").read_text(encoding="utf-8")
    assert study.SEASONS == (2022, 2023, 2024)
    assert "joblib" not in source and "save_model" not in source and 'root / "artifacts" /' in source
    assert source.count("write_text") == 2, "only the two report files are written"
