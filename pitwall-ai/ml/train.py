"""Chronological CPU experiment with frozen 2025 test and validation calibration.

Training rows are decision pairs: the pace frozen at a decision lap t and a later clean lap u of
the same car, possibly after a real pit stop. That is exactly what the strategy simulator asks the
model ("from the pace at the cutoff, how fast is lap u on these tyres?"), so the model can learn
what a fresh SOFT/MEDIUM/HARD set gains over the worn set. The classic next-lap rows are the
one-step subset and are still scored separately.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from ml.models import ROOT, NUMERIC, CATEGORICAL, FEATURES, RegimeModel, feature_frame, regime_router
from ml.tyre_support import tyre_age_support


TARGET = "delta_recent_pace"
# Fixed a priori, not fitted: a clean green-flag lap this far from the frozen recent clean pace is a
# timing/flag artefact (e.g. 2023 Sao Paulo restart laps measured against pre-restart pace, -57 s).
MAX_ABS_DELTA_S = 10.0
# Every clean lap is paired with the next clean lap; every third lap is also a full decision anchor
# paired with every later clean lap. Fixed a priori to keep CPU training under a minute.
ANCHOR_EVERY = 3
DRY = ("SOFT", "MEDIUM", "HARD")
# The previous design (next-lap rows only, with race/driver/team), refitted here as a reference.
LEGACY_NUMERIC = ["tyre_age", "lap", "race_progress", "season"]
LEGACY_CATEGORICAL = ["compound", "race", "driver", "team"]
HORIZONS = ((1, 1, "1"), (2, 5, "2-5"), (6, 15, "6-15"), (16, 30, "16-30"), (31, 999, "31+"))
GRID = ((3, .05), (3, .1), (4, .05), (4, .1), (5, .05), (5, .1), (6, .05), (6, .1))
# Laps still on the decision-lap tyres vs laps after a stop: tuned separately (see RegimeModel).
REGIMES = (("same_set", 0.0), ("new_set", 1.0))
XGB_FIXED = dict(subsample=.85, colsample_bytree=.9, reg_lambda=5, tree_method="hist", device="cpu",
                 n_jobs=2, objective="reg:squarederror", random_state=42)
PAIR_COLUMNS = ["session_id", "season", "race", "driver", "team", "lap", "lap_time_s", "compound",
                "tyre_age", "stint", "race_progress", "total_laps"]


def delta(frame: pd.DataFrame) -> pd.Series:
    """Target: lap time minus the frozen recent clean pace. Track/season levels live in the pace."""
    return frame["lap_time_s"] - frame["recent_pace_s"]


def absolute(model, features, frame: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(features)) + frame["recent_pace_s"].to_numpy()


def decision_pairs(events: pd.DataFrame, anchor_every: int = ANCHOR_EVERY) -> pd.DataFrame:
    """(decision lap t -> later clean lap u) rows of one car, pace frozen at t.

    The frozen pace is the median of the last three clean laps up to and including t, so a one-step
    row (u = the next clean lap) carries the same recent_pace_s as the per-lap events table.
    Only laps before u's own race finish are used; nothing after u enters a row.
    """
    frames = []
    clean = events.loc[events["clean"] & events["compound"].isin(DRY)].sort_values(["session_id", "driver", "lap"])
    for _, group in clean.groupby(["session_id", "driver"], sort=False):
        n = len(group)
        if n < 2:
            continue
        laps = group["lap"].to_numpy()
        times = group["lap_time_s"].to_numpy(dtype=float)
        stint = pd.to_numeric(group["stint"], errors="coerce").to_numpy(dtype=float)
        age = pd.to_numeric(group["tyre_age"], errors="coerce").to_numpy(dtype=float)
        compound = group["compound"].to_numpy()
        pace = np.array([np.median(times[max(0, i - 2):i + 1]) for i in range(n)])
        first, later = np.triu_indices(n, 1)
        keep = (later == first + 1) | (laps[first] % anchor_every == 0)
        first, later = first[keep], later[keep]
        rows = group.iloc[later][PAIR_COLUMNS].reset_index(drop=True)
        ahead = laps[later] - laps[first]
        known = ~(np.isnan(stint[first]) | np.isnan(stint[later]))
        same = np.where(known, stint[first] == stint[later], age[later] >= age[first] + ahead - .5)
        rows["as_of_lap"] = laps[first]
        rows["recent_pace_s"] = pace[first]
        rows["reference_compound"] = compound[first]
        rows["reference_tyre_age"] = age[first]
        rows["laps_ahead"] = ahead
        rows["new_set"] = (~same).astype(float)
        rows["one_step"] = later == first + 1
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)


def preprocessing(numeric=None, categorical=None) -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric or NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical or CATEGORICAL),
    ], sparse_threshold=0)


def metrics(actual, predicted) -> dict:
    return {"n": len(actual), "mae_s": float(mean_absolute_error(actual, predicted)),
            "rmse_s": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else None}


def evaluate(frame: pd.DataFrame, predictions: dict[str, np.ndarray]) -> list[dict]:
    """Next-lap groups (race / compound / pooled, as before) plus decision-pair groups."""
    records = []
    one = frame["one_step"].to_numpy()
    new = frame["new_set"].to_numpy() == 1
    ahead = frame["laps_ahead"].to_numpy()
    for model, values in predictions.items():
        scored = frame.assign(prediction=values)
        step = scored.loc[one]
        for sid, group in step.groupby("session_id"):
            records.append({"model": model, "session_id": sid, "group": "race", **metrics(group["lap_time_s"], group["prediction"])})
        for compound, group in step.groupby("compound"):
            records.append({"model": model, "session_id": "ALL", "group": f"compound:{compound}", **metrics(group["lap_time_s"], group["prediction"])})
        records.append({"model": model, "session_id": "ALL", "group": "pooled", **metrics(step["lap_time_s"], step["prediction"])})
        decision = {"decision:all": np.ones(len(scored), bool), "decision:same_set": ~new, "decision:new_set": new}
        decision.update({f"decision:laps_ahead_{name}": (ahead >= low) & (ahead <= high) for low, high, name in HORIZONS})
        for name, mask in decision.items():
            records.append({"model": model, "session_id": "ALL", "group": name,
                            **metrics(scored.loc[mask, "lap_time_s"], scored.loc[mask, "prediction"])})
    return records


def multistep(events: pd.DataFrame, preprocessor, models: dict, split: str) -> list[dict]:
    """Freeze actual state at t. Future records are used for scoring/eligibility only."""
    rows, targets = [], []
    for (sid, driver), group in events.groupby(["session_id", "driver"]):
        lookup = group.set_index("lap", drop=False)
        for _, state in group.loc[group["clean"]].iterrows():
            t = int(state["lap"])
            history = group.loc[(group["lap"] <= t) & group["clean"], "lap_time_s"].tail(3)
            if history.empty:
                continue
            frozen_pace = float(history.median())
            for horizon in (1, 5, 10):
                laps = list(range(t + 1, t + horizon + 1))
                if any(lap not in lookup.index for lap in laps):
                    continue
                future = lookup.loc[laps]
                if not bool(future["clean"].all()) or not bool(future["stint"].eq(state["stint"]).all()):
                    continue
                record_key = len(targets)
                for offset, lap in enumerate(laps, 1):
                    row = state.to_dict()
                    row.update(lap=lap, tyre_age=float(state["tyre_age"]) + offset, as_of_lap=t,
                               reference_compound=state["compound"], reference_tyre_age=float(state["tyre_age"]),
                               race_progress=lap / int(state["total_laps"]), recent_pace_s=frozen_pace)
                    row["record_key"] = record_key
                    rows.append(row)
                targets.append({"session_id": sid, "driver": driver, "as_of_lap": t, "horizon": horizon,
                                "actual_target_s": float(future.iloc[-1]["lap_time_s"]),
                                "actual_sum_s": float(future["lap_time_s"].sum()),
                                "baseline_target_s": frozen_pace,
                                "baseline_sum_s": frozen_pace * horizon})
    if not rows:
        return []
    frame = pd.DataFrame(rows)
    features = preprocessor.transform(feature_frame(frame))
    keys = np.array([r["record_key"] for r in rows])
    results = []
    for model_name in ("b0", *models):
        predicted = None if model_name == "b0" else absolute(models[model_name], features, frame)
        enriched = []
        for key, target in enumerate(targets):
            values = predicted[keys == key] if predicted is not None else None
            target = dict(target)
            target["target_error_s"] = ((float(values[-1]) if values is not None else target["baseline_target_s"]) - target["actual_target_s"])
            target["sum_error_s"] = ((float(values.sum()) if values is not None else target["baseline_sum_s"]) - target["actual_sum_s"])
            enriched.append(target)
        table = pd.DataFrame(enriched)
        for (sid, horizon), g in table.groupby(["session_id", "horizon"]):
            results.append({"split": split, "model": model_name, "session_id": sid,
                            "horizon": int(horizon), "n": len(g),
                            "target_mae_s": float(g["target_error_s"].abs().mean()),
                            "cumulative_mae_s": float(g["sum_error_s"].abs().mean()),
                            "cumulative_abs_error_p90_s": float(g["sum_error_s"].abs().quantile(.9))})
    return results


def compound_effect(model, preprocessor, pairs: pd.DataFrame, max_age: int = 25) -> dict:
    """What the fitted model says a pit stop onto each dry compound is worth.

    One mid-race decision per car and race (the anchor nearest 45 % distance). For each compound
    the stint after a stop at that lap is predicted exactly as the simulator asks: fresh set,
    age 1..N, pace and reference tyres frozen at the decision. Values are model outputs, not
    measured counterfactuals.
    """
    anchors = pairs.loc[pairs["one_step"]].copy()
    anchors["_anchor_progress"] = anchors["as_of_lap"] / anchors["total_laps"]
    anchors = anchors.loc[anchors["total_laps"] - anchors["as_of_lap"] >= max_age]
    anchors = anchors.loc[(anchors["_anchor_progress"] - .45).abs().groupby([anchors["session_id"], anchors["driver"]]).idxmin()]
    rows = []
    for compound in DRY:
        for age in range(1, max_age + 1):
            block = anchors.copy()
            block["lap"] = block["as_of_lap"] + age
            block["race_progress"] = block["lap"] / block["total_laps"]
            block["compound"], block["tyre_age"], block["laps_ahead"], block["new_set"] = compound, age, age, 1.0
            rows.append(block)
    frame = pd.concat(rows, ignore_index=True)
    frame["_delta"] = np.asarray(model.predict(preprocessor.transform(feature_frame(frame))))
    curve = frame.groupby(["compound", "tyre_age"])["_delta"].mean()
    stay = anchors.copy()
    stay_rows = []
    for age in range(1, max_age + 1):
        block = stay.copy()
        block["lap"] = block["as_of_lap"] + age
        block["race_progress"] = block["lap"] / block["total_laps"]
        block["compound"] = block["reference_compound"]
        block["tyre_age"] = block["reference_tyre_age"] + age
        block["laps_ahead"], block["new_set"] = age, 0.0
        stay_rows.append(block)
    stay_frame = pd.concat(stay_rows, ignore_index=True)
    stay_frame["_delta"] = np.asarray(model.predict(preprocessor.transform(feature_frame(stay_frame))))
    stay_curve = stay_frame.groupby("laps_ahead")["_delta"].mean()
    ages = [a for a in (1, 3, 5, 10, 15, 20, 25) if a <= max_age]
    stint_mean = {c: {f"first_{n}_laps": float(curve[c].loc[1:n].mean()) for n in (5, 10, 20) if n <= max_age} for c in DRY}
    return {
        "anchors": int(len(anchors)), "races": int(anchors["session_id"].nunique()),
        "definition": "Mean model change vs the frozen pace for laps after a stop at the decision lap (fresh set, age 1..N), "
                      "averaged over one mid-race decision per car; 'stay_out' keeps the worn reference set.",
        "fresh_set_delta_s": {c: {str(a): round(float(curve[c].loc[a]), 3) for a in ages} for c in DRY},
        "stay_out_delta_s": {str(a): round(float(stay_curve.loc[a]), 3) for a in ages},
        "stint_mean_delta_s": {c: {k: round(v, 3) for k, v in values.items()} for c, values in stint_mean.items()},
        "relative_to_medium_s": {c: {k: round(v - stint_mean["MEDIUM"][k], 3) for k, v in stint_mean[c].items()} for c in DRY},
        "max_soft_minus_hard_any_age_s": round(float((curve["SOFT"] - curve["HARD"]).abs().max()), 3),
    }


def _fit_grid(x_train, y_train, x_val, y_val, frame_val, grid, n_estimators, patience):
    trials, best, best_score = [], None, float("inf")
    for depth, rate in grid:
        model = XGBRegressor(n_estimators=n_estimators, max_depth=depth, learning_rate=rate, eval_metric="mae",
                             early_stopping_rounds=patience, **XGB_FIXED)
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
        score = float(mean_absolute_error(frame_val["lap_time_s"], absolute(model, x_val, frame_val)))
        trial = {"max_depth": depth, "learning_rate": rate, "best_iteration": int(model.best_iteration), "validation_mae_s": score}
        trials.append(trial)
        print(f"TRIAL {trial}", flush=True)
        if score < best_score:
            best, best_score = model, score
    return trials, best


def _refit(selected, x, y, seed=42):
    return XGBRegressor(n_estimators=selected["best_iteration"] + 1, max_depth=selected["max_depth"],
                        learning_rate=selected["learning_rate"], **{**XGB_FIXED, "random_state": seed}).fit(x, y)


def _regime_masks(frame):
    return {name: frame["new_set"].eq(flag).to_numpy() for name, flag in REGIMES}


def fit_regimes(x_train, train_set, x_val, validation, preprocessor):
    """Grid-search each regime on its own 2024 rows; returns trials, selection and the joined model."""
    trials, models, selected = [], {}, {}
    train_masks, val_masks = _regime_masks(train_set), _regime_masks(validation)
    for name, _ in REGIMES:
        tm, vm = train_masks[name], val_masks[name]
        regime_trials, models[name] = _fit_grid(x_train[tm], delta(train_set).to_numpy()[tm], x_val[vm],
                                                delta(validation).to_numpy()[vm], validation.loc[vm], GRID, 1500, 60)
        trials += [{"regime": name, **t} for t in regime_trials]
        selected[name] = min(regime_trials, key=lambda t: t["validation_mae_s"])
    return trials, selected, RegimeModel(models["same_set"], models["new_set"], *regime_router(preprocessor))


def refit_regimes(selected, x_dev, development, preprocessor):
    masks = _regime_masks(development)
    target = delta(development).to_numpy()
    models = {name: _refit(selected[name], x_dev[masks[name]], target[masks[name]]) for name, _ in REGIMES}
    return RegimeModel(models["same_set"], models["new_set"], *regime_router(preprocessor))


def legacy_reference(train_set, validation, development, test) -> tuple[np.ndarray, dict]:
    """Refit the previous design (next-lap rows, race/driver/team, no reference tyres) on the same
    seasons and score it on the same 2025 decision pairs, so the comparison is like for like."""
    one = lambda f: f.loc[f["one_step"]]
    cols = LEGACY_NUMERIC + LEGACY_CATEGORICAL
    view = lambda f: f[cols].astype({c: str for c in LEGACY_CATEGORICAL}).fillna({c: "UNKNOWN" for c in LEGACY_CATEGORICAL})
    prep = preprocessing(LEGACY_NUMERIC, LEGACY_CATEGORICAL)
    xt = prep.fit_transform(view(one(train_set)))
    xv = prep.transform(view(one(validation)))
    trials, _ = _fit_grid(xt, delta(one(train_set)), xv, delta(one(validation)), one(validation),
                          ((3, .05), (3, .1), (5, .05), (5, .1)), 600, 35)
    selected = min(trials, key=lambda t: t["validation_mae_s"])
    final_prep = preprocessing(LEGACY_NUMERIC, LEGACY_CATEGORICAL)
    model = _refit(selected, final_prep.fit_transform(view(one(development))), delta(one(development)))
    return absolute(model, final_prep.transform(view(test)), test), {"selected_parameters": selected, "trials": trials,
            "design": "next-lap rows only; features " + ", ".join(cols)}


def train(root: Path = ROOT) -> dict:
    started = time.perf_counter()
    for p in (root / "reports", root / "artifacts"):
        p.mkdir(parents=True, exist_ok=True)
    events = pd.read_parquet(root / "data" / "events.parquet")
    pairs = decision_pairs(events.loc[events["season"].between(2022, 2025)])
    if pairs.loc[pairs["season"].isin([2022, 2023])].empty:
        raise ValueError("No 2022–2023 clean training data")
    keep = delta(pairs).abs() <= MAX_ABS_DELTA_S
    excluded = pairs.loc[~keep]
    pairs = pairs.loc[keep].reset_index(drop=True)
    train_set = pairs.loc[pairs["season"].isin([2022, 2023])]
    validation = pairs.loc[pairs["season"].eq(2024)]
    test = pairs.loc[pairs["season"].eq(2025)]
    development = pairs.loc[pairs["season"].isin([2022, 2023, 2024])]
    if min(len(train_set), len(validation), len(test)) == 0:
        raise ValueError("Incomplete chronological 2022–2025 split")
    prep = preprocessing()
    x_train = prep.fit_transform(feature_frame(train_set))
    x_val = prep.transform(feature_frame(validation))
    # Selection uses 2024 decision pairs (the simulator predicts whole stints from a frozen pace),
    # separately for same-set and fresh-set rows.
    trials, selected, best = fit_regimes(x_train, train_set, x_val, validation, prep)
    initial_linear = LinearRegression().fit(x_train, delta(train_set))
    validation_predictions = {"b0": validation["recent_pace_s"].to_numpy(), "linear": absolute(initial_linear, x_val, validation),
                              "xgboost": absolute(best, x_val, validation)}
    validation_metrics = evaluate(validation, validation_predictions)
    one_val = validation["one_step"].to_numpy()
    residual = validation["lap_time_s"].to_numpy() - validation_predictions["xgboost"]
    step_residual = residual[one_val]
    calibration = {"scope": "2024 validation next-lap rows, model fitted on 2022–2023 only",
                   "mae_s": float(np.mean(np.abs(step_residual))), "rmse_s": float(np.sqrt(np.mean(step_residual ** 2))),
                   "abs_error_p90_s": float(np.quantile(np.abs(step_residual), .9)),
                   "residual_mean_s": float(np.mean(step_residual)), "n": int(len(step_residual)),
                   "decision_pairs": {"mae_s": float(np.mean(np.abs(residual))), "abs_error_p90_s": float(np.quantile(np.abs(residual), .9)),
                                      "n": int(len(residual))},
                   "caveat": "Validation calibrated the earlier model; this is a diagnostic, not a guaranteed interval for the final refit."}
    validation_multi = multistep(events.loc[events["season"].eq(2024)], prep,
                                 {"linear": initial_linear, "xgboost": best}, "validation")
    # Freeze selected hyperparameters before refitting all development years.
    final_prep = preprocessing()
    x_dev = final_prep.fit_transform(feature_frame(development))
    x_test = final_prep.transform(feature_frame(test))
    final_linear = LinearRegression().fit(x_dev, delta(development))
    final_xgb = refit_regimes(selected, x_dev, development, final_prep)
    legacy_values, legacy = legacy_reference(train_set, validation, development, test)
    test_predictions = {"b0": test["recent_pace_s"].to_numpy(), "linear": absolute(final_linear, x_test, test),
                        "xgboost": absolute(final_xgb, x_test, test), "legacy_next_lap": legacy_values}
    test_metrics = evaluate(test, test_predictions)
    multi = validation_multi + multistep(events.loc[events["season"].eq(2025)], final_prep,
                                         {"linear": final_linear, "xgboost": final_xgb}, "test")
    effect = compound_effect(final_xgb, final_prep, test)
    bundle = {"preprocessor": final_prep, "linear": final_linear, "xgboost": final_xgb, "target": TARGET}
    artifact = root / "artifacts" / "pace_models.joblib"
    joblib.dump(bundle, artifact)
    model_sha = hashlib.sha256(artifact.read_bytes()).hexdigest()
    one = lambda f: f.loc[f["one_step"]]
    metadata = {
        "version": f"cpu-prototype-{model_sha[:12]}", "device": "cpu", "n_jobs": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "artifact_sha256": model_sha,
        "features": FEATURES, "feature_names": FEATURES,
        "target": "normal lap time in seconds; models learn lap time minus the recent clean pace frozen at the decision lap (delta_recent_pace) and predict() adds the pace back",
        "model_target": TARGET,
        "training_rows": {"kind": "decision_pairs", "anchor_every": ANCHOR_EVERY,
                          "definition": "Each clean lap paired with the next clean lap, and every clean lap whose number is a multiple of "
                                        f"{ANCHOR_EVERY} paired with every later clean lap of the same car and race, across real pit stops; "
                                        "pace = median of the last three clean laps up to the decision lap."},
        "training_scope": sorted(development["session_id"].unique().tolist()),
        "validation_split": sorted(validation["session_id"].unique().tolist()),
        "test_split": sorted(test["session_id"].unique().tolist()),
        "training_ranges": {col: [float(development[col].min()), float(development[col].max())] for col in NUMERIC},
        "tyre_age_support": tyre_age_support(one(development)),
        "calibration_mae_s": calibration["mae_s"], "calibration": calibration,
        "selected_parameters": selected,
        "model_structure": "xgboost = two XGBoost regressors on the same features: same_set rows (still on the decision-lap tyres) and "
                           "new_set rows (after a stop); each depth/learning rate/tree count chosen on its own 2024 validation rows.",
        "compound_effect": effect,
        "gross_outlier_rule": {"max_abs_delta_recent_pace_s": MAX_ABS_DELTA_S, "removed_rows": int(len(excluded)),
                               "removed_by_session": {str(k): int(v) for k, v in excluded.groupby("session_id").size().items()}},
        "outlier_threshold_scope": "Fixed a priori (|lap time - frozen recent clean pace| > 10 s), identical for every split; not fitted on any season, so no validation/test data choose it.",
        "package_versions": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scikit-learn", "xgboost", "fastf1")},
        "limitations": ["Every 2022-2025 Grand Prix is used, but each circuit has only one to three development seasons (France 2022 only, China 2024 only); no claim for 2026 cars or 2026-only circuits.",
                        "Wet laps are excluded from every split, so a wet race contributes only its dry laps; validation and test therefore differ in size per circuit.",
                        "Rolling pace is observational and includes traffic effects.",
                        "Compound effects are associative: teams fit softs mainly where they last, so the learned fresh-soft gain is concentrated in the first laps of a stint and the curves do not cross within the observed ages. Long stints are bounded by the per-track tyre-age ceilings, not by a learned soft cliff.",
                        "2024 validation is reused for parameter selection and error calibration; dedicated calibration still needed.",
                        "Race, driver, team, air/track temperature and the absolute recent pace are not model inputs: with one to three seasons per circuit they acted as session identifiers and made 2024 validation worse."],
    }
    (root / "artifacts" / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    step = one(test)
    predictions = step[["session_id", "driver", "lap", "compound", "tyre_age", "lap_time_s", "recent_pace_s"]].copy()
    for name, values in test_predictions.items():
        predictions[f"{name}_prediction_s"] = values[test["one_step"].to_numpy()]
    predictions.to_csv(root / "reports" / "test_predictions.csv", index=False)
    pd.DataFrame(test_metrics).to_csv(root / "reports" / "model_metrics.csv", index=False)
    pd.DataFrame(multi).to_csv(root / "reports" / "multistep_metrics.csv", index=False)
    race_metrics = [r for r in test_metrics if r["group"] == "race"]
    macro = {}
    for name in test_predictions:
        values = [r["mae_s"] for r in race_metrics if r["model"] == name]
        macro[name] = {"mae_s": float(np.mean(values)), "race_mae_std_s": float(np.std(values)), "n_races": len(values)}
    decision = {name: {r["group"].split(":", 1)[1]: round(r["mae_s"], 4) for r in test_metrics
                       if r["model"] == name and r["group"].startswith("decision:")} for name in test_predictions}
    pooled = {name: next(r["mae_s"] for r in test_metrics if r["model"] == name and r["group"] == "pooled") for name in test_predictions}
    feature_names = final_prep.get_feature_names_out()
    importance = {name: sorted([{"feature": str(k), "importance": float(v)} for k, v in zip(feature_names, getattr(final_xgb, name).feature_importances_)],
                               key=lambda x: -x["importance"]) for name, _ in REGIMES}
    report = {"status": "measured_real_historical_data", "device": "cpu", "metadata": metadata,
              "rows": {"train_2022_2023": len(train_set), "validation_2024": len(validation),
                       "refit_2022_2024": len(development), "test_2025": len(test),
                       "next_lap_rows": {"train_2022_2023": int(train_set["one_step"].sum()), "validation_2024": int(one_val.sum()),
                                         "refit_2022_2024": int(development["one_step"].sum()), "test_2025": int(test["one_step"].sum())},
                       "gross_outliers_removed": len(excluded)},
              "hyperparameter_trials": trials, "validation_metrics": validation_metrics,
              "test_metrics": test_metrics, "test_macro_average": macro, "test_next_lap_pooled_mae_s": pooled,
              "test_decision_mae_s": decision, "legacy_reference": legacy,
              "compound_effect": effect,
              "xgboost_vs_linear_mae_improvement_fraction": (macro["linear"]["mae_s"] - macro["xgboost"]["mae_s"]) / macro["linear"]["mae_s"],
              "multistep_metrics": multi, "feature_importance": importance,
              "elapsed_s": time.perf_counter() - started,
              "evaluation_caveat": "2025 held out; only a feasibility pilot, not the proposal's complete RQ1 experiment. "
                                   "legacy_next_lap is the previous design refitted on the same seasons for comparison only."}
    (root / "reports" / "ml_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    split = {"train": sorted(train_set["session_id"].unique().tolist()),
             "validation": metadata["validation_split"], "final_refit": metadata["training_scope"], "test": metadata["test_split"],
             "row_identity": ["session_id", "driver", "as_of_lap", "lap"],
             "future_feature_policy": "pace frozen at the decision lap; reference tyres at the decision lap; no weather inputs"}
    (root / "reports" / "split_manifest.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    print(json.dumps({"next_lap_pooled": pooled, "decision": {k: v["all"] for k, v in decision.items()},
                      "new_set": {k: v["new_set"] for k, v in decision.items()}, "compound": effect["relative_to_medium_s"],
                      "elapsed_s": report["elapsed_s"]}, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    train(parser.parse_args().root)
