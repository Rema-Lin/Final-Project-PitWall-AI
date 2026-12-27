"""Residual bank for the Monte Carlo strategy simulation.

Residual = actual lap time - prediction, for decision-pair rows of the 2024
season, from models fitted on 2022–2023 only with the hyperparameters that the
saved model uses. The deployed model is the 2022–2024 refit, so its own 2024
residuals would be in-sample; the 2025 test season is not touched.

Caveats kept in the bank metadata: 2024 also selected those hyperparameters, so
these residuals are somewhat optimistic; they come from the stage-one model, a
proxy for the deployed refit; and wet laps are excluded.

    python -m ml.residuals
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ml.models import ROOT, RegimeModel, feature_frame, regime_router
from ml.train import MAX_ABS_DELTA_S, REGIMES, _refit, absolute, decision_pairs, delta, preprocessing

BANK_COLUMNS = ["session_id", "driver", "as_of_lap", "lap", "laps_ahead", "new_set", "stint", "tyre_age", "compound"]


def build(root: Path = ROOT) -> dict:
    started = time.perf_counter()
    metadata = json.loads((root / "artifacts" / "model_metadata.json").read_text(encoding="utf-8"))
    selected = metadata["selected_parameters"]
    events = pd.read_parquet(root / "data" / "events.parquet")
    pairs = decision_pairs(events.loc[events["season"].between(2022, 2024)])
    pairs = pairs.loc[delta(pairs).abs() <= MAX_ABS_DELTA_S].reset_index(drop=True)
    train = pairs.loc[pairs["season"].isin([2022, 2023])]
    calibration = pairs.loc[pairs["season"].eq(2024)].reset_index(drop=True)
    prep = preprocessing()
    x_train = prep.fit_transform(feature_frame(train))
    x_cal = prep.transform(feature_frame(calibration))
    target = delta(train).to_numpy()
    masks = {name: train["new_set"].eq(flag).to_numpy() for name, flag in REGIMES}
    regimes = {name: _refit(selected[name], x_train[masks[name]], target[masks[name]]) for name, _ in REGIMES}
    xgb = RegimeModel(regimes["same_set"], regimes["new_set"], *regime_router(prep))
    linear = LinearRegression().fit(x_train, target)
    bank = calibration[BANK_COLUMNS].copy()
    bank["resid_xgboost"] = calibration["lap_time_s"].to_numpy() - absolute(xgb, x_cal, calibration)
    bank["resid_linear"] = calibration["lap_time_s"].to_numpy() - absolute(linear, x_cal, calibration)
    path = root / "artifacts" / "residual_bank.parquet"
    bank.to_parquet(path, index=False)
    mae = float(bank["resid_xgboost"].abs().mean())
    reference = metadata.get("calibration", {}).get("decision_pairs", {}).get("mae_s")
    info = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": int(len(bank)), "sessions": int(bank["session_id"].nunique()),
        "trajectories": int(bank.groupby(["session_id", "driver", "as_of_lap"]).ngroups),
        "fit_seasons": [2022, 2023], "residual_season": 2024, "test_season_used": False,
        "deployed_model_version": metadata.get("version"), "selected_parameters": selected,
        "xgboost_mae_s": round(mae, 4), "linear_mae_s": round(float(bank["resid_linear"].abs().mean()), 4),
        "reproduces_validation_mae_s": reference,
        "reproduction_check": None if reference is None else bool(abs(mae - reference) < 0.01),
        "by_regime_mae_s": {name: round(float(bank.loc[bank["new_set"].eq(flag), "resid_xgboost"].abs().mean()), 4) for name, flag in REGIMES},
        "caveats": [
            "2024 also selected the hyperparameters, so these residuals are somewhat optimistic.",
            "Residuals come from the 2022-2023 stage-one model with the deployed hyperparameters, a proxy for the deployed 2022-2024 refit.",
            "Dry laps only; residual dependence on compound and circuit is not modelled.",
        ],
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    (root / "artifacts" / "residual_bank.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2), flush=True)
    return info


if __name__ == "__main__":
    build()
