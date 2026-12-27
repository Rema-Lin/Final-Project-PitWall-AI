"""Saved CPU predictors; inference does not access future historical observations."""
from __future__ import annotations

import json
from pathlib import Path
from threading import RLock

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# A row is "lap `lap`, predicted from the pace frozen at the decision lap `as_of_lap`" — the
# same question the strategy simulator asks. reference_* describe the tyres that produced that
# frozen pace; new_set marks laps after a (planned or real) pit stop. Together they let the model
# learn how much a fresh SOFT/MEDIUM/HARD set gains over the worn reference set.
# Race, driver, team, weather and the absolute recent pace stay in the data but are not model
# inputs: with one to three seasons per circuit they identify sessions and made 2024 validation worse
# (see ml/train.py). recent_pace_s is still the base that predict() adds back to the modelled change.
NUMERIC = ["tyre_age", "lap", "race_progress", "season", "laps_ahead", "reference_tyre_age", "new_set"]
CATEGORICAL = ["compound", "reference_compound"]
FEATURES = NUMERIC + CATEGORICAL


def feature_frame(rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame(rows).copy()
    if "race_progress" not in frame:
        frame["race_progress"] = frame["lap"] / frame["total_laps"]
    lap = pd.to_numeric(frame["lap"], errors="coerce")
    age = pd.to_numeric(frame["tyre_age"], errors="coerce")
    if "laps_ahead" not in frame:
        cutoff = frame["as_of_lap"] if "as_of_lap" in frame else frame.get("data_cutoff_lap", lap - 1)
        frame["laps_ahead"] = (lap - pd.to_numeric(cutoff, errors="coerce")).fillna(1)
    ahead = pd.to_numeric(frame["laps_ahead"], errors="coerce")
    if "reference_compound" not in frame:
        frame["reference_compound"] = frame["compound"]
    frame["reference_compound"] = frame["reference_compound"].fillna(frame["compound"])
    if "reference_tyre_age" not in frame:
        frame["reference_tyre_age"] = age - ahead
    frame["reference_tyre_age"] = pd.to_numeric(frame["reference_tyre_age"], errors="coerce").fillna(age - ahead)
    if "new_set" not in frame:
        # Same set: the age grew exactly with the laps since the decision. Simulated fresh sets
        # start at age 1, so this is exact for every simulator row.
        changed = frame["compound"].astype(str).ne(frame["reference_compound"].astype(str))
        frame["new_set"] = (changed | (age < frame["reference_tyre_age"] + ahead - .5)).astype(float)
    for field in NUMERIC:
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
    for field in CATEGORICAL:
        frame[field] = frame[field].fillna("UNKNOWN").astype(str)
    return frame[FEATURES]


class RegimeModel:
    """Two tree models behind one predict(): laps still on the decision-lap tyres, and laps after a
    stop on a fresh set. Each was tuned on its own 2024 validation rows: deeper trees price fresh
    compounds better but over-fit long same-set extrapolation, so one shared depth served neither.
    Rows are routed on the (scaled) new_set column of the shared preprocessor output."""

    def __init__(self, same_set, new_set, column: int, threshold: float):
        self.same_set, self.new_set, self.column, self.threshold = same_set, new_set, column, threshold

    def predict(self, features):
        matrix = np.asarray(features)
        fresh = matrix[:, self.column] > self.threshold
        values = np.zeros(len(matrix))
        if (~fresh).any():
            values[~fresh] = self.same_set.predict(matrix[~fresh])
        if fresh.any():
            values[fresh] = self.new_set.predict(matrix[fresh])
        return values


def regime_router(preprocessor) -> tuple[int, float]:
    """Column index and scaled 0.5 cut of new_set in the fitted preprocessor output."""
    index = NUMERIC.index("new_set")
    scale = preprocessor.named_transformers_["numeric"].named_steps["scale"]
    return index, float((.5 - scale.mean_[index]) / scale.scale_[index])


class PaceModels:
    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root is not None else ROOT
        self._bundle = None
        self._metadata = None
        self._load_lock = RLock()

    def _load(self):
        with self._load_lock:
            self._load_bundle()

    def _load_bundle(self):
        if self._bundle is None:
            path = self.root / "artifacts" / "pace_models.joblib"
            if not path.exists():
                raise ValueError("model_unavailable: run python -m ml.train first")
            self._bundle = joblib.load(path)

    def predict(self, rows: list[dict], model: str = "xgboost") -> list[float]:
        if model not in {"linear", "xgboost"}:
            raise ValueError("unknown_model: use linear or xgboost")
        if not rows:
            return []
        self._load()
        raw = pd.DataFrame(rows)
        frame = feature_frame(raw)
        values = self._bundle[model].predict(self._bundle["preprocessor"].transform(frame))
        if self._bundle.get("target") == "delta_recent_pace":
            # Models learn the change from the frozen recent clean pace; return absolute seconds.
            values = values + pd.to_numeric(raw["recent_pace_s"], errors="coerce").to_numpy()
        from ml.weather import weather_predictions
        return [float(value) for value in weather_predictions(raw, values)]

    def metadata(self) -> dict:
        with self._load_lock:
            if self._metadata is None:
                path = self.root / "artifacts" / "model_metadata.json"
                if not path.exists():
                    raise ValueError("model_unavailable: run python -m ml.train first")
                self._metadata = json.loads(path.read_text(encoding="utf-8"))
            return dict(self._metadata)
