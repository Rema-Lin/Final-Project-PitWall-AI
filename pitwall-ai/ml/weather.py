"""Explicit observed-pace wet baseline, separate from the trained dry predictor.

No claimed learned crossover time: an unobserved wet compound is conservatively
charged 3 s/lap; degradation is a declared 0.03 s per tyre-age lap assumption.
These parameters are sensitivity assumptions, not fitted performance claims.
"""
import numpy as np
import pandas as pd


def weather_predictions(rows, dry_values):
    frame = pd.DataFrame(rows)
    wet = frame["compound"].isin(["INTERMEDIATE", "WET"])
    values = np.asarray(dry_values, dtype=float).copy()
    if wet.any():
        reference = frame.get("reference_compound", frame["compound"])
        age = pd.to_numeric(frame.get("reference_tyre_age", frame["tyre_age"]), errors="coerce").fillna(0)
        estimated = pd.to_numeric(frame["recent_pace_s"]) + .03 * (pd.to_numeric(frame["tyre_age"]) - age)
        estimated += np.where(frame["compound"].eq(reference), 0., 3.)
        values[wet] = np.maximum(20., estimated[wet])
    return values
