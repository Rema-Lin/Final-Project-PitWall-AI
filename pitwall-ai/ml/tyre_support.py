"""Training-data age ceilings, deliberately separate from sporting regulations."""
from __future__ import annotations

import math
import statistics

import pandas as pd

from data_pipeline.tracks import track_key

# A track/compound with fewer clean development laps than this borrows a cross-track ceiling:
# the pace model is shared, so it has seen those ages elsewhere.
MIN_TRACK_OBSERVATIONS = 200


def tyre_age_support(development: pd.DataFrame) -> dict:
    frame = development.assign(_age=pd.to_numeric(development["tyre_age"], errors="coerce"),
                               _track=development["race"].map(track_key)).dropna(subset=["_age"])
    per_track = {(str(track), str(compound)): group["_age"] for (track, compound), group in frame.groupby(["_track", "compound"])}
    pooled = {}
    for compound, group in frame.groupby("compound"):
        compound = str(compound)
        # With every circuit in the pool the plain maximum is an extreme (Monaco's ~78-lap one-stop),
        # so a sparse track borrows the typical (median) per-track maximum of well-observed tracks.
        maxima = sorted(math.floor(float(ages.max())) for (_, c), ages in per_track.items()
                        if c == compound and len(ages) >= MIN_TRACK_OBSERVATIONS)
        overall = math.floor(float(group["_age"].max()))
        pooled[compound] = {"max_total_age_laps": math.floor(statistics.median(maxima)) if maxima else overall,
                            "overall_max_age_laps": overall, "well_observed_tracks": len(maxima),
                            "observations": int(len(group))}
    by_race = {}
    for (track, compound), ages in per_track.items():
        own = math.floor(float(ages.max()))
        sparse = len(ages) < MIN_TRACK_OBSERVATIONS and compound in pooled
        by_race.setdefault(track, {})[compound] = {
            "min_observed_age": float(ages.min()),
            "max_total_age_laps": max(own, pooled[compound]["max_total_age_laps"]) if sparse else own,
            "track_max_observed_age": own,
            "observations": int(len(ages)),
            "source": "cross_track_typical_sparse_track_data" if sparse else "this_track",
        }
    for track, compounds in by_race.items():
        for compound, values in pooled.items():
            compounds.setdefault(compound, {"min_observed_age": None, "max_total_age_laps": values["max_total_age_laps"],
                                            "track_max_observed_age": None, "observations": 0, "source": "cross_track_typical_no_track_data"})
    return {
        "version": "development-upper-age-v3-full-calendar",
        "source_sessions": sorted(development["session_id"].unique().tolist()),
        "by_race": by_race,
        "pooled": pooled,
        "min_track_observations": MIN_TRACK_OBSERVATIONS,
        "policy": "Reject future total tyre age above the per-track/compound development maximum; a track/compound with fewer than "
                  f"{MIN_TRACK_OBSERVATIONS} clean laps uses the larger of its own maximum and the median of the per-track maxima "
                  f"of tracks with at least {MIN_TRACK_OBSERVATIONS} laps of that compound (not the all-track extreme). "
                  "This is a model-domain ceiling, not FIA law or a safe tyre-life estimate.",
        "fresh_tyre_note": "Age 1 remains a normal-pace approximation: clean training rows exclude out-laps and may start at age 2. No warm-up model is claimed.",
    }
