"""Estimate each track's green-flag pit loss from development races (2022-2024).

Loss of one stop = in-lap + out-lap - 2 x the driver's median clean lap within five laps
before the in-lap and five laps after the out-lap. Only green-flag in/out laps count, the
opening lap is skipped, only dry-to-dry stops in dry weather count, and stops costing over 60 s (repairs, penalties, red flags) are
dropped. The median is reported with n and the IQR; it is an estimate, not an official
circuit statistic. Prints JSON; copy the values into configs/rules_dry.json by hand.

    python -m scripts.estimate_pit_loss
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.tracks import track_key

ROOT = Path(__file__).resolve().parents[1]
WINDOW_LAPS = 5
MAX_PLAUSIBLE_LOSS_S = 60.0
DEVELOPMENT_SEASONS = (2022, 2023, 2024)
DRY = {"SOFT", "MEDIUM", "HARD"}


def stop_losses(group: pd.DataFrame) -> list[float]:
    laps = group.set_index("lap").sort_index()
    losses = []
    for lap in laps.index[laps["pit_in"].astype(bool)]:
        if lap <= 1 or lap + 1 not in laps.index or not bool(laps.loc[lap + 1, "pit_out"]):
            continue
        in_lap, out_lap = laps.loc[lap], laps.loc[lap + 1]
        if str(in_lap["track_status"]) != "1" or str(out_lap["track_status"]) != "1":
            continue
        if not (np.isfinite(in_lap["lap_time_s"]) and np.isfinite(out_lap["lap_time_s"])):
            continue
        # Dry-to-dry stops in dry weather only: a slick/intermediate swap in changing weather is slow
        # for reasons other than the pit lane, and decisions are made only for dry races.
        if not {in_lap["compound"], out_lap["compound"]} <= DRY or any(pd.isna(x) or bool(x) for x in (in_lap["rainfall"], out_lap["rainfall"])):
            continue
        near = laps.loc[laps["clean"].astype(bool) & (((laps.index >= lap - WINDOW_LAPS) & (laps.index < lap))
                                                      | ((laps.index > lap + 1) & (laps.index <= lap + 1 + WINDOW_LAPS)))]
        if len(near) < 2:
            continue
        loss = float(in_lap["lap_time_s"] + out_lap["lap_time_s"] - 2 * near["lap_time_s"].median())
        if loss <= MAX_PLAUSIBLE_LOSS_S:
            losses.append(loss)
    return losses


def estimate(root: Path = ROOT) -> dict:
    events = pd.read_parquet(root / "data" / "events.parquet")
    development = events.loc[events["season"].isin(DEVELOPMENT_SEASONS)]
    result = {}
    for race, frame in development.groupby("race"):
        losses = np.array([loss for _, group in frame.groupby(["session_id", "driver"]) for loss in stop_losses(group)])
        if not len(losses):
            continue
        q1, q3 = np.percentile(losses, [25, 75])
        result[track_key(race)] = {"pit_loss_s": round(float(np.median(losses)), 1), "n": int(len(losses)),
                                   "iqr_s": [round(float(q1), 1), round(float(q3), 1)],
                                   "sessions": sorted(frame["session_id"].unique().tolist())}
    return result


if __name__ == "__main__":
    print(json.dumps(estimate(), indent=2, ensure_ascii=False))
