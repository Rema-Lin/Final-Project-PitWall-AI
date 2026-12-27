"""Is one downloaded race complete enough to use? Fixed rules, no guessing and no filling in.

The rules are part of configs/blind_protocol.json and look only at data quality, never at how well
anything is predicted. A race that fails any rule is left out as a whole.

    python -m data_pipeline.completeness --root data/holdout_2026
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.classification import clean_incomplete_tail, load_classification, observed_laps
from data_pipeline.decision import _rcm_inputs

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_FILES = ("drivers.json", "weather.json", "rcm.json")
FIELDS = ("driver", "team", "lap", "lap_time_s", "lap_end_s", "compound", "tyre_age", "pit_in", "pit_out", "track_status", "rainfall")
MAX_MISSING_SHARE = 0.05


def check_session(root: Path, session_id: str) -> dict:
    root, problems, notes = Path(root), [], []
    data, archive = root / "data", root / "data" / "raw" / f"{session_id}_archive"
    processed, raw_path = data / "processed" / f"{session_id}.parquet", data / "raw" / f"{session_id}_laps.parquet"
    missing = [name for name in ARCHIVE_FILES if not (archive / name).exists()]
    missing += [path.name for path in (processed, raw_path) if not path.exists()]
    if missing:
        return {"session_id": session_id, "included": False, "problems": [f"missing_files: {', '.join(missing)}"], "notes": []}
    frame = pd.read_parquet(processed)
    absent = [name for name in FIELDS if name not in frame or frame[name].isna().all()]
    if absent:
        problems.append(f"missing_fields: {', '.join(absent)}")
    official = load_classification(root, session_id)
    if official is None:
        problems.append("no_official_result")
    if problems:
        return {"session_id": session_id, "included": False, "problems": problems, "notes": []}

    timed = observed_laps(clean_incomplete_tail(pd.read_parquet(raw_path))[0])
    if timed != official["observed_total_laps"]:
        problems.append(f"race_laps_differ: timing {timed}, official {official['observed_total_laps']}")
    good = frame["lap_time_s"].notna() & frame["tyre_age"].notna() & frame["compound"].ne("UNKNOWN") & frame["lap_end_s"].notna()
    recorded = frame.loc[good].groupby("driver")["lap"].nunique()
    seen = frame.groupby("driver")["lap"].max()
    worst = 0.0
    for row in official["rows"]:
        driver, laps = row["driver"], row["laps_completed"]
        if not laps:
            notes.append(f"{driver} did not start ({row['status']})")
            continue
        share = 1 - min(int(recorded.get(driver, 0)), laps) / laps
        if row["finished"]:
            worst = max(worst, share)
            if share > MAX_MISSING_SHARE:
                problems.append(f"incomplete_finisher: {driver} lacks lap time or tyre data on {share:.0%} of its laps")
        if driver in seen and int(seen[driver]) != laps:
            notes.append(f"{driver}: timing {int(seen[driver])} laps, official {laps}")
    ends = frame.sort_values(["driver", "lap"]).groupby("driver")["lap_end_s"].diff()
    if (ends.dropna() <= 0).any():
        problems.append("clock_not_increasing")
    messages = archive / "rcm.json"
    aligned = _rcm_inputs(str(raw_path), str(messages), raw_path.stat().st_mtime_ns, messages.stat().st_mtime_ns)
    if aligned is None or not aligned[1] or not np.isfinite(aligned[0]):
        problems.append("race_control_clock_not_aligned")
    return {"session_id": session_id, "included": not problems, "problems": problems, "notes": notes,
            "race_laps": int(timed), "cars": int(frame["driver"].nunique()), "worst_finisher_missing_share": round(worst, 4)}


def check_all(root: Path = ROOT, sessions: list[str] | None = None) -> list[dict]:
    manifest = json.loads((Path(root) / "data" / "manifest.json").read_text(encoding="utf-8"))
    return [check_session(root, m["session_id"]) for m in manifest if not sessions or m["session_id"] in sessions]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--session", action="append")
    args = parser.parse_args()
    results = check_all(args.root, args.session)
    print(json.dumps({"races": len(results), "included": sum(r["included"] for r in results),
                      "left_out": [r for r in results if not r["included"]]}, ensure_ascii=False, indent=1))
