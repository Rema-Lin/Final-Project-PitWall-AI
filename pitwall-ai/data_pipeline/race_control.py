"""Real race-control timeline (safety car, VSC, red flag, sector yellows, chequered flag) for the replay.

Source: data/raw/<session>_archive/rcm.json (FastF1-derived race-control messages, UTC wall clock), fetched
by scripts/fetch_race_control.py. Lap snapshots use FastF1 session time, so the two clocks are aligned:

* chequered flag: the CHEQUERED FLAG message is the moment the winner crosses the line (lap_end_s of the
  first car to complete the last lap), used when it agrees with the per-lap check below;
* otherwise the offset that puts the most messages inside the leader's lap they are labelled with
  (each message carries the race lap at the time it was sent).

DISPLAY ONLY: this uses the whole race and must never feed a decision tool.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

YELLOWS = ("YELLOW", "DOUBLE YELLOW")
SLACK_S = 3.0  # message timestamps are whole seconds; lap boundaries are the leader's line crossings


def _leader_laps(laps: pd.DataFrame):
    ends = laps.groupby("lap")["lap_end_s"].min()
    starts = ends.shift(1)
    first = laps.loc[laps["lap"] == 1, "lap_start_s"].min()
    if len(starts):
        starts.iloc[0] = first
    return starts, ends


def _coverage(offset, utc, lap_numbers, starts, ends, total):
    hits = n = 0
    for t, lap in zip(utc, lap_numbers):
        if lap in ends.index and 1 < lap < total and np.isfinite(starts.get(lap, np.nan)):
            n += 1
            hits += int(starts[lap] - SLACK_S <= t - offset <= ends[lap] + SLACK_S)
    return int(hits), int(n)


def align(utc: np.ndarray, messages: list[str], lap_numbers: list, laps: pd.DataFrame) -> dict:
    starts, ends = _leader_laps(laps)
    total = int(laps["lap"].max())
    candidates = {}
    if "CHEQUERED FLAG" in messages and total in ends.index:
        candidates["chequered_flag"] = float(utc[messages.index("CHEQUERED FLAG")] - ends[total])
    # Sweep the per-message windows [t - lap end, t - lap start] for the offset most messages agree on.
    windows = [(t - ends[lap] - SLACK_S, t - starts[lap] + SLACK_S) for t, lap in zip(utc, lap_numbers)
               if lap in ends.index and 1 < lap < total and np.isfinite(starts.get(lap, np.nan))]
    if windows:
        points = sorted([(a, 1) for a, _ in windows] + [(b, -1) for _, b in windows])
        best = depth = 0; best_at = None
        for i, (x, step) in enumerate(points):
            depth += step
            if depth > best and i + 1 < len(points):
                best, best_at = depth, (x + points[i + 1][0]) / 2
        if best_at is not None:
            candidates["per_lap_messages"] = float(best_at)
    if not candidates:
        return {"method": None}
    scored = {name: _coverage(value, utc, lap_numbers, starts, ends, total) for name, value in candidates.items()}
    top = max(hits for hits, _ in scored.values())
    # The chequered flag is the sharper anchor; keep it unless clearly fewer messages agree with it.
    method = "chequered_flag" if "chequered_flag" in scored and scored["chequered_flag"][0] >= top - 1 else "per_lap_messages"
    hits, n = scored[method]
    return {"method": method, "offset_s": candidates[method], "messages_checked": n,
            "messages_in_labelled_lap": hits, "share_in_labelled_lap": round(float(hits / n), 3) if n else None,
            "chequered_vs_per_lap_s": round(candidates["chequered_flag"] - candidates["per_lap_messages"], 1)
            if len(candidates) == 2 else None}


def race_control(root: Path, session_id: str, laps: pd.DataFrame) -> dict | None:
    path = Path(root) / "data" / "raw" / f"{session_id}_archive" / "rcm.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    frame = pd.DataFrame({k: raw.get(k) for k in ("time", "cat", "msg", "flag", "scope", "status", "sector", "lap")})
    frame = frame.replace("None", None)
    utc = pd.to_datetime(frame["time"]).astype("int64").to_numpy() / 1e9
    alignment = align(utc, frame["msg"].tolist(), frame["lap"].tolist(), laps)
    if alignment["method"] is None:
        return {"alignment": alignment, "periods": [], "chequered_s": None}
    frame["t"] = utc - alignment["offset_s"]
    frame = frame.sort_values("t", kind="stable").reset_index(drop=True)
    race_start = float(laps.loc[laps["lap"] == 1, "lap_start_s"].min())
    starts, ends = _leader_laps(laps)
    chequered = frame.loc[frame["msg"] == "CHEQUERED FLAG", "t"]
    chequered_s = float(chequered.iloc[0]) if len(chequered) else float(ends.iloc[-1])
    msg, t = frame["msg"].fillna(""), frame["t"]

    def first_after(mask, after, before=np.inf):
        hit = t[mask & (t > after) & (t <= before)]
        return float(hit.iloc[0]) if len(hit) else None

    track_clear = msg.eq("TRACK CLEAR")
    suspended = msg.eq("RED FLAG - RACE SUSPENDED")  # the 2026 wording, sent without the flag field
    red = frame["flag"].eq("RED") & frame["scope"].eq("Track") | suspended
    periods = []
    # Safety car: deployed -> "in this lap" -> track clear (or a red flag / the chequered flag ends it).
    sc_deployed = msg.eq("SAFETY CAR DEPLOYED")
    for start in t[sc_deployed]:
        if start > chequered_s:
            continue
        nxt = first_after(sc_deployed, start)
        limit = min(x for x in (nxt, chequered_s) if x is not None)
        in_lap = first_after(msg.eq("SAFETY CAR IN THIS LAP"), start, limit)
        end_candidates = [first_after(track_clear, in_lap if in_lap else start, limit), first_after(red, start, limit), chequered_s]
        if in_lap is not None and end_candidates[0] is None:
            # No TRACK CLEAR message: the restart is the leader's next line crossing after "in this lap".
            later = ends[ends > in_lap]
            end_candidates[0] = float(later.iloc[0]) if len(later) else None
        end = min(x for x in end_candidates if x is not None)
        periods.append({"kind": "SC", "start_s": max(float(start), race_start), "end_s": end, "in_lap_s": in_lap,
                        # "SAFETY CAR THROUGH THE PIT LANE" / "ALL CARS TO FOLLOW THE SAFETY CAR THROUGH THE PIT LANE"
                        "through_pit_lane_s": [float(x) for x in t[msg.str.contains("SAFETY CAR THROUGH THE PIT LANE", regex=False) & (t > start) & (t < end)]],
                        "deployed_before_start": bool(start < race_start)})
    # Virtual safety car: deployed -> ending -> green (TRACK CLEAR within 30 s, else 10 s after "ending").
    vsc_deployed = msg.isin(["VIRTUAL SAFETY CAR DEPLOYED", "VSC DEPLOYED"])
    vsc_ending = msg.isin(["VIRTUAL SAFETY CAR ENDING", "VSC ENDING"])
    for start in t[vsc_deployed]:
        if start > chequered_s:  # e.g. a VSC test after the finish (2022 France)
            continue
        ending = first_after(vsc_ending, start, chequered_s)
        stop = first_after(red | sc_deployed, start, chequered_s)
        if ending is None or (stop is not None and stop < ending):
            end = stop if stop is not None else chequered_s
        else:
            clear = first_after(track_clear, ending, ending + 30)
            end = clear if clear is not None else ending + 10.0
        periods.append({"kind": "VSC", "start_s": float(start), "end_s": float(end), "ending_s": ending})
    # Red flag: until the pit exit opens again for the restart.
    pit_exit_open = msg.eq("GREEN LIGHT - PIT EXIT OPEN")
    for start in t[red]:
        if start > chequered_s:  # e.g. a red flag shown after the finish (2023 Australia)
            continue
        end = first_after(pit_exit_open | track_clear, start)
        if start in set(t[suspended]):
            # Here TRACK CLEAR comes while the race is still stopped, so the announced restart time counts.
            end = first_after(pit_exit_open | msg.isin(["STANDING START", "ROLLING START"]), start)
            told = frame.loc[msg.str.fullmatch(r"RACE WILL RESUME AT \d\d:\d\d") & (t > start) & (t < (end if end is not None else chequered_s))]
            if len(told):  # local time: only the minutes are comparable with UTC
                said = float(told["t"].iloc[-1])
                resume = said + (int(told["msg"].iloc[-1][-2:]) * 60 - (said + alignment["offset_s"])) % 3600
                end = resume if end is None else min(end, resume)
        periods.append({"kind": "RED", "start_s": float(start), "end_s": float(end if end is not None else chequered_s)})
    # Sector yellows: until that sector is cleared (or the whole track is), at most 15 minutes.
    yellow = frame["flag"].isin(YELLOWS) & frame["scope"].eq("Sector")
    for i in frame.index[yellow]:
        start, sector = float(t[i]), frame.at[i, "sector"]
        if start < race_start or start > chequered_s:
            continue
        clear = first_after(((frame["flag"].eq("CLEAR") & frame["sector"].eq(sector)) | track_clear), start, start + 900)
        periods.append({"kind": "YELLOW", "start_s": start, "end_s": clear if clear is not None else start + 900,
                        "sector": int(sector) if sector is not None else None, "double": frame.at[i, "flag"] == "DOUBLE YELLOW"})
    periods.sort(key=lambda p: (p["start_s"], p["kind"]))
    return {"alignment": alignment, "race_start_s": race_start, "chequered_s": chequered_s, "periods": periods,
            "source": "rcm.json race-control messages (UTC) aligned to session time",
            "note": "Display only. Sector yellows are shown as a track-wide YELLOW FLAG in the timing tower."}
