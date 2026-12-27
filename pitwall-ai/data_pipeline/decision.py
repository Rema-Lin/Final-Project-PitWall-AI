"""A common decision clock built only from observations available at that clock.

The selected driver's completed lap defines the clock. Other cars need not have
completed that lap yet. Full-race display alignment is deliberately not used.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from bisect import bisect_right
from functools import lru_cache
import json
import math
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DecisionContext:
    session_id: str
    driver: str
    as_of_lap: int
    as_of_time_s: float
    mode: str = "decision_time"
    objective: str = "remaining_time"
    model_version: str | None = None
    rules_version: str | None = None

    def __post_init__(self):
        if not self.session_id or not self.driver:
            raise ValueError("invalid_decision_context: session and driver required")
        if isinstance(self.as_of_lap, bool) or not isinstance(self.as_of_lap, int) or self.as_of_lap < 1:
            raise ValueError("invalid_decision_context: positive integer lap required")
        if isinstance(self.as_of_time_s, bool) or not math.isfinite(self.as_of_time_s) or self.as_of_time_s < 0:
            raise ValueError("invalid_decision_context: finite nonnegative session time required")
        if self.mode not in {"decision_time", "hindsight_review"}:
            raise ValueError("invalid_decision_context: unknown mode")

    def to_dict(self):
        return asdict(self)


def snapshot_frame(frame: pd.DataFrame, driver: str, cutoff: int) -> tuple[float, pd.DataFrame]:
    """Return the selected crossing time and a copy of the observable prefix.

    The ordinal bound also excludes rows after the requested lap if a corrupted
    future timestamp appears in historical input. Rival rows at the cutoff lap
    whose crossing has not occurred are excluded, rather than treated as known.
    """
    if isinstance(cutoff, bool) or not isinstance(cutoff, int) or cutoff < 1:
        raise ValueError("invalid_cutoff: positive integer completed lap required")
    required = {"driver", "lap", "lap_end_s"}
    if not required.issubset(frame.columns):
        raise ValueError("missing_decision_clock: driver, lap and lap_end_s required")
    lap = pd.to_numeric(frame["lap"], errors="coerce")
    ends = pd.to_numeric(frame["lap_end_s"], errors="coerce")
    anchor = ends.loc[frame["driver"].eq(driver) & lap.eq(cutoff)]
    if len(anchor) != 1 or not np.isfinite(anchor.iloc[0]) or float(anchor.iloc[0]) < 0:
        raise ValueError("missing_decision_clock: one finite selected-driver crossing required")
    time_s = float(anchor.iloc[0])
    past = frame.loc[lap.le(cutoff) & np.isfinite(ends) & ends.le(time_s)].copy()
    return time_s, past


def continuation_flags(state: dict, scenario: dict | None = None) -> tuple[dict[int, str], str]:
    """An explicit duration assumption, never the real later end of a flag.

    The cutoff entry prices pit-now consistently. A user-specified interval
    overrides only that interval, retaining current conditions before it.
    """
    cutoff, total = int(state["as_of_lap"]), int(state["total_laps"])
    kind = state.get("current_flag", {}).get("kind") or _kind(str(state.get("track_status", "1")))
    flags = {}
    if kind in {"SC", "VSC", "RED"}:
        duration = {"SC": 2, "VSC": 1, "RED": 1}[kind]
        flags = {lap: kind for lap in range(cutoff, min(total, cutoff + duration) + 1)}
    source = "current_flag_continuation_assumption" if flags else "green_assumed"
    if scenario:
        flags.update({lap: scenario["kind"] for lap in range(scenario["start_lap"], scenario["end_lap"] + 1)})
        source = "user_fixed_scenario"
    return flags, source


def _kind(status: str) -> str:
    # A completed-lap status may contain several states with no exact event
    # times. Keep the more restrictive neutralisation for this fallback.
    for code, kind in (("5", "RED"), ("4", "SC"), ("6", "VSC"), ("7", "VSC"), ("2", "YELLOW")):
        if code in status:
            return kind
    return "GREEN"


def _session_time(values: pd.Series) -> pd.Series:
    if pd.api.types.is_timedelta64_dtype(values):
        return values.dt.total_seconds()
    return pd.to_numeric(values, errors="coerce")


@lru_cache(maxsize=8)
def _manifest_sessions(path: str, stamp: int):
    return {r["session_id"]: r for r in json.loads(Path(path).read_text(encoding="utf-8"))}


@lru_cache(maxsize=32)
def _native_export(path: str, stamp: int):
    return pd.read_parquet(path)


def _native_track_status(root: Path, session_id: str) -> tuple[pd.DataFrame, str] | None:
    """Load a locally cached native session-time stream, never UTC re-alignment.

    Native FastF1 cache files are pickle files already used by this workspace's
    trusted local cache. Only the exact manifest session path is consulted; no
    network retrieval or recursive cache search occurs during a decision.
    """
    exported = root / "data" / "raw" / f"{session_id}_track_status.parquet"
    if exported.exists():
        return _native_export(str(exported), exported.stat().st_mtime_ns), "native_session_time_parquet"
    manifest = root / "data" / "manifest.json"
    if not manifest.exists():
        return None
    meta = _manifest_sessions(str(manifest), manifest.stat().st_mtime_ns).get(session_id)
    if not meta or not str(meta.get("api_path", "")).startswith("/static/"):
        return None
    relative = Path(meta["api_path"].removeprefix("/static/"))
    cache_root = (root / "data" / "fastf1-cache").resolve()
    path = (cache_root / relative / "track_status_data.ff1pkl").resolve()
    if not path.is_relative_to(cache_root) or not path.exists():
        return None
    with path.open("rb") as handle:
        cached = pickle.load(handle)
    data = cached.get("data") if isinstance(cached, dict) else None
    return (pd.DataFrame(data), "native_fastf1_session_time_cache") if isinstance(data, dict) else None


@lru_cache(maxsize=128)
def _rcm_inputs(raw_path: str, message_path: str, raw_stamp: int, message_stamp: int):
    raw = pd.read_parquet(raw_path)
    date_field = "LapStartDate" if "LapStartDate" in raw else "lSD"
    if date_field not in raw or "LapStartTime" not in raw:
        return None
    elapsed = _session_time(raw["LapStartTime"])
    dates = pd.to_datetime(raw[date_field], errors="coerce", utc=True)
    valid = elapsed.notna() & dates.notna()
    if not valid.any():
        return None
    # The earliest observed lap-start clock is enough to map the two fixed clocks.
    # Later observations (including the finish) never determine this anchor.
    index = elapsed.loc[valid].idxmin()
    anchor = float(elapsed.loc[index])
    offset = float(dates.loc[index].value / 1e9 - anchor)
    messages = pd.DataFrame(json.loads(Path(message_path).read_text(encoding="utf-8")))
    if not {"time", "msg", "flag", "scope"}.issubset(messages):
        return None
    dates = pd.to_datetime(messages["time"], errors="coerce", utc=True)
    messages["_time_s"] = dates.astype("int64") / 1e9 - offset
    events = []
    for row in messages.loc[dates.notna()].sort_values("_time_s", kind="stable").to_dict("records"):
        text, flag = str(row.get("msg", "")).upper(), str(row.get("flag", "")).upper()
        kind = None
        if "VIRTUAL SAFETY CAR DEPLOYED" in text or "VSC DEPLOYED" in text:
            kind = "VSC"
        elif "SAFETY CAR DEPLOYED" in text:
            kind = "SC"
        elif str(row.get("scope", "")).lower() == "track":
            kind = {"RED": "RED", "GREEN": "GREEN", "CLEAR": "GREEN", "YELLOW": "YELLOW", "DOUBLE YELLOW": "YELLOW"}.get(flag)
        if kind:
            events.append((float(row["_time_s"]), kind))
    return anchor, tuple(t for t, _ in events), tuple(k for _, k in events)


def _rcm_flag(root: Path, session_id: str, cutoff_time: float) -> dict | None:
    """Align UTC messages using observed lap-start clocks only, never a future flag or finish."""
    raw_path = root / "data/raw" / f"{session_id}_laps.parquet"
    message_path = root / "data/raw" / f"{session_id}_archive" / "rcm.json"
    if not raw_path.exists() or not message_path.exists():
        return None
    cached = _rcm_inputs(str(raw_path), str(message_path), raw_path.stat().st_mtime_ns, message_path.stat().st_mtime_ns)
    if cached is None:
        return None
    anchor, times, kinds = cached
    index = bisect_right(times, cutoff_time) - 1
    if anchor > cutoff_time or index < 0:
        return None
    kind = kinds[index]
    return {"kind": kind, "status": {"GREEN": "1", "YELLOW": "2", "SC": "4", "RED": "5", "VSC": "6"}[kind],
            "source": "timestamped_rcm_observed_lap_clock", "verified": True, "observed_at_s": times[index],
            "uncertainty": "UTC aligned using earliest observed lap-start clock; message stream may omit status changes; remaining duration unknown."}


def current_flag(prefix: pd.DataFrame, cutoff_time: float, root: Path | str | None = None,
                 session_id: str | None = None) -> dict:
    """Latest known native status, or an explicitly unverified lap fallback.

    No future event determines the current status or its end time. Callers must
    choose and expose any assumed remaining duration separately.
    """
    if isinstance(cutoff_time, bool) or not math.isfinite(cutoff_time) or cutoff_time < 0:
        raise ValueError("invalid_decision_clock: finite nonnegative time required")
    native_error = None
    if root is not None and session_id is not None:
        try:
            native = _native_track_status(Path(root), session_id)
            if native is not None:
                events, source = native
                if {"Time", "Status"}.issubset(events.columns):
                    times = _session_time(events["Time"])
                    known = events.loc[np.isfinite(times) & times.le(cutoff_time)].copy()
                    known["_time_s"] = times.loc[known.index]
                    known = known.sort_values("_time_s", kind="stable")
                    if not known.empty:
                        row = known.iloc[-1]
                        status = str(row["Status"])
                        if status in {"1", "2", "4", "5", "6", "7"}:
                            return {"kind": _kind(status), "status": status, "source": source,
                                    "verified": True, "observed_at_s": float(row["_time_s"]),
                                    "uncertainty": "Current event observed; remaining duration is unknown."}
        except (OSError, ValueError, TypeError, KeyError, pickle.UnpicklingError, EOFError) as exc:
            native_error = type(exc).__name__
        try:
            message_flag = _rcm_flag(Path(root), session_id, cutoff_time)
            if message_flag is not None:
                return message_flag
        except (OSError, ValueError, TypeError, KeyError):
            pass
    required = {"lap_end_s", "track_status"}
    if not required.issubset(prefix.columns):
        return {"kind": "GREEN", "status": None, "source": "unavailable_green_assumption",
                "verified": False, "observed_at_s": None,
                "uncertainty": "No timestamped status available; green is an assumption."}
    ends = pd.to_numeric(prefix["lap_end_s"], errors="coerce")
    known = prefix.loc[np.isfinite(ends) & ends.le(cutoff_time)].copy()
    known["_time_s"] = ends.loc[known.index]
    known = known.sort_values("_time_s", kind="stable")
    if known.empty:
        return {"kind": "GREEN", "status": None, "source": "unavailable_green_assumption",
                "verified": False, "observed_at_s": None,
                "uncertainty": "No completed observation available; green is an assumption."}
    row = known.iloc[-1]
    status = str(row["track_status"])
    result = {"kind": _kind(status), "status": status, "source": "completed_lap_status_fallback",
              "verified": False, "observed_at_s": float(row["_time_s"]),
              "uncertainty": "Lap aggregate is not an exact current event; conservative state and remaining duration are assumptions."}
    if native_error:
        result["native_read_error"] = native_error
    return result
