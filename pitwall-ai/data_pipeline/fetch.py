"""Download a fixed historical development manifest; never synthesize race data."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sqlite3
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import truststore

from data_pipeline.tracks import track_key
from data_pipeline.classification import clean_incomplete_tail, distance_reference, load_classification, observed_laps

# Honour OS-managed corporate/proxy roots while preserving certificate verification.
truststore.inject_into_ssl()

import fastf1
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DRY = {"SOFT", "MEDIUM", "HARD"}
RULES_PATH = ROOT / "configs" / "rules_dry.json"
# Race key -> event name used by FastF1 and the public archives, session slug, circuit.
# The race key is a circuit identity: slug == track_key(race), so an event that moved to
# another circuit (2026 Bahrain GP in Kuala Lumpur, 2026 Spanish GP in Madrid) is its own track.
TRACKS = {
    "Bahrain": {"event": "Bahrain Grand Prix", "slug": "bahrain", "circuit": "Bahrain International Circuit (Sakhir)"},
    "Saudi Arabia": {"event": "Saudi Arabian Grand Prix", "slug": "saudiarabia", "circuit": "Jeddah Corniche Circuit"},
    "Australia": {"event": "Australian Grand Prix", "slug": "australia", "circuit": "Albert Park Circuit (Melbourne)"},
    "Emilia Romagna": {"event": "Emilia Romagna Grand Prix", "slug": "emiliaromagna", "circuit": "Autodromo Enzo e Dino Ferrari (Imola)"},
    "Miami": {"event": "Miami Grand Prix", "slug": "miami", "circuit": "Miami International Autodrome"},
    "Spain": {"event": "Spanish Grand Prix", "slug": "spain", "circuit": "Circuit de Barcelona-Catalunya"},
    "Monaco": {"event": "Monaco Grand Prix", "slug": "monaco", "circuit": "Circuit de Monaco"},
    "Azerbaijan": {"event": "Azerbaijan Grand Prix", "slug": "azerbaijan", "circuit": "Baku City Circuit"},
    "Canada": {"event": "Canadian Grand Prix", "slug": "canada", "circuit": "Circuit Gilles Villeneuve (Montreal)"},
    "Great Britain": {"event": "British Grand Prix", "slug": "greatbritain", "circuit": "Silverstone Circuit"},
    "Austria": {"event": "Austrian Grand Prix", "slug": "austria", "circuit": "Red Bull Ring (Spielberg)"},
    "France": {"event": "French Grand Prix", "slug": "france", "circuit": "Circuit Paul Ricard (Le Castellet)"},
    "Hungary": {"event": "Hungarian Grand Prix", "slug": "hungary", "circuit": "Hungaroring (Budapest)"},
    "Belgium": {"event": "Belgian Grand Prix", "slug": "belgium", "circuit": "Circuit de Spa-Francorchamps"},
    "Netherlands": {"event": "Dutch Grand Prix", "slug": "netherlands", "circuit": "Circuit Zandvoort"},
    "Italy": {"event": "Italian Grand Prix", "slug": "italy", "circuit": "Autodromo Nazionale Monza"},
    "Singapore": {"event": "Singapore Grand Prix", "slug": "singapore", "circuit": "Marina Bay Street Circuit"},
    "Japan": {"event": "Japanese Grand Prix", "slug": "japan", "circuit": "Suzuka International Racing Course"},
    "Qatar": {"event": "Qatar Grand Prix", "slug": "qatar", "circuit": "Lusail International Circuit"},
    "United States": {"event": "United States Grand Prix", "slug": "unitedstates", "circuit": "Circuit of the Americas (Austin)"},
    "Mexico City": {"event": "Mexico City Grand Prix", "slug": "mexicocity", "circuit": "Autódromo Hermanos Rodríguez"},
    "Sao Paulo": {"event": "São Paulo Grand Prix", "slug": "saopaulo", "circuit": "Autódromo José Carlos Pace (Interlagos)"},
    "Las Vegas": {"event": "Las Vegas Grand Prix", "slug": "lasvegas", "circuit": "Las Vegas Strip Circuit"},
    "Abu Dhabi": {"event": "Abu Dhabi Grand Prix", "slug": "abudhabi", "circuit": "Yas Marina Circuit"},
    "China": {"event": "Chinese Grand Prix", "slug": "china", "circuit": "Shanghai International Circuit"},
    # The 2026 Bahrain Grand Prix was run in Kuala Lumpur: a different circuit, kept as its own track.
    "Kuala Lumpur": {"event": "Bahrain Grand Prix", "slug": "kualalumpur", "circuit": "Kuala Lumpur (2026 Bahrain Grand Prix, relocated)"},
    # 2026: Catalunya hosts the "Barcelona Grand Prix" and the Spanish Grand Prix moved to Madrid (Madring).
    "Barcelona": {"event": "Barcelona Grand Prix", "slug": "barcelona", "circuit": "Circuit de Barcelona-Catalunya"},
    "Madrid": {"event": "Spanish Grand Prix", "slug": "madrid", "circuit": "Madring (Madrid)"},
}
# Every Grand Prix of 2022-2026 in round order (2026: all 23 rounds, season finished 2026-12-06).
CALENDAR = {
    2022: ["Bahrain", "Saudi Arabia", "Australia", "Emilia Romagna", "Miami", "Spain", "Monaco", "Azerbaijan", "Canada",
           "Great Britain", "Austria", "France", "Hungary", "Belgium", "Netherlands", "Italy", "Singapore", "Japan",
           "United States", "Mexico City", "Sao Paulo", "Abu Dhabi"],
    2023: ["Bahrain", "Saudi Arabia", "Australia", "Azerbaijan", "Miami", "Monaco", "Spain", "Canada", "Austria",
           "Great Britain", "Hungary", "Belgium", "Netherlands", "Italy", "Singapore", "Japan", "Qatar", "United States",
           "Mexico City", "Sao Paulo", "Las Vegas", "Abu Dhabi"],
    2024: ["Bahrain", "Saudi Arabia", "Australia", "Japan", "China", "Miami", "Emilia Romagna", "Monaco", "Canada", "Spain",
           "Austria", "Great Britain", "Hungary", "Belgium", "Netherlands", "Italy", "Azerbaijan", "Singapore",
           "United States", "Mexico City", "Sao Paulo", "Las Vegas", "Qatar", "Abu Dhabi"],
    2025: ["Australia", "China", "Japan", "Bahrain", "Saudi Arabia", "Miami", "Emilia Romagna", "Monaco", "Spain", "Canada",
           "Austria", "Great Britain", "Belgium", "Hungary", "Netherlands", "Italy", "Azerbaijan", "Singapore",
           "United States", "Mexico City", "Sao Paulo", "Las Vegas", "Qatar", "Abu Dhabi"],
    2026: ["Australia", "China", "Japan", "Miami", "Canada", "Monaco", "Barcelona", "Austria", "Great Britain", "Belgium",
           "Hungary", "Netherlands", "Italy", "Madrid", "Azerbaijan", "Kuala Lumpur", "Singapore", "United States",
           "Mexico City", "Sao Paulo", "Las Vegas", "Qatar", "Abu Dhabi"],
}
# Left out by data_pipeline.completeness: one classified car has no tyre data on over 60% of its laps.
# They stay in CALENDAR so later rounds keep their number, but are not downloaded or shown.
LEFT_OUT = {(2026, "Las Vegas"), (2026, "Abu Dhabi")}
MANIFEST = [(season, race) for season, races in CALENDAR.items() for race in races if (season, race) not in LEFT_OUT]
ROUNDS = {(season, race): index for season, races in CALENDAR.items() for index, race in enumerate(races, 1)}
WET = {"INTERMEDIATE", "WET"}


def session_id(season: int, race: str) -> str:
    return f"{season}_{TRACKS[race]['slug']}_R"


def analysis_support(frame: pd.DataFrame, season: int, race: str) -> tuple[bool, list[str]]:
    """Decision tools fail closed outside verified dry-race rules; data stay available for replay."""
    rules = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    reasons = []
    special = rules.get("special_event_rules", {}).get(session_id(season, race)) if race in TRACKS else None
    if special:
        reasons.append(special)
    if track_key(race) not in rules["races"]:
        reasons.append("track_not_supported: 這條賽道沒有已核對的規則與訓練資料")
    if season not in rules["seasons"]:
        reasons.append("rules_not_verified: 這一年的規則（2026 新規）尚未核對，模型也沒學過這一年的車")
    if frame["compound"].isin(WET).any():
        reasons.append("wet_tyres_used: 比賽中有車使用半雨胎或雨胎，乾地規則與模型不適用")
    if frame["track_status"].astype(str).str.contains("5", regex=False).any():
        reasons.append("red_flag: 比賽出現紅旗，紅旗期間的換胎規則尚未實作")
    return not reasons, reasons


def snapshot_session(root: Path, season: int, race: str, sid: str):
    """Public FastF1-derived archive when the official historical endpoint fails.

    This is a distinct, explicitly recorded source, not an official FastF1 response.
    Raw bytes, exact URLs and SHA-256 hashes are retained for every input.
    """
    event = TRACKS[race]["event"]
    directory = root / "data" / "raw" / f"{sid}_archive"
    directory.mkdir(parents=True, exist_ok=True)
    provenance = []
    # The frozen yearly archive is preferred; the live yearly repository covers newer rounds.
    base = repo = None
    for candidate_repo in (f"TracingInsights-Archive/{season}", f"TracingInsights/{season}"):
        repo = candidate_repo
        candidate = f"https://raw.githubusercontent.com/{candidate_repo}/main/{urllib.parse.quote(event)}/Race/"
        if requests.get(candidate + "drivers.json", timeout=30).ok:
            base = candidate
            break
    if base is None:
        raise RuntimeError(f"No public archive race data for {season} {event}")

    def get(name: str):
        url = base + name
        path = directory / name.replace("/", "_")
        if path.exists():
            content = path.read_bytes()
        else:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            content = response.content
            path.write_bytes(content)
        provenance.append({"url": url, "file": path.name,
                           "sha256": hashlib.sha256(content).hexdigest()})
        return json.loads(content)

    drivers = get("drivers.json")["drivers"]
    weather_data = get("weather.json")
    weather = pd.DataFrame(weather_data).rename(columns={
        "wT": "Time", "wAT": "AirTemp", "wTT": "TrackTemp", "wR": "Rainfall"})
    weather["Time"] = pd.to_timedelta(pd.to_numeric(weather["Time"], errors="coerce"), unit="s")
    frames = []

    def load_driver(driver_info):
        try:
            contents = get(f"{driver_info['driver']}/laptimes.json")
        except requests.HTTPError as exc:
            # A listed driver who never started (DNS) has no lap file; keep the race, record the gap.
            if exc.response is not None and exc.response.status_code == 404:
                missing_drivers.append(driver_info["driver"])
                return None
            raise
        n = len(contents.get("lap") or [])
        if n == 0:
            missing_drivers.append(driver_info["driver"])
            return None
        frame = pd.DataFrame({k: v for k, v in contents.items() if isinstance(v, list) and len(v) == n})
        frame = frame.replace("None", np.nan).rename(columns={
            "lap": "LapNumber", "time": "LapTime", "compound": "Compound", "life": "TyreLife",
            "stint": "Stint", "pin": "PitInTime", "pout": "PitOutTime", "status": "TrackStatus",
            "iacc": "IsAccurate", "pos": "Position", "lST": "LapStartTime", "sesT": "Time",
        })
        frame["Driver"] = driver_info["driver"]
        frame["Team"] = driver_info["team"]
        for col in ("LapTime", "PitInTime", "PitOutTime", "LapStartTime", "Time"):
            frame[col] = pd.to_timedelta(pd.to_numeric(frame[col], errors="coerce"), unit="s")
        if "IsAccurate" not in frame:
            # Newer snapshots omit the accuracy flag; treat timed, non-pit laps as accurate and record it.
            frame["IsAccurate"] = frame["LapTime"].notna() & frame["PitInTime"].isna() & frame["PitOutTime"].isna()
            frame["IsAccurateDerived"] = True
        required = ["TyreLife", "IsAccurate", "TrackStatus", "LapStartTime", "LapTime"]
        if any(col not in frame for col in required):
            raise RuntimeError(f"Archive lacks required timing/quality field: {sid}/{driver_info['driver']}")
        return frame

    missing_drivers: list[str] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = [frame for frame in pool.map(load_driver, drivers) if frame is not None]
    if not frames:
        raise RuntimeError(f"Archive has no lap data for any driver: {sid}")
    raw = pd.concat(frames, ignore_index=True)
    (directory / "provenance.json").write_text(json.dumps({
        "source": f"{repo} public FastF1-derived snapshots", "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "upstream": f"https://github.com/{repo}",
        "drivers_without_laps": sorted(missing_drivers),
        "files": sorted(provenance, key=lambda x: x["url"]),
        "note": "Archive may enrich lap times with official Ergast/Jolpica timing; not a live official API response.",
        "accuracy_flag": "derived from timed non-pit laps" if "IsAccurateDerived" in raw else "archive iacc field"}, indent=2), encoding="utf-8")
    return raw, weather, {"event_name": event, "round": None,
                           "source": f"{repo} / FastF1-derived historical snapshot",
                           "api_path": base, "fallback_reason": "Official historical F1 endpoint unavailable; public archive used."}


def normalize(laps: pd.DataFrame, weather: pd.DataFrame, season: int,
              race: str, session_id: str, total_laps: int) -> pd.DataFrame:
    """Use only weather available before a lap started, and prior clean pace."""
    raw = pd.DataFrame(laps).copy()
    out = pd.DataFrame({
        "session_id": session_id, "season": season, "race": race,
        "driver": raw["Driver"], "team": raw["Team"],
        "lap": raw["LapNumber"].astype(int),
        "lap_time_s": raw["LapTime"].dt.total_seconds(),
        "compound": raw["Compound"].fillna("UNKNOWN"),
        "tyre_age": pd.to_numeric(raw["TyreLife"], errors="coerce"),
        "stint": pd.to_numeric(raw["Stint"], errors="coerce"),
        "pit_in": raw["PitInTime"].notna(), "pit_out": raw["PitOutTime"].notna(),
        "track_status": raw["TrackStatus"].fillna("").astype(str),
        "is_accurate": raw["IsAccurate"].fillna(False).astype(bool),
        "position": pd.to_numeric(raw["Position"], errors="coerce"),
        "lap_start_s": raw["LapStartTime"].dt.total_seconds(),
        "lap_end_s": raw["Time"].dt.total_seconds(),
        "total_laps": total_laps,
    })
    out["race_progress"] = out["lap"] / total_laps
    wx = pd.DataFrame(weather).copy()
    if len(wx):
        wx["weather_time_s"] = wx["Time"].dt.total_seconds()
        wx = wx.rename(columns={"AirTemp": "air_temp_c", "TrackTemp": "track_temp_c", "Rainfall": "rainfall"})
        wx = wx[["weather_time_s", "air_temp_c", "track_temp_c", "rainfall"]].sort_values("weather_time_s")
        valid = out["lap_start_s"].notna()
        aligned = pd.merge_asof(out.loc[valid].sort_values("lap_start_s"), wx,
                                left_on="lap_start_s", right_on="weather_time_s", direction="backward")
        missing = out.loc[~valid].copy()
        for name in ("weather_time_s", "air_temp_c", "track_temp_c", "rainfall"):
            missing[name] = np.nan
        out = pd.concat([aligned, missing], ignore_index=True)
    else:
        for name in ("weather_time_s", "air_temp_c", "track_temp_c", "rainfall"):
            out[name] = np.nan
    out["rainfall"] = out["rainfall"].astype("boolean")
    checks = {
        "opening_lap": out["lap"].eq(1),
        "pit_lap": out["pit_in"] | out["pit_out"],
        "non_green": ~out["track_status"].eq("1"),
        "invalid_timing": ~out["is_accurate"] | out["lap_time_s"].isna() | out["lap_time_s"].le(0),
        "non_dry_compound": ~out["compound"].isin(DRY),
        "wet_or_unknown_weather": ~out["rainfall"].eq(False).fillna(False),
        "missing_tyre_age": out["tyre_age"].isna(),
    }
    out["clean"] = ~pd.DataFrame(checks).any(axis=1)
    out["exclusion_reasons"] = [";".join(k for k, mask in checks.items() if bool(mask.loc[i])) for i in out.index]
    out = out.sort_values(["driver", "lap"]).reset_index(drop=True)
    out["recent_pace_s"] = np.nan
    # Each row uses clean observations strictly before its own lap; no full-stint median.
    for _, idx in out.groupby("driver", sort=False).groups.items():
        history: list[float] = []
        for i in idx:
            if history:
                out.loc[i, "recent_pace_s"] = float(np.median(history[-3:]))
            if out.loc[i, "clean"]:
                history.append(float(out.loc[i, "lap_time_s"]))
    return out


def download_session(root: Path, season: int, race: str, sid: str, archive: bool) -> dict:
    """Fetch one race, save raw/processed snapshots and return its base metadata."""
    data = root / "data"
    if archive:
        raw, weather, source_meta = snapshot_session(root, season, race, sid)
        total_laps = int(raw["LapNumber"].max())
    else:
        try:
            session = fastf1.get_session(season, TRACKS[race]["event"], "R")
            session.load(laps=True, telemetry=False, weather=True, messages=False)
            if session.laps.empty:
                raise RuntimeError(f"No lap data returned: {sid}")
            raw = pd.DataFrame(session.laps)
            weather = pd.DataFrame(session.weather_data)
            total_laps = int(session.total_laps or raw["LapNumber"].max())
            source_meta = {"event_name": str(session.event["EventName"]), "round": int(session.event["RoundNumber"]),
                           "source": "FastF1 / Formula 1 historical timing", "api_path": session.api_path}
        except Exception as exc:
            print(f"ARCHIVE FALLBACK {sid}: {type(exc).__name__}: {exc}", flush=True)
            raw, weather, source_meta = snapshot_session(root, season, race, sid)
            total_laps = int(raw["LapNumber"].max())
    # Archive lap counters can include untimed post-finish placeholders (Japan
    # 2022 VER lap 29). Preserve raw input but exclude those rows from derivatives.
    cleaned_raw, removed_rows = clean_incomplete_tail(raw)
    official = load_classification(root, sid)
    total_laps = official["observed_total_laps"] if official else observed_laps(cleaned_raw)
    frame = normalize(cleaned_raw, weather, season, race, sid, total_laps)
    # Native full lap and weather snapshots preserve provenance for offline rebuild.
    raw.to_parquet(data / "raw" / f"{sid}_laps.parquet", index=False)
    weather.to_parquet(data / "raw" / f"{sid}_weather.parquet", index=False)
    frame.to_parquet(data / "processed" / f"{sid}.parquet", index=False)
    return {
        "session_id": sid, "season": season, "race": race,
        "total_laps": total_laps, "drivers": sorted(frame["driver"].dropna().unique().tolist()),
        "observed_total_laps": total_laps, **distance_reference(sid, root),
        "classification_source": official["source"] if official else "timing_inferred_not_official",
        "classification_source_url": official["source_url"] if official else None,
        "timing_integrity": {"method": "conservative_terminal_placeholder_v1", "removed_rows": removed_rows, "raw_timing_preserved": True},
        "derived_rows": len(frame),
        "supported": True, **source_meta,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "fastf1_version": importlib.metadata.version("fastf1"),
        "telemetry_loaded": False, "raw_rows": len(frame), "clean_rows": int(frame["clean"].sum()),
        "weather_alignment": "last observation at or before lap start (backward asof)",
        "rules_scope": "dry Grand Prix, two dry compounds; inventory and special-event rules unsupported",
    }


def fetch(root: Path = ROOT, archive: bool = False, only: set[int] | None = None, sessions: set[str] | None = None) -> list[dict]:
    data = root / "data"
    for path in (data / "raw", data / "processed", data / "fastf1-cache", root / "reports"):
        path.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(data / "fastf1-cache"))
    records, failures = [], []
    for season, requested_race in MANIFEST:
        sid = session_id(season, requested_race)
        processed = data / "processed" / f"{sid}.parquet"
        meta_file = data / "raw" / f"{sid}_metadata.json"
        if processed.exists() and meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            print(f"CACHE {sid}", flush=True)
        elif (only is not None and season not in only) or (sessions is not None and sid not in sessions):
            continue
        else:
            print(f"FETCH {sid}", flush=True)
            try:
                meta = download_session(root, season, requested_race, sid, archive)
            except Exception as exc:  # one broken archive must not stop the other races
                print(f"FAILED {sid}: {type(exc).__name__}: {exc}", flush=True)
                failures.append({"session_id": sid, "error": f"{type(exc).__name__}: {exc}"})
                continue
            meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"SAVED {sid}: {meta['raw_rows']} rows, {meta['clean_rows']} clean", flush=True)
        frame_for_support = pd.read_parquet(processed)
        supported, reasons = analysis_support(frame_for_support, season, requested_race)
        meta.update(supported=supported, unsupported_reasons=reasons, track=track_key(requested_race),
                    round=ROUNDS[(season, requested_race)], circuit=TRACKS[requested_race]["circuit"],
                    event_name=meta.get("event_name") or TRACKS[requested_race]["event"])
        meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        records.append(meta)
    failure_report = root / "reports" / "fetch_failures.json"
    if failures:
        failure_report.write_text(json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"FAILED {len(failures)} session(s); see {failure_report}", flush=True)
    elif failure_report.exists():
        failure_report.unlink()
    (data / "manifest.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    frames = [pd.read_parquet(data / "processed" / f"{m['session_id']}.parquet") for m in records]
    combined = pd.concat(frames, ignore_index=True)
    combined.to_parquet(data / "events.parquet", index=False)
    combined.loc[combined["clean"]].to_parquet(data / "clean_laps.parquet", index=False)
    with sqlite3.connect(data / "pitwall.sqlite") as connection:
        combined.to_sql("laps", connection, if_exists="replace", index=False)
        connection.execute("CREATE INDEX IF NOT EXISTS laps_lookup ON laps(session_id, driver, lap)")
    quality = []
    for m, frame in zip(records, frames):
        quality.append({**m, "missing_fraction": {k: float(v) for k, v in frame.isna().mean().items()},
                        "compound_counts": frame["compound"].value_counts().to_dict(),
                        "exclusion_counts": {reason: int(frame["exclusion_reasons"].str.contains(reason).sum())
                                             for reason in ("opening_lap", "pit_lap", "non_green", "invalid_timing", "non_dry_compound", "wet_or_unknown_weather", "missing_tyre_age")}})
    (root / "reports" / "data_quality.json").write_text(json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", action="store_true", help="Use explicitly recorded public FastF1-derived archives for missing cached sessions")
    parser.add_argument("--season", type=int, action="append", help="Only download missing races of this season (repeatable); cached races are always kept")
    parser.add_argument("--session", action="append", help="Only download this session id (repeatable), e.g. 2026_qatar_R")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    unknown = set(args.session or []) - {session_id(season, race) for season, race in MANIFEST}
    if unknown:
        parser.error(f"unknown session: {sorted(unknown)}")
    fetch(args.root, args.archive, set(args.season) if args.season else None, set(args.session) if args.session else None)
