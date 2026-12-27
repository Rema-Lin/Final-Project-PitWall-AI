"""Offline official results and conservative lap-integrity repair.

Official final results are DISPLAY / HINDSIGHT ONLY.  Decision code may use the
separate pre-race distance reference, never the final classification or distance.
The original downloaded timing snapshots are retained unchanged.
"""
from __future__ import annotations

import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

OFFICIAL_SOURCES = {
    "2022_japan_R": {"url": "https://www.formula1.com/en/results/2022/races/1134/japan/race-result", "scheduled_laps": 53,
                     "decision_total_laps": 53, "distance_source": "https://www.formula1.com/en/racing/2022/japan"},
    "2023_italy_R": {"url": "https://www.formula1.com/en/results/2023/races/1218/italy/race-result", "scheduled_laps": 53,
                     "decision_total_laps": 51, "distance_source": "https://www.formula1.com/en/racing/2023/italy",
                     "distance_note": "Two additional formation laps reduced the announced racing distance to 51 before the start; valid for completed-lap decisions."},
    "2025_bahrain_R": {"url": "https://www.formula1.com/en/results/2025/races/1257/bahrain/race-result", "scheduled_laps": 57,
                       "decision_total_laps": 57, "distance_source": "https://www.formula1.com/en/racing/2025/bahrain"},
    "2025_saopaulo_R": {"url": "https://www.formula1.com/en/results/2025/races/1273/brazil/race-result", "scheduled_laps": 71,
                       "decision_total_laps": 71, "distance_source": "https://www.formula1.com/en/racing/2025/brazil"},
}

# The four races above were checked by hand (result, penalties and what was known about the
# distance at the start). `scripts.fetch_official_results` adds every other cached race to
# data/official/sources.json: the result page URL, the lap count announced on the event page, and
# a decision distance only when that announced count equals the official completed distance.
REGISTRY_NAME = "sources.json"
ROOT = Path(__file__).resolve().parents[1]
_registry_cache: dict = {}
_classification_cache: dict = {}


def _registry(root: Path | None = None) -> dict:
    path = Path(root or ROOT) / "data" / "official" / REGISTRY_NAME
    if not path.exists():
        return {}
    stamp = (path.stat().st_mtime_ns, path.stat().st_size)
    cached = _registry_cache.get(str(path))
    if cached is None or cached[0] != stamp:
        cached = (stamp, json.loads(path.read_text(encoding="utf-8")))
        _registry_cache[str(path)] = cached
    return cached[1]


def official_source(root: Path | None, session_id: str) -> dict | None:
    """Where a session's official result comes from: hand-checked entry first, then the registry."""
    if session_id in OFFICIAL_SOURCES:
        return OFFICIAL_SOURCES[session_id]
    entry = _registry(root).get(session_id)
    return entry if entry and entry.get("url") else None


def parse_scheduled_laps(html: str) -> int | None:
    """'Number of Laps' on the official event page (announced before the race)."""
    match = re.search(r"Number of Laps\s*(?:<[^>]+>\s*)*(\d{1,3})\b", html)
    return int(match.group(1)) if match else None


# Penalties explicitly reported in the official result page notes.  These are
# already incorporated in official order/time; consumers must NOT add them again.
PENALTIES = {
    "2022_japan_R": {"LEC": 5, "GAS": 20},
    "2023_italy_R": {"RUS": 5, "PIA": 5, "HAM": 5, "SAR": 5},
    "2025_bahrain_R": {"LAW": 15, "DOO": 5},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _ResultTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_table = False
        self.row = self.cell = None
        self.rows = []
        self.text = []
        self.ignore = 0
        self.after_table = False
        self.after_table_text = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.ignore += 1
        if tag == "table":
            self.in_table = True
        if self.in_table and tag == "tr":
            self.row = []
        if self.in_table and tag in {"td", "th"}:
            self.cell = []

    def handle_data(self, data):
        if not self.ignore:
            self.text.append(data)
            if self.after_table:
                self.after_table_text.append(data)
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.ignore = max(0, self.ignore - 1)
        if tag in {"td", "th"} and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        if tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None
        if tag == "table":
            self.in_table = False
            self.after_table = True


def parse_official_results(html: str, session_id: str) -> dict:
    """Parse the official result table, including NC/DNS/DSQ without inventing laps."""
    parser = _ResultTable()
    parser.feed(html)
    rows = []
    for cells in parser.rows:
        if len(cells) != 7 or not cells[1].isdigit():
            continue
        position, number, name, team, laps, status, points = cells
        driver = re.search(r"([A-Z]{3})$", name)
        if not driver:
            raise ValueError("official_classification_invalid: driver abbreviation missing")
        code = driver.group(1)
        finished = status not in {"DNF", "DNS", "DSQ", "DQ"}
        rows.append({
            "driver": code, "driver_number": number,
            "driver_name": name[:-3].replace("\xa0", " ").strip(), "team": team,
            "official_order": len(rows) + 1,
            "position": int(position) if position.isdigit() else None,
            "position_text": position, "laps_completed": int(laps) if laps.isdigit() else None,
            "finished": finished, "classified": position.isdigit(),
            "status": status, "points": float(points),
            "penalty_s": PENALTIES.get(session_id, {}).get(code),
            "penalty_detail_status": "reported_in_official_result_notes" if code in PENALTIES.get(session_id, {}) else "not_separately_recorded",
            "penalties_included_in_result": True,
        })
    if len(rows) < 2 or len({r["driver"] for r in rows}) != len(rows):
        raise ValueError("official_classification_invalid: empty or duplicate result")
    # The page can list a car disqualified after the flag where it crossed the line (2024 Belgium:
    # Russell, "DQ", in the first row). Classified cars come first by position; the rest keep page order.
    rows.sort(key=lambda r: (not r["classified"], r["position"] if r["classified"] else 0))
    for order, row in enumerate(rows, 1):
        row["official_order"] = order
    text = " ".join(parser.after_table_text).replace("\xa0", " ").split("OUR PARTNERS", 1)[0].strip()
    return {"rows": rows, "observed_total_laps": max(r["laps_completed"] or 0 for r in rows),
            "notes": text if "received" in text or "disqualified" in text else ""}


def build_official_snapshot(root: Path, session_id: str, fetched_at_utc: str) -> dict:
    source = official_source(root, session_id)
    if source is None:
        raise ValueError(f"official_source_not_configured: {session_id}")
    directory = Path(root) / "data" / "official"
    path = directory / f"{session_id}.html"
    snapshot = {"session_id": session_id, "source": "Formula 1 official final race result",
                "source_url": source["url"], "source_file": path.name,
                "source_sha256": sha256(path), "fetched_at_utc": fetched_at_utc,
                "usage": "historical_display_and_hindsight_only", **parse_official_results(path.read_text(encoding="utf-8"), session_id)}
    (directory / f"{session_id}.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return snapshot


def load_classification(root: Path, session_id: str) -> dict | None:
    """Read a cached, source-checked final result. No network or decision-time access."""
    directory = Path(root) / "data" / "official"
    path = directory / f"{session_id}.json"
    if not path.exists():
        return None
    html = directory / f"{session_id}.html"
    # The page is re-parsed and its hash checked once per file version, not on every call.
    stamp = tuple((f.stat().st_mtime_ns, f.stat().st_size) for f in (path, html) if f.exists())
    cached = _classification_cache.get(str(path))
    if cached is not None and cached[0] == stamp:
        return cached[1]
    result = json.loads(path.read_text(encoding="utf-8"))
    expected = official_source(root, session_id)
    if expected is None or result.get("source_url") != expected["url"] or result.get("source_file") != f"{session_id}.html":
        raise ValueError("official_classification_integrity: unexpected source reference")
    if result["session_id"] != session_id:
        raise ValueError("official_classification_integrity: source or session mismatch")
    # The downloaded page is not published with the project; where it is present, the result must match it.
    if html.exists():
        if sha256(html) != result["source_sha256"]:
            raise ValueError("official_classification_integrity: source or session mismatch")
        parsed = parse_official_results(html.read_text(encoding="utf-8"), session_id)
        if any(result[key] != parsed[key] for key in ("rows", "observed_total_laps", "notes")):
            raise ValueError("official_classification_integrity: normalized result differs from source")
    _classification_cache[str(path)] = (stamp, result)
    return result


def distance_reference(session_id: str, root: Path | None = None) -> dict:
    """Only pre-race/at-start facts. Never obtains the final result snapshot.

    Registry races carry the lap count announced on the event page. It becomes the decision
    distance only where `scripts.fetch_official_results` found it equal to the official completed
    distance; a shortened or extended race stays unverified until it is checked by hand.
    """
    reference = OFFICIAL_SOURCES.get(session_id)
    if reference is not None:
        return {key: value for key, value in reference.items() if key != "url"} | {"distance_verified": True}
    entry = _registry(root).get(session_id)
    if entry is None:
        return {"scheduled_laps": None, "decision_total_laps": None,
                "distance_verified": False, "distance_source": None}
    decision = entry.get("decision_total_laps")
    return {"scheduled_laps": entry.get("scheduled_laps"), "decision_total_laps": decision,
            "distance_source": entry.get("distance_source"), "distance_verified": decision is not None,
            "distance_basis": entry.get("distance_basis")}


def announced_laps(meta: dict, root: Path | None = None) -> int:
    """Race distance as known before the finish. A race that was cut short keeps its announced distance."""
    distance = distance_reference(meta["session_id"], root)
    return int(distance["decision_total_laps"] or distance["scheduled_laps"] or meta["total_laps"])


def clean_incomplete_tail(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Remove unsupported trailing timing placeholders, retaining real event rows.

    A missing lap time alone is insufficient: incomplete pit entries, red-flag
    rows and entirely untimed drivers are retained. Only an unpositioned,
    non-pit, non-red terminal row AFTER a positively timed lap is excluded.
    """
    result = frame.copy()
    native = "Driver" in result
    driver, lap, timing, position = ("Driver", "LapNumber", "LapTime", "Position") if native else ("driver", "lap", "lap_time_s", "position")
    times = result[timing].dt.total_seconds() if pd.api.types.is_timedelta64_dtype(result[timing]) else pd.to_numeric(result[timing], errors="coerce")
    remove, records = [], []
    for code, group in result.groupby(driver, sort=False):
        valid = group.loc[times.loc[group.index].gt(0)]
        if valid.empty:
            continue
        last_timed = int(valid[lap].max())
        for index, row in group.loc[group[lap].gt(last_timed)].iterrows():
            has_position = pd.notna(row.get(position))
            pit = (pd.notna(row.get("PitInTime")) or pd.notna(row.get("PitOutTime"))) if native else (bool(row.get("pit_in", False)) or bool(row.get("pit_out", False)))
            status = str(row.get("TrackStatus" if native else "track_status", ""))
            if not has_position and not pit and "5" not in status and not times.loc[[index]].gt(0).iloc[0]:
                remove.append(index)
                records.append({"driver": str(code), "lap": int(row[lap]), "reason": "untimed_unpositioned_nonpit_terminal_placeholder"})
    return result.drop(index=remove).reset_index(drop=True), records


def observed_laps(frame: pd.DataFrame) -> int:
    """Completed distance from positive lap times, independent of orphan counters."""
    native = "LapNumber" in frame
    lap, time = ("LapNumber", "LapTime") if native else ("lap", "lap_time_s")
    values = frame[time].dt.total_seconds() if pd.api.types.is_timedelta64_dtype(frame[time]) else pd.to_numeric(frame[time], errors="coerce")
    valid = pd.to_numeric(frame.loc[values.gt(0), lap], errors="coerce").dropna()
    if valid.empty:
        raise ValueError("race_distance_unavailable: no positively timed laps")
    return int(valid.max())
