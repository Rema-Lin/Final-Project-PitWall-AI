"""Download each race's race-control messages (rcm.json) from the same public archive as its laps.

Stored next to the lap snapshots as data/raw/<session>_archive/rcm.json; URL and SHA-256 are recorded in
data/raw/<session>_archive/race_control_provenance.json. Missing files are listed in
reports/race_control_fetch.json and the replay falls back to lap-level track status for those races.

Run: python -m scripts.fetch_race_control
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import requests

from data_pipeline.fetch import TRACKS

ROOT = Path(__file__).resolve().parents[1]


def bases(meta: dict, archive: Path) -> list[str]:
    """Candidate race folders: the one the laps came from first, then both public repositories."""
    out = []
    provenance = archive / "provenance.json"
    if provenance.exists():
        for item in json.loads(provenance.read_text(encoding="utf-8")).get("files", []):
            if item["file"] == "drivers.json":
                out.append(item["url"].rsplit("/", 1)[0] + "/")
    event = urllib.parse.quote(TRACKS[meta["race"]]["event"]) if meta["race"] in TRACKS else None
    if event:
        for repo in (f"TracingInsights-Archive/{meta['season']}", f"TracingInsights/{meta['season']}"):
            out.append(f"https://raw.githubusercontent.com/{repo}/main/{event}/Race/")
    return list(dict.fromkeys(out))


def main(root: Path = ROOT):
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    results = []
    for meta in manifest:
        sid = meta["session_id"]
        archive = root / "data" / "raw" / f"{sid}_archive"
        archive.mkdir(parents=True, exist_ok=True)
        target = archive / "rcm.json"
        if target.exists():
            results.append({"session_id": sid, "status": "cached"}); continue
        for base in bases(meta, archive):
            response = requests.get(base + "rcm.json", timeout=30)
            if response.ok:
                json.loads(response.content)  # must be valid JSON
                target.write_bytes(response.content)
                (archive / "race_control_provenance.json").write_text(json.dumps({
                    "url": base + "rcm.json", "sha256": hashlib.sha256(response.content).hexdigest(),
                    "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                    "note": "FastF1-derived race control messages (UTC wall clock) from the public TracingInsights archive."}, indent=2), encoding="utf-8")
                results.append({"session_id": sid, "status": "downloaded", "url": base + "rcm.json"})
                break
        else:
            results.append({"session_id": sid, "status": "missing"})
        print(sid, results[-1]["status"], flush=True)
    report = {"sessions": len(results), "missing": [r["session_id"] for r in results if r["status"] == "missing"], "results": results}
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports" / "race_control_fetch.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("sessions", "missing")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    main(parser.parse_args().root)
