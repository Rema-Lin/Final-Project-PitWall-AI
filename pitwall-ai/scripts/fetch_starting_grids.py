"""Download the official starting grid of every cached Grand Prix (display only).

The page sits next to the official result page on formula1.com (public, no login) and lists the cars
in the order they lined up, grid penalties included. Only the replay uses it: decision tools and the
AI assistant never read `data/starting_grids.json`.

Only missing races are downloaded; `--refresh` downloads all of them again.

    python -X utf8 -m scripts.fetch_starting_grids
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from data_pipeline.classification import _ResultTable, official_source
from scripts.fetch_official_results import ROOT, _get, _session

NAME = "starting_grids.json"


def parse_grid(html: str) -> list[str]:
    """Driver codes in the order the page lists them. Raises when the table does not look like a grid.

    Row order is used, not the printed number: a withdrawn car or a pit-lane starter can share a number
    with the next car (2025 Spain, 2024 Great Britain). Sprint weekends of 2022 have no time column.
    """
    parser = _ResultTable()
    parser.feed(html)
    order = []
    for cells in parser.rows:
        code = re.search(r"([A-Z]{3})$", cells[2]) if len(cells) in {4, 5} and cells[1].isdigit() else None
        if code:
            order.append(code.group(1))
    if len(order) < 10 or len(set(order)) != len(order):
        raise ValueError("empty, short or duplicate starting grid")
    return order


def fetch(session, root: Path, sid: str) -> dict:
    url = official_source(root, sid)["url"].replace("/race-result", "/starting-grid")
    raw = _get(session, url)
    return {"source_url": url, "source_sha256": hashlib.sha256(raw).hexdigest(),
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(), "order": parse_grid(raw.decode("utf-8", "replace"))}


def run(root: Path = ROOT, refresh: bool = False) -> dict:
    path = root / "data" / NAME
    grids = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    wanted = [m["session_id"] for m in manifest if refresh or m["session_id"] not in grids]
    failed = {}
    if wanted:
        session = _session()
        with ThreadPoolExecutor(4) as pool:
            jobs = {sid: pool.submit(fetch, session, root, sid) for sid in wanted}
        for sid, job in jobs.items():
            try:
                grids[sid] = job.result()
            except Exception as exc:  # noqa: BLE001 - keep going; the summary lists what failed
                failed[sid] = f"{type(exc).__name__}: {exc}"[:200]
        path.write_text(json.dumps(grids, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"races": len(grids), "downloaded": len(wanted) - len(failed), "failed": failed}, ensure_ascii=False, indent=1))
    return grids


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--refresh", action="store_true", help="download every page again")
    run(refresh=options.parse_args().refresh)
