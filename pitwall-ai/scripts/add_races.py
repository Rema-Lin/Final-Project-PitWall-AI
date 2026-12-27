"""Add newly downloaded races to the main data, or leave them out when their data have gaps.

New races are downloaded into their own folder first (see data_pipeline/fetch.py --root) so they can
be scored blind before anything else sees them. This script then

1. applies data_pipeline.completeness to each race: one gap leaves the whole race out, nothing is filled in;
2. copies the complete ones into data/ (files that already exist are never overwritten);
3. rebuilds the tables, official-result report, team list, default decision laps and cross-race statistics;
4. writes what was added, what was left out and why to reports/season_2026_update.json.

    python -m scripts.add_races --source data/holdout_2026
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from data_pipeline import fetch
from data_pipeline.completeness import check_all
from data_pipeline.strategy_scope import EVENT_RULES

ROOT = Path(__file__).resolve().parents[1]


def copy_race(source: Path, sid: str) -> list[str]:
    files = [f"data/processed/{sid}.parquet", f"data/official/{sid}.html", f"data/official/{sid}.json",
             *(f"data/raw/{sid}_{part}" for part in ("laps.parquet", "weather.parquet", "metadata.json"))]
    files += [p.relative_to(source).as_posix() for p in sorted((source / "data/raw" / f"{sid}_archive").iterdir())]
    copied = []
    for name in files:
        target = ROOT / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, target)
            copied.append(name)
    registry = ROOT / "data/official/sources.json"
    known = json.loads(registry.read_text(encoding="utf-8"))
    if sid not in known:
        known[sid] = json.loads((source / "data/official/sources.json").read_text(encoding="utf-8"))[sid]
        registry.write_text(json.dumps(known, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return copied


def main(source: Path) -> dict:
    from data_pipeline import history_query
    from scripts import build_teams, fetch_official_results, fetch_race_control, fetch_starting_grids, refresh_scope, repair_race_data
    digest = lambda sid: hashlib.sha256((ROOT / "data/processed" / f"{sid}.parquet").read_bytes()).hexdigest()
    before = {m["session_id"]: digest(m["session_id"]) for m in json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))}
    checks = check_all(source)
    added = [c["session_id"] for c in checks if c["included"]]
    listed = {fetch.session_id(season, race) for season, race in fetch.MANIFEST}
    wrong = [c["session_id"] for c in checks if c["included"] != (c["session_id"] in listed)]
    if wrong:
        raise SystemExit(f"fetch.LEFT_OUT 與檢查結果不一致，先修正：{wrong}")
    for sid in added:
        copy_race(source, sid)
    fetch.fetch(ROOT, archive=True, sessions=set(added))
    if added:
        repair_race_data.repair(ROOT, added)
    fetch_race_control.main(ROOT)
    fetch_official_results.run(ROOT)
    fetch_starting_grids.run(ROOT)
    build_teams.main()
    refresh_scope.main()
    history_query.build(ROOT)
    changed = [sid for sid, value in before.items() if digest(sid) != value]
    report = {"updated_at_utc": datetime.now(timezone.utc).isoformat(), "source": source.as_posix(),
              "rule": "一項不合格就整場不收，不推估、不補值；規則見 data_pipeline/completeness.py",
              "added": [{**c, "event_rule": EVENT_RULES.get(c["session_id"])} for c in checks if c["included"]],
              "left_out": [c for c in checks if not c["included"]],
              "races_before": len(before), "races_now": len(fetch.MANIFEST), "existing_races_changed": changed,
              "used_for_training": False}
    (ROOT / "reports/season_2026_update.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"added": added, "left_out": {c["session_id"]: c["problems"] for c in report["left_out"]},
                      "races_now": report["races_now"], "existing_races_changed": changed}, ensure_ascii=False, indent=1))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    main(parser.parse_args().source)
