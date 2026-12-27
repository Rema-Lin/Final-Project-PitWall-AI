"""Repair cached race timing and cache official results without retraining models.

Default operation is offline and idempotent.  Original raw timing files remain
unchanged.  --refresh-official explicitly downloads the configured public pages.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from data_pipeline.classification import (OFFICIAL_SOURCES, build_official_snapshot,
    clean_incomplete_tail, distance_reference, load_classification, observed_laps, official_source, sha256)

ROOT = Path(__file__).resolve().parents[1]


def repair(root: Path = ROOT, sessions: list[str] | None = None, *, refresh_official: bool = False) -> dict:
    root = Path(root)
    selected = set(sessions or OFFICIAL_SOURCES)
    data = root / "data"
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = []
    for meta in manifest:
        sid = meta["session_id"]
        if sid not in selected:
            continue
        source_file = data / "official" / f"{sid}.html"
        if refresh_official:
            source = official_source(root, sid)
            if source is None:
                raise ValueError(f"official_source_not_configured: {sid}")
            import requests
            import truststore
            truststore.inject_into_ssl()
            response = requests.get(source["url"], timeout=30)
            response.raise_for_status()
            source_file.parent.mkdir(parents=True, exist_ok=True)
            source_file.write_bytes(response.content)
        json_file = source_file.with_suffix(".json")
        if source_file.exists() and (refresh_official or not json_file.exists()):
            build_official_snapshot(root, sid, datetime.fromtimestamp(source_file.stat().st_mtime, timezone.utc).isoformat())
        official = load_classification(root, sid)
        path = data / "processed" / f"{sid}.parquet"
        frame = pd.read_parquet(path)
        before = sha256(path)
        cleaned, removed = clean_incomplete_tail(frame)
        total = official["observed_total_laps"] if official else observed_laps(cleaned)
        cleaned["total_laps"] = total
        cleaned["race_progress"] = cleaned["lap"] / total
        changed = not cleaned.equals(frame)
        if changed:
            cleaned.to_parquet(path, index=False)
        # Record final distance separately; decision code must use the distance reference.
        meta.update(total_laps=total, observed_total_laps=total, **distance_reference(sid, root),
                    classification_source=official["source"] if official else "timing_inferred_not_official",
                    classification_source_url=official["source_url"] if official else None,
                    derived_rows=len(cleaned), clean_rows=int(cleaned["clean"].sum()))
        prior = meta.get("timing_integrity", {}).get("removed_rows", [])
        known = {(r["driver"], r["lap"]): r for r in prior + removed}
        meta["timing_integrity"] = {"method": "conservative_terminal_placeholder_v1", "removed_rows": list(known.values()),
                                    "raw_timing_preserved": True}
        metadata_path = data / "raw" / f"{sid}_metadata.json"
        metadata_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        records.append({"session_id": sid, "changed": changed, "removed_this_run": removed,
                        "observed_total_laps": total, "scheduled_laps": meta["scheduled_laps"],
                        "decision_total_laps": meta["decision_total_laps"], "official_verified": official is not None,
                        "processed_sha256_before": before, "processed_sha256_after": sha256(path)})
    missing = selected - {r["session_id"] for r in records}
    if missing:
        raise ValueError(f"unknown_session: {sorted(missing)}")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Rebuild every derivative from the same repaired processed snapshots, preventing
    # the app, training table and SQLite from seeing different versions of Japan.
    combined = pd.concat([pd.read_parquet(data / "processed" / f"{m['session_id']}.parquet") for m in manifest], ignore_index=True)
    combined.to_parquet(data / "events.parquet", index=False)
    combined.loc[combined["clean"]].to_parquet(data / "clean_laps.parquet", index=False)
    with sqlite3.connect(data / "pitwall.sqlite") as connection:
        combined.to_sql("laps", connection, if_exists="replace", index=False)
        connection.execute("CREATE INDEX IF NOT EXISTS laps_lookup ON laps(session_id, driver, lap)")
    quality_path = root / "reports" / "data_quality.json"
    if quality_path.exists():
        quality = json.loads(quality_path.read_text(encoding="utf-8"))
        by_id = {m["session_id"]: m for m in manifest}
        for entry in quality:
            sid = entry["session_id"]
            if sid in selected:
                entry.update(by_id[sid])
                subset = combined.loc[combined["session_id"].eq(sid)]
                entry.update(missing_fraction={k: float(v) for k, v in subset.isna().mean().items()},
                             compound_counts=subset["compound"].value_counts().to_dict(),
                             exclusion_counts={reason: int(subset["exclusion_reasons"].str.contains(reason).sum()) for reason in entry.get("exclusion_counts", {})})
        quality_path.write_text(json.dumps(quality, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {"version": "race-integrity-v1", "sessions": records, "raw_timing_preserved": True,
              "models_retrained": False, "note": "Existing model/backtest reports predate repaired data; no accuracy claim is recomputed by this repair."}
    report_path = root / "reports" / "race_data_repair.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--session", action="append", help="Repair only this cached session; repeatable (default: four verified reference races)")
    parser.add_argument("--refresh-official", action="store_true")
    args = parser.parse_args()
    print(json.dumps(repair(args.root, args.session, refresh_official=args.refresh_official), ensure_ascii=False, indent=2))
