"""Download and cross-check the official final result of every cached Grand Prix.

For each race in `data/manifest.json`:

1. find its official result page from the season listing on formula1.com (public pages, no login);
2. keep the raw page in `data/official/<session>.html` and its parsed, hash-checked snapshot in
   `<session>.json` (same format and integrity rules as the first four reference races);
3. read the announced lap count from the event page (a pre-race fact) and record it in
   `data/official/sources.json`. The decision distance is marked verified only when the announced
   count equals the official completed distance; shortened races stay unverified until someone
   checks what was known at the start (e.g. 2023 Italy: two extra formation laps, 51 known at the start);
4. compare the official result with the order inferred from timing and write
   `reports/official_results/`.

Offline by default: only missing pages are downloaded with `--download`; `--refresh` re-downloads.
Official results are display / hindsight only and are never given to decision tools.

    python -m scripts.fetch_official_results --download
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from data_pipeline.classification import (OFFICIAL_SOURCES, REGISTRY_NAME, build_official_snapshot, clean_incomplete_tail,
                                          load_classification, parse_scheduled_laps, sha256)

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://www.formula1.com"
# formula1.com names two events after the country; the cache uses the Grand Prix name.
ALIASES = {"mexico": "mexicocity", "brazil": "saopaulo"}
# Season-specific names: two Spanish races in 2026, and the 2026 Bahrain Grand Prix that the cache
# stores under its relocated venue. A wrong pairing shows up as a result/timing mismatch in the report.
SEASON_ALIASES = {(2026, "barcelonacatalunya"): "barcelona", (2026, "spain"): "madrid", (2026, "bahrain"): "kualalumpur"}
# The event pages use a different spelling from the result pages for these two.
EVENT_SLUGS = {"emilia-romagna": "emiliaromagna", "abu-dhabi": "united-arab-emirates"}
PAUSE_S = 0.4


def _session():
    import requests
    import truststore
    truststore.inject_into_ssl()
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (research; official result cross-check)"
    return session


def _get(session, url: str) -> bytes:
    for attempt in range(3):
        try:
            response = session.get(url, timeout=30)
            response.raise_for_status()
            time.sleep(PAUSE_S)
            return response.content
        except Exception:  # noqa: BLE001 - retry any transport error, then report it
            if attempt == 2:
                raise
            time.sleep(2 + 3 * attempt)


def discover(session, seasons, manifest) -> tuple[dict, list]:
    """session_id -> official result / event URLs, from each season's listing page."""
    known = {m["session_id"] for m in manifest}
    found, unmatched = {}, []
    for season in seasons:
        html = _get(session, f"{BASE}/en/results/{season}/races").decode("utf-8", "replace")
        for race_id, slug in sorted(set(re.findall(rf"/en/results/{season}/races/(\d+)/([a-z0-9-]+)/race-result", html))):
            key = slug.replace("-", "")
            sid = f"{season}_{SEASON_ALIASES.get((season, key), ALIASES.get(key, key))}_R"
            if sid in known:
                found[sid] = {"url": f"{BASE}/en/results/{season}/races/{race_id}/{slug}/race-result",
                              "distance_source": f"{BASE}/en/racing/{season}/{EVENT_SLUGS.get(slug, slug)}"}
            else:
                unmatched.append({"season": season, "slug": slug, "race_id": race_id})
    return found, unmatched


def timing_order(frame: pd.DataFrame, total: int) -> dict:
    """Finish order inferred from timing alone (the rule of FieldSimulator._actual_future)."""
    finish_time = frame.loc[frame["lap"] == total, "lap_end_s"].min()
    last = {}
    for driver, group in frame.groupby("driver"):
        final = group.sort_values("lap").iloc[-1]
        finished = int(final["lap"]) >= total or float(final["lap_end_s"]) >= float(finish_time) - 1.0
        last[str(driver)] = (int(final["lap"]), float(final["lap_end_s"]), bool(finished))
    order = sorted(last, key=lambda d: (not last[d][2], -last[d][0], last[d][1]))
    return {"order": order, "last": last}


def compare(root: Path, meta: dict, official: dict) -> dict:
    sid = meta["session_id"]
    frame = pd.read_parquet(root / "data" / "processed" / f"{sid}.parquet")
    _, removable = clean_incomplete_tail(frame)
    timing = timing_order(frame, int(meta["total_laps"]))
    rows = {r["driver"]: r for r in official["rows"]}
    classified = [r["driver"] for r in official["rows"] if r["classified"]]
    timing_finishers = [d for d in timing["order"] if timing["last"][d][2]]
    official_running = [r["driver"] for r in official["rows"] if r["finished"]]
    shared = [d for d in classified if d in timing["last"]]
    timing_rank = {d: i for i, d in enumerate(d for d in timing["order"] if d in shared)}
    moved = [d for i, d in enumerate(shared) if timing_rank[d] != i]
    lap_differences = [{"driver": d, "official": rows[d]["laps_completed"], "timing": timing["last"][d][0]}
                       for d in rows if d in timing["last"] and rows[d]["laps_completed"] is not None
                       and rows[d]["laps_completed"] != timing["last"][d][0]]
    return {"session_id": sid, "season": int(meta["season"]), "race": meta["race"],
            "official_total_laps": official["observed_total_laps"], "cached_total_laps": int(meta["total_laps"]),
            "total_laps_match": official["observed_total_laps"] == int(meta["total_laps"]),
            "official_cars": len(rows), "timing_cars": len(timing["last"]),
            "cars_only_in_official": sorted(set(rows) - set(timing["last"])),
            "cars_only_in_timing": sorted(set(timing["last"]) - set(rows)),
            "winner_match": bool(classified and timing["order"] and classified[0] == timing["order"][0]),
            "top10_match": classified[:10] == [d for d in timing["order"] if d in rows][:10],
            "classified_order_match": not moved, "classified_cars_in_different_place": moved,
            "finisher_set_match": set(official_running) == set(timing_finishers),
            "finished_only_in_official": sorted(set(official_running) - set(timing_finishers)),
            "finished_only_in_timing": sorted(set(timing_finishers) - set(official_running)),
            "laps_completed_differences": lap_differences,
            "not_classified": [f"{r['driver']}:{r['status']}" for r in official["rows"] if not r["classified"]],
            "official_notes": official["notes"],
            "terminal_placeholder_rows_repair_would_remove": len(removable)}


def run(root: Path = ROOT, download: bool = False, refresh: bool = False) -> dict:
    root = Path(root)
    directory = root / "data" / "official"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    registry_path = directory / REGISTRY_NAME
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else {}
    unmatched, errors = [], []
    if download or refresh:
        session = _session()
        found, unmatched = discover(session, sorted({int(m["season"]) for m in manifest}), manifest)
        for sid, links in sorted(found.items()):
            entry = registry.get(sid, {})
            entry.update(url=OFFICIAL_SOURCES.get(sid, links)["url"], distance_source=links["distance_source"])
            page = directory / f"{sid}.html"
            try:
                if refresh or not page.exists():
                    page.write_bytes(_get(session, entry["url"]))
                    (directory / f"{sid}.json").unlink(missing_ok=True)
                if refresh or "scheduled_laps" not in entry:
                    raw = _get(session, entry["distance_source"])
                    entry.update(scheduled_laps=parse_scheduled_laps(raw.decode("utf-8", "replace")),
                                 distance_page_sha256=__import__("hashlib").sha256(raw).hexdigest(),
                                 distance_fetched_at_utc=datetime.now(timezone.utc).isoformat())
            except Exception as exc:  # noqa: BLE001 - keep going; the report lists what failed
                errors.append({"session_id": sid, "error": f"{type(exc).__name__}: {exc}"[:200]})
            registry[sid] = entry
            registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            print(f"fetched {sid}", flush=True)
    # Snapshots are (re)built from the stored pages only; nothing below needs the network.
    races = []
    for meta in manifest:
        sid = meta["session_id"]
        page = directory / f"{sid}.html"
        if sid not in registry and sid not in OFFICIAL_SOURCES:
            races.append({"session_id": sid, "season": int(meta["season"]), "race": meta["race"], "status": "no_official_page_found"})
            continue
        if not page.exists() and not page.with_suffix(".json").exists():
            races.append({"session_id": sid, "season": int(meta["season"]), "race": meta["race"], "status": "page_not_downloaded"})
            continue
        try:
            if not (directory / f"{sid}.json").exists():
                build_official_snapshot(root, sid, datetime.fromtimestamp(page.stat().st_mtime, timezone.utc).isoformat())
            official = load_classification(root, sid)
            record = compare(root, meta, official)
        except Exception as exc:  # noqa: BLE001
            (directory / f"{sid}.json").unlink(missing_ok=True)
            races.append({"session_id": sid, "season": int(meta["season"]), "race": meta["race"],
                          "status": "official_page_not_usable", "error": f"{type(exc).__name__}: {exc}"[:200]})
            continue
        entry = registry.setdefault(sid, {})
        scheduled = OFFICIAL_SOURCES.get(sid, entry).get("scheduled_laps")
        if sid in OFFICIAL_SOURCES:
            decision, basis = OFFICIAL_SOURCES[sid]["decision_total_laps"], "checked_by_hand"
        elif scheduled is not None and scheduled == official["observed_total_laps"]:
            decision, basis = scheduled, "announced_laps_equal_official_distance"
        else:
            decision, basis = None, ("announced_laps_missing" if scheduled is None else "race_shortened_or_extended_needs_manual_check")
        entry.update(decision_total_laps=decision, distance_basis=basis)
        record.update(status="verified", scheduled_laps=scheduled, decision_total_laps=decision, distance_basis=basis,
                      distance_verified=decision is not None)
        races.append(record)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    verified = [r for r in races if r["status"] == "verified"]
    summary = {"races_in_cache": len(manifest), "official_result_verified": len(verified),
               "not_verified": [{"session_id": r["session_id"], "status": r["status"], "error": r.get("error")} for r in races if r["status"] != "verified"],
               "total_laps_match": sum(r["total_laps_match"] for r in verified),
               "winner_match": sum(r["winner_match"] for r in verified),
               "top10_match": sum(r["top10_match"] for r in verified),
               "classified_order_match": sum(r["classified_order_match"] for r in verified),
               "finisher_set_match": sum(r["finisher_set_match"] for r in verified),
               "distance_verified": sum(r["distance_verified"] for r in verified),
               "distance_needs_manual_check": [r["session_id"] for r in verified if not r["distance_verified"]],
               "races_where_repair_would_remove_rows": [r["session_id"] for r in verified if r["terminal_placeholder_rows_repair_would_remove"]]}
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "summary": summary,
              "unmatched_official_listing_entries": unmatched, "download_errors": errors, "races": races,
              "usage": "historical display and hindsight scoring only; decision tools never read final results",
              "definitions": {"timing_order": "finishers first, then laps completed, then time of the last lap (as the hindsight replay did before official results)",
                              "classified_order_match": "the officially classified cars appear in the same relative order in the timing-inferred order",
                              "distance_verified": "the lap count announced on the event page equals the official completed distance, or the race was checked by hand"}}
    out = root / "reports" / "official_results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "official_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "OFFICIAL_RESULTS.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    return report


def markdown(report: dict) -> str:
    s = report["summary"]
    verified = [r for r in report["races"] if r["status"] == "verified"]
    n = len(verified)
    lines = [
        "# 官方最終賽果核對",
        "",
        "由 `python -m scripts.fetch_official_results` 產生。官方賽果只用於歷史顯示與賽後評分，決策工具不讀取。",
        "",
        "## 範圍",
        "",
        f"- 快取中的正賽 {s['races_in_cache']} 場，其中 {n} 場已有 Formula 1 官方賽果頁的原始檔、SHA-256 與結構化結果（原本 4 場）。",
        f"- 賽前公告圈數與官方完成圈數相同、或已人工核對的有 {s['distance_verified']} 場，決策距離標為已核對；"
        f"其餘 {len(s['distance_needs_manual_check'])} 場維持未核對。",
        "",
        "## 官方賽果與計時推算的比較",
        "",
        "「計時推算」是沒有官方賽果時的做法：完賽者在前，再依完成圈數、最後一圈的時間排序。",
        "",
        "| 項目 | 一致場數 |",
        "| --- | ---: |",
        f"| 完成圈數 | {s['total_laps_match']}／{n} |",
        f"| 冠軍 | {s['winner_match']}／{n} |",
        f"| 前十名順序 | {s['top10_match']}／{n} |",
        f"| 所有列入名次車輛的順序 | {s['classified_order_match']}／{n} |",
        f"| 完賽車輛名單 | {s['finisher_set_match']}／{n} |",
        "",
        "名次不一致多半來自賽後加秒、取消資格，或計時把被套圈的車排錯；這些場次現在改用官方順序顯示與評分。",
        "",
        "## 與計時推算不一致的場次",
        "",
        "| 場次 | 完成圈數（官方／快取） | 前十名 | 名次不同的車 | 完賽名單差異 | 未列入名次 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in verified:
        if r["total_laps_match"] and r["classified_order_match"] and r["finisher_set_match"]:
            continue
        finish = "、".join([f"官方完賽：{d}" for d in r["finished_only_in_official"]] + [f"計時完賽：{d}" for d in r["finished_only_in_timing"]]) or "—"
        lines.append(f"| {r['session_id']} | {r['official_total_laps']}／{r['cached_total_laps']}{'' if r['total_laps_match'] else ' ⚠'} | "
                     f"{'一致' if r['top10_match'] else '不同'} | {'、'.join(r['classified_cars_in_different_place']) or '—'} | {finish} | "
                     f"{'、'.join(r['not_classified']) or '—'} |")
    lines += ["", "## 決策距離尚未核對的場次", ""]
    pending = [r for r in verified if not r["distance_verified"]]
    if pending:
        lines += ["賽前公告圈數與官方完成圈數不同（縮短、延長或缺資料）。開賽當下車隊知道的距離需要逐場人工確認，"
                  "在那之前決策工具沿用快取的實際完成圈數，並在輸出中標示距離未核對。", "",
                  "| 場次 | 賽前公告圈數 | 官方完成圈數 |", "| --- | ---: | ---: |"]
        lines += [f"| {r['session_id']} | {r['scheduled_laps'] if r['scheduled_laps'] is not None else '讀不到'} | {r['official_total_laps']} |" for r in pending]
    else:
        lines.append("沒有。")
    lines += ["", "## 沒有核對成功的場次", ""]
    if s["not_verified"]:
        lines += [f"- {item['session_id']}：{item['status']}" + (f"（{item['error']}）" if item.get("error") else "") for item in s["not_verified"]]
    else:
        lines.append("沒有。")
    if report["unmatched_official_listing_entries"]:
        lines += ["", "官方列表中有、快取裡沒有的賽事：" + "、".join(f"{x['season']} {x['slug']}" for x in report["unmatched_official_listing_entries"]) + "。"]
    removable = s["races_where_repair_would_remove_rows"]
    lines += ["", "## 對既有資料的影響", "",
              f"- 這一步沒有改動計時資料、模型或回測報告。`scripts.repair_race_data` 若套用到全部場次，會在 {len(removable)} 場移除尾端的空白計時列"
              + (f"（{'、'.join(removable)}）" if removable else "") + "。",
              "- 賽後檢討與歷史重現回測的名次現在以官方順序為準；既有的回測報告是用計時推算的順序算的，重跑後名次誤差會略有不同。",
              "- 官方頁附註中的個別加秒沒有逐場整理（`penalty_s` 只有原本 4 場有值）；官方名次與時間已包含處分。", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--download", action="store_true", help="download pages that are not cached yet")
    parser.add_argument("--refresh", action="store_true", help="download every page again")
    arguments = parser.parse_args()
    run(arguments.root, arguments.download, arguments.refresh)
