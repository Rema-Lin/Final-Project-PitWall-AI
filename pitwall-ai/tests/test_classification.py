"""Official final results, incomplete counters and reproducible offline repair."""
import json
import shutil
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from data_pipeline.classification import (clean_incomplete_tail, distance_reference,
    load_classification, observed_laps, parse_official_results, parse_scheduled_laps)
from scripts.repair_race_data import repair

ROOT = Path(__file__).resolve().parents[1]


def test_official_japan_final_result_and_penalties():
    result = load_classification(ROOT, "2022_japan_R")
    assert result["observed_total_laps"] == 28
    assert [r["driver"] for r in result["rows"][:3]] == ["VER", "PER", "LEC"]
    rows = {r["driver"]: r for r in result["rows"]}
    assert rows["LEC"]["penalty_s"] == 5 and rows["GAS"]["penalty_s"] == 20
    assert sum(r["finished"] for r in result["rows"]) == 18
    assert rows["SAI"]["laps_completed"] == 0 and not rows["SAI"]["classified"]


def test_final_classification_keeps_dns_dsq_and_lapped_finish_separate():
    italy = {r["driver"]: r for r in load_classification(ROOT, "2023_italy_R")["rows"]}
    assert italy["HUL"]["laps_completed"] == 50 and italy["HUL"]["finished"]
    assert italy["TSU"]["status"] == "DNS" and not italy["TSU"]["finished"]
    bahrain = {r["driver"]: r for r in load_classification(ROOT, "2025_bahrain_R")["rows"]}
    assert bahrain["HUL"]["status"] == "DSQ" and not bahrain["HUL"]["classified"]
    assert bahrain["HUL"]["laps_completed"] is None  # official page leaves it blank


def test_decision_distance_is_independent_of_final_results(tmp_path):
    assert load_classification(tmp_path, "2022_japan_R") is None
    assert distance_reference("2022_japan_R")["decision_total_laps"] == 53
    assert distance_reference("2023_italy_R")["scheduled_laps"] == 53
    assert distance_reference("2023_italy_R")["decision_total_laps"] == 51
    assert distance_reference("unknown")["decision_total_laps"] is None
    assert not distance_reference("unknown")["distance_verified"]


def test_every_cached_race_has_a_hash_checked_official_result():
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    for meta in manifest:
        result = load_classification(ROOT, meta["session_id"])
        assert result is not None, meta["session_id"]
        assert result["observed_total_laps"] == meta["total_laps"], meta["session_id"]
        assert result["usage"] == "historical_display_and_hindsight_only"
        assert "formula1.com/en/results/" in result["source_url"]
    belgium = load_classification(ROOT, "2024_belgium_R")["rows"]
    assert belgium[0]["driver"] == "HAM" and belgium[0]["position"] == 1
    russell = next(r for r in belgium if r["driver"] == "RUS")
    assert russell["position_text"] == "DQ" and not russell["classified"] and russell["position"] is None


def test_registry_distance_is_verified_only_when_announced_laps_equal_the_result():
    assert parse_scheduled_laps('<dt>Number of Laps</dt><dd class="x">71</dd>') == 71
    assert parse_scheduled_laps("no lap count here") is None
    plain = distance_reference("2024_bahrain_R")
    assert plain["distance_verified"] and plain["decision_total_laps"] == plain["scheduled_laps"] == 57
    assert plain["distance_basis"] == "announced_laps_equal_official_distance"
    for sid, announced in (("2024_saopaulo_R", 71), ("2022_monaco_R", 78), ("2025_australia_R", 58)):
        shortened = distance_reference(sid)
        assert shortened["scheduled_laps"] == announced
        assert shortened["decision_total_laps"] is None and not shortened["distance_verified"], sid
    report = json.loads((ROOT / "reports" / "official_results" / "official_results.json").read_text(encoding="utf-8"))
    assert report["summary"]["official_result_verified"] == report["summary"]["races_in_cache"]
    for race in report["races"]:
        reference = distance_reference(race["session_id"])
        assert reference["distance_verified"] == race["distance_verified"], race["session_id"]
        if race["distance_basis"] == "announced_laps_equal_official_distance":
            assert reference["decision_total_laps"] == race["official_total_laps"] == race["scheduled_laps"]


def test_registry_snapshot_rejects_a_changed_source_reference(tmp_path, monkeypatch):
    import data_pipeline.classification as module
    target = tmp_path / "data" / "official"
    target.mkdir(parents=True)
    sid = "2024_bahrain_R"
    shutil.copy2(ROOT / "data" / "official" / f"{sid}.json", target)  # works without the downloaded page
    registry = json.loads((ROOT / "data" / "official" / module.REGISTRY_NAME).read_text(encoding="utf-8"))
    (target / module.REGISTRY_NAME).write_text(json.dumps({sid: registry[sid]}), encoding="utf-8")
    assert load_classification(tmp_path, sid)["rows"][0]["driver"] == "VER"
    (target / module.REGISTRY_NAME).write_text(json.dumps({sid: {**registry[sid], "url": "https://example.invalid/other"}}), encoding="utf-8")
    module._classification_cache.clear()
    with pytest.raises(ValueError, match="integrity"):
        load_classification(tmp_path, sid)
    (target / module.REGISTRY_NAME).unlink()
    module._classification_cache.clear()
    with pytest.raises(ValueError, match="integrity"):
        load_classification(tmp_path, sid)  # a snapshot without a registered source is not trusted


@pytest.mark.skipif(not (ROOT / "data/official/2022_japan_R.html").exists(), reason="the downloaded official page is not published")
def test_official_cache_rejects_tampered_result_or_source(tmp_path):
    target = tmp_path / "data" / "official"
    target.mkdir(parents=True)
    for extension in ("html", "json"):
        shutil.copy2(ROOT / "data" / "official" / f"2022_japan_R.{extension}", target)
    path = target / "2022_japan_R.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["rows"][0]["laps_completed"] = 29
    path.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        load_classification(tmp_path, "2022_japan_R")
    shutil.copy2(ROOT / "data" / "official" / "2022_japan_R.json", path)
    with (target / "2022_japan_R.html").open("a", encoding="utf-8") as stream:
        stream.write("tampered")
    with pytest.raises(ValueError, match="integrity"):
        load_classification(tmp_path, "2022_japan_R")


def test_tail_repair_preserves_pit_red_internal_missing_and_untimed_driver():
    def row(driver, lap, timing=None, position=None, pit=False, flag="1"):
        return dict(driver=driver, lap=lap, lap_time_s=timing, position=position,
                    pit_in=pit, pit_out=False, track_status=flag)
    frame = pd.DataFrame([row("AAA", 1, 90, 1), row("AAA", 2), row("AAA", 3, 90, 1), row("AAA", 4),
                          row("BBB", 1, 90, 2), row("BBB", 2, pit=True),
                          row("CCC", 1, 90, 3), row("CCC", 2, flag="5"), row("DDD", 1)])
    cleaned, removed = clean_incomplete_tail(frame)
    assert removed == [{"driver": "AAA", "lap": 4, "reason": "untimed_unpositioned_nonpit_terminal_placeholder"}]
    assert len(cleaned) == len(frame) - 1
    assert observed_laps(cleaned) == 3
    assert clean_incomplete_tail(cleaned)[1] == []


def test_repair_is_offline_idempotent_and_updates_all_derivatives(tmp_path):
    data = tmp_path / "data"
    for directory in (data / "processed", data / "raw", data / "official"):
        directory.mkdir(parents=True)
    sid = "2022_japan_R"
    shutil.copy2(ROOT / "data" / "official" / f"{sid}.json", data / "official")
    # Start from a small corrupt derivative; retaining the raw file demonstrates
    # that repair never modifies source bytes.
    frame = pd.DataFrame({"session_id": [sid] * 3, "driver": ["VER"] * 3,
                          "lap": [27, 28, 29], "lap_time_s": [108., 109., None], "position": [1., 1., None],
                          "pit_in": [False] * 3, "pit_out": [False] * 3, "track_status": ["1"] * 3,
                          "clean": [True, True, False], "compound": ["INTERMEDIATE"] * 3,
                          "exclusion_reasons": ["", "", "invalid_timing"], "total_laps": [29] * 3,
                          "race_progress": [27 / 29, 28 / 29, 1.]})
    frame.to_parquet(data / "processed" / f"{sid}.parquet", index=False)
    raw = data / "raw" / f"{sid}_laps.parquet"
    raw.write_bytes(b"original timing kept")
    (data / "manifest.json").write_text(json.dumps([{"session_id": sid, "total_laps": 29}]), encoding="utf-8")
    first = repair(tmp_path, [sid])
    assert first["sessions"][0]["changed"]
    assert pd.read_parquet(data / "events.parquet")["lap"].tolist() == [27, 28]
    assert pd.read_parquet(data / "clean_laps.parquet")["total_laps"].eq(28).all()
    with sqlite3.connect(data / "pitwall.sqlite") as connection:
        assert connection.execute("SELECT max(lap), max(total_laps) FROM laps").fetchone() == (28, 28)
    second = repair(tmp_path, [sid])
    assert not second["sessions"][0]["changed"]
    assert raw.read_bytes() == b"original timing kept"
    meta = json.loads((data / "manifest.json").read_text(encoding="utf-8"))[0]
    assert meta["scheduled_laps"] == 53 and meta["observed_total_laps"] == 28
    assert len(meta["timing_integrity"]["removed_rows"]) == 1


def test_real_repaired_japan_has_no_phantom_lap():
    frame = pd.read_parquet(ROOT / "data" / "processed" / "2022_japan_R.parquet")
    assert frame["lap"].max() == 28
    assert frame["total_laps"].eq(28).all()
