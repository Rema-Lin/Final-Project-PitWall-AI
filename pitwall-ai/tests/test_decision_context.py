"""Common-clock snapshots and decision-only flag observations."""
from dataclasses import FrozenInstanceError
import json

import pandas as pd
import pytest

from data_pipeline.decision import DecisionContext, current_flag, snapshot_frame


def frame():
    return pd.DataFrame([
        {"driver": "AAA", "lap": 9, "lap_end_s": 900., "lap_time_s": 90., "track_status": "1"},
        {"driver": "AAA", "lap": 10, "lap_end_s": 990., "lap_time_s": 90., "track_status": "4"},
        {"driver": "AAA", "lap": 11, "lap_end_s": 1080., "lap_time_s": 90., "track_status": "1"},
        {"driver": "BBB", "lap": 9, "lap_end_s": 940., "lap_time_s": 95., "track_status": "1"},
        {"driver": "BBB", "lap": 10, "lap_end_s": 1035., "lap_time_s": 95., "track_status": "1"},
    ])


def test_same_ordinal_lap_after_selected_crossing_is_unavailable():
    time_s, past = snapshot_frame(frame(), "AAA", 10)
    assert time_s == 990.
    assert dict(past.groupby("driver")["lap"].max()) == {"AAA": 10, "BBB": 9}
    assert past["lap_end_s"].le(time_s).all()


def test_same_lap_future_content_cannot_change_snapshot_or_flag():
    original = frame()
    time_s, expected = snapshot_frame(original, "AAA", 10)
    altered = original.copy()
    altered.loc[altered["lap_end_s"].gt(time_s), ["lap_time_s", "track_status"]] = [999., "5"]
    _, actual = snapshot_frame(altered, "AAA", 10)
    pd.testing.assert_frame_equal(actual, expected)
    assert current_flag(actual, time_s) == current_flag(expected, time_s)


def test_corrupted_future_lap_timestamp_stays_unavailable():
    altered = frame()
    altered.loc[altered["lap"].gt(10), "lap_end_s"] = 1.
    _, past = snapshot_frame(altered, "AAA", 10)
    assert past["lap"].le(10).all()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.])
def test_invalid_selected_crossing_rejected(value):
    data = frame()
    data.loc[data["driver"].eq("AAA") & data["lap"].eq(10), "lap_end_s"] = value
    with pytest.raises(ValueError, match="missing_decision_clock"):
        snapshot_frame(data, "AAA", 10)


def test_duplicate_or_missing_anchor_rejected():
    with pytest.raises(ValueError, match="missing_decision_clock"):
        snapshot_frame(frame(), "CCC", 10)
    with pytest.raises(ValueError, match="missing_decision_clock"):
        snapshot_frame(pd.concat([frame(), frame().iloc[[1]]]), "AAA", 10)


def test_lap_aggregate_sc_is_preserved_as_unverified():
    time_s, past = snapshot_frame(frame(), "AAA", 10)
    state = current_flag(past, time_s)
    assert state["kind"] == "SC" and state["verified"] is False
    assert state["observed_at_s"] == time_s


def test_native_event_current_state_ignores_future_end(tmp_path):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    target = raw / "fixture_track_status.parquet"
    events = pd.DataFrame({"Time": pd.to_timedelta([800., 980., 1000.], unit="s"),
                           "Status": ["1", "4", "1"]})
    events.to_parquet(target)
    time_s, past = snapshot_frame(frame(), "AAA", 10)
    expected = current_flag(past, time_s, tmp_path, "fixture")
    assert expected["kind"] == "SC" and expected["verified"] is True
    events["Time"] = pd.to_timedelta([800., 980., 2000.], unit="s")
    events.at[2, "Status"] = "5"
    events.to_parquet(target)
    assert current_flag(past, time_s, tmp_path, "fixture") == expected


def test_display_race_control_alignment_is_never_used(tmp_path):
    raw = tmp_path / "data" / "raw" / "fixture_archive"
    raw.mkdir(parents=True)
    (raw / "rcm.json").write_text(json.dumps({"msg": ["CHEQUERED FLAG"]}), encoding="utf-8")
    time_s, past = snapshot_frame(frame(), "AAA", 10)
    assert current_flag(past, time_s, tmp_path, "fixture")["source"] == "completed_lap_status_fallback"


def test_decision_context_is_frozen_and_explicit():
    ctx = DecisionContext("fixture", "AAA", 10, 990.)
    assert ctx.to_dict()["mode"] == "decision_time"
    with pytest.raises(FrozenInstanceError):
        ctx.as_of_time_s = 1000.
    with pytest.raises(ValueError):
        DecisionContext("fixture", "AAA", 10, float("nan"))
