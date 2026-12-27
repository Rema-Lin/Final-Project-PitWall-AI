"""Only the past may train or choose, the last races are scored once, and both reports match their own answers."""
import json

import numpy as np
import pandas as pd
import pytest

from data_pipeline import store as race_store
from data_pipeline.classification import announced_laps
import ml.short_term as st
from scripts import blind_backtest as blind, final_test as final, walk_forward as walk
import simulator.short_term as served

OUT, RACE = walk.ROOT / "reports" / "blind", "2023_hungary_R"


@pytest.fixture(scope="module")
def meta():
    return next(m for m in json.loads((walk.ROOT / "data/manifest.json").read_text(encoding="utf-8")) if m["session_id"] == RACE)


@pytest.fixture(scope="module")
def report():
    return json.loads((OUT / "walk_forward.json").read_text(encoding="utf-8"))


def seasons(**races):
    return {sid: {"season": year} for sid, year in races.items()}


# ---------------------------------------------------------------------------- season by season
def test_three_recent_laps_are_the_pace_the_system_uses(meta):
    frame = race_store.RaceStore(walk.ROOT).laps(RACE)
    used = st.lap_features(frame, announced_laps(meta, walk.ROOT))["pace_s"]
    pd.testing.assert_series_equal(used, walk.recent_pace(frame, 3), check_names=False)
    assert not np.allclose(used, walk.recent_pace(frame, 5), equal_nan=True)


def test_recorder_keeps_the_blind_test_questions(meta):
    before = st.lap_features, blind.lap_features, served.ShortTerm
    race = walk.record(meta)
    assert (st.lap_features, blind.lap_features, served.ShortTerm) == before
    known = [s for s in json.loads((OUT / "accuracy_by_season.json").read_text(encoding="utf-8"))["stops"] if s["session_id"] == RACE]
    for stops in race["stops"].values():
        assert [(s["driver"], s["lap"], s["actual"]) for s in stops] == [(s["driver"], s["lap"], s["actual"]) for s in known]
    assert [st.fixed_loss_position(s["me"], s["rivals"], 18.0) for s in race["stops"][3]] == [s["fixed_18"] for s in known]


def test_only_earlier_seasons_train_and_choose(monkeypatch):
    monkeypatch.setattr(walk, "_races", seasons(a=2022, b=2022, c=2022, d=2023, e=2023, f=2024, g=2025))
    jobs = walk.plan([2023, 2024, 2025])
    for train, test, (year, step) in jobs:
        years = {walk._races[s]["season"] for s in train}
        assert max(years) < year and not set(train) & set(test)
        assert {walk._races[s]["season"] for s in test} == {year} if step == "test" else max(walk._races[s]["season"] for s in test) < year
    for year in (2023, 2024, 2025):
        held = [s for _, test, name in jobs if name == (year, "choose") for s in test]
        assert sorted(held) == sorted(s for s, r in walk._races.items() if r["season"] < year)


def test_training_and_test_races_never_overlap():
    with pytest.raises(AssertionError):
        walk.answer((["a", "b"], ["b"], (2023, "test")))


def test_the_present_method_is_one_of_the_candidates():
    for question, method in walk.protocol()["current"].items():
        names = [walk.key(m) for m in walk.candidates(question)]
        assert walk.key(method) in names and len(names) == len(set(names))
        assert all(walk.describe(name) for name in names)


def test_the_smallest_past_error_is_chosen_and_the_first_wins_a_tie():
    parts = [{"q": {"a": {"r1": (10, 12.0)}, "b": {"r1": (10, 6.0)}, "c": {"r1": (10, 8.0)}}},
             {"q": {"a": {"r2": (30, 6.0)}, "b": {"r2": (30, 14.0)}, "c": {"r2": (30, 10.0)}}}]
    assert walk.choose(parts, "q", ["b", "a", "c"]) == "a"  # 18, 20 and 18 over 40 cases
    assert walk.choose(parts, "q", ["b", "c", "a"]) == "c"


def test_methods_are_compared_race_by_race():
    a, b = {"x": (2, 1.0), "y": (3, 3.0), "z": (0, 0)}, {"x": (2, 4.0), "y": (3, 2.0), "z": (0, 0)}
    result = walk.versus([(a, b)], {**blind.protocol()["statistics"], "resamples": 50})
    assert (result["races"], result["cases"], result["system"], result["other"]) == (2, 5, .8, 1.2)
    assert (result["races_better"], result["races_worse"]) == (1, 1)


def test_season_report_matches_its_own_answers(report):
    assert report["protocol_sha256"] == blind.digest(walk.PROTOCOL)
    stops = pd.DataFrame(report["stops"])
    assert not stops.duplicated(["session_id", "driver", "lap"]).any()
    result, off = report["questions"]["rejoin"], lambda rows, name: (rows[name] - rows["actual"]).abs().mean()
    for rows, saved in [(stops, result)] + [(stops.loc[stops["season"].eq(int(y))], part) for y, part in result["by_season"].items()]:
        automatic, current = saved["automatic_vs_simple"], saved["current_vs_simple"]
        assert automatic["cases"] == len(rows)
        for name, value in (("automatic", automatic["system"]), ("simple", automatic["other"]), ("current", current["system"]), ("simple", current["other"])):
            assert off(rows, name) == pytest.approx(value, abs=1e-4)
    # The present method refitted on 2022-2024 is the saved model: the same answers as the blind test.
    known = pd.DataFrame(json.loads((OUT / "accuracy_by_season.json").read_text(encoding="utf-8"))["stops"])
    both = stops.loc[stops["season"].eq(2025)].merge(known, on=["session_id", "driver", "lap"], suffixes=("", "_known"))
    assert len(both) == stops["season"].eq(2025).sum() and both["current"].eq(both["position"]).all()
    assert (OUT / "WALK_FORWARD.md").read_text(encoding="utf-8") == walk.markdown(report, walk.unseen())


# ---------------------------------------------------------------------------- the last unseen races
def test_a_removed_car_is_gone_for_every_reader_and_only_there():
    original = race_store.RaceStore.laps
    with final.without({RACE: ["VER"]}):
        store = race_store.RaceStore(walk.ROOT)
        assert "VER" not in set(store.laps(RACE)["driver"]) and "NOR" in set(store.laps(RACE)["driver"])
        assert "VER" in set(store.laps("2024_hungary_R")["driver"])
    assert race_store.RaceStore.laps is original


def test_the_last_races_need_a_freeze_and_are_scored_once(tmp_path, monkeypatch):
    monkeypatch.setattr(final, "answer", lambda *_: pytest.fail("must not score"))
    with pytest.raises(SystemExit, match="只能評分一次"):
        final.main()
    with pytest.raises(SystemExit, match="不能重新凍結"):
        final.freeze()
    monkeypatch.setattr(final, "TARGET", tmp_path / "result.json")
    monkeypatch.setattr(final, "STAMP", tmp_path / "frozen.json")
    with pytest.raises(SystemExit, match="還沒凍結"):
        final.main()
    final.STAMP.write_text(json.dumps({"files": {}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="凍結後有檔案被改過"):
        final.main()


def test_last_races_report_matches_its_own_answers():
    saved, frozen = (json.loads((OUT / name).read_text(encoding="utf-8")) for name in ("final_test_2026.json", "final_test_frozen.json"))
    rules = final.protocol()
    assert saved["frozen_at_utc"] == frozen["frozen_at_utc"] < saved["scored_at_utc"]
    assert saved["protocol_sha256"] == frozen["files"]["configs/final_test_protocol.json"] == blind.digest(final.PROTOCOL)
    assert frozen["different_from_before"] == rules["known_difference"] and frozen["races_answered_again"] == 45
    assert saved["removed_cars"] == rules["sessions"] and all(c["included"] for c in saved["completeness"])
    clean = {race["session_id"]: [c for c in race["rejoin"] if not c["neutralised"]] for race in saved["cases"]}
    assert clean.keys() == rules["sessions"].keys()
    for sid, cases in clean.items():
        assert saved["rejoin"][sid] == final.rejoin_table(cases)
    assert saved["rejoin"]["all"] == final.rejoin_table([c for cases in clean.values() for c in cases])
    for race in saved["cases"]:
        gone = set(rules["sessions"][race["session_id"]])
        assert not gone & {c["driver"] for c in race["rejoin"]} and not gone & {d[k] for d in race["undercut"] for k in ("attacker", "rival")}
