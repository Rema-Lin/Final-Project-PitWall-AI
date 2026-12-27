"""The three short-term answers may only use what was visible at the decision."""
import ast
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_pipeline.decision import snapshot_frame
from data_pipeline.store import RaceStore
from ml.short_term import ARTIFACT, UNDERCUT_BANDS, field_at, lap_features, undercut_band
from simulator.short_term import REASONS, ShortTerm

ROOT = Path(__file__).resolve().parents[1]
# A lapped field, a car that is about to be lapped, the 2026 race seen most, and a race that ends in rain.
DECISIONS = [("2026_saopaulo_R", "VER", 34), ("2026_saopaulo_R", "ALB", 40), ("2023_italy_R", "HAM", 15),
             ("2024_monaco_R", "SAR", 50), ("2025_bahrain_R", "NOR", 9), ("2025_bahrain_R", "NOR", 34)]


@pytest.fixture(scope="module")
def engine():
    return ShortTerm(RaceStore())


def answers(result):
    return {k: v for k, v in result.items() if k != "elapsed_s"}


class Tampered(RaceStore):
    """The same race with everything after the decision replaced by nonsense."""

    def __init__(self, session_id, driver, lap, drop=False):
        super().__init__()
        self.target, self.decision, self.drop = session_id, (driver, lap), drop

    def laps(self, session_id):
        frame = super().laps(session_id)
        clock, _ = snapshot_frame(frame, *self.decision)
        future = frame["lap_end_s"].gt(clock) | frame["lap"].gt(self.decision[1])
        assert future.sum() > 50
        if self.drop:
            return frame.loc[~future].copy()
        rng = np.random.default_rng(3)
        n = int(future.sum())
        frame.loc[future, "lap_time_s"] = rng.uniform(60, 200, n)
        frame.loc[future, "lap_end_s"] = clock + rng.uniform(.01, 5000, n)
        frame.loc[future, "compound"] = rng.choice(["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"], n)
        frame.loc[future, "tyre_age"] = rng.integers(1, 60, n).astype(float)
        frame.loc[future, ["pit_in", "pit_out", "clean"]] = rng.random((n, 3)) < .5
        frame.loc[future, "track_status"] = rng.choice(["1", "4", "5", "67"], n)
        frame.loc[future, "rainfall"] = True
        return frame


@pytest.mark.parametrize("decision", DECISIONS, ids=lambda d: "-".join(map(str, d)))
@pytest.mark.parametrize("drop", [False, True], ids=["nonsense", "deleted"])
def test_nothing_after_the_decision_changes_the_answer(engine, decision, drop):
    honest = answers(engine.outlook(*decision))
    assert answers(ShortTerm(Tampered(*decision, drop=drop)).outlook(*decision)) == honest


def test_later_race_control_messages_do_not_change_the_answer(engine, tmp_path):
    from data_pipeline.decision import _rcm_inputs
    sid, driver, lap = "2025_bahrain_R", "NOR", 20
    honest = engine.outlook(sid, driver, lap)
    raw, rcm = ROOT / "data/raw" / f"{sid}_laps.parquet", ROOT / "data/raw" / f"{sid}_archive/rcm.json"
    for part in ("data/manifest.json", "data/official/sources.json", f"data/processed/{sid}.parquet", f"data/raw/{sid}_laps.parquet"):
        (tmp_path / part).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / part, tmp_path / part)
    messages = json.loads(rcm.read_text(encoding="utf-8"))
    sent = pd.to_datetime(pd.Series(messages["time"]), utc=True).astype("int64") / 1e9
    # Its first message is also the first flag, which ties the UTC clock to the session clock.
    offset = sent.iloc[0] - _rcm_inputs(str(raw), str(rcm), raw.stat().st_mtime_ns, rcm.stat().st_mtime_ns)[1][0]
    later = [i for i, s in enumerate(sent) if s - offset > honest["data_cutoff_time_s"] + 5]
    assert 5 < len(later) < len(sent)
    for i in later:
        messages["msg"][i], messages["flag"][i] = "SAFETY CAR DEPLOYED", ""
    (tmp_path / f"data/raw/{sid}_archive").mkdir()
    (tmp_path / f"data/raw/{sid}_archive/rcm.json").write_text(json.dumps(messages), encoding="utf-8")
    store = RaceStore(tmp_path)
    assert answers(ShortTerm(store, ROOT).outlook(sid, driver, lap)) == answers(honest)
    assert ShortTerm(store, ROOT).outlook(sid, driver, 25)["blocked"] == "neutralised"  # the edit is really read


def test_car_that_has_not_crossed_the_line_is_seen_at_its_last_crossing(engine):
    sid, driver, lap = "2026_saopaulo_R", "VER", 34
    frame = RaceStore().laps(sid)
    clock, prefix = snapshot_frame(frame, driver, lap)
    me, rivals = field_at(lap_features(prefix, 71), driver, lap)
    assert (rivals["end_s"] <= clock).all() and (rivals["lap"] <= lap).all() and driver not in set(rivals["driver"])
    behind = engine.outlook(sid, driver, lap)["car_behind"]
    row = rivals.set_index("driver").loc[behind["driver"]]
    assert row["lap"] == lap - 1 and behind["basis"] == "projected_from_last_crossing"
    assert behind["gap_s"] == pytest.approx(row["end_s"] + row["pace_s"] - me["end_s"], abs=.002)


@pytest.mark.parametrize("sid", ["2023_italy_R", "2026_saopaulo_R", "2024_canada_R"])
def test_features_of_a_whole_race_equal_features_of_the_truncated_race(sid):
    frame = RaceStore().laps(sid)
    total = int(frame["total_laps"].iloc[0])
    whole = lap_features(frame, total)
    for driver, lap in (("VER", 12), ("HAM", 30), ("ALB", 41)):
        clock, prefix = snapshot_frame(frame, driver, lap)
        part = lap_features(prefix, total).set_index(["driver", "lap"]).sort_index()
        # A lap-c row of another car may see fewer cars than the full table only because lap > c is cut.
        same = whole.loc[whole["end_s"].le(clock) & whole["lap"].le(lap)].set_index(["driver", "lap"]).sort_index()
        pd.testing.assert_frame_equal(part.drop(columns="recent_stops"), same.drop(columns="recent_stops"), check_dtype=False)


def test_unanswerable_moments_are_refused_with_a_reason(engine):
    cases = {("2025_bahrain_R", "NOR", 3): "early", ("2025_bahrain_R", "NOR", 33): "neutralised",
             ("2025_bahrain_R", "NOR", 10): "in_pit", ("2024_saopaulo_R", "VER", 20): "wet"}
    for decision, reason in cases.items():
        result = engine.outlook(*decision)
        assert result["blocked"] == reason, decision
        for part in ("rejoin", "rival_stops", "undercut"):
            assert not result[part]["available"] and result[part]["reason_text"] == REASONS[reason]
    late = engine.outlook("2025_bahrain_R", "NOR", 53)
    assert late["rejoin"]["available"] and late["rival_stops"]["reason"] == "too_late" and late["blocked"] is None
    with pytest.raises(ValueError, match="invalid_cutoff"):
        engine.outlook("2025_bahrain_R", "NOR", 57)
    with pytest.raises(ValueError, match="missing_state"):
        engine.outlook("2025_bahrain_R", "XXX", 20)


def test_answers_are_consistent_numbers(engine):
    for decision in DECISIONS:
        result = engine.outlook(*decision)
        rejoin = result["rejoin"]
        if not rejoin["available"]:
            continue
        cars = len(result["rival_stops"]["cars"]) + 1
        assert 1 <= rejoin["low"] <= rejoin["position"] <= rejoin["high"] <= cars
        assert .9 <= sum(c["probability"] for c in rejoin["chances"]) <= 1.0001 and 0 <= rejoin["traffic_probability"] <= 1
        assert rejoin["places_lost"] == rejoin["position"] - result["position_now"]
        for car in result["rival_stops"]["cars"]:
            assert (car["probability"] is None) == (car["status"] != "ok") and (car["probability"] is None or 0 < car["probability"] < 1)
        json.dumps(result, allow_nan=False)


def test_undercut_bands_cover_the_studied_gaps_only():
    assert [undercut_band(g) for g in (0, .01, 1.0, 1.01, 2.5, 3.5, 3.51)] == [None, 0, 0, 1, 3, 4, None]
    assert len(UNDERCUT_BANDS) == 6


def test_model_was_fitted_on_development_seasons_only():
    info = json.loads((ROOT / "artifacts" / "short_term_metadata.json").read_text(encoding="utf-8"))
    assert info["seasons"] == [2022, 2023, 2024] and info["races"] == 68
    assert info["version"] == "short-term-" + hashlib.sha256((ROOT / "artifacts" / ARTIFACT).read_bytes()).hexdigest()[:12]
    # The files it was fitted on are still the same bytes.
    digest = hashlib.sha256()
    for meta in json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8")):
        if meta["season"] in info["seasons"]:
            digest.update((ROOT / "data" / "processed" / f"{meta['session_id']}.parquet").read_bytes())
    assert digest.hexdigest() == info["data_sha256"]


def test_decision_module_cannot_reach_labels():
    tree = ast.parse((ROOT / "simulator" / "short_term.py").read_text(encoding="utf-8"))
    imported = {a.name for node in ast.walk(tree) if isinstance(node, (ast.ImportFrom, ast.Import)) for a in node.names}
    assert not imported & {"tyre_stops", "pit_labels", "neutralised_between", "undercut_pairs", "rejoin_cases", "race_data", "load_classification"}


def test_announced_tyre_limit_forces_a_stop_only_when_it_will_be_reached(engine):
    cars = pd.DataFrame({"compound": ["HARD"] * 4, "tyre_age": [10., 21., 24., 24.], "progress": [.3] * 4, "laps_left": [40, 40, 40, 1],
                         "stops_done": [0] * 4, "recent_stops": [0] * 4, "must_change": [0] * 4})
    free, limited = engine.model.stop_probability(cars, 5), engine.model.stop_probability(cars, 5, 25)
    assert limited[0] == free[0] and limited[1] >= .95 and limited[2] >= .95 and limited[3] == free[3]
    qatar = engine.outlook("2025_qatar_R", "NOR", 20)
    assert qatar["max_tyre_age"] == 25 and any("25 圈" in a for a in qatar["assumptions"])
    assert engine.outlook("2025_bahrain_R", "NOR", 20)["max_tyre_age"] is None


def test_circuit_without_development_data_says_so(engine):
    assert engine.outlook("2026_madrid_R", "VER", 20)["pit_loss_source"] == "assumed_23_s"
    assert engine.outlook("2026_saopaulo_R", "VER", 34)["pit_loss_source"] == "this_track_2022_2024"
