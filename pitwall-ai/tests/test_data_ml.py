"""Invariants meaningful to the scientific claims, using the cached real pilot."""
import json

import numpy as np
import pandas as pd
import pytest

from data_pipeline.fetch import ROOT, normalize
from data_pipeline.store import RaceStore
from ml.models import PaceModels


def test_snapshot_state_is_unchanged_when_future_is_corrupted():
    store = RaceStore()
    expected = store.state("2025_bahrain_R", "VER", 20)
    modified = store.laps("2025_bahrain_R")
    future = (modified["driver"] == "VER") & (modified["lap"] > 20)
    modified.loc[future, "lap_time_s"] = 9999.0
    modified.loc[future, "compound"] = "INTERMEDIATE"
    modified.loc[future, "rainfall"] = True
    modified.loc[future, "stint"] = 99
    store._frames["2025_bahrain_R"] = modified
    assert store.state("2025_bahrain_R", "VER", 20) == expected
    assert expected["quality"]["observed_laps"] == 20


def test_recent_training_pace_strictly_uses_preceding_clean_laps():
    events = pd.read_parquet(ROOT / "data" / "events.parquet")
    for _, group in events.groupby(["session_id", "driver"]):
        history = []
        for _, row in group.sort_values("lap").iterrows():
            actual = row["recent_pace_s"]
            if history:
                assert actual == pytest.approx(np.median(history[-3:]))
            else:
                assert pd.isna(actual)
            if row["clean"]:
                history.append(row["lap_time_s"])


def test_weather_is_available_before_each_lap_start():
    events = pd.read_parquet(ROOT / "data" / "events.parquet")
    known = events.dropna(subset=["weather_time_s", "lap_start_s"])
    assert len(known) > 4000
    assert (known["weather_time_s"] <= known["lap_start_s"]).all()


def test_clean_training_laps_exclude_pits_flags_and_unknown_wet():
    events = pd.read_parquet(ROOT / "data" / "events.parquet")
    clean = events.loc[events["clean"]]
    assert clean["track_status"].eq("1").all()
    assert ~clean["pit_in"].any()
    assert ~clean["pit_out"].any()
    assert clean["lap"].gt(1).all()
    assert clean["rainfall"].eq(False).all()
    assert clean["compound"].isin(["SOFT", "MEDIUM", "HARD"]).all()


def test_frozen_chronological_split_and_cpu_artifact():
    meta = PaceModels().metadata()
    assert meta["device"] == "cpu"
    assert all(s.startswith(("2022_", "2023_", "2024_")) for s in meta["training_scope"])
    assert all(s.startswith("2025_") for s in meta["test_split"])
    assert not set(meta["training_scope"]) & set(meta["test_split"])
    assert all(s.startswith("2024_") for s in meta["validation_split"])
    # The gross-anomaly rule is fixed a priori, so no validation/test season can choose it.
    assert meta["gross_outlier_rule"]["max_abs_delta_recent_pace_s"] == 10.0
    assert "not fitted" in meta["outlier_threshold_scope"]


def test_predictions_require_no_future_actual_data():
    state = RaceStore().state("2025_bahrain_R", "VER", 20)
    state.update(lap=21, tyre_age=state["tyre_age"] + 1, race_progress=21 / state["total_laps"])
    state.pop("lap_time_s")
    models = PaceModels()
    for model in ("linear", "xgboost"):
        value = models.predict([state], model=model)[0]
        assert np.isfinite(value) and 70 < value < 150


def test_decision_pair_next_lap_rows_match_per_lap_recent_pace():
    from ml.train import decision_pairs
    events = pd.read_parquet(ROOT / "data" / "events.parquet")
    sample = events.loc[events["session_id"].isin(["2024_bahrain_R", "2025_italy_R"])]
    pairs = decision_pairs(sample)
    legacy = sample.loc[sample["clean"] & sample["recent_pace_s"].notna(), ["session_id", "driver", "lap", "recent_pace_s"]]
    step = pairs.loc[pairs["one_step"]].merge(legacy, on=["session_id", "driver", "lap"], how="outer",
                                              suffixes=("", "_events"), indicator=True)
    assert step["_merge"].eq("both").all()
    assert np.allclose(step["recent_pace_s"], step["recent_pace_s_events"])
    # A pair only looks forward, and laps still on the decision-lap set aged one lap per lap.
    assert (pairs["lap"] > pairs["as_of_lap"]).all()
    same = pairs.loc[pairs["new_set"].eq(0)]
    assert same["compound"].eq(same["reference_compound"]).all()
    assert np.allclose(same["tyre_age"], same["reference_tyre_age"] + same["laps_ahead"])
    fresh = pairs.loc[pairs["new_set"].eq(1)]
    assert len(fresh) and fresh["tyre_age"].lt(fresh["reference_tyre_age"] + fresh["laps_ahead"]).all()


def test_feature_frame_marks_fresh_sets_like_the_simulator():
    from ml.models import feature_frame
    base = {"season": 2025, "total_laps": 57, "as_of_lap": 20, "reference_compound": "MEDIUM", "reference_tyre_age": 12}
    frame = feature_frame([{**base, "lap": 25, "compound": "MEDIUM", "tyre_age": 17},   # stayed out
                           {**base, "lap": 25, "compound": "MEDIUM", "tyre_age": 4},    # fresh medium after a stop
                           {**base, "lap": 25, "compound": "HARD", "tyre_age": 5}])
    assert frame["laps_ahead"].tolist() == [5, 5, 5]
    assert frame["new_set"].tolist() == [0.0, 1.0, 1.0]


def test_model_prices_fresh_soft_medium_hard_differently():
    from simulator.engine import StrategyEngine
    effect = PaceModels().metadata()["compound_effect"]["relative_to_medium_s"]
    assert effect["SOFT"]["first_5_laps"] < -.05 and effect["HARD"]["first_5_laps"] > .05
    engine = StrategyEngine()
    for sid, driver, lap in (("2025_bahrain_R", "VER", 20), ("2025_italy_R", "LEC", 20)):
        mean = lambda compound: np.mean([p["lap_time_s"] for p in engine.predict_lap_times(sid, driver, lap, horizon=5, compound=compound)["predictions"]])
        soft, medium, hard, stay = mean("SOFT"), mean("MEDIUM"), mean("HARD"), mean(None)
        assert soft < medium < hard < stay, (sid, soft, medium, hard, stay)


@pytest.mark.parametrize("lap", [0, 57, 999])
def test_invalid_completed_lap_rejected(lap):
    with pytest.raises(ValueError, match="invalid_cutoff"):
        RaceStore().state("2025_bahrain_R", "VER", lap)


def test_full_2022_2026_calendar_is_cached_in_round_order():
    from data_pipeline.fetch import CALENDAR, LEFT_OUT, MANIFEST, TRACKS, session_id
    races = {r["session_id"]: r for r in RaceStore().list_races()}
    expected = [session_id(season, race) for season, race in MANIFEST]
    assert len(expected) == len(set(expected)) == 113
    assert {season: len(CALENDAR[season]) for season in CALENDAR} == {2022: 22, 2023: 22, 2024: 24, 2025: 24, 2026: 23}
    # Two late 2026 rounds have gaps in their tyre data and are left out as a whole.
    assert {session_id(*race) for race in LEFT_OUT} == {"2026_lasvegas_R", "2026_abudhabi_R"} and not set(races) - set(expected)
    missing = sorted(set(expected) - set(races))
    assert not missing, f"races not cached: {missing}"
    for season, race in MANIFEST:
        meta = races[session_id(season, race)]
        assert meta["round"] == CALENDAR[season].index(race) + 1
        assert meta["track"] == TRACKS[race]["slug"] and meta["total_laps"] > 0 and len(meta["drivers"]) >= 18
        assert meta["supported"] == (not meta["unsupported_reasons"])


def test_every_cached_track_has_outline_label_and_rules():
    import re
    rules = json.loads((ROOT / "configs" / "rules_dry.json").read_text(encoding="utf-8"))
    scene = (ROOT / "frontend" / "scene.js").read_text(encoding="utf-8")
    app = (ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    outlines = dict(re.findall(r"^ {4}(\w+): \{file: '([\w.]+)'", scene, re.M))
    labels_block = app[app.index("const TRACK_LABELS"):app.index("};", app.index("const TRACK_LABELS"))]
    labels = set(re.findall(r"(\w+): '", labels_block))
    races = RaceStore().list_races()
    for track in {r["track"] for r in races}:
        assert track in outlines and (ROOT / "frontend" / outlines[track]).exists(), f"{track}: no 3D outline"
        assert track in labels, f"{track}: no Chinese label"
    for race in races:
        if race["supported"]:
            assert race["track"] in rules["pit_loss_assumptions_s"], f"{race['session_id']}: no pit-loss estimate"
            assert race["season"] in rules["seasons"]
    # Races with a one-off tyre rule fail closed instead of getting a normal-rules recommendation.
    for sid in rules["special_event_rules"]:
        meta = next(r for r in races if r["session_id"] == sid)
        assert not meta["supported"] and any(x.startswith("special_rule") for x in meta["unsupported_reasons"])


def test_every_driver_has_an_english_name():
    import re
    app = (ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    labels = dict(re.findall(r"(\w{3}):'([^']*)'", app[app.index("const driverLabels"):app.index("};", app.index("const driverLabels"))]))
    drivers = {d for r in RaceStore().list_races() for d in r["drivers"]}
    assert not drivers - set(labels), sorted(drivers - set(labels))
    # Shown as English full names (first and last name, Latin letters), never translated.
    assert all(re.fullmatch(r"[A-Za-zÀ-ÿ' -]+ [A-Za-zÀ-ÿ' -]+", name) for name in labels.values()), labels


def test_scene_outline_start_and_direction_match_measured_telemetry_fit():
    import re
    report = json.loads((ROOT / "reports" / "outline_alignment.json").read_text(encoding="utf-8"))
    scene = (ROOT / "frontend" / "scene.js").read_text(encoding="utf-8")
    entries = {m.group(1): m.group(0) for m in re.finditer(r"^ {4}(\w+): \{file: '[\w.]+'.*$", scene, re.M)}
    for track in report["tracks"]:
        if track["status"] != "ok" or track["track"] == "bahrain":  # Bahrain keeps its hand-placed pit straight
            continue
        assert track["rms_m"] < 15, f"{track['track']}: outline does not match a real lap ({track['rms_m']} m)"
        entry = entries[track["track"]]
        between_vertices = isinstance(track["start"], float)  # measured along the lap; older runs give the nearest vertex only
        start = track["start"] if between_vertices or min(track["start"], track["outline_vertices"] - track["start"]) > 2 else 0
        found = re.search(r"start: ([\d.]+)", entry)
        assert (float(found.group(1)) if found else 0) == start, track["track"]
        assert ("reverse: true" in entry) == track["reverse"], track["track"]


def test_start_line_comes_from_the_grid_and_is_measured_along_the_lap():
    from scripts.align_outlines import front_of_grid, timing_line
    hairpin = np.array([[0, 0], [1000, 0], [1000, 20], [510, 20], [0, 20]], float)  # two straights 20 m apart, lap 2,040 m
    # 500 m into the lap: vertex 3 is 22 m away across the grass, but the line is halfway between vertices 0 and 1.
    assert timing_line(hairpin, False, 500 / 2040) == pytest.approx(.5, abs=.002)
    assert timing_line(hairpin, True, 0) == 4  # the first point of the reversed outline is the last one in the file
    assert timing_line(hairpin, True, 510 / 2040) == pytest.approx(3, abs=.002)
    grid = (60 - 8. * np.arange(20)) % 5000  # twenty cars, some of them behind the first vertex
    cars, off_centre = np.append(grid, [300, 2000]), np.append(np.ones(20), [12, 1])  # one in the pit lane, one stranded elsewhere
    assert front_of_grid(cars, off_centre, 5000) == 60
    assert front_of_grid(cars, off_centre + 12, 5000) is None, "cars in their garages are not a grid"


def test_sparse_track_tyre_ceiling_is_typical_not_extreme():
    support = PaceModels().metadata()["tyre_age_support"]
    for compound, pooled in support["pooled"].items():
        assert pooled["max_total_age_laps"] <= pooled["overall_max_age_laps"]
        for track, compounds in support["by_race"].items():
            entry = compounds[compound]
            if entry["source"] != "this_track":
                # Borrowed ceilings never exceed the typical cross-track value unless the track itself ran that long.
                assert entry["max_total_age_laps"] == max(entry["track_max_observed_age"] or 0, pooled["max_total_age_laps"]), (track, compound)


def test_race_control_timeline_is_aligned_for_every_race():
    from data_pipeline.race_control import race_control
    for meta in RaceStore().list_races():
        laps = pd.read_parquet(ROOT / "data" / "processed" / f"{meta['session_id']}.parquet")
        rc = race_control(ROOT, meta["session_id"], laps)
        assert rc is not None, f"{meta['session_id']}: rcm.json missing (run scripts.fetch_race_control)"
        assert rc["alignment"]["share_in_labelled_lap"] >= .95, meta["session_id"]
        for period in rc["periods"]:
            assert period["start_s"] <= period["end_s"] <= rc["chequered_s"] + 900, (meta["session_id"], period)


def test_race_control_matches_lap_status_and_real_events():
    from data_pipeline.race_control import race_control
    laps = pd.read_parquet(ROOT / "data" / "processed" / "2025_bahrain_R.parquet")
    ends = laps.groupby("lap")["lap_end_s"].min()
    lap_at = lambda t: int((ends < t).sum()) + 1
    sc = [p for p in race_control(ROOT, "2025_bahrain_R", laps)["periods"] if p["kind"] == "SC"]
    assert len(sc) == 1 and lap_at(sc[0]["start_s"]) == 32 and lap_at(sc[0]["in_lap_s"]) == 35 and lap_at(sc[0]["end_s"] - 1) == 35
    australia = pd.read_parquet(ROOT / "data" / "processed" / "2023_australia_R.parquet")
    assert sum(p["kind"] == "RED" for p in race_control(ROOT, "2023_australia_R", australia)["periods"]) == 3
    # History carries the real pit-lane entry and exit times next to each lap.
    ver = next(d for d in RaceStore().history("2025_bahrain_R")["drivers"] if d["driver"] == "VER")
    stops = [(l["lap"], l["pit_in_time_s"]) for l in ver["laps"] if l["pit_in"]]
    assert stops and all(t is not None for _, t in stops)
    out = {l["lap"]: l["pit_out_time_s"] for l in ver["laps"]}
    assert all(out[lap + 1] - t > 15 for lap, t in stops), "pit-lane time is the real entry-to-exit interval"
