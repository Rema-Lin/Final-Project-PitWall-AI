"""Artificial fixtures verify mechanics only; no fixture is a model benchmark."""
from copy import deepcopy
import math

import pytest

from simulator.engine import StrategyEngine


class FixtureStore:
    def __init__(self, **changes):
        self.value = {"season": 2025, "race": "Bahrain Grand Prix", "compound": "SOFT", "tyre_age": 10,
                      "stint": 1, "total_laps": 30, "recent_pace_s": 90.0, "used_compounds": ["SOFT"],
                      "rainfall": False, "track_status": "1", "air_temp_c": 25.0, "track_temp_c": 35.0}
        self.value.update(changes)

    def state(self, session_id, driver, as_of_lap):
        return deepcopy(self.value)

    def laps(self, *args):
        raise AssertionError("simulator must never read complete historical future laps")


class FixtureModels:
    def __init__(self):
        self.calls = []

    def predict(self, rows, model="xgboost"):
        self.calls.append(deepcopy(rows))
        return [90.0 + {"SOFT": 0, "MEDIUM": .4, "HARD": .8}[r["compound"]] + r["tyre_age"] * .05 - r["lap"] * .01 for r in rows]

    def metadata(self):
        return {"version": "fixture-mechanics-only", "calibration_mae_s": 1.0, "training_ranges": {"tyre_age": [1, 30]},
                "tyre_age_support": {"source_sessions": ["fixture-development"], "by_race": {"bahrain": {c: {"max_total_age_laps": 30} for c in ("SOFT", "MEDIUM", "HARD")}}}}


@pytest.fixture
def engine():
    return StrategyEngine(FixtureStore(), FixtureModels())


def test_stop_at_end_of_lap_resets_only_next_lap(engine):
    result = engine.simulate_strategy("fixture", "VER", 10, [{"lap": 13, "compound": "HARD"}])
    indexed = {p["lap"]: p for p in result["predictions"]}
    assert indexed[13]["compound"] == "SOFT"
    assert indexed[13]["tyre_age"] == 13
    assert indexed[14]["compound"] == "HARD"
    assert indexed[14]["tyre_age"] == 1


def test_pit_now_is_one_cost_and_new_tyre_next_lap(engine):
    result = engine.simulate_strategy("fixture", "VER", 10, [{"lap": 10, "compound": "HARD"}])
    assert result["predictions"][0]["tyre_age"] == 1
    assert result["pit_loss_s"] == pytest.approx(engine.rules["pit_loss_assumptions_s"]["bahrain"])
    assert math.isclose(result["remaining_time_s"], sum(p["lap_time_s"] for p in result["predictions"]) + result["pit_loss_s"], abs_tol=1e-5)
    assert result["predictions"][-1]["cumulative_time_s"] == pytest.approx(result["remaining_time_s"], abs=1e-5)


def test_past_compounds_count_towards_rule():
    engine = StrategyEngine(FixtureStore(used_compounds=["SOFT", "MEDIUM"]), FixtureModels())
    result = engine.simulate_strategy("fixture", "VER", 10, [])
    assert result["pit_loss_s"] == 0


def test_remaining_on_single_compound_is_illegal(engine):
    with pytest.raises(ValueError, match="two distinct"):
        engine.simulate_strategy("fixture", "VER", 10, [])


@pytest.mark.parametrize("stops", [
    [{"lap": 9, "compound": "HARD"}],
    [{"lap": 30, "compound": "HARD"}],
    [{"lap": 11, "compound": "HARD"}, {"lap": 11, "compound": "MEDIUM"}],
    [{"lap": 13, "compound": "HARD"}, {"lap": 10, "compound": "MEDIUM"}],
    [{"lap": 10, "compound": "WET"}],
    [{"lap": True, "compound": "HARD"}],
])
def test_invalid_candidate_is_rejected(engine, stops):
    with pytest.raises(ValueError):
        engine.simulate_strategy("fixture", "VER", 10, stops)


def test_weather_and_pace_are_frozen_not_future_observations(engine):
    engine.simulate_strategy("fixture", "VER", 10, [{"lap": 10, "compound": "HARD"}])
    assert all(r["recent_pace_s"] == 90 and r["track_temp_c"] == 35 for r in engine.models.calls[-1])
    assert min(r["lap"] for r in engine.models.calls[-1]) == 11


def test_sc_time_effect_and_pit_discount_are_explicit(engine):
    stop = [{"lap": 10, "compound": "HARD"}]
    normal = engine.simulate_strategy("fixture", "VER", 10, stop)
    sc = engine.simulate_strategy("fixture", "VER", 10, stop, scenario={"kind": "SC", "start_lap": 10, "end_lap": 12})
    assert sc["pit_loss_s"] == pytest.approx(engine.rules["pit_loss_assumptions_s"]["bahrain"] * engine.rules["sc_assumptions"]["SC"]["pit_loss_multiplier"])
    assert sc["scenario_time_change_s"] > 0
    assert sc["normal_lap_time_s"] == normal["normal_lap_time_s"]
    assert sc["predictions"][0]["lap_time_s"] == pytest.approx(normal["predictions"][0]["lap_time_s"] * 1.35, abs=1e-5)


def test_batched_candidates_deterministic_and_legal(engine):
    first = engine.compare_strategies("fixture", "VER", 10, search_window=3)
    assert len(engine.models.calls) == 1
    assert first["candidate_count"] > 3
    assert first["top_strategies"][0]["delta_s"] == 0
    assert first["ranking_status"] == "insufficient_evidence"
    for top in first["top_strategies"]:
        engine._validate_stops(engine._state("fixture", "VER", 10), top["stops"])
    second = engine.compare_strategies("fixture", "VER", 10, search_window=3)
    assert [p["plan_id"] for p in first["top_strategies"]] == [p["plan_id"] for p in second["top_strategies"]]


@pytest.mark.parametrize("scenario", [None, {"kind": "RED", "start_lap": 14, "end_lap": 14}])
def test_ongoing_sc_search_and_sensitivity_match_exhaustive_simulation(scenario):
    """Ranking must price the same flag path that the final simulation reports."""
    context = {"session_id": "fixture", "driver": "VER", "as_of_lap": 10, "as_of_time_s": 1000.}
    engine = StrategyEngine(FixtureStore(current_flag={"kind": "SC", "verified": False},
        track_status="4", total_laps=18, data_cutoff_time_s=1000., decision_context=context), FixtureModels())
    result = engine.compare_strategies("fixture", "VER", 10, search_window=5, max_stops=1, scenario=scenario)
    state = engine._state("fixture", "VER", 10)
    plans = engine._candidates(state, 5, 1)
    actual = [engine.simulate_strategy("fixture", "VER", 10, plan, scenario=scenario) for plan in plans]
    expected = sorted(actual, key=lambda p: (p["remaining_time_s"], p["plan_id"]))
    assert [p["plan_id"] for p in result["top_strategies"]] == [p["plan_id"] for p in expected[:3]]
    assert [p["remaining_time_s"] for p in result["top_strategies"]] == pytest.approx([p["remaining_time_s"] for p in expected[:3]], abs=1e-5)
    assert all(p["delta_s"] >= 0 for p in result["top_strategies"])
    assert result["data_cutoff_time_s"] == 1000. and result["decision_context"] == context
    assert result["current_flag"]["kind"] == "SC"
    assert result["neutralisation_source"] == ("user_fixed_scenario" if scenario else "current_flag_continuation_assumption")
    assert {p["lap"] for p in result["neutralisations"] if p["kind"] == "SC"} == {10, 11, 12}
    if scenario:
        assert {p["lap"] for p in result["neutralisations"] if p["kind"] == "RED"} == {14}
    cache = engine._predict_cache(state, plans, "xgboost")
    for sensitivity in result["sensitivity"]:
        shifted = sorted((engine._evaluate(state, plan, cache, "xgboost", scenario,
            pit_shift=sensitivity["pit_loss_change_s_per_stop"]) for plan in plans),
            key=lambda p: (p["remaining_time_s"], p["plan_id"]))
        assert sensitivity["best_plan_id"] == shifted[0]["plan_id"]
        assert sensitivity["remaining_time_s"] == pytest.approx(shifted[0]["remaining_time_s"], abs=1e-5)


def test_unknown_event_fails_closed():
    # A circuit outside the 2022-2026 calendar (Portimão) has no verified rules.
    engine = StrategyEngine(FixtureStore(race="Portuguese Grand Prix"), FixtureModels())
    with pytest.raises(ValueError, match="unsupported_rules"):
        engine.predict_lap_times("fixture", "VER", 10)


def test_unmodelled_pit_transition_fails_closed():
    engine = StrategyEngine(FixtureStore(pit_in=True), FixtureModels())
    with pytest.raises(ValueError, match="pit_transition_state"):
        engine.predict_lap_times("fixture", "VER", 10)


def test_prediction_above_supported_age_is_rejected_before_model_call(engine):
    engine.store.value["tyre_age"] = 11
    with pytest.raises(ValueError, match="unsupported_tyre_age"):
        engine.predict_lap_times("fixture", "VER", 10, horizon=30)
    engine.store.value["tyre_age"] = 31
    with pytest.raises(ValueError, match="unsupported_tyre_age"):
        engine.predict_lap_times("fixture", "VER", 10, horizon=1)


def test_age_filter_rejects_every_unsupported_plan_before_ranking(engine):
    meta = engine.models.metadata()
    for values in meta["tyre_age_support"]["by_race"]["bahrain"].values():
        values["max_total_age_laps"] = 2
    engine.models.metadata = lambda: meta
    with pytest.raises(ValueError, match="no_supported_candidates"):
        engine.compare_strategies("fixture", "VER", 10, search_window=1, max_stops=1)
    assert not engine.models.calls


def test_model_ceiling_is_not_presented_as_a_fia_lap_limit(engine):
    limits = engine.tyre_usage_limits(engine._state("fixture", "VER", 10))
    assert limits["official_max_total_age_laps"] is None
    assert limits["kind"] == "model_domain_not_sporting_or_safety_limit"


def test_compound_specific_ceiling_accepts_boundary_and_rejects_next_lap(engine):
    meta = engine.models.metadata()
    meta["tyre_age_support"]["by_race"]["bahrain"]["SOFT"]["max_total_age_laps"] = 12
    engine.models.metadata = lambda: meta
    assert engine.predict_lap_times("fixture", "VER", 10, horizon=2)["predictions"][-1]["tyre_age"] == 12
    with pytest.raises(ValueError, match="unsupported_tyre_age"):
        engine.predict_lap_times("fixture", "VER", 10, horizon=3)
    assert engine.simulate_strategy("fixture", "VER", 10, [{"lap": 12, "compound": "HARD"}])["stops"][0]["lap"] == 12


def test_total_tyre_age_counts_before_cutoff_and_pit_now_can_recover(engine):
    engine.store.value.update(tyre_age=29, used_compounds=["SOFT", "HARD"])
    with pytest.raises(ValueError, match="unsupported_tyre_age"):
        engine.simulate_strategy("fixture", "VER", 10, [{"lap": 12, "compound": "HARD"}])
    assert engine.simulate_strategy("fixture", "VER", 10, [{"lap": 10, "compound": "HARD"}])["predictions"][0]["tyre_age"] == 1


def test_a_one_lap_stint_is_not_forbidden_by_invented_sporting_rule(engine):
    result = engine.simulate_strategy("fixture", "VER", 10, [{"lap": 29, "compound": "HARD"}])
    assert result["predictions"][-1]["tyre_age"] == 1


@pytest.mark.parametrize("changes", [{"used_wet_tyres": True}, {"red_flag_seen": True}])
def test_unimplemented_rule_exceptions_fail_closed(changes):
    engine = StrategyEngine(FixtureStore(**changes), FixtureModels())
    with pytest.raises(ValueError, match="unsupported_conditions"):
        engine.predict_lap_times("fixture", "VER", 10)
