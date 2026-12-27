"""The website's shorter tyre stints limit only what the system suggests, never the user's plan or the frozen engine."""
import json

import pytest

from agents.service import PitWallService
from simulator.engine import StrategyEngine
from simulator.site_limits import LIMITS_PATH, SiteFieldEngine

NOR = {"session_id": "2025_hungary_R", "driver": "NOR", "as_of_lap": 30}
LIMITS = json.loads(LIMITS_PATH.read_text(encoding="utf-8"))["suggested_max_total_age_laps"]


@pytest.fixture(scope="module")
def service():
    return PitWallService()


def stints(state, stops):
    compound, age, previous = state["compound"], int(state["tyre_age"]), state["as_of_lap"]
    for stop in [*stops, {"lap": int(state["total_laps"]), "compound": None}]:
        if stop["lap"] > previous:
            yield compound, age + stop["lap"] - previous
        compound, age, previous = stop["compound"], 0, stop["lap"]


def test_the_limits_are_the_chosen_ones():
    assert LIMITS == {"HARD": 35, "MEDIUM": 30, "SOFT": 20}


def test_every_suggestion_stays_within_the_limits(service):
    state = service.engine._state(*NOR.values())
    best = service.call_tool("optimize_race_time", NOR)["data"]
    single = service.call_tool("compare_strategies", {**NOR, "search_window": 10, "max_stops": 2})["data"]
    plans = [best["recommended"], *best["top_plans"], *single["top_strategies"]]
    assert len(plans) > 3
    assert all(laps <= LIMITS[tyre] for plan in plans for tyre, laps in stints(state, plan["stops"]))


def test_a_lower_track_limit_is_kept(service):
    state = {"race": "Bahrain Grand Prix", "season": 2025}
    plain, field = (e.tyre_usage_limits(state)["model_max_total_age_laps"] for e in (service.engine, service.field.engine))
    assert all(field[t] == min(plain[t], LIMITS[t]) for t in LIMITS) and field["HARD"] == plain["HARD"] == 30
    assert field["WET"] == plain["WET"]


def test_the_users_own_plan_keeps_the_models_range(service):
    """The real plan of this race runs 39 laps on hard tyres: more than the suggestions may use."""
    real = [{"lap": 31, "compound": "HARD"}]
    result = service.call_tool("simulate_field", {**NOR, "stops": real})
    assert result["ok"], result["error"]
    assert service.call_tool("simulate_strategy", {**NOR, "stops": real})["ok"]
    assert not service.call_tool("simulate_field", {**NOR, "stops": [{"lap": 30, "compound": "SOFT"}]})["ok"]


def test_a_question_that_allows_too_few_stops_is_still_answered(service):
    result = service.call_tool("compare_strategies", {**NOR, "search_window": 1, "max_stops": 1})
    assert result["ok"], result["error"]


def test_the_plain_engine_is_unchanged(service):
    plain = StrategyEngine(service.store, service.models)
    assert type(plain).tyre_usage_limits is StrategyEngine.tyre_usage_limits
    assert isinstance(service.field.engine, SiteFieldEngine)
    state = plain._state(*NOR.values())
    assert plain.tyre_usage_limits(state)["model_max_total_age_laps"]["HARD"] == 41
