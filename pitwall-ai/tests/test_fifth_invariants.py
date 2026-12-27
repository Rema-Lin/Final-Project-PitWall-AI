"""Real-data no-future invariants and explicit wet/incident assumptions."""
import numpy as np
import pandas as pd
import pytest

from agents.service import PitWallService
from data_pipeline.store import RaceStore
from ml.weather import weather_predictions
from simulator.engine import StrategyEngine
from simulator.field import FieldSimulator, _plan_dicts
from simulator.incidents import IncidentModel

CTX = {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20}


def test_all_enumerated_plans_obey_engine_rules():
    field = FieldSimulator()
    ctx = field._context(CTX["session_id"], CTX["as_of_lap"], "model_best", None, "xgboost", anchor_driver="VER")
    state = field.engine._state(**CTX)
    plans = field._enumerate(ctx, "VER")
    assert len(plans) > 10
    for _, stops in plans:
        assert field.engine._validate_stops(state, _plan_dicts(stops)) == _plan_dicts(stops)


@pytest.mark.parametrize("tool,arguments,field", [
    ("run_monte_carlo", {"samples": 200, "candidates": 2}, "candidates"),
    ("run_field_monte_carlo", {"samples": 200, "candidates": 2}, "candidates"),
    ("render_scenario", {"stops": [{"lap": 27, "compound": "HARD"}]}, "simulation"),
])
def test_future_corruption_does_not_change_decision_output(tool, arguments, field):
    class CorruptedStore(RaceStore):
        def laps(self, session_id):
            frame = super().laps(session_id)
            future = frame["lap"] > CTX["as_of_lap"]
            frame.loc[future, ["lap_time_s", "recent_pace_s", "air_temp_c", "track_temp_c"]] = 9999.
            frame.loc[future, "pit_in"] = True
            frame.loc[future, "track_status"] = "5"
            frame.loc[future, "compound"] = "WET"
            return frame
    clean = PitWallService()
    altered = PitWallService(store=CorruptedStore())
    a = clean.call_tool(tool, {**CTX, **arguments})
    b = altered.call_tool(tool, {**CTX, **arguments})
    assert a["ok"] and b["ok"], (a["error"], b["error"])
    assert a["data"][field] == b["data"][field]


def test_wet_prediction_uses_declared_age_and_unobserved_compound_assumptions():
    rows = [{"compound": "INTERMEDIATE", "reference_compound": "INTERMEDIATE", "tyre_age": 12,
             "reference_tyre_age": 10, "recent_pace_s": 110.},
            {"compound": "WET", "reference_compound": "INTERMEDIATE", "tyre_age": 12,
             "reference_tyre_age": 10, "recent_pace_s": 110.}]
    result = weather_predictions(rows, [90., 90.])
    np.testing.assert_allclose(result, [110.06, 113.06])


def test_random_events_do_not_overlap_fixed_flags():
    model = IncidentModel()
    calibrated = model.calibrate("new_track_fixture", exclude_session="2024_bahrain_R")
    assert calibrated["circuit_factor"] == 1.
    assert calibrated["excluded_session"] == "2024_bahrain_R"
    forced = {**calibrated, "hazard_by_third": [1., 1., 1.]}
    fixed = {lap: "SC" for lap in range(25, 30)}
    events = model.sample_events(forced, np.random.default_rng(42), 20, 57, fixed)
    assert events
    assert not {lap["lap"] for event in events for lap in event["laps"]} & set(fixed)


@pytest.mark.slow
def test_cpu_endpoint_performance():
    from fastapi.testclient import TestClient
    from backend.app import app
    from scripts.benchmark import performance_checks
    rows = performance_checks(TestClient(app))
    assert all(r["passed"] for r in rows), rows
