"""Monte Carlo strategy comparison on real data and the frozen residual bank."""
import json

import numpy as np
import pytest

from agents.service import PitWallService
from simulator.montecarlo import ROOT, MonteCarlo, ResidualBank

CTX = {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20}


@pytest.fixture(scope="module")
def service():
    return PitWallService()


@pytest.fixture(scope="module")
def result(service):
    output = service.call_tool("run_monte_carlo", CTX)
    assert output["ok"], output["error"]
    return output["data"]


def test_residual_bank_is_independent_of_the_test_season_and_reproduces_validation():
    info = json.loads((ROOT / "artifacts" / "residual_bank.json").read_text(encoding="utf-8"))
    assert info["fit_seasons"] == [2022, 2023] and info["residual_season"] == 2024 and info["test_season_used"] is False
    assert info["reproduction_check"] is True, "stage-one model must reproduce the recorded 2024 validation error"
    bank = ResidualBank(ROOT)
    assert all(s.startswith("2024_") for s in set(bank.world_sessions))
    assert len(bank.worlds) > 1000


def test_candidates_probabilities_and_percentiles_are_consistent(service, result):
    candidates = result["candidates"]
    assert 2 <= len(candidates) <= 6 and result["samples"] == 1000
    assert sum(c["probability_fastest_among_candidates"] for c in candidates) == pytest.approx(1.0, abs=1e-6)
    assert [c["rank_by_mean"] for c in candidates] == list(range(1, len(candidates) + 1))
    means = [c["mean_remaining_time_s"] for c in candidates]
    assert means == sorted(means)
    for c in candidates:
        assert c["p5_remaining_time_s"] <= c["p50_remaining_time_s"] <= c["p95_remaining_time_s"]
        assert c["p95_remaining_time_s"] - c["p5_remaining_time_s"] > 1, "a real spread, not a point estimate"
    assert candidates[0]["probability_best_plan_faster_than_this"] is None and candidates[0]["mean_delta_vs_best_s"] == 0
    assert all(0 <= c["probability_best_plan_faster_than_this"] <= 1 for c in candidates[1:])
    # The deterministic top plan of compare_strategies is among the candidates with the same number.
    top = service.call_tool("compare_strategies", CTX)["data"]["top_strategies"][0]
    match = next(c for c in candidates if c["plan_id"] == top["plan_id"])
    assert match["deterministic_remaining_time_s"] == pytest.approx(top["remaining_time_s"], abs=1e-3)
    assert result["deterministic_best_plan_id"] == top["plan_id"]
    assert "不是贏得比賽" in result["probability_meaning"]
    assert result["stability"]["check_samples"] == 4000 and isinstance(result["stability"]["stable"], bool)
    assert result["ranking_status"] in ("clear", "uncertain")
    if result["ranking_status"] == "clear":
        assert result["probability_best_faster_than_second"] >= 0.9 and result["stability"]["stable"]


def test_same_seed_reproduces_and_another_seed_differs(service, result):
    again = service.call_tool("run_monte_carlo", CTX)["data"]
    assert again["candidates"] == result["candidates"]
    other = service.call_tool("run_monte_carlo", {**CTX, "seed": 7})["data"]
    assert other["candidates"] != result["candidates"]


def test_without_noise_the_simulation_equals_the_deterministic_engine(service, monkeypatch):
    mc = MonteCarlo(service.engine)
    bank = mc.bank("xgboost")
    monkeypatch.setattr(bank, "draw", lambda samples, laps, stints, rng, exclude_session=None: (
        np.zeros((samples, laps)), np.zeros((samples, max(stints, 1), laps)),
        {"same_set_splices_per_sample": 0, "fresh_set_splices_per_sample": 0, "held_beyond_observed_data": 0,
         "independent_fresh_stint_draws": 0, "excluded_session": None, "worlds_used": 0}))
    monkeypatch.setattr(mc, "_pit_sigma", lambda state: (1e-12, "test"))
    quiet = mc.run(**CTX, samples=200, scenario={"kind": "SC", "start_lap": 25, "end_lap": 27})
    for c in quiet["candidates"]:
        assert c["mean_remaining_time_s"] == pytest.approx(c["deterministic_remaining_time_s"], abs=1e-3)
        assert c["p5_remaining_time_s"] == pytest.approx(c["p95_remaining_time_s"], abs=1e-3)


def test_plan_layout_routes_laps_to_same_set_or_fresh_stint_residuals(service):
    mc = MonteCarlo(service.engine)
    regime, position = mc._plan_layout({}, [{"lap": 27, "compound": "HARD"}, {"lap": 45, "compound": "MEDIUM"}], 20, 57)
    assert list(regime[:7]) == [0] * 7 and list(position[:7]) == list(range(7)), "laps 21-27 keep the decision tyres"
    assert regime[7] == 1 and position[7] == 0, "lap 28 is age 1 of the first fresh set"
    assert regime[25] == 2 and position[25] == 0, "lap 46 is age 1 of the second fresh set"


def test_analysed_race_never_samples_its_own_residuals(service):
    data = service.call_tool("run_monte_carlo", {"session_id": "2024_bahrain_R", "driver": "VER", "as_of_lap": 20, "samples": 300})["data"]
    bank = MonteCarlo(service.engine).bank("xgboost")
    assert data["sampling"]["excluded_session"] == "2024_bahrain_R"
    assert data["sampling"]["worlds_used"] == len(bank.worlds) - int((bank.world_sessions == "2024_bahrain_R").sum())
    allowed = bank.same.exclude("2024_bahrain_R")
    assert not any(bank.same.sessions[i] == "2024_bahrain_R" for pool in allowed for i in pool)


def test_monte_carlo_arguments_fail_closed(service):
    for bad in ({"samples": 100}, {"samples": "1000"}, {"candidates": 1}, {"future_weather": 1}):
        out = service.call_tool("run_monte_carlo", {**CTX, **bad})
        assert not out["ok"] and out["error"]["code"] == "invalid_arguments"
    future = service.call_tool("run_monte_carlo", {**CTX, "as_of_lap": 99})
    assert not future["ok"] and future["data"] is None


def test_monte_carlo_api_endpoint():
    from fastapi.testclient import TestClient
    from backend.app import app
    client = TestClient(app)
    response = client.post("/api/montecarlo", json={**CTX, "samples": 300})
    assert response.status_code == 200, response.text
    assert response.json()["data"]["samples"] == 300 and response.json()["tool"] == "run_monte_carlo"
    assert client.post("/api/montecarlo", json={**CTX, "samples": 100}).status_code == 422
    assert client.post("/api/montecarlo", json={**CTX, "future_weather": 1}).status_code == 422
    assert client.get("/static/montecarlo.js").status_code == 200
