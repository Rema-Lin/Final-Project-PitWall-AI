"""Integration checks against real cached data, plus HTTP boundary checks."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import ROOT, app, service

client = TestClient(app)


def test_cpu_only_health_and_local_assets():
    result = client.get("/api/health")
    assert result.json()["runtime"] == "cpu"
    import os
    assert result.json()["llm_enabled"] is bool(os.environ.get("LLM_API_KEY"))
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_invalid_input_rejected_before_analysis():
    context = {"session_id": "x", "driver": "VER"}
    for value in (0, True, "20", 20.5):
        assert client.post("/api/montecarlo", json={**context, "as_of_lap": value}).status_code == 422
    unknown = service().call_tool("simulate_strategy", {**context, "as_of_lap": 20, "stops": [{"lap": 21, "compound": "UNKNOWN"}]})
    assert unknown["error"]["code"] == "invalid_arguments"


def test_own_plan_input_is_checked():
    context = {"session_id": "2025_hungary_R", "driver": "NOR", "as_of_lap": 30}
    for stops in ([{"lap": 40, "compound": "UNKNOWN"}], [{"lap": "40", "compound": "SOFT"}], [{"lap": n, "compound": "SOFT"} for n in (35, 45, 55)]):
        assert client.post("/api/plan", json={**context, "stops": stops}).status_code == 422
    refused = client.post("/api/plan", json={**context, "stops": [{"lap": 20, "compound": "HARD"}]})
    assert refused.status_code == 400 and "stop outside remaining race" in refused.json()["error"]["message"]
    for own in ("40", "40-SOFT;", "35-HARD,45-HARD,55-SOFT"):
        assert client.get("/api/review", params={**context, "own": own}).status_code == 422


def test_removed_strategy_routes_stay_removed():
    """Picking your own plan is served by /api/plan and /api/review only."""
    paths = {route.path for route in app.routes}
    assert not paths & {"/api/analyze", "/api/simulate", "/api/scenario", "/api/field/optimize", "/api/field/simulate", "/ws/analyze"}


@pytest.fixture
def real_context():
    from data_pipeline.store import RaceStore
    if not (ROOT / "artifacts" / "metadata.json").exists() and not list((ROOT / "artifacts").glob("*.joblib")):
        pytest.skip("Build real data/model artifacts before integration tests")
    # The manifest is in calendar order now (2025 opens with the wet Australian GP): use the dry held-out Bahrain race.
    races = [r for r in RaceStore().list_races() if r["season"] == 2025 and r["supported"] and r["track"] == "bahrain"]
    assert races, "Frozen test season must be present"
    return {"session_id": races[0]["session_id"], "driver": "VER", "as_of_lap": 20}


def test_real_state_cutoff_and_display_only_replay(real_context):
    result = client.get("/api/state", params=real_context)
    assert result.status_code == 200, result.text
    assert result.json()["data_cutoff_lap"] == 20
    replay = client.get("/api/replay", params={k:v for k,v in real_context.items() if k != "as_of_lap"}).json()
    assert replay["mode"] == "historical_replay_only"
    assert any(row["lap"] > 20 for row in replay["laps"])
    assert "future_weather" not in result.text


def test_real_strategy_analysis_is_reviewed_and_cites_evidence(real_context):
    data = service().analyze(**real_context)["data"]
    assert data["review"]["passed"] is True
    assert data["evidence_refs"] and data["comparison"]["top_strategies"][0]["plan_id"]


def test_real_manual_stop_and_explicit_sc_scenario(real_context):
    request = {**real_context, "stops": [{"lap": 23, "compound": "HARD"}, {"lap": 40, "compound": "MEDIUM"}], "scenario": {"kind": "SC", "start_lap": 21, "end_lap": 23}}
    result = service().call_tool("simulate_strategy", request)
    assert result["ok"], result["error"]
    plan = result["data"]
    assert plan["stops"][0]["lap"] == 23
    assert plan["scenario"]["kind"] == "SC"
    assert plan["pit_loss_s"] > 0
    next_lap = next(row for row in plan["predictions"] if row["lap"] == 24)
    assert next_lap["tyre_age"] == 1
    request["scenario"]["start_lap"] = 2
    assert service().call_tool("simulate_strategy", request)["error"]["code"] == "invalid_state_or_strategy"


@pytest.mark.parametrize("stop_lap", [20, 23])
def test_scenario_shared_clock_pit_and_reference_match_model(real_context, stop_lap):
    request = {
        **real_context, "stops": [{"lap": stop_lap, "compound": "HARD"}, {"lap": 40, "compound": "MEDIUM"}],
        "scenario": {"kind": "VSC", "start_lap": 21, "end_lap": 23},
    }
    result = service().call_tool("render_scenario", request)
    assert result["ok"], result["error"]
    data = result["data"]
    assert max(row["lap"] for row in data["historical"]) == real_context["as_of_lap"]
    assert data["simulation_label"] == "counterfactual_progress_not_gps"
    for name, plan in (("selected", data["simulation"]), ("baseline", data["baseline"])):
        segments = data["timeline"][name]
        if not segments:
            assert name == "baseline" and plan["status"] == "unavailable"
            assert not data["pit_events"][name]
            continue
        assert segments[0]["start_time_s"] == 0
        assert segments[-1]["end_time_s"] == pytest.approx(plan["remaining_time_s"], abs=0.0001)
        for first, second in zip(segments, segments[1:]):
            assert first["end_time_s"] == second["start_time_s"]
        pits = data["pit_events"][name]
        assert sum(pit["duration_s"] for pit in pits) == pytest.approx(plan["pit_loss_s"])
        for pit in pits:
            assert pit["progress_from"] == pit["progress_to"] == pit["lap"]
            next_lap = next(s for s in segments if s["kind"] == "lap" and s["lap"] == pit["lap"] + 1)
            assert next_lap["compound"] == pit["compound"]
            assert next_lap["tyre_age"] == 1
    assert data["pit_events"]["selected"][0]["lap"] == stop_lap
    assert data["duration_s"] == max(s[-1]["end_time_s"] for s in data["timeline"].values() if s)
    if stop_lap == real_context["as_of_lap"]:
        assert data["timeline"]["selected"][0]["kind"] == "pit"


def test_scenario_rejects_invalid_and_historical_stops(real_context):
    result = service().call_tool("render_scenario", {**real_context, "stops": [{"lap": 19, "compound": "HARD"}]})
    assert result["ok"] is False and result["error"]["code"] == "invalid_state_or_strategy"


def test_real_tyre_caps_are_development_only_and_reject_old_favourite(real_context):
    result = service().call_tool("simulate_strategy", {**real_context, "stops": []})
    assert "unsupported_tyre_age" in result["error"]["message"]
    analysis = service().analyze(**real_context)["data"]["comparison"]
    limits = analysis["tyre_usage_limits"]
    assert limits["official_max_total_age_laps"] is None
    assert all(not sid.startswith("2025_") for sid in limits["development_sessions"])
    assert analysis["historical_improvement_verified"] is False
    for plan in analysis["top_strategies"]:
        for row in plan["predictions"]:
            assert row["tyre_age"] <= limits["model_max_total_age_laps"][row["compound"]]


def test_actual_history_is_display_only_and_matches_real_result(real_context):
    data = client.get("/api/history", params={"session_id": real_context["session_id"]}).json()
    assert data["mode"] == "historical_display_only"
    order = [car["driver"] for car in data["drivers"]]
    assert order[:6] == ["PIA", "RUS", "NOR", "LEC", "HAM", "VER"], "2025 Bahrain real classification"
    ver = next(car for car in data["drivers"] if car["driver"] == "VER")
    assert ver["final_position"] == 6 and next(lap["position"] for lap in ver["laps"] if lap["lap"] == 20) == 8
    assert all(isinstance(lap["position"], int) for car in data["drivers"] for lap in car["laps"] if lap["position"] is not None)
    sai = next(car for car in data["drivers"] if car["driver"] == "SAI")
    assert sai["finished"] is False and sai["status"] == "retired_after_lap_45"
    source = "\n".join((ROOT / path).read_text(encoding="utf-8") for path in ("agents/service.py", "simulator/engine.py", "simulator/field.py"))
    assert ".history(" not in source, "decision tools never read the full actual race"
    assert client.get("/api/history", params={"session_id": "nope"}).status_code == 404


def test_history_lines_cars_up_in_official_grid_order():
    data = client.get("/api/history", params={"session_id": "2023_italy_R"}).json()
    grid = sorted((c for c in data["drivers"] if c.get("grid_position")), key=lambda c: c["grid_position"])
    assert [c["driver"] for c in grid[:4]] == ["SAI", "VER", "LEC", "RUS"]
    assert [c["grid_position"] for c in grid] == list(range(1, 20)), "TSU never started and leaves no gap"
    assert data["grid_source_url"].endswith("/starting-grid")
    # Gasly started from the pit lane in Japan 2022 and is not on the official grid: he goes to the back.
    japan = client.get("/api/history", params={"session_id": "2022_japan_R"}).json()["drivers"]
    assert max((c for c in japan if c.get("grid_position")), key=lambda c: c["grid_position"])["driver"] == "GAS"
    grids = json.loads((ROOT / "data" / "starting_grids.json").read_text(encoding="utf-8"))
    races = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert set(grids) == {m["session_id"] for m in races}, "every race has its grid"
    decision = "\n".join(p.read_text(encoding="utf-8") for d in ("agents", "simulator", "ml", "mcp_server", "data_pipeline") for p in (ROOT / d).rglob("*.py"))
    assert "starting_grids" not in decision, "the grid is for the replay only"


def test_japan_official_classification_and_decision_distance_are_separate():
    data = client.get("/api/history", params={"session_id": "2022_japan_R"}).json()
    assert data["total_laps"] == 28 and data["classification_verified"] is True
    assert [c["driver"] for c in data["drivers"][:3]] == ["VER", "PER", "LEC"]
    assert sum(c["finished"] for c in data["drivers"]) == 18
    lec = next(c for c in data["drivers"] if c["driver"] == "LEC")
    assert lec["penalty_s"] == 5 and lec["penalties_included_in_result"] is True
    assert all(lap["lap"] <= 28 for c in data["drivers"] for lap in c["laps"])
    state = client.get("/api/state", params={"session_id": "2022_japan_R", "driver": "VER", "as_of_lap": 20}).json()["data"]
    assert state["total_laps"] == 53 and state["remaining_laps"] == 33
    assert "observed_total_laps" not in state and state["distance_verified"]
    assert state["data_cutoff_time_s"] == state["decision_context"]["as_of_time_s"]


def test_unverified_results_and_distances_are_explicitly_labelled(monkeypatch):
    # Every cached race now has an official snapshot, so the fallback is exercised by hiding it.
    import data_pipeline.store as store_module
    monkeypatch.setattr(store_module, "load_classification", lambda root, session_id: None)
    monkeypatch.setattr(store_module, "distance_reference", lambda session_id, root=None: {
        "scheduled_laps": None, "decision_total_laps": None, "distance_verified": False, "distance_source": None})
    data = client.get("/api/history", params={"session_id": "2024_bahrain_R"}).json()
    assert data["classification_verified"] is False
    assert data["classification_source"] == "timing_inferred_not_official"
    state = client.get("/api/state", params={"session_id": "2024_bahrain_R", "driver": "VER", "as_of_lap": 20}).json()["data"]
    assert state["distance_verified"] is False
    assert any("Scheduled race distance is unverified" in note for note in state["quality"]["limitations"])


def test_registry_races_use_official_order_and_only_verified_distances():
    data = client.get("/api/history", params={"session_id": "2024_belgium_R"}).json()
    assert data["classification_verified"] is True and data["drivers"][0]["driver"] == "HAM"
    russell = next(c for c in data["drivers"] if c["driver"] == "RUS")
    assert russell["status"] == "DSQ" and russell["classified"] is False and russell["final_position"] is None
    state = client.get("/api/state", params={"session_id": "2024_bahrain_R", "driver": "VER", "as_of_lap": 20}).json()["data"]
    assert state["distance_verified"] is True and state["total_laps"] == state["scheduled_laps"] == 57
    shortened = client.get("/api/state", params={"session_id": "2024_saopaulo_R", "driver": "VER", "as_of_lap": 40}).json()["data"]
    assert shortened["distance_verified"] is False and shortened["scheduled_laps"] == 71
    assert any("Scheduled race distance is unverified" in note for note in shortened["quality"]["limitations"])
