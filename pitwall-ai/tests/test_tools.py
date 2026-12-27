"""Synthetic fixture tests only; these do not produce research accuracy metrics."""
import copy
import asyncio
from pathlib import Path

import pandas as pd
import pytest

from agents.service import EvidenceError, PitWallService, validate_evidence


class FakeStore:
    def list_races(self):
        return [{"session_id": "fixture", "season": 2025, "race": "Fixture", "total_laps": 57, "drivers": ["VER"], "supported": True, "source": "synthetic_unit_test"}]

    def state(self, session_id, driver, as_of_lap):
        if session_id != "fixture" or driver != "VER" or as_of_lap > 57:
            raise ValueError("Unknown or unavailable state")
        return {"session_id": session_id, "driver": driver, "lap": as_of_lap, "total_laps": 57, "compound": "MEDIUM", "used_compounds": ["MEDIUM"], "source": "synthetic_unit_test"}

    def laps(self, session_id):
        return pd.DataFrame([
            {"driver": "VER", "lap": 1, "stint": 1, "compound": "MEDIUM", "pit_in": False, "lap_time_s": 95.0},
            {"driver": "VER", "lap": 20, "stint": 1, "compound": "MEDIUM", "pit_in": True, "lap_time_s": 95.0},
            {"driver": "VER", "lap": 21, "stint": 2, "compound": "HARD", "pit_in": False, "lap_time_s": 120.0},
            {"driver": "HAM", "lap": 1, "stint": 1, "compound": "SOFT", "pit_in": False, "lap_time_s": 99.0},
        ])


class FakeEngine:
    def compare_strategies(self, **kwargs):
        return {"session_id": kwargs["session_id"], "driver": kwargs["driver"], "data_cutoff_lap": kwargs["as_of_lap"], "model_version": "fixture", "rules_version": "fixture-dry", "ranking_status": "insufficient_evidence", "candidate_count": 3, "top_strategies": [{"plan_id": "fixture-plan", "stops": [{"lap": 20, "compound": "HARD"}], "remaining_time_s": 3500.12345, "delta_s": 0.0}], "assumptions": ["synthetic_unit_test"]}


@pytest.fixture
def service(tmp_path):
    skill = tmp_path / "skills" / "pit-window-analysis"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("synthetic unit-test workflow", encoding="utf-8")
    return PitWallService(root=tmp_path, store=FakeStore(), engine=FakeEngine())


def test_strict_schema_refuses_coercions_unknown_args_and_missing_context(service):
    for arguments in ({"session_id": "fixture", "driver": "VER", "as_of_lap": "20"}, {"session_id": "fixture", "driver": "VER", "as_of_lap": True}, {"session_id": "fixture", "driver": "VER"}, {"session_id": "fixture", "driver": "VER", "as_of_lap": 20, "future_weather": 99}):
        result = service.call_tool("get_race_state", arguments)
        assert not result["ok"]
        assert result["error"]["code"] == "invalid_arguments"


def test_stint_history_is_cutoff_and_driver_scoped(service):
    result = service.call_tool("get_stint_history", {"session_id": "fixture", "driver": "VER", "as_of_lap": 20})
    assert result["ok"]
    assert len(result["data"]["stints"]) == 1
    assert result["data"]["stints"][0]["last_observed_lap"] == 20
    assert result["data"]["stints"][0]["compound"] == "MEDIUM"


def test_mc_without_residual_bank_fails_closed_without_fabricated_distribution(service):
    result = service.call_tool("run_monte_carlo", {"session_id": "fixture", "driver": "VER", "as_of_lap": 20})
    assert not result["ok"]
    assert result["error"]["code"] == "data_or_model_unavailable" and "residual_bank_unavailable" in result["error"]["message"]
    assert result["data"] is None


def test_bad_state_and_unknown_tool_recover(service):
    args = {"session_id": "fixture", "driver": "VER", "as_of_lap": 100}
    assert service.call_tool("get_race_state", args)["error"]["code"] == "invalid_state_or_strategy"
    assert service.call_tool("hallucinated_tool", {})["error"]["code"] == "unknown_tool"
    assert service.call_tool("list_races", {})["ok"]


def test_replay_cannot_expose_future_rows(service):
    result = service.call_tool("render_scenario", {"session_id": "fixture", "driver": "VER", "as_of_lap": 20})
    assert result["ok"]
    assert [r["lap"] for r in result["data"]["historical"]] == [1, 20]
    assert result["data"]["simulation"] is None


def test_analyze_has_validated_evidence_and_honest_runner_label(service):
    result = service.analyze("fixture", "VER", 20, "現在該進站嗎？")
    assert result["ok"], result
    assert result["data"]["runner_mode"] == "deterministic_cpu_no_llm"
    assert result["data"]["review"]["passed"]
    assert result["data"]["review"]["llm_semantic_review"] is False
    assert len(result["data"]["evidence_refs"]) == 2
    assert "證據不足" in result["data"]["recommendation"]["text"]
    assert len(list(service.trace_dir.glob("*.json"))) == 1


@pytest.mark.parametrize("field,value", [("value", 3501), ("value", True), ("value", "3500.12345"), ("unit", "ms"), ("plan_id", "wrong"), ("driver", "HAM"), ("as_of_lap", 21), ("field", "top_strategies.0.made_up")])
def test_evidence_rejects_wrong_field_unit_plan_value_context(service, field, value):
    context = {"session_id": "fixture", "driver": "VER", "as_of_lap": 20}
    output = service.call_tool("compare_strategies", context)
    ref = {**context, "trace_id": output["trace_id"], "field": "top_strategies.0.remaining_time_s", "plan_id": "fixture-plan", "unit": "s", "value": 3500.12345}
    validate_evidence([ref], {output["trace_id"]: output}, context)
    ref[field] = value
    with pytest.raises(EvidenceError):
        validate_evidence([ref], {output["trace_id"]: output}, context)


def test_evidence_failure_blocks_recommendation(service):
    service.engine.compare_strategies = lambda **kwargs: {"top_strategies": [{"plan_id": "bad", "stops": [], "remaining_time_s": "3500", "delta_s": 0}], "ranking_status": "clear"}
    result = service.analyze("fixture", "VER", 20)
    assert not result["ok"]
    assert result["error"]["code"] == "analysis_validation_failed"
    assert "recommendation" not in result["data"]


def test_scenario_cannot_start_in_observed_history(service):
    result = service.call_tool("compare_strategies", {"session_id": "fixture", "driver": "VER", "as_of_lap": 20, "scenario": {"kind": "SC", "start_lap": 19, "end_lap": 21}})
    assert not result["ok"]


def test_mcp_schema_and_raw_arguments_are_strict_before_sdk_coercion(monkeypatch, service):
    from mcp.server.fastmcp.exceptions import ToolError
    from mcp_server import server
    monkeypatch.setattr(server, "service", lambda: service)
    tools = asyncio.run(server.mcp.list_tools())
    schema = next(t.inputSchema for t in tools if t.name == "get_race_state")
    assert schema["additionalProperties"] is False
    assert schema["properties"]["as_of_lap"]["minimum"] == 1
    for bad in (True, "20", 20.0):
        with pytest.raises(ToolError):
            asyncio.run(server.mcp.call_tool("get_race_state", {"session_id": "fixture", "driver": "VER", "as_of_lap": bad}))
    with pytest.raises(ToolError):
        asyncio.run(server.mcp.call_tool("get_race_state", {"session_id": "fixture", "driver": "VER", "as_of_lap": 20, "future_weather": 99}))
