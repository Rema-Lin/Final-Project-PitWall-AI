"""Decision-clock, API and production screen-dispatch boundary regressions."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agents.context import ScreenContext
from agents.evidence import normalize
from agents.runtime import AgentRuntime
from agents.runtime import _Run
from agents.mcp_client import DirectToolClient
from backend import app as backend
from data_pipeline.decision import current_flag
from scripts.reviewer_eval import evaluate
from tests.test_agent_runtime import CTX, SCREEN, ScriptedLLM, graph_steps


def test_complete_screen_dispatch_skips_one_model_call_and_keeps_mode():
    steps = graph_steps([{"accept": True, "issues": []}])[1:]
    llm = ScriptedLLM(steps)
    result = AgentRuntime(llm, DirectToolClient(), save_traces=False).run("現在應不應該進站？", SCREEN, "C3")
    assert result["status"] == "answered", result
    assert result["budget"]["used"]["model_calls"] == 4
    assert next(e for e in result["trace"] if e["event"] == "assignment")["method"] == "complete_screen_context"
    for call in llm.calls[-2:]:
        assert "模式=當下決策" in call["system"]


@pytest.mark.parametrize("question", [
    "查2024年巴林VER已完成20圈的胎況", "查2025蒙扎VER已完成20圈的胎況",
    "查2025年義大利VER已完成20圈的胎況", "查2025巴林Hamilton已完成20圈的胎況",
    "查2025巴林HAM已完成20圈的胎況", "查2025_belgium_R VER的胎況",
])
def test_screen_dispatch_leaves_named_overrides_to_supervisor(question):
    runtime = AgentRuntime(ScriptedLLM([]), DirectToolClient(), save_traces=False)
    run = _Run(runtime, question, SCREEN, "C3", None, "named-override")
    assert run.screen_assignment() is None


def test_screen_dispatch_does_not_match_track_inside_other_track_name():
    screen = ScreenContext(session_id="2025_spain_R", driver="VER", as_of_lap=20)
    runtime = AgentRuntime(ScriptedLLM([]), DirectToolClient(), save_traces=False)
    run = _Run(runtime, "2025 spain VER目前胎況如何", screen, "C3", None, "track-boundary")
    assert run.screen_assignment()["session_id"] == "2025_spain_R"


def test_reviewer_eval_uses_runtime_and_counts_false_accepts():
    report = evaluate(ScriptedLLM([json.dumps({"accept": True, "issues": []})] * 20), DirectToolClient())
    assert report["cases"] == 20 and report["false_accept_rate"] == 1 and report["false_reject_rate"] == 0
    assert report["model_error_rate"] == 0


def test_timestamped_rcm_uses_observed_clock_not_future_finish(tmp_path):
    raw = tmp_path / "data/raw"
    archive = raw / "fixture_archive"
    archive.mkdir(parents=True)
    pd.DataFrame({"LapStartTime": pd.to_timedelta([800., 2000.], unit="s"),
                  "lSD": ["2025-01-01T00:13:20", "2099-01-01T00:00:00"]}).to_parquet(raw / "fixture_laps.parquet")
    path = archive / "rcm.json"
    messages = {"time": ["2025-01-01T00:15:00", "2025-01-01T00:17:00"],
                "msg": ["SAFETY CAR DEPLOYED", "GREEN FLAG"], "flag": ["None", "GREEN"], "scope": ["Track", "Track"]}
    path.write_text(json.dumps(messages), encoding="utf-8")
    prefix = pd.DataFrame({"lap_end_s": [950.], "track_status": ["1"]})
    result = current_flag(prefix, 950., tmp_path, "fixture")
    assert result["kind"] == "SC" and result["source"] == "timestamped_rcm_observed_lap_clock"
    messages["time"][1] = "2099-01-01T00:00:00"
    messages["flag"][1] = "RED"
    path.write_text(json.dumps(messages), encoding="utf-8")
    assert current_flag(prefix, 950., tmp_path, "fixture") == result


def test_catalogue_and_unknown_driver_http_boundaries():
    client = TestClient(backend.app)
    races = client.get("/api/races")
    assert races.status_code == 200
    result = client.get("/api/decision-default", params={"session_id": CTX["session_id"], "driver": "ZZZ"})
    assert result.status_code == 404


def test_missing_artifact_is_503(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("synthetic missing artifact")
    monkeypatch.setattr(backend, "service", missing)
    client = TestClient(backend.app)
    assert client.post("/api/montecarlo", json=CTX).status_code == 503


def test_evaluation_skips_corrupt_reports_and_compresses(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "field_backtest.json").write_text("{bad", encoding="utf-8")
    (reports / "prototype_summary.json").write_text(json.dumps({"large": "x" * 2000}), encoding="utf-8")
    (reports / "unrelated.json").write_text(json.dumps({"unused": True}), encoding="utf-8")
    monkeypatch.setattr(backend, "ROOT", tmp_path)
    response = TestClient(backend.app).get("/api/evaluation", headers={"accept-encoding": "gzip"})
    assert set(response.json()["reports"]) == {"prototype_summary"}
    assert response.headers["content-encoding"] == "gzip"
