"""Chat API over the application's real MCP stdio client, with a scripted model double."""
import json

import pytest
from fastapi.testclient import TestClient

import backend.app as backend
from agents.mcp_client import MCPToolClient
from agents.runtime import AgentRuntime
from agents.schemas import TOOL_DESCRIPTIONS, TOOL_SCHEMAS
from tests.test_agent_runtime import CTX, ScriptedLLM, call, payload_of

client = TestClient(backend.app)


@pytest.fixture(scope="module")
def mcp():
    tools = MCPToolClient().start()
    yield tools
    tools.close()


@pytest.fixture
def scripted(mcp):
    def install(steps):
        backend._agent["runtime"] = AgentRuntime(ScriptedLLM(steps), mcp, save_traces=False)
    yield install
    backend._agent["runtime"] = None


def author_from_last(text_for, field):
    """The Supervisor's written answer: one sentence from the newest evidence that has the field, with its citation."""
    def step(messages):
        view = next(e for e in reversed(payload_of(messages[-1])["evidence"]) if field in e["facts"])
        return json.dumps({"summary_zh": text_for(view["facts"]), "citations": [f"{view['ref']}.{field}"]}, ensure_ascii=False)
    return step


def steps():
    """Four roles with Skills on a chosen screen: the assignment needs no model call."""
    return [[call("get_race_state", **CTX)], [call("compare_strategies", **CTX)],
            author_from_last(lambda f: f"單車模擬預估剩餘時間 {f['remaining_time_s']} 秒；這是模擬。", "remaining_time_s"),
            '{"accept": true, "issues": []}']


def test_mcp_client_lists_shared_definitions_and_reads_resources_and_prompt(mcp):
    listed = {t["name"]: t for t in mcp.list_tools()}
    assert set(listed) == set(TOOL_SCHEMAS)
    for name, tool in listed.items():
        assert tool["description"] == TOOL_DESCRIPTIONS[name], "one shared description source"
        assert tool["input_schema"] == TOOL_SCHEMAS[name].model_json_schema()
    compounds = listed["predict_lap_times"]["input_schema"]["properties"]["compound"]["anyOf"][0]["enum"]
    assert {"INTERMEDIATE", "WET"} <= set(compounds)
    assert "pitwall://skills" in mcp.list_resources() and "pit-window-analysis" in mcp.read_resource("pitwall://skills")
    assert "get_race_state" in mcp.get_prompt("race_engineer_briefing", {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": "20"})
    assert mcp.server_info["name"] == "F1 PitWall CPU Prototype"
    rejected = mcp.call_tool("get_race_state", {**CTX, "as_of_lap": "20"})
    assert rejected["ok"] is False and rejected["error"]["code"] == "invalid_arguments"
    wet = mcp.call_tool("predict_lap_times", {**CTX, "horizon": 2, "compound": "WET"})
    assert wet.get("error", {}).get("code") != "invalid_arguments" if not wet["ok"] else True, "function signature accepts the shared enum"


def test_chat_over_mcp_matches_direct_tool_numbers(scripted, mcp):
    scripted(steps())
    response = client.post("/api/chat", json={**CTX, "question": "現在應不應該進站？", "architecture": "C4",
                                              "analysis_id": "abcdef12-test", "context_version": "ctx-1"})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "answered" and result["analysis_id"] == "abcdef12-test" and result["context_version"] == "ctx-1"
    assert result["tool_transport"]["transport"] == "mcp_stdio_official_sdk_client"
    direct = backend.service().analyze(**CTX)["data"]["comparison"]["top_strategies"][0]
    ref = result["answer"]["evidence_refs"][0]
    assert ref["value"] == direct["remaining_time_s"] and ref["plan_id"] == direct["plan_id"], "chat and the strategy tools share one calculation"


def test_websocket_streams_steps_before_result(scripted):
    scripted(steps())
    with client.websocket_connect("/ws/chat") as socket:
        socket.send_json({**CTX, "question": "現在應不應該進站？", "analysis_id": "ws-analysis-1", "context_version": "v9"})
        events = []
        while True:
            message = socket.receive_json()
            events.append(message)
            if message["event"] in ("result", "error"):
                break
    assert events[-1]["event"] == "result" and events[-1]["data"]["status"] == "answered"
    stepped = [e["data"] for e in events[:-1]]
    completed = [e for e in stepped if not e.get("live")]
    assert [e["seq"] for e in completed] == sorted(e["seq"] for e in completed) and len(completed) >= 6
    # Live "started" notices reach the socket before the step they announce completes.
    kinds = [e["event"] for e in stepped]
    assert kinds.index("tool_started") < kinds.index("tool_completed") and kinds.index("model_started") < kinds.index("model_completed")
    assert {e["analysis_id"] for e in stepped} == {"ws-analysis-1"} and {e["context_version"] for e in stepped} == {"v9"}
    assert [e["tool"] for e in stepped if e["event"] == "tool_completed"] == ["get_race_state", "compare_strategies", "short_term_outlook"]


def test_without_a_model_key_the_ai_says_so(monkeypatch, mcp):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setitem(backend._agent, "runtime", None)
    monkeypatch.setitem(backend._agent, "tools", mcp)
    monkeypatch.setattr(backend, "_model", {"client": None, "ready": None})
    response = client.post("/api/chat", json={**CTX, "question": "現在應不應該進站？"})
    assert response.status_code == 503
    body = response.json()
    assert body["ok"] is False and body["error"]["code"] == "llm_unavailable" and body["answer"] is None and body["architecture"] == "C4"
    status = client.get("/api/agent/status").json()
    assert status["llm_configured"] is False and status["architecture"] == "C4" and "architectures" not in status
    assert status["limits"] == {"model_calls": 12, "tool_calls": 16, "review_returns": 2}
    assert set(status["role_tools"]) == {"Supervisor", "Data Analyst", "Strategy", "Risk Reviewer"}
    assert {name for tools in status["role_tools"].values() for name in tools} <= set(TOOL_SCHEMAS)
    assert "LLM_API_KEY" not in str({k: v for k, v in status.items() if k != "setup_hint"})
    assert client.post("/api/agent/warm").json() == {"tools": True, "model": False}


def test_the_gpu_badge_tells_the_four_cases_apart(monkeypatch):
    import httpx
    from agents.llm import MODEL, ServerLLM

    def down(request):
        raise httpx.ConnectError("no")

    def answers(code=200, **body):
        return lambda request: httpx.Response(code, json=body)
    for handler, state, words in [(answers(model=MODEL), "connected", None), (down, "failed", "連不上"),
                                  (answers(model="other"), "error", "other"), (answers(500), "error", "500")]:
        llm = ServerLLM("http://server", MODEL, "secret-key", transport=httpx.MockTransport(handler))
        monkeypatch.setattr(backend, "_model", {"client": llm, "ready": None})
        said = client.get("/api/gpu").json()
        assert said["state"] == state and (words in said["problem"] if words else said["problem"] is None)
        assert "secret-key" not in str(said) and "http://" not in str(said)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(backend, "_model", {"client": None, "ready": None})
    assert client.get("/api/gpu").json() == {"state": "unset", "problem": None}


def test_the_website_only_offers_four_roles_with_skills(scripted):
    scripted(steps())
    result = client.post("/api/chat", json={**CTX, "question": "現在應不應該進站？"}).json()
    assert result["status"] == "answered" and result["architecture"] == "C4"
    assert [load["name"] for load in result["skills"]["loads"]] == ["pit-window-analysis"]
    assert {"Supervisor", "Data Analyst", "Strategy", "Risk Reviewer"} <= {e["role"] for e in result["trace"]}
    for other in ("assistant", "C1", "C2", "C3"):
        assert client.post("/api/chat", json={**CTX, "question": "x", "architecture": other}).status_code == 422


@pytest.mark.parametrize("question", ["2025 誰的勝場最多？", "為什麼進站後掉名次？", "匈牙利站歷年平均停幾次？", "2025 哪一場 Safety Car 最多次？"])
def test_questions_without_a_tool_reach_the_supervisor_instead_of_a_pit_stop_answer(scripted, question):
    scripted([[call("out_of_scope", reason_zh="系統沒有這類工具，可以改問這一場的進站時機。")]])
    result = client.post("/api/chat", json={**CTX, "question": question}).json()
    assert result["status"] == "out_of_scope" and "沒有這類工具" in result["message"] and not result["evidence"]


def test_bad_requests_and_static_files():
    assert client.post("/api/chat", json={**CTX, "question": "x", "architecture": "C9"}).status_code == 422
    assert client.post("/api/chat", json={**CTX, "question": ""}).status_code == 422
    assert client.get("/static/chat.js").status_code == 200
    # Agent 3D scene and its local three.js copy are served offline (no CDN).
    assert client.get("/static/agent_flow_3d.js").status_code == 200
    assert all(client.get(f"/static/{name}").status_code == 200 for name in ("cat_3d.js", "cat/cat.bin", "cat/cat.webp"))
    three = client.get("/static/vendor/three.module.min.js")
    assert three.status_code == 200 and b'"160"' in three.content
