"""Agent runtime checks with a scripted model and the real numerical tools.

The scripted model replays fixed tool calls; it measures the runtime's control
flow, permissions, grounding and validation. It is not evidence about any real
language model's tool-use ability.
"""
import json
from pathlib import Path
import re

import httpx
import pytest

from agents.context import ScreenContext, grounding_problem, named_context, question_names_full_context
from agents.evidence import normalize, number_advice, swapped_flag_plans, template_answer, ungrounded_numbers, validate_answer, wrong_second_gap
from agents.llm import MODEL, ServerLLM, LLMError, LLMReply, parse_json_object, read_settings
from agents.mcp_client import DirectToolClient
from agents.runtime import LIMITS, ROLE_TOOLS, AgentRuntime, _Run, choose_skill
from agents.schemas import TOOL_SCHEMAS
from agents.service import SKILLS as SERVICE_SKILLS
from agents.skills import CORE_SKILLS, ROLE_SECTIONS, SECOND_ROUND, SkillLibrary

CTX = {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20}
SCREEN = ScreenContext(**CTX, context_version="v1")


def test_the_model_is_fixed_and_no_setting_changes_it(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("LLM_MODEL=file-model\nLLM_BASE_URL=http://file\nLLM_API_KEY=k\nLLM_TIMEOUT=999\n", encoding="utf-8")
    monkeypatch.delenv("PITWALL_LLM_KEY_FILE", raising=False)
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_MODEL", "environment-model")
    monkeypatch.setenv("PITWALL_LLM_MODEL", "project-override")
    llm = ServerLLM.from_env(tmp_path)
    assert llm.model == MODEL == "qwen4-35b-a3b-ud-q5_k_xl" and llm.timeout_s == 300


def test_hardware_label_follows_the_configured_server(tmp_path, monkeypatch):
    for name in ("LLM_BASE_URL", "LLM_HARDWARE", "LLM_API_KEY", "PITWALL_LLM_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text("LLM_BASE_URL=http://a\nLLM_HARDWARE=card A\nLLM_API_KEY=k\n", encoding="utf-8")
    label = lambda: ServerLLM.from_env(tmp_path).describe()["hardware"]
    assert label() == "card A"
    monkeypatch.setenv("LLM_BASE_URL", "http://b")  # a different server must not inherit card A
    assert label() == "unknown"
    monkeypatch.setenv("LLM_HARDWARE", "card B")
    assert label() == "card B"


def call(tool, **arguments):
    return {"name": tool, "input": arguments}


class ScriptedLLM:
    """Each step is a list of tool calls, a text, an Exception, or a function(messages, evidence) -> step."""
    timeout_s = 5

    def __init__(self, steps):
        self.steps, self.calls = list(steps), []

    def describe(self):
        return {"provider": "scripted_test_double"}

    def chat(self, system, messages, tools=None, timeout_s=None):
        self.calls.append({"system": system, "messages": list(messages), "tools": [t["name"] for t in tools or []]})
        step = self.steps.pop(0) if self.steps else "（腳本結束）"
        if callable(step):
            step = step(messages)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, str):
            return LLMReply(step, [], None, "end_turn", "scripted", 0.01, [{"type": "text", "text": step}])
        calls = [{"id": f"t{len(self.calls)}_{i}", **c} for i, c in enumerate(step)]
        return LLMReply("", calls, {"input_tokens": 10, "output_tokens": 5}, "tool_use", "scripted", 0.01,
                        [{"type": "tool_use", **c} for c in calls])


def tool_results(messages):
    """Evidence views the runtime returned to the model, newest last."""
    views = []
    for message in messages:
        if message["role"] == "user" and isinstance(message["content"], list):
            for block in message["content"]:
                if block.get("type") != "tool_result":
                    continue  # request-tag text blocks
                try:
                    value = json.loads(block["content"])
                except (ValueError, TypeError):
                    continue
                if isinstance(value, dict) and "facts" in value:
                    views.append(value)
    return views


def payload_of(message):
    """JSON body of a role's user message, after the per-call request tag line."""
    content = message["content"]
    return json.loads(content[content.index("{"):])


def cite(view, *fields):
    return [{"trace_id": view["trace_id"], "field": f, "value": view["facts"][f], "unit": view["units"].get(f, "not_applicable")} for f in fields]


def answer_from_last(text_for, *fields):
    def step(messages):
        view = tool_results(messages)[-1]
        return [call("submit_answer", summary_zh=text_for(view["facts"]), facts=cite(view, *fields))]
    return step


@pytest.fixture(scope="module")
def tools():
    return DirectToolClient()


def run(tools, steps, question, screen=SCREEN, arch="C1", events=None, dispatch=False):
    rt = AgentRuntime(ScriptedLLM(steps), tools, save_traces=False, screen_dispatch=dispatch)
    result = rt.run(question, screen, arch, emit=events.append if events is not None else None)
    return result, rt.llm


def test_single_agent_state_then_strategy_then_validated_answer(tools):
    events = []
    result, llm = run(tools, [
        [call("get_race_state", **CTX)],
        [call("compare_strategies", **CTX)],
        answer_from_last(lambda f: f"單車模擬最快方案的預估剩餘時間是 {f['remaining_time_s']} 秒，這是模擬，尚未驗證優於當年。", "remaining_time_s", "stops"),
    ], "現在應不應該進站？", events=events)
    assert result["status"] == "answered" and result["ok"], result["error"]
    assert result["context"] == CTX and result["context_version"] == "v1"
    refs = result["answer"]["evidence_refs"]
    assert {r["tool"] for r in refs} == {"compare_strategies"} and all(r["plan_id"] for r in refs)
    assert result["budget"]["used"] == {"model_calls": 3, "tool_calls": 2, "review_returns": 0}
    assert result["usage"]["tokens"] == {"input_tokens": 30, "output_tokens": 15}
    assert result["fallback"]["used"] is False and result["validation"]["passed"] is True
    # Events are emitted as each step completes, in order, all tagged with this analysis.
    kinds = [e["event"] for e in events]
    assert kinds.index("tool_completed") < kinds.index("validation") < kinds.index("result")
    assert {e["analysis_id"] for e in events} == {result["analysis_id"]}
    assert "load_skill" not in llm.calls[0]["tools"], "C1 has no Skills"


def test_live_start_events_precede_completion_and_stay_out_of_the_trace(tools):
    events = []
    result, _ = run(tools, [
        [call("get_race_state", **CTX)],
        [call("compare_strategies", **CTX)],
        answer_from_last(lambda f: f"單車模擬最快方案的預估剩餘時間是 {f['remaining_time_s']} 秒，這是模擬，尚未驗證優於當年。", "remaining_time_s", "stops"),
    ], "現在應不應該進站？", events=events)
    kinds = [e["event"] for e in events]
    # Every model call and tool call is announced the moment it begins, before its completion event.
    assert kinds.count("model_started") == kinds.count("model_completed") == 3
    assert kinds.count("tool_started") == kinds.count("tool_completed") == 2
    for begin, end in (("model_started", "model_completed"), ("tool_started", "tool_completed")):
        starts = [i for i, k in enumerate(kinds) if k == begin]
        ends = [i for i, k in enumerate(kinds) if k == end]
        assert all(s < e for s, e in zip(starts, ends)) and all(e < s for e, s in zip(ends, starts[1:]))
    tool_start = next(e for e in events if e["event"] == "tool_started")
    assert tool_start["tool"] == "get_race_state" and tool_start["live"] is True and tool_start["seq"] is None
    assert tool_start["analysis_id"] == result["analysis_id"]
    # The trace, evaluation and replays keep completed steps only.
    assert not [e for e in result["trace"] if e["event"] in ("model_started", "tool_started") or e.get("live")]
    assert [e["seq"] for e in result["trace"]] == list(range(1, len(result["trace"]) + 1))


def test_missing_context_is_a_clarification_not_a_guess(tools):
    result, _ = run(tools, [[call("ask_clarification", question="請問是哪一年、哪一站、哪位車手、跑完第幾圈？")]], "現在要換胎嗎？", ScreenContext())
    assert result["status"] == "clarification" and result["answer"] is None and not result["evidence"]


NAMED = "查 2025 義大利蒙扎正賽 LEC 已完成20圈的胎況"
NAMED_CTX = {"session_id": "2025_italy_R", "driver": "LEC", "as_of_lap": 20}


def test_fully_named_question_is_recognised_and_partial_ones_are_not():
    assert question_names_full_context(NAMED)
    assert question_names_full_context("2024 monza Leclerc lap 30 should we pit?")
    for partial in ("查義大利蒙扎正賽 LEC 已完成20圈的胎況", "查 2025 義大利蒙扎正賽已完成20圈的胎況", "查 2025 義大利蒙扎正賽 LEC 的胎況",
                    "查 2025 正賽 LEC 已完成20圈的胎況", "2025 蒙扎 LEC 第25圈進站好嗎", "現在要換胎嗎？", "price per lap 2025 monza lap 20"):
        assert not question_names_full_context(partial), partial
    assert "以問題寫的為準" in SCREEN.describe()


@pytest.mark.parametrize("arch", ["C1", "C2"])
def test_single_agent_confirming_a_fully_named_question_is_refused_once_then_answers(tools, arch):
    result, llm = run(tools, [
        [call("ask_clarification", question="畫面是巴林 VER，要改查蒙扎 LEC 嗎？")],
        [call("get_race_state", **NAMED_CTX)],
        answer_from_last(lambda f: f"LEC 目前使用 {f['compound']} 輪胎。", "compound"),
    ], NAMED, arch=arch)
    assert result["status"] == "answered", result
    assert result["context"] == NAMED_CTX
    assert [e["error"]["code"] for e in result["trace"] if e["event"] == "clarification_refused"] == ["clarification_not_needed"]
    assert "clarification_not_needed" in json.dumps(llm.calls[1]["messages"], ensure_ascii=False)


def test_second_clarification_on_a_fully_named_question_reaches_the_user(tools):
    result, _ = run(tools, [[call("ask_clarification", question="要改查蒙扎嗎？")],
                            [call("ask_clarification", question="這場資料有兩個版本，要用哪一個？")]], NAMED)
    assert result["status"] == "clarification" and result["message"] == "這場資料有兩個版本，要用哪一個？"
    assert len([e for e in result["trace"] if e["event"] == "clarification_refused"]) == 1


def test_supervisor_confirming_a_fully_named_question_is_refused_once(tools):
    result, llm = run(tools, [[call("ask_clarification", question="要改查蒙扎 LEC 嗎？")],
                              [call("ask_clarification", question="仍需要確認")]], NAMED, arch="C3")
    assert result["status"] == "clarification" and result["message"] == "仍需要確認"
    assert len([e for e in result["trace"] if e["event"] == "clarification_refused"]) == 1
    assert "clarification_not_needed" in json.dumps(llm.calls[1]["messages"], ensure_ascii=False)
    # A question that leaves something out is never second-guessed.
    result, llm = run(tools, [[call("ask_clarification", question="哪一場？")]], "LEC 已完成20圈的胎況", ScreenContext(), arch="C3")
    assert result["status"] == "clarification" and len(llm.calls) == 1


def test_single_agent_short_citations_are_bound_to_exact_values_and_bad_refs_are_rejected(tools):
    seen = {}

    def bad_ref(messages):
        seen["view"] = [json.loads(b["content"]) for m in messages if isinstance(m["content"], list)
                        for b in m["content"] if b.get("type") == "tool_result"][-1]
        return [call("submit_answer", summary_zh="胎況如引用。", citations=["E9.tyre_age"])]

    result, llm = run(tools, [
        [call("get_race_state", **CTX)],
        bad_ref,
        [call("submit_answer", summary_zh="胎況如引用。", citations=["E1.tyre_age", "E1.compound"])],
    ], "目前胎況？")
    assert seen["view"]["ref"] == "E1", "the model is shown the short name it must cite"
    assert result["status"] == "answered" and result["fallback"]["used"] is False
    first = result["validation"]["attempts"][0]
    assert not first["passed"] and "引用不存在" in first["problems"][0]["detail"]
    source = result["evidence"][0]
    assert result["answer"]["facts"] == [
        {"trace_id": source["trace_id"], "field": f, "value": source["facts"][f], "unit": source["units"].get(f, "not_applicable")}
        for f in ("tyre_age", "compound")]
    schema = next(t for t in llm.calls[0]["tools"] if t == "submit_answer")
    assert schema and "citations 至少一項" in llm.calls[0]["system"]


def test_rejected_numbers_come_with_a_repair_instruction_without_changing_what_is_rejected():
    evidence = [{"trace_id": "a", "session_id": None, "driver": None, "as_of_lap": None, "units": {}, "semantics": {},
                 "facts": {"sc_bunching_s": -16.422, "remaining_time_s": 3636.55, "alternatives": [{"remaining_time_s": 3637.79}]}}]

    def detail(text, *fields):
        facts = [{"trace_id": "a", "field": f, "value": evidence[0]["facts"][f], "unit": "not_applicable"} for f in fields]
        problems = [p for p in validate_answer({"summary_zh": text, "facts": facts}, evidence) if p["code"] == "ungrounded_number"]
        return problems[0]["detail"] if problems else None

    assert detail("收攏使時間變化 -16.422 秒", "sc_bunching_s") is None
    assert "正負號相反" in detail("收攏使時間縮短 16.422 秒", "sc_bunching_s")
    assert "E1.alternatives" in detail("次佳方案 3637.79 秒", "remaining_time_s")
    assert "請刪除" in detail("兩者相差 1.24 秒", "remaining_time_s", "alternatives")


def test_model_cannot_pick_a_race_the_user_never_named(tools):
    other = {"session_id": "2024_italy_R", "driver": "LEC", "as_of_lap": 30}
    result, llm = run(tools, [
        [call("get_race_state", **other)],
        [call("ask_clarification", question="請確認要分析的賽事。")],
    ], "現在應不應該進站？")
    rejected = [e for e in result["trace"] if e["event"] == "tool_rejected"]
    assert rejected and rejected[0]["error"]["code"] == "context_not_grounded"
    assert not result["evidence"], "the ungrounded tool call never reached the numerical service"
    assert result["status"] == "clarification"
    # Named in the question: allowed even though the screen shows another race.
    assert grounding_problem(other, SCREEN, "2024 蒙扎 LEC 跑完30圈要進站嗎") is None
    assert grounding_problem({**CTX, "rival_policy": "actual"}, SCREEN, "找最快策略") is not None
    assert grounding_problem({**CTX, "rival_policy": "actual"}, SCREEN, "做賽後檢討") is None
    assert grounding_problem({**CTX, "scenario": {"kind": "SC", "start_lap": 30, "end_lap": 33}}, SCREEN, "找最快策略") is not None
    assert grounding_problem({**CTX, "stops": [{"lap": 25, "compound": "HARD"}]}, SCREEN, "幫我算") is not None
    assert grounding_problem({**CTX, "stops": [{"lap": 25, "compound": "HARD"}]}, SCREEN, "第25圈換硬胎") is None


def test_wrong_number_is_blocked_then_repaired(tools):
    def wrong(messages):
        view = tool_results(messages)[-1]
        return [call("submit_answer", summary_zh=f"這套輪胎已使用 {view['facts']['tyre_age'] + 7} 圈。", facts=cite(view, "tyre_age"))]
    result, _ = run(tools, [
        [call("get_race_state", **CTX)], wrong,
        answer_from_last(lambda f: f"這套輪胎已使用 {f['tyre_age']} 圈。", "tyre_age"),
    ], "查目前胎況")
    attempts = result["validation"]["attempts"]
    assert [a["passed"] for a in attempts] == [False, True]
    assert attempts[0]["problems"][0]["code"] == "ungrounded_number"
    assert result["status"] == "answered" and result["fallback"]["used"] is False


def test_text_generation_failure_falls_back_to_verified_template(tools):
    result, _ = run(tools, [[call("get_race_state", **CTX)], [call("compare_strategies", **CTX)], LLMError("llm_timeout", "逾時")], "現在應不應該進站？")
    assert result["status"] == "answered" and result["fallback"]["used"] is True
    assert "llm_timeout" in result["fallback"]["reason"]
    assert not validate_answer({k: result["answer"][k] for k in ("summary_zh", "facts")}, result["evidence"])
    failed, _ = run(tools, [LLMError("llm_unavailable", "連不上")], "現在應不應該進站？")
    assert failed["status"] == "error" and failed["error"]["code"] == "llm_unavailable" and failed["answer"] is None


def test_budget_limits_return_an_explicit_reason(tools):
    loop = [[call("get_race_state", **CTX)]] * 20
    result, _ = run(tools, loop, "查目前胎況")
    assert result["status"] == "answered" and result["fallback"]["used"]
    assert "budget_exceeded" in result["fallback"]["reason"]
    assert result["budget"]["used"]["model_calls"] == LIMITS["model_calls"]
    many = [[call("get_race_state", **CTX)] * 9, [call("get_race_state", **CTX)] * 9]
    result, _ = run(tools, many, "查目前胎況")
    assert result["status"] == "answered" and "budget_exceeded" in result["fallback"]["reason"]
    assert result["budget"]["used"]["tool_calls"] == LIMITS["tool_calls"]


def test_c2_loads_only_the_selected_skill_body(tools):
    result, llm = run(tools, [
        [call("load_skill", name="pit-window-analysis")],
        [call("get_race_state", **CTX)],
        answer_from_last(lambda f: f"目前輪胎已使用 {f['tyre_age']} 圈。", "tyre_age"),
    ], "查目前胎況", arch="C2")
    library = SkillLibrary()
    assert set(CORE_SKILLS) <= set(library.names())
    first_system = llm.calls[0]["system"]
    for skill in library.catalog():
        assert skill["description"] in first_system
        assert library.load(skill["name"])["body"][:40] not in first_system, "bodies are not preloaded"
    loads = result["skills"]["loads"]
    assert [l["name"] for l in loads] == ["pit-window-analysis"] and loads[0]["tokens"] is None and loads[0]["loaded_characters"] > 50
    body = library.load("pit-window-analysis")["body"]
    returned = [b["content"] for m in llm.calls[1]["messages"] if isinstance(m["content"], list) for b in m["content"] if b.get("type") == "tool_result"]
    assert returned[0] == body, "the body reaches the model only after it selected the Skill"


def graph_steps(reviews, skill=None, strategy_tool="compare_strategies"):
    assign = dict(**CTX, data_task="查輪胎狀態", strategy_task="比較單車策略")
    if skill:
        assign["skill"] = skill
    def author(messages):
        payload = payload_of(messages[-1])
        view = next(e for e in reversed(payload["evidence"]) if e["tool"] == strategy_tool)
        return json.dumps({"summary_zh": f"單車模擬預估剩餘時間 {view['facts']['remaining_time_s']} 秒；這是模擬，尚未驗證優於當年。",
                           "facts": cite(view, "remaining_time_s")}, ensure_ascii=False)
    steps = [[call("assign_work", **assign)], [call("get_race_state", **CTX)], [call(strategy_tool, **CTX)], author]
    for verdict in reviews:
        steps.append(json.dumps(verdict, ensure_ascii=False))
        if not verdict["accept"]:
            recalculation = any(i["code"] in ("context_mismatch", "missing_analysis") for i in verdict["issues"])
            steps += ([[call(strategy_tool, **CTX)]] if recalculation else []) + [author]
    return steps


def test_four_roles_follow_fixed_flow_with_code_enforced_permissions(tools):
    result, llm = run(tools, graph_steps([{"accept": True, "issues": []}]), "現在應不應該進站？", arch="C3")
    assert result["status"] == "answered", result["error"]
    order = [e["role"] for e in result["trace"] if e["event"] == "model_completed"]
    assert order == ["Supervisor", "Data Analyst", "Strategy", "Supervisor", "Risk Reviewer"], "no closing prose turn after a successful round"
    by_role = {}
    for record, role in zip(llm.calls, order):
        by_role.setdefault(role, set()).update(record["tools"])
    assert by_role["Data Analyst"] == set(ROLE_TOOLS["Data Analyst"])
    assert by_role["Strategy"] == set(ROLE_TOOLS["Strategy"])
    assert by_role["Risk Reviewer"] == set(), "the reviewer has no tools"
    assert not (by_role["Supervisor"] & (set(ROLE_TOOLS["Data Analyst"]) | set(ROLE_TOOLS["Strategy"])))
    assert result["review"] == {"accept": True, "issues": [], "returns": 0}


def test_role_calling_a_tool_outside_its_permission_is_refused_in_code(tools):
    assign = dict(**CTX, data_task="查狀態", strategy_task="比較")
    def author(messages):
        view = next(e for e in payload_of(messages[-1])["evidence"] if e["tool"] == "compare_strategies")
        return json.dumps({"summary_zh": "已取得單車策略比較結果，排序細節見引用。", "facts": cite(view, "ranking_status")}, ensure_ascii=False)
    steps = [[call("assign_work", **assign)], [call("compare_strategies", **CTX)], "停", [call("compare_strategies", **CTX)], author,
             json.dumps({"accept": True, "issues": []})]
    result, _ = run(tools, steps, "現在應不應該進站？", arch="C3")
    denied = [e for e in result["trace"] if e["event"] == "tool_denied"]
    assert len(denied) == 1 and denied[0]["role"] == "Data Analyst" and denied[0]["tool"] == "compare_strategies"
    executed = [e for e in result["trace"] if e["event"] == "tool_completed"]
    assert [(e["role"], e["tool"]) for e in executed] == [("Data Analyst", "get_race_state"), ("Strategy", "compare_strategies"), ("Strategy", "short_term_outlook")], \
        "the refused call never reached the tool; the programme made the basic lookup and the short-term answer itself"


def test_reviewer_return_limit_blocks_publication(tools):
    reject = {"accept": False, "issues": [{"code": "unsupported_claim", "reason": "測試用退回"}]}
    result, _ = run(tools, graph_steps([reject, reject, reject]), "現在應不應該進站？", arch="C3")
    assert result["status"] == "blocked" and result["ok"] is False and result["answer"] is None
    assert result["error"]["code"] == "review_rejected" and result["budget"]["used"]["review_returns"] == LIMITS["review_returns"]
    repaired, _ = run(tools, graph_steps([reject, {"accept": True, "issues": []}]), "現在應不應該進站？", arch="C3")
    assert repaired["status"] == "answered" and repaired["review"]["returns"] == 1
    recalculated, _ = run(tools, graph_steps([{"accept": False, "issues": [{"code": "missing_analysis", "reason": "要重算"}]}, {"accept": True, "issues": []}]),
                          "現在應不應該進站？", arch="C3")
    returns = [e for e in recalculated["trace"] if e["event"] == "review_return"]
    assert returns[0]["to"] == "Strategy" and recalculated["status"] == "answered"


def test_c4_gives_each_role_only_its_own_part_of_the_skill(tools):
    """Until 2026-12-28 only the Strategy role read the Skill, while every wrong answer came from the writing."""
    result, llm = run(tools, graph_steps([{"accept": True, "issues": []}], skill="pit-window-analysis"), "現在應不應該進站？", arch="C4")
    assert result["status"] == "answered"
    assert [l["name"] for l in result["skills"]["loads"]] == ["pit-window-analysis"]
    parts = SkillLibrary().load("pit-window-analysis")["sections"]
    order = [e["role"] for e in result["trace"] if e["event"] == "model_completed"]
    assert order == ["Supervisor", "Data Analyst", "Strategy", "Supervisor", "Risk Reviewer"]
    expected = [None, None, "Strategy", "Author", "Risk Reviewer"]
    for sent, role in zip(llm.calls, expected):
        for reader, title in ROLE_SECTIONS.items():
            assert (parts[title] in sent["system"]) is (reader == role), (role, title)


def test_c3_reads_no_skill_at_all(tools):
    _, llm = run(tools, graph_steps([{"accept": True, "issues": []}]), "現在應不應該進站？", arch="C3")
    assert not any("Skill" in sent["system"] for sent in llm.calls)


def test_a_lookup_opens_no_skill(tools):
    def author(messages):
        view = payload_of(messages[-1])["evidence"][-1]
        return json.dumps({"summary_zh": f"這套輪胎已使用 {view['facts']['tyre_age']} 圈。", "facts": cite(view, "tyre_age")}, ensure_ascii=False)
    done = json.dumps({"accept": True, "issues": []})
    by_program, _ = run(tools, [[call("get_race_state", **CTX)], author, done], "現在輪胎狀況怎麼樣？", arch="C4", dispatch=True)
    assign = dict(**CTX, data_task="查輪胎狀態", strategy_task="", skill="pit-window-analysis")
    by_model, _ = run(tools, [[call("assign_work", **assign)], [call("get_race_state", **CTX)], author, done], "現在輪胎狀況怎麼樣？", arch="C4")
    for result in (by_program, by_model):
        assert result["status"] == "answered" and result["skills"]["loads"] == []
        assert next(e for e in result["trace"] if e["event"] == "assignment")["assignment"]["skill"] == "", "the page must not show a Skill nobody read"


def test_an_unknown_skill_name_falls_back_to_the_rule(tools):
    result, _ = run(tools, graph_steps([{"accept": True, "issues": []}], skill="no-such-skill"), "只看單車、不考慮交通，比較換胎辦法", arch="C4")
    assert [l["name"] for l in result["skills"]["loads"]] == ["pit-window-analysis"]


@pytest.mark.parametrize("question, skill", [
    ("現在該進站嗎？", "pit-window-analysis"),
    ("現在該換硬胎還是中性胎？", "pit-window-analysis"),
    ("只看單車、不考慮交通，比較接下來的換胎辦法", "pit-window-analysis"),  # names traffic only to leave it out
    ("考慮其他車，怎麼換胎最快？", "race-time-optimization"),
    ("假設第 27 到 30 圈有安全車，考慮全場交通，找最快的策略", "safety-car-response"),
    ("考慮其他車，第 30 圈出 VSC 的話怎麼換最快？", "safety-car-response"),
    ("接下來可能隨機出安全車，含交通的時間區間如何？", "race-time-optimization"),  # no laps: nothing to compare with and without
    ("跑完第 20 圈，考慮交通和安全車風險，怎麼換最快？", "race-time-optimization"),
    ("假設第 26 到 28 圈有虛擬安全車，只看單車，比較換胎策略", "safety-car-response"),
    ("如果安全車出來，換硬胎好嗎？", "safety-car-response"),
    ("如果跑完第 25 圈換硬胎，單車試算會怎樣？", "counterfactual-replay"),
    ("把「跑完第 25 圈換軟胎」放進全場多車模擬", "counterfactual-replay"),
    ("第 30 圈換硬胎好還是第 35 圈換中性胎好？", "counterfactual-replay"),
    ("如果現在換硬胎會怎樣？", "counterfactual-replay"),
    ("預測接下來 5 圈的單圈時間", "lap-time-forecast"),
    ("繼續用目前的硬胎，預測未來 5 圈每圈幾秒", "lap-time-forecast"),
    ("現在換硬胎，接下來五圈圈速多少？", "lap-time-forecast"),
    ("賽後檢討：第 25 圈換硬胎會不會比較快？", "post-race-review"),
])
def test_the_rule_picks_the_skill_for_the_question(question, skill):
    assert choose_skill(question) == skill
    assert choose_skill(question, "hindsight_review") == "post-race-review"
    chosen_on_page = choose_skill(question, None, {"kind": "SC", "start_lap": 25, "end_lap": 27})
    assert chosen_on_page == (skill if skill in ("counterfactual-replay", "lap-time-forecast", "post-race-review") else "safety-car-response")


def test_every_skill_has_a_part_for_each_role_and_only_names_tools_that_role_can_call():
    library, labels = SkillLibrary(), (Path(__file__).resolve().parents[1] / "frontend/agent_flow.js").read_text(encoding="utf-8")
    assert set(library.names()) == set(SERVICE_SKILLS), "the MCP catalogue lists the same Skills"
    for name in library.names():
        parts = library.load(name)["sections"]
        assert all(parts.get(title) for title in ROLE_SECTIONS.values()), name
        named = {tool for tool in TOOL_SCHEMAS if tool in parts[ROLE_SECTIONS["Strategy"]] + parts.get(SECOND_ROUND, "")}
        assert named and named <= set(ROLE_TOOLS["Strategy"]), name
        assert f'"{name}":' in labels, "the page needs a Chinese name for it"


FLAG = {"kind": "SC", "start_lap": 25, "end_lap": 27}
FLAG_QUESTION = "假設第 25 到 27 圈有安全車，只看單車，比較換胎策略"


def flag_answer(messages):
    flagged, clear = [e for e in payload_of(messages[-1])["evidence"] if e["tool"] == "compare_strategies"]
    assert flagged["facts"]["scenario"] == FLAG and "scenario" not in clear["facts"]
    return json.dumps({"summary_zh": "有安全車和沒有安全車的換法都在引用裡；這是模擬。", "citations": [f"{flagged['ref']}.stops", f"{clear['ref']}.stops"]}, ensure_ascii=False)


def flag_run(tools, second, author=flag_answer):
    steps = [[call("get_race_state", **CTX)], [call("compare_strategies", **CTX, scenario=FLAG)], second, author, json.dumps({"accept": True, "issues": []})]
    return run(tools, steps, FLAG_QUESTION, arch="C4", dispatch=True)


def test_a_skill_can_ask_for_a_second_round(tools):
    result, llm = flag_run(tools, [call("compare_strategies", **CTX)])
    assert result["status"] == "answered", (result["error"], result["validation"])
    assert [l["name"] for l in result["skills"]["loads"]] == ["safety-car-response"]
    assert [e["arguments"].get("scenario") for e in result["trace"] if e["event"] == "tool_completed" and e["tool"] == "compare_strategies"] == [FLAG, None]
    assert [e["event"] for e in result["trace"]].count("second_round") == 1
    text = SkillLibrary().load("safety-car-response")["sections"][SECOND_ROUND]
    first, second = llm.calls[1], llm.calls[2]
    assert text not in first["system"], "the first round is not told about the second"
    blocks = second["messages"][-1]["content"]
    assert [b["type"] for b in blocks] == ["tool_result", "text"] and blocks[-1]["text"].endswith(text)


def test_the_second_round_can_be_declined_and_other_skills_have_none(tools):
    def author(messages):
        view = next(e for e in payload_of(messages[-1])["evidence"] if e["tool"] == "compare_strategies")
        return json.dumps({"summary_zh": "換法在引用裡；這是模擬。", "citations": [f"{view['ref']}.stops"]}, ensure_ascii=False)
    declined, _ = flag_run(tools, "不需要", author)
    assert declined["status"] == "answered" and declined["budget"]["used"]["model_calls"] == 5
    plain, _ = run(tools, [[call("get_race_state", **CTX)], [call("compare_strategies", **CTX)], author, json.dumps({"accept": True, "issues": []})],
                   "只看單車，比較換胎策略", arch="C4", dispatch=True)
    assert plain["status"] == "answered" and "second_round" not in [e["event"] for e in plain["trace"]]


@pytest.mark.parametrize("tool, arguments, question", [
    ("run_monte_carlo", {"scenario": FLAG, "samples": 200}, FLAG_QUESTION),  # a tool the Skill does not repeat
    ("compare_strategies", {}, "安全車出來時該怎麼辦？"),  # no flag was calculated: the second round would be the same search
])
def test_no_second_round_when_there_is_nothing_to_compare(tools, tool, arguments, question):
    def author(messages):
        view = next(e for e in payload_of(messages[-1])["evidence"] if e["tool"] == tool)
        return json.dumps({"summary_zh": "換法在引用裡；這是模擬。", "citations": [f"{view['ref']}.stops"]}, ensure_ascii=False)
    steps = [[call("get_race_state", **CTX)], [call(tool, **CTX, **arguments)], author, json.dumps({"accept": True, "issues": []})]
    result, _ = run(tools, steps, question, arch="C4", dispatch=True)
    assert [l["name"] for l in result["skills"]["loads"]] == ["safety-car-response"]
    assert result["status"] == "answered" and "second_round" not in [e["event"] for e in result["trace"]]


def test_flag_laps_chosen_on_the_page_may_be_written(tools):
    """The page's flag is the user's own words, like laps typed in the question; only the cited search's laps count."""
    flagged, clear = flag_views(tools)
    cite = lambda e: {"trace_id": e["trace_id"], "field": "stops", "value": e["facts"]["stops"], "unit": e["units"].get("stops", "not_applicable")}
    text = "如果第 25 到 27 圈有安全車，換法在引用裡；這是模擬。"
    assert validate_answer({"summary_zh": text, "facts": [cite(flagged)]}, [flagged, clear], "怎麼換胎最快？") == []
    codes = [p["code"] for p in validate_answer({"summary_zh": text, "facts": [cite(clear)]}, [flagged, clear], "怎麼換胎最快？")]
    assert codes == ["ungrounded_number"]


def test_a_wrong_second_gap_is_repaired_with_the_right_one():
    """The model wrote another margin twice, because it was told to cite that margin instead of the right gap."""
    evidence = [{"facts": {"minimum_sensitivity_margin_s": 14.586, "base_second_best_gap_s": 19.872}}]
    assert "E1.base_second_best_gap_s＝19.872" in number_advice(["14.586"], [], evidence, text="最快是第 30 圈換硬胎，比次快方案快 14.586 秒。")
    assert "E1.minimum_sensitivity_margin_s" in number_advice(["14.586"], [], evidence, text="換個假設後，最少仍差 14.586 秒。")
    assert "E1.base_second_best_gap_s，" in number_advice(["19.872"], [], evidence, text="比次快方案快 19.872 秒。")


def test_a_failed_second_round_keeps_the_first_answer(tools):
    def author(messages):
        view = next(e for e in payload_of(messages[-1])["evidence"] if e["tool"] == "compare_strategies")
        return json.dumps({"summary_zh": "換法在引用裡；這是模擬。", "citations": [f"{view['ref']}.stops"]}, ensure_ascii=False)
    result, _ = flag_run(tools, LLMError("llm_timeout", "逾時"), author)
    assert result["status"] == "answered" and not result["fallback"]["used"]


def flag_views(tools, tool="compare_strategies"):
    return [normalize(tools.call_tool(tool, {**CTX, "scenario": FLAG})), normalize(tools.call_tool(tool, CTX))]


def fake_views(flag_stop, clear_stop, flag_gap=1.2, clear_gap=0.4):
    view = lambda stop, gap, **extra: {"ok": True, "tool": "optimize_race_time", "facts": {"stops": [{"lap": stop[0], "compound": stop[1]}], "base_second_best_gap_s": gap, **extra}}
    return [view(flag_stop, flag_gap, scenario=FLAG), view(clear_stop, clear_gap)]


@pytest.mark.parametrize("text, wrong", [
    ("如果第 25 到 27 圈有安全車，最快是第 25 圈換硬胎。沒有安全車時，最快是第 31 圈換中性胎。", False),
    ("如果第 25 到 27 圈有安全車，最快是第 31 圈換中性胎。沒有安全車時，最快是第 25 圈換硬胎。", True),
    ("沒有安全車時最快是第 31 圈進站換上中性胎，有安全車就提早到第 25 圈換硬胎。", False),
    ("沒有安全車時最快是第 25 圈換硬胎。", True),
    ("不管有沒有安全車，最快都是第 25 圈換硬胎。", True),
    ("如果有安全車，最快是第 25 圈換硬胎，比次快方案快 1.2 秒。", False),
    ("如果有安全車，最快是第 25 圈換硬胎，比次快方案快 0.4 秒。", True),
    ("第 25 圈換硬胎是一種換法。", False),  # no case named: nothing to compare with
    ("最快是第 25 圈換硬胎（有安全車）、第 31 圈換中性胎（沒有安全車）。", False),
    ("最快是第 31 圈換中性胎（有安全車）。", True),
    ("有安全車時最快是第 25 圈換硬胎，比沒有安全車時早 6 圈，比次快方案快 1.2 秒。", False),
    ("有安全車時最快是第 25 圈換硬胎，和沒有安全車時的第 31 圈換中性胎不同。", False),
    ("有安全車時的換法，跟沒有安全車時不同，最快是第 31 圈換中性胎。", True),
    ("有安全車時最快是第 25 圈換中性胎。", True),  # right lap, wrong tyre
    ("有安全車時最快是第 25 圈換雨胎。", True),
    ("安全車沒有出現時，最快是第 25 圈換硬胎。", True),
    ("安全車出現時，最快是第 25 圈進站換上全新硬胎；如果安全車不出現，最快是第 31 圈換中性胎。", False),
])
def test_plans_with_and_without_a_flag_cannot_be_swapped(text, wrong):
    assert bool(swapped_flag_plans(text, fake_views((25, "HARD"), (31, "MEDIUM")))) is wrong
    assert swapped_flag_plans(text, fake_views((25, "HARD"), (31, "MEDIUM"))[:1]) is None, "one result cannot be swapped"


def test_both_cases_must_come_from_the_same_tool():
    """The real mistake: one car alone with the flag against the whole field without it, which gave the same plan in both cases."""
    field = fake_views((48, "HARD"), (48, "HARD"))
    alone = {**fake_views((24, "MEDIUM"), (20, "MEDIUM"))[0], "tool": "compare_strategies"}
    evidence = [field[0], alone, field[1]]
    mixed = "如果第 25 到 27 圈有安全車，最快是第 24 圈換中性胎。沒有安全車時，最快是第 48 圈換硬胎。"
    assert "同一個工具" in swapped_flag_plans(mixed, evidence)
    assert swapped_flag_plans("不管有沒有安全車，最快都是第 48 圈換硬胎。", evidence) is None
    both = [*evidence, {**fake_views((24, "MEDIUM"), (20, "MEDIUM"))[1], "tool": "compare_strategies"}]
    assert "同一個工具" in swapped_flag_plans(mixed, both), "two complete pairs still may not be mixed"
    assert swapped_flag_plans("有安全車時最快是第 24 圈換中性胎，沒有安全車時是第 20 圈換中性胎。", both) is None


def test_cars_too_far_behind_are_only_mentioned_when_it_happened(tools):
    ok = normalize(tools.call_tool("compare_strategies", CTX))
    failed = {"ok": False, "tool": "optimize_race_time", "trace_id": "x", "session_id": None, "driver": None, "as_of_lap": None, "units": {}, "semantics": {}, "facts": {},
              "error": {"code": "invalid_state_or_strategy", "message": "unsupported_lapped_field: a car is more than one unfinished lap behind"}}
    answer = {"summary_zh": "換法在引用裡。有車落後太多圈，這次只看單車，沒有把其他車算進去；這是模擬。",
              "facts": [{"trace_id": ok["trace_id"], "field": "stops", "value": ok["facts"]["stops"], "unit": ok["units"].get("stops", "not_applicable")}]}
    assert [p["code"] for p in validate_answer(answer, [ok])] == ["unsupported_claim"]
    assert validate_answer(answer, [failed, ok]) == []


def test_a_question_back_written_as_text_reaches_the_user(tools):
    asks = "請告訴我您想分析哪一站比賽、哪位車手，以及目前已經跑完幾圈。"
    result, _ = run(tools, ["", asks], "現在要換輪胎嗎？", screen=ScreenContext(), arch="C4")
    assert (result["status"], result["message"]) == ("clarification", asks)
    result, _ = run(tools, ["", "好的，我來處理。"], "現在要換輪胎嗎？", screen=ScreenContext(), arch="C4")
    assert result["status"] == "error"


def test_two_cars_are_not_a_pair():
    flagged, clear = fake_views((25, "HARD"), (31, "MEDIUM"))
    flagged["driver"], clear["driver"] = "VER", "NOR"
    assert swapped_flag_plans("沒有安全車時最快是第 25 圈換硬胎。", [flagged, clear]) is None


def test_the_same_plan_in_both_cases_may_be_said_once():
    assert swapped_flag_plans("不管有沒有安全車，最快都是第 25 圈換硬胎。", fake_views((25, "HARD"), (25, "HARD"))) is None


def test_two_searches_do_not_make_a_right_gap_look_wrong():
    first, second = fake_views((25, "HARD"), (31, "MEDIUM"), flag_gap=0.5, clear_gap=2.0)
    first["facts"]["saving_vs_time_best_s"], second["facts"]["saving_vs_time_best_s"] = 3.0, 0.5
    assert wrong_second_gap("最快方案比次快方案快 0.5 秒。", [first, second]) is None
    assert wrong_second_gap("最快方案比次快方案快 3.0 秒。", [first, second])


@pytest.mark.parametrize("tool", ["compare_strategies", "optimize_race_time"])
def test_the_fallback_answers_the_flag_question_first(tools, tool):
    """The search without the flag runs last; the fixed-format answer used to take the last one."""
    flagged, clear = flag_views(tools, tool)
    answer = template_answer([flagged, clear])
    assert not validate_answer(answer, [flagged, clear], FLAG_QUESTION)
    text = answer["summary_zh"]
    assert text.startswith("如果第 25 到 27 圈有安全車，") and "沒有安全車時，最快的是" in text
    assert f"第 {flagged['facts']['stops'][0]['lap']} 圈" in text.split("沒有安全車時")[0]
    assert next(f for f in answer["facts"] if f["field"] == "stops")["trace_id"] == flagged["trace_id"]


def test_validator_accepts_correct_and_rejects_each_error_class(tools):
    state = normalize(tools.call_tool("get_race_state", CTX))
    field = normalize(tools.call_tool("optimize_race_time", {**CTX, "rival_policy": "actual"}))
    age, good = state["facts"]["tyre_age"], cite(state, "tyre_age")
    def codes(answer, evidence=(state, field)):
        return {p["code"] for p in validate_answer(answer, list(evidence))}
    assert codes({"summary_zh": f"這套輪胎已使用 {age} 圈。", "facts": good}) == set()
    assert codes({"summary_zh": f"近期每圈 {state['facts']['recent_pace_s']} 秒。", "facts": cite(state, "recent_pace_s")}) == set()
    assert "ungrounded_number" in codes({"summary_zh": f"這套輪胎已使用 {age + 7} 圈。", "facts": good})
    assert "value_mismatch" in codes({"summary_zh": "胎況如引用。", "facts": [{**good[0], "value": age + 1}]})
    assert codes({"summary_zh": "胎況如引用。", "facts": [{**good[0], "value": float(age)}]}) == set(), "10 and 10.0 are the same JSON number"
    assert "value_mismatch" in codes({"summary_zh": "胎況如引用。", "facts": [{**good[0], "value": str(age)}]}), "a string is not a number"
    assert "unit_mismatch" in codes({"summary_zh": "胎況如引用。", "facts": [{**good[0], "unit": "year"}]})
    assert "source_mismatch" in codes({"summary_zh": "胎況如引用。", "facts": [{**good[0], "trace_id": "nope"}]})
    assert "unit_error" in codes({"summary_zh": f"胎齡 {age} 年。", "facts": good})
    assert "unsupported_claim" in codes({"summary_zh": "照這個方案一定會贏。", "facts": good})
    hindsight = cite(field, "race_time_from_cutoff_s")
    assert "hindsight_not_disclosed" in codes({"summary_zh": "這是最快的即時決策。", "facts": hindsight})
    assert codes({"summary_zh": "這是賽後檢討，使用了對手之後的實際資料。", "facts": hindsight}) == set()
    other = normalize(tools.call_tool("get_race_state", {**CTX, "driver": "HAM"}))
    assert "context_mismatch" in codes({"summary_zh": "兩位車手的胎況如引用。", "facts": good + cite(other, "tyre_age")}, (state, other))
    assert ungrounded_numbers("第20圈、2025 年、plan-74be0f8412", [state]) == [], "context numbers and plan ids are not claims"
    assert ungrounded_numbers("第21圈", [state]) == ["21"]
    template = template_answer([state, field])
    assert not validate_answer(template, [state, field]) and "賽後檢討" in template["summary_zh"]
    error = normalize(tools.call_tool("simulate_strategy", {**CTX, "stops": [{"lap": 19, "compound": "HARD"}]}))
    assert error["facts"]["error_code"] == "invalid_state_or_strategy" and not validate_answer(template_answer([error]), [error])
    mc = normalize(tools.call_tool("run_monte_carlo", {**CTX, "samples": 300}))
    p = mc["facts"]["probability_best_faster_than_second"]
    assert mc["units"]["probability_best_faster_than_second"] == "fraction_0_1" and mc["plan_id"]
    mc_template = template_answer([mc])
    assert not validate_answer(mc_template, [mc]) and "不是勝率" in mc_template["summary_zh"]
    percent = f"{round(p * 100)}%"
    fact = cite(mc, "probability_best_faster_than_second")
    assert codes({"summary_zh": f"最佳方案比第二名快的模擬機率約 {percent}，不是勝率。", "facts": fact}, (mc,)) == set()
    assert "ungrounded_number" in codes({"summary_zh": f"最佳方案比第二名快的模擬機率約 {round(p * 100) + 9}%，不是勝率。", "facts": fact}, (mc,))
    assert "unsupported_claim" in codes({"summary_zh": f"這個方案的勝率約 {percent}。", "facts": fact}, (mc,))


def test_gap_between_two_plans_is_never_given_as_a_gap_between_cars(tools):
    plans = normalize(tools.call_tool("compare_strategies", CTX))
    gap = plans["facts"]["best_plan_vs_second_plan_s"]
    assert "second_place_gap_s" not in plans["facts"], "read by the model as the gap to the car in second"
    assert "不是與第二名車手的車距" in plans["semantics"]["best_plan_vs_second_plan_s"]
    fact = cite(plans, "best_plan_vs_second_plan_s")
    def codes(text):
        return {p["code"] for p in validate_answer({"summary_zh": text, "facts": fact}, [plans])}
    assert "unsupported_claim" in codes(f"目前領先第二名僅 {gap} 秒。")
    assert "unsupported_claim" in codes(f"VER 落後第 2 名車手 {gap} 秒。")
    for fine in (f"最快的方案比次快的方案快 {gap} 秒。", f"最佳方案領先第二名方案 {gap} 秒。", f"目前領先，兩個方案只差 {gap} 秒。"):
        assert codes(fine) == set(), fine


def test_adapter_native_tool_round_trip_usage_timeout_and_key_redaction():
    seen = []
    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        assert request.headers["authorization"] == "Bearer sk-test-secret" and request.headers["x-api-key"] == "sk-test-secret"
        assert body["thinking"] == {"type": "disabled"}
        if len(seen) == 1:
            return httpx.Response(200, json={"model": "m", "stop_reason": "tool_use", "usage": {"input_tokens": 7, "output_tokens": 3},
                                             "content": [{"type": "thinking", "thinking": "..."}, {"type": "tool_use", "id": "a1", "name": "get_race_state", "input": CTX}]})
        if len(seen) == 2:
            return httpx.Response(200, json={"content": [{"type": "text", "text": "完成"}]})
        if len(seen) == 3:
            return httpx.Response(500, text="boom sk-test-secret")
        raise httpx.ReadTimeout("slow")
    llm = ServerLLM("http://server.test/llm/", "m", "sk-test-secret", transport=httpx.MockTransport(handler))
    first = llm.chat("s", [{"role": "user", "content": "q"}], [{"name": "get_race_state", "description": "d", "input_schema": {"type": "object"}}])
    assert first.tool_calls == [{"id": "a1", "name": "get_race_state", "input": CTX}] and first.usage_record() == {"input_tokens": 7, "output_tokens": 3}
    assert all(b["type"] != "thinking" for b in first.content)
    second = llm.chat("s", [{"role": "user", "content": "q"}])
    assert second.text == "完成" and second.usage_record() == "unknown", "missing usage is unknown, never estimated"
    assert seen[0]["temperature"] == 0 and seen[0]["tools"] and "tools" not in seen[1]
    with pytest.raises(LLMError) as http_error:
        llm.chat("s", [])
    assert http_error.value.code == "llm_http_error" and "sk-test-secret" not in str(http_error.value)
    with pytest.raises(LLMError) as timeout:
        llm.chat("s", [])
    assert timeout.value.code == "llm_timeout"
    assert "sk-test-secret" not in json.dumps(llm.describe())
    with pytest.raises(LLMError):
        ServerLLM("http://x", "m", "")
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1} and parse_json_object('說明：{"a": 1} 以上') == {"a": 1}


SKILL_CASES = [
    ("pit-window-analysis", "跑完20圈後比較單車換胎辦法", "compare_strategies", {}, "remaining_time_s",
     lambda f: f"單車模擬最快方案預估剩餘 {f['remaining_time_s']} 秒；這是模擬。"),
    ("safety-car-response", "假設第25到27圈有SC，考慮全場交通找最快策略", "optimize_race_time",
     {"scenario": {"kind": "SC", "start_lap": 25, "end_lap": 27}}, "race_time_from_cutoff_s",
     lambda f: f"在指定的安全車情境下，含交通的模擬完賽時間約 {f['race_time_from_cutoff_s']} 秒；情境是假設，不是預測。"),
    ("counterfactual-replay", "試算第27圈結束換硬胎的單車方案", "simulate_strategy",
     {"stops": [{"lap": 27, "compound": "HARD"}]}, "remaining_time_s",
     lambda f: f"照你指定的方案，單車模擬預估剩餘 {f['remaining_time_s']} 秒；這是模擬。"),
    ("post-race-review", "做賽後檢討：用對手後來實際的進站，找含交通最快的策略", "optimize_race_time",
     {"rival_policy": "actual"}, "race_time_from_cutoff_s",
     lambda f: f"這是賽後檢討，使用了對手之後的實際資料：模擬完賽時間約 {f['race_time_from_cutoff_s']} 秒。"),
]


@pytest.mark.parametrize("skill,question,tool,extra,field,text", SKILL_CASES, ids=[c[0] for c in SKILL_CASES])
def test_four_core_skills_end_to_end(tools, skill, question, tool, extra, field, text):
    assert skill in CORE_SKILLS
    result, _ = run(tools, [
        [call("load_skill", name=skill)],
        [call("get_race_state", **CTX)],
        [call(tool, **CTX, **extra)],
        answer_from_last(text, field, "stops"),
    ], question, arch="C2")
    assert result["status"] == "answered", (result["error"], result["validation"])
    assert [l["name"] for l in result["skills"]["loads"]] == [skill]
    executed = [e for e in result["trace"] if e["event"] == "tool_completed"]
    assert [e["tool"] for e in executed] == ["get_race_state", tool] and all(e["ok"] for e in executed)
    assert {r["tool"] for r in result["answer"]["evidence_refs"]} == {tool}
    assert result["fallback"]["used"] is False


def test_tool_call_written_as_text_is_not_executed_and_gets_a_native_hint(tools):
    text_call = json.dumps({"tool": "get_race_state", "arguments": CTX})
    result, llm = run(tools, [text_call, [call("get_race_state", **CTX)],
                              answer_from_last(lambda f: f"這套輪胎已使用 {f['tyre_age']} 圈。", "tyre_age")], "查目前胎況")
    assert result["status"] == "answered"
    assert [e["event"] for e in result["trace"]].count("text_tool_call") == 1
    assert [e["tool"] for e in result["trace"] if e["event"] == "tool_completed"] == ["get_race_state"], "the text call itself never ran"
    assert "原生工具呼叫" in llm.calls[1]["messages"][-1]["content"]
    assert result["validation"]["attempts"] == [{"passed": True, "problems": []}], "a text tool call is not counted as an answer draft"


def test_supervisor_calling_a_numerical_tool_gets_one_reminder(tools):
    steps = graph_steps([{"accept": True, "issues": []}])
    steps.insert(0, [call("get_race_state", **CTX)])  # misrouted reply: a tool the Supervisor does not have
    result, _ = run(tools, steps, "現在應不應該進站？", arch="C3")
    assert result["status"] == "answered"
    assert [e["event"] for e in result["trace"]].count("supervisor_retry") == 1
    assert [(e["role"], e["tool"]) for e in result["trace"] if e["event"] == "tool_completed"] == [
        ("Data Analyst", "get_race_state"), ("Strategy", "compare_strategies"), ("Strategy", "short_term_outlook")]


def test_pure_lookup_skips_the_strategy_role(tools):
    assign = dict(**CTX, data_task="查輪胎狀態", strategy_task="")
    def author(messages):
        view = payload_of(messages[-1])["evidence"][-1]
        return json.dumps({"summary_zh": f"這套輪胎已使用 {view['facts']['tyre_age']} 圈。", "facts": cite(view, "tyre_age")}, ensure_ascii=False)
    result, _ = run(tools, [[call("assign_work", **assign)], [call("get_race_state", **CTX)], author, json.dumps({"accept": True, "issues": []})],
                    "現在輪胎狀況怎麼樣？", arch="C3")
    assert result["status"] == "answered"
    assert "Strategy" not in [e["role"] for e in result["trace"] if e["event"] == "model_completed"]


def test_short_citation_retry_receives_the_actual_failed_candidate(tools):
    def initial(messages):
        view = payload_of(messages[-1])["evidence"][0]
        assert view["ref"] == "E1"
        return json.dumps({"summary_zh": f"胎齡{view['facts']['tyre_age']}圈，目前第{view['facts']['position']}名。",
                           "citations": ["E1.tyre_age"]}, ensure_ascii=False)

    def repair(messages):
        payload = payload_of(messages[-1])
        assert payload["previous_candidate"]["citations"] == ["E1.tyre_age"]
        assert any(p["code"] == "ungrounded_number" for p in payload["program_validation_problems"])
        return json.dumps({**payload["previous_candidate"], "citations": ["E1.tyre_age", "E1.position"]}, ensure_ascii=False)

    assignment = dict(**CTX, data_task="查狀態", strategy_task="")
    result, _ = run(tools, [[call("assign_work", **assignment)], [call("get_race_state", **CTX)], initial, repair,
                           json.dumps({"accept": True, "issues": []})], "胎齡和當下名次？", arch="C3")
    assert result["status"] == "answered" and not result["fallback"]["used"]
    assert len(result["validation"]["attempts"]) == 2
    assert result["validation"]["attempts"][0]["candidate"]["summary_zh"] == result["answer"]["summary_zh"]
    assert {f["field"] for f in result["answer"]["facts"]} == {"tyre_age", "position"}


def test_nonfinite_failed_candidate_can_be_recorded_without_breaking_trace(tools):
    from agents.runtime import _Run

    runtime = AgentRuntime(ScriptedLLM([]), tools, save_traces=False)
    state = _Run(runtime, "查胎齡", SCREEN, "C3", None, None)
    evidence = normalize(tools.call_tool("get_race_state", CTX))
    state.evidence = [evidence]
    bad = {"summary_zh": "查胎齡", "facts": [{**cite(evidence, "tyre_age")[0], "value": float("nan")}]}
    assert state.validate(bad)
    result = state.result("blocked")
    assert isinstance(result["validation"]["attempts"][0]["candidate"], str)
    json.dumps(result, allow_nan=False)


def test_object_argument_sent_as_json_string_is_decoded_once_and_recorded(tools):
    scenario = {"kind": "SC", "start_lap": 25, "end_lap": 27}
    result, _ = run(tools, [[call("compare_strategies", **CTX, scenario=json.dumps(scenario))],
                            answer_from_last(lambda f: f"單車模擬剩餘 {f['remaining_time_s']} 秒；SC 是假設情境。", "remaining_time_s")],
                    "假設第25到27圈出SC，比較單車策略")
    assert result["status"] == "answered"
    repaired = [e for e in result["trace"] if e["event"] == "arguments_repaired"]
    assert len(repaired) == 1 and repaired[0]["fields"] == ["scenario"]
    done = next(e for e in result["trace"] if e["event"] == "tool_completed")
    assert done["arguments"]["scenario"] == scenario
    bad, _ = run(tools, [[call("compare_strategies", **CTX, scenario="SC 25-27")], [call("ask_clarification", question="?")]], "假設第25到27圈出SC")
    rejected = next(e for e in bad["trace"] if e["event"] == "tool_rejected")
    assert "不要包成字串" in rejected["error"]["message"] and not any(e["event"] == "arguments_repaired" for e in bad["trace"])


def test_each_model_call_extends_the_previous_messages_unchanged(tools):
    """The server reuses its prompt cache only while earlier messages stay byte-identical."""
    _, llm = run(tools, [[call("get_race_state", **CTX)], answer_from_last(lambda f: f"胎齡 {f['tyre_age']} 圈。", "tyre_age")], "查目前胎況")
    first, second = (c["messages"] for c in llm.calls[:2])
    assert len(second) > len(first) and second[:len(first)] == first


@pytest.mark.parametrize("question, needs_strategy", [("現在該換什麼胎?", True), ("那現在該換甚麼胎", True), ("建議換成什麼胎？", True), ("現在用什麼胎？", False), ("這套胎用了幾圈", False)])
def test_advice_about_tyres_is_not_mistaken_for_a_tyre_lookup(tools, question, needs_strategy):
    """Trace d8bea8a7 (2026-12-23): 「現在該換什麼胎?」 matched "什麼胎", so no strategy tool was ever called."""
    assignment = _Run(AgentRuntime(ScriptedLLM([]), tools, save_traces=False), question, SCREEN, "C4", None, None).screen_assignment()
    assert bool(assignment["strategy_task"]) is needs_strategy


@pytest.mark.parametrize("written", ["安全車", "Safety Car", "safety car", "Virtual Safety Car", "SC", "VSC"])
def test_every_name_of_the_safety_car_picks_the_safety_car_skill(tools, written):
    question = f"如果出 {written}，現在該進站嗎？"
    run_ = _Run(AgentRuntime(ScriptedLLM([]), tools, save_traces=False), question, SCREEN, "C4", None, None)
    assert run_.screen_assignment()["skill"] == "safety-car-response"


def test_template_answers_a_strategy_question_with_a_strategy(tools):
    """Trace 71495c98 (2026-12-23): the fastest-plan question was answered with 「共觀測到 1 段 stint」."""
    steps = [[call("get_race_state", **CTX)], [call("get_stint_history", **CTX)], LLMError("llm_timeout", "逾時")]
    result, _ = run(tools, steps, "這圈進站的話，完賽最快的辦法是什麼？跟只看單車最快差多少？")
    assert result["status"] == "answered" and result["fallback"]["used"]
    assert "stint" not in result["answer"]["summary_zh"] and "預估剩餘時間" in result["answer"]["summary_zh"]
    lookup, _ = run(tools, [[call("get_stint_history", **CTX)], LLMError("llm_timeout", "逾時")], "列出這位車手的 stint 歷程")
    assert "用過 2 套胎" in lookup["answer"]["summary_zh"] and lookup["budget"]["used"]["tool_calls"] == 1


def test_skills_never_tell_the_four_roles_to_answer_in_another_format():
    """The commentary rules of the retired assistant once sat in a Skill and made the Supervisor drop its JSON answer."""
    library = SkillLibrary()
    for name in library.names():
        assert not re.search(r"行尾用|\[e\d+\]|每句獨立一行", library.load(name)["body"]), name
    assert "行尾用" in library.reference("commentary")["body"]


ACCEPT = json.dumps({"accept": True, "issues": []})


@pytest.mark.parametrize("question, compound, allowed", [
    ("預測接下來 5 圈的單圈時間", "HARD", False),            # nobody asked for new tyres
    ("用目前的硬胎再跑 5 圈，圈速多少？", "HARD", False),
    ("不換胎的話，接下來 5 圈圈速？", "MEDIUM", False),
    ("用中性胎預測接下來 5 圈的圈速", "MEDIUM", True),
    ("現在換硬胎，接下來 5 圈圈速？", "HARD", True),
    ("predict the next 5 laps on softs", "SOFT", True),
    ("預測接下來 5 圈的單圈時間", None, True),
])
def test_a_fresh_set_is_only_predicted_when_the_question_is_about_one(question, compound, allowed):
    problem = grounding_problem({**CTX, "horizon": 5, "compound": compound}, SCREEN, question)
    assert (problem is None) is allowed, problem


def test_lap_prediction_with_an_unasked_tyre_is_redone_on_the_current_set(tools):
    result, _ = run(tools, [
        [call("get_race_state", **CTX)],
        [call("predict_lap_times", **CTX, horizon=3, compound="HARD")],
        [call("predict_lap_times", **CTX, horizon=3)],
        json.dumps({"summary_zh": "模型預測如引用。", "citations": ["E2.predicted_laps"]}), ACCEPT,
    ], "預測接下來 3 圈的單圈時間", SCREEN, arch="C4", dispatch=True)
    assert result["status"] == "answered", result
    state, laps = result["evidence"]
    assert laps["facts"]["predicted_laps"][0]["tyre_age"] == state["facts"]["tyre_age"] + 1
    assert "沿用目前這套胎" in laps["semantics"]["predicted_laps"]
    assert [e["error"]["code"] for e in result["trace"] if e["event"] == "tool_rejected"] == ["context_not_grounded"]


def test_a_prediction_on_new_tyres_says_so(tools):
    view = normalize(tools.call_tool("predict_lap_times", {**CTX, "horizon": 3, "compound": "HARD"}))
    assert "全新的胎" in view["semantics"]["predicted_laps"]


def test_a_role_that_only_writes_text_is_reminded_and_the_state_is_still_looked_up(tools):
    answer = json.dumps({"summary_zh": "胎況如引用。", "citations": ["E1.compound"]})
    result, llm = run(tools, ["硬胎，24 圈", [call("get_race_state", **CTX)], answer, ACCEPT], "目前是什麼胎？", SCREEN, arch="C4", dispatch=True)
    assert result["status"] == "answered" and [e["role"] for e in result["trace"] if e["event"] == "role_reminded"] == ["Data Analyst"]
    assert "沒有呼叫任何工具" in json.dumps(llm.calls[1]["messages"], ensure_ascii=False)
    # Reminded and still no call: the programme makes the lookup itself, so there is evidence to answer from.
    result, _ = run(tools, ["硬胎，24 圈", "還是硬胎", answer, ACCEPT], "目前是什麼胎？", SCREEN, arch="C4", dispatch=True)
    assert result["status"] == "answered" and [e["tool"] for e in result["evidence"]] == ["get_race_state"]
    # A list of races is not a lookup of this car.
    listed, _ = run(tools, [[call("list_races")], "查完了", json.dumps({"summary_zh": "胎況如引用。", "citations": ["E2.compound"]}), ACCEPT],
                    "目前是什麼胎？", SCREEN, arch="C4", dispatch=True)
    assert listed["status"] == "answered" and [e["tool"] for e in listed["evidence"]] == ["list_races", "get_race_state"]


def test_strategy_may_say_that_nothing_needs_calculating(tools):
    result, _ = run(tools, [[call("get_race_state", **CTX)], "不需要", json.dumps({"summary_zh": "胎況如引用。", "citations": ["E1.compound"]}), ACCEPT],
                    "這套胎的情況說明一下", SCREEN, arch="C4", dispatch=True)
    assert result["status"] == "answered" and not [e for e in result["trace"] if e["event"] == "role_reminded"]


def test_supervisor_cannot_keep_asking_for_what_the_question_says(tools):
    question = "2025 巴林正賽 LEC 已跑完第 20 圈，比較換胎策略"
    named = {"session_id": "2025_bahrain_R", "driver": "LEC", "as_of_lap": 20}
    assert named_context(question) == named
    result, llm = run(tools, [[call("ask_clarification", question="請問哪位車手？")], [call("ask_clarification", question="請問您想分析哪位車手？")],
                              [call("get_race_state", **named)], [call("compare_strategies", **named)],
                              json.dumps({"summary_zh": "建議如引用，這是模擬，排序不確定。", "citations": ["E2.stops", "E2.ranking_status"]}), ACCEPT],
                      question, ScreenContext(), arch="C4")
    assert result["context"] == named and [e["tool"] for e in result["evidence"]] == ["get_race_state", "compare_strategies"], result
    assert "LEC" in json.dumps(llm.calls[1]["messages"][-1], ensure_ascii=False), "the refusal says what the programme read"


@pytest.mark.parametrize("question", ["2025 巴林 VER 和 LEC 第 20 圈誰該先停", "2025 巴林第 20 圈該停嗎", "巴林 VER 已跑完第 20 圈", "2026 西班牙 VER 已跑完第 20 圈"])
def test_a_context_that_could_be_two_things_is_not_filled_in(question):
    assert named_context(question) is None
