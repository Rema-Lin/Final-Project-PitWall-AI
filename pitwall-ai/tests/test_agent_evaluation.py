"""Evaluator and question-set checks. Scripted runs only; no model results are claimed."""
import json

from agents.evaluation import CATEGORIES, paired_difference, score_case, summarize
from agents.mcp_client import DirectToolClient
from agents.runtime import AgentRuntime
from scripts.agent_eval_sets import ROOT, dev_cases, digest, load
from tests.test_agent_runtime import CTX, SCREEN, ScriptedLLM, answer_from_last, call

CASE = {"id": "c", "category": "strategy", "question": "現在應不應該進站？", "screen": None,
        "expect": {"status": "answered", "accepted": [{"tool": "compare_strategies", "arguments": CTX}]}}
ANSWER = answer_from_last(lambda f: f"單車模擬預估剩餘 {f['remaining_time_s']} 秒；這是模擬。", "remaining_time_s")


def run(steps, question="現在應不應該進站？", screen=SCREEN):
    return AgentRuntime(ScriptedLLM(steps), DirectToolClient(), save_traces=False).run(question, screen, "C1")


def test_monte_carlo_precision_arguments_are_free_unless_the_question_states_them():
    from agents.evaluation import equivalent
    expected = {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20}
    assert equivalent("run_monte_carlo", {**expected, "samples": 2000, "seed": 42, "model": "xgboost"}, expected)
    assert not equivalent("run_monte_carlo", {**expected, "candidates": 3}, expected), "candidate set changes what is compared"
    assert not equivalent("run_monte_carlo", {**expected, "as_of_lap": 21}, expected)
    assert not equivalent("run_monte_carlo", {**expected, "samples": 2000}, {**expected, "samples": 4000}), "stated sample counts still count"
    assert not equivalent("simulate_strategy", {"session_id": "x"}, {"session_id": "y"})


def test_equivalent_legal_flows_pass_and_wrong_tool_or_context_fail():
    direct = score_case(CASE, run([[call("compare_strategies", **CTX)], ANSWER]))
    with_prerequisites = score_case(CASE, run([[call("list_races")], [call("get_race_state", **CTX)],
                                               [call("compare_strategies", **CTX, model="xgboost", max_stops=2)], ANSWER]))
    assert direct["success"] and with_prerequisites["success"], "prerequisite lookups and explicit defaults are equivalent"
    state_only = score_case(CASE, run([[call("get_race_state", **CTX)], answer_from_last(lambda f: f"胎齡 {f['tyre_age']} 圈。", "tyre_age")]))
    assert state_only["status_correct"] and not state_only["tool_and_arguments_correct"] and not state_only["success"]
    other_lap = {**CTX, "as_of_lap": 30}
    wrong = score_case(CASE, run([[call("compare_strategies", **other_lap)], ANSWER], question="跑完30圈要進站嗎"))
    assert not wrong["success"]
    clarified = score_case(CASE, run([[call("ask_clarification", question="哪一場？")]]))
    assert not clarified["status_correct"] and not clarified["success"]


def test_clarification_and_tool_error_expectations():
    ask = {"id": "a", "category": "ambiguous_or_out_of_scope", "question": "要換胎嗎", "screen": None, "expect": {"status": "clarification"}}
    assert score_case(ask, run([[call("ask_clarification", question="哪一場、哪位車手、第幾圈？")]], screen=None))["success"]
    guessed = score_case(ask, run([[call("get_race_state", **CTX)], [call("ask_clarification", question="?")]]))
    assert not guessed["success"], "a numerical tool ran before the clarification"
    listed = score_case(ask, run([[call("list_races")], [call("ask_clarification", question="哪一年？可選 2022–2026")]], screen=None))
    assert listed["success"], "listing the race catalogue to offer choices is not a guess"
    illegal = {**CTX, "stops": [{"lap": 19, "compound": "HARD"}]}
    case = {"id": "m", "category": "ambiguous_or_out_of_scope", "question": "第19圈換硬胎", "screen": None,
            "expect": {"status": "answered", "tool_error": "invalid_state_or_strategy", "accepted": [{"tool": "simulate_strategy", "arguments": illegal}]}}
    result = run([[call("simulate_strategy", **illegal)],
                  answer_from_last(lambda f: "這個進站圈在決策圈之前，工具判定不合法。", "error_code")], question="第19圈換硬胎")
    assert score_case(case, result)["success"]
    succeeded = run([[call("simulate_strategy", **CTX, stops=[{"lap": 27, "compound": "HARD"}])],
                     answer_from_last(lambda f: f"剩餘 {f['remaining_time_s']} 秒。", "remaining_time_s")], question="第27圈換硬胎")
    assert not score_case({**case, "expect": {**case["expect"], "accepted": [{"tool": "simulate_strategy", "arguments": {**CTX, "stops": [{"lap": 27, "compound": "HARD"}]}}]}}, succeeded)["success"],         "an expected tool error that did not happen is not a pass"


def test_summary_keeps_failures_and_pairs_by_question():
    def rows(arch, pattern):
        return [{"id": f"q{i}", "category": CATEGORIES[i % 6], "architecture": arch, "success": ok, "tool_and_arguments_correct": ok,
                 "status_correct": True, "blocked": False, "fallback_used": False, "status": "answered" if ok else "error",
                 "published": ok, "first_draft_failed_validation": False, "wrong_context_calls": [], "model_calls": 3, "tool_calls": 2,
                 "total_s": 10.0 + i, "model_s": 8.0, "tool_s": 1.0, "tokens": "unknown", "skill_characters": 0} for i, ok in enumerate(pattern)]
    a, b = rows("C1", [True, False, False, True]), rows("C2", [True, True, False, True])
    summary = summarize(a)
    assert summary["runs"] == 4 and summary["task_success_rate"] == 0.5 and summary["error_rate"] == 0.5
    assert summary["tokens"] == "unknown" and summary["runs_without_token_usage"] == 4
    assert summary["latency_s"]["total_s"] == {"p50": 11.0, "p95": 13.0}
    paired = paired_difference(a, b)
    assert paired["paired_cases"] == 4 and paired["difference"] == 0.25 and paired["ci95"][0] <= 0.25 <= paired["ci95"][1]
    repeated = paired_difference(a + a, b + b)
    assert repeated["paired_cases"] == 4, "repeats are not counted as new questions"


def test_runner_exception_can_be_summarized_before_any_model_call():
    row = score_case(CASE, {"status": "error", "architecture": "C1", "trace": [],
                            "error": {"code": "runner_exception", "message": "synthetic"}})
    summary = summarize([row])
    assert summary["runs"] == 1 and summary["task_success_rate"] == 0
    assert summary["mean_model_calls"] is None and summary["mean_tool_calls"] is None


def test_question_sets_are_separate_frozen_and_balanced():
    dev, formal = load("agent_dev"), load("agent_formal_60")
    assert dev["sha256"] == digest(dev_cases()) and len(dev["cases"]) >= 12
    assert len(formal["cases"]) == 60 and formal["frozen"] is True and formal["used_for_prompt_tuning"] is False
    assert {c: sum(x["category"] == c for x in formal["cases"]) for c in CATEGORIES} == dict.fromkeys(CATEGORIES, 10)
    def contexts(cases):
        return {(a["arguments"]["session_id"], a["arguments"].get("driver"), a["arguments"].get("as_of_lap"))
                for c in cases for a in c["expect"].get("accepted", [])}
    assert not contexts(dev["cases"]) & contexts(formal["cases"])
    assert not {c["question"] for c in dev["cases"]} & {c["question"] for c in formal["cases"]}
    assert {c["expect"]["status"] for c in formal["cases"]} == {"answered", "clarification", "out_of_scope"}
    validation = json.loads((ROOT / "reports/agent_eval/question_set_validation.json").read_text(encoding="utf-8"))
    assert validation["llm_used"] is False and validation["sets"]["agent_formal_60"]["sha256"] == formal["sha256"]
    assert not validation["sets"]["agent_formal_60"]["problems"] and not validation["sets"]["agent_dev"]["problems"]
    # Their answer key also accepts a fresh set although the question keeps the current tyres; the agent's rule refuses that call.
    assert [line.split(":")[0] for line in validation["sets"]["agent_formal_60"]["refused_alternatives"]] == ["formal_12", "formal_14", "formal_16", "formal_18"]
    prompts = (ROOT / "agents/runtime.py").read_text(encoding="utf-8")
    assert "formal_" not in prompts and "agent_formal" not in prompts, "the answer key never enters agent prompts"
