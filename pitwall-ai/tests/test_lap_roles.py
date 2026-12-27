"""A requested pit-stop lap must not silently become the decision data cutoff."""
import pytest

from agents.context import ScreenContext, grounding_problem, lap_mentions
from agents.runtime import AgentRuntime, _Run
from agents.mcp_client import DirectToolClient
from tests.test_agent_runtime import ScriptedLLM, CTX, SCREEN


@pytest.mark.parametrize("question", [
    "把第25圈結束換中性胎的方案放進全場多車模擬，看含交通的完賽時間",
    "第25圈進站換中胎", "跑完第25圈後才進站", "第25圈換上硬胎",
    "pit after lap 25", "box on lap 25", "lap 25 pit",
])
def test_future_pit_lap_keeps_complete_screen_cutoff(question):
    decision, planned = lap_mentions(question)
    assert planned == {25} and not decision
    assert grounding_problem({**CTX, "as_of_lap": 25}, SCREEN, question)
    assert grounding_problem({**CTX, "stops": [{"lap": 25, "compound": "MEDIUM"}]}, SCREEN, question) is None
    runtime = AgentRuntime(ScriptedLLM([]), DirectToolClient(), save_traces=False)
    state = _Run(runtime, question, SCREEN, "C4", None, None)
    assert state.screen_assignment()["as_of_lap"] == 20


@pytest.mark.parametrize("question", ["改成第23圈分析，並在第25圈進站", "已跑完第23圈，第25圈換中性胎"])
def test_explicit_cutoff_override_still_reaches_supervisor(question):
    assert lap_mentions(question) == ({23}, {25})
    assert grounding_problem({**CTX, "as_of_lap": 23}, SCREEN, question) is None
    state = _Run(AgentRuntime(ScriptedLLM([]), DirectToolClient(), save_traces=False), question, SCREEN, "C4", None, None)
    assert state.screen_assignment() is None


def test_same_number_explicitly_used_for_both_roles_is_not_discarded():
    question = "已跑完第25圈，就在第25圈進站換中性胎"
    assert lap_mentions(question) == ({25}, {25})
    assert grounding_problem({**CTX, "as_of_lap": 25}, SCREEN, question) is None


def test_already_completed_is_a_cutoff_even_when_followed_by_a_pit_action():
    question = "已完成第25圈進站換中胎，幫我分析"
    assert lap_mentions(question) == ({25}, {25})
    assert grounding_problem({**CTX, "as_of_lap": 25}, SCREEN, question) is None
