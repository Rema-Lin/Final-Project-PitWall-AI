"""Offline execution of the 172 routing answer keys; no model quality claim."""
import pytest

from agents.service import PitWallService
from scripts.routing_cases import get_cases


@pytest.fixture(scope="module")
def bank_service():
    return PitWallService()


def parameters():
    for case in get_cases():
        yield pytest.param(case, id=case["id"])


@pytest.mark.parametrize("case", list(parameters()))
def test_routing_answer_key_executes(case, bank_service):
    if case["tool"] == "ask_clarification":
        assert not case["arguments"], "Incomplete context must not invent numerical arguments"
        return
    output = bank_service.call_tool(case["tool"], case["arguments"])
    if case.get("error_code"):
        assert not output["ok"] and output["error"]["code"] == case["error_code"]
    else:
        assert output["ok"], output["error"]


@pytest.mark.xfail(strict=True, reason="Original Austria L20 snapshot has a lapped car; asynchronous simulation remains unsupported")
def test_original_austria_lapped_snapshot_is_still_rejected(bank_service):
    output = bank_service.call_tool("optimize_race_time", {"session_id": "2022_austria_R", "driver": "VER", "as_of_lap": 20})
    assert output["ok"], output["error"]
