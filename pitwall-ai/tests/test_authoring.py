"""Short citations must retain exact source binding and the existing validation boundary."""
from copy import deepcopy

import pytest

from agents.authoring import author_evidence, bind_citations
from agents.evidence import validate_answer


@pytest.fixture
def evidence():
    return [{"trace_id": "actual-tool", "tool": "compare_strategies", "ok": True,
             "session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20,
             "facts": {"stops": [{"lap": 27, "compound": "HARD"}], "remaining_time_s": 3636.55},
             "units": {"stops": "end_of_completed_lap", "remaining_time_s": "s"}, "semantics": {}}]


def test_model_selects_sources_but_does_not_copy_nested_tool_values(evidence):
    views = author_evidence(evidence)
    assert views[0]["ref"] == "E1" and "ref" not in evidence[0]
    candidate = bind_citations({"summary_zh": "單車模擬：跑完第27圈換硬胎，剩餘3636.55秒。",
                                "citations": ["E1.stops", "E1.remaining_time_s"]}, evidence)
    assert validate_answer(candidate, evidence) == []
    candidate["facts"][0]["value"][0]["lap"] = 99
    assert evidence[0]["facts"]["stops"][0]["lap"] == 27


def test_short_citations_do_not_add_uncited_sources_or_fix_invented_numbers(evidence):
    candidate = bind_citations({"summary_zh": "第27圈換胎，剩餘999秒。", "citations": ["E1.remaining_time_s"]}, evidence)
    problems = validate_answer(candidate, evidence)
    assert any(p["code"] == "ungrounded_number" and "27" in p["detail"] and "999" in p["detail"] for p in problems)


@pytest.mark.parametrize("refs", [["E0.stops"], ["E2.stops"], ["E1.unknown"], ["E1.stops.0.lap"], [{}], [], "E1.stops"])
def test_invalid_short_citations_fail_closed(evidence, refs):
    with pytest.raises(ValueError):
        bind_citations({"summary_zh": "策略比較", "citations": refs}, evidence)


def test_extra_fields_are_not_silently_dropped(evidence):
    with pytest.raises(ValueError):
        bind_citations({"summary_zh": "策略比較", "citations": ["E1.stops"], "invented": 99}, evidence)


def test_legacy_raw_facts_are_still_verified_instead_of_overwritten(evidence):
    candidate = {"summary_zh": "剩餘999秒。", "facts": [{"trace_id": "actual-tool", "field": "remaining_time_s", "value": 999, "unit": "s"}]}
    bound = bind_citations(deepcopy(candidate), evidence)
    assert bound == candidate
    assert any(p["code"] == "value_mismatch" for p in validate_answer(bound, evidence))
