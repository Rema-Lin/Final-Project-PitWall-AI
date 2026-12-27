"""Correctness regressions: saved real answers, request isolation, and verified fallback."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pytest

from agents.evidence import normalize, template_answer, validate_answer, ungrounded_numbers
from agents.service import PitWallService
from simulator.montecarlo import ResidualBank

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = sorted((ROOT / "tests/fixtures/real_answers").glob("*.json"))


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_real_answers_mode(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    codes = {p["code"] for p in validate_answer(data["answer"], data["evidence"], data["question"])}
    assert ("hindsight_mode_mismatch" in codes) == data["expect_mode_mismatch"]


@pytest.mark.parametrize("text,blocked", [
    ("這是賽後檢討。", True), ("這是基於事後資訊的分析。", True),
    ("這是即時決策，非事後檢討。", False), ("這不是賽後檢討。", False),
    ("無法保證優於當年。", False), ("不能保證一定贏。", False),
    ("保證一定贏。", True), ("不是勝率，但是勝率為90%。", True),
])
def test_negated_claims(text, blocked):
    e = {"trace_id": "e", "tool": "get_race_state", "ok": True, "session_id": None,
         "driver": None, "as_of_lap": None, "facts": {"compound": "HARD"}, "units": {}, "semantics": {}}
    a = {"summary_zh": text, "facts": [{"trace_id": "e", "field": "compound", "value": "HARD", "unit": "not_applicable"}]}
    assert bool(validate_answer(a, [e])) == blocked


def test_cited_semantic_threshold_is_a_number_source():
    e = {"trace_id": "e", "tool": "run_monte_carlo", "ok": True, "session_id": None,
         "driver": None, "as_of_lap": None, "facts": {"ranking_status": "uncertain"}, "units": {},
         "semantics": {"ranking_status": "最佳比第二名快的機率未達90%"}}
    a = {"summary_zh": "方案比較機率未達90%，排序不確定。", "facts": [
        {"trace_id": "e", "field": "ranking_status", "value": "uncertain", "unit": "not_applicable"}]}
    assert validate_answer(a, [e]) == []


def test_empty_evidence_has_no_template():
    assert template_answer([{"tool": "unknown", "ok": True, "facts": {}, "units": {}}]) is None


@pytest.mark.parametrize("field,value", [("trace_id", []), ("trace_id", {}), ("field", []), ("field", 1), ("unit", None)])
def test_malformed_citation_is_rejected_without_crashing(field, value):
    evidence = {"trace_id": "e", "tool": "get_race_state", "ok": True, "session_id": None,
                "driver": None, "as_of_lap": None, "facts": {"compound": "HARD"}, "units": {}, "semantics": {}}
    fact = {"trace_id": "e", "field": "compound", "value": "HARD", "unit": "not_applicable", field: value}
    problems = validate_answer({"summary_zh": "目前使用硬胎。", "facts": [fact]}, [evidence])
    assert any(p["code"] == "schema" for p in problems)


def test_negative_number_strings_keep_their_sign():
    evidence = [{"facts": {"error_message": "差值是-3.75秒"}, "as_of_lap": None, "session_id": None}]
    assert ungrounded_numbers("差值-3.75秒", evidence) == []
    assert ungrounded_numbers("差值3.75秒", evidence) == ["3.75"]


def test_uncited_hindsight_does_not_authorize_a_hindsight_claim():
    state = {"trace_id": "state", "tool": "get_race_state", "ok": True, "session_id": None,
             "driver": None, "as_of_lap": None, "facts": {"compound": "HARD"}, "units": {}, "semantics": {}}
    hindsight = {**state, "trace_id": "past", "facts": {"mode": "hindsight_review"}}
    answer = {"summary_zh": "這是賽後檢討。", "facts": [{"trace_id": "state", "field": "compound", "value": "HARD", "unit": "not_applicable"}]}
    assert any(p["code"] == "hindsight_mode_mismatch" for p in validate_answer(answer, [state, hindsight]))


def test_field_monte_carlo_evidence_and_template():
    service = PitWallService()
    result = service.call_tool("run_field_monte_carlo", {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20,
                                                       "samples": 200, "candidates": 2, "random_events": False})
    assert result["ok"], result["error"]
    e = normalize(result)
    assert e["facts"]["mean_race_time_from_cutoff_s"] > 0
    assert e["facts"]["mode"] == "decision_time"
    answer = template_answer([e])
    assert answer and not validate_answer(answer, [e])


def test_concurrent_residual_requests_match_serial_draws():
    bank = ResidualBank(ROOT)
    sessions = ["2024_bahrain_R", "2024_italy_R"]

    def draw(session):
        return bank.draw(40, 55, 2, np.random.default_rng(42), exclude_session=session)

    serial = [draw(s) for s in sessions]
    with ThreadPoolExecutor(max_workers=2) as pool:
        parallel = list(pool.map(draw, sessions))
    for expected, actual in zip(serial, parallel):
        np.testing.assert_array_equal(expected[0], actual[0])
        np.testing.assert_array_equal(expected[1], actual[1])
        assert expected[2] == actual[2]


def test_concurrent_field_search_matches_serial():
    service = PitWallService()
    cases = [{"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20},
             {"session_id": "2025_italy_R", "driver": "LEC", "as_of_lap": 20}]
    with ThreadPoolExecutor(max_workers=2) as pool:
        parallel = list(pool.map(lambda c: service.field.optimize_time(**c), cases))
    for case, actual in zip(cases, parallel):
        expected = service.field.optimize_time(**case)
        assert actual["recommended"] == expected["recommended"]
        assert actual["top_plans"] == expected["top_plans"]
