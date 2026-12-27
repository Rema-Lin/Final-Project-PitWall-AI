"""The assistant can use the tested short-term answer, says how sure it is, and never shows programme codes."""
import json
import re

import pytest

from agents.context import ScreenContext
from agents.evidence import normalize, template_answer, ungrounded_numbers, validate_answer, wrong_second_gap
from agents.mcp_client import DirectToolClient
from agents.plain_words import TRADITIONAL, plain_words
from agents.runtime import ROLE_TOOLS, AgentRuntime, _Run
from data_pipeline import reliability as rel
from tests.test_agent_runtime import ACCEPT, ScriptedLLM, call, run

SURE = {"session_id": "2025_hungary_R", "driver": "PIA", "as_of_lap": 44}
WET = {"session_id": "2025_greatbritain_R", "driver": "NOR", "as_of_lap": 20}
ASK = "現在進站會排第幾？"


@pytest.fixture(scope="module")
def tools():
    return DirectToolClient()


def view(tools, context):
    return normalize(tools.call_tool("short_term_outlook", context))


def ask(tools, question, *steps, context=SURE, **screen):
    return run(tools, list(steps), question, ScreenContext(**context, **screen), arch="C4", dispatch=True)


def test_only_the_strategy_role_has_the_tool():
    assert [role for role, names in ROLE_TOOLS.items() if "short_term_outlook" in names] == ["Single Agent", "Strategy"]


def test_evidence_repeats_the_tool_and_its_tested_accuracy(tools):
    facts, data = view(tools, SURE)["facts"], tools.call_tool("short_term_outlook", SURE)["data"]
    assert all(facts["rejoin"][k] == data["rejoin"][k] for k in ("position", "low", "high", "position_now", "traffic_probability"))
    seen = json.loads(rel.REPORT.with_name(rel.SEASONS).read_text(encoding="utf-8"))["sureness"]["2025_2026"]["高"]
    assert facts["confidence"] == {"level": "高", **{k: seen[k] for k in ("stops", "exact", "within_one")}}
    assert facts["rival_stops"]["rear_car_now"]["driver"] == "NOR"


def test_the_car_ahead_now_and_the_car_ahead_after_the_stop_have_different_names(tools):
    """2022 Hungary, VER lap 15: HAM is ahead now, OCO after the stop. The reviewer refused a correct answer over it."""
    facts = view(tools, {"session_id": "2022_hungary_R", "driver": "VER", "as_of_lap": 15})["facts"]
    assert facts["undercut"]["front_car_now"] == facts["rival_stops"]["front_car_now"]["driver"] == "HAM"
    assert facts["rejoin"]["after_stop_car_ahead"] == "OCO" and "car_ahead" not in facts["rejoin"]


def test_a_review_cut_short_is_asked_for_once_more(tools):
    said = json.dumps({"summary_zh": "現在進站大約排第 3 名。", "citations": ["E2.rejoin"]}, ensure_ascii=False)
    steps = [call("get_race_state", **SURE)], [call("short_term_outlook", **SURE)], said
    result, llm = ask(tools, ASK, *steps, '{"accept": false, "issues": [{"code": "unit_err', ACCEPT)
    assert result["status"] == "answered" and "一句話" in json.dumps(llm.calls[-1]["messages"], ensure_ascii=False)
    result, _ = ask(tools, ASK, *steps, "看起來沒問題", "還是沒問題")
    assert result["status"] == "blocked" and result["error"]["code"] == "review_unavailable", "never published without a usable review"


def test_a_share_in_chinese_numerals_cannot_skip_the_number_check(tools):
    outlook = view(tools, SURE)
    answer = template_answer([outlook])
    assert validate_answer({**answer, "summary_zh": "測試時這種情況約九成猜中。"}, [outlook])[0]["code"] == "ungrounded_number"
    assert validate_answer({**answer, "summary_zh": "已完成計算，換成硬胎。"}, [outlook]) == []


@pytest.mark.parametrize("low, high, level", [(3, 3, "高"), (3, 4, "中"), (3, 5, "中"), (3, 6, "低"), (2, 12, "低")])
def test_confidence_is_the_width_of_the_range(low, high, level):
    assert rel.confidence(low, high)["level"] == level


def test_no_confidence_without_the_report_or_on_a_track_without_its_own_pit_loss(tools, monkeypatch, tmp_path):
    assert rel.confidence(3, 3, assumed_pit_loss=True) is None
    assert "不評把握" in view(tools, {"session_id": "2026_madrid_R", "driver": "NOR", "as_of_lap": 20})["facts"]["confidence"]
    monkeypatch.setattr(rel, "REPORT", tmp_path / "missing.json")
    assert rel.confidence(3, 3) is None


def test_programme_answer_leads_with_the_position_and_passes_its_own_check(tools):
    outlook, plans = view(tools, SURE), normalize(tools.call_tool("compare_strategies", SURE))
    alone, both = template_answer([outlook]), template_answer([outlook, plans])
    assert alone["summary_zh"].startswith("現在進站，大約會排第 3 名") and "把握高" in alone["summary_zh"]
    assert both["summary_zh"].startswith(alone["summary_zh"]) and "單車模擬" in both["summary_zh"]
    assert validate_answer(alone, [outlook]) == [] and validate_answer(both, [outlook, plans]) == []


def test_a_wet_lap_gives_the_reason_and_no_position(tools):
    wet = view(tools, WET)
    answer = template_answer([wet])
    assert "confidence" not in wet["facts"] and "不能預測" in answer["summary_zh"] and not re.search(r"第 ?\d+ ?名|\d+%", answer["summary_zh"])
    assert validate_answer(answer, [wet]) == []


@pytest.mark.parametrize("question, added", [
    (ASK, True), ("現在該進站嗎？", True), ("這圈進站會不會卡在車後？", True), ("後車接下來會不會進站？", True), ("先進站能不能超過前車？", True),
    ("預測接下來 5 圈的單圈時間", False), ("什麼時候進站最好？", False), ("如果第 50 圈出安全車，現在該進站嗎？", False), ("賽後檢討：現在進站會排第幾？", False)])
def test_the_programme_adds_the_outlook_only_when_the_question_is_about_this_stop(tools, question, added):
    run_ = _Run(AgentRuntime(ScriptedLLM([]), tools, save_traces=False), question, ScreenContext(**SURE), "C4", None, None)
    run_.resolved = dict(SURE)
    run_.add_missing_outlook()
    run_.add_missing_outlook()
    assert [e["tool"] for e in run_.evidence] == ["short_term_outlook"] * added, "at most once"


def test_the_four_roles_answer_the_rejoin_question(tools):
    said = json.dumps({"summary_zh": "現在進站大約排第 3 名，把握高：測試時這種情況 84% 猜中。", "citations": ["E2.rejoin", "E2.confidence"]}, ensure_ascii=False)
    result, _ = ask(tools, ASK, [call("get_race_state", **SURE)], [call("short_term_outlook", **SURE)], said, ACCEPT)
    assert result["status"] == "answered" and not result["fallback"]["used"], result
    wrong = said.replace("第 3 名", "第 6 名")
    result, _ = ask(tools, ASK, [call("get_race_state", **SURE)], [call("short_term_outlook", **SURE)], wrong, wrong, ACCEPT)
    assert result["fallback"]["used"] and result["answer"]["summary_zh"].startswith("現在進站，大約會排第 3 名")
    assert [e["tool"] for e in result["evidence"]] == ["get_race_state", "short_term_outlook"], "no whole-race comparison is run for a rejoin question"


CODED = {
    "但模型排序狀態為 insufficient_evidence，最快與次快只差 0.73 秒": "但排序不確定，最快與次快只差 0.73 秒",
    "差距極小（ranking_status=insufficient_evidence），分不出快慢": "差距極小，分不出快慢",
    "需注意 field_complete=false，有 1 輛車被排除；ranking_status 為 uncertain，排序不確定。": "需注意有些車的資料不全，有 1 輛車被排除；排序不確定。",
    "尚未驗證（historical_improvement_verified = false）。": "尚未驗證。",
    "跑完第 20 圈換上 HARD 胎，或換 MEDIUM": "跑完第 20 圈換上硬胎，或換中性胎",
    "共 2 個 stint：Stint 1 用 SOFT 胎，在 lap 12 進站": "共 2 段：第 1 段用軟胎，在第 12 圈進站",
    "NOR 用 Monte Carlo 算出 P5–P95": "NOR 用 Monte Carlo 算出 P5–P95",
}


@pytest.mark.parametrize("said, shown", CODED.items())
def test_codes_become_plain_words_and_numbers_stay(said, shown):
    assert plain_words(said) == shown and plain_words(shown) == shown
    assert re.findall(r"\d+(?:\.\d+)?", said) == re.findall(r"\d+(?:\.\d+)?", shown)


def test_the_checked_answer_is_the_one_shown(tools):
    said = json.dumps({"summary_zh": "最快是跑完第 44 圈換 SOFT 胎，但 ranking_status 為 insufficient_evidence。", "citations": ["E2.stops", "E2.ranking_status"]}, ensure_ascii=False)
    result, _ = ask(tools, "比較幾種換胎辦法", [call("get_race_state", **SURE)], [call("compare_strategies", **SURE)], said, ACCEPT)
    assert result["answer"]["summary_zh"] == "最快是跑完第 44 圈換軟胎，但排序不確定。"


def test_every_evidence_field_has_a_plain_name_or_never_reaches_the_text(tools):
    fields = {f for name in ("compare_strategies", "optimize_race_time", "get_race_state") for f in normalize(tools.call_tool(name, SURE))["facts"] if "_" in f}
    left = {f for f in fields if plain_words(f"欄位（{f}）") != "欄位" and re.search(r"[a-z]_[a-z]", plain_words(f"欄位（{f}）"))}
    assert left == set()


def test_simplified_characters_become_traditional_before_the_check():
    said = "赛后检讨：使用对手后来实际的进站资料，最快策略是第 32 圈进站换硬胎，并非当时可做的决策。标准误差，准确，干地，恢复，重复，对于，这里。"
    assert plain_words(said) == "賽後檢討：使用對手後來實際的進站資料，最快策略是第 32 圈進站換硬胎，並非當時可做的決策。標準誤差，準確，乾地，恢復，重複，對於，這裡。"


def test_correct_traditional_text_is_left_alone():
    texts = [row["answer"] or row["message"] or "" for path in (rel.REPORT.parents[1] / "agent_eval").glob("formal-*.json")
             for row in json.loads(path.read_text(encoding="utf-8"))["rows"]]
    texts += [path.read_text(encoding="utf-8") for path in (rel.REPORT.parents[2] / "docs").glob("*.md")]
    changed = {(c, d) for text in texts for c, d in zip(text, text.translate(TRADITIONAL)) if c != d}
    assert len(texts) > 100 and not changed


@pytest.mark.parametrize("text, wrong", [("約 3,617 秒到 3,913 秒", []), ("3617 秒", []), ("約 3,618 秒", ["3618"]), ("模擬 1,000 次", []), ("第 30、31 圈", ["30", "31"])])
def test_a_number_with_a_thousands_comma_is_one_number(text, wrong):
    assert ungrounded_numbers(text, [{"facts": {"p5": 3617.23, "p95": 3912.62, "samples": 1000}}]) == wrong


@pytest.mark.parametrize("text, ok", [
    ("比次佳方案快約 7.7 秒", False), ("最快的方案比次快方案快 7.68 秒", False), ("比次佳方案快 0.7 秒", True), ("比只看單車最快的方案快 7.7 秒", True),
    ("和第 2 名的方案差 0.73 秒，比不考慮其他車的方案快 7.682 秒", True)])
def test_the_gap_to_the_second_plan_is_not_the_gap_to_the_plan_that_ignores_other_cars(text, ok):
    assert (wrong_second_gap(text, [{"facts": {"base_second_best_gap_s": 0.725, "saving_vs_time_best_s": 7.682}}]) is None) == ok
    assert wrong_second_gap(text, [{"facts": {"base_second_best_gap_s": 7.682, "saving_vs_time_best_s": 7.682}}, {"facts": {}}]) is None
