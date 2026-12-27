"""The assistant with real tools and a scripted model: what the program reads, checks and refuses by itself."""
import json
from pathlib import Path
import re

import pytest

from agents import assistant_text as say
from agents.assistant import LIMITS, Assistant
from agents.assistant_parse import classify, from_llm
from agents.claims import read
from agents.commentary import Checker, check_sentence, pick, places_in_digits, prompt_text, tokens
from agents.context import ScreenContext
from agents.llm import LLMError, LLMReply
from agents.mcp_client import DirectToolClient
from data_pipeline.race_story import _race, balance, balance_text, race_story
from data_pipeline.store import RaceStore

SCREEN = ScreenContext("2025_bahrain_R", "NOR", 20, context_version="v1")


class ScriptedModel:
    """Each step is a tool call (name, input), a text (streamed in pieces when asked) or an exception."""

    def __init__(self, *steps):
        self.steps, self.calls = list(steps), []

    def describe(self):
        return {"provider": "scripted_test_double"}

    def chat(self, system, messages, tools=None, timeout_s=None, max_tokens=None, *, tool_choice=None, on_text=None):
        self.calls.append({"system": system, "content": messages[-1]["content"], "tools": [t["name"] for t in tools or []]})
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, str):
            for i in range(0, len(step), 7):
                on_text(step[i:i + 7])
            return LLMReply(step, [], {"output_tokens": 9}, "end_turn", "scripted", .01)
        return LLMReply("", [{"id": "t1", "name": step[0], "input": step[1]}], {"output_tokens": 9}, "tool_use", "scripted", .01)


@pytest.fixture(scope="module")
def tools():
    return DirectToolClient()


@pytest.fixture(scope="module")
def store():
    return RaceStore()


EVERYTHING_ON = {"parse": {"history": True, "scenario": True, "other": True}, "commentary": "on_request", "parse_timeout_s": 5, "commentary_timeout_s": 5}  # whatever configs/assistant.json has switched off


def ask(tools, question, *steps, screen=SCREEN, model=True, **options):
    assistant = Assistant(tools, ScriptedModel(*steps) if model else None, save_traces=False, settings=EVERYTHING_ON)
    return assistant.run(question, screen, **options), assistant.llm


# ---------------------------------------------------------------- reading the question by rules
@pytest.mark.parametrize("question, kind, fields", [
    ("現在應不應該進站？", "now", {}), ("現在該換什麼胎？", "plan", {}), ("那現在該換甚麼胎", "plan", {}), ("現在用什麼胎？", "status", {}), ("為什麼這次進站後掉了 4 名？", "explain", {}),
    ("2025 哪幾場先進站最常超車成功？", "history", {"subject": "undercuts", "measure": "success_rate", "seasons": [2025], "group_by": "race"}),
    ("VER 在安全車時通常會進站嗎？", "history", {"subject": "safety_car_choices", "measure": "pit_share", "drivers": ["VER"], "flags": ["SC"]}),
    ("2025 誰的平均名次最好", "history", {"subject": "race_results", "measure": "average_finish", "seasons": [2025], "group_by": "driver", "order": "asc"}),
    ("冠軍起跑用什麼胎最多", "history", {"subject": "stints", "measure": "count", "group_by": "compound", "nth": 1, "finish_within": 1}),
    ("如果第 45 圈出安全車，換硬胎會怎樣？", "scenario", {"scenario": {"kind": "SC", "start_lap": 45, "end_lap": None}, "stops": [{"lap": 45, "compound": "HARD"}]}),
    ("如果再過五圈進站換中性胎", "scenario", {"scenario": None, "stops": [{"lap": 25, "compound": "MEDIUM"}]}),
    ("如果第 45 圈出安全車，第 46 圈換硬胎呢", "scenario", {"scenario": {"kind": "SC", "start_lap": 45, "end_lap": None}, "stops": [{"lap": 46, "compound": "HARD"}]}),
    ("如果第 45 圈出安全車持續 6 圈，換軟胎呢", "scenario", {"scenario": {"kind": "SC", "start_lap": 45, "end_lap": 50}, "stops": [{"lap": 45, "compound": "SOFT"}]}),
    ("2025 誰平均前進最多名", "history", {"subject": "race_results", "measure": "average_gained", "seasons": [2025], "group_by": "driver"}), ("小紅牛那台 第幾圈進站的 進完掉幾名", "explain", {}), ("第十位起跑還能贏喔 怎麼辦到的", "explain", {}),
    ("進站會掉幾名", "now", {}), ("現在進站會掉幾名", "now", {}), ("下一圈進站會排第幾", "now", {}), ("他為啥突然退賽了", "explain", {}),
    ("第 40 圈換紅胎、第 55 圈再換紅胎可行嗎", "scenario", {"scenario": None, "stops": [{"lap": 40, "compound": "SOFT"}, {"lap": 55, "compound": "SOFT"}]}),
    ("假如第 40 到 43 圈出安全車，不進站會怎樣", "scenario", {"scenario": {"kind": "SC", "start_lap": 40, "end_lap": 43}, "stops": []}),
])
def test_plain_questions_need_no_model(question, kind, fields):
    parsed = classify(question, 20)
    assert (parsed.kind, parsed.sure, parsed.fields) == (kind, True, fields)


@pytest.mark.parametrize("written, flag", [("Safety Car", "SC"), ("safety car", "SC"), ("SafetyCar", "SC"), ("Virtual Safety Car", "VSC"), ("安全車", "SC"), ("虛擬安全車", "VSC")])
def test_the_english_name_the_page_uses_is_the_safety_car(written, flag):
    parsed = classify(f"如果第 45 圈出 {written}，換硬胎會怎樣？", 20)
    assert (parsed.kind, parsed.sure, parsed.fields["scenario"], parsed.fields["stops"]) == \
        ("scenario", True, {"kind": flag, "start_lap": 45, "end_lap": None}, [{"lap": 45, "compound": "HARD"}])
    suggested = classify(f"如果第 45 圈出 {written} 怎麼辦？", 20)  # the example button of the page
    assert suggested.sure and suggested.fields["scenario"]["kind"] == flag
    both = classify(f"如果第 45 圈出 {written}，第 46 圈換硬胎會怎樣？", 20)
    assert both.fields["scenario"]["kind"] == flag and both.fields["stops"] == [{"lap": 46, "compound": "HARD"}]


@pytest.mark.parametrize("question", ["維斯塔潘碰到安全車的時候愛不愛進來換胎？", "雨天比賽裡誰的平均名次最好，不要算退賽", "2025 前 20 圈進站通常掉幾名", "前 10 圈就進站的車通常會掉幾名", "現在安全車出來該進站嗎？", "為什麼大家在這站總是換硬胎？"])
def test_rules_do_not_pretend_to_understand(question):
    assert classify(question, 20).sure is False


# ---------------------------------------------------------------- the program checks what the model filled in
def test_words_the_program_can_read_overrule_the_model():
    stop = from_llm("what_if", {"event": "SC", "start_lap": 44, "end_lap": 47, "stops": [{"lap": 44, "tyre": "HARD"}]}, "假設第44圈出安全車、跑個4圈，他進來換紅胎", "HAM")
    assert stop.fields["stops"] == [{"lap": 44, "compound": "SOFT"}]
    query = from_llm("history", {"subject": "race_results", "measure": "podiums", "drivers": ["HAM"], "seasons": [2023], "flags": ["SC", "VSC"]}, "老漢去年在法拉利上過幾次頒獎台", None)
    assert query.fields == {"subject": "race_results", "measure": "podiums", "seasons": [2025], "drivers": ["HAM"], "teams": ["Ferrari"]}


def test_is_x_the_most_asks_for_everybody_and_says_where_x_stands(tools):
    parsed = from_llm("history", {"subject": "undercuts", "measure": "count", "teams": ["Red Bull"]}, "紅牛進站是不是最常做undercut的?", None)
    assert parsed.fields == {"subject": "undercuts", "measure": "count", "group_by": "team", "about": "Red Bull"}
    assert from_llm("history", {"subject": "undercuts", "measure": "count", "group_by": "team"}, "紅牛進站是不是最常做undercut的?", None).fields == parsed.fields
    result, _ = ask(tools, "最常進站的是不是法拉利", model=False)
    assert "最多的是" in result["answer"]["summary_zh"] and "Ferrari 排第" in result["answer"]["summary_zh"]
    assert classify("法拉利進站幾次", 20).fields.get("about") is None


def test_that_car_in_this_race_is_not_a_question_about_all_races():
    raw = {"subject": "pit_stops", "measure": "average_places_lost", "teams": ["Racing Bulls"]}
    assert from_llm("history", raw, "小紅牛那台進來掉多少", "TSU").kind == "explain"
    assert from_llm("history", raw, "小紅牛平均進來掉多少", "TSU").kind == "history"


@pytest.mark.parametrize("name, raw, question", [
    ("explain", {"driver": "NOR"}, "要是前面的 Max 突然爆缸退賽，他能撿到第二嗎"), ("history", {"subject": "race_results", "measure": "wins", "drivers": ["舒邁克大哥"]}, "舒邁克大哥贏幾場"),
    ("history", {"subject": "race_results", "measure": "wins", "seasons": [2019]}, "2019 年誰贏最多"), ("what_if", {"event": "none", "stops": [{"lap": 30, "tyre": "SOFT"}, {"lap": 40, "tyre": "SOFT"}, {"lap": 50, "tyre": "SOFT"}]}, "30、40、50 圈都換"),
])
def test_what_the_data_cannot_answer_is_refused_even_if_the_model_tries(name, raw, question):
    assert from_llm(name, raw, question, "NOR").kind == "cannot"


# ---------------------------------------------------------------- answers without a model
@pytest.mark.parametrize("question, kind, expected", [
    ("現在應不應該進站？", "now", "現在進站"), ("現在該換什麼胎？", "plan", "圈換"), ("現在用什麼胎？", "status", "跑完第 20 圈"), ("2026 誰的勝場最多", "history", "ANT"),
    ("如果第 30 圈出安全車，換硬胎會怎樣？", "scenario", "第 30–33 圈安全車"), ("為什麼這次進站後掉名次？", "explain", "第 10 圈進站"),
])
def test_it_works_without_a_model(tools, question, kind, expected):
    result, _ = ask(tools, question, model=False)
    assert result["status"] == "answered" and result["answer"]["kind"] == kind and expected in result["answer"]["summary_zh"]
    assert result["budget"]["used"]["model_calls"] == 0 and result["timing"]["model_s"] == 0
    assert all(set(ref) >= {"tool", "field", "value", "trace_id"} for ref in result["answer"]["evidence_refs"])


def test_whole_race_answers_carry_the_blind_test_label(tools):
    for question in ("現在該換什麼胎？", "如果第 30 圈出安全車怎麼辦？"):
        result, _ = ask(tools, question, model=False)
        assert any("盲測沒有勝過猜名次不變" in line for line in result["answer"]["lines"])


def test_a_scenario_before_the_screen_lap_starts_from_that_lap_and_says_so(tools):
    result, _ = ask(tools, "如果第 15 圈出安全車，第 15 圈換硬胎呢", model=False)
    assert result["context"]["as_of_lap"] == 14 and any("第 14 圈跑完時算起" in c for c in result["answer"]["conditions"])
    late, _ = ask(tools, "如果第 90 圈出安全車", model=False)
    assert late["status"] == "clarification" and "57 圈" in late["message"]


def test_the_lap_of_a_stop_is_left_before_simulating(tools):
    """People look at the lap where the stop happened; the car is in the pits there, so the answer starts one lap earlier or later."""
    replace, _ = ask(tools, "假如第 41 圈換軟胎", model=False, screen=ScreenContext("2023_hungary_R", "PIA", 18))
    assert replace["status"] == "answered" and replace["context"]["as_of_lap"] == 17 and any("第 18 圈當年正在進站" in c for c in replace["answer"]["conditions"])
    later, _ = ask(tools, "如果紅旗在第40圈", model=False, screen=ScreenContext("2024_japan_R", "SAI", 36))
    assert later["status"] == "answered" and later["context"]["as_of_lap"] == 37  # the real stop stays, only lap 40 changes
    plan, _ = ask(tools, "現在該換什麼胎", model=False, screen=ScreenContext("2023_hungary_R", "PIA", 18))
    assert plan["status"] == "answered" and plan["context"]["as_of_lap"] == 17


def test_a_tyre_without_a_lap_means_the_stop_on_screen_or_now(tools):
    step = ("what_if", {"event": "none", "stops": [{"lap": 46, "tyre": "HARD"}]})
    result, _ = ask(tools, "假如換白胎不是黃胎咧", step, screen=ScreenContext("2024_hungary_R", "NOR", 45))
    assert result["parsed"]["fields"]["stops"] == [{"lap": 45, "compound": "HARD"}] and any("當年進站的第 45 圈" in c for c in result["answer"]["conditions"])
    result, _ = ask(tools, "假如換白胎咧", step, screen=ScreenContext("2024_hungary_R", "NOR", 30))
    assert result["parsed"]["fields"]["stops"] == [{"lap": 30, "compound": "HARD"}] and any("先當作現在" in c for c in result["answer"]["conditions"])
    result, _ = ask(tools, "那換白胎咧", step, screen=ScreenContext("2024_hungary_R", "NOR", 30), previous="如果第 46 圈換軟胎呢")
    assert result["parsed"]["fields"]["stops"] == [{"lap": 46, "compound": "HARD"}]


@pytest.mark.parametrize("question, lap", [("他現在換白胎一路跑到底行不行", 20), ("下一圈換白胎一路跑到底行不行", 21), ("晚一點換白胎一路跑到底行不行", 27)])
def test_now_is_the_lap_on_screen_whatever_the_model_fills_in(tools, question, lap):
    result, _ = ask(tools, question, ("what_if", {"event": "none", "stops": [{"lap": 27, "tyre": "HARD"}]}))
    assert result["parsed"]["fields"]["stops"] == [{"lap": lap, "compound": "HARD"}]


def test_a_lap_without_an_event_is_the_stop(tools):
    result, _ = ask(tools, "晚五圈再進呢", ("what_if", {"event": "none", "start_lap": 23}), screen=ScreenContext("2023_hungary_R", "PIA", 18))
    assert result["parsed"]["fields"] == {"scenario": None, "stops": [{"lap": 23, "compound": None}]} and any("各種都試" in c for c in result["answer"]["conditions"])


def test_a_tyre_with_if_is_a_plan_even_when_the_model_reads_it_as_the_past(tools):
    result, _ = ask(tools, "假如換白胎不是黃胎咧", ("explain", {"driver": "NOR"}), screen=ScreenContext("2024_hungary_R", "NOR", 45))
    assert result["parsed"]["fields"]["stops"] == [{"lap": 45, "compound": "HARD"}] and result["answer"]["kind"] == "scenario"


def test_a_retirement_is_told_when_the_laps_end_with_it(tools):
    result, _ = ask(tools, "漢米爾頓最後一圈怎麼被超的", model=False, screen=ScreenContext("2022_abudhabi_R", "HAM", 58))
    assert "沒有完賽" in result["answer"]["summary_zh"]


def test_a_stop_under_a_safety_car_is_part_of_how_a_race_was_won(tools):
    result, _ = ask(tools, "NOR這場怎麼贏的 運氣?", model=False, screen=ScreenContext("2024_miami_R", "NOR", 30))
    assert "進 5 名" in result["answer"]["summary_zh"] and "第 29 圈在安全車期間進站，名次不變。" in result["answer"]["summary_zh"]


def test_after_that_starts_at_the_lap_on_screen(tools):
    result, _ = ask(tools, "羅素爆胎那次之後發生什麼事", model=False, screen=ScreenContext("2023_lasvegas_R", "RUS", 28))
    assert "第 27–50 圈" in result["answer"]["conditions"] and "資料沒有失誤或故障的原因" in result["answer"]["summary_zh"] and "第 27 圈排第" in result["answer"]["summary_zh"]


def test_what_if_answers_say_where_the_car_is_now(tools):
    result, _ = ask(tools, "如果第 30 圈出安全車怎麼辦？", model=False)
    assert any(re.fullmatch(r"第 20 圈結束時排第 \d+", c) for c in result["answer"]["conditions"])


def test_the_final_place_is_added_when_it_is_asked(tools):
    result, _ = ask(tools, "塞恩斯不是被罰五秒嗎 掉到第幾", model=False, screen=ScreenContext("2023_australia_R", "SAI", 58))
    assert "加罰 5 秒" in result["answer"]["summary_zh"] and "官方名次第 12" in result["answer"]["summary_zh"]


def test_a_plan_the_model_never_learned_is_declined_with_the_reason(tools):
    result, _ = ask(tools, "如果現在換硬胎呢", model=False)
    assert "只學過 30 圈以內" in result["answer"]["summary_zh"]


@pytest.mark.parametrize("question, words", [("軟胎撐 20 圈再換硬胎可以嗎", "要在第幾圈進站")])
def test_missing_details_are_asked_for_not_guessed(tools, question, words):
    result, _ = ask(tools, question, model=False)
    assert result["status"] == "clarification" and words in result["message"]


@pytest.mark.parametrize("gap, winners, complete, words", [(.4, [True], True, "差不到 1 秒"), (18.5, [True, False], True, "最快的辦法就會換"), (18.5, [True], False, "有車缺資料")])
def test_the_reason_for_not_naming_a_fastest_plan_is_the_real_one(gap, winners, complete, words):
    from agents.assistant_text import plans
    stops = [[{"lap": 25, "compound": "HARD"}], [{"lap": 30, "compound": "SOFT"}]]
    data = {"ranking_status": "uncertain", "field_complete": complete, "sensitivity": [{"same_winner": w} for w in winners],
            "top_plans": [{"stops": stops[0], "delta_s": 0, "position": 1}, {"stops": stops[1], "delta_s": gap, "position": 6}]}
    text = plans(data)["summary_zh"]
    assert words in text and "目前最快的是第 25 圈換硬胎" in text


def test_the_scenario_set_on_screen_is_used(tools):
    screen = ScreenContext("2025_bahrain_R", "NOR", 20, scenario={"kind": "SC", "start_lap": 30, "end_lap": 33})
    result, _ = ask(tools, "現在該進站?", screen=screen, model=False)
    assert "第 30–33 圈安全車" in result["answer"]["summary_zh"]


# ---------------------------------------------------------------- with a model
def test_the_model_only_fills_fields_and_the_tool_gives_the_number(tools):
    result, model = ask(tools, "維斯塔潘碰到安全車的時候愛不愛進來換胎？", ("history", {"subject": "safety_car_choices", "measure": "pit_share", "drivers": ["VER"], "flags": ["SC"]}))
    assert result["parsed"]["by"] == "llm" and result["budget"]["used"]["model_calls"] == 1 and "37%" in result["answer"]["summary_zh"]
    assert "query_history" not in model.calls[0]["tools"]  # it fills a form; it cannot run a tool


def test_model_failure_never_blocks_the_program_answer(tools):
    result, _ = ask(tools, "要是待會第 30 圈有人撞車出安全車三圈，我改上硬胎好嗎？", LLMError("llm_timeout", "逾時"))
    assert result["status"] == "answered" and result["parsed"]["by"] == "rules" and any("AI 沒有連上" in line for line in result["answer"]["lines"])
    result, _ = ask(tools, "為什麼這次進站後掉名次？", LLMError("llm_timeout", "逾時"), commentary=True)
    assert result["status"] == "answered" and "第 10 圈進站" in result["answer"]["summary_zh"] and result["answer"]["commentary"] == []


def test_a_follow_up_sends_the_previous_question(tools):
    result, model = ask(tools, "那 2024 年呢？", ("history", {"subject": "race_results", "measure": "wins", "group_by": "driver", "seasons": [2024]}), previous="2025 誰的勝場最多")
    assert "2025 誰的勝場最多" in model.calls[0]["content"] and "VER" in result["answer"]["summary_zh"]
    result, model = ask(tools, "那現在該換甚麼胎", previous="現在該進站?")  # complete by itself: the screen gives the rest
    assert model.calls == [] and result["answer"]["kind"] == "plan"


def test_commentary_is_streamed_only_after_each_sentence_passes(tools):
    good, bad = "NOR 第 10 圈進站前第 3，出站後第 14，掉 11 名。[e3]", "第 10 圈進站是車隊判斷失誤。[e3]"
    events = []
    result, model = ask(tools, "為什麼這次進站後掉名次？", f"{good}\n{bad}", commentary=True, emit=events.append)
    assert [s["text"] for s in result["answer"]["commentary"]] == [good.split("[")[0]] == [e["sentence"]["text"] for e in events if e["event"] == "sentence"]
    assert "失誤" in result["validation"]["dropped"][0]["text"] and "講評" in model.calls[0]["system"]
    assert result["budget"]["used"]["model_calls"] == 1 <= LIMITS["model_calls"]


def test_a_failed_opening_sentence_is_rewritten_once_and_then_given_up(tools):
    bad, good = "他掉了 5 名。[e3]", "NOR 第 10 圈進站，掉 11 名。[e3]"
    result, model = ask(tools, "為什麼這次進站後掉名次？", bad, good, commentary=True)
    assert [s["text"] for s in result["answer"]["commentary"]] == ["NOR 第 10 圈進站，掉 11 名。"] and "被退回" in model.calls[1]["content"]
    result, model = ask(tools, "為什麼這次進站後掉名次？", bad, bad, commentary=True)
    assert result["answer"]["commentary"] == [] and len(model.calls) == LIMITS["model_calls"] and any("沒有通過核對" in line for line in result["answer"]["lines"])


def test_a_commentary_is_never_written_unless_asked_for(tools):
    result, model = ask(tools, "為什麼這次進站後掉名次？")
    assert model.calls == [] and result["answer"]["commentary"] is None and result["answer"]["can_comment"] is True


@pytest.mark.parametrize("question", ["安全車出來的時候哪一隊最愛賭，就是不進站留在場上的那種", "安全車一出來平均要跑多久才會收回去啊", "比賽贏的人，起跑的時候最常裝哪種胎？"])
def test_a_history_question_that_is_only_half_read_is_not_answered(tools, question):
    off = {**EVERYTHING_ON, "parse": {"history": False, "scenario": False, "other": True}}
    guess = ("query_history", {"subject": "safety_car_choices", "measure": "pit_share"})
    for model in (None, ScriptedModel(guess)):
        result = Assistant(tools, model, save_traces=False, settings=off).run(question, SCREEN)
        assert result["status"] == "clarification" and "我沒看懂" in result["message"] and not result["answer"], result


@pytest.mark.parametrize("question", ["2025 哪幾場先進站最常超車成功？", "那 2024 年誰贏最多場？", "摩納哥歷年安全車出動幾次", "安全車通常都第幾圈出來", "新加坡是不是每年都有安全車"])
def test_a_history_question_that_is_fully_read_is_still_answered(tools, question):
    result, _ = ask(tools, question, model=False)
    assert result["status"] == "answered" and not any("沒看懂" in line for line in result["answer"]["lines"] or [])


@pytest.mark.parametrize("question", ["前 10 圈就進站的車通常會掉幾名", "今年DNF最多次的是不是他", "現在是不是越來越少進站了 平均一場停幾次", "那場安全車出動幾次", "2025 誰最常不進站"])
def test_words_that_change_the_question_are_not_skipped(question):
    parsed = classify(question, 20)
    assert not (parsed.kind == "history" and parsed.sure), parsed


@pytest.mark.parametrize("question", ["省胎的話能撐到終點嗎", "如果他開快一點會怎樣", "叫他全力推，追得到前車嗎", "現在進站好還是省胎撐下去", "如果第 30 圈換硬胎然後省胎跑到底", "省油模式能少停一次嗎", "慢慢開的話可以少進一次站嗎", "2025 誰最會省胎"])
def test_how_hard_to_drive_cannot_be_calculated_and_never_reaches_the_model(tools, question):
    model = ScriptedModel(("other", {"topic": "plan"}))
    result = Assistant(tools, model, save_traces=False).run(question, SCREEN)
    assert not result["answer"] and "算不了" in result["message"] and not model.calls, result


@pytest.mark.parametrize("question, kind", [("為什麼他後面開那麼慢", "explain"), ("慢車擋在前面，現在該進站嗎", "now"), ("如果不再進站會怎樣", "scenario")])  # the last one is what the refusal suggests
def test_other_questions_about_slow_cars_are_still_answered(tools, question, kind):
    result, _ = ask(tools, question, model=False)
    assert result["status"] == "answered" and result["parsed"]["kind"] == kind and result["parsed"]["sure"], result


def test_a_category_that_failed_the_evaluation_is_switched_off():
    root = Path(__file__).resolve().parents[1]
    settings = json.loads((root / "configs" / "assistant.json").read_text(encoding="utf-8"))
    gates = json.loads((root / "reports" / "assistant" / "eval_frozen.json").read_text(encoding="utf-8"))["summary"]["gates"]
    for kind, passed in gates.items():
        assert all(passed.values()) or settings["parse"][kind] is False, kind
    checked = json.loads((root / "reports" / "assistant" / "explain_factcheck.json").read_text(encoding="utf-8"))
    assert checked["ai"]["unsupported"] == 0 or settings["commentary"] == "off"


@pytest.mark.parametrize("session, lap, minutes", [("2026_italy_R", 3, 31), ("2026_mexicocity_R", 45, 39), ("2026_monaco_R", 68, 37), ("2026_netherlands_R", 2, 28)])
def test_the_2026_red_flag_wording_is_recognised(session, lap, minutes):
    from agents.commentary import pick
    from data_pipeline.race_control import race_control
    from data_pipeline.race_story import race_story
    from data_pipeline.store import RaceStore
    store = RaceStore()
    red = [p for p in race_control(store.root, session, store.laps(session))["periods"] if p["kind"] == "RED"]
    assert len(red) == 1 and round((red[0]["end_s"] - red[0]["start_s"]) / 60) == minutes, "it ends at the announced restart, not at TRACK CLEAR"
    driver = store.laps(session).sort_values("lap")["driver"].iloc[-1]
    story = race_story(store, session, driver)
    assert ("RED", lap) in [(f["kind"], f["lap"]) for f in story["flags"]]
    assert not any("沒有紅旗" in f["text"] for f in pick("紅旗之後怎麼了", story, lap + 5)["facts"])


def test_not_stopped_yet_means_no_stop_at_all_so_far(tools):
    from data_pipeline.race_story import race_story
    from data_pipeline.store import RaceStore
    store, seen = RaceStore(), 0
    for session in ("2025_qatar_R", "2026_miami_R", "2022_hungary_R", "2024_spain_R"):
        laps = store.laps(session)
        first = {d: next((int(b) for a, b, x, y in zip(g["lap"], g["lap"][1:], g["stint"], g["stint"][1:]) if x != y), 999) - 1 for d, g in laps.sort_values("lap").groupby("driver")}
        for driver in laps["driver"].unique():
            for e in race_story(store, session, driver)["events"]:
                if e["type"] == "stop" and "超前" in e["text"]:
                    said = re.search(r"其中 (\d+) 台當時還沒換胎", e["text"])
                    told = int(said[1]) if said else len(e["cars"]) if "還沒換胎" in e["text"] else 0
                    assert told == sum(first[c] > e["lap"] + 1 for c in e["cars"]), (session, driver, e["text"])
                    seen += told > 0
    assert seen > 10


@pytest.mark.parametrize("question, session, driver, lap, said, never", [
    ("第 9 到 13 圈怎麼一直掉", "2026_china_R", "COL", 20, "紀錄上第 9 到第 13 圈沒有掉名次，是進 4 名。", None),
    ("他怎麼有辦法跑到第二", "2026_china_R", "COL", 20, None, "不是第 2"), ("他最後怎麼跑到第二", "2026_china_R", "COL", 20, "紀錄上 COL 名次第 10，不是第 2。", None)])
def test_a_correction_says_which_laps_it_is_about(tools, question, session, driver, lap, said, never):
    from agents.commentary import pick
    from data_pipeline.race_story import race_story
    from data_pipeline.store import RaceStore
    texts = [f["text"] for f in pick(question, race_story(RaceStore(), session, driver), lap)["facts"] if f["type"] == "correction"]
    assert (said is None or said in texts) and not (never and any(never in t for t in texts)), texts


def test_a_switched_off_category_uses_the_rules(tools):
    settings = {"parse": {"history": False, "scenario": True, "other": True}, "commentary": "off", "parse_timeout_s": 5, "commentary_timeout_s": 5}
    assistant = Assistant(tools, ScriptedModel(("history", {"subject": "race_results", "measure": "wins"})), save_traces=False, settings=settings)
    assert assistant.run("維斯塔潘愛不愛贏", SCREEN)["status"] == "clarification"
    assert assistant.run("為什麼這次進站後掉名次？", SCREEN, commentary=True)["answer"]["can_comment"] is False


def test_a_user_can_switch_on_what_the_settings_file_has_off(tools):
    off = {**EVERYTHING_ON, "parse": {"history": False, "scenario": False, "other": True}, "commentary": "off"}
    def run(question, ai, *steps, **options):
        return Assistant(tools, ScriptedModel(*steps), save_traces=False, settings=off).run(question, SCREEN, ai=ai, **options)
    wins = ("history", {"subject": "race_results", "measure": "wins"})
    assert run("維斯塔潘愛不愛贏", None, wins)["status"] == run("維斯塔潘愛不愛贏", ["scenario"], wins)["status"] == "clarification"
    read = run("維斯塔潘愛不愛贏", ["history"], wins)
    assert read["status"] == "answered" and read["parsed"]["by"] == "llm" and any("AI 判讀" in line for line in read["answer"]["lines"])
    good, why = "NOR 第 10 圈進站前第 3，出站後第 14，掉 11 名。[e3]", "為什麼這次進站後掉名次？"
    assert run(why, ["commentary"], good, commentary=True)["answer"]["commentary"] and run(why, ["history"], good)["answer"]["can_comment"] is False
    everything = Assistant(tools, ScriptedModel(good), save_traces=False, settings=EVERYTHING_ON)
    assert everything.run(why, SCREEN, ai=[], commentary=True)["answer"]["can_comment"] is False, "and switch off what it has on"
    assert off["parse"]["history"] is False and off["commentary"] == "off", "other people's questions are not changed"


# ---------------------------------------------------------------- race events and the sentence check
def test_places_gained_and_lost_add_up_in_every_race_checked(store):
    for meta in store.list_races()[::16]:
        for driver in meta["drivers"][::5]:
            try:
                story = race_story(store, meta["session_id"], driver)
            except ValueError:
                continue
            total = balance(story, 1, story["last_lap"])
            assert total["change"] is None or sum(total["parts"].values()) == total["change"], (meta["session_id"], driver)


def test_events_name_the_pass_that_decided_the_race(store):
    picked = pick("為什麼他能贏？", race_story(store, "2024_saopaulo_R", "VER"), 69)
    assert any(f["type"] == "pass" and "超過 OCO" in f["text"] and "排第 1" in f["text"] for f in picked["facts"])


@pytest.mark.parametrize("question, expected", [("為什麼這次進站後掉了 4 名？", "紀錄上是掉 3 名，不是掉 4 名。"), ("他換完胎怎麼就把位置讓給別人了", None), ("為什麼第 46 圈才進站？", "紀錄上是第 45 圈進站，不是第 46 圈。"),
                                                ("為什麼這次換上硬胎？", "紀錄上換的是軟胎，不是硬胎。"), ("VER 為什麼能贏？", "紀錄上 VER 沒有贏，名次第 2。")])
def test_false_premises_are_corrected_from_the_record(store, question, expected):
    picked = pick(question, race_story(store, "2026_saopaulo_R", "VER"), 46)
    assert picked["corrections"] == ([expected] if expected else [])


@pytest.mark.parametrize("question, session, driver, lap, expected", [
    ("他那個 5 秒罰時是怎麼來的", "2025_bahrain_R", "NOR", 20, "加罰 5 秒，原因是偷跑"),
    ("怎麼從第二掉到第十", "2023_italy_R", "HAM", None, "第 27 圈進站"),
    ("他是不是引擎壞掉才退的", "2022_bahrain_R", "VER", 40, "資料沒有記錄原因"),
])
def test_the_main_line_answers_what_was_asked(store, question, session, driver, lap, expected):
    assert expected in pick(question, race_story(store, session, driver), lap)["main"]["text"]


@pytest.mark.parametrize("question, lap, expected", [("羅素怎麼跑到他前面了", 40, "第 16 圈 HAM 進站後，RUS 排到 HAM 前面。後來又換過 3 次，最後一次是第 52 圈 HAM 在賽道上超過 RUS。"), ("他怎麼超過羅素的", 60, "第 52 圈 HAM 在賽道上超過 RUS。"), ("為什麼羅素能超過他", 40, "第 16 圈 HAM 進站後，RUS 排到 HAM 前面。後來又換過 3 次，最後一次是第 52 圈 HAM 在賽道上超過 RUS。")])
def test_who_got_ahead_of_whom_and_when(store, question, lap, expected):
    ours, theirs = race_story(store, "2024_spain_R", "HAM"), race_story(store, "2024_spain_R", "RUS")
    assert pick(question, ours, lap, theirs)["main"]["text"] == expected


def test_the_comparison_also_says_who_ended_up_ahead(store):
    ours, theirs = race_story(store, "2025_hungary_R", "PIA"), race_story(store, "2025_hungary_R", "NOR")
    text = pick("諾里斯後面是怎麼贏過他的", ours, 60, theirs)["main"]["text"]
    assert text.endswith("第 45 圈 PIA 進站後，NOR 排到 PIA 前面。"), text
    for session in ("2024_spain_R", "2022_greatbritain_R", "2025_hungary_R"):  # the last sentence always agrees with the last lap both cars ran
        names = list(store.laps(session)["driver"].unique())[:8]
        for a, b in zip(names, names[1:]):
            mine, other = race_story(store, session, a), race_story(store, session, b)
            shared = [(x, y) for x, y in zip(mine["places"], other["places"]) if x and y]
            lead = next((f for f in pick(f"{b} 怎麼跑到他前面的", mine, 20, other)["facts"] if f["type"] == "lead"), None)
            if lead and "退賽" not in lead["text"]:
                front = re.findall(r"([A-Z]{3}) (?:排到|在賽道上超過)", lead["text"])[-1]
                assert front == (a if shared[-1][0] < shared[-1][1] else b), (session, a, b, lead["text"])


def test_crossing_the_line_first_on_the_way_into_the_pits_is_not_a_pass(store):
    leclerc, sainz = (race_story(store, "2022_greatbritain_R", d) for d in ("LEC", "SAI"))
    assert not any(e["type"] == "others" and e["lap"] == 39 for e in leclerc["events"]), "he led before the stop as well"
    assert "賽道上掉 1 名" in next(e["text"] for e in leclerc["events"] if e["type"] == "flag" and e["lap"] == 39)
    assert "超前" not in next(e["text"] for e in sainz["events"] if e["type"] == "stop" and e["lap"] == 39)
    assert [c["lap"] for c in leclerc["changes"] if c["car"] == "SAI" and c.get("line")] == [39, 40]


def test_a_rival_who_never_got_ahead_is_corrected(store):
    ours, theirs = race_story(store, "2026_singapore_R", "VER"), race_story(store, "2026_singapore_R", "LEC")
    picked = pick("他換完胎出來怎麼就把第一讓給勒克萊爾了", ours, 40, theirs)
    assert picked["corrections"] == ["紀錄上 LEC 沒有排到 VER 前面。"] and "第 32 圈進站" in picked["main"]["text"]


@pytest.mark.parametrize("question, expected", [("為什麼被罰", "紀錄上沒有 HAM 被罰的訊息。"), ("怎麼會從第 1 掉到第 20", "紀錄上沒有從第 1 變成第 20 這一段。")])
def test_things_that_never_happened_are_said_so(store, question, expected):
    assert expected in pick(question, race_story(store, "2024_spain_R", "HAM"), 40)["corrections"]


FACTS = [{"id": "e1", "type": "stop", "lap": 45, "to_lap": 46, "cars": ["HAD", "ANT", "PIA"], "text": "VER 第 45 圈進站，換下軟胎 28 圈，換上軟胎。進站前第 2，出站後第 5，掉 3 名。進站時被 HAD、ANT、PIA 超前，當時都還沒換胎。"},
         {"id": "e2", "type": "others", "lap": 51, "to_lap": 54, "cars": ["HAD", "ANT", "PIA"], "text": "第 51–54 圈，HAD、PIA、ANT 進站，VER 因此前進 3 名。"},
         {"id": "e3", "type": "pass", "lap": 38, "to_lap": 38, "cars": ["HAD"], "text": "第 38 圈在賽道上超過 HAD，這圈結束排第 2。當時 VER 用軟胎 20 圈、HAD 用軟胎 21 圈，前幾圈 HAD 平均每圈慢 0.4 秒。"}]


@pytest.mark.parametrize("line", ["VER 第 45 圈進站，從第 2 掉到第 5。[e1]", "這時 HAD、ANT、PIA 三台都還沒換胎。[e1]", "之後三台陸續進站，VER 因此前進 3 名。[e2]", "VER 第 38 圈在賽道上超過 HAD。[e3]",
                                  "第 45 圈進站掉 3 名，第 51–54 圈對手進站後前進 3 名。[e1]", "第 51–54 圈對手進站，VER 因此前進 3 名。[e2]", "VER 第 45 圈進站時被 HAD、ANT、PIA 超過。[e1]"])
def test_sentences_backed_by_events_pass(line):
    sentence, reason = check_sentence(line, FACTS, "VER", 71)
    assert sentence, reason


@pytest.mark.parametrize("line", ["VER 第 45 圈進站，掉到第 6。[e1]", "VER 第 44 圈進站。[e1]", "VER 第 45 圈進站，前進 3 名。[e1]", "VER 第 38 圈被 HAD 超過。[e3]", "VER 第 45 圈進站換上硬胎。[e1]", "LEC 也在第 51 圈進站。[e2]",
                                  "因為輪胎極度老化，VER 第 45 圈進站。[e1]", "車隊判斷失誤，VER 掉 3 名。[e1]", "VER 第 45 圈進站後掉 3 名。", "第 45 圈的進站窗口讓他掉 3 名。[e1]", "VER 第 45 圈進站，之後 LEC 前進 3 名。[e1]", "第 38 圈進站前第 2，出站後第 5。[e1]",
                                  "VER 第 45 圈進站掉 3 名，是因為 3 台車比他先出站。[e1]", "因為前面 3 台當時還沒換胎，VER 第 45 圈進站後掉 3 名。[e1]", "這時 HAD、ANT、PIA 三台還沒換胎，所以排到前面。[e1]", "VER 第 45 圈出站時前面有 HAD、ANT、PIA 三台。[e1]", "VER 第 45 圈進站時超過 HAD。[e1]", "VER 第 45 圈進站時在賽道上被 HAD 超過。[e1]", "VER 第 45 圈進站後，名稱掉了 3 名。[e1]", "安全車出來時 VER 第 45 圈進站。[e1]", "VER 每圈快 0.9 秒。[e3]"])
def test_sentences_that_add_something_are_dropped(line):
    assert check_sentence(line, FACTS, "VER", 71)[0] is None


RELATIONS = [
    {"id": "h1", "type": "pair", "lap": 1, "to_lap": 70, "cars": ["PIA"], "text": "兩台都有紀錄的 70 圈裡，PIA 有 50 圈排在 NOR 前面；官方名次 NOR 第 2、PIA 第 1。"},
    {"id": "h2", "type": "pair", "lap": 1, "to_lap": 70, "cars": ["PIA"], "text": "NOR 在第 17、45 圈進站；PIA 在第 18、47 圈進站。"},
    {"id": "b1", "type": "balance", "lap": 1, "to_lap": 70, "cars": [], "text": "NOR 第 1 圈排第 3，第 70 圈排第 2，進 1 名（自己進站掉 5 名、對手進站進 4 名、賽道上進 2 名）。"},
    {"id": "e1", "type": "stop", "lap": 45, "to_lap": 46, "cars": ["LEC", "HAM", "SAI"], "text": "NOR 第 45 圈進站，換下硬胎 28 圈，換上中性胎。之前 5 圈內有 2 台進站。進站前第 1，出站後第 4，掉 3 名。進站時被 LEC、HAM、SAI 超前，其中 2 台當時還沒換胎。之後 HAM、SAI 進站，又落到後面。"},
    {"id": "e2", "type": "others", "lap": 48, "to_lap": 52, "cars": ["HAM", "SAI"], "text": "第 48–51 圈，HAM、SAI 進站，NOR 因此前進 2 名，第 52 圈結束排第 2。"},
    {"id": "e3", "type": "others", "lap": 55, "to_lap": 56, "cars": ["LEC"], "text": "第 55 圈，LEC 進站，NOR 因此前進 1 名，第 56 圈結束排第 1。"},
    {"id": "e4", "type": "pass", "lap": 68, "to_lap": 68, "cars": ["PIA"], "text": "第 68 圈在賽道上被 PIA 超過，這圈結束排第 2。當時 NOR 用中性胎 23 圈、PIA 用硬胎 21 圈，前幾圈 PIA 平均每圈快 0.4 秒。"},
    {"id": "e5", "type": "flag", "lap": 30, "to_lap": 32, "cars": [], "text": "第 30–32 圈虛擬安全車。期間 6 台進站換胎，NOR 沒有進站。NOR 從第 3 變第 1（對手進站進 2 名）。"},
    {"id": "e6", "type": "official", "lap": 40, "to_lap": 40, "cars": ["LEC"], "text": "第 40 圈賽會記錄 NOR 和 LEC 有碰撞事件。"},
    {"id": "e7", "type": "finish", "lap": 70, "to_lap": 70, "cars": [], "text": "NOR 官方名次第 2。"}]


@pytest.mark.parametrize("line", [
    "PIA 有 50 圈排在 NOR 前面。[h1]", "官方名次 PIA 第 1、NOR 第 2。[h1]", "NOR 第 45 圈進站，換下硬胎，換上中性胎，掉 3 名。[e1]", "進站時被 LEC、HAM、SAI 三台超過，其中 2 台當時還沒換胎。[e1]", "NOR 從第 1 掉到第 4。[e1]",
    "第 48–51 圈 HAM 和 SAI 進站，NOR 前進 2 名回到第 2。[e2]", "第 55 圈 LEC 進站後，NOR 回到第 1。[e3]", "第 55 圈 LEC 進站，因此前進 1 名。[e3]", "第 68 圈 PIA 在賽道上超過 NOR。[e4]", "NOR 第 68 圈被 PIA 超過，掉到第 2。[e4]",
    "當時 PIA 用跑了 21 圈的硬胎，NOR 用跑了 23 圈的中性胎。[e4]", "第 30–32 圈虛擬安全車期間 6 台進站，NOR 沒有進站，從第 3 升到第 1。[e5]", "諾里斯最後輸給皮亞斯特里。[h1]", "他在第 68 圈被 PIA 超過。[e4]", "NOR 自己進站掉 5 名，對手進站進 4 名。[b1]", "NOR 在第 17、45 圈進站。[h2]", "NOR 第 70 圈以第 2 名完賽。[e7]", "PIA 沒有輸給 NOR。[h1]", "PIA 贏過 NOR。[h1]"])
def test_a_relation_that_is_in_the_event_passes(line):
    sentence, reason = check_sentence(line, RELATIONS, "NOR", 70)
    assert sentence, reason


@pytest.mark.parametrize("line", [
    "NOR 有 50 圈排在 PIA 前面。[h1]", "官方名次 NOR 第 1、PIA 第 2。[h1]", "NOR 在第 18、47 圈進站。[h2]", "PIA 第 45 圈進站。[h2]", "NOR 第 45 圈進站，換下中性胎，換上硬胎。[e1]", "進站時被 LEC、HAM、SAI 超過，當時都還沒換胎。[e1]", "這時 LEC 還沒換胎。[e1]",
    "NOR 第 45 圈進站時超過 LEC。[e1]", "NOR 從第 4 升到第 1。[e1]", "第 48 圈 HAM、SAI 進站。[e2]", "HAM 前進 2 名。[e2]", "第 50 圈 NOR 排第 2。[e2]", "第 68 圈 NOR 在賽道上超過 PIA。[e4]", "PIA 用中性胎，NOR 用硬胎。[e4]", "NOR 平均每圈快 0.4 秒。[e4]", "當時 PIA 的輪胎跑了 23 圈。[e4]",
    "第 30–32 圈安全車期間 NOR 沒有進站。[e5]", "虛擬安全車期間 NOR 有進站。[e5]", "NOR 撞上 LEC。[e6]", "NOR 賽道上進 5 名。[b1]", "NOR 前進 4 名。[b1]", "NOR 第 1 圈排第 2，第 70 圈排第 3。[b1]", "PIA 第 45 圈進站，換上中性胎。[e1]", "LEC 掉 3 名。[e1]", "NOR 沒有被超過。[e4]", "諾里斯超過皮亞斯特里。[e4]", "NOR 贏了 PIA。[h1]", "NOR 起跑排第 3。[b1]", "NOR 從第 3 出發，最後第 2。[b1]", "NOR 仍排第 2。[e4]", "NOR 沒有輸給 PIA。[h1]", "PIA 輸給 NOR。[h1]", "PIA 沒有排在 NOR 前面。[h1]", "NOR 贏過 PIA。[h1]"])
def test_a_relation_turned_around_is_dropped(line):
    assert check_sentence(line, RELATIONS, "NOR", 70)[0] is None


@pytest.mark.parametrize("line, kept", [("紀錄上是掉 3 名，不是掉 4 名。[c1]", True), ("NOR 掉 3 名，不是掉 4 名。[c1]", True), ("NOR 掉 4 名。[c1]", False), ("紀錄上沒有從第 5 變成第 12 這一段。[c2]", True), ("NOR 從第 5 變成第 12。[c2]", False), ("NOR 曾排第 12。[c2]", False),
                                        ("LEC 沒有排到 NOR 前面。[c3]", True), ("LEC 排到 NOR 前面。[c3]", False)])
def test_a_correction_cannot_be_read_the_other_way(line, kept):
    facts = [{"id": f"c{i}", "type": "correction", "lap": 1, "to_lap": 70, "cars": [], "text": text} for i, text in enumerate(("紀錄上是掉 3 名，不是掉 4 名。", "紀錄上沒有從第 5 變成第 12 這一段。", "紀錄上 LEC 沒有排到 NOR 前面。"), 1)]
    assert (check_sentence(line, facts, "NOR", 70)[0] is not None) == kept


@pytest.mark.parametrize("question, session, driver, lap, window", [("為什麼一開始掉那麼多名", "2023_saudiarabia_R", "SAI", 10, (1, 6)), ("最後幾圈發生什麼事", "2026_australia_R", "RUS", 50, (48, 58)), ("最後 5 圈怎麼了", "2026_australia_R", "RUS", 50, (53, 58))])
def test_words_for_the_start_and_the_end_pick_those_laps(store, question, session, driver, lap, window):
    picked = pick(question, race_story(store, session, driver), lap)
    assert (picked["from_lap"], picked["to_lap"]) == window


@pytest.mark.parametrize("question, session, driver, lap, expected", [("安全車之後他為什麼進步了", "2023_singapore_R", "HAM", 25, "沒有前進"), ("這次進站為什麼沒掉名次", "2023_bahrain_R", "VER", 15, "有掉名次"), ("紅旗之後怎麼變成第一", "2024_saopaulo_R", "OCO", 35, "已經是第 1"),
                                                                    ("下雨之後他是怎麼追上來的", "2024_canada_R", "VER", 30, "名次沒有變"), ("怎麼從後面一路衝上來", "2024_saudiarabia_R", "VER", 10, "名次沒有變")])
def test_a_gain_that_did_not_happen_is_corrected(store, question, session, driver, lap, expected):
    assert any(expected in c for c in pick(question, race_story(store, session, driver), lap)["corrections"])


@pytest.mark.parametrize("question, session, driver, lap", [("進完掉幾名", "2024_saopaulo_R", "TSU", 33), ("他怎麼追到前面的", "2024_saopaulo_R", "VER", 40), ("中間怎麼掉那麼多", "2024_italy_R", "LEC", 30)])
def test_a_plain_question_is_not_corrected(store, question, session, driver, lap):
    assert pick(question, race_story(store, session, driver), lap)["corrections"] == []


@pytest.mark.parametrize("question, session, driver, lap, expected", [
    ("紅旗之後他名次怎麼變的", "2024_belgium_R", "HAM", 20, "紀錄上這場沒有紅旗。"), ("下雨之後怎麼了", "2022_unitedstates_R", "TSU", 36, "紀錄上這場沒有下雨。"), ("安全車之後為什麼掉名次", "2023_italy_R", "HAM", 20, "紀錄上這場沒有安全車。"),
    ("紅旗之後他名次怎麼變的", "2024_miami_R", "NOR", 30, "紀錄上這場沒有紅旗，只有安全車和虛擬安全車。"), ("為什麼沒有安全車", "2023_italy_R", "HAM", 20, None), ("為什麼換雨胎", "2023_italy_R", "HAM", 20, None), ("下雨之後怎麼了", "2022_hungary_R", "VER", 45, None)])
def test_a_flag_or_rain_that_never_came_is_said_first(store, question, session, driver, lap, expected):
    found = [c for c in pick(question, race_story(store, session, driver), lap)["corrections"] if "這場沒有" in c]
    assert found == ([expected] if expected else [])


@pytest.mark.parametrize("question", ["第 5 到 12 圈怎麼了", "第 9 圈發生什麼事"])
def test_laps_after_the_car_was_out_are_said_so(store, question):
    story = race_story(store, "2022_australia_R", "SAI")
    picked = pick(question, story, 2)
    assert story["last_lap"] < 5 and picked["corrections"][0] == f"紀錄上 SAI 只跑到第 {story['last_lap']} 圈。" and picked["to_lap"] == story["last_lap"]


def test_a_flag_after_the_car_was_out_is_said_so(store):
    race, asked = None, {"RED": "紅旗", "SC": "安全車", "VSC": "虛擬安全車"}
    for meta in store.list_races():
        race = _race(store, meta["session_id"])
        for driver, end in race.last.items():
            late = next((p for p in race.periods if p["from"] > end and not any(q["kind"] == p["kind"] and q["from"] <= end for q in race.periods)), None)
            if late:
                corrections = pick(f"{asked[late['kind']]}之後他怎麼了", race_story(store, meta["session_id"], driver), end)["corrections"]
                assert f"紀錄上{asked[late['kind']]}在第 {late['from']} 圈才出現，{driver} 只跑到第 {end} 圈。" in corrections
                return
    pytest.fail("no such car in the data")


@pytest.mark.parametrize("question, session, driver, expected", [
    ("起跑後為什麼掉那麼多", "2022_saudiarabia_R", "HAM", ["紀錄上第 1 到第 6 圈名次沒有變；起跑到第 1 圈結束之間沒有資料。"]), ("起跑後為什麼掉那麼多", "2024_italy_R", "VER", ["紀錄上第 1 到第 6 圈名次沒有變；起跑到第 1 圈結束之間沒有資料。"]),
    ("為什麼起跑掉了 5 名", "2024_italy_R", "VER", ["紀錄上第 1 到第 6 圈名次沒有變；起跑到第 1 圈結束之間沒有資料。"]), ("起跑後發生什麼事", "2024_italy_R", "VER", [])])
def test_places_lost_at_the_start_itself_are_not_denied(store, question, session, driver, expected):
    assert pick(question, race_story(store, session, driver), 20)["corrections"] == expected


@pytest.mark.parametrize("lap", [20, 32])
def test_the_teammate_is_found_after_the_car_is_out(tools, lap):
    result, _ = ask(tools, "他怎麼輸給隊友的", model=False, screen=ScreenContext("2022_azerbaijan_R", "MAG", lap))
    assert "和 MSC 比" in result["answer"]["conditions"] and "MSC" in result["answer"]["summary_zh"]


@pytest.mark.parametrize("line, kept", [("第 52 圈超過 RUS，回到第 3 名完賽。", True), ("HAM 第 52 圈超過 RUS 後以第 3 名完賽。", True), ("第 52 圈超過 RUS，最後掉到第 3 名完賽。", False), ("第 52 圈超過 RUS，回到第 2 名完賽。", False), ("HAM 第 52 圈被 RUS 超過後以第 3 名完賽。", False)])
def test_the_result_may_be_added_to_the_pass_that_gave_it(store, line, kept):
    facts = pick("為什麼最後只拿第三", race_story(store, "2024_spain_R", "HAM"), 30)["facts"]
    cited, result = (next(f["id"] for f in facts if words in f["text"]) for words in ("在賽道上超過 RUS", "官方名次"))
    sentence, _ = check_sentence(f"{line}[{cited}]", facts, "HAM", 66)
    assert (sentence is not None) == kept and (not kept or sentence["events"] == [cited, result])


@pytest.mark.parametrize("line, kept", [("這場沒有紅旗。", True), ("這場沒有出現紅旗，HAM 名次不變。", True), ("這場有紅旗。", False), ("紅旗之後 HAM 名次不變。", False), ("這場沒有安全車。", False)])
def test_a_missing_flag_cannot_be_turned_into_one(store, line, kept):
    facts = pick("紅旗之後他名次怎麼變的", race_story(store, "2024_belgium_R", "HAM"), 20)["facts"]
    assert (check_sentence(f"{line}[c1][b1]", facts, "HAM", 44)[0] is not None) == kept


# ---------------------------------------------------------------- found with the second set of practice questions
def test_chinese_ordinals_are_numbers_and_never_stop_the_check():
    assert tokens("第六") == {("place", 6.0)} and tokens("從第十變第十六")  # this once raised and took the whole answer with it
    shown = []
    checker = Checker(FACTS, "VER", 71, publish=lambda s: shown.append(s["text"]))
    checker.feed("VER 第 45 圈進站，從第二掉到第五。[e1]\n")
    assert shown == ["VER 第 45 圈進站，從第二掉到第五。"]


@pytest.mark.parametrize("text, read_as", [("怎麼一出來變十六", "怎麼一出來變第16"), ("一下子從第三掉到十四", "一下子從第3掉到第14"), ("掉到十四去了", "掉到第14去了"), ("怎麼掉十名", "怎麼掉十名"), ("從一開始就掉", "從一開始就掉"), ("第 48 圈到 52 圈", "第 48 圈到 52 圈"), ("進 3 台", "進 3 台")])
def test_a_place_may_be_written_without_its_word(text, read_as):
    assert places_in_digits(text) == read_as


@pytest.mark.parametrize("question, session, driver, lap, window", [
    ("最後一台起跑耶 怎麼跑到第七的", "2025_netherlands_R", "BEA", 72, (1, 72)), ("怎麼突然從十二跳到第七", "2025_australia_R", "HUL", 47, (46, 47)), ("最後這幾圈是怎樣 一直被超", "2022_saopaulo_R", "PER", 68, (61, 71)), ("開場不是第二嗎 怎麼三圈就掉到十七", "2026_kualalumpur_R", "HAM", 4, (1, 6))])
def test_the_place_named_decides_which_laps_are_meant(store, question, session, driver, lap, window):
    picked = pick(question, race_story(store, session, driver), lap)
    assert (picked["from_lap"], picked["to_lap"]) == window


def test_a_penalty_served_in_the_pit_lane_is_an_event(store):
    picked = pick("是被罰了喔? 一下子從第三掉到十四", race_story(store, "2026_monaco_R", "RUS"), 73)
    assert "第 68 圈賽會判 RUS 通過維修道的處罰" in picked["main"]["text"] and "第 72 圈開進維修道，輪胎沒換" in picked["also"]["text"] and "掉 11 名" in picked["also"]["text"]
    cited = f"[{picked['also']['id']}]"
    assert check_sentence(f"RUS 第 72 圈進站，從第 3 掉到第 14。{cited}", picked["facts"], "RUS", 78)[0]
    assert not check_sentence(f"RUS 第 72 圈進站換胎。{cited}", picked["facts"], "RUS", 78)[0] and not check_sentence(f"RUS 第 72 圈沒有進站。{cited}", picked["facts"], "RUS", 78)[0]


@pytest.mark.parametrize("line, kept", [("HAM 第 3 圈在賽道上被 ANT、RUS、LAW 超過，掉到第 15。", True), ("HAM 第 3 圈在賽道上被 ANT、RUS、LEC 超過。", False), ("HAM 第 3 圈在賽道上超過 ANT、RUS。", False)])
def test_several_cars_in_one_sentence_each_need_their_event(store, line, kept):
    facts = pick("開場怎麼掉到第十七", race_story(store, "2026_kualalumpur_R", "HAM"), 4)["facts"]
    cited = next(f["id"] for f in facts if f["type"] == "pass")
    assert (check_sentence(f"{line}[{cited}]", facts, "HAM", 55)[0] is not None) == kept


@pytest.mark.parametrize("line, kept", [("第 63 圈被 SAI 超過、第 64 圈被 LEC 超過、第 65 圈被 ALO 超過。", True), ("第 63 圈被 SAI 超過、第 64 圈被 ALO 超過。", False), ("PER 在第 21、47 圈進站。", False)])
def test_a_list_of_passes_is_checked_one_by_one(store, line, kept):
    facts = pick("最後這幾圈一直被超", race_story(store, "2022_saopaulo_R", "PER"), 68)["facts"]
    cited = next(f["id"] for f in facts if f["type"] == "pass")
    assert (check_sentence(f"{line}[{cited}]", facts, "PER", 71)[0] is not None) == kept


def test_a_citation_inside_a_sentence_does_not_split_it():
    shown = []
    checker = Checker(FACTS, "VER", 71, publish=lambda s: shown.append(s["text"]))
    checker.feed("VER 第 45 圈進站掉 3 名。[e1]\nVER 靠對手退賽（LEC、NOR）[e2]及賽道上的變化前進 3 名。[e2]\n第 45 圈進站掉 3 名[e1]，第 51–54 圈對手進站後前進 3 名。[e2]\n")
    assert shown == ["VER 第 45 圈進站掉 3 名。", "第 45 圈進站掉 3 名，第 51–54 圈對手進站後前進 3 名。"]


@pytest.mark.parametrize("question, session, driver, lap, window, correction", [
    ("本來不是領先嗎 安全車一出來就沒了?", "2026_japan_R", "PIA", 23, (17, 19), "紀錄上安全車第 22 圈才出現，在那之前就不是第 1 了。"), ("他的第一怎麼不見了", "2024_spain_R", "HAM", 30, (1, 66), "紀錄上 HAM 每一圈結束時都沒有排第 1。")])
def test_where_the_lead_went(store, question, session, driver, lap, window, correction):
    picked = pick(question, race_story(store, session, driver), lap)
    assert (picked["from_lap"], picked["to_lap"]) == window and picked["corrections"] == [correction]


def test_nothing_happens_after_the_finish(store):
    facts = pick("怎麼輸的", race_story(store, "2022_abudhabi_R", "VET"), 58)["facts"]
    cited = "".join(f"[{f['id']}]" for f in facts)
    assert check_sentence(f"VET 第 48 圈在賽道上被 STR 超過，掉到第 11，最後以第 10 名完賽。{cited}", facts, "VET", 58)[0]
    assert check_sentence(f"VET 回升到第 10 完賽，但第 48 圈在賽道上被 STR 超過。{cited}", facts, "VET", 58)[0] is None


def test_which_stop_it_was_may_be_said(store):
    facts = pick("第 48 圈進站怎麼掉那麼多", race_story(store, "2025_hungary_R", "VER"), 48)["facts"]
    cited = next(f["id"] for f in facts if f["type"] == "stop")
    assert check_sentence(f"第 48 圈第二次進站，從第 5 掉到第 9。[{cited}]", facts, "VER", 70)[0] and not check_sentence(f"第 48 圈第三次進站，從第 5 掉到第 9。[{cited}]", facts, "VER", 70)[0]


def test_never_passed_by_that_car_is_said_for_every_way_of_asking(store):
    picked = pick("後來是第幾圈被羅素過掉的", race_story(store, "2024_saudiarabia_R", "ALO"), 48, race_story(store, "2024_saudiarabia_R", "RUS"))
    assert picked["corrections"] == ["紀錄上 RUS 沒有排到 ALO 前面。"]


@pytest.mark.parametrize("name, raw, question", [("history", {"subject": "race_results", "measure": "average_gained", "lap_from": 1}, "起跑誰最會衝 第一圈平均賺幾名"), ("history", {"subject": "race_results", "measure": "wins", "drivers": ["GAS", "OCO"]}, "加斯利跟歐康同隊那兩年 誰比較常跑贏")])
def test_statistics_that_do_not_exist_are_not_replaced_by_another(name, raw, question):
    assert from_llm(name, raw, question, "GAS").kind == "cannot"


@pytest.mark.parametrize("question", ["如果他沒被罰會第幾", "要是那陣雨沒下 換白胎就對了吧"])
def test_no_penalty_or_no_rain_cannot_be_simulated(question):
    assert classify(question, 30).kind == "cannot"


def test_how_long_a_flag_lasts_is_never_made_up():
    assert from_llm("what_if", {"event": "RED", "start_lap": 55, "end_lap": 59}, "剩十五圈來個紅旗", "SAI").fields["scenario"]["end_lap"] is None
    assert from_llm("what_if", {"event": "VSC", "start_lap": 30, "end_lap": 33}, "第三十到三十三圈掛VSC的話", "HUL").fields["scenario"]["end_lap"] == 33


def test_laps_to_go_are_worked_out_for_the_model(tools):
    result, model = ask(tools, "剩十五圈來個紅旗 第三還保得住嗎", ("what_if", {"event": "RED", "start_lap": 55}), screen=ScreenContext("2022_hungary_R", "SAI", 54))
    assert "剩 15 圈＝第 55 圈" in model.calls[0]["content"] and result["status"] == "answered"


def test_a_number_of_stops_without_laps_is_answered_from_the_search(tools):
    invented = ("what_if", {"event": "none", "stops": [{"lap": 21, "tyre": "unknown"}, {"lap": 25, "tyre": "unknown"}]})
    result, _ = ask(tools, "這場改停兩次會不會更前面", invented, screen=ScreenContext("2023_abudhabi_R", "TSU", 20))
    assert result["parsed"]["fields"]["stops"] is None and "總共停 2 次，最快是" in result["answer"]["summary_zh"] and "第 21 圈" not in result["answer"]["summary_zh"]


def test_a_stop_that_cannot_be_the_last_one_is_answered_with_one_more(tools):
    result, _ = ask(tools, "這圈進站的話，完賽最快的辦法是什麼？跟只看單車最快差多少？", model=False, screen=ScreenContext("2023_italy_R", "HAM", 15))
    answer = result["answer"]
    assert "第 15 圈進站的話，最快是第 15 圈換軟胎、第 35 圈換軟胎" in answer["summary_zh"]
    assert any("只看單車時間最快的是第 21 圈換中性胎" in x for x in answer["lines"]) and sum(x.startswith("只停這一次、換") for x in answer["lines"]) == 3


def test_a_lap_that_was_said_is_not_dropped_by_the_model(tools):
    result, _ = ask(tools, "這圈進站的話，完賽最快的辦法是什麼？跟只看單車最快差多少？", ("current", {"topic": "plan"}), screen=ScreenContext("2023_italy_R", "HAM", 15))
    assert result["parsed"]["fields"]["stops"] == [{"lap": 15, "compound": None}] and "第 15 圈進站的話" in result["answer"]["summary_zh"]


def test_comparisons_show_the_other_side(tools):
    result, _ = ask(tools, "安全車的時候進站 是不是比較不會掉名次", ("history", {"subject": "pit_stops", "measure": "average_places_lost", "flags": ["SC"]}))
    assert "沒有安全車或紅旗時是" in result["answer"]["summary_zh"]
    result, _ = ask(tools, "現在是不是越來越少進站了 平均一場停幾次", ("history", {"subject": "race_results", "measure": "average_stops", "group_by": "season", "order": "asc"}))
    assert [r[0] for r in result["answer"]["table"]["rows"]] == [f"{y} 年" for y in range(2022, 2027)] and "各年依序是 2022 年" in result["answer"]["summary_zh"]
    result, _ = ask(tools, "今年DNF最多次的是不是他", ("history", {"subject": "race_results", "measure": "retirements", "seasons": [2026], "group_by": "driver"}), screen=ScreenContext("2026_qatar_R", "STR", 25))
    assert "STR 排第 1" in result["answer"]["summary_zh"]


def test_a_win_from_far_back_is_about_the_whole_race(store):
    picked = pick("第十位起跑還能贏喔 怎麼辦到的", race_story(store, "2022_hungary_R", "VER"), 45)
    assert picked["scope"] == "race" and any("起跑排位" in n for n in picked["notes"])


def test_the_model_sees_codes_instead_of_nicknames(store):
    text = prompt_text("潘子怎麼贏老漢的", pick("怎麼贏的", race_story(store, "2022_hungary_R", "VER"), 45), "VER", "匈牙利", 70)
    assert "問題：VER怎麼贏HAM的" in text


@pytest.mark.parametrize("text, line, kept", [("第 16–20 圈，A、B、LEC 進站", "第 16–20 圈多台車進站，NOR 前進 3 名。[e1]", True), ("第 16–20 圈，LEC 進站", "第 16–20 圈多台車進站，NOR 前進 3 名。[e1]", False)])
def test_many_cars_means_at_least_three(text, line, kept):
    cars = ["PIA", "HAM", "LEC"] if "A、B" in text else ["LEC"]
    fact = {"id": "e1", "type": "others", "lap": 16, "to_lap": 21, "cars": cars, "text": f"第 16–20 圈，{'、'.join(cars)} 進站，NOR 因此前進 3 名，第 21 圈結束排第 2。"}
    assert (check_sentence(line, [fact], "NOR", 70)[0] is not None) == kept


@pytest.mark.parametrize("line, shown", [("事件中 NOR 第 68 圈被 PIA 超過。[e4]", "NOR 第 68 圈被 PIA 超過。"), ("事件中沒有記錄車隊的決策想法。[e4]", "資料沒有記錄車隊的決策想法。"), ("根據事件，NOR 掉到第 2。[e4]", "NOR 掉到第 2。"), ("NOR 和 LEC 有碰撞事件。[e6]", "NOR 和 LEC 有碰撞事件。")])
def test_talk_about_the_event_list_is_cut_off(line, shown):
    sentence, _ = check_sentence(line, RELATIONS, "NOR", 70)
    assert (sentence or {}).get("text") == shown


def test_a_disqualified_car_is_not_called_a_retirement(store):
    picked = pick("為什麼法拉利兩台最後差那麼多名", race_story(store, "2025_china_R", "HAM"), 30, race_story(store, "2025_china_R", "LEC"))
    assert "HAM 被取消資格、LEC 被取消資格" in picked["main"]["text"]


def test_an_event_names_the_lap_a_rival_really_stopped(store):
    for session, driver in (("2023_bahrain_R", "VER"), ("2024_spain_R", "HAM"), ("2026_saopaulo_R", "VER")):
        race = _race(store, session)
        for event in race_story(store, session, driver)["events"]:
            if event["type"] == "others" and "退賽" not in event["text"]:
                low, high = (int(x) for x in re.match(r"第 (\d+)(?:–(\d+))?", event["text"]).groups(default=0))
                assert all(any(low <= lap <= max(low, high) for lap in race.pit_laps[car]) for car in event["cars"]), event["text"]


def test_every_event_passes_its_own_check_and_fails_when_turned_around(store):
    """The words of an event are always accepted; the same words with the two cars, the two tyres or the direction swapped never are."""
    turned = 0
    for session in ("2022_monaco_R", "2023_mexicocity_R", "2024_saopaulo_R", "2025_china_R", "2026_qatar_R"):
        meta = next(r for r in store.list_races() if r["session_id"] == session)
        for driver in meta["drivers"][::4]:
            try:
                story = race_story(store, session, driver)
            except ValueError:
                continue
            whole = balance_text(balance(story, 1, story["last_lap"]), driver)
            events = story["events"] + ([{"id": "b1", "type": "balance", "lap": 1, "to_lap": story["last_lap"], "text": whole, "cars": []}] if whole else [])
            for event in events:
                for line in (x for x in re.split(r"(?<=。)", event["text"]) if x and len(x) < 90 and "官方：" not in x):
                    check = lambda text: check_sentence(f"{text}[{event['id']}]", [event], driver, story["total_laps"])
                    assert check(line)[0], (session, driver, line, check(line)[1])
                    swaps = [line.replace("換下", "X").replace("換上", "換下").replace("X", "換上")] if event["type"] == "stop" else []
                    swaps += [re.sub(rf"{driver}|{event['cars'][0]}", lambda m: event["cars"][0] if m[0] == driver else driver, line)] if event["type"] == "pass" else []
                    swaps += [re.sub(r"(掉|前進)( \d+ 名)", lambda m: ("前進" if m[1] == "掉" else "掉") + m[2], line)] if event["type"] in ("stop", "others", "balance") else []
                    for other in swaps:
                        if read(other, driver)[0] != read(line, driver)[0]:  # equal when both cars had the same tyre
                            assert check(other)[0] is None, (session, driver, other)
                            turned += 1
    assert turned > 200


def test_a_missing_citation_is_filled_only_from_a_listed_event():
    sentence, _ = check_sentence("第 45 圈進站掉 3 名，第 51–54 圈對手進站後前進 3 名。[e1]", FACTS, "VER", 71)
    assert sentence["events"] == ["e1", "e2"]


def test_streamed_pieces_are_checked_line_by_line():
    shown = []
    checker = Checker(FACTS, "VER", 71, publish=lambda s: shown.append(s["text"]))
    for piece in ("VER 第 45 圈進站，", "掉 3 名。[e", "1]\n第 51–54 圈對手進站，", "VER 前進 3 名。[e2]"):
        checker.feed(piece)
    assert shown == ["VER 第 45 圈進站，掉 3 名。"]
    checker.close()
    assert shown[-1] == "第 51–54 圈對手進站，VER 前進 3 名。"


def test_the_key_never_reaches_a_saved_trace(tools, tmp_path, monkeypatch):
    monkeypatch.setenv("PITWALL_TRACE_DIR", str(tmp_path))

    class Leaky(ScriptedModel):
        redact = staticmethod(lambda text: text.replace("secret-key", "***"))
    assistant = Assistant(tools, Leaky(LLMError("llm_http_error", "HTTP 401 secret-key")))
    assistant.run("維斯塔潘愛不愛進站", SCREEN)
    saved = next(tmp_path.glob("agent-*.json")).read_text(encoding="utf-8")
    assert "secret-key" not in saved and json.loads(saved)["architecture"] == "assistant"


def test_status_writes_whole_numbers():
    """Some races store places and tyre ages as 2.0, and a place can be missing."""
    state = {"compound": "MEDIUM", "lap": 1, "position": 2.0, "tyre_age": 1.0, "recent_pace_s": None}
    assert say.status(state, [], None)["summary_zh"] == "跑完第 1 圈排第 2，用中性胎 1 圈。"
    assert say.status({**state, "position": None}, [], None)["summary_zh"] == "跑完第 1 圈，用中性胎 1 圈。"
