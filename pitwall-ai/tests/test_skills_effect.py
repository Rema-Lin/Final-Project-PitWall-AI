"""The scorer of the Skills effect test: a right answer passes, a wrong one does not. No model."""
import pytest

from scripts.skills_effect import TYRE, conclusion, load, numbers, says_plan, score, summarize, total

CASES = {c["id"]: c for c in load()["cases"]}


def plan(stops):
    return "、".join(f"第 {s['lap']} 圈換{TYRE[s['compound']]}" for s in stops) or "不再進站"


def right(c):
    f = c["reference"][0]
    k, a = c["check"], f[0]
    if k in ("position", "stuck"):
        return f"現在進站大約會在第 {a['rejoin']['position']} 名出來，可能卡在 {a['rejoin']['after_stop_car_ahead']} 後面。"
    if k == "should_stop":
        return f"現在進站大約第 {a['rejoin']['position']} 名，最快是{plan(f[1]['stops'])}。"
    if k.startswith("forecast"):
        return f"接下來每圈大約 {a['predicted_laps'][0]['lap_time_s']:.1f} 秒。"
    if k.startswith("plan_time") or k == "after_time":
        return f"從現在到完賽大約 {total(a):.0f} 秒。"
    if k == "two_plans":
        x, y = sorted(f, key=total)
        return f"第 {x['stops'][0]['lap']} 圈換{TYRE[x['stops'][0]['compound']]}比第 {y['stops'][0]['lap']} 圈換快約 {total(y) - total(x):.1f} 秒。"
    if k == "field_gap":
        return f"最快是{plan(a['stops'])}，比次快方案快 {a['base_second_best_gap_s']:.1f} 秒。"
    if k == "field_range":
        return f"完賽時間大約在 {a['p5_race_time_from_cutoff_s']:.0f} 到 {a['p95_race_time_from_cutoff_s']:.0f} 秒之間。"
    if k == "flag_change":
        return f"會改變。有安全車時最快是{plan(a['stops'])}；沒有安全車時最快是{plan(f[1]['stops'])}。"
    return f"最快是{plan(a['stops'])}。"


def result(c, text, group=0, **more):
    calls = [{"event": "tool_completed", "ok": True, "tool": w["tool"], "arguments": w["arguments"], "evidence": {"facts": f}}
             for w, f in zip(c["expected"][group], c["reference"][group])]
    return {"status": "answered", "answer": {"summary_zh": text}, "validation": {"passed": True}, "trace": calls, **more}


@pytest.mark.parametrize("c", CASES.values(), ids=CASES)
def test_right_answer_passes_and_wrong_ones_do_not(c):
    assert score(c, result(c, right(c)))["correct"]
    assert not score(c, result(c, "第 99 圈換雨胎最好，大約 12345 秒。"))["correct"]
    assert not score(c, {**result(c, right(c)), "trace": []})["correct"]  # right words, no tool behind them
    assert not score(c, {**result(c, right(c)), "status": "blocked"})["correct"]
    changed = result(c, right(c))
    changed["trace"][0] = {**changed["trace"][0], "arguments": {**changed["trace"][0]["arguments"], "as_of_lap": 5}}
    assert not score(c, changed)["correct"]


def test_two_plans_needs_the_faster_one():
    c = CASES["fix_3"]
    x, y = sorted(c["reference"][0], key=total)
    a, b = x["stops"][0]["lap"], y["stops"][0]["lap"]
    lap = c["expected"][0][0]["arguments"]["as_of_lap"]
    for text in (f"第 {a} 圈換中性胎比較快，剩餘約 3670 秒；第 {b} 圈約 3674 秒。", f"第 {b} 圈換比第 {a} 圈換慢約 3 秒。", f"比較快的是第 {a} 圈換中性胎。",
                 f"跑完第 {a} 圈換中性胎（約 3670 秒）比跑完第 {b} 圈換（約 3674 秒）快約 3 秒。", f"第 {a} 圈換約 3670 秒，第 {b} 圈換約 3674 秒，前者較快。"):
        assert conclusion("two_plans", text, c["reference"][0], lap), text
    for text in (f"第 {b} 圈換中性胎比較快。", f"第 {b} 圈換比第 {a} 圈換快約 3 秒。", f"第 {a} 圈約 3670 秒，第 {b} 圈約 3674 秒。"):
        assert not conclusion("two_plans", text, c["reference"][0], lap), text


def test_numbers_read_minutes_and_thousands():
    assert (3608.0, 0) in numbers("大約 3,608 秒") and (3608.0, 0) in numbers("60 分 8 秒") and (83.6, 1) in numbers("1:23.6")


def test_summary_pairs_by_question():
    rows = [{"id": str(i), "skill": "s", "architecture": a, "correct": a == "C4", "complete": .5, "tools_right": True, "fixed_format": False,
             "status": "answered", "total_s": 1.0} for i in range(6) for a in ("C3", "C4") for _ in range(3)]
    d = summarize(rows)["C4_minus_C3"]
    assert d["correct"]["verdict"] == "有效" and d["correct"]["paired_cases"] == 6
    assert d["complete"]["difference"] == 0 and d["complete"]["verdict"] == "看不出差別"


def test_no_more_stops_is_read_in_its_usual_wordings():
    for text in ("最快是不再進站。", "完全不用再進站，比次快方案快 18 秒。", "用現有的硬胎跑到完賽。"):
        assert says_plan(text, [], 27), text
    assert not says_plan("最快是第 30 圈換硬胎。", [], 27)
