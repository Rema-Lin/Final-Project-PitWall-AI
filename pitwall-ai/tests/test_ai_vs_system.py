"""The with-and-without-the-system comparison: fixed stops, honest reading of replies, and a report that matches them."""
import json
import re

import pytest

from scripts import ai_vs_system as study


def saved(name):
    path = study.OUT / name
    if not path.exists():
        pytest.skip(f"{name} 還沒產生")
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_stops_are_real_and_drawn_the_same_way_every_time():
    planned, stops = saved("plan.json"), json.loads(study.STOPS.read_text(encoding="utf-8"))["stops"]
    known = {(s["session_id"], s["driver"], s["lap"]): s for s in stops}
    again = study.choose()
    assert [{k: v for k, v in c.items() if k != "questions"} for c in planned["cases"]] == again
    assert all(known[(c["session_id"], c["driver"], c["lap"])]["actual"] == c["actual"] and c["session_id"][:4] in ("2025", "2026") for c in again)
    assert planned["sha256"] == study.digest(planned["cases"]) and max(sum(c["session_id"] == race for c in again) for race in {c["session_id"] for c in again}) == 3


def test_the_model_is_never_told_the_answer_or_the_systems_guess():
    for case in saved("plan.json")["cases"]:
        for way, asked in case["questions"].items():
            assert not re.search(r"真實|實際|系統|nan|None|UNKNOWN", asked), (case["id"], way)
            if way != study.WEBSITE:
                assert f"第 {case['lap'] + 1} 圈結束時進站" in asked and f"現在第 {case['now']} 名" in asked
        assert case["questions"][study.WITH_DATA].count("：差距") >= 5 and "：差距" not in case["questions"][study.ALONE]


@pytest.mark.parametrize("text, position", [("先看車距。\n名次：7", 7), ("名次：3\n再想一下\n**名次：第 5**", 5), ("名次: 12", 12), ("名次：不知道", None), ("名次：4\n名次：不知道", None), ("大概第 6 名", None), ("", None)])
def test_only_the_final_line_counts(text, position):
    assert study.last_position(text) == position


@pytest.mark.parametrize("text, position", [
    ("PIA 現在第 1 名，若第 45 圈進站，出站後預測會掉到第 3 名，可能範圍也是第 3 名。", 3), ("現在進站，大約會排第 14 名（現在第 3 名）。", 14),
    ("出站後大約排在第5名", 5), ("若現在進站，出站後預測名次為第 10 名（現在第 5 名，可能範圍第 9 至 13 名）", 10), ("NOR 目前第 1 名，若現在進站，會從第 1 名掉到第 4 名", 4), ("PIA 現在第 1 名。", None), ("STR 現在（第 13 圈、第 5 名）若進站，出站後大約會掉到第 17 名", 17), ("現在（第 36 圈）ANT 排在第 1 名；若第 37 圈進站，出站後預測會掉到第 4 名", 4), ("NOR 現在場上是第 2 名，若第 32 圈進站，出站後預測會掉到第 6 名", 6), ("這一圈不能預測。", None)])
def test_the_position_now_is_not_read_as_the_answer(text, position):
    assert study.told_position(text) == position


def test_scores_count_missing_answers_apart_and_compare_on_the_same_stops():
    cases = [{"id": str(i), "session_id": f"r{i % 2}", "actual": 5, "position": 5, "fixed_18": 6, "simple": 8} for i in range(4)]
    rows = [{"id": c["id"], "way": way, "position": None if way == study.ALONE and c["id"] == "0" else 7 if way != study.WEBSITE else 5,
             "tool_position": 5, "fixed_format": False, "seconds": 2.0} for c in cases for way in study.WAYS]
    result = study.score({"cases": cases}, {"rows": rows})
    alone = result["ways"][study.ALONE]
    assert (alone["answered"], alone["no_position"], alone["mean_error"], alone["tool_on_the_same_stops"]) == (3, 1, 2.0, 0.0)
    assert result["ways"][study.WEBSITE]["mean_error"] == 0 and result["website"] == {"same_as_tool": 4, "fixed_format": 0}
    partly = study.score({"cases": cases}, {"rows": rows[:-1]})
    assert partly["stops"] == 3, "a stop counts only once every way has been asked"


def test_report_matches_the_saved_replies():
    planned, answers, scores = saved("plan.json"), saved("answers.json"), saved("scores.json")
    assert answers["plan_sha256"] == planned["sha256"] and len(answers["rows"]) == len(planned["cases"]) * len(study.WAYS)
    assert study.score(planned, answers) == scores
    assert study.read_again(json.loads(json.dumps(answers))) == answers
    assert (study.OUT / "AI_VS_SYSTEM.md").read_text(encoding="utf-8") == study.markdown(planned, answers, scores)
