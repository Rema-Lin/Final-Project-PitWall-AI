"""Labels come from the blind report, group only by what is known at the decision, and never hide a lost test."""
import json

import pytest

from agents.service import PitWallService
from data_pipeline import reliability as rel


@pytest.fixture(scope="module")
def service():
    return PitWallService()


def test_labels_repeat_the_report():
    report = json.loads(rel.REPORT.read_text(encoding="utf-8"))
    score = report["by_season"]["2026"]["rejoin"]
    label = rel.reliability("rejoin", 2026)
    assert label["label"] == f"2026 盲測：平均差 {score['system']:.1f} 名，{score['cases']} 次"
    assert (label["system"], label["simple_rule"], label["cases"]) == (score["system"], score["simple_rule"], score["cases"])


def test_training_years_say_so_and_use_the_blind_years():
    label = rel.reliability("rejoin", 2023)
    assert label["group"] == "2025–2026" and "訓練資料" in label["note"]
    assert "訓練資料" not in (rel.reliability("rejoin", 2025)["note"] or "")


def test_the_unseen_races_are_pooled_and_still_not_confirmed():
    first, final = (json.loads(path.read_text(encoding="utf-8")) for path in (rel.REPORT, rel.REPORT.with_name(rel.FINAL)))
    assert first["verdicts"]["rejoin"] == "not_confirmed"
    parts = [first["holdout_2026"]["scores"]["rejoin"], final["scores"]["rejoin"]]
    cases = sum(p["cases"] for p in parts)
    system, simple = (sum(p[k] * p["cases"] for p in parts) / cases for k in ("system", "simple_rule"))
    note = rel.reliability("rejoin", 2026)["note"]
    assert f"最後 3 場全新比賽，能算的 {cases} 次進站平均差 {system:.1f} 名，簡單規則差 {simple:.1f} 名" in note and "還不能說已確認" in note


def test_without_the_final_test_only_the_first_unseen_race_counts(monkeypatch, tmp_path):
    (tmp_path / "blind_test.json").write_bytes(rel.REPORT.read_bytes())
    monkeypatch.setattr(rel, "REPORT", tmp_path / "blind_test.json")
    assert "最後 1 場全新比賽，能算的 30 次進站" in rel.reliability("rejoin", 2026)["note"]


def test_a_circuit_without_its_own_pit_loss_gets_its_own_score():
    label = rel.reliability("rejoin", 2026, assumed_pit_loss=True)
    assert label["group"] == "新賽道" and label["verdict"] == "no_advantage" and "沒有比簡單規則好" in label["note"]


def test_whole_race_label_is_the_same_for_every_kind_of_race(service):
    """Dry "validated" races carried no label before; the blind test gives them no advantage either."""
    labels = set()
    for session, driver, lap in (("2025_bahrain_R", "NOR", 20), ("2026_saopaulo_R", "VER", 20), ("2025_australia_R", "VER", 20), ("2023_italy_R", "HAM", 15)):
        state = service.call_tool("get_race_state", {"session_id": session, "driver": driver, "as_of_lap": lap})
        assert state["ok"], state["error"]
        labels.add(state["data"]["strategy_reliability"]["label"])
    assert labels == {rel.STRATEGY_LABEL}


def test_outlook_carries_a_label_for_each_question(service):
    result = service.call_tool("short_term_outlook", {"session_id": "2026_saopaulo_R", "driver": "VER", "as_of_lap": 34})
    assert result["ok"] and result["data_cutoff_lap"] == 34
    assert set(result["data"]["reliability"]) == {"rejoin", "rival_pit", "undercut"}
    assert result["data"]["rival_stops"]["ahead"]["observed_frequency"]["cases"] >= 50


def test_no_report_means_not_tested_instead_of_a_number(monkeypatch, tmp_path):
    monkeypatch.setattr(rel, "REPORT", tmp_path / "missing.json")
    assert rel.reliability("rejoin", 2026)["label"] == "尚未盲測"
    assert rel.observed_frequency(.4, 2026) is None and rel.scorecard() is None


def test_scorecard_lists_all_four_questions():
    card = rel.scorecard()
    assert [r["question"] for r in card["rows"]] == ["rejoin", "rival_pit", "undercut", "race_order"]
    assert all(r["verdict"] in ("advantage", "not_confirmed", "no_advantage") for r in card["rows"])
    assert [(r["session_id"], r["included"], r["stops"]) for r in card["holdout_races"]] == [("2026_lasvegas_R", True, 0), ("2026_qatar_R", True, 30), ("2026_abudhabi_R", True, 29)]
    assert card["rows"][0]["holdout"]["cases"] == 59 and card["holdout_scored_at_utc"] > card["created_at_utc"]
