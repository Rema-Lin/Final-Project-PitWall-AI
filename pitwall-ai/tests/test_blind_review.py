"""Hindsight comparison: never reachable from decision tools, and no winner is named when the data cannot settle it."""
import pandas as pd
import pytest

from agents.runtime import ROLE_TOOLS
from agents.service import PitWallService
from simulator.blind_review import TIE_S, compare_plans, flags_between


@pytest.fixture(scope="module")
def service():
    return PitWallService()


def review(service, session, driver, lap, strategy=False):
    result = service.call_tool("blind_review", {"session_id": session, "driver": driver, "as_of_lap": lap, "include_strategy": strategy})
    assert result["ok"], result["error"]
    return result["data"]


def test_review_is_marked_hindsight_and_not_given_to_decision_agents(service):
    data = review(service, "2025_bahrain_R", "NOR", 9)
    assert data["mode"] == "hindsight_review" and "不是預測" in data["note"]
    assert all("blind_review" not in tools for tools in ROLE_TOOLS.values())


def test_the_prediction_is_the_one_served_at_the_time(service):
    context = {"session_id": "2025_bahrain_R", "driver": "NOR", "as_of_lap": 9}
    said = service.call_tool("short_term_outlook", context)["data"]
    data = review(service, "2025_bahrain_R", "NOR", 9)
    assert data["rejoin"]["asked_on_screen"] and data["rejoin"]["predicted"] == said["rejoin"]["position"]
    assert data["rejoin"]["simple_rule"] == said["rejoin"]["simple_rule_position"]
    told = {c["driver"]: c["probability"] for c in said["rival_stops"]["cars"] if c["status"] == "ok"}
    assert {c["driver"]: c["probability"] for c in data["rival_stops"]["cars"]} == told


def test_actual_position_matches_the_recorded_order(service):
    data, laps = review(service, "2025_bahrain_R", "NOR", 9)["rejoin"], service.store.laps("2025_bahrain_R")
    stop = data["real_stop_lap"]
    after = laps.loc[laps["lap"].eq(stop + 1)].sort_values("lap_end_s")["driver"].tolist()
    assert data["actual"] == after.index("NOR") + 1
    assert data["error"] == abs(data["predicted"] - data["actual"])


def test_a_later_stop_is_asked_one_lap_before_it(service):
    data = review(service, "2026_saopaulo_R", "VER", 34)["rejoin"]
    assert data["real_stop_lap"] == 45 and data["asked_after_lap"] == 44 and not data["asked_on_screen"]


def test_a_safety_car_during_the_stop_is_not_scored(service):
    data = review(service, "2025_bahrain_R", "NOR", 20)["rejoin"]
    assert data["status"] == "neutralised" and "不列入成績" in data["text"]


def test_what_stopped_the_race_is_named_correctly(service):
    """A virtual safety car must not be called a safety car; the reason is given for every unscored stop."""
    assert "途中出現 VSC，" in review(service, "2026_hungary_R", "NOR", 55)["rejoin"]["text"]
    assert "途中出現安全車，" in review(service, "2025_netherlands_R", "NOR", 22)["rejoin"]["text"]
    features = pd.DataFrame({"end_s": [10., 20., 30., 40.], "status": ["1", "26", "4", "45"]})
    assert [flags_between(features, *w) for w in ((0, 10), (10, 20), (20, 30), (10, 40), (40, 50))] == ["", "VSC", "安全車", "紅旗、安全車、VSC", ""]


def test_rain_race_asks_nothing(service):
    data = review(service, "2024_saopaulo_R", "VER", 20)
    assert data["blocked"] == "wet" and data["rejoin"]["status"] == "wet_tyre" and data["rival_stops"]["status"] == "not_asked"


@pytest.mark.parametrize("same,difference,blockers,verdict,short", [
    (False, -10.0, [], "system_faster", "建議比較快"),
    (False, 10.0, [], "actual_faster", "當年比較快"),
    (False, -9.99, [], "about_equal", "建議和當年差不多"),
    (False, 9.99, [], "about_equal", "建議和當年差不多"),
    (False, -40.0, ["後來出現紅旗"], "not_comparable", "這場不能比"),  # a large gap never overrules a blocker
    (True, 0.0, [], "same", "建議和當年策略相同。"),
])
def test_verdict_rule(same, difference, blockers, verdict, short):
    said, text = compare_plans(same, difference, blockers)
    assert said == verdict and text.split("：")[0] == short and all(b in text for b in blockers)


def test_rain_later_cannot_be_compared(service):
    data = review(service, "2026_saopaulo_R", "VER", 34, strategy=True)["strategy"]
    assert data["available"] and data["verdict"] == "not_comparable" and any("雨胎" in r for r in data["reasons"])
    assert data["text"].startswith("這場不能比：")
    assert data["system"]["stops"] is not None and data["actual"]["stops"] is not None


def test_a_small_gap_is_about_equal(service):
    data = review(service, "2025_hungary_R", "NOR", 30, strategy=True)["strategy"]
    assert data["verdict"] == "about_equal" and abs(data["difference_s"]) < TIE_S and not data["reasons"]


def test_the_error_of_the_whole_race_does_not_hide_a_clear_gap(service):
    """Both plans share that error, so a gap above the limit is reported even when the error is larger."""
    data = review(service, "2023_bahrain_R", "SAI", 12, strategy=True)["strategy"]
    assert abs(data["simulation_error_s"]) > abs(data["difference_s"]) >= TIE_S and data["verdict"] == "system_faster"


def test_an_own_plan_is_compared_like_the_others(service):
    context = {"session_id": "2025_hungary_R", "driver": "NOR", "as_of_lap": 30}
    call = lambda **more: service.call_tool("blind_review", {**context, "include_strategy": True, **more})
    data = call(own_stops=[{"lap": 40, "compound": "SOFT"}])["data"]["strategy"]
    own, actual = data["own"], data["actual"]
    assert own["text"] == "第 40 圈換軟胎" and own["difference_s"] == pytest.approx(own["simulated_s"] - actual["simulated_s"], abs=.002)
    assert (own["verdict"], own["conclusion"]) == compare_plans(False, own["difference_s"], [], "你的")
    # The table and the 3D replay come from the same two runs: before and after the real race is known.
    for policy, told in (("model_best", own["expected"]), ("actual", own)):
        replay = service.call_tool("simulate_field", {**context, "stops": own["stops"], "rival_policy": policy})["data"]
        assert replay["selected"]["position"] == told["position"] and replay["selected"]["race_time_from_cutoff_s"] == told["simulated_s"]
        assert next(c for c in replay["timeline"]["cars"] if c["driver"] == "NOR")["finish_position"] == told["position"]
    assert actual["real_position"] == 1
    # One time per lap, from the decision to the finish: the 3D track takes the simulator's own error out with it.
    laps = actual["simulated_by_lap_s"]
    assert len(laps) == 70 - 30 + 1 and laps[0] == 0 and laps[-1] == actual["simulated_s"] and all(a < b for a, b in zip(laps, laps[1:]))
    same = call(own_stops=actual["stops"])["data"]["strategy"]["own"]
    assert same["verdict"] == "same" and same["simulated_s"] == actual["simulated_s"] and same["expected"] == actual["expected"]
    assert call()["data"]["strategy"]["own"] is None
    assert "illegal_strategy" in call(own_stops=[])["error"]["message"], "an illegal plan is refused, not left out"


def test_the_plan_simulated_beforehand_knows_nothing_of_the_later_race(service, monkeypatch):
    """Same answer when every later lap is missing from the data."""
    field, context = service.field, ("2025_hungary_R", "NOR", 30)
    stops = [{"lap": 40, "compound": "SOFT"}]
    before = service.blind_review._expected(*context, stops)
    full = field.store.laps("2025_hungary_R")
    now = full.loc[full["driver"].eq("NOR") & full["lap"].eq(30), "lap_end_s"].iloc[0]
    monkeypatch.setattr(field, "_contexts", type(field._contexts)())
    monkeypatch.setattr(field.store, "laps", lambda session_id: full.loc[full["lap_end_s"].le(now)].copy())
    assert service.blind_review._expected(*context, stops) == before


def test_strategy_comparison_with_a_retired_car(service):
    """A car that retired has no real finish to compare with."""
    session, laps = "2025_netherlands_R", service.store.laps("2025_netherlands_R")
    last = laps.groupby("driver")["lap"].max()
    driver = next(d for d, n in last.items() if 25 <= n < last.max() - 5)
    data = review(service, session, driver, 15, strategy=True)["strategy"]
    assert data["available"] and data["verdict"] == "not_comparable" and any("退賽" in r for r in data["reasons"])


def test_a_clear_gap_is_reported_as_simulation_only(service):
    data = review(service, "2023_bahrain_R", "SAI", 12, strategy=True)["strategy"]
    assert data["verdict"] == "system_faster" and data["basis"] == "decision_time" and "只是模擬" in data["text"]
    assert data["difference_s"] <= -TIE_S
