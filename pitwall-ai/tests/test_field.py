"""Multi-car field simulation (objective: our finish time including traffic). Synthetic
fixtures check mechanics only; real-data checks verify cutoff isolation, API wiring,
per-track rules and consistency with single-car tools."""
from copy import deepcopy

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app import ROOT, app, service
from simulator.engine import StrategyEngine
from simulator.field import FieldSimulator

PACE = {"AAA": 90.0, "BBB": 89.5, "CCC": 91.0}
GAP_AT_10 = {"AAA": 0.0, "BBB": 1.0, "CCC": 20.0}


def fixture_frame(total=20):
    rows = []
    for driver, pace in PACE.items():
        for lap in range(1, total + 1):
            rows.append({"session_id": "fx", "season": 2025, "race": "Bahrain Grand Prix", "driver": driver,
                         "team": f"Team {driver}", "lap": lap, "lap_time_s": pace,
                         "lap_end_s": 1000 + GAP_AT_10[driver] + (lap - 10) * pace,
                         "compound": "SOFT" if lap <= 5 else "MEDIUM", "tyre_age": lap if lap <= 5 else lap - 5,
                         "stint": 1 if lap <= 5 else 2, "pit_in": lap == 5, "pit_out": lap == 6, "track_status": "1",
                         "position": list(PACE).index(driver) + 1, "clean": lap not in (1, 5, 6),
                         "air_temp_c": 25.0, "track_temp_c": 35.0, "rainfall": False})
    return pd.DataFrame(rows)


class FixtureStore:
    def __init__(self, frame):
        self.frame = frame

    def list_races(self):
        return [{"session_id": "fx", "season": 2025, "race": "Bahrain", "total_laps": 20, "drivers": list(PACE),
                 "supported": True, "source": "synthetic_unit_test"}]

    def laps(self, session_id):
        return self.frame.copy()

    def state(self, session_id, driver, as_of_lap):
        history = self.frame.loc[(self.frame["driver"] == driver) & (self.frame["lap"] <= as_of_lap)]
        exact = history.loc[history["lap"] == as_of_lap]
        if exact.empty:
            raise ValueError("missing_state")
        row = exact.iloc[-1].to_dict()
        row.update(total_laps=20, recent_pace_s=float(history.loc[history["clean"], "lap_time_s"].tail(3).median()),
                   used_compounds=sorted(set(history["compound"])), used_wet_tyres=False, red_flag_seen=False)
        return row


class FixtureModels:
    def predict(self, rows, model="xgboost"):
        return [PACE[r["driver"]] + {"SOFT": 0.0, "MEDIUM": 0.2, "HARD": 0.4}[r["compound"]] + 0.01 * r["tyre_age"] for r in rows]

    def metadata(self):
        return {"version": "fixture-mechanics-only", "calibration_mae_s": 0.5, "training_ranges": {"tyre_age": [1, 30]},
                "tyre_age_support": {"source_sessions": ["fixture"], "by_race": {"bahrain": {c: {"max_total_age_laps": 30} for c in ("SOFT", "MEDIUM", "HARD")}}}}


@pytest.fixture
def field():
    store = FixtureStore(fixture_frame())
    return FieldSimulator(StrategyEngine(store, FixtureModels()))


def test_faster_car_is_held_below_overtake_threshold(field):
    result = field.simulate_field("fx", "BBB", 10, [])
    order = [row["driver"] for row in result["classification"]]
    assert order == ["AAA", "BBB", "CCC"]
    bbb = result["selected"]
    assert bbb["gap_ahead_s"] == pytest.approx(field.params["follow_gap_s"], abs=1e-6)
    assert bbb["traffic_loss_s"] > 3.0 and bbb["overtakes"] == 0


def test_pace_advantage_above_threshold_overtakes(field):
    field.params = {**field.params, "overtake_pace_advantage_s": 0.3}
    field._contexts.clear()
    result = field.simulate_field("fx", "BBB", 10, [])
    assert result["classification"][0]["driver"] == "BBB"
    assert result["selected"]["overtakes"] == 1


def test_pit_cycle_position_changes_are_free_and_charged_once(field):
    result = field.simulate_field("fx", "AAA", 10, [{"lap": 12, "compound": "HARD"}])
    positions = result["positions_by_lap"]["drivers"]["AAA"]
    laps = result["positions_by_lap"]["laps"]
    assert positions[laps.index(12)] == 1 and positions[laps.index(13)] > 1
    pits = [s for s in next(c for c in result["timeline"]["cars"] if c["driver"] == "AAA")["segments"] if s["kind"] == "pit"]
    assert len(pits) == 1 and pits[0]["pit_loss_s"] == pytest.approx(field.engine.rules["pit_loss_assumptions_s"]["bahrain"])
    assert all(row["overtakes"] == 0 for row in result["classification"])


def test_without_traffic_the_target_matches_single_car_engine(field):
    stops = [{"lap": 12, "compound": "HARD"}]
    ctx = field._context("fx", 10, "model_best", None, "xgboost")
    race = field._race(ctx, {**ctx.policy_plans, "AAA": ((12, "HARD"),)}, traffic=False)
    single = field.engine.simulate_strategy("fx", "AAA", 10, stops)
    assert race["crossings"]["AAA"][-1] - ctx.cars["AAA"].t0 == pytest.approx(single["remaining_time_s"], abs=1e-6)


def test_safety_car_forms_a_train_from_its_second_lap(field):
    scenario = {"kind": "SC", "start_lap": 12, "end_lap": 14}
    ctx = field._context("fx", 10, "model_best", scenario, "xgboost")
    race = field._race(ctx, ctx.policy_plans)
    gap = lambda lap: race["crossings"]["CCC"][lap - 10] - race["crossings"]["BBB"][lap - 10]
    assert gap(12) > 15, "deployment lap only slows the field"
    assert gap(13) <= field.params["sc_train_gap_s"] + 1e-6
    assert race["passes"]["BBB"] == 0, "no overtaking under SC"


def test_no_traffic_baseline_can_still_bunch_under_safety_car(field):
    scenario = {"kind": "SC", "start_lap": 12, "end_lap": 14}
    ctx = field._context("fx", 10, "model_best", scenario, "xgboost")
    spread = field._race(ctx, ctx.policy_plans, traffic=False)
    bunched = field._race(ctx, ctx.policy_plans, traffic=False, bunching=True)
    def gap(race):  # largest gap between consecutive cars at the end of lap 13
        times = sorted(crossings[13 - 10] for crossings in race["crossings"].values())
        return max(b - a for a, b in zip(times, times[1:]))
    assert gap(spread) > field.params["sc_train_gap_s"] + 1
    assert gap(bunched) <= field.params["sc_train_gap_s"] + 1e-6


def test_decision_mode_ignores_corrupted_future_rows():
    clean = FieldSimulator(StrategyEngine(FixtureStore(fixture_frame()), FixtureModels()))
    corrupted_frame = fixture_frame()
    future = corrupted_frame["lap"] > 10
    corrupted_frame.loc[future, ["lap_time_s", "lap_end_s"]] = 9999.0
    corrupted_frame.loc[future, "pit_in"] = True
    corrupted_frame.loc[future, "track_status"] = "4"
    corrupted = FieldSimulator(StrategyEngine(FixtureStore(corrupted_frame), FixtureModels()))
    a = clean.optimize_time("fx", "BBB", 10)
    b = corrupted.optimize_time("fx", "BBB", 10)
    for key in ("recommended", "classification", "references", "field_at_cutoff"):
        assert a[key] == b[key]
    assert a["neutralisations"] == [] and a["mode"] == "decision_time"


def test_same_lap_rival_future_is_inaccessible_and_projected():
    frame = fixture_frame()
    changed = frame.copy()
    future = changed["driver"].eq("CCC") & changed["lap"].eq(10)
    changed.loc[future, "lap_time_s"] = 250.0
    changed.loc[future, "compound"] = "HARD"
    changed.loc[future, "pit_in"] = True
    changed.loc[future, "track_status"] = "4"
    a = FieldSimulator(StrategyEngine(FixtureStore(frame), FixtureModels())).optimize_time("fx", "BBB", 10)
    b = FieldSimulator(StrategyEngine(FixtureStore(changed), FixtureModels())).optimize_time("fx", "BBB", 10)
    assert a["recommended"] == b["recommended"]
    assert a["classification"] == b["classification"]
    assert a["data_cutoff_time_s"] == 1001.0
    rival = next(r for r in a["field_at_cutoff"] if r["driver"] == "CCC")
    assert rival["last_observed_lap"] == 9 and rival["projected_to_cutoff"]
    assert rival["last_observed_time_s"] <= a["data_cutoff_time_s"]
    for car in a["timeline"]["cars"]:
        assert all(s["end_time_s"] <= 0 for s in car["segments"] if s.get("observed"))
    projected = next(c for c in a["timeline"]["cars"] if c["driver"] == "CCC")["segments"]
    assert any(s.get("projection") == "unfinished_lap" and s["observed"] is False for s in projected)


def test_common_clock_cache_is_specific_to_selected_driver(field):
    a = field.optimize_time("fx", "AAA", 10)
    b = field.optimize_time("fx", "BBB", 10)
    assert a["decision_context"]["driver"] == "AAA"
    assert b["decision_context"]["driver"] == "BBB"
    assert a["data_cutoff_time_s"] == 1000.0 and b["data_cutoff_time_s"] == 1001.0
    assert all(r["gap_to_leader_s"] >= 0 for r in b["field_at_cutoff"])


def test_unknown_stale_car_is_not_invented_as_retired():
    frame = fixture_frame()
    frame = frame.loc[~(frame["driver"].eq("CCC") & frame["lap"].ge(5))]
    result = FieldSimulator(StrategyEngine(FixtureStore(frame), FixtureModels())).optimize_time("fx", "BBB", 10)
    assert result["field_complete"] is False and result["ranking_status"] == "uncertain"
    assert result["excluded_cars"][0]["driver"] == "CCC"
    assert result["excluded_cars"][0]["reason"] == "stale_timing_unknown_active_status"
    assert all(c["driver"] != "CCC" for c in result["classification"])


def test_active_lapped_car_fails_instead_of_being_flattened():
    frame = fixture_frame()
    frame = frame.loc[~(frame["driver"].eq("CCC") & frame["lap"].ge(9))].copy()
    frame.loc[frame["driver"].eq("CCC") & frame["lap"].eq(8), "lap_end_s"] = 990.0
    sim = FieldSimulator(StrategyEngine(FixtureStore(frame), FixtureModels()))
    with pytest.raises(ValueError, match="unsupported_lapped_field"):
        sim.optimize_time("fx", "BBB", 10)


def test_unobserved_pit_exit_does_not_invent_replacement_tyre():
    frame = fixture_frame()
    frame.loc[frame["driver"].eq("CCC") & frame["lap"].eq(9), "pit_in"] = True
    result = FieldSimulator(StrategyEngine(FixtureStore(frame), FixtureModels())).optimize_time("fx", "BBB", 10)
    assert not result["field_complete"] and result["ranking_status"] == "uncertain"
    assert result["excluded_cars"] == [{"driver": "CCC", "last_observed_lap": 9,
        "last_observed_time_s": 929.0, "reason": "replacement_tyre_not_observed"}]


def test_time_search_never_slower_than_single_car_best(field):
    result = field.optimize_time("fx", "BBB", 10)
    recommended, time_best = result["recommended"], result["references"]["time_best"]
    assert recommended["race_time_from_cutoff_s"] <= time_best["race_time_from_cutoff_s"]
    assert recommended["saving_vs_time_best_s"] == pytest.approx(time_best["delta_s"])
    assert result["top_plans"][0]["plan_id"] == recommended["plan_id"]
    assert result["objective"] == "finish_time_including_traffic"
    parts = recommended["pure_model_time_s"] + recommended["traffic_loss_s"] + recommended["sc_bunching_s"]
    assert parts == pytest.approx(recommended["race_time_from_cutoff_s"], abs=0.01), "finish time splits into pace, traffic and SC parts"


@pytest.fixture
def real():
    if not list((ROOT / "artifacts").glob("*.joblib")):
        pytest.skip("Build real data/model artifacts before integration tests")
    return FieldSimulator()


def test_real_decision_mode_is_cutoff_isolated(real):
    from data_pipeline.store import RaceStore

    class CorruptFuture(RaceStore):
        def laps(self, session_id):
            frame = super().laps(session_id)
            future = frame["lap"] > 20
            frame.loc[future, ["lap_time_s", "lap_end_s"]] = 1.0
            frame.loc[future, "compound"] = "HARD"
            frame.loc[future, "pit_in"] = True
            return frame

    corrupted = FieldSimulator(StrategyEngine(CorruptFuture(ROOT), real.models))
    a = real.optimize_time("2025_bahrain_R", "VER", 20)
    b = corrupted.optimize_time("2025_bahrain_R", "VER", 20)
    assert a["recommended"] == b["recommended"] and a["classification"] == b["classification"]


def test_real_optimize_output_is_consistent(real):
    result = real.optimize_time("2025_bahrain_R", "VER", 20)
    assert result["mode"] == "decision_time" and result["neutralisations"] == []
    assert result["recommended"]["race_time_from_cutoff_s"] <= result["references"]["time_best"]["race_time_from_cutoff_s"]
    real.engine._validate_stops(real.engine._state("2025_bahrain_R", "VER", 20), result["recommended"]["stops"])
    classification = result["classification"]
    assert [row["position"] for row in classification] == list(range(1, len(classification) + 1))
    assert len(classification) == len(result["field_at_cutoff"]) >= 18
    assert result["data_cutoff_time_s"] == real.store.state("2025_bahrain_R", "VER", 20)["data_cutoff_time_s"]
    laps = result["positions_by_lap"]["laps"]
    assert laps[0] == 20 and laps[-1] == 57
    assert all(len(p) == len(laps) for p in result["positions_by_lap"]["drivers"].values())
    for car in result["timeline"]["cars"]:
        segments = car["segments"]
        future = [s for s in segments if not s.get("observed")]
        for first, second in zip(future, future[1:]):
            assert first["end_time_s"] == pytest.approx(second["start_time_s"], abs=0.002)
        assert segments[-1]["end_time_s"] >= 0
    for plan in result["top_plans"]:
        assert plan["time_range_s"][0] <= plan["race_time_from_cutoff_s"] <= plan["time_range_s"][1]
    comparison = result["comparison_by_lap"]
    assert len(comparison["selected_s"]) == len(comparison["time_best_s"]) == len(laps)
    assert comparison["selected_s"][-1] == pytest.approx(result["recommended"]["race_time_from_cutoff_s"], abs=0.002)


def test_real_current_sc_continues_without_reading_its_future_end(real):
    state = real.store.state("2025_bahrain_R", "VER", 33)
    assert state["current_flag"]["kind"] == "SC"
    result = real.optimize_time("2025_bahrain_R", "VER", 33)
    assert result["neutralisation_source"] == "current_flag_continuation_assumption"
    assert {n["lap"] for n in result["neutralisations"] if n["kind"] == "SC"} == {33, 34, 35}
    single = real.engine.predict_lap_times("2025_bahrain_R", "VER", 33, horizon=3)
    assert [p["scenario"] for p in single["predictions"]] == ["SC", "SC", "GREEN"]


def test_real_hindsight_uses_actual_strategies_and_reports_real_result(real):
    result = real.optimize_time("2025_bahrain_R", "VER", 20, rival_policy="actual")
    assert result["mode"] == "hindsight_review"
    sc_laps = [n for n in result["neutralisations"] if n["kind"] == "SC"]
    assert {n["lap"] for n in sc_laps} >= {33, 34}
    assert all(1.0 <= n["pace_multiplier"] <= 2.0 for n in sc_laps), "hindsight SC pace measured from the real field"
    actual = result["references"]["actual"]
    assert actual["real_race_time_from_cutoff_s"] == pytest.approx(3768.867, abs=0.01)
    assert any("賽後檢討" in item for item in result["assumptions"])


def test_real_hindsight_keeps_searched_car_running_but_reports_real_retirement(real):
    result = real.optimize_time("2022_bahrain_R", "VER", 35, rival_policy="actual")
    assert not next(row for row in result["classification"] if row["driver"] == "VER")["retired"]
    assert "GAS" in [row["driver"] for row in result["classification"] if row["retired"]], "rival retirements still apply"
    actual = result["references"]["actual"]
    assert actual["real_retired_after_lap"] == 54
    assert any(w.startswith("target_retired_in_reality: VER") for w in result["warnings"])


def test_real_sao_paulo_uses_its_own_rules_and_pit_loss(real):
    result = real.optimize_time("2025_bahrain_R".replace("bahrain", "saopaulo"), "VER", 25)
    assert result["pit_loss_s"] == pytest.approx(22.1)
    assert result["total_laps"] == 71 and result["rules_version"].startswith("2025-saopaulo-")
    limits = real.engine.tyre_usage_limits({"race": "Sao Paulo", "season": 2025})
    assert set(limits["model_max_total_age_laps"]) == {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}


@pytest.mark.parametrize("session_id", ["2024_saopaulo_R", "2026_saopaulo_R", "2026_kualalumpur_R"])
def test_real_wet_new_rule_or_relocated_races_have_explicit_experimental_scope(real, session_id):
    if session_id in {"2026_saopaulo_R", "2026_kualalumpur_R"}:
        # A common-time prefix exposes genuinely lapped rivals. The ordinal
        # simulator must refuse this instead of treating their later laps as known.
        with pytest.raises(ValueError, match="unsupported_lapped_field"):
            real.optimize_time(session_id, "VER", 30)
        assert real.store.history(session_id)["mode"] == "historical_display_only"
        return
    result = real.optimize_time(session_id, "VER", 30)
    assert result["strategy_mode"] == "experimental"
    assert result["warnings"] and result["historical_improvement_verified"] is False


def test_overage_current_tyre_can_be_replaced_immediately(real):
    result = real.optimize_time("2026_azerbaijan_R", "VER", 20)
    assert result["recommended"]["stops"][0]["lap"] == 20


@pytest.mark.parametrize("sid,cap", [("2023_qatar_R", 18), ("2025_qatar_R", 25)])
def test_qatar_official_cap_applies_to_all_rivals_even_in_relaxed_search(real, sid, cap):
    ctx = real._context(sid, 20, "model_best", None, "xgboost")
    for driver, car in ctx.cars.items():
        for _, plan in real._enumerate(ctx, driver, strict=False):
            age, previous = car.tyre_age, 20
            for lap, _ in (*plan, (ctx.total, None)):
                if lap > previous:
                    assert age + lap - previous <= cap
                age, previous = 0, lap


def test_monaco_three_sets_and_red_flag_free_change(real):
    result = real.optimize_time("2025_monaco_R", "VER", 20)
    state = real.engine._state("2025_monaco_R", "VER", 20)
    assert 1 + state["completed_pit_stops"] + len(result["recommended"]["stops"]) >= 3
    red = real.engine.simulate_strategy("2025_bahrain_R", "VER", 20,
        [{"lap": 23, "compound": "HARD"}, {"lap": 40, "compound": "MEDIUM"}],
        scenario={"kind": "RED", "start_lap": 23, "end_lap": 23})
    assert red["stop_details"][0]["extra_loss_s"] == 0
    assert red["stop_details"][1]["extra_loss_s"] > 0


def test_field_tools_round_trip():
    if not list((ROOT / "artifacts").glob("*.joblib")):
        pytest.skip("Build real data/model artifacts before integration tests")
    context = {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20}
    call = service().call_tool
    found = call("optimize_race_time", context)
    assert found["ok"], found["error"]
    best = found["data"]["recommended"]
    replay = call("simulate_field", {**context, "stops": best["stops"]})
    assert replay["ok"], replay["error"]
    assert replay["data"]["selected"]["race_time_from_cutoff_s"] == best["race_time_from_cutoff_s"]
    assert call("optimize_race_time", {**context, "objective": "team"})["error"]["code"] == "invalid_arguments", "team objective was removed"
    assert call("optimize_race_time", {**context, "rival_policy": "oracle"})["error"]["code"] == "invalid_arguments"
    assert call("simulate_field", {**context, "stops": [{"lap": 19, "compound": "HARD"}]})["error"]["code"] == "invalid_state_or_strategy"
    evaluation = TestClient(app).get("/api/evaluation").json()["reports"]
    assert "field_backtest" in evaluation


def test_hindsight_review_prices_slicks_after_a_wet_cutoff():
    # 2022 Singapore: every car is on intermediates at lap 20 and later switches to slicks.
    real = FieldSimulator()
    laps = real.store.laps("2022_singapore_R")
    assert laps.loc[laps["lap"] == 20, "compound"].eq("INTERMEDIATE").all()
    result = real.backtest("2022_singapore_R", 20)
    assert result["simulated"]["cars"] >= 15
