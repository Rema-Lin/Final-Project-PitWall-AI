"""Whole-field Monte Carlo (traffic, random safety cars and retirements) on real data."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from agents.service import PitWallService
from simulator.field_montecarlo import MAX_STOPS_AFTER_REACTION, MOVE_ONLY, FieldMonteCarlo
from simulator.incidents import IncidentModel

CTX = {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20}


@pytest.fixture(scope="module")
def service():
    return PitWallService()


@pytest.fixture(scope="module")
def result(service):
    output = service.call_tool("run_field_monte_carlo", {**CTX, "samples": 300})
    assert output["ok"], output["error"]
    return output["data"]


def test_detail_free_race_is_identical_to_the_display_race(service):
    """The Monte Carlo fast path must not change a single crossing, retirement or traffic second."""
    field = service.field
    ctx = field._context(CTX["session_id"], CTX["as_of_lap"], "model_best", None, "xgboost", anchor_driver="VER")
    rng = np.random.default_rng(3)
    drivers = list(ctx.cars)
    for trial in range(6):
        flags = dict(ctx.flags)
        start = int(rng.integers(ctx.cutoff + 1, ctx.total - 4))
        flags.update({lap: ("SC" if trial % 2 else "VSC") for lap in range(start, start + 3)})
        retire = {str(d): int(rng.integers(ctx.cutoff, ctx.total)) for d in rng.choice(drivers, size=3, replace=False)}
        arrays = {}
        for d in drivers:
            base, pit = field._arrays(ctx, d, ctx.policy_plans[d])
            arrays[(d, ctx.policy_plans[d], None)] = ([x + float(rng.normal(0, 1.5)) for x in base], pit)
        view = SimpleNamespace(cars={d: SimpleNamespace(t0=ctx.cars[d].t0, retire_after=retire.get(d)) for d in drivers},
                               total=ctx.total, cutoff=ctx.cutoff, flags=flags, arrays=arrays)
        full = field._race(view, ctx.policy_plans, keep=frozenset(["VER"]))
        fast = field._race(view, ctx.policy_plans, keep=frozenset(["VER"]), detail=False)
        assert fast["finish"] == full["finish"] and fast["retired"] == full["retired"]
        for d in drivers:
            assert fast["crossings"][d][-1] == full["crossings"][d][-1]
            assert fast["traffic_loss_s"][d] == full["traffic_loss_s"][d]


def test_without_noise_or_events_the_simulation_equals_the_traffic_search(service, monkeypatch):
    scenario = {"kind": "SC", "start_lap": 25, "end_lap": 27}
    mc = FieldMonteCarlo(service.field)
    bank = mc.single.bank("xgboost")
    monkeypatch.setattr(bank, "draw_field", lambda samples, laps, stints, cars, rng, exclude_session=None: (
        np.zeros((samples, cars, laps)), np.zeros((samples, cars, max(stints, 1), laps)), {"worlds_used": 0}))
    monkeypatch.setattr(mc.single, "_pit_sigma", lambda state: (1e-12, "test"))
    quiet = mc.run(**CTX, samples=200, random_events=False, scenario=scenario)
    reference = service.field.optimize_time(**CTX, scenario=scenario)
    for c in quiet["candidates"]:
        assert c["mean_race_time_from_cutoff_s"] == pytest.approx(c["deterministic_race_time_from_cutoff_s"], abs=1e-3)
        assert c["p5_race_time_from_cutoff_s"] == pytest.approx(c["p95_race_time_from_cutoff_s"], abs=1e-3)
    top = next(c for c in quiet["candidates"] if c["plan_id"] == reference["recommended"]["plan_id"])
    assert top["mean_race_time_from_cutoff_s"] == pytest.approx(reference["recommended"]["race_time_from_cutoff_s"], abs=1e-3)
    assert top["mean_traffic_loss_s"] == pytest.approx(reference["recommended"]["traffic_loss_s"], abs=1e-3)


def test_candidates_probabilities_and_events_are_consistent(result):
    candidates = result["candidates"]
    assert 2 <= len(candidates) <= 8 and result["samples"] == 300 and result["random_events"] is True
    assert sum(c["probability_fastest_among_candidates"] for c in candidates) == pytest.approx(1.0, abs=1e-6)
    means = [c["mean_race_time_from_cutoff_s"] for c in candidates]
    assert means == sorted(means)
    for c in candidates:
        assert c["p5_race_time_from_cutoff_s"] <= c["p50_race_time_from_cutoff_s"] <= c["p95_race_time_from_cutoff_s"]
        assert c["mean_traffic_loss_s"] >= 0 and 0 <= c["stop_moved_by_neutralisation_share"] <= 1
    assert candidates[0]["probability_best_plan_faster_than_this"] is None
    assert result["deterministic_reference"]["recommended_plan_id"] in {c["plan_id"] for c in candidates}
    events = result["events"]
    assert 0 < events["share_samples_with_event"] < 1, "random SC/VSC must occur in some samples, not all"
    assert events["mean_rival_retirements_per_sample"] > 0
    assert "不是勝率" in result["probability_meaning"] and result["mode"] == "decision_time"
    assert result["stability"]["check_samples"] == 600
    incident = result["incident_model"]
    assert incident["fit_seasons"] == [2022, 2023, 2024] and 0 < incident["probability_at_least_one_event_if_green"] < 1
    assert result["sampling"]["leakage_rule"].startswith("the analysed race")


def test_same_seed_reproduces_and_events_toggle_off(service, result):
    again = service.call_tool("run_field_monte_carlo", {**CTX, "samples": 300})["data"]
    assert again["candidates"] == result["candidates"]
    quiet = service.call_tool("run_field_monte_carlo", {**CTX, "samples": 200, "random_events": False})["data"]
    assert quiet["events"]["share_samples_with_event"] == 0 and quiet["incident_model"] is None
    assert all(c["stop_moved_by_neutralisation_share"] == 0 for c in quiet["candidates"])


def test_safety_car_reaction_moves_only_a_faster_legal_next_stop(service):
    field = service.field
    ctx = field._context(CTX["session_id"], CTX["as_of_lap"], "model_best", None, "xgboost", anchor_driver="VER")
    mc = FieldMonteCarlo(field)
    mc.reaction = dict(MOVE_ONLY)  # the uncalibrated fallback: only a planned stop moves
    checked = 0
    for driver, plan in ctx.policy_plans.items():
        if not plan:
            assert mc._react(ctx, driver, plan, [{"kind": "SC", "start_lap": ctx.cutoff + 2}]) == plan, "no extra stop"
            continue
        lap = plan[0][0] - 3
        if lap <= ctx.cutoff:
            continue
        moved = ((lap, plan[0][1]),) + tuple(plan[1:])
        end = plan[1][0] if len(plan) > 1 else ctx.total
        legal = end - lap <= ctx.limits[plan[0][1]]
        faster = mc._plan_time(ctx, driver, moved, {lap: "SC"}) < mc._plan_time(ctx, driver, plan, {})
        assert mc._react(ctx, driver, plan, [{"kind": "SC", "start_lap": lap}]) == (moved if legal and faster else tuple(plan))
        checked += 1
    assert checked >= 3
    driver, plan = next((d, p) for d, p in ctx.policy_plans.items() if p and p[0][0] > ctx.cutoff + 3)
    assert mc._react(ctx, driver, plan, [{"kind": "SC", "start_lap": plan[-1][0] + 1}]) == tuple(plan), "stop already made"
    saved = dict(ctx.limits)
    try:
        ctx.limits.update({c: 1 for c in ctx.limits})
        assert mc._react(ctx, driver, plan, [{"kind": "SC", "start_lap": plan[0][0] - 2}]) == tuple(plan), "tyre ceiling"
    finally:
        ctx.limits.clear()
        ctx.limits.update(saved)


def test_extra_stop_and_replan_reactions_are_faster_legal_and_bounded(service):
    """Whatever the rule, a changed plan stops on the event lap, beats the old plan by the margin on
    the car's own model time, respects tyre ceilings and never exceeds three stops."""
    field = service.field
    ctx = field._context(CTX["session_id"], CTX["as_of_lap"], "model_best", None, "xgboost", anchor_driver="VER")
    mc = FieldMonteCarlo(field)
    changed = {"extra_stop": 0, "replan": 0}
    for mode in changed:
        for margin in (0.0, 6.0):
            rule = {"mode": mode, "min_gain_s": margin}
            for driver, plan in ctx.policy_plans.items():
                for lap in range(ctx.cutoff + 1, ctx.total - 2, 4):
                    event = {"kind": "SC", "start_lap": lap}
                    reacted = mc._react(ctx, driver, plan, [event], reaction=rule)
                    baseline = mc._react(ctx, driver, plan, [event], reaction=MOVE_ONLY)
                    if reacted == tuple(plan):
                        continue
                    assert lap in dict(reacted) and len(reacted) <= MAX_STOPS_AFTER_REACTION
                    assert [s for s in reacted if s[0] < lap] == [s for s in plan if s[0] < lap], "earlier stops are kept"
                    gain = mc._plan_time(ctx, driver, plan, {}) - mc._plan_time(ctx, driver, reacted, {lap: "SC"})
                    assert gain > 0
                    for (stop, compound), end in zip(reacted, [s[0] for s in reacted[1:]] + [ctx.total]):
                        assert stop < lap or end - stop <= ctx.limits[compound]
                    if reacted != baseline:
                        assert gain > margin, "anything beyond moving the planned stop must clear the margin"
                        changed[mode] += 1
    assert changed["replan"] > 0, "the re-plan rule must do something on a real field"
    driver, plan = next(iter(ctx.policy_plans.items()))
    event = [{"kind": "SC", "start_lap": ctx.cutoff + 3}]
    for mode in changed:
        assert mc._react(ctx, driver, plan, event, reaction={"mode": mode, "min_gain_s": 1e9}) == mc._react(ctx, driver, plan, event, reaction=MOVE_ONLY)
    twice = [{"kind": "SC", "start_lap": ctx.cutoff + 3}, {"kind": "VSC", "start_lap": ctx.cutoff + 12}]
    for driver, plan in ctx.policy_plans.items():
        assert len(mc._react(ctx, driver, plan, twice, reaction={"mode": "replan", "min_gain_s": 0.0})) <= MAX_STOPS_AFTER_REACTION
        assert len(mc._react(ctx, driver, plan, twice, reaction={"mode": "extra_stop", "min_gain_s": 0.0})) <= len(plan) + 1


def test_reaction_rule_is_chosen_on_development_events_only(result):
    from simulator.incidents import ROOT
    config = json.loads((ROOT / "configs" / "sc_reaction.json").read_text(encoding="utf-8"))
    report = json.loads((ROOT / "reports" / "sc_reaction" / "sc_reaction.json").read_text(encoding="utf-8"))
    assert config["selected_on_seasons"] == [2022, 2023, 2024] and config["rule"] == report["chosen_rule"]
    development = {name: block["all"]["agreement"] for name, block in report["development_2022_2024"].items()}
    assert development[report["chosen_rule"]] == max(development.values())
    assert report["held_out_2025"][report["chosen_rule"]]["all"]["cars"] > 100
    reaction = result["safety_car_reaction"]
    assert reaction["mode"] == config["mode"] and reaction["min_gain_s"] == config["min_gain_s"]
    for c in result["candidates"]:
        assert 0 <= c["stop_added_by_neutralisation_share"] <= c["stop_moved_by_neutralisation_share"] <= 1


def test_retirement_rate_weighting_is_chosen_inside_development_seasons():
    from ml.incidents import RETIREMENT_SCHEMES, retirement_hazard
    from simulator.incidents import ROOT
    report = json.loads((ROOT / "reports" / "incidents" / "incidents.json").read_text(encoding="utf-8"))
    selection = report["retirement_selection_on_development_seasons"]
    assert set(selection["folds"]) == {"2023", "2024"}, "2025 never scores a candidate"
    assert selection["chosen"] == min(RETIREMENT_SCHEMES, key=lambda name: selection["total_deviance"][name])
    first = selection["folds"]["2023"]["schemes"]
    assert len({row["hazard_per_car_lap"] for row in first.values()}) == 1 and not selection["folds"]["2023"]["informative"]
    model = IncidentModel()
    assert model.retirement_scheme == selection["chosen"] == model.bank["retirement_scheme"]
    records = model.bank["races"]
    calibrated = model.calibrate("Bahrain", exclude_session="2024_bahrain_R")
    kept = [r for r in records if r["session_id"] != "2024_bahrain_R"]
    assert calibrated["retirement_hazard_per_car_lap"] == pytest.approx(retirement_hazard(kept, selection["chosen"]), abs=1e-6)
    pooled = sum(len(r["retirements"]) for r in records) / sum(r["dry_car_laps"] for r in records)
    assert retirement_hazard(records, "pooled") == pytest.approx(pooled)
    latest = [r for r in records if r["season"] == 2024]
    assert retirement_hazard(records, "latest_season") == pytest.approx(sum(len(r["retirements"]) for r in latest) / sum(r["dry_car_laps"] for r in latest))
    assert retirement_hazard(records, "latest_season") < retirement_hazard(records, "half_life_1") < pooled


def test_incident_sampler_follows_the_bank_definitions():
    model = IncidentModel()
    calibrated = dict(model.calibrate("Bahrain", exclude_session="2024_bahrain_R"))
    assert calibrated["excluded_session"] == "2024_bahrain_R"
    assert calibrated["sessions"] == len(model.bank["races"]) - 1
    assert all(r["season"] in (2022, 2023, 2024) for r in model.bank["races"]), "2025 is held out"
    rng = np.random.default_rng(1)
    calibrated["hazard_by_third"] = [1.0, 1.0, 1.0]  # force an event on every lap that can start one
    fixed = {30: "SC", 31: "SC"}
    for _ in range(50):
        events = model.sample_events(calibrated, rng, 20, 57, fixed)
        assert events[0]["start_lap"] == 21, "the cutoff lap was green, so the next lap can start an event"
        laps = [item["lap"] for e in events for item in e["laps"]]
        assert not set(laps) & set(fixed), "random events never overwrite fixed laps"
        assert all(20 < lap <= 57 for lap in laps)
        for a, b in zip(events, events[1:]):
            assert b["start_lap"] >= a["laps"][-1]["lap"] + 2, "an event needs a green lap before it"
            assert b["start_lap"] - 1 not in fixed
    assert all(e["start_lap"] > 23 for e in model.sample_events(calibrated, rng, 20, 57, {20: "SC", 21: "SC", 22: "SC"}))
    retired = model.sample_retirements({"retirement_hazard_per_car_lap": 1.0}, rng, ["AAA", "BBB"], 20, 57)
    assert retired == {"AAA": 20, "BBB": 20}, "hazard 1 retires during the first future lap"


def test_incident_report_keeps_2025_out_of_model_choice():
    from simulator.incidents import ROOT
    report = json.loads((ROOT / "reports" / "incidents" / "incidents.json").read_text(encoding="utf-8"))
    selection = report["selection_on_development_seasons"]
    assert set(next(iter(selection.values()))["by_held_out_season"]) == {"2022", "2023", "2024"}
    assert report["chosen_variant"] == min(selection, key=lambda v: selection[v]["leave_one_season_out_deviance"])
    assert report["held_out_2025"][report["chosen_variant"]]["sessions"] >= 20


def test_field_monte_carlo_arguments_fail_closed_and_api(service):
    for bad in ({"samples": 100}, {"samples": 5000}, {"random_events": "yes"}, {"rival_policy": "actual"}, {"candidates": 1}):
        out = service.call_tool("run_field_monte_carlo", {**CTX, **bad})
        assert not out["ok"] and out["error"]["code"] == "invalid_arguments", bad
    from fastapi.testclient import TestClient
    from backend.app import app
    client = TestClient(app)
    response = client.post("/api/field/montecarlo", json={**CTX, "samples": 200, "random_events": False})
    assert response.status_code == 200, response.text
    assert response.json()["tool"] == "run_field_monte_carlo" and response.json()["data"]["samples"] == 200
    assert client.post("/api/field/montecarlo", json={**CTX, "samples": 100}).status_code == 422
    assert client.post("/api/field/montecarlo", json={**CTX, "random_events": "yes"}).status_code == 422
    assert client.get("/static/field_montecarlo.js").status_code == 200
