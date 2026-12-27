"""Whole-field Monte Carlo: our finish time with traffic, lap-time error, pit-time variation and
random safety cars / retirements.

Every sample re-runs the same lap-by-lap traffic model as `FieldSimulator._race` (catch-up,
overtaking threshold, SC bunching, no passing under SC/VSC) for every car. What is sampled:

* Lap-time model error for every car from the 2024 residual bank (`ml.residuals`). One sample
  uses one real 2024 race anchor and gives each car a different driver's trajectory from it, so
  race-wide error stays shared. Neutralised laps carry no error: the field runs at the safety
  car's pace.
* Extra pit loss per stop for every car, Normal(0, circuit IQR / 1.349).
* Optional random SC/VSC events and rival retirements from `simulator.incidents` (2022-2024
  rates; the analysed race is excluded). Our car is assumed to finish, as in every comparison.
* Reaction: when a random SC/VSC starts, each car (ours included, for every candidate) decides by
  its own model time whether to stop on that lap. The rule and its margin come from
  `configs/sc_reaction.json`, chosen on real 2022-2024 neutralisations by
  `scripts.sc_reaction_study` (2025 is only a held-out check): bring the next planned stop
  forward, add one extra stop, or stop and re-plan the rest of the race. Without the file only
  the planned stop is moved. Every stint stays within the tyre-age ceiling.

All candidates share every draw of a sample (common random numbers). Rivals keep their
decision-time model-best plans (decision mode only; no hindsight data is read).
The probabilities compare our plans; they are not race-win, position or points probabilities.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from simulator.engine import DRY_COMPOUNDS
from simulator.field import _plan_dicts, _plan_id, _plan_key
from simulator.montecarlo import DEFAULT_SEED, MonteCarlo

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLES = 1000
MIN_SAMPLES, MAX_SAMPLES = 200, 2000
DEFAULT_CANDIDATES = 5
MAX_STOPS_AFTER_REACTION = 3  # two searched stops plus at most one extra under a neutralisation
MOVE_ONLY = {"mode": "move_only", "min_gain_s": 0.0}
REACTION_MODES = ("move_only", "extra_stop", "replan")


def load_reaction(root: Path) -> dict:
    """Calibrated reaction rule; without the file the model only moves planned stops."""
    path = Path(root) / "configs" / "sc_reaction.json"
    if not path.exists():
        return dict(MOVE_ONLY, source="default_move_only_no_calibration_file")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["mode"] not in REACTION_MODES:
        raise ValueError("invalid_sc_reaction: unknown mode in configs/sc_reaction.json")
    return {"mode": data["mode"], "min_gain_s": float(data["min_gain_s"]), "rule": data.get("rule"),
            "source": data.get("source", "configs/sc_reaction.json")}


class FieldMonteCarlo:
    def __init__(self, field, root: Path | None = None):
        self.field = field
        self.engine = field.engine
        self.root = Path(root) if root else ROOT
        self.single = MonteCarlo(self.engine, self.root)  # residual bank and pit-loss sigma
        self._incidents = None
        self.reaction = load_reaction(self.root)

    @property
    def incidents(self):
        if self._incidents is None:
            from simulator.incidents import IncidentModel
            self._incidents = IncidentModel(self.root)
        return self._incidents

    # ------------------------------------------------------------------ plans
    @staticmethod
    def _plan_time(ctx, driver, stops, event_kinds):
        """Pure model time (no traffic) of a plan from the cutoff, as the car itself would judge it."""
        table, cutoff, total = ctx.tables[driver], ctx.cutoff, ctx.total

        def pit_mult(lap):
            kind = event_kinds.get(lap)
            return ctx.sc[kind]["pit_loss_multiplier"] if kind else ctx.pit_mult(lap)

        if not stops:
            return table["cur_pre"][total - cutoff]
        value = table["cur_pre"][stops[0][0] - cutoff]
        for i, (lap, compound) in enumerate(stops):
            end = stops[i + 1][0] if i + 1 < len(stops) else total
            value += ctx.pit_loss * pit_mult(lap) + table["fresh_pre"][compound][lap + 1][end - lap]
        return value

    def _react(self, ctx, driver, plan, events, reaction=None):
        """This car's plan after the sample's neutralisations, judged by its own model time.

        Modes (see `scripts.sc_reaction_study`, which chooses one on 2022-2024 events):
        * move_only  - bring the next planned stop forward to the neutralisation's first lap;
        * extra_stop - move_only, or one extra stop for a fresh set on that lap;
        * replan     - stop on that lap and re-plan the rest of the race (any compound, at most
                       one later stop), or keep the plan.
        A stop that is merely moved only has to be faster; an extra stop or a re-plan has to beat
        the current plan by `min_gain_s`. New stints respect the tyre-age ceiling, the minimum
        stint length and the tyre rules; a car never has more than three stops after the cutoff.
        """
        reaction = self.reaction if reaction is None else reaction
        cache = ctx.__dict__.setdefault("reactions", {})
        stops, added = tuple(plan), False
        for event in events:
            key = (driver, stops, event["start_lap"], event["kind"], reaction["mode"], reaction["min_gain_s"], added)
            if key not in cache:
                if len(cache) > 50000:
                    cache.clear()
                cache[key] = self._react_once(ctx, driver, stops, event["start_lap"], event["kind"], reaction, added)
            new = cache[key]
            added = added or len(new) > len(stops)
            stops = new
        return stops

    def _react_once(self, ctx, driver, stops, lap, kind, reaction, added):
        if any(stop == lap for stop, _ in stops):
            return stops
        stops = list(stops)
        index = next((i for i, (stop, _) in enumerate(stops) if stop >= lap), None)
        previous = (stops[index - 1][0] if index else ctx.cutoff) if index is not None else (stops[-1][0] if stops else ctx.cutoff)
        if previous >= lap:
            return tuple(stops)
        limits, total, kinds = ctx.limits, ctx.total, {lap: kind}
        minimum = self.engine.rules["minimum_future_stint_laps"]
        best_time, best = self._plan_time(ctx, driver, stops, {}), stops
        margin = reaction["min_gain_s"]

        def consider(candidate, handicap):
            nonlocal best_time, best
            value = self._plan_time(ctx, driver, candidate, kinds) + handicap
            if value < best_time:
                best_time, best = value, candidate

        if index is not None:
            compound = stops[index][1]
            stint_end = stops[index + 1][0] if index + 1 < len(stops) else total
            if stint_end - lap <= limits[compound]:  # else the fresh set would pass the tyre-age ceiling
                consider(stops[:index] + [(lap, compound)] + stops[index + 1:], 0.0)
        choices = [c for c in ctx.tables[driver]["fresh_pre"] if limits.get(c) is not None]
        if reaction["mode"] == "extra_stop" and not added and len(stops) < MAX_STOPS_AFTER_REACTION:
            position = len(stops) if index is None else index
            stint_end = stops[index][0] if index is not None else total
            if stint_end - lap >= minimum:
                for compound in choices:
                    if stint_end - lap <= limits[compound]:
                        consider(stops[:position] + [(lap, compound)] + stops[position:], margin)
        elif reaction["mode"] == "replan":
            prefix = [s for s in stops if s[0] < lap]
            room = MAX_STOPS_AFTER_REACTION - len(prefix)
            car, rules = ctx.cars[driver], self.engine.rules
            used = set(car.used) | {car.compound} | {c for _, c in prefix}
            mandatory = set(rules["mandatory_race_compounds"])

            def legal(new):
                compounds = used | set(new)
                dry_ok = getattr(car, "wet_used", False) or (len(compounds & set(DRY_COMPOUNDS)) >= rules["minimum_distinct_compounds"] and bool(compounds & mandatory))
                return dry_ok and 1 + getattr(car, "completed_stops", 0) + len(prefix) + len(new) >= getattr(ctx, "minimum_sets", 1)

            if room >= 1 and total - lap >= minimum:
                for c1 in choices:
                    if total - lap <= limits[c1] and legal((c1,)):
                        consider(prefix + [(lap, c1)], margin)
                    if room < 2:
                        continue
                    for s2 in range(lap + minimum, total - minimum + 1):
                        if s2 - lap > limits[c1]:
                            break
                        for c2 in choices:
                            if total - s2 <= limits[c2] and legal((c1, c2)):
                                consider(prefix + [(lap, c1), (s2, c2)], margin)
        return tuple(best)

    # ------------------------------------------------------------------ arrays
    def _layout(self, ctx, driver, plan, cache):
        key = (driver, plan)
        if key not in cache:
            raw, stop_at = ctx.tables[driver]["raw"], dict(plan)
            values, regime, position, pits = [], [], [], []
            compound = start = None
            stint = 0
            for k, lap in enumerate(range(ctx.cutoff + 1, ctx.total + 1)):
                if lap - 1 in stop_at:
                    compound, start, stint = stop_at[lap - 1], lap, stint + 1
                    pits.append((k, stint - 1, lap - 1))
                values.append(raw["cur"][lap] if start is None else raw[compound][(lap, lap - start + 1)])
                regime.append(stint)
                position.append(k if start is None else lap - start)
            cache[key] = (np.array(values), np.array(regime), np.array(position), pits)
            if len(cache) > 20000:
                cache.clear()
        return cache[key]

    def _arrays(self, ctx, layout, same, fresh, pit_noise, neutralised, pit_kind):
        values, regime, position, pits = layout
        residual = np.where(regime == 0, same[position], fresh[np.maximum(regime - 1, 0), position])
        laps = values + residual
        for k, multiplier in neutralised:
            laps[k] = values[k] * multiplier
        pit = [0.0] * len(values)
        for k, index, stop_lap in pits:
            kind = pit_kind.get(stop_lap)
            factor = ctx.sc[kind]["pit_loss_multiplier"] if kind else 1.0
            pit[k] = max(ctx.pit_loss + pit_noise[index], 0.5 * ctx.pit_loss) * factor
        return laps.tolist(), pit

    # ------------------------------------------------------------------ simulation
    def _simulate(self, ctx, driver, plans, samples, seed, model, calibrated, random_events):
        rng = np.random.default_rng(seed)
        cars = list(ctx.order)
        index = {d: i for i, d in enumerate(cars)}
        rivals = [d for d in cars if d != driver]
        cutoff, total = ctx.cutoff, ctx.total
        laps = total - cutoff
        same, fresh, diagnostics = self.single.bank(model).draw_field(samples, laps, MAX_STOPS_AFTER_REACTION, len(cars), rng, exclude_session=ctx.session_id)
        sigma, sigma_source = self.single._pit_sigma({"race": ctx.race})
        pit_noise = rng.normal(0.0, sigma, size=(samples, len(cars), MAX_STOPS_AFTER_REACTION))
        base_flags = dict(ctx.flags)
        base_neutral = [(lap - cutoff - 1, ctx.pace_mult(lap)) for lap in sorted(base_flags) if cutoff < lap <= total]
        keep = frozenset([driver])
        totals = np.empty((samples, len(plans)))
        traffic = np.empty((samples, len(plans)))
        moved = np.zeros((samples, len(plans)), dtype=bool)
        added = np.zeros((samples, len(plans)), dtype=bool)
        rival_added = np.zeros(samples)
        had_event = np.zeros(samples, dtype=bool)
        had_sc = np.zeros(samples, dtype=bool)
        had_vsc = np.zeros(samples, dtype=bool)
        n_events = np.zeros(samples, dtype=int)
        n_retired = np.zeros(samples, dtype=int)
        layouts: dict = {}
        t0 = ctx.cars[driver].t0
        for s in range(samples):
            events = self.incidents.sample_events(calibrated, rng, cutoff, total, base_flags) if random_events else []
            retire = self.incidents.sample_retirements(calibrated, rng, rivals, cutoff, total) if random_events else {}
            flags, neutral, pit_kind = dict(base_flags), list(base_neutral), dict(base_flags)
            for event in events:
                for item in event["laps"]:
                    flags[item["lap"]] = pit_kind[item["lap"]] = event["kind"]
                    multiplier = item["pace_multiplier"] or ctx.sc[event["kind"]]["pace_multiplier"]
                    neutral.append((item["lap"] - cutoff - 1, multiplier))
            had_event[s] = bool(events)
            had_sc[s] = any(e["kind"] == "SC" for e in events)
            had_vsc[s] = any(e["kind"] == "VSC" for e in events)
            n_events[s] = len(events)
            n_retired[s] = len(retire)
            arrays, plan_now = {}, {}
            for d in rivals:
                plan = self._react(ctx, d, ctx.policy_plans[d], events) if events else ctx.policy_plans[d]
                plan_now[d] = plan
                rival_added[s] += len(plan) > len(ctx.policy_plans[d])
                i = index[d]
                arrays[(d, plan, None)] = self._arrays(ctx, self._layout(ctx, d, plan, layouts), same[s, i], fresh[s, i], pit_noise[s, i], neutral, pit_kind)
            view = SimpleNamespace(
                cars={d: SimpleNamespace(t0=ctx.cars[d].t0, retire_after=retire.get(d)) for d in cars},
                total=total, cutoff=cutoff, flags=flags, arrays=arrays)
            i = index[driver]
            for c, plan in enumerate(plans):
                effective = self._react(ctx, driver, plan, events) if events else plan
                moved[s, c] = effective != plan
                added[s, c] = len(effective) > len(plan)
                key = (driver, effective, None)
                if key not in arrays:
                    arrays[key] = self._arrays(ctx, self._layout(ctx, driver, effective, layouts), same[s, i], fresh[s, i], pit_noise[s, i], neutral, pit_kind)
                race = self.field._race(view, {**plan_now, driver: effective}, keep=keep, detail=False)
                totals[s, c] = race["crossings"][driver][-1] - t0
                traffic[s, c] = race["traffic_loss_s"][driver]
        diagnostics.update(pit_loss_sigma_s=round(sigma, 3), pit_loss_sigma_source=sigma_source)
        outcome = {"totals": totals, "traffic": traffic, "moved": moved, "added": added, "rival_added": rival_added, "had_event": had_event, "had_sc": had_sc,
                   "had_vsc": had_vsc, "n_events": n_events, "n_retired": n_retired}
        return outcome, diagnostics

    @staticmethod
    def _summaries(outcome, plans, labels, deterministic):
        totals, traffic = outcome["totals"], outcome["traffic"]
        fastest = np.argmin(totals, axis=1)
        means = totals.mean(axis=0)
        order = np.argsort(means, kind="stable")
        best = int(order[0])
        events = outcome["had_event"]
        rows = []
        for rank, c in enumerate(order, 1):
            diff = totals[:, c] - totals[:, best]
            rows.append({
                "rank_by_mean": rank, "plan_id": _plan_id(plans[c]), "stops": _plan_dicts(plans[c]), "source": labels[c],
                "deterministic_race_time_from_cutoff_s": round(deterministic[c], 3),
                "mean_race_time_from_cutoff_s": round(float(means[c]), 3),
                "p5_race_time_from_cutoff_s": round(float(np.percentile(totals[:, c], 5)), 3),
                "p50_race_time_from_cutoff_s": round(float(np.percentile(totals[:, c], 50)), 3),
                "p95_race_time_from_cutoff_s": round(float(np.percentile(totals[:, c], 95)), 3),
                "mean_traffic_loss_s": round(float(traffic[:, c].mean()), 3),
                "p95_traffic_loss_s": round(float(np.percentile(traffic[:, c], 95)), 3),
                "probability_fastest_among_candidates": round(float(np.mean(fastest == c)), 4),
                "mean_delta_vs_best_s": round(float(diff.mean()), 3),
                "p5_delta_vs_best_s": round(float(np.percentile(diff, 5)), 3),
                "p95_delta_vs_best_s": round(float(np.percentile(diff, 95)), 3),
                "probability_best_plan_faster_than_this": None if c == best else round(float(np.mean(diff > 0)), 4),
                "mean_delta_vs_best_with_events_s": round(float(diff[events].mean()), 3) if events.any() else None,
                "mean_delta_vs_best_without_events_s": round(float(diff[~events].mean()), 3) if (~events).any() else None,
                "stop_moved_by_neutralisation_share": round(float(outcome["moved"][:, c].mean()), 4),
                "stop_added_by_neutralisation_share": round(float(outcome["added"][:, c].mean()), 4),
            })
        return rows

    @staticmethod
    def _merge(a, b):
        return {key: np.concatenate([a[key], b[key]]) for key in a}

    # ------------------------------------------------------------------ public
    def run(self, session_id, driver, as_of_lap, scenario=None, model="xgboost", samples=DEFAULT_SAMPLES,
            seed=DEFAULT_SEED, candidates=DEFAULT_CANDIDATES, random_events=True):
        started = time.perf_counter()
        if not isinstance(samples, int) or isinstance(samples, bool) or not MIN_SAMPLES <= samples <= MAX_SAMPLES:
            raise ValueError(f"samples must be an integer from {MIN_SAMPLES} through {MAX_SAMPLES}")
        if not isinstance(candidates, int) or isinstance(candidates, bool) or not 2 <= candidates <= 6:
            raise ValueError("candidates must be an integer from 2 through 6")
        self.single.bank(model)  # fail closed before any computation when an artifact is missing
        if random_events:
            self.incidents
        deterministic = self.field.optimize_time(session_id, driver, as_of_lap, "model_best", scenario, model, detail=False)
        state = self.engine._state(session_id, driver, as_of_lap)
        scenario = self.engine._scenario(state, scenario)
        ctx = self.field._context(session_id, as_of_lap, "model_best", scenario, model, anchor_driver=driver)
        plans, labels, det = [], [], []

        def add(item, label):
            key = _plan_key(item["stops"])
            if key not in plans:
                plans.append(key)
                labels.append(label)
                det.append(float(item["race_time_from_cutoff_s"]))

        for item in deterministic["top_plans"][:candidates]:
            add(item, "time_search_with_traffic")
        references = deterministic["references"]
        add(references["time_best"], "single_car_time_best")
        if "baseline_s0" in references:
            add(references["baseline_s0"], "baseline_s0")
        calibrated = self.incidents.calibrate(ctx.race, exclude_session=session_id) if random_events else None
        outcome, diagnostics = self._simulate(ctx, driver, plans, samples, seed, model, calibrated, random_events)
        summary = self._summaries(outcome, plans, labels, det)
        extra, _ = self._simulate(ctx, driver, plans, samples, seed + 1, model, calibrated, random_events)
        pooled = self._merge(outcome, extra)
        check = {r["plan_id"]: r for r in self._summaries(pooled, plans, labels, det)}
        top3 = [r["plan_id"] for r in summary[:3]]
        check_top3 = sorted(check, key=lambda pid: check[pid]["rank_by_mean"])[:3]
        prob_change = max(abs(r["probability_fastest_among_candidates"] - check[r["plan_id"]]["probability_fastest_among_candidates"]) for r in summary)
        delta_changes = [(abs(r["mean_delta_vs_best_s"] - check[r["plan_id"]]["mean_delta_vs_best_s"]),
                          max(0.5, 0.05 * abs(r["mean_delta_vs_best_s"]))) for r in summary]
        stable = top3 == check_top3 and prob_change <= 0.03 and all(change <= limit for change, limit in delta_changes)
        best, second = summary[0], summary[1] if len(summary) > 1 else None
        p_best_vs_second = second["probability_best_plan_faster_than_this"] if second else None
        clear = bool(stable and p_best_vs_second is not None and p_best_vs_second >= 0.9)
        recommended = deterministic["recommended"]["plan_id"]
        events = outcome["had_event"]
        by_subset = {}
        for name, mask in (("with_events", events), ("without_events", ~events)):
            if mask.any():
                means = outcome["totals"][mask].mean(axis=0)
                by_subset[name] = {"samples": int(mask.sum()), "best_plan_id": _plan_id(plans[int(np.argmin(means))]),
                                   "best_stops": _plan_dicts(plans[int(np.argmin(means))])}
        warnings = ["Probabilities compare our candidate plans under these assumptions; they are not race-win, position or points probabilities."]
        if ctx.strategy_mode == "experimental":
            warnings.append("experimental_scope: residuals and incident rates come from dry 2022-2024 races; uncertainty for wet, red-flag or 2026 races is underestimated.")
        if ctx.excluded_cars:
            warnings.append("incomplete_field: cars with stale timing or unknown replacement tyres are excluded, as in the deterministic search.")
        if not stable:
            warnings.append("unstable: doubling the samples changed the order or the probabilities; treat the ranking as uncertain.")
        if random_events and calibrated and not calibrated["circuit_known"]:
            warnings.append("new_circuit: no 2022-2024 incident history here; the average circuit factor 1.0 is used.")
        incident = self.incidents.summary(calibrated, ctx.cutoff, ctx.total) if random_events else None
        key = json.dumps({"scenario": scenario, "samples": samples, "seed": seed, "plans": [_plan_id(p) for p in plans], "random_events": random_events}, sort_keys=True)
        assumptions = [
            "每次抽樣都用和「算出完賽最快的辦法」相同的全場逐圈交通規則重跑所有車：追上前車要快超過門檻才超車，否則跟車；SC 從第二圈起收攏車距；SC／VSC 期間不能超車。",
            "每台車的圈速誤差取自 2024 年同一場、同一決策圈的真實模型誤差軌跡（2022–2023 年模型；每台車用不同車手的軌跡），保留全場共同的誤差；安全車與 VSC 圈不加誤差。",
            f"每台車每次進站的額外損失 ~ 常態分布（標準差 {diagnostics['pit_loss_sigma_s']} 秒；{diagnostics['pit_loss_sigma_source']}）。",
            "對手照決策當下各自模型最快的辦法跑，不會因應我方改變；只有遇到 SC／VSC 時，每台車（含我方）若把下一次進站提早到那一圈比較快，就提早進站"
            + {"move_only": "；不會多停一次。",
               "extra_stop": f"；若在那一圈多停一次換新胎、照自己的模型時間至少快 {self.reaction['min_gain_s']:g} 秒，也會多停一次（每台車每次抽樣最多一次）。",
               "replan": f"；若在那一圈進站並重新安排之後的進站（可換配方、可多停一次），照自己的模型時間至少快 {self.reaction['min_gain_s']:g} 秒，就改用新的安排。"}[self.reaction["mode"]]
            + ("" if self.reaction["mode"] == "move_only" else "這條反應規則與門檻由 2022–2024 真實安全車事件校正。"),
            "所有候選方案在同一次抽樣裡共用同一組誤差、進站時間、安全車與退賽（共同亂數），所以差別只來自方案本身。",
        ]
        if random_events:
            assumptions.append("隨機 SC／VSC 與退賽的機率來自 2022–2024 年真實紀錄（分析的這場不算在內），依比賽進度分三段、乘上賽道係數；每次事件整段抽一個真實事件的長度與逐圈慢速倍率。不抽紅旗；退賽與安全車分開抽，沒有建模兩者的關聯。我方車假設完賽。")
        else:
            assumptions.append("這次沒有抽隨機安全車與退賽；只有使用者指定或當下延續中的旗號。")
        return {
            "session_id": session_id, "driver": driver, "data_cutoff_lap": as_of_lap,
            "data_cutoff_time_s": deterministic.get("data_cutoff_time_s"), "decision_context": deterministic.get("decision_context"),
            "current_flag": deterministic.get("current_flag"), "mode": "decision_time", "rival_policy": "model_best",
            "method": "field_residual_bootstrap_with_traffic_and_random_incidents_common_random_numbers",
            "samples": samples, "seed": seed, "random_events": random_events, "candidates": summary,
            "best_plan_id": best["plan_id"], "deterministic_best_plan_id": recommended,
            "best_matches_deterministic": best["plan_id"] == recommended,
            "probability_best_faster_than_second": p_best_vs_second,
            "ranking_status": "clear" if clear else "uncertain",
            "ranking_message": ("在所列假設下，最佳方案比第二名快的模擬機率至少 90%，且抽樣加倍後排序不變。" if clear
                                else "前兩名的模擬機率差距不夠大，或抽樣加倍後排序有變；不足以明確排序。"),
            "stability": {"check_samples": 2 * samples, "check_seed": seed + 1, "same_top3_order": top3 == check_top3,
                          "max_probability_change": round(prob_change, 4),
                          "max_mean_delta_change_s": round(max(change for change, _ in delta_changes), 3), "stable": stable,
                          "rule": "pool an independent run of the same size (seed + 1); same top-3 order, probability change <= 0.03, each mean delta change <= max(0.5 s, 5% of that delta)"},
            "events": {"share_samples_with_event": round(float(events.mean()), 4),
                       "share_samples_with_sc": round(float(outcome["had_sc"].mean()), 4),
                       "share_samples_with_vsc": round(float(outcome["had_vsc"].mean()), 4),
                       "mean_events_per_sample": round(float(outcome["n_events"].mean()), 3),
                       "mean_rival_retirements_per_sample": round(float(outcome["n_retired"].mean()), 3),
                       "mean_rival_extra_stops_per_sample": round(float(outcome["rival_added"].mean()), 3),
                       **{f"best_{name}": value for name, value in by_subset.items()}},
            "incident_model": incident,
            "safety_car_reaction": {"move_next_stop": True, **self.reaction},
            "sampling": {**diagnostics, "leakage_rule": "the analysed race's own residual trajectories and incident records are excluded",
                         "residual_bank": {k: self.single.bank(model).info.get(k) for k in ("sha256", "fit_seasons", "residual_season", "test_season_used", "xgboost_mae_s")},
                         "cars": len(ctx.cars)},
            "deterministic_reference": {"recommended_plan_id": recommended, "recommended_stops": deterministic["recommended"]["stops"],
                                        "race_time_from_cutoff_s": deterministic["recommended"]["race_time_from_cutoff_s"],
                                        "ranking_status": deterministic["ranking_status"]},
            "probability_meaning": "「方案 A 比 B 快」的模擬機率，含全場交通、圈速誤差、進站時間變動" + ("與隨機安全車／退賽" if random_events else "") + "；不是勝率、名次或積分機率。",
            "model": model, "model_version": deterministic.get("model_version"), "rules_version": deterministic.get("rules_version"),
            "field_version": deterministic.get("field_version"), "strategy_mode": ctx.strategy_mode,
            "scenario": scenario, "scenario_id": "fieldmc-" + hashlib.sha256(key.encode()).hexdigest()[:10],
            "units": {"time": "s", "probability": "fraction_0_1", "stop_lap": "end of completed lap",
                      "race_time_from_cutoff_s": "s from our cutoff lap to the flag"},
            "assumptions": assumptions, "warnings": warnings + deterministic.get("warnings", []),
            "historical_improvement_verified": False,
            "elapsed_s": round(time.perf_counter() - started, 3),
        }
