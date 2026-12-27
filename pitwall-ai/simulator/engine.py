"""Compare bounded dry-race strategies under explicit, frozen assumptions.

A stop at lap L is charged once at END of L. Its fresh tyres first run lap
L+1, at age 1. The decision is after as_of_lap; a stop there means pit now.
No historical record after the decision is requested by this module.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from data_pipeline.tracks import track_key
from data_pipeline.strategy_scope import event_rule
from data_pipeline.decision import continuation_flags

ROOT = Path(__file__).resolve().parents[1]
RULES_PATH = ROOT / "configs" / "rules_dry.json"
DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
COMPOUNDS = (*DRY_COMPOUNDS, "INTERMEDIATE", "WET")


def candidate_compounds(state):
    return ("INTERMEDIATE", "WET") if state.get("wet_reference") or state.get("compound") in ("INTERMEDIATE", "WET") else DRY_COMPOUNDS


class StrategyEngine:
    def __init__(self, store=None, models=None):
        if store is None:
            from data_pipeline.store import RaceStore
            store = RaceStore()
        if models is None:
            from ml.models import PaceModels
            models = PaceModels()
        self.store = store
        self.models = models
        self.rules = json.loads(RULES_PATH.read_text(encoding="utf-8"))

    def _state(self, session_id, driver, as_of_lap):
        if isinstance(as_of_lap, bool) or not isinstance(as_of_lap, int):
            raise ValueError("as_of_lap must be an integer completed lap")
        state = dict(self.store.state(session_id, driver, as_of_lap))
        state.update(session_id=session_id, driver=driver, as_of_lap=as_of_lap)
        season = int(state["season"])
        if (season not in self.rules["seasons"] or track_key(state["race"]) not in self.rules["races"]) and state.get("strategy_mode") != "experimental":
            raise ValueError("unsupported_rules: no verified rules or explicit experimental scope")
        if state.get("compound") not in COMPOUNDS:
            raise ValueError("unsupported_conditions: wet or unknown compound")
        if (state.get("used_wet_tyres") or state.get("red_flag_seen")) and state.get("strategy_mode") != "experimental":
            raise ValueError("unsupported_conditions: wet-tyre history or red-flag exception needs a separate rule/simulation implementation")
        if state.get("pit_in"):
            raise ValueError("pit_transition_state: choose the following completed lap")
        if as_of_lap < 1 or as_of_lap >= int(state["total_laps"]):
            raise ValueError("as_of_lap must be before the finish")
        pace = float(state["recent_pace_s"])
        if not math.isfinite(pace) or pace <= 0:
            raise ValueError("insufficient_data: no usable prior pace")
        state["recent_pace_s"] = pace
        return state

    def _rules_version(self, state):
        return f"{state['season']}-{track_key(state['race'])}-{self.rules['version']}"

    def _scenario(self, state, scenario):
        if scenario is None:
            return None
        if not isinstance(scenario, dict) or scenario.get("kind") not in ("SC", "VSC", "RED"):
            raise ValueError("scenario must have kind SC, VSC or RED")
        start, end = scenario.get("start_lap"), scenario.get("end_lap")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (start, end)):
            raise ValueError("scenario start/end laps must be integers")
        if not state["as_of_lap"] <= start <= end <= int(state["total_laps"]):
            raise ValueError("scenario must be at/after cutoff and within race")
        return {"kind": scenario["kind"], "start_lap": start, "end_lap": end}

    def _validate_stops(self, state, stops, check_compounds=True):
        if not isinstance(stops, list) or len(stops) > 2:
            raise ValueError("stops must be a list containing at most two stops")
        cutoff, finish = state["as_of_lap"], int(state["total_laps"])
        checked = []
        previous = None
        for stop in stops:
            if not isinstance(stop, dict) or set(stop) != {"lap", "compound"}:
                raise ValueError("each stop requires exactly lap and compound")
            lap, compound = stop["lap"], stop["compound"]
            if isinstance(lap, bool) or not isinstance(lap, int):
                raise ValueError("stop lap must be an integer")
            if compound not in candidate_compounds(state):
                raise ValueError("unsupported_weather_strategy: 選擇符合當下乾濕條件的輪胎；天氣維持決策圈假設")
            if not cutoff <= lap < finish:
                raise ValueError("stop outside remaining race; replacement tyres must complete at least one lap")
            if previous is not None and lap <= previous:
                raise ValueError("future stops must be strictly increasing")
            checked.append({"lap": lap, "compound": compound})
            previous = lap
        used = set(state.get("used_compounds", [])) | {state["compound"]}
        used.update(s["compound"] for s in checked)
        if check_compounds:
            if not state.get("used_wet_tyres") and len(used & set(COMPOUNDS)) < self.rules["minimum_distinct_compounds"]:
                raise ValueError("illegal_strategy: two distinct dry compounds required, including history")
            if not state.get("used_wet_tyres") and not used.intersection(self.rules["mandatory_race_compounds"]):
                raise ValueError("illegal_strategy: a mandatory MEDIUM/HARD compound is required")
            if 1 + state.get("completed_pit_stops", 0) + len(checked) < event_rule(state).get("minimum_sets", 1):
                raise ValueError("illegal_strategy: this event requires at least three tyre sets")
        self._check_tyre_ages(state, checked)
        return checked

    def tyre_usage_limits(self, state):
        support = self._metadata().get("tyre_age_support", {})
        track = track_key(state["race"])
        ranges = support.get("by_race", {}).get(track, {})
        if not ranges and int(state["season"]) >= 2026:
            ranges = support.get("by_race", {}).get("spain", {}) if track == "barcelona" else support.get("pooled", {})
        if not all(isinstance(ranges.get(c, {}).get("max_total_age_laps"), (int, float))
                   and math.isfinite(ranges[c]["max_total_age_laps"]) and ranges[c]["max_total_age_laps"] >= 1 for c in DRY_COMPOUNDS):
            raise ValueError("tyre_support_unavailable: refresh development-only tyre metadata before strategy prediction")
        return {"official_max_total_age_laps": event_rule(state).get("max_tyre_age", self.rules["official_max_total_age_laps"]),
                "model_max_total_age_laps": {**{c: int(ranges[c]["max_total_age_laps"]) for c in DRY_COMPOUNDS}, "INTERMEDIATE": 60, "WET": 60},
                "wet_age_limit_note": "60 圈為實驗搜尋邊界，不是輪胎安全壽命或經驗證模型上限。",
                "development_sessions": support.get("source_sessions", []),
                "kind": "model_domain_not_sporting_or_safety_limit",
                "rule_source": event_rule(state).get("source") or self.rules["sources"].get(str(state["season"]), "experimental: dry-rule assumptions, unverified season"),
                "event_source": self.rules["event_sources"].get(track, {}).get(str(state["season"]))}

    def _check_tyre_ages(self, state, stops, last_lap=None):
        limits = self.tyre_usage_limits(state)
        compound, age, previous = state["compound"], int(state["tyre_age"]), state["as_of_lap"]
        finish = last_lap if last_lap is not None else int(state["total_laps"])
        for boundary in [*stops, {"lap": finish, "compound": None}]:
            end = boundary["lap"]
            age += end - previous
            if end > previous:
                maximum = limits["model_max_total_age_laps"][compound]
                if age > maximum:
                    raise ValueError(f"unsupported_tyre_age: {compound} total age {age} exceeds model limit {maximum}; 這套輪胎超過模型學過的使用圈數，請提早換胎或增加一次換胎。這不是 FIA 的輪胎壽命規定。")
                official = limits["official_max_total_age_laps"]
                if official is not None and age > official:
                    raise ValueError("illegal_tyre_age: event-specific official tyre-set age limit exceeded")
            compound, age, previous = boundary["compound"], 0, end

    @staticmethod
    def _plan_id(stops):
        key = json.dumps(stops, sort_keys=True, separators=(",", ":"))
        return "plan-" + hashlib.sha256(key.encode()).hexdigest()[:10]

    def _rows(self, state, stops, last_lap=None):
        cutoff = state["as_of_lap"]
        compound, age, stint = state["compound"], int(state["tyre_age"]), int(state.get("stint", 1))
        first_stint = stint
        # The frozen pace was set on the cutoff tyres; the model needs them to price a fresh set.
        reference = {"reference_compound": state.get("reference_compound") or state["compound"],
                     "reference_tyre_age": state.get("reference_tyre_age", state["tyre_age"])}
        stop_map = {s["lap"]: s["compound"] for s in stops}
        rows = []
        for lap in range(cutoff + 1, (last_lap or int(state["total_laps"])) + 1):
            if lap - 1 in stop_map:
                compound, age, stint = stop_map[lap - 1], 0, stint + 1
            age += 1
            row = dict(state)
            row.update(reference, lap=lap, compound=compound, tyre_age=age, stint=stint,
                       laps_ahead=lap - cutoff, new_set=float(stint != first_stint),
                       progress=lap / int(state["total_laps"]),
                       race_progress=lap / int(state["total_laps"]), lap_number=lap)
            # prior pace and weather remain frozen: never recursively use actual future laps.
            rows.append(row)
        return rows

    @staticmethod
    def _key(row):
        return (row["lap"], row["compound"], row["tyre_age"], row["stint"])

    def _predict_cache(self, state, plans, model):
        rows = {}
        for stops in plans:
            for row in self._rows(state, stops):
                rows.setdefault(self._key(row), row)
        keys = list(rows)
        values = self.models.predict([rows[k] for k in keys], model=model)
        if len(values) != len(keys) or any(not math.isfinite(float(x)) or float(x) <= 0 for x in values):
            raise ValueError("invalid_model_output: positive finite lap predictions required")
        return dict(zip(keys, map(float, values)))

    def _metadata(self):
        return self.models.metadata()

    def _pit_loss(self, state):
        track = track_key(state["race"])
        return float(self.rules["pit_loss_assumptions_s"].get("spain" if track == "barcelona" else track, 23.0))

    def _assumptions(self, state, scenario):
        assumptions = [
            state.get("strategy_note", "Dry strategy assumptions"),
            "CPU deterministic comparison; no LLM, Monte Carlo or race-win probability.",
            "Future weather and recent pace frozen at the decision cutoff; future historical rows are inaccessible to this simulator.",
            "Normal-lap model excludes pit laps; each stop adds only one explicitly assumed extra pit loss.",
            "No traffic, overtaking physics, warm-up loss, incidents or tyre-stock constraints; future tyre sets assumed new and available.",
            self.rules["scope"],
            f"Extra green-flag pit loss={self._pit_loss(state):g} s; {self.rules['pit_loss_source']}",
            f"Future total tyre-age ceilings are model-domain bounds, not FIA/safety limits: {self.tyre_usage_limits(state)['model_max_total_age_laps']}.",
        ]
        if scenario:
            params = self.rules["sc_assumptions"][scenario["kind"]]
            assumptions.append(f"Fixed {scenario['kind']} laps {scenario['start_lap']}-{scenario['end_lap']}; assumed pace x{params['pace_multiplier']}, pit loss x{params['pit_loss_multiplier']}. Scenario parameters are uncalibrated, not event probabilities.")
        else:
            _, source = continuation_flags(state)
            assumptions.append("Current SC continues for 2 future laps, VSC/RED for 1, then green; fixed uncalibrated assumption, not the real end time." if source == "current_flag_continuation_assumption" else "Future race state assumed green flag throughout.")
        return assumptions

    def _warnings(self, state, rows):
        metadata = self._metadata()
        ranges = metadata.get("training_ranges", {})
        tyre_range = ranges.get("tyre_age", metadata.get("tyre_age_range"))
        warnings = ["Pit loss, tyre availability and SC/VSC effects are assumptions; strategy ranking is conditional."]
        if tyre_range:
            high = float(tyre_range.get("max", float("inf"))) if isinstance(tyre_range, dict) else float(tyre_range[-1])
            low = float(tyre_range.get("min", 0)) if isinstance(tyre_range, dict) else float(tyre_range[0])
            if any(r["tyre_age"] > high or r["tyre_age"] < low for r in rows):
                warnings.append("extrapolation_risk: future tyre age outside training range")
        if str(state.get("track_status", "1")) != "1":
            warnings.append("Current cutoff is not entirely green; current-flag continuation uses an assumed duration, not historical future observations.")
        return warnings

    def _evaluate(self, state, stops, cache, model, scenario, pit_shift=0.0):
        rows = self._rows(state, stops)
        predictions = []
        normal = scenario_change = 0.0
        flags, flag_source = continuation_flags(state, scenario)
        for row in rows:
            base = cache[self._key(row)]
            flag = flags.get(row["lap"])
            change = base * (self.rules["sc_assumptions"][flag]["pace_multiplier"] - 1) if flag else 0.0
            normal += base
            scenario_change += change
            predictions.append({"lap": row["lap"], "compound": row["compound"], "tyre_age": row["tyre_age"],
                                "lap_time_s": round(base + change, 6), "normal_lap_time_s": round(base, 6),
                                "scenario": flag or "GREEN"})
        pit_loss = 0.0
        stop_details = []
        for stop in stops:
            flag = flags.get(stop["lap"])
            cost = (self._pit_loss(state) + pit_shift) * (self.rules["sc_assumptions"][flag]["pit_loss_multiplier"] if flag else 1.0)
            pit_loss += cost
            stop_details.append({**stop, "extra_loss_s": round(cost, 6)})
        elapsed = 0.0
        # For counterfactual progress, pit-now is before the first future lap.
        stop_costs = {s["lap"]: s["extra_loss_s"] for s in stop_details}
        elapsed += stop_costs.get(state["as_of_lap"], 0)
        for p in predictions:
            elapsed += p["lap_time_s"] + stop_costs.get(p["lap"], 0)
            p["cumulative_time_s"] = round(elapsed, 6)
        metadata = self._metadata()
        scenario_key = json.dumps(scenario, sort_keys=True)
        return {
            "plan_id": self._plan_id(stops), "stops": stops, "stop_details": stop_details,
            "predictions": predictions, "normal_lap_time_s": round(normal, 6),
            "pit_loss_s": round(pit_loss, 6), "scenario_time_change_s": round(scenario_change, 6),
            "remaining_time_s": round(normal + pit_loss + scenario_change, 6),
            "session_id": state["session_id"], "driver": state["driver"], "data_cutoff_lap": state["as_of_lap"],
            "model": model, "model_version": metadata.get("version", "unknown"),
            "rules_version": self._rules_version(state), "rule_source": self.tyre_usage_limits(state)["rule_source"],
            "strategy_mode": state.get("strategy_mode"), "pace_basis": state.get("pace_basis"),
            "scenario_id": "scenario-" + hashlib.sha256(scenario_key.encode()).hexdigest()[:10],
            "scenario": scenario, "units": {"time": "s", "tyre_age": "laps", "stop_lap": "end of completed lap"},
            "neutralisation_source": flag_source, "neutralisations": [{"lap": lap, "kind": kind} for lap, kind in sorted(flags.items())],
            "data_cutoff_time_s": state.get("data_cutoff_time_s"), "decision_context": state.get("decision_context"),
            "current_flag": state.get("current_flag"),
            "tyre_usage_limits": self.tyre_usage_limits(state),
            "assumptions": self._assumptions(state, scenario), "warnings": self._warnings(state, rows),
            "pit_loss_source": self.rules["pit_loss_source"],
        }

    def predict_lap_times(self, session_id, driver, as_of_lap, horizon=10, compound=None, model="xgboost"):
        state = self._state(session_id, driver, as_of_lap)
        if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= 60:
            raise ValueError("horizon must be an integer from 1 through 60")
        if compound is not None and compound not in candidate_compounds(state):
            raise ValueError("unsupported compound")
        stops = [{"lap": as_of_lap, "compound": compound}] if compound is not None else []
        end = min(as_of_lap + horizon, int(state["total_laps"]))
        self._check_tyre_ages(state, stops, end)
        rows = self._rows(state, stops, end)
        values = self.models.predict(rows, model=model)
        if any(not math.isfinite(float(v)) or float(v) <= 0 for v in values) or len(values) != len(rows):
            raise ValueError("invalid_model_output")
        metadata = self._metadata()
        flags, flag_source = continuation_flags(state)
        return {"session_id": session_id, "driver": driver, "data_cutoff_lap": as_of_lap,
                "predictions": [{"lap": r["lap"], "compound": r["compound"], "tyre_age": r["tyre_age"],
                    "normal_lap_time_s": round(float(v), 6), "scenario": flags.get(r["lap"], "GREEN"),
                    "lap_time_s": round(float(v) * self.rules["sc_assumptions"][flags[r["lap"]]]["pace_multiplier"] if r["lap"] in flags else float(v), 6)} for r, v in zip(rows, values)],
                "neutralisation_source": flag_source, "current_flag": state.get("current_flag"),
                "data_cutoff_time_s": state.get("data_cutoff_time_s"), "decision_context": state.get("decision_context"),
                "model": model, "model_version": metadata.get("version", "unknown"),
                "rules_version": self._rules_version(state), "scenario_id": "prediction-frozen-conditions",
                "units": {"lap_time_s": "s", "tyre_age": "laps"}, "assumptions": self._assumptions(state, None),
                "warnings": self._warnings(state, rows), "tyre_usage_limits": self.tyre_usage_limits(state)}

    def simulate_strategy(self, session_id, driver, as_of_lap, stops, model="xgboost", scenario=None):
        state = self._state(session_id, driver, as_of_lap)
        checked = self._validate_stops(state, stops)
        scenario = self._scenario(state, scenario)
        cache = self._predict_cache(state, [checked], model)
        return self._evaluate(state, checked, cache, model, scenario)

    def _candidates(self, state, search_window, max_stops):
        if isinstance(search_window, bool) or not isinstance(search_window, int) or not 1 <= search_window <= 15:
            raise ValueError("search_window must be an integer from 1 through 15")
        if isinstance(max_stops, bool) or not isinstance(max_stops, int) or max_stops not in (0, 1, 2):
            raise ValueError("max_stops must be 0, 1 or 2")
        cutoff, total = state["as_of_lap"], int(state["total_laps"])
        minimum = self.rules["minimum_future_stint_laps"]
        plans = []
        def add(stops):
            try:
                plans.append(self._validate_stops(state, stops))
            except ValueError:
                pass
        add([])
        if max_stops:
            for first in range(cutoff, min(cutoff + search_window - 1, total - minimum) + 1):
                for c1 in candidate_compounds(state):
                    add([{"lap": first, "compound": c1}])
                    if max_stops == 2:
                        for second in range(first + minimum, total - minimum + 1):
                            for c2 in candidate_compounds(state):
                                add([{"lap": first, "compound": c1}, {"lap": second, "compound": c2}])
        cap = self.rules["max_candidate_count"]
        if len(plans) > cap:
            raise ValueError(f"candidate_budget_exceeded: {len(plans)} > {cap}; reduce search_window/max_stops")
        if not plans:
            raise ValueError("no_supported_candidates: no plan satisfies both dry-tyre rules and the model tyre-age ceiling; increase max_stops/search_window or change cutoff")
        return plans

    def _baseline_plan(self, state):
        # Fixed S0: one mandatory change at midpoint, or immediately if past it;
        # if history already satisfies the rule and midpoint has passed, stay out.
        cutoff, total = state["as_of_lap"], int(state["total_laps"])
        if cutoff >= total // 2:
            try:
                return self._validate_stops(state, [])
            except ValueError:
                pass
        stop_lap = max(cutoff, total // 2)
        target = "HARD" if state["compound"] != "HARD" else "MEDIUM"
        return self._validate_stops(state, [{"lap": stop_lap, "compound": target}])

    def baseline_strategy(self, session_id, driver, as_of_lap, model="xgboost", scenario=None):
        """The same fixed S0 reference used by strategy comparison."""
        state = self._state(session_id, driver, as_of_lap)
        try:
            stops = self._baseline_plan(state)
        except ValueError:
            return {"status": "unavailable", "reason": "fixed baseline fails the supported rule/model-age checks; no ghost time is fabricated"}
        result = self.simulate_strategy(session_id, driver, as_of_lap, stops, model, scenario)
        result["policy"] = "S0: change once at midpoint; if midpoint passed and history legal, stay out; otherwise pit now"
        return result

    def compare_strategies(self, session_id, driver, as_of_lap, model="xgboost", scenario=None, search_window=15, max_stops=2):
        import time
        started = time.perf_counter()
        state = self._state(session_id, driver, as_of_lap)
        scenario = self._scenario(state, scenario)
        plans = self._candidates(state, search_window, max_stops)
        try:
            baseline_plan = self._baseline_plan(state)
        except ValueError:
            baseline_plan = None
        all_plans = plans + ([baseline_plan] if baseline_plan is not None and baseline_plan not in plans else [])
        cache = self._predict_cache(state, all_plans, model)
        # Score without materialising complete output for every discarded plan.
        rows_by_plan = []
        flags, _ = continuation_flags(state, scenario)
        sc_params = self.rules["sc_assumptions"]
        for stops in plans:
            lap_time = 0.0
            for row in self._rows(state, stops):
                flag = flags.get(row["lap"])
                lap_time += cache[self._key(row)] * (sc_params[flag]["pace_multiplier"] if flag else 1)
            pit_weights = sum(sc_params[flags[s["lap"]]]["pit_loss_multiplier"] if s["lap"] in flags else 1 for s in stops)
            rows_by_plan.append((lap_time + self._pit_loss(state) * pit_weights, self._plan_id(stops), stops, pit_weights))
        rows_by_plan.sort(key=lambda p: (p[0], p[1]))
        top = [self._evaluate(state, p[2], cache, model, scenario) for p in rows_by_plan[:3]]
        best = top[0]["remaining_time_s"]
        for result in top:
            result["delta_s"] = round(result["remaining_time_s"] - best, 6)
        baseline = self._evaluate(state, baseline_plan, cache, model, scenario) if baseline_plan is not None else {"status": "unavailable", "reason": "fixed baseline fails the supported rule/model-age checks"}
        if baseline_plan is not None:
            baseline["delta_s"] = round(baseline["remaining_time_s"] - best, 6)
            baseline["policy"] = "S0: change once at midpoint; if midpoint passed and history legal, stay out; otherwise pit now"
        sensitivity = []
        for shift in (-3.0, 0.0, 3.0):
            winner = min(rows_by_plan, key=lambda p: (p[0] + shift * p[3], p[1]))
            sensitivity.append({"pit_loss_change_s_per_stop": shift, "best_plan_id": winner[1], "best_stops": winner[2],
                                "remaining_time_s": round(winner[0] + shift * winner[3], 6), "same_winner": winner[1] == top[0]["plan_id"]})
        metadata = self._metadata()
        # A validation MAE accumulated linearly is a conservative diagnostic scale,
        # NOT a confidence interval or calibrated error bound for strategy deltas.
        calibration_mae = float(metadata.get("calibration_mae_s") or 0)
        diagnostic = calibration_mae * (int(state["total_laps"]) - as_of_lap)
        gap = top[1]["delta_s"] if len(top) > 1 else None
        extrapolating = any("extrapolation_risk" in warning for result in top for warning in result["warnings"])
        uncertain = gap is None or calibration_mae <= 0 or gap <= diagnostic or extrapolating or not all(s["same_winner"] for s in sensitivity)
        return {"session_id": session_id, "driver": driver, "data_cutoff_lap": as_of_lap,
                "data_cutoff_time_s": top[0]["data_cutoff_time_s"], "decision_context": top[0]["decision_context"],
                "current_flag": top[0]["current_flag"], "neutralisation_source": top[0]["neutralisation_source"],
                "neutralisations": top[0]["neutralisations"],
                "top_strategies": top, "candidate_count": len(plans), "baseline": baseline,
                "linear_strategy": {"status": "not_run", "reason": "Run compare_strategies(model='linear') with the identical search to compare S1. S2 does not self-validate against actual counterfactuals."},
                "ranking_status": "insufficient_evidence" if uncertain else "clear",
                "ranking_message": "證據不足以明確排序" if uncertain else "僅在目前模型與假設內可排序，尚未驗證真實反事實結果",
                "second_place_gap_s": gap, "calibration_mae_s": calibration_mae,
                "extrapolation_risk": extrapolating,
                "accumulated_error_diagnostic_s": round(diagnostic, 6),
                "error_diagnostic_note": "Validation one-step MAE times remaining laps is a conservative diagnostic scale, not a calibrated interval for strategy differences.",
                "sensitivity": sensitivity, "search": {"first_stop_laps": [as_of_lap, min(as_of_lap + search_window - 1, int(state["total_laps"]) - self.rules["minimum_future_stint_laps"])], "max_stops": max_stops, "minimum_future_stint_laps": self.rules["minimum_future_stint_laps"], "cap": self.rules["max_candidate_count"], "evaluated_feature_rows": len(cache)},
                "model": model, "model_version": metadata.get("version", "unknown"), "rules_version": self._rules_version(state),
                "tyre_usage_limits": self.tyre_usage_limits(state), "historical_improvement_verified": False,
                "scenario": scenario, "scenario_id": top[0]["scenario_id"], "units": top[0]["units"],
                "assumptions": self._assumptions(state, scenario), "warnings": top[0]["warnings"],
                "elapsed_s": round(time.perf_counter() - started, 6)}
