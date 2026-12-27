"""Multi-car race simulation: which pit strategy gives our shortest finish time,
including the time lost behind other cars.

Decision mode (``rival_policy='model_best'``, the default) reads only laps at or
before the cutoff for every car. Each rival's future strategy is projected as
that rival's own model-fastest legal plan; rivals do not react to our plan.

Hindsight mode (``rival_policy='actual'``) is a labelled post-race review. It
uses rivals' real later pit laps, compounds, retirements and SC/VSC laps. Lap
pace is still the frozen-cutoff model prediction in both modes.

Cars interact lap by lap through a small, explicit traffic model (see
configs/field_sim.json): a car that catches another needs a pace advantage above
a threshold to pass, otherwise it follows at a minimum gap. Position changes
through pit stops are free. SC laps forbid overtaking and close gaps toward a
train; VSC laps forbid overtaking. This is not GPS, DRS or incident physics.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from functools import wraps
from pathlib import Path
from threading import RLock

from data_pipeline.tracks import track_key
from simulator.engine import COMPOUNDS, DRY_COMPOUNDS, candidate_compounds, StrategyEngine
from data_pipeline.strategy_scope import event_rule
from data_pipeline.decision import DecisionContext, snapshot_frame, current_flag, continuation_flags
from data_pipeline.classification import distance_reference, load_classification

ROOT = Path(__file__).resolve().parents[1]
FIELD_PATH = ROOT / "configs" / "field_sim.json"
POLICIES = ("model_best", "actual")
FEATURES = ("air_temp_c", "track_temp_c", "recent_pace_s", "season", "race", "driver", "team")


def _cache_locked(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._cache_lock:
            return method(self, *args, **kwargs)
    return locked


class Car:
    """One classified car at the decision cutoff. Built only from laps <= cutoff."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


class Context:
    """Driver-independent field state, pace tables and rival plans for one cutoff."""

    def __init__(self, **fields):
        self.arrays = {}
        self.multipliers = {}
        self.__dict__.update(fields)

    def pace_mult(self, lap):
        if lap in self.multipliers:
            return self.multipliers[lap]
        flag = self.flags.get(lap)
        return self.sc[flag]["pace_multiplier"] if flag else 1.0

    def pit_mult(self, lap):
        flag = self.flags.get(lap)
        return self.sc[flag]["pit_loss_multiplier"] if flag else 1.0


def _plan_dicts(stops):
    return [{"lap": int(lap), "compound": compound} for lap, compound in stops]


def _plan_key(stops):
    return tuple((int(s["lap"]), s["compound"]) for s in stops)


def _plan_id(stops):
    text = json.dumps(_plan_dicts(stops), sort_keys=True, separators=(",", ":"))
    return "plan-" + hashlib.sha256(text.encode()).hexdigest()[:10]


def _float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


class FieldSimulator:
    def __init__(self, engine: StrategyEngine | None = None, params: dict | None = None):
        self.engine = engine or StrategyEngine()
        self.store, self.models = self.engine.store, self.engine.models
        self.params = params or json.loads(FIELD_PATH.read_text(encoding="utf-8"))
        self._contexts: dict = {}
        self._cache_lock = RLock()

    # ------------------------------------------------------------------ field state
    def _meta(self, session_id):
        meta = next((r for r in self.store.list_races() if r["session_id"] == session_id), None)
        if not meta:
            raise ValueError("unsupported_session: choose a cached race")
        return meta

    def _cars(self, session_id, past, cutoff, decision_time=None, model="xgboost", flag_kind=None):
        cars, excluded = {}, []
        at_cutoff = (past.loc[past["lap"] == cutoff] if decision_time is None else
                     past.sort_values("lap").groupby("driver", sort=False).tail(1))
        for row in at_cutoff.itertuples(index=False):
            driver = str(row.driver)
            history = past.loc[past["driver"] == driver].sort_values("lap")
            observed_lap = int(row.lap)
            notes = []
            try:
                state = self.store.state(session_id, driver, observed_lap)
            except ValueError as exc:
                if "missing_state" in str(exc):
                    continue
                # A rival without clean recent laps still occupies track position.
                state = {k: getattr(row, k, None) for k in ("compound", "tyre_age", "air_temp_c", "track_temp_c", "season", "race", "team", "pit_in")}
                usable = history.loc[~history["pit_in"].astype(bool) & ~history["pit_out"].astype(bool) & history["track_status"].astype(str).eq("1"), "lap_time_s"].dropna()
                pace = usable.tail(3).median() if len(usable) else history["lap_time_s"].dropna().median()
                state["recent_pace_s"] = pace
                state["used_compounds"] = sorted(set(history["compound"]) & set(COMPOUNDS))
                notes.append(f"pace_fallback: {exc}")
            compound = state.get("compound")
            pace = _float(state.get("recent_pace_s"))
            end = _float(row.lap_end_s)
            if compound not in COMPOUNDS or pace is None or end is None or _float(state.get("tyre_age")) is None:
                continue
            observed = []
            for lap_row in history.tail(3).itertuples(index=False):
                lap_end, lap_time = _float(lap_row.lap_end_s), _float(lap_row.lap_time_s)
                if lap_end is not None and lap_time is not None and lap_time > 0:
                    observed.append({"lap": int(lap_row.lap), "end_s": lap_end, "lap_time_s": lap_time,
                                     "compound": lap_row.compound, "tyre_age": _float(lap_row.tyre_age), "pit_in": bool(lap_row.pit_in)})
            features = {k: state.get(k, getattr(row, k, None)) for k in FEATURES}
            features.update(driver=driver, team=str(row.team), recent_pace_s=pace, as_of_lap=observed_lap,
                            reference_compound=compound, reference_tyre_age=int(state["tyre_age"]))
            projected = []
            last_observed_end = end
            age = int(state["tyre_age"])
            if decision_time is not None and observed_lap < cutoff:
                if bool(row.pit_in):
                    excluded.append({"driver": driver, "last_observed_lap": observed_lap,
                        "last_observed_time_s": last_observed_end, "reason": "replacement_tyre_not_observed"})
                    continue
                if observed_lap < cutoff - 1:
                    if decision_time - last_observed_end > 2 * pace:
                        excluded.append({"driver": driver, "last_observed_lap": observed_lap,
                            "last_observed_time_s": last_observed_end, "reason": "stale_timing_unknown_active_status"})
                        continue
                    raise ValueError("unsupported_lapped_field: a car is more than one unfinished lap behind the decision grid; asynchronous simulation is required")
                # Complete the unobserved lap using only its last known state. This is
                # a projection, never the rival's real later lap/tyres/pit decision.
                total_laps = int(state.get("total_laps", self._meta(session_id)["total_laps"]))
                estimate = float(self.models.predict([{**features, "lap": cutoff, "total_laps": total_laps,
                    "race_progress": cutoff / total_laps, "compound": compound, "tyre_age": age + 1,
                    "laps_ahead": 1, "new_set": 0.0}], model=model)[0])
                if flag_kind in self.engine.rules["sc_assumptions"]:
                    estimate *= self.engine.rules["sc_assumptions"][flag_kind]["pace_multiplier"]
                if not math.isfinite(estimate) or estimate <= 0:
                    raise ValueError("invalid_model_output: unfinished lap projection")
                end = max(decision_time + .001, last_observed_end + estimate)
                projected.append({"lap": cutoff, "start_s": last_observed_end, "end_s": end,
                                  "compound": compound, "tyre_age": age + 1})
                age += 1
                notes.append("unfinished_lap_projected: tyre/pace held from last observed lap; pit and flag transitions within this lap are unmodelled")
            cars[driver] = Car(driver=driver, team=str(row.team), t0=end, compound=compound,
                               tyre_age=age, used=frozenset(state.get("used_compounds") or []),
                               pit_in=bool(row.pit_in), features=features, observed=observed, notes=notes,
                               projected=projected, last_observed_lap=observed_lap, last_observed_time_s=last_observed_end,
                               retire_after=None, data_position=_float(row.position),
                               wet_used=bool(history["compound"].isin(["INTERMEDIATE", "WET"]).any()),
                               completed_stops=int(history["pit_in"].sum()))
        if len(cars) < 2:
            raise ValueError("insufficient_field: fewer than two cars have a completed cutoff lap")
        return cars, excluded

    def _actual_future(self, frame, cutoff, total, session_id=None):
        """HINDSIGHT ONLY: real later pit stops, retirements, neutralisations and result."""
        finish_time = frame.loc[frame["lap"] == total, "lap_end_s"].min()
        stops, retire, last = {}, {}, {}
        for driver, group in frame.groupby("driver"):
            group = group.sort_values("lap")
            compound_at = dict(zip(group["lap"].astype(int), group["compound"]))
            stops[driver] = tuple((int(r.lap), compound_at[int(r.lap) + 1]) for r in group.itertuples(index=False)
                                  if bool(r.pit_in) and cutoff <= int(r.lap) < total and compound_at.get(int(r.lap) + 1) in COMPOUNDS)
            final = group.iloc[-1]
            finished = int(final["lap"]) >= total or float(final["lap_end_s"]) >= float(finish_time) - 1.0
            if not finished:
                retire[driver] = int(final["lap"])
            last[driver] = (int(final["lap"]), float(final["lap_end_s"]), finished)
        flags = {}
        for lap, group in frame.loc[frame["lap"] > cutoff].groupby("lap"):
            status = str(group["track_status"].astype(str).mode().iloc[0])
            if "5" in status:
                flags[int(lap)] = "RED"
            elif "4" in status:
                flags[int(lap)] = "SC"
            elif "6" in status or "7" in status:
                flags[int(lap)] = "VSC"
        # Real neutralised laps are often only partly under SC/VSC: measure each flagged lap
        # against nearby green clean laps (hindsight information). Use the three front-most
        # timed cars: they run at the neutralised speed, while cars further back are closing
        # up to the train — and the simulator already closes those gaps itself, so a
        # field-median ratio counted the closing twice (2025 Imola: leader 125-135 s SC laps
        # vs ~100 s simulated).
        multipliers = {}
        timed = frame.loc[~frame["pit_in"].astype(bool) & ~frame["pit_out"].astype(bool) & frame["lap_time_s"].notna()]
        clean = frame.loc[frame["clean"].astype(bool)]
        for lap in flags:
            if flags[lap] == "RED":
                # Suspended wall-clock time is excluded from racing-time comparisons.
                multipliers[int(lap)] = 1.0
                continue
            front = timed.loc[timed["lap"] == lap].sort_values("position").head(3)
            nearby = clean.loc[clean["lap"].between(lap - 6, lap + 6)]
            reference = nearby.loc[nearby["driver"].isin(front["driver"]), "lap_time_s"]
            if len(reference) < 3:
                reference = nearby["lap_time_s"] if len(nearby) >= 10 else clean["lap_time_s"]
            observed = front["lap_time_s"]
            if len(observed) and len(reference):
                multipliers[int(lap)] = round(min(2.0, max(1.0, float(observed.median() / reference.median()))), 4)
        order = sorted(last, key=lambda d: (not last[d][2], -last[d][0], last[d][1]))
        official = load_classification(self.store.root, session_id) if session_id and hasattr(self.store, "root") else None
        if official:
            order = [r["driver"] for r in official["rows"] if r["driver"] in last]
        return {"stops": stops, "retire_after": retire, "flags": flags, "multipliers": multipliers, "classification": order, "last": last}

    def _tables(self, cars, cutoff, total, flags, model, ctx_mult, compounds=None):
        compounds = compounds or tuple(dict.fromkeys(c for car in cars.values() for c in candidate_compounds({"compound": car.compound})))
        rows, keys = [], []
        for driver, car in cars.items():
            base = dict(car.features)
            for k in range(total - cutoff):
                lap = cutoff + 1 + k
                rows.append({**base, "lap": lap, "race_progress": lap / total, "compound": car.compound, "tyre_age": car.tyre_age + 1 + k,
                             "laps_ahead": lap - car.features["as_of_lap"], "new_set": 0.0})
                keys.append((driver, "cur", lap, 0))
            for compound in compounds:
                for lap in range(cutoff + 1, total + 1):
                    for age in range(1, lap - cutoff + 1):
                        rows.append({**base, "lap": lap, "race_progress": lap / total, "compound": compound, "tyre_age": age,
                                     "laps_ahead": lap - car.features["as_of_lap"], "new_set": 1.0})
                        keys.append((driver, compound, lap, age))
        values = self.models.predict(rows, model=model)
        if len(values) != len(rows) or any(not math.isfinite(float(v)) or float(v) <= 0 for v in values):
            raise ValueError("invalid_model_output: positive finite lap predictions required")
        raw = {d: {"cur": {}, **{c: {} for c in compounds}} for d in cars}
        for (driver, kind, lap, age), value in zip(keys, values):
            if kind == "cur":
                raw[driver]["cur"][lap] = float(value)
            else:
                raw[driver][kind][(lap, age)] = float(value)
        tables = {}
        for driver, values_by_kind in raw.items():
            cur_pre = [0.0]
            for lap in range(cutoff + 1, total + 1):
                cur_pre.append(cur_pre[-1] + values_by_kind["cur"][lap] * ctx_mult(lap))
            fresh_pre = {}
            for compound in compounds:
                fresh_pre[compound] = {}
                for start in range(cutoff + 1, total + 1):
                    prefix = [0.0]
                    for age in range(1, total - start + 2):
                        lap = start + age - 1
                        prefix.append(prefix[-1] + values_by_kind[compound][(lap, age)] * ctx_mult(lap))
                    fresh_pre[compound][start] = prefix
            tables[driver] = {"raw": values_by_kind, "cur_pre": cur_pre, "fresh_pre": fresh_pre}
        return tables

    @_cache_locked
    def _context(self, session_id, cutoff, rival_policy, scenario, model, anchor_driver=None):
        if rival_policy not in POLICIES:
            raise ValueError("rival_policy must be model_best or actual")
        key = (session_id, cutoff, rival_policy, json.dumps(scenario, sort_keys=True), model, anchor_driver)
        if key in self._contexts:
            return self._contexts[key]
        meta = self._meta(session_id)
        hindsight = rival_policy == "actual"
        distance = distance_reference(session_id, getattr(self.store, "root", None))
        total = int(meta["total_laps"] if hindsight else (distance["decision_total_laps"] or meta["total_laps"]))
        frame = self.store.laps(session_id)
        decision_time = None
        if not hindsight:
            if anchor_driver is None:
                anchor_rows = frame.loc[frame["lap"] == cutoff].sort_values("lap_end_s")
                if anchor_rows.empty:
                    raise ValueError("missing_state: no anchor lap")
                anchor_driver = str(anchor_rows.iloc[0]["driver"])
            decision_time, past = snapshot_frame(frame, anchor_driver, cutoff)
        else:
            past = frame.loc[frame["lap"] <= cutoff]
        flag_state = current_flag(past, decision_time, root=getattr(self.store, "root", None), session_id=session_id) if not hindsight else None
        cars, excluded_cars = self._cars(session_id, past, cutoff, decision_time, model=model,
            flag_kind=flag_state["kind"] if flag_state else None)
        future = self._actual_future(frame, cutoff, total, session_id) if hindsight else None
        del frame  # decision-mode code below only sees `past`, `cars` and explicit future (hindsight)
        if hindsight and not scenario:
            flags = dict(future["flags"])
            flag_source = "observed_neutralisations_hindsight"
        else:
            flags, flag_source = continuation_flags({"as_of_lap": cutoff, "total_laps": total,
                "current_flag": flag_state or {"kind": "GREEN"}}, scenario)
        sc = self.engine.rules["sc_assumptions"]
        multipliers = dict(future["multipliers"]) if hindsight and not scenario else {}
        mult = lambda lap: multipliers[lap] if lap in multipliers else (sc[flags[lap]]["pace_multiplier"] if lap in flags else 1.0)
        compounds = None
        if hindsight:
            # Real later stops can switch between wet and dry tyres (a drying track after a wet
            # cutoff), so price every compound any car really fitted, not only the cutoff's family.
            needed = {c for car in cars.values() for c in candidate_compounds({"compound": car.compound})}
            needed |= {c for stops in future["stops"].values() for _, c in stops}
            compounds = tuple(c for c in COMPOUNDS if c in needed)
        tables = self._tables(cars, cutoff, total, flags, model, mult, compounds)
        state_like = {"race": meta["race"], "season": meta["season"], "session_id": session_id}
        usage = self.engine.tyre_usage_limits(state_like)
        official = usage["official_max_total_age_laps"]
        ctx = Context(session_id=session_id, season=int(meta["season"]), race=meta["race"], cutoff=cutoff, total=total,
                      cars=cars, order=sorted(cars, key=lambda d: cars[d].t0), flags=flags, flag_source=flag_source,
                      tables=tables, sc=sc, pit_loss=self.engine._pit_loss(state_like), model=model, scenario=scenario,
                      limits={c: min(n, official) if official else n for c, n in usage["model_max_total_age_laps"].items()},
                      official_limit=official, minimum_sets=event_rule(state_like).get("minimum_sets", 1),
                      policy=rival_policy, hindsight=hindsight, future=future, multipliers=multipliers)
        ctx.t_ref = decision_time if decision_time is not None else cars[ctx.order[0]].t0
        ctx.current_flag = flag_state
        ctx.strategy_mode = (self.store.state(session_id, anchor_driver, cutoff).get("strategy_mode")
                             if not hindsight else meta.get("strategy_mode"))
        ctx.excluded_cars = excluded_cars
        ctx.decision_context = (DecisionContext(session_id=session_id, driver=anchor_driver, as_of_lap=cutoff,
            as_of_time_s=decision_time, model_version=self.models.metadata().get("version"),
            rules_version=self.engine._rules_version(state_like)).to_dict() if decision_time is not None else None)
        # Race clock for the timing tower: first lap-1 start (data at or before the cutoff only).
        starts = past.loc[past["lap"] == 1, "lap_start_s"].dropna() if "lap_start_s" in past else []
        ctx.race_elapsed_at_t0 = float(ctx.t_ref - starts.min()) if len(starts) else None
        ctx.start_position = {d: i + 1 for i, d in enumerate(ctx.order)}
        ctx.policy_plans, ctx.policy_sources, ctx.policy_notes = {}, {}, {}
        for driver, car in cars.items():
            if hindsight:
                ctx.policy_plans[driver] = future["stops"].get(driver, ())
                ctx.policy_sources[driver] = "actual_hindsight"
                car.retire_after = future["retire_after"].get(driver)
                continue
            candidates = self._enumerate(ctx, driver, strict=True)
            source = "model_best_time"
            if not candidates:
                candidates = self._enumerate(ctx, driver, strict=False)
                source = "model_best_time_outside_tyre_range"
            if not candidates:
                raise ValueError(f"no_rival_plan: {driver} has no legal dry plan")
            ctx.policy_plans[driver] = min(candidates)[1]
            ctx.policy_sources[driver] = source
        self._contexts[key] = ctx
        while len(self._contexts) > 6:
            self._contexts.pop(next(iter(self._contexts)))
        return ctx

    # ------------------------------------------------------------------ plans
    def _enumerate(self, ctx, driver, strict=True, first_window=None):
        """All automatic-search plans with their pure model time (no traffic)."""
        car, table = ctx.cars[driver], ctx.tables[driver]
        cutoff, total = ctx.cutoff, ctx.total
        rules = self.engine.rules
        minimum = rules["minimum_future_stint_laps"]
        mandatory = set(rules["mandatory_race_compounds"])
        used = set(car.used) | {car.compound}
        limits = ctx.limits
        cur_pre, fresh = table["cur_pre"], table["fresh_pre"]

        def legal(new):
            compounds = used | set(new)
            dry_ok = getattr(car, "wet_used", False) or (len(compounds & set(DRY_COMPOUNDS)) >= rules["minimum_distinct_compounds"] and bool(compounds & mandatory))
            return dry_ok and 1 + getattr(car, "completed_stops", 0) + len(new) >= getattr(ctx, "minimum_sets", 1)

        choices = candidate_compounds({"compound": car.compound})
        # Official caps are never relaxed by the model-domain fallback.
        limits = limits if strict else {c: getattr(ctx, "official_limit", None) or 1000 for c in COMPOUNDS}
        strict = True

        out = []
        remaining = total - cutoff
        if not car.pit_in and legal(()) and (not strict or car.tyre_age + remaining <= limits[car.compound]):
            out.append((cur_pre[remaining], ()))
        last_first = total - minimum
        if first_window:
            last_first = min(last_first, cutoff + int(first_window) - 1)
        firsts = [cutoff] if car.pit_in else range(cutoff, last_first + 1)
        for s1 in firsts:
            if strict and s1 > cutoff and car.tyre_age + (s1 - cutoff) > limits[car.compound]:
                break
            head = cur_pre[s1 - cutoff] + ctx.pit_loss * ctx.pit_mult(s1)
            for c1 in choices:
                first_stint = fresh[c1][s1 + 1]
                if legal((c1,)) and (not strict or total - s1 <= limits[c1]):
                    out.append((head + first_stint[total - s1], ((s1, c1),)))
                if self.params["search"]["max_stops"] < 2:
                    continue
                for s2 in range(s1 + minimum, total - minimum + 1):
                    if strict and s2 - s1 > limits[c1]:
                        break
                    middle = head + first_stint[s2 - s1] + ctx.pit_loss * ctx.pit_mult(s2)
                    for c2 in choices:
                        if (strict and total - s2 > limits[c2]) or not legal((c1, c2)):
                            continue
                        out.append((middle + fresh[c2][s2 + 1][total - s2], ((s1, c1), (s2, c2))))
        return out

    @_cache_locked
    def _arrays(self, ctx, driver, stops, pit_loss=None):
        key = (driver, stops, pit_loss)
        if key in ctx.arrays:
            return ctx.arrays[key]
        raw = ctx.tables[driver]["raw"]
        loss = ctx.pit_loss if pit_loss is None else pit_loss
        stop_at = dict(stops)
        base, pit = [], []
        compound = start = None
        for lap in range(ctx.cutoff + 1, ctx.total + 1):
            extra = 0.0
            if lap - 1 in stop_at:
                compound, start = stop_at[lap - 1], lap
                extra = loss * ctx.pit_mult(lap - 1)
            value = raw["cur"][lap] if start is None else raw[compound][(lap, lap - start + 1)]
            base.append(value * ctx.pace_mult(lap))
            pit.append(extra)
        ctx.arrays[key] = (base, pit)
        if len(ctx.arrays) > 4000:
            ctx.arrays.clear()
        return base, pit

    # ------------------------------------------------------------------ race
    def _race(self, ctx, plans, params=None, pit_loss=None, traffic=True, keep=frozenset(), bunching=None, detail=True):
        """Lap-by-lap crossing times for every car under the given plans.

        ``keep``: cars whose real (hindsight) retirement is ignored because their
        plan is being searched; comparing plans that all end in a DNF is meaningless.
        ``bunching``: close gaps into a train under SC/RED (race control, not car-to-car
        traffic). Defaults to ``traffic``; the backtest's no-traffic baseline keeps it on.
        ``detail=False`` (Monte Carlo) skips the per-lap display records (crossings of
        earlier laps, positions, rounded per-lap traffic); the race itself is identical
        and ``crossings`` then holds only each car's last crossing.
        """
        bunching = traffic if bunching is None else bunching
        p = {**self.params, **(params or {})}
        gap, threshold = p["follow_gap_s"], p["overtake_pace_advantage_s"]
        attacker, defender = p["attacker_time_loss_s"], p["defender_time_loss_s"]
        train, close = p["sc_train_gap_s"], p["sc_close_per_lap_s"]
        cars = ctx.cars
        arrays = {d: self._arrays(ctx, d, plans[d], pit_loss) for d in cars}
        now = {d: cars[d].t0 for d in cars}
        crossings = {d: [now[d]] for d in cars}
        order = sorted(cars, key=now.get)
        positions = {d: [i + 1] for i, d in enumerate(order)}
        retired, lost, passes = {}, dict.fromkeys(cars, 0.0), dict.fromkeys(cars, 0)
        lap_loss = {d: [] for d in cars}
        for k in range(ctx.total - ctx.cutoff):
            lap = ctx.cutoff + 1 + k
            flag = ctx.flags.get(lap)
            resolved, own = [], {}
            for d in order:
                if d in retired:
                    continue
                if cars[d].retire_after is not None and lap > cars[d].retire_after and d not in keep:
                    retired[d] = lap - 1
                    continue
                base, pit = arrays[d]
                own[d] = base[k] + pit[k]
                previous = now[d]
                t = previous + own[d]
                i = len(resolved) - 1
                while traffic and i >= 0:
                    ahead_time, ahead_previous, ahead = resolved[i]
                    if t >= ahead_time + gap:
                        break
                    if pit[k] > 0 or arrays[ahead][1][k] > 0:
                        i -= 1  # pit-cycle position changes are free
                        continue
                    if flag:
                        t = ahead_time + gap  # no overtaking under SC/VSC
                        break
                    # Compare potential pace, not the defender's traffic-limited lap:
                    # a car stuck in a train is not easier to pass than its own pace.
                    if own[ahead] - own[d] >= threshold:
                        t += attacker
                        passes[d] += 1
                        resolved[i][0] = max(ahead_time + defender, t + gap)
                        i -= 1
                        continue
                    t = ahead_time + gap
                    break
                resolved.append([t, previous, d])
                resolved.sort()
            for t, previous, d in resolved:
                lost[d] += t - (previous + own[d])
                if detail:
                    lap_loss[d].append(round(t - (previous + own[d]), 3))
                now[d] = t
            active = [d for d in sorted(now, key=now.get) if d not in retired]
            # The deployment lap only slows the field; the train forms on later SC laps,
            # so stops made at deployment lose places against a still-spread field.
            if bunching and flag in ("SC", "RED") and (flag == "RED" or not p.get("sc_compress_from_second_lap", True) or ctx.flags.get(lap - 1) == "SC"):
                for front, back in zip(active, active[1:]):
                    spacing = now[back] - now[front]
                    if spacing > train:
                        now[back] = now[front] + max(train, spacing - close)
            order = active
            if detail:
                for d in active:
                    crossings[d].append(now[d])
                # now[d] equals each car's last crossing, also for retired cars.
                out = sorted(retired, key=lambda d: (-retired[d], now[d]))
                for index, d in enumerate(active + out):
                    positions[d].append(index + 1)
        out = sorted(retired, key=lambda d: (-retired[d], now[d]))
        finish = [d for d in sorted(now, key=now.get) if d not in retired] + out
        if not detail:
            crossings = {d: [now[d]] for d in cars}
        return {"finish": finish, "crossings": crossings, "positions": positions, "retired": retired,
                "traffic_loss_s": lost, "lap_traffic_s": lap_loss, "passes": passes}

    def _outcome(self, ctx, race, driver, stops):
        finish = race["finish"]
        position = finish.index(driver) + 1
        crossings = race["crossings"]
        mine = crossings[driver][-1]
        out = driver in race["retired"]
        ahead = finish[position - 2] if position > 1 else None
        behind = finish[position] if position < len(finish) else None
        valid = lambda d: d is not None and d not in race["retired"] and not out
        base, pit = self._arrays(ctx, driver, stops)
        race_time = mine - ctx.cars[driver].t0
        pure = sum(base) + sum(pit)
        traffic = race["traffic_loss_s"][driver]
        return {"race_time_from_cutoff_s": round(race_time, 3), "pure_model_time_s": round(pure, 3),
                "pit_loss_s": round(sum(pit), 3), "traffic_loss_s": round(traffic, 3),
                "sc_bunching_s": round(race_time - pure - traffic, 3),
                "position": position, "car_ahead": ahead, "car_behind": behind,
                "gap_ahead_s": round(mine - crossings[ahead][-1], 3) if valid(ahead) else None,
                "gap_behind_s": round(crossings[behind][-1] - mine, 3) if valid(behind) else None,
                "overtakes": race["passes"][driver], "retired": out}

    # ------------------------------------------------------------------ search
    def _search(self, ctx, driver, plans, strict=True, keep=frozenset(), detail=True):
        candidates = self._enumerate(ctx, driver, strict=strict, first_window=self.params["search"]["first_stop_window"])
        if not candidates:
            raise ValueError("no_supported_candidates: no plan satisfies dry-tyre rules and the model tyre-age ceiling")
        candidates.sort()
        times = {stops: t for t, stops in candidates}
        buckets = {}
        for t, stops in candidates:
            key = (len(stops), stops[0][0] if stops else None) + tuple(c for _, c in stops)
            buckets.setdefault(key, stops)
        cfg = self.params["search"]
        shortlist = list(dict.fromkeys([s for _, s in candidates[:cfg["top_by_time"]]] + list(buckets.values())))
        results = {}

        def run(stops):
            if stops in results or len(results) >= cfg["max_simulations"]:
                return
            race = self._race(ctx, {**plans, driver: stops}, keep=keep, detail=detail)
            results[stops] = race

        for stops in shortlist:
            run(stops)
        key = lambda s: (results[s]["crossings"][driver][-1], times[s])  # finish time incl. traffic
        for stops in sorted(results, key=key)[:cfg["refine_top"]]:
            for index in range(len(stops)):
                for shift in range(-cfg["refine_radius"], cfg["refine_radius"] + 1):
                    moved = list(stops)
                    moved[index] = (stops[index][0] + shift, stops[index][1])
                    moved = tuple(moved)
                    if moved in times:
                        run(moved)
        ranked = sorted(results, key=key)
        return ranked, results, times, candidates[0][1], len(candidates)

    def _sensitivity(self, ctx, plans, keep=frozenset()):
        cfg = self.params["sensitivity"]
        variants = [("pit_loss", shift) for shift in cfg["pit_loss_shift_s"]] + [("overtake", shift) for shift in cfg["overtake_shift_s"]]
        results = []
        for kind, shift in variants:
            if kind == "pit_loss":
                race = self._race(ctx, plans, pit_loss=ctx.pit_loss + shift, keep=keep)
            else:
                race = self._race(ctx, plans, params={"overtake_pace_advantage_s": max(0.0, self.params["overtake_pace_advantage_s"] + shift)}, keep=keep)
            results.append((kind, shift, race))
        return results

    # ------------------------------------------------------------------ outputs
    def _classification(self, ctx, race, plans, sources):
        rows, finish = [], race["finish"]
        leader_time = race["crossings"][finish[0]][-1]
        previous = None
        for position, driver in enumerate(finish, 1):
            car = ctx.cars[driver]
            out = driver in race["retired"]
            end = race["crossings"][driver][-1]
            rows.append({
                "position": position, "driver": driver, "team": car.team,
                "start_position": ctx.start_position[driver], "change": ctx.start_position[driver] - position,
                "gap_to_leader_s": None if out else round(end - leader_time, 3),
                "interval_s": None if out or previous is None else round(end - previous, 3),
                "stops": _plan_dicts(plans[driver]), "plan_source": sources.get(driver, ctx.policy_sources.get(driver)),
                "retired": out, "retired_after_lap": race["retired"].get(driver),
                "traffic_loss_s": round(race["traffic_loss_s"][driver], 3), "overtakes": race["passes"][driver],
                "compound_at_cutoff": car.compound, "tyre_age_at_cutoff": car.tyre_age,
            })
            if not out:
                previous = end
        return rows

    def _timeline(self, ctx, race, driver, stops):
        car = ctx.cars[driver]
        ref = ctx.t_ref
        segments = []
        for lap in car.observed:
            segments.append({"kind": "lap", "lap": lap["lap"], "start_time_s": round(lap["end_s"] - lap["lap_time_s"] - ref, 3),
                             "end_time_s": round(lap["end_s"] - ref, 3), "duration_s": round(lap["lap_time_s"], 3),
                             "compound": lap["compound"], "tyre_age": lap["tyre_age"], "progress_from": lap["lap"] - 1,
                             "progress_to": lap["lap"], "scenario": "GREEN", "observed": True})
        for lap in car.projected:
            segments.append({"kind": "lap", "lap": lap["lap"], "start_time_s": round(lap["start_s"] - ref, 3),
                "end_time_s": round(lap["end_s"] - ref, 3), "duration_s": round(lap["end_s"] - lap["start_s"], 3),
                "compound": lap["compound"], "tyre_age": lap["tyre_age"], "progress_from": lap["lap"] - 1,
                "progress_to": lap["lap"], "scenario": "UNKNOWN", "observed": False, "projection": "unfinished_lap"})
        base, pit = self._arrays(ctx, driver, stops)
        crossings = race["crossings"][driver]
        stop_at = dict(stops)
        compound, age = car.compound, car.tyre_age
        for k in range(len(crossings) - 1):
            lap = ctx.cutoff + 1 + k
            start, end = crossings[k] - ref, crossings[k + 1] - ref
            flag = ctx.flags.get(lap, "GREEN")
            if pit[k] > 0:
                new = stop_at[lap - 1]
                segments.append({"kind": "pit", "lap": lap - 1, "start_time_s": round(start, 3), "end_time_s": round(start + pit[k], 3),
                                 "duration_s": round(pit[k], 3), "pit_loss_s": round(pit[k], 3), "compound": new,
                                 "from_compound": compound, "from_tyre_age": age, "tyre_age": 0,
                                 "progress_from": lap - 1, "progress_to": lap - 1, "scenario": ctx.flags.get(lap - 1, "GREEN")})
                start += pit[k]
                compound, age = new, 0
            age += 1
            segments.append({"kind": "lap", "lap": lap, "start_time_s": round(start, 3), "end_time_s": round(end, 3),
                             "duration_s": round(end - start, 3), "compound": compound, "tyre_age": age,
                             "progress_from": lap - 1, "progress_to": lap, "scenario": flag})
        return {"driver": driver, "team": car.team, "segments": segments,
                "retired_after_lap": race["retired"].get(driver),
                "finish_position": race["finish"].index(driver) + 1}

    def _field_at_cutoff(self, ctx):
        rows = []
        for driver in ctx.order:
            car = ctx.cars[driver]
            rows.append({"position": ctx.start_position[driver], "driver": driver, "team": car.team,
                         "gap_to_leader_s": round(car.t0 - min(c.t0 for c in ctx.cars.values()), 3), "compound": car.compound, "tyre_age": car.tyre_age,
                         "used_compounds": sorted(car.used | {car.compound}), "in_pit_lane": car.pit_in,
                         "projected_stops": _plan_dicts(ctx.policy_plans[driver]), "plan_source": ctx.policy_sources[driver],
                         "last_observed_lap": car.last_observed_lap, "last_observed_time_s": car.last_observed_time_s,
                         "projected_to_cutoff": bool(car.projected), "grid_crossing_time_s": car.t0,
                         "notes": car.notes})
        return rows

    def _assumptions(self, ctx):
        items = [
            "完賽時間含交通：每台車逐圈計時；追上前車時，圈速快超過門檻才超車，否則以最小間距跟車，多花的秒數算進我方完賽時間。進站造成的位置變化不需要超車。",
            f"超車門檻 {self.params['overtake_pace_advantage_s']:g} 秒／圈、跟車間距 {self.params['follow_gap_s']:g} 秒；{self.params['parameter_source']}",
            f"每次進站額外損失 {ctx.pit_loss:g} 秒；{self.engine.rules['pit_loss_source']}",
            "未來天氣與各車近期圈速固定在決策圈；沒有 DRS 車隊、藍旗損失、輪胎暖胎、損傷、罰秒或隨機事故。",
            ("決策時間固定為所選車手完成決策圈的時刻；對手只使用此前已完成圈，尚未完成的圈以模型投影並另行標示。套圈與過期狀態超出目前逐圈網格時會拒絕試算。" if not ctx.hindsight else
             "賽後回顧依共同圈號對照，包含明確標示的未來歷史資料。"),
        ]
        if ctx.hindsight:
            items.append("賽後檢討模式：對手使用當年實際進站圈、輪胎、退賽與 SC/VSC 圈數（事後資訊），只用來回顧，不能當作當下可得的決策依據。SC/VSC 圈的慢速倍率用當圈全場真實中位圈速估計，因為很多圈只有一部分在 SC/VSC 下。")
        else:
            items.append("即時決策模式：對手策略假設為各自模型最快的合法方案，且不會因應我方改變；不讀取任何截止圈之後的資料。")
        if ctx.flag_source == "current_flag_continuation_assumption":
            items.append("當下已觀測旗號延續：SC 假設再持續 2 圈、VSC／紅旗假設再持續 1 圈；之後綠旗。這是可覆寫的固定情境，不是歷史結束時間或機率預測。")
        if ctx.flag_source == "user_fixed_scenario":
            kind = ctx.scenario["kind"]
            items.append(f"指定 {kind} 第 {ctx.scenario['start_lap']}–{ctx.scenario['end_lap']} 圈：所有車圈速 ×{ctx.sc[kind]['pace_multiplier']}、進站損失 ×{ctx.sc[kind]['pit_loss_multiplier']}，期間不能超車" + ("，車距收攏成車隊。" if kind == "SC" else "。"))
        return items

    def _common(self, ctx, started):
        meta = self.models.metadata()
        scope = self._meta(ctx.session_id)
        warnings = ["實驗試算：結果依當前觀測、模型適用範圍與明列情境成立。"] if ctx.strategy_mode == "experimental" else []
        if not distance_reference(ctx.session_id, getattr(self.store, "root", None))["distance_verified"]:
            warnings.append("unverified_race_distance: cached observed distance used as a legacy assumption; pre-race distance requires verification")
        if any(c.compound in ("INTERMEDIATE", "WET") for c in ctx.cars.values()):
            warnings.append("雨胎以近期圈速外推；胎齡每圈 0.03 秒、未觀測雨胎配方 +3 秒為實驗假設，未建模積水與交叉換胎點。")
        if "RED" in ctx.flags.values():
            warnings.append("紅旗情境：暫停不計入行駛時間、可免費換胎、重新起跑時收攏車距；未模擬停賽期間長度與事故。")
        fallback = [d for d, car in ctx.cars.items() if car.notes]
        if fallback:
            warnings.append(f"field_state_approximation: {', '.join(fallback)} 使用圈速備援或未完成圈投影，詳見各車 notes。")
        if ctx.current_flag and not ctx.current_flag["verified"]:
            warnings.append("current_flag_uncertain: " + ctx.current_flag["uncertainty"])
        if ctx.excluded_cars:
            warnings.append("incomplete_field: cars with stale timing or unknown replacement tyres are excluded; this is a conditional comparison of the observed field, not a full-field prediction")
        outside = [d for d, s in ctx.policy_sources.items() if s.endswith("outside_tyre_range")]
        if outside:
            warnings.append(f"rival_tyre_extrapolation: {', '.join(outside)} 的推估策略超出模型胎齡範圍。")
        return {"session_id": ctx.session_id, "season": ctx.season, "data_cutoff_lap": ctx.cutoff, "total_laps": ctx.total,
                "rival_policy": ctx.policy, "mode": "hindsight_review" if ctx.hindsight else "decision_time", "strategy_mode": ctx.strategy_mode,
                "neutralisations": [{"lap": lap, "kind": kind, "pace_multiplier": round(ctx.pace_mult(lap), 3)} for lap, kind in sorted(ctx.flags.items())],
                "neutralisation_source": ctx.flag_source, "scenario": ctx.scenario,
                "decision_context": ctx.decision_context, "data_cutoff_time_s": ctx.t_ref,
                "current_flag": ctx.current_flag,
                "excluded_cars": ctx.excluded_cars, "field_complete": not bool(ctx.excluded_cars),
                "pit_loss_s": ctx.pit_loss, "field_params": {k: v for k, v in self.params.items() if k not in ("search", "sensitivity")},
                "field_version": self.params["version"], "model": ctx.model, "model_version": meta.get("version", "unknown"),
                "rules_version": f"{ctx.season}-{track_key(ctx.race)}-{self.engine.rules['version']}",
                "field_at_cutoff": self._field_at_cutoff(ctx), "assumptions": self._assumptions(ctx), "warnings": warnings,
                "units": {"time": "s", "race_time_from_cutoff_s": "s from our cutoff lap to the flag", "position": "reference only", "stop_lap": "end of completed lap"},
                "historical_improvement_verified": False, "elapsed_s": round(time.perf_counter() - started, 3)}

    def _kept_warnings(self, ctx, keep):
        return [f"target_retired_in_reality: {d} 實際上在第 {ctx.cars[d].retire_after} 圈後退賽；比較各辦法時假設這台車完賽。"
                for d in sorted(keep) if ctx.cars[d].retire_after is not None]

    def _teammate(self, ctx, driver):
        team = ctx.cars[driver].team
        return next((d for d in ctx.order if d != driver and ctx.cars[d].team == team), None)

    # ------------------------------------------------------------------ public API
    def _comparison(self, ctx, driver, race, reference_race):
        t0 = ctx.cars[driver].t0
        return {"laps": list(range(ctx.cutoff, ctx.total + 1)),
                "selected_s": [round(t - t0, 3) for t in race["crossings"][driver]],
                "time_best_s": [round(t - t0, 3) for t in reference_race["crossings"][driver]],
                "selected_traffic_s": [0.0] + race["lap_traffic_s"][driver]}

    def _time_best(self, ctx, driver):
        candidates = self._enumerate(ctx, driver, strict=True, first_window=self.params["search"]["first_stop_window"])
        if not candidates:
            raise ValueError("no_supported_candidates: no plan satisfies dry-tyre rules and the model tyre-age ceiling")
        return min(candidates)[1]

    def _actual_reference(self, ctx, driver, item):
        laps, end, finished = ctx.future["last"][driver]
        item["real_race_time_from_cutoff_s"] = round(end - ctx.cars[driver].t0, 3) if finished and laps >= ctx.total else None
        item["real_retired_after_lap"] = ctx.cars[driver].retire_after
        item["note"] = "race_time_from_cutoff_s 是模擬器重跑當年策略的結果；real_race_time_from_cutoff_s 是真實花的時間，差距反映模擬誤差。"

    def optimize_time(self, session_id, driver, as_of_lap, rival_policy="model_best", scenario=None, model="xgboost", *, detail=True):
        """Search our pit stops/tyres for the shortest finish time, traffic included."""
        started = time.perf_counter()
        state = self.engine._state(session_id, driver, as_of_lap)
        scenario = self.engine._scenario(state, scenario)
        ctx = self._context(session_id, as_of_lap, rival_policy, scenario, model, anchor_driver=driver)
        if driver not in ctx.cars:
            raise ValueError("driver_not_in_field")
        keep = frozenset([driver])
        plans, sources = dict(ctx.policy_plans), dict(ctx.policy_sources)
        ranked, results, times, time_best, candidate_count = self._search(ctx, driver, plans, keep=keep, detail=detail)
        best = ranked[0]
        assert _plan_key(self.engine._validate_stops(state, _plan_dicts(best))) == best  # same rules as single-car tools
        plans[driver], sources[driver] = best, "time_search"
        final = results[best]
        race_time = lambda race: race["crossings"][driver][-1] - ctx.cars[driver].t0
        best_time = race_time(final)
        references = {}

        def reference(name, stops, label):
            race = results.get(stops) or self._race(ctx, {**ctx.policy_plans, driver: stops}, keep=keep, detail=detail)
            references[name] = {"label": label, "stops": _plan_dicts(stops), "plan_id": _plan_id(stops),
                                **self._outcome(ctx, race, driver, stops), "delta_s": round(race_time(race) - best_time, 3)}
            return race

        time_best_race = reference("time_best", time_best, "只看單車時間最快的辦法")
        try:
            reference("baseline_s0", _plan_key(self.engine._baseline_plan(state)), "固定基準 S0（半程換一次）")
        except ValueError:
            pass
        if ctx.hindsight:
            reference("actual", ctx.future["stops"].get(driver, ()), "當年實際策略")
            self._actual_reference(ctx, driver, references["actual"])
        # Alternatives: the best plan of each stop/tyre pattern first, so the list
        # answers "what if two stops / softs?" instead of five near-identical laps.
        picked, patterns = [], set()
        for stops in ranked:
            pattern = (len(stops),) + tuple(c for _, c in stops)
            if pattern not in patterns:
                picked.append(stops)
                patterns.add(pattern)
            if len(picked) == 5:
                break
        picked += [s for s in ranked if s not in picked][:5 - len(picked)]
        order = {stops: index for index, stops in enumerate(ranked)}
        picked.sort(key=order.get)
        top = [{"rank": rank, "stops": _plan_dicts(stops), "plan_id": _plan_id(stops),
                **self._outcome(ctx, results[stops], driver, stops), "delta_s": round(race_time(results[stops]) - best_time, 3)}
               for rank, stops in enumerate(picked, 1)]
        if not detail:
            out = self._common(ctx, started)
            out.update({"driver": driver, "recommended": {**top[0], "saving_vs_time_best_s": round(race_time(time_best_race) - best_time, 3)},
                        "references": references, "top_plans": top, "ranking_status": "not_checked",
                        "sensitivity": [], "detail_omitted": ["sensitivity", "replay", "classification"],
                        "elapsed_s": round(time.perf_counter() - started, 3)})
            return out
        # Sensitivity: does the same plan stay fastest when pit loss / overtaking change?
        variants, ranges = [], {item["plan_id"]: [item["race_time_from_cutoff_s"]] for item in top}
        shifts = [("pit_loss", x) for x in self.params["sensitivity"]["pit_loss_shift_s"]] + \
                 [("overtake", x) for x in self.params["sensitivity"]["overtake_shift_s"]]
        for kind, shift in shifts:
            variant_times = {}
            for item, stops in zip(top, picked):
                plan_set = {**plans, driver: stops}
                if kind == "pit_loss":
                    race = self._race(ctx, plan_set, pit_loss=ctx.pit_loss + shift, keep=keep)
                else:
                    race = self._race(ctx, plan_set, params={"overtake_pace_advantage_s": max(0.0, self.params["overtake_pace_advantage_s"] + shift)}, keep=keep)
                variant_times[item["plan_id"]] = race_time(race)
                ranges[item["plan_id"]].append(round(race_time(race), 3))
            ordered = sorted(variant_times, key=variant_times.get)
            variants.append({"kind": kind, "shift": shift, "fastest_plan_id": ordered[0], "same_winner": ordered[0] == top[0]["plan_id"],
                             "margin_s": round(variant_times[ordered[1]] - variant_times[ordered[0]], 3) if len(ordered) > 1 else None})
        for item in top:
            item["time_range_s"] = [min(ranges[item["plan_id"]]), max(ranges[item["plan_id"]])]
        gap = top[1]["delta_s"] if len(top) > 1 else None
        stable = all(v["same_winner"] for v in variants) and gap is not None and gap >= 1.0 and not ctx.excluded_cars
        recommended = {**self._outcome(ctx, final, driver, best), "stops": _plan_dicts(best), "plan_id": _plan_id(best),
                       "time_range_s": top[0]["time_range_s"],
                       "saving_vs_time_best_s": round(race_time(time_best_race) - best_time, 3),
                       "second_best_gap_s": gap}
        out = self._common(ctx, started)
        out["warnings"] += self._kept_warnings(ctx, keep)
        out.update({
            "driver": driver, "team": ctx.cars[driver].team, "teammate": self._teammate(ctx, driver),
            "start_position": ctx.start_position[driver], "objective": "finish_time_including_traffic",
            "recommended": recommended, "references": references, "top_plans": top, "sensitivity": variants,
            "ranking_status": "clear" if stable else "uncertain",
            "ranking_message": (f"建議辦法在進站損失 ±3 秒、超車門檻 ±0.3 秒時都最快，比第二個辦法快 {gap:.1f} 秒；仍只是模擬。" if stable else
                                "前幾個辦法差距不到 1 秒，或參數變動時最快的辦法會換；請當作幾個差不多快的選項。"),
            "comparison_by_lap": self._comparison(ctx, driver, final, time_best_race),
            "classification": self._classification(ctx, final, plans, sources),
            "positions_by_lap": {"laps": list(range(ctx.cutoff, ctx.total + 1)), "drivers": final["positions"]},
            "timeline": self._replay(ctx, final, plans, driver, ghost=time_best if time_best != best else None, keep=keep),
            "search": {"candidate_count": candidate_count, "simulated": len(results),
                       "first_stop_window": self.params["search"]["first_stop_window"], "max_stops": self.params["search"]["max_stops"]},
        })
        out["elapsed_s"] = round(time.perf_counter() - started, 3)
        return out

    def _replay(self, ctx, race, plans, driver, ghost=None, keep=frozenset()):
        cars = [self._timeline(ctx, race, d, plans[d]) for d in ctx.order]
        result = {"t0_reference": "selected driver completes cutoff lap" if not ctx.hindsight else "leader completes cutoff lap (hindsight)", "cars": cars, "selected_driver": driver, "cutoff_lap": ctx.cutoff,
                  "race_elapsed_at_t0_s": round(ctx.race_elapsed_at_t0, 3) if ctx.race_elapsed_at_t0 is not None else None,
                  "duration_s": round(max(c["segments"][-1]["end_time_s"] for c in cars), 3),
                  "label": "multi_car_counterfactual_progress_not_gps"}
        if ghost is not None:
            ghost_race = self._race(ctx, {**ctx.policy_plans, driver: ghost}, keep=keep)
            result["ghost"] = {**self._timeline(ctx, ghost_race, driver, ghost), "stops": _plan_dicts(ghost), "label": "time_best_plan"}
        return result

    def simulate_field(self, session_id, driver, as_of_lap, stops, rival_policy="model_best", scenario=None, model="xgboost"):
        """Whole-field replay and our finish time for one chosen plan."""
        started = time.perf_counter()
        state = self.engine._state(session_id, driver, as_of_lap)
        checked = _plan_key(self.engine._validate_stops(state, stops))
        scenario = self.engine._scenario(state, scenario)
        ctx = self._context(session_id, as_of_lap, rival_policy, scenario, model, anchor_driver=driver)
        if driver not in ctx.cars:
            raise ValueError("driver_not_in_field")
        keep = frozenset([driver])
        plans, sources = dict(ctx.policy_plans), dict(ctx.policy_sources)
        plans[driver], sources[driver] = checked, "user_selected"
        race = self._race(ctx, plans, keep=keep)
        time_best = self._time_best(ctx, driver)
        time_best_race = race if time_best == checked else self._race(ctx, {**ctx.policy_plans, driver: time_best}, keep=keep)
        selected = {**self._outcome(ctx, race, driver, checked), "stops": _plan_dicts(checked), "plan_id": _plan_id(checked)}
        selected["delta_vs_time_best_s"] = round(race["crossings"][driver][-1] - time_best_race["crossings"][driver][-1], 3)
        out = self._common(ctx, started)
        out["warnings"] += self._kept_warnings(ctx, keep)
        out.update({"driver": driver, "team": ctx.cars[driver].team, "teammate": self._teammate(ctx, driver),
                    "start_position": ctx.start_position[driver], "selected": selected,
                    "time_best": {"stops": _plan_dicts(time_best), "plan_id": _plan_id(time_best),
                                  **self._outcome(ctx, time_best_race, driver, time_best)},
                    "comparison_by_lap": self._comparison(ctx, driver, race, time_best_race),
                    "classification": self._classification(ctx, race, plans, sources),
                    "positions_by_lap": {"laps": list(range(ctx.cutoff, ctx.total + 1)), "drivers": race["positions"]},
                    "timeline": self._replay(ctx, race, plans, driver, keep=keep)})
        out["elapsed_s"] = round(time.perf_counter() - started, 3)
        return out

    def backtest(self, session_id, as_of_lap, traffic=True, params=None, model="xgboost"):
        """Hindsight check: every car on its real strategy vs the real classification."""
        ctx = self._context(session_id, as_of_lap, "actual", None, model)
        # The no-traffic baseline still bunches the field under real SC/red flags: without it, a late
        # SC left backmarkers 60-130 s behind their real finish (2025 Spain), which is not a traffic effect.
        race = self._race(ctx, ctx.policy_plans, params=params, traffic=traffic, bunching=True)
        actual = [d for d in ctx.future["classification"] if d in ctx.cars]
        frozen = list(ctx.order)
        def score(predicted):
            rank_p = {d: i for i, d in enumerate(predicted)}
            rank_a = {d: i for i, d in enumerate(actual)}
            errors = [abs(rank_p[d] - rank_a[d]) for d in actual]
            n = len(actual)
            rho = 1 - 6 * sum(e * e for e in errors) / (n * (n * n - 1)) if n > 2 else None
            return {"mae_positions": round(sum(errors) / n, 4), "exact_share": round(sum(e == 0 for e in errors) / n, 4),
                    "within_one_share": round(sum(e <= 1 for e in errors) / n, 4), "spearman": round(rho, 4) if rho is not None else None, "cars": n}
        timed = [d for d in actual if d not in race["retired"] and ctx.future["last"][d][2] and ctx.future["last"][d][0] >= ctx.total]
        time_errors = [abs(race["crossings"][d][-1] - ctx.future["last"][d][1]) for d in timed]
        simulated = score(race["finish"])
        simulated.update(mae_race_time_s=round(sum(time_errors) / len(time_errors), 3) if time_errors else None, cars_timed=len(time_errors))
        return {"session_id": session_id, "as_of_lap": as_of_lap, "traffic": traffic,
                "simulated": simulated, "frozen_order": score(frozen),
                "predicted_order": race["finish"], "actual_order": actual}
