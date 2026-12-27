"""Monte Carlo strategy comparison by residual bootstrap (single car, no traffic).

Uncertainty sources sampled:
- Lap-time model error, from the 2024 residual bank (`ml.residuals`). Residuals are strongly
  persistent within one car's trajectory (lag-1 correlation about 0.83, lag-10 about 0.74), so a
  whole observed trajectory is one block. A "world" is one real decision anchor: its same-set
  residuals (by laps since the decision) and its first fresh-set stint (by tyre age) are used
  together, because the two are correlated (about 0.54). When the anchor's observed data run out,
  the path continues with another trajectory that has data at that position (a splice).
- Extra pit loss per stop, normal with the circuit's historical IQR / 1.349 as sigma.

Every candidate in one sample shares the same world and pit-loss draws (common random numbers),
so differences between plans come from where each plan spends its laps, not from luck.
Not sampled: safety cars, incidents, weather, traffic, rival reactions. A user scenario stays fixed.
The output is a simulated probability that one plan is faster than another under these
assumptions, not a probability of winning the race.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from threading import RLock

import numpy as np
import pandas as pd

from data_pipeline.decision import continuation_flags
from data_pipeline.tracks import track_key

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLES = 1000
STABILITY_SAMPLES = 4000
DEFAULT_SEED = 20261112
DEFAULT_CANDIDATES = 5
IQR_TO_SIGMA = 1.349


def _dense(positions: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, int]:
    """Values indexed 1..last by position; gaps inside the observed range are forward-filled and
    positions before the first observation are back-filled from it. Returns (path, first position)."""
    order = np.argsort(positions, kind="stable")
    positions, values = positions[order].astype(int), values[order]
    first, last = int(positions[0]), int(positions[-1])
    path = np.full(last, np.nan)
    path[positions - 1] = values  # duplicates cannot occur within one trajectory/stint
    filled = np.maximum.accumulate(np.where(np.isnan(path), -1, np.arange(last)))
    path = np.where(filled >= 0, path[np.maximum(filled, 0)], values[0])
    return path, first


class _Pool:
    """Paths indexed from 1, with a list of paths that still have data at each position."""

    def __init__(self, paths: list[np.ndarray], starts: list[int], sessions: list[str]):
        self.paths = paths
        self.sessions = np.array(sessions)
        self.length = max(len(p) for p in paths)
        self.covering = [np.array([], dtype=int)] + [
            np.array([i for i, (p, s) in enumerate(zip(paths, starts)) if s <= k <= len(p)], dtype=int)
            for k in range(1, self.length + 1)]

    def exclude(self, session_id: str | None) -> list[np.ndarray]:
        """Drop the analysed race's own trajectories: its later laps must not inform its own decision."""
        keep = self.sessions != session_id
        return [pool[keep[pool]] for pool in self.covering]

    def continue_from(self, path: np.ndarray, needed: int, rng: np.random.Generator, splices: list[int], allowed: list[np.ndarray]) -> np.ndarray:
        values = list(path[:needed])
        while len(values) < needed:
            k = len(values) + 1
            pool = allowed[k] if k <= self.length else np.array([], dtype=int)
            if not len(pool):
                values.extend([values[-1]] * (needed - len(values)))  # beyond observed data: hold the last level
                splices.append(-k)
                break
            chosen = self.paths[int(rng.choice(pool))]
            values.extend(chosen[k - 1:needed])
            splices.append(k)
        return np.asarray(values[:needed], dtype=float)


class ResidualBank:
    def __init__(self, root: Path | None = None, model: str = "xgboost"):
        root = Path(root) if root else ROOT
        path = root / "artifacts" / "residual_bank.parquet"
        if not path.exists():
            raise FileNotFoundError("residual_bank_unavailable: run python -m ml.residuals first")
        self.info = json.loads((root / "artifacts" / "residual_bank.json").read_text(encoding="utf-8"))
        bank = pd.read_parquet(path, columns=["session_id", "driver", "as_of_lap", "laps_ahead", "new_set", "stint", "tyre_age", f"resid_{model}"])
        anchors = bank.loc[bank["as_of_lap"] % 3 == 0]  # full trajectories; other rows are next-lap only
        anchors = anchors.sort_values(["session_id", "driver", "as_of_lap"], kind="stable")
        key = (anchors["session_id"] + "|" + anchors["driver"] + "|" + anchors["as_of_lap"].astype(str)).to_numpy()
        bounds = np.flatnonzero(np.r_[True, key[1:] != key[:-1], True])
        new_set = anchors["new_set"].to_numpy() == 1
        ahead = anchors["laps_ahead"].to_numpy()
        stint = anchors["stint"].to_numpy(dtype=float)
        age = anchors["tyre_age"].to_numpy(dtype=float)
        residual = anchors[f"resid_{model}"].to_numpy(dtype=float)
        sessions = anchors["session_id"].to_numpy()
        anchor_laps = anchors["as_of_lap"].to_numpy()
        self.world_anchor = []  # (session, decision lap) of each world: cars of one race share it
        self.worlds, self.world_sessions, same_paths, same_starts, same_sessions, fresh_paths, fresh_starts, fresh_sessions = [], [], [], [], [], [], [], []
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            same_rows = np.arange(lo, hi)[~new_set[lo:hi]]
            new_rows = np.arange(lo, hi)[new_set[lo:hi]]
            same_path = _dense(ahead[same_rows], residual[same_rows]) if len(same_rows) else None
            fresh_path = None
            if len(new_rows):
                first = new_rows[stint[new_rows] == np.nanmin(stint[new_rows])] if not np.isnan(stint[new_rows]).all() else new_rows
                if age[first].min() <= 3:
                    fresh_path = _dense(age[first], residual[first])
            if same_path is not None:
                same_paths.append(same_path[0]); same_starts.append(same_path[1]); same_sessions.append(sessions[lo])
            if fresh_path is not None:
                # fresh stints start at age <= 3; earlier ages are back-filled
                fresh_paths.append(fresh_path[0]); fresh_starts.append(1); fresh_sessions.append(sessions[lo])
            if same_path is not None and same_path[1] == 1:
                self.worlds.append((same_path[0], fresh_path[0] if fresh_path else None))
                self.world_sessions.append(sessions[lo])
                self.world_anchor.append((sessions[lo], int(anchor_laps[lo])))
        self.world_sessions = np.array(self.world_sessions)
        groups: dict = {}
        for index, anchor in enumerate(self.world_anchor):
            groups.setdefault(anchor, []).append(index)
        self.world_groups = {anchor: np.array(indices) for anchor, indices in groups.items()}
        self.same = _Pool(same_paths, same_starts, same_sessions)
        self.fresh = _Pool(fresh_paths, fresh_starts, fresh_sessions)
        self.model = model

    def draw(self, samples: int, laps: int, fresh_stints: int, rng: np.random.Generator,
             exclude_session: str | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
        """same: samples x laps (index = laps since decision - 1); fresh: samples x stints x laps (index = tyre age - 1)."""
        same_allowed = self.same.exclude(exclude_session)
        fresh_allowed = self.fresh.exclude(exclude_session)
        worlds = np.flatnonzero(self.world_sessions != exclude_session)
        same = np.empty((samples, laps))
        fresh = np.empty((samples, max(fresh_stints, 1), laps))
        same_splices, fresh_splices, independent_fresh = [], [], 0
        for s in range(samples):
            world_same, world_fresh = self.worlds[int(worlds[rng.integers(len(worlds))])]
            same[s] = self.same.continue_from(world_same, laps, rng, same_splices, same_allowed)
            for j in range(max(fresh_stints, 1)):
                if j == 0 and world_fresh is not None:
                    start = world_fresh
                else:
                    independent_fresh += 1
                    start = self.fresh.paths[int(rng.choice(fresh_allowed[1]))]
                fresh[s, j] = self.fresh.continue_from(start, laps, rng, fresh_splices, fresh_allowed)
        diagnostics = {"same_set_splices_per_sample": round(sum(k > 0 for k in same_splices) / samples, 3),
                       "fresh_set_splices_per_sample": round(sum(k > 0 for k in fresh_splices) / samples, 3),
                       "held_beyond_observed_data": sum(k < 0 for k in same_splices + fresh_splices),
                       "independent_fresh_stint_draws": independent_fresh,
                       "excluded_session": exclude_session if exclude_session in set(self.world_sessions) else None,
                       "worlds_used": int(len(worlds))}
        return same, fresh, diagnostics

    def draw_field(self, samples: int, laps: int, fresh_stints: int, cars: int, rng: np.random.Generator,
                   exclude_session: str | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
        """Residual paths for every car of one simulated race.

        One sample picks a real decision anchor (a 2024 race at one lap) and gives each car a
        different driver's trajectory from that same race and lap, so race-wide errors (track
        evolution, temperature) stay shared the way they were. Cars beyond the drivers available
        at that anchor get trajectories from random other anchors.
        same: samples x cars x laps; fresh: samples x cars x stints x laps (index = tyre age - 1).
        """
        same_allowed = self.same.exclude(exclude_session)
        fresh_allowed = self.fresh.exclude(exclude_session)
        worlds = np.flatnonzero(self.world_sessions != exclude_session)
        stints = max(fresh_stints, 1)
        same = np.empty((samples, cars, laps))
        fresh = np.empty((samples, cars, stints, laps))
        same_splices, fresh_splices, from_other_races = [], [], 0
        for s in range(samples):
            first = int(worlds[rng.integers(len(worlds))])
            chosen = list(rng.permutation(self.world_groups[self.world_anchor[first]])[:cars])
            if len(chosen) < cars:
                from_other_races += cars - len(chosen)
                chosen += [int(w) for w in worlds[rng.integers(len(worlds), size=cars - len(chosen))]]
            for c, world in enumerate(chosen):
                world_same, world_fresh = self.worlds[int(world)]
                same[s, c] = self.same.continue_from(world_same, laps, rng, same_splices, same_allowed)
                for j in range(stints):
                    start = world_fresh if j == 0 and world_fresh is not None else self.fresh.paths[int(rng.choice(fresh_allowed[1]))]
                    fresh[s, c, j] = self.fresh.continue_from(start, laps, rng, fresh_splices, fresh_allowed)
        diagnostics = {"world": "one real 2024 race anchor per sample, a different driver trajectory per car",
                       "same_set_splices_per_car_path": round(sum(k > 0 for k in same_splices) / (samples * cars), 3),
                       "fresh_set_splices_per_car_path": round(sum(k > 0 for k in fresh_splices) / (samples * cars * stints), 3),
                       "held_beyond_observed_data": sum(k < 0 for k in same_splices + fresh_splices),
                       "cars_from_other_races_share": round(from_other_races / (samples * cars), 4),
                       "excluded_session": exclude_session if exclude_session in set(self.world_sessions) else None,
                       "worlds_used": int(len(worlds))}
        return same, fresh, diagnostics


class MonteCarlo:
    def __init__(self, engine, root: Path | None = None):
        self.engine = engine
        self.root = Path(root) if root else ROOT
        self._banks: dict[str, ResidualBank] = {}
        self._bank_lock = RLock()

    def bank(self, model: str) -> ResidualBank:
        with self._bank_lock:
            if model not in self._banks:
                self._banks[model] = ResidualBank(self.root, model)
            return self._banks[model]

    def _pit_sigma(self, state) -> tuple[float, str]:
        track = track_key(state["race"])
        estimate = self.engine.rules.get("pit_loss_estimates", {}).get("spain" if track == "barcelona" else track)
        if estimate and estimate.get("iqr_s"):
            low, high = estimate["iqr_s"]
            return max(0.1, (high - low) / IQR_TO_SIGMA), f"{track} historical stops: n={estimate.get('n')}, IQR {low}-{high} s"
        return 1.0, "no circuit estimate; assumed sigma 1.0 s"

    def _plan_layout(self, state, stops, cutoff, total):
        """Per future lap: (regime 0=same set / j>=1 = j-th new stint, position index from 0)."""
        stop_laps = {s["lap"]: i for i, s in enumerate(stops)}
        regime, position, stint, age = [], [], 0, 0
        for lap in range(cutoff + 1, total + 1):
            if lap - 1 in stop_laps:
                stint, age = stop_laps[lap - 1] + 1, 0
            age += 1
            regime.append(stint)
            position.append(lap - cutoff - 1 if stint == 0 else age - 1)
        return np.array(regime), np.array(position)

    def _simulate(self, state, plans, cache, flags, model, samples, seed):
        cutoff, total = state["as_of_lap"], int(state["total_laps"])
        laps = total - cutoff
        rng = np.random.default_rng(seed)
        fresh_stints = max((len(p) for p in plans), default=0)
        same, fresh, diagnostics = self.bank(model).draw(samples, laps, fresh_stints, rng, exclude_session=state["session_id"])
        sigma, sigma_source = self._pit_sigma(state)
        pit_draws = rng.normal(0.0, sigma, size=(samples, 2))
        multipliers = np.array([self.engine.rules["sc_assumptions"][flags[lap]]["pace_multiplier"] if lap in flags else 1.0
                                for lap in range(cutoff + 1, total + 1)])
        base_pit = self.engine._pit_loss(state)
        totals = np.empty((samples, len(plans)))
        for c, stops in enumerate(plans):
            rows = self.engine._rows(state, stops)
            base = np.array([cache[self.engine._key(r)] for r in rows])
            regime, position = self._plan_layout(state, stops, cutoff, total)
            residual = np.where(regime == 0, same[:, position],
                                fresh[:, np.maximum(regime - 1, 0), position])
            lap_total = ((base + residual) * multipliers).sum(axis=1)
            pit_total = np.zeros(samples)
            for i, stop in enumerate(stops):
                factor = self.engine.rules["sc_assumptions"][flags[stop["lap"]]]["pit_loss_multiplier"] if stop["lap"] in flags else 1.0
                pit_total += np.maximum(base_pit + pit_draws[:, i], 0.5 * base_pit) * factor
            totals[:, c] = lap_total + pit_total
        diagnostics.update(pit_loss_sigma_s=round(sigma, 3), pit_loss_sigma_source=sigma_source)
        return totals, diagnostics

    @staticmethod
    def _summaries(totals, plans, plan_ids, deterministic):
        fastest = np.argmin(totals, axis=1)
        means = totals.mean(axis=0)
        order = np.argsort(means, kind="stable")
        best = int(order[0])
        result = []
        for rank, c in enumerate(order, 1):
            diff = totals[:, c] - totals[:, best]
            result.append({
                "rank_by_mean": rank, "plan_id": plan_ids[c], "stops": plans[c],
                "deterministic_remaining_time_s": round(deterministic[c], 3),
                "mean_remaining_time_s": round(float(means[c]), 3),
                "p5_remaining_time_s": round(float(np.percentile(totals[:, c], 5)), 3),
                "p50_remaining_time_s": round(float(np.percentile(totals[:, c], 50)), 3),
                "p95_remaining_time_s": round(float(np.percentile(totals[:, c], 95)), 3),
                "probability_fastest_among_candidates": round(float(np.mean(fastest == c)), 4),
                "mean_delta_vs_best_s": round(float(diff.mean()), 3),
                "p5_delta_vs_best_s": round(float(np.percentile(diff, 5)), 3),
                "p95_delta_vs_best_s": round(float(np.percentile(diff, 95)), 3),
                "probability_best_plan_faster_than_this": None if c == best else round(float(np.mean(diff > 0)), 4),
            })
        return result

    def run(self, session_id, driver, as_of_lap, model="xgboost", scenario=None, search_window=15, max_stops=2,
            samples=DEFAULT_SAMPLES, seed=DEFAULT_SEED, candidates=DEFAULT_CANDIDATES):
        import time
        started = time.perf_counter()
        engine = self.engine
        if not isinstance(samples, int) or isinstance(samples, bool) or not 200 <= samples <= 5000:
            raise ValueError("samples must be an integer from 200 through 5000")
        self.bank(model)  # fail closed before any computation when the residual bank is missing
        state = engine._state(session_id, driver, as_of_lap)
        scenario = engine._scenario(state, scenario)
        plans = engine._candidates(state, search_window, max_stops)
        try:
            baseline = engine._baseline_plan(state)
        except ValueError:
            baseline = None
        flags, flag_source = continuation_flags(state, scenario)
        sc = engine.rules["sc_assumptions"]
        cache = engine._predict_cache(state, plans + ([baseline] if baseline is not None and baseline not in plans else []), model)

        def deterministic(stops):
            laps = sum(cache[engine._key(r)] * (sc[flags[r["lap"]]]["pace_multiplier"] if r["lap"] in flags else 1) for r in engine._rows(state, stops))
            pits = sum(engine._pit_loss(state) * (sc[flags[s["lap"]]]["pit_loss_multiplier"] if s["lap"] in flags else 1) for s in stops)
            return laps + pits

        ranked = sorted(plans, key=lambda p: (deterministic(p), engine._plan_id(p)))
        chosen = ranked[:candidates]
        if baseline is not None and baseline not in chosen:
            chosen.append(baseline)
        plan_ids = [engine._plan_id(p) for p in chosen]
        det = [deterministic(p) for p in chosen]
        totals, diagnostics = self._simulate(state, chosen, cache, flags, model, samples, seed)
        summary = self._summaries(totals, chosen, plan_ids, det)
        # Stability: an independent, larger run must give the same order and similar numbers.
        check_totals, _ = self._simulate(state, chosen, cache, flags, model, STABILITY_SAMPLES, seed + 1)
        check = {r["plan_id"]: r for r in self._summaries(check_totals, chosen, plan_ids, det)}
        top3 = [r["plan_id"] for r in summary[:3]]
        check_top3 = sorted(check, key=lambda pid: check[pid]["rank_by_mean"])[:3]
        max_prob_change = max(abs(r["probability_fastest_among_candidates"] - check[r["plan_id"]]["probability_fastest_among_candidates"]) for r in summary)
        delta_changes = [(abs(r["mean_delta_vs_best_s"] - check[r["plan_id"]]["mean_delta_vs_best_s"]),
                          max(0.5, 0.05 * abs(r["mean_delta_vs_best_s"]))) for r in summary]
        max_delta_change = max(change for change, _ in delta_changes)
        stable = top3 == check_top3 and max_prob_change <= 0.03 and all(change <= limit for change, limit in delta_changes)
        best, second = summary[0], summary[1] if len(summary) > 1 else None
        p_best_vs_second = second["probability_best_plan_faster_than_this"] if second else None
        clear = bool(stable and p_best_vs_second is not None and p_best_vs_second >= 0.9)
        deterministic_best = plan_ids[int(np.argmin(det))]
        bank_info = self.bank(model).info
        warnings = ["Monte Carlo samples model error and pit-loss variation only; no safety car, incident, weather or traffic is sampled."]
        if state.get("strategy_mode") == "experimental":
            warnings.append("experimental_scope: residuals come from dry 2024 laps; uncertainty for wet, red-flag or 2026 races is underestimated.")
        if diagnostics["held_beyond_observed_data"]:
            warnings.append("Some sampled paths ran past the longest observed trajectory; the last residual level was held.")
        if not stable:
            warnings.append("unstable: the larger independent run changed the order or the probabilities; treat the ranking as uncertain.")
        key = json.dumps({"scenario": scenario, "samples": samples, "seed": seed, "plans": plan_ids}, sort_keys=True)
        return {
            "session_id": session_id, "driver": driver, "data_cutoff_lap": as_of_lap,
            "data_cutoff_time_s": state.get("data_cutoff_time_s"), "decision_context": state.get("decision_context"),
            "current_flag": state.get("current_flag"), "neutralisation_source": flag_source,
            "method": "residual_trajectory_bootstrap_common_random_numbers",
            "samples": samples, "seed": seed, "candidates": summary,
            "best_plan_id": best["plan_id"], "deterministic_best_plan_id": deterministic_best,
            "best_matches_deterministic": best["plan_id"] == deterministic_best,
            "probability_best_faster_than_second": p_best_vs_second,
            "ranking_status": "clear" if clear else "uncertain",
            "ranking_message": ("在所列假設下，最佳方案比第二名快的模擬機率至少 90%，且加大樣本後排序不變。" if clear
                                else "前兩名的模擬機率差距不夠大，或加大樣本後排序有變；不足以明確排序。"),
            "stability": {"check_samples": STABILITY_SAMPLES, "check_seed": seed + 1, "same_top3_order": top3 == check_top3,
                          "max_probability_change": round(max_prob_change, 4), "max_mean_delta_change_s": round(max_delta_change, 3),
                          "stable": stable, "rule": "same top-3 order; probability change <= 0.03; each mean delta change <= max(0.5 s, 5% of that delta)"},
            "sampling": {**diagnostics, "worlds_available": len(self.bank(model).worlds),
                         "leakage_rule": "trajectories of the analysed race itself are excluded; for a 2024 race, other 2024 races (some later in the season) remain in the bank",
                         "residual_bank": {k: bank_info.get(k) for k in ("sha256", "fit_seasons", "residual_season", "test_season_used", "xgboost_mae_s", "caveats")}},
            "probability_meaning": "「方案 A 比 B 快」的模擬機率，只反映圈速模型誤差與進站損失的變動；不是贏得比賽或名次的機率。",
            "model": model, "model_version": engine._metadata().get("version", "unknown"), "rules_version": engine._rules_version(state),
            "scenario": scenario, "scenario_id": "mc-" + hashlib.sha256(key.encode()).hexdigest()[:10],
            "units": {"time": "s", "probability": "fraction_0_1", "stop_lap": "end of completed lap"},
            "assumptions": engine._assumptions(state, scenario)[2:] + [
                "Lap-time error resampled from 2024 residuals of a 2022-2023 model (whole trajectories as blocks, same-set and first fresh stint drawn together).",
                f"Extra pit loss per stop ~ Normal(0, {diagnostics['pit_loss_sigma_s']} s) around the configured value; {diagnostics['pit_loss_sigma_source']}.",
                "All candidates share the same draws in each sample (common random numbers)."],
            "warnings": warnings, "historical_improvement_verified": False,
            "elapsed_s": round(time.perf_counter() - started, 3),
        }
