"""Shorter tyre stints for the plans the website suggests (configs/site_tyre_limits.json).

Only plans found by a search are limited. A plan typed by the user, the real plan of a race and lap-time
predictions keep the model's own range, and the evaluation scripts keep using the plain engine.
"""
from __future__ import annotations

import json
from pathlib import Path

from simulator.engine import StrategyEngine

LIMITS_PATH = Path(__file__).resolve().parents[1] / "configs" / "site_tyre_limits.json"


class SiteEngine(StrategyEngine):
    """The normal engine; its automatic search also respects the suggested limits."""

    def __init__(self, store=None, models=None):
        super().__init__(store, models)
        self.suggested = json.loads(LIMITS_PATH.read_text(encoding="utf-8"))["suggested_max_total_age_laps"]

    def _within_suggested(self, state, stops) -> bool:
        compound, age, previous = state["compound"], int(state["tyre_age"]), state["as_of_lap"]
        for lap, following in [*((s["lap"], s["compound"]) for s in stops), (int(state["total_laps"]), None)]:
            if lap > previous and age + lap - previous > self.suggested.get(compound, 1000):
                return False
            compound, age, previous = following, 0, lap
        return True

    def _candidates(self, state, search_window, max_stops):
        plans = super()._candidates(state, search_window, max_stops)
        # Too few stops allowed by the question itself: answer it with the model's range instead of refusing.
        return [p for p in plans if self._within_suggested(state, p)] or plans


class SiteFieldEngine(SiteEngine):
    """For FieldSimulator, which reads its search limits from `tyre_usage_limits`."""

    def __init__(self, engine: SiteEngine):
        super().__init__(engine.store, engine.models)
        self.site = engine

    def tyre_usage_limits(self, state):
        usage = super().tyre_usage_limits(state)
        return {**usage, "model_max_total_age_laps": {c: min(n, self.suggested.get(c, n)) for c, n in usage["model_max_total_age_laps"].items()}}

    def _check_tyre_ages(self, state, stops, last_lap=None):
        return self.site._check_tyre_ages(state, stops, last_lap)
