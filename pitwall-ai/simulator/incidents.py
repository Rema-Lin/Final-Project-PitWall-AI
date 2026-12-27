"""Random safety cars, virtual safety cars and retirements for the field Monte Carlo.

Probabilities come from `artifacts/incident_bank.json` (`python -m ml.incidents`, 2022-2024 only).
The analysed race is removed from the bank before the rates are refitted, so a 2022-2024 race
never informs its own random events. Sampling mirrors the bank's definitions exactly: a lap can
start an event only if the previous lap was green; each sampled event is a whole real event
(its length and lap-by-lap pace multipliers); retirements are a constant per-lap hazard.

Not sampled: red flags, weather, damage, penalties, and any link between a retirement and the
safety car it may cause. These are explicit assumptions, not estimated effects.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data_pipeline.tracks import track_key
from ml.incidents import BINS, fit, progress_bin

ROOT = Path(__file__).resolve().parents[1]


class IncidentModel:
    def __init__(self, root: Path | None = None):
        root = Path(root) if root else ROOT
        path = root / "artifacts" / "incident_bank.json"
        if not path.exists():
            raise FileNotFoundError("incident_bank_unavailable: run python -m ml.incidents first")
        self.bank = json.loads(path.read_text(encoding="utf-8"))
        self.variant = self.bank["chosen_variant"]
        # Season weighting of the retirement rate, chosen inside 2022-2024 (older banks: pooled).
        self.retirement_scheme = self.bank.get("retirement_scheme", "pooled")
        self._fits: dict = {}

    def calibrate(self, race: str, exclude_session: str | None = None) -> dict:
        """Rates for one circuit, refitted without the analysed race."""
        key = (track_key(race), exclude_session)
        if key in self._fits:
            return self._fits[key]
        records = [r for r in self.bank["races"] if r["session_id"] != exclude_session]
        model = fit(records, self.variant, self.retirement_scheme)
        track = track_key(race)
        library = {kind: [e for r in records for e in r["events"] if e["kind"] == kind and not e["reaches_finish"]]
                   for kind in ("SC", "VSC")}
        excluded = exclude_session if any(r["session_id"] == exclude_session for r in self.bank["races"]) else None
        result = {"variant": self.variant, "track": track,
                  "circuit_factor": model["circuit_factor"].get(track, 1.0),
                  "circuit_known": track in model["circuit_factor"] or not model["circuit_factor"],
                  "hazard_by_third": [h * model["circuit_factor"].get(track, 1.0) for h in model["base_hazard_by_third"]],
                  "share_sc": model["share_sc"], "retirement_hazard_per_car_lap": model["retirement_hazard_per_car_lap"],
                  "retirement_scheme": model["retirement_scheme"],
                  "library": library, "events_in_bank": model["events"], "sessions": model["sessions"],
                  "excluded_session": excluded, "fit_seasons": self.bank["fit_seasons"]}
        self._fits[key] = result
        while len(self._fits) > 16:
            self._fits.pop(next(iter(self._fits)))
        return result

    @staticmethod
    def summary(calibrated: dict, cutoff: int, total: int) -> dict:
        """Readable rates for the output (no event library)."""
        laps = range(cutoff + 1, total + 1)
        hazard = [calibrated["hazard_by_third"][progress_bin(lap, total)] for lap in laps]
        return {"variant": calibrated["variant"], "track": calibrated["track"], "circuit_factor": round(calibrated["circuit_factor"], 4),
                "hazard_per_green_lap_by_race_third": [round(h, 5) for h in calibrated["hazard_by_third"]],
                "share_sc": calibrated["share_sc"],
                "probability_at_least_one_event_if_green": round(1 - float(np.prod([1 - h for h in hazard])), 4),
                "retirement_hazard_per_car_lap": calibrated["retirement_hazard_per_car_lap"],
                "retirement_season_weighting": calibrated.get("retirement_scheme", "pooled"),
                "events_in_bank": calibrated["events_in_bank"], "sessions_in_bank": calibrated["sessions"],
                "excluded_session": calibrated["excluded_session"], "fit_seasons": calibrated["fit_seasons"],
                "sc_events_in_library": len(calibrated["library"]["SC"]), "vsc_events_in_library": len(calibrated["library"]["VSC"])}

    @staticmethod
    def sample_events(calibrated: dict, rng: np.random.Generator, cutoff: int, total: int, fixed: dict) -> list[dict]:
        """One sample's random SC/VSC events after the cutoff. `fixed` = laps already flagged
        (current-flag continuation or a user scenario); events never overwrite them."""
        events, lap = [], cutoff + 1
        while lap <= total:
            if lap in fixed or (lap - 1) in fixed:  # only a lap after a green lap can start an event
                lap += 1
                continue
            hazard = calibrated["hazard_by_third"][progress_bin(lap, total)]
            if rng.random() >= hazard:
                lap += 1
                continue
            kind = "SC" if rng.random() < calibrated["share_sc"] else "VSC"
            library = calibrated["library"][kind] or calibrated["library"]["SC" if kind == "VSC" else "VSC"]
            source = library[int(rng.integers(len(library)))]
            laps = []
            for offset, multiplier in enumerate(source["pace_multipliers"]):
                if lap + offset > total or (lap + offset) in fixed:
                    break
                laps.append({"lap": lap + offset, "pace_multiplier": multiplier})
            events.append({"kind": source["kind"], "start_lap": lap, "laps": laps})
            lap = laps[-1]["lap"] + 2  # the lap after an event is green by definition, so it cannot start one
        return events

    @staticmethod
    def sample_retirements(calibrated: dict, rng: np.random.Generator, drivers: list[str], cutoff: int, total: int) -> dict:
        """driver -> laps completed before retiring, for cars that retire before the finish."""
        hazard = calibrated["retirement_hazard_per_car_lap"]
        if hazard <= 0:
            return {}
        out = {}
        for driver, laps in zip(drivers, rng.geometric(hazard, size=len(drivers))):
            if cutoff + int(laps) <= total:
                out[driver] = cutoff + int(laps) - 1  # retires during lap cutoff + laps
        return out


__all__ = ["IncidentModel", "BINS"]
