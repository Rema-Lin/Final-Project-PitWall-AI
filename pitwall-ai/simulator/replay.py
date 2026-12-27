"""Turn model time into a shared replay clock; these are not GPS positions."""
from __future__ import annotations


def strategy_timeline(plan: dict, state: dict) -> list[dict]:
    """Keep normal driving and extra pit loss separate, charging each once.

    Progress is measured in completed laps along a simplified centreline.
    A pit segment holds progress at the finish line while the scene shows
    a schematic pit-lane visit. Its duration is the model's *extra* loss,
    not a measurement of the full time spent driving through the pit lane.
    """
    elapsed = 0.0
    compound = state["compound"]
    segments = []
    stops = {int(stop["lap"]): stop for stop in plan.get("stop_details", [])}
    cutoff = int(state["as_of_lap"])
    scenario = plan.get("scenario")

    def flag(lap):
        return scenario["kind"] if scenario and scenario["start_lap"] <= lap <= scenario["end_lap"] else "GREEN"

    def add_pit(lap):
        nonlocal elapsed, compound
        stop = stops.get(lap)
        if stop is None:
            return
        loss = float(stop["extra_loss_s"])
        segments.append({
            "kind": "pit", "lap": lap,
            "start_time_s": round(elapsed, 6), "end_time_s": round(elapsed + loss, 6),
            "duration_s": loss, "lap_time_s": 0.0, "pit_loss_s": loss,
            "compound": stop["compound"], "from_compound": compound, "tyre_age": 0,
            "scenario": flag(lap), "track_status": flag(lap),
            "progress_from": lap, "progress_to": lap,
            "label": "schematic_pit_visit_extra_loss_only",
        })
        elapsed += loss
        compound = stop["compound"]

    add_pit(cutoff)
    for prediction in plan.get("predictions", []):
        lap = int(prediction["lap"])
        duration = float(prediction["lap_time_s"])
        compound = prediction["compound"]
        segments.append({
            "kind": "lap", "lap": lap,
            "start_time_s": round(elapsed, 6), "end_time_s": round(elapsed + duration, 6),
            "duration_s": duration, "lap_time_s": duration, "pit_loss_s": 0.0,
            "compound": compound, "from_compound": compound,
            "tyre_age": prediction["tyre_age"],
            "scenario": prediction.get("scenario", "GREEN"),
            "track_status": prediction.get("scenario", "GREEN"),
            "progress_from": lap - 1, "progress_to": lap,
        })
        elapsed += duration
        add_pit(lap)
    return segments
