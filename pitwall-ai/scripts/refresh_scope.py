"""Build per-driver decision defaults and an auditable current-scope manifest."""
from __future__ import annotations
import json
from pathlib import Path
from data_pipeline.store import RaceStore
from simulator.engine import StrategyEngine

ROOT = Path(__file__).resolve().parents[1]


def availability(engine, sid, driver, preferred=20, field=None):
    from simulator.field import FieldSimulator
    field = field if field is not None else FieldSimulator(engine=engine)
    meta = next(r for r in engine.store.list_races() if r["session_id"] == sid)
    frame = engine.store.laps(sid)
    laps = sorted(set(int(n) for n in frame.loc[frame.driver.eq(driver), "lap"] if n < meta["total_laps"]), key=lambda n: (abs(n-preferred), n))
    failures = []
    for lap in laps:
        try:
            state = engine._state(sid, driver, lap)
            # A bounded single-car plan verifies age and event constraints too.
            engine._candidates(state, 15, 2)
            # The main UI starts a whole-field analysis. A single-car-valid lap can
            # still be unusable because another car is lapped or has unknown tyres.
            context = field._context(sid, lap, "model_best", None, "xgboost", anchor_driver=driver)
            if driver not in context.cars:
                raise ValueError("driver_not_in_field: selected car is not observable at this cutoff")
            return {"driver": driver, "lap": lap, "compound": state["compound"], "pace_basis": state["pace_basis"]}
        except ValueError as exc:
            failures.append({"lap": lap, "reason": str(exc)})
    return {"driver": driver, "lap": None, "reasons": failures[:3]}


def main():
    from simulator.field import FieldSimulator
    store = RaceStore(); engine = StrategyEngine(store=store)
    field = FieldSimulator(engine=engine)
    races = []
    for meta in store.list_races():
        # Evaluate a race's usual demonstration driver, then others if unavailable.
        frame = store.laps(meta["session_id"])
        last = frame.groupby("driver")["lap"].max().to_dict()
        drivers = sorted(meta["drivers"], key=lambda d: (last.get(d, 0) < 25, d != "VER", d))
        choices = []
        for driver in drivers:
            choice = availability(engine, meta["session_id"], driver, field=field)
            choices.append(choice)
            if choice["lap"] is not None:
                break
        races.append({"session_id": meta["session_id"], "track": meta["track"], **{k: meta[k] for k in ("strategy_mode", "strategy_note")}, "default": choices[-1]})
        print(meta["session_id"], choices[-1]["driver"], choices[-1]["lap"], flush=True)
    report = {"races": len(races), "tracks": len({r["track"] for r in races}), "available": sum(r["default"]["lap"] is not None for r in races), "sessions": races}
    destination = ROOT / "reports/strategy_coverage.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(destination)


if __name__ == "__main__":
    main()
