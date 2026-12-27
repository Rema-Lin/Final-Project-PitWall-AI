"""Decision defaults must be usable by the main whole-field analysis."""
from data_pipeline.store import RaceStore
from simulator.engine import StrategyEngine
from simulator.field import FieldSimulator
from scripts.refresh_scope import availability


def test_single_car_valid_but_lapped_default_uses_another_observable_lap():
    engine = StrategyEngine(store=RaceStore())
    field = FieldSimulator(engine=engine)
    default = availability(engine, "2022_austria_R", "VER", field=field)
    assert default["lap"] is not None and default["lap"] != 20
    result = field.optimize_time("2022_austria_R", "VER", default["lap"])
    assert result["recommended"]["race_time_from_cutoff_s"] > 0
