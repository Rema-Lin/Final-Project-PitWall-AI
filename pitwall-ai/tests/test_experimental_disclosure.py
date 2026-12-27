"""Experimental state disclosures use only known conditions, never whole-race future flags."""
from data_pipeline.store import RaceStore


def test_experimental_wet_state_discloses_observed_pace_assumptions():
    state = RaceStore().state("2025_australia_R", "VER", 20)
    assert state["strategy_mode"] == "experimental"
    assert "實驗試算" in state["strategy_note"] and "假設" in state["strategy_note"]
    assert state["assumptions"]
    assert "這場實際出現過紅旗" not in state["strategy_note"]


def test_new_regulation_state_discloses_unverified_extrapolation():
    state = RaceStore().state("2026_saopaulo_R", "VER", 20)
    assert "2026 新車規未經模型驗證" in state["strategy_note"]
    assert "實驗試算" in state["strategy_note"]
