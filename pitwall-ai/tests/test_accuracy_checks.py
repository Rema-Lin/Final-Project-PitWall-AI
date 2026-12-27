"""The season, luck and safety-car checks: held-out seasons, scoring arithmetic, and reports that match their own cases."""
import json

import pandas as pd
import pytest

from scripts import accuracy_by_season as seasons, safety_car_check as safety
from scripts.blind_backtest import OUT, protocol
import simulator.short_term as served

ONCE = {**protocol()["statistics"], "resamples": 50}


def report(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def test_a_fitted_season_is_answered_by_the_model_without_it(monkeypatch):
    meta = next(m for m in json.loads((seasons.ROOT / "data" / "manifest.json").read_text(encoding="utf-8")) if m["season"] == 2023)
    original, model, used = served.ShortTerm, object(), []
    monkeypatch.setitem(seasons._held, 2023, (model, {"pit_loss_assumptions_s": {}}))
    monkeypatch.setattr(seasons, "score_short_term", lambda root, m: used.append(served.ShortTerm(None, root)) or {"rejoin": []})
    assert seasons.answer_race(meta) == {"session_id": meta["session_id"], "stops": []}
    assert used[0].model is model and used[0].loss(meta["race"]) == (23.0, False)
    assert served.ShortTerm is original


def test_pit_losses_leave_the_season_out(monkeypatch):
    rows = pd.DataFrame([{"season": s, "race": f"{s}_bahrain_R", "session_id": f"{s}_bahrain_R", "driver": "NOR"} for s in (2022, 2023, 2024, 2025)])
    seen = []
    monkeypatch.setattr(seasons.pd, "read_parquet", lambda path: rows)
    monkeypatch.setattr(seasons, "stop_losses", lambda group: seen.append(int(group["season"].iloc[0])) or [20.0])
    seasons.pit_losses_without(2023)
    assert sorted(seen) == [2022, 2024]


def test_race_by_race_comparison():
    stops = pd.DataFrame({"session_id": ["a", "a", "b", "c"], "actual": [1, 2, 3, 4], "position": [1, 2, 5, 4], "simple": [2, 2, 3, 4]})
    result = seasons.against(stops, "simple", ONCE)
    assert (result["races_better"], result["races_worse"], result["races_tied"], result["chance_if_equal"]) == (1, 1, 1, 1.0)
    assert (result["mean_error"], result["exact"], result["within_one"]) == (.25, .75, 1.0)


def test_season_report_matches_its_own_cases():
    saved = report("accuracy_by_season.json")
    stops = pd.DataFrame(saved["stops"])
    assert saved["races"] == 113 and saved["same_as_blind_test"] == {"races_compared": 45, "different": []}
    assert saved["all_seasons"]["stops"] == len(stops) and saved["all_seasons"]["system"] == seasons.summary(stops, "position")
    circuit = stops.loc[stops["track"].eq(seasons.CIRCUIT)]
    assert saved["circuit"]["simple"]["mean_error"] == seasons.summary(circuit, "simple")["mean_error"]
    assert (OUT / "ACCURACY_BY_SEASON.md").read_text(encoding="utf-8") == seasons.markdown(saved)


def test_safety_car_report_matches_its_own_cases():
    saved = report("safety_car_check.json")
    assert saved["mode"] == "hindsight_review" and saved["scores"]["all"] == safety.summary(pd.DataFrame(saved["stops"]))
    assert saved["scores"]["all"]["events"] + len(saved["refused"]) == len(safety.events())
    assert (OUT / "SAFETY_CAR_CHECK.md").read_text(encoding="utf-8") == safety.markdown(saved)
