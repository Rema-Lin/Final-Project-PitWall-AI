"""Cross-race numbers recomputed from the source files by a different route, and a menu that refuses the rest."""
from pathlib import Path

import pandas as pd
import pytest

from agents.schemas import HistoryArgs
from agents.service import PitWallService
from data_pipeline.classification import load_classification
from data_pipeline.history_query import SUBJECTS, run, tables
from data_pipeline.names import find_driver, find_team, find_tracks, race_name, team_name

ROOT = Path(__file__).resolve().parents[1]


def ask(**query):
    return run(ROOT, HistoryArgs(**query).model_dump())


@pytest.fixture(scope="module")
def manifest():
    import json
    return json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))


def test_wins_match_the_official_classifications(manifest):
    winners = pd.Series([next(r["driver"] for r in load_classification(ROOT, m["session_id"])["rows"] if r["position"] == 1) for m in manifest if m["season"] == 2026])
    rows = {r["key"]: r["value"] for r in ask(subject="race_results", measure="wins", group_by="driver", seasons=[2026], limit=20)["rows"] if r["value"]}
    assert rows == winners.value_counts().to_dict()


def test_starting_tyres_of_winners_match_lap_one(manifest):
    found = []
    for meta in manifest:
        winner = next(r["driver"] for r in load_classification(ROOT, meta["session_id"])["rows"] if r["position"] == 1)
        laps = pd.read_parquet(ROOT / "data" / "processed" / f"{meta['session_id']}.parquet", columns=["driver", "lap", "compound"])
        found.append(laps.loc[laps["driver"].eq(winner) & laps["lap"].eq(1), "compound"].iloc[0])
    rows = {r["key"]: r["value"] for r in ask(subject="stints", measure="count", group_by="compound", nth=1, finish_within=1)["rows"]}
    expected = pd.Series(found).value_counts().to_dict()
    assert expected.pop("UNKNOWN") == 1  # 2025 Miami: no tyre record for the winner's first laps, so it is not counted
    assert rows == expected


def test_undercut_rate_counts_only_scored_attempts():
    result, raw = ask(subject="undercuts", measure="success_rate", seasons=[2025]), pd.read_parquet(ROOT / "data" / "history" / "undercuts.parquet")
    scored = raw.loc[raw["season"].eq(2025) & raw["won"].notna(), "won"]
    assert result["rows"][0]["cases"] == len(scored) < result["matching_rows"]
    assert result["rows"][0]["hits"] == int(scored.sum()) and result["rows"][0]["value"] == pytest.approx(scored.mean(), abs=1e-4)


def test_pit_lap_of_a_known_race_matches_the_laps():
    laps = pd.read_parquet(ROOT / "data" / "processed" / "2023_italy_R.parquet")
    ham = laps.loc[laps["driver"].eq("HAM") & laps["pit_in"].astype(bool), "lap"].tolist()
    result = ask(subject="pit_stops", measure="average_lap", seasons=[2023], tracks=["italy"], drivers=["HAM"])
    assert result["rows"][0]["value"] == pytest.approx(sum(ham) / len(ham)) and result["rows"][0]["cases"] == len(ham)


def test_share_of_races_counts_races_without_one():
    result = ask(subject="safety_cars", measure="race_share", flags=["SC"], seasons=[2024])
    assert result["rows"][0]["cases"] == 24 and 0 < result["rows"][0]["hits"] < 24


def test_conditions_and_races_are_listed():
    result = ask(subject="undercuts", measure="success_rate", group_by="race", seasons=[2025])
    assert result["conditions"] == ["2025 年"] and result["min_cases"] == 3 and result["small_groups_left_out"] > 0
    assert result["examples"][0]["session_id"] == result["rows"][0]["key"] and result["note"].startswith("歷史統計，不是預測")
    wins = ask(subject="race_results", measure="wins", drivers=["NOR"], seasons=[2026])
    assert all(next(r["driver"] for r in load_classification(ROOT, e["session_id"])["rows"] if r["position"] == 1) == "NOR" for e in wins["examples"])


@pytest.mark.parametrize("query,why", [
    (dict(subject="race_results", measure="success_rate"), "unsupported_query"),
    (dict(subject="safety_cars", measure="count", drivers=["VER"]), "unsupported_query"),
    (dict(subject="race_results", measure="wins", lap_from=5), "unsupported_query"),
    (dict(subject="undercuts", measure="count", finish_within=3), "unsupported_query"),
    (dict(subject="pit_stops", measure="count", drivers=["XXX"]), "no_such_value"),
])
def test_outside_the_menu_is_refused(query, why):
    with pytest.raises(ValueError, match=why):
        ask(**query)


def test_the_tool_validates_before_running():
    service = PitWallService()
    good = service.call_tool("query_history", {"subject": "race_results", "measure": "wins", "drivers": ["VER"]})
    assert good["ok"] and good["data_cutoff_lap"] is None and good["data"]["mode"] == "historical_statistics"
    bad = service.call_tool("query_history", {"subject": "race_results", "measure": "wins", "sql": "select 1"})
    assert not bad["ok"] and bad["error"]["code"] == "invalid_arguments"


def test_tables_are_fresh_and_cover_every_race(manifest):
    data = tables(ROOT)
    assert set(SUBJECTS) < set(data) and len(data["races"]) == len(manifest) == data["race_results"]["session_id"].nunique()


def test_names_people_type():
    assert (find_driver("漢米爾頓"), find_driver("Max Verstappen"), find_driver("nor"), find_driver("某人")) == ("HAM", "VER", "NOR", None)
    assert (find_team("法拉利"), find_team("小紅牛"), find_team("紅牛"), find_team("RB")) == ("Ferrari", "Racing Bulls", "Red Bull", "Racing Bulls")
    assert team_name("McLaren Mercedes") == "McLaren" and team_name("Alfa Romeo Ferrari") == "Sauber"
    assert find_tracks("西班牙", [2026]) == ["madrid"] and find_tracks("西班牙", [2025]) == ["spain"] and find_tracks("蒙扎") == ["italy"] and find_tracks("火星") == []
    assert race_name("2026_saopaulo_R") == "2026 年巴西站"


def test_places_gained_count_from_the_end_of_lap_one():
    """One row per finisher: place after lap 1 minus the official result; a retired car has none."""
    rows = tables(ROOT)["race_results"].query("session_id == '2024_saopaulo_R'").set_index("driver")
    assert rows.loc["VER", "gained"] == 11 and rows.loc["VER", "finish"] == 1
    out = {r["driver"] for r in load_classification(ROOT, "2024_saopaulo_R")["rows"] if not r["finished"]}
    assert out and rows.loc[sorted(out & set(rows.index)), "gained"].isna().all()
    best = ask(subject="race_results", measure="most_gained", group_by="race", drivers=["ALO"], limit=3)
    assert best["rows"][0]["cases"] == 1 and "起跑排位" in best["note"]  # one driver has one result per race, so a single row is enough
