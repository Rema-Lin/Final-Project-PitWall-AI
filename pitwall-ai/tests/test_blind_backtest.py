"""Scoring arithmetic, the pass rule, the one-time holdout and the completeness rules."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_pipeline.completeness import check_session
from scripts import blind_backtest as blind

ROOT = Path(__file__).resolve().parents[1]
STATISTICS = {"seed": 1, "resamples": 500, "interval": .95}


def test_compare_weights_by_case_and_resamples_races():
    out = blind.compare([(10, 10, 20), (30, 15, 45), (0, 0, 0)], STATISTICS)
    assert (out["races"], out["cases"], out["system"], out["simple_rule"]) == (2, 40, .625, 1.625)
    assert out["difference"] == -1.0 and out["difference_95"] == [-1.0, -1.0]
    assert blind.compare([], STATISTICS) == {"races": 0, "cases": 0}


def test_auc_ranks_and_handles_one_sided_samples():
    assert blind.auc(np.array([0, 0, 1, 1]), np.array([.1, .4, .35, .8])) == .75
    assert blind.auc(np.array([0, 1]), np.array([.5, .5])) == .5
    assert blind.auc(np.array([0, 0]), np.array([.1, .2])) is None


@pytest.mark.parametrize("interval,holdout,expected", [
    ([-.5, -.1], None, "advantage"), ([-.5, .0], None, "no_advantage"), ([-.5, .1], {"cases": 5, "difference": -1}, "no_advantage"),
    ([-.5, -.1], {"cases": 5, "difference": -.1}, "advantage"), ([-.5, -.1], {"cases": 5, "difference": .1}, "not_confirmed"),
    ([-.5, -.1], {"cases": 0}, "advantage")])
def test_verdict_follows_the_protocol(interval, holdout, expected):
    assert blind.verdict({"difference_95": interval}, holdout) == expected


def test_scores_come_from_the_served_answers():
    from data_pipeline.store import RaceStore
    from simulator.short_term import ShortTerm
    meta = next(m for m in json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8")) if m["session_id"] == "2024_bahrain_R")
    scored, engine = blind.score_short_term(ROOT, meta), ShortTerm(RaceStore())
    assert len(scored["rejoin"]) > 30 and len(scored["undercut"]) > 5
    for case in scored["rejoin"][::6]:
        served = engine.outlook("2024_bahrain_R", case["driver"], case["lap"])["rejoin"]
        assert (served["position"], served["low"], served["high"], served["simple_rule_position"]) == (case["position"], case["low"], case["high"], case["simple"])
    for duel in scored["undercut"][::4]:
        served = engine.outlook("2024_bahrain_R", duel["attacker"], duel["lap"])["undercut"]["attack"]
        assert (served["driver"], served["success_rate"]) == (duel["rival"], duel["rate"])


def test_published_report_matches_its_own_cases():
    report = json.loads((ROOT / "reports/blind/blind_test.json").read_text(encoding="utf-8"))
    cases = json.loads((ROOT / "reports/blind/blind_cases.json").read_text(encoding="utf-8"))
    rejoin = [c for race in cases for c in race["rejoin"] if not c["neutralised"]]
    pooled = report["pooled"]["rejoin"]
    assert len(rejoin) == pooled["cases"]
    assert np.mean([abs(c["position"] - c["actual"]) for c in rejoin]) == pytest.approx(pooled["system"], abs=1e-4)
    seasons = {race["session_id"][:4] for race in cases}
    assert seasons == {"2025", "2026"} and not {r["session_id"] for r in cases} & set(blind.protocol()["splits"]["holdout"]["sessions"])
    final = report["holdout_2026"]
    assert report["verdicts"] == {q: blind.verdict(report["pooled"][q], final and final["scores"][q]) for q in blind.QUESTIONS}


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(blind, "OUT", tmp_path / "blind")
    monkeypatch.setattr(blind, "run_races", lambda root, races: pytest.fail("must not score"))
    return tmp_path


def test_holdout_needs_a_freeze_and_unchanged_files(sandbox, monkeypatch):
    with pytest.raises(SystemExit, match="還沒凍結"):
        blind.holdout(sandbox)
    blind.freeze()
    monkeypatch.setattr(blind, "frozen_hashes", lambda: {name: "changed" for name in blind.protocol()["frozen_files"]})
    with pytest.raises(SystemExit, match="被改過"):
        blind.holdout(sandbox)


def test_holdout_runs_once_and_blocks_a_new_freeze(sandbox):
    blind.OUT.mkdir()
    (blind.OUT / "holdout_2026.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="只能跑一次"):
        blind.holdout(sandbox)
    with pytest.raises(SystemExit, match="不能重新凍結"):
        blind.freeze()


@pytest.fixture
def one_race(tmp_path):
    sid = "2026_saopaulo_R"
    parts = [f"data/processed/{sid}.parquet", f"data/raw/{sid}_laps.parquet", f"data/official/{sid}.json",
             "data/official/sources.json", f"data/raw/{sid}_archive/rcm.json"]
    for part in parts:
        (tmp_path / part).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / part, tmp_path / part)
    for name in ("drivers.json", "weather.json"):  # only their presence is checked; they are not published
        (tmp_path / f"data/raw/{sid}_archive" / name).write_text("{}", encoding="utf-8")
    return tmp_path, sid


def test_complete_race_is_included_and_gaps_leave_it_out(one_race):
    root, sid = one_race
    assert check_session(root, sid)["included"]
    path = root / "data/processed" / f"{sid}.parquet"
    good = pd.read_parquet(path)
    winner = json.loads((root / f"data/official/{sid}.json").read_text(encoding="utf-8"))["rows"][0]["driver"]
    gaps = good.copy()
    gaps.loc[gaps["driver"].eq(winner) & gaps["lap"].between(10, 15), "tyre_age"] = np.nan  # 6 of 71 laps
    gaps.to_parquet(path, index=False)
    result = check_session(root, sid)
    assert not result["included"] and result["problems"][0].startswith(f"incomplete_finisher: {winner}")
    few = good.copy()
    few.loc[few["driver"].eq(winner) & few["lap"].between(10, 11), "tyre_age"] = np.nan  # with one untimed lap: 3 of 71
    few.to_parquet(path, index=False)
    assert check_session(root, sid)["included"]
    good.drop(columns="rainfall").to_parquet(path, index=False)
    assert check_session(root, sid)["problems"] == ["missing_fields: rainfall"]


def test_missing_file_or_short_timing_leaves_a_race_out(one_race):
    root, sid = one_race
    raw = root / "data/raw" / f"{sid}_laps.parquet"
    frame = pd.read_parquet(raw)
    frame.loc[frame["LapNumber"] <= 60].to_parquet(raw, index=False)
    assert any(p.startswith("race_laps_differ: timing 60") for p in check_session(root, sid)["problems"])
    (root / f"data/raw/{sid}_archive/rcm.json").unlink()
    assert check_session(root, sid)["problems"] == ["missing_files: rcm.json"]
