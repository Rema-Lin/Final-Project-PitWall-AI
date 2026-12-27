"""Train on earlier seasons only, let the program choose the method on them, then answer the next season.

Rules, candidate methods and simple rules: configs/walk_forward_protocol.json. The questions are the
blind test's own (`score_short_term` is run once per race with a recorder in place of the model).
The saved model, its settings and the other reports are not changed.

    python -m scripts.walk_forward            # several minutes; writes reports/blind/walk_forward.json and WALK_FORWARD.md
    python -m scripts.walk_forward --report   # only writes WALK_FORWARD.md again from the saved results
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "3")  # four workers share the machine

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import pickle
import tempfile
import time

import numpy as np
import pandas as pd

from data_pipeline.classification import announced_laps
from data_pipeline.store import RaceStore
from data_pipeline.tracks import track_key
import ml.short_term as st
import scripts.blind_backtest as blind
from scripts.blind_backtest import OUT, ROOT, WORKERS, compare, digest
from scripts.estimate_pit_loss import stop_losses
import simulator.short_term as served

PROTOCOL = ROOT / "configs" / "walk_forward_protocol.json"
BANDS = {"no_gap": (0.0, 3.5), "bands_3": (0.0, 1.5, 2.5, 3.5), "bands_5": st.UNDERCUT_BANDS}
RACE_FOLDS = 5
_races: dict = {}  # session_id -> everything recorded about one race


def protocol() -> dict:
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


def candidates(question: str) -> list[dict]:
    options = protocol()["candidates"][question]
    return [dict(zip(options, values)) for values in product(*options.values())]


def key(method: dict) -> str:
    return "|".join(str(v) for v in method.values())


# ---------------------------------------------------------------------------- what was asked
def recent_pace(frame: pd.DataFrame, laps: int) -> pd.Series:
    """The pace of `ml.short_term.lap_features` with another number of recent laps (3 there)."""
    f = frame.sort_values(["driver", "lap"]).reset_index(drop=True)
    lap_time = pd.to_numeric(f["lap_time_s"], errors="coerce")

    def median(mask):
        kept = lap_time.where(mask).dropna()
        found = kept.groupby(f.loc[kept.index, "driver"], sort=False).rolling(laps, min_periods=1).median().droplevel(0)
        return found.reindex(f.index).groupby(f["driver"], sort=False).ffill()

    usable = lap_time.between(20, 300) & ~f["pit_in"].astype(bool) & ~f["pit_out"].astype(bool)
    return median(f["clean"].astype(bool) & usable).fillna(median(usable))


class Recorder:
    """Stands in for the model: keeps every question exactly as the blind test asks it."""
    ANSWER = {"position": 1, "low": 1, "high": 1, "probabilities": [1.0], "traffic_probability": 0.0, "car_ahead": None,
              "gap_ahead_s": None, "car_behind": None, "gap_behind_s": None}

    def __init__(self):
        self.stops, self.laps, self.limit = [], None, None

    def rejoin(self, me, rivals, loss_s, limit=None):
        self.stops.append((me, rivals))
        return self.ANSWER

    def stop_probability(self, rows, horizon=st.PIT_HORIZON, limit=None):
        self.laps, self.limit = rows, limit
        return np.zeros(len(rows))

    def tyre_age_rule(self, rows):
        return np.zeros(len(rows))

    def undercut(self, gap_s):
        return None if st.undercut_band(gap_s) is None else {"rate": 0.0, "cases": 0, "successes": 0, "low_s": 0.0, "high_s": 0.0}


def record(meta: dict) -> dict:
    store, originals = RaceStore(ROOT), (st.lap_features, served.ShortTerm)
    race = {"meta": meta, "season": int(meta["season"]), "stops": {}, "fit": {}}
    for laps in protocol()["candidates"]["rejoin"]["pace_laps"]:
        recorder = Recorder()

        def features(frame, total_laps):
            return originals[0](frame, total_laps).assign(pace_s=lambda _: recent_pace(frame, laps))

        class Recording(originals[1]):
            model = property(lambda self: recorder)

            def loss(self, race):
                return 23.0, False

        st.lap_features = blind.lap_features = features
        served.ShortTerm = Recording
        try:
            asked = blind.score_short_term(ROOT, meta)
            race["fit"][laps] = st.race_data(store.laps(meta["session_id"]), meta, 23.0, announced_laps(meta, ROOT))
        finally:
            st.lap_features = blind.lap_features = originals[0]
            served.ShortTerm = originals[1]
        assert len(asked["rejoin"]) == len(recorder.stops)
        race["stops"][laps] = [{"driver": c["driver"], "lap": c["lap"], "actual": c["actual"], "me": me, "rivals": rivals}
                               for c, (me, rivals) in zip(asked["rejoin"], recorder.stops) if not c["neutralised"]]
        race.update(laps=recorder.laps, limit=recorder.limit, duels=[(d["gap_s"], float(d["won"])) for d in asked["undercut"] if d["scored"]])
    return race


def pit_loss_samples() -> dict:
    events = pd.read_parquet(ROOT / "data" / "events.parquet")
    return {sid: [x for _, group in frame.groupby("driver") for x in stop_losses(group)] for sid, frame in events.groupby("session_id")}


# ---------------------------------------------------------------------------- fitting one set of races, answering another
def pit_losses(train: list[str], kind: str) -> dict:
    """Race name -> seconds, measured on the training races only."""
    by_track: dict = {}
    for sid in train:
        by_track.setdefault(track_key(_races[sid]["meta"]["race"]), []).extend(_races[sid]["losses"])
    if kind == "overall":
        flat = round(float(np.median([x for v in by_track.values() for x in v])), 1)
        return {"flat": flat}
    return {"pit_loss_assumptions_s": {k: round(float(np.median(v)), 1) for k, v in by_track.items() if v}}


def loss_for(losses: dict, race: str) -> float:
    return losses["flat"] if "flat" in losses else st.pit_loss(losses, race)


def groups(sessions: list[str]) -> dict:
    """Which races are held out together: whole seasons, or five groups of races when there is one season."""
    seasons = {sid: _races[sid]["season"] for sid in sessions}
    return seasons if len(set(seasons.values())) > 1 else {sid: i % RACE_FOLDS for i, sid in enumerate(sorted(sessions))}


class Inputs:
    """A stop model that sees only some of the columns."""

    def __init__(self, model, columns):
        self.model, self.columns = model, columns

    def fit(self, x, y):
        self.model.fit(x[self.columns], y)
        return self

    def predict_proba(self, x):
        return self.model.predict_proba(x[self.columns])


def stop_model(kind: str, inputs: str) -> Inputs:
    columns = [c for c in st.PIT_FEATURES if inputs == "all" or c != "recent_stops"]
    if kind == "logistic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return Inputs(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), columns)
    return Inputs(st._stop_model().set_params(max_depth=int(kind.split("_")[1])), columns)


def fit_stops(rows: pd.DataFrame, horizon: int, kind: str, inputs: str) -> tuple:
    """The fitted model and its recalibration on races it had not seen."""
    x, y = st.pit_inputs(rows), rows[f"y{horizon}"].to_numpy()
    fold = rows["session_id"].map(groups(sorted(rows["session_id"].unique()))).to_numpy()
    held = np.zeros(len(rows))
    for one in np.unique(fold):
        out = fold == one
        held[out] = stop_model(kind, inputs).fit(x[~out], y[~out]).predict_proba(x[out])[:, 1]
    return stop_model(kind, inputs).fit(x, y), st._recalibrate(held, y)


def duel_rates(train: list[str], table: str):
    pairs = pd.concat([p for p in (_races[s]["fit"][3]["pairs"] for s in train) if len(p)], ignore_index=True)
    pairs = pairs.loc[pairs["scored"].astype(bool)]
    gap, won = pairs["gap_s"].to_numpy(float), pairs["won"].to_numpy(float)
    if table == "logistic":
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression().fit(gap[:, None], won)
        return lambda g: float(model.predict_proba([[g]])[0, 1])
    edges, index = BANDS[table], lambda g: int(np.searchsorted(BANDS[table], g, side="left")) - 1
    band = np.array([index(g) for g in gap])
    rates = [float(won[band == i].mean()) if (band == i).any() else float(won.mean()) for i in range(len(edges) - 1)]
    return lambda g: rates[index(g)]


def answer(job: tuple) -> dict:
    """Every candidate and simple rule, fitted on `train` and scored race by race on `test`."""
    train, test, name = job
    assert not set(train) & set(test)
    out = {"name": name, "rejoin": {}, "rival_pit": {}, "undercut": {}, "positions": {}}

    five = st._stop_rows([_races[s]["fit"][3] for s in train], st.PIT_HORIZON)
    rule = st.ShortTermModel({"tyre_age_rule": st._tyre_age_table(five)}, {}, {})
    options = protocol()["candidates"]["rival_pit"]
    fitted = {(kind, inputs): fit_stops(five, st.PIT_HORIZON, kind, inputs) for kind, inputs in product(options["model"], options["inputs"])}

    def stops(predict):
        total = lambda race: (len(race["laps"]), float(((predict(race) - race["laps"]["y"].to_numpy(float)) ** 2).sum()))
        return {sid: total(_races[sid]) if len(_races[sid]["laps"]) else (0, 0.0) for sid in test}

    for method in candidates("rival_pit"):
        model, calibration = fitted[(method["model"], method["inputs"])]
        chosen = st.ShortTermModel({}, {st.PIT_HORIZON: model}, {st.PIT_HORIZON: calibration if method["recalibrated"] else (0.0, 1.0)})
        out["rival_pit"][key(method)] = stops(lambda race: chosen.stop_probability(race["laps"], st.PIT_HORIZON, race["limit"]))
    out["rival_pit"]["simple"] = stops(lambda race: rule.tyre_age_rule(race["laps"]))

    for name_, table in [(key(m), m["table"]) for m in candidates("undercut")] + [("simple", "no_gap")]:
        rate = duel_rates(train, table)
        out["undercut"][name_] = {sid: (len(_races[sid]["duels"]), sum((rate(g) - won) ** 2 for g, won in _races[sid]["duels"])) for sid in test}

    one = st._stop_rows([_races[s]["fit"][3] for s in train], 1)
    model, calibration = fit_stops(one, 1, "trees_4", "all")  # the chance of a rival stop uses the current settings
    next_stop = st.ShortTermModel({}, {1: model}, {1: calibration})
    for laps, kind in product(*(protocol()["candidates"]["rejoin"][k] for k in ("pace_laps", "pit_loss"))):
        losses = pit_losses(train, kind)
        params = st._rejoin_table([{**_races[s]["fit"][laps], "loss_s": loss_for(losses, _races[s]["meta"]["race"])} for s in train])
        found = {a: {} for a in ("plain", "errors", "errors_and_rival_stops")}
        for sid in test:
            loss_s = loss_for(losses, _races[sid]["meta"]["race"])
            for case in _races[sid]["stops"][laps]:
                me, rivals, where = case["me"], case["rivals"], (sid, case["driver"], case["lap"])
                chance = np.nan_to_num(next_stop.stop_probability(rivals, 1, _races[sid]["limit"])) if len(rivals) else np.zeros(0)
                mine, arrive = st.arrivals(me, rivals, loss_s, params["out_lap_share"])
                found["plain"][where] = 1 + int((arrive < mine).sum())
                found["errors"][where] = st.rejoin_distribution(me, rivals, loss_s, params)["position"]
                found["errors_and_rival_stops"][where] = st.rejoin_distribution(me, rivals, loss_s, params, chance)["position"]
        for kind_of_answer, positions in found.items():
            out["positions"][key({"pace_laps": laps, "pit_loss": kind, "answer": kind_of_answer})] = positions
    limits = protocol()["simple_rules"]["rejoin"]
    for seconds in range(limits["fixed_seconds_from"], limits["fixed_seconds_to"] + 1):
        out["positions"][f"fixed_{seconds}"] = {(sid, c["driver"], c["lap"]): st.fixed_loss_position(c["me"], c["rivals"], float(seconds)) for sid in test for c in _races[sid]["stops"][3]}
    truth = {(sid, c["driver"], c["lap"]): c["actual"] for sid in test for c in _races[sid]["stops"][3]}
    for method, positions in out["positions"].items():
        assert positions.keys() == truth.keys()
        out["rejoin"][method] = {sid: (sum(w[0] == sid for w in truth), sum(abs(p - truth[w]) for w, p in positions.items() if w[0] == sid)) for sid in test}
    out["truth"] = truth
    return out


def plan(test_seasons: list[int]) -> list[tuple]:
    """(train, test, name) of every fit. Both choosing and testing a year use earlier seasons only."""
    jobs = []
    for year in test_seasons:
        past = [s for s, r in _races.items() if r["season"] < year]
        fold = groups(past)
        jobs += [([s for s in past if fold[s] != one], [s for s in past if fold[s] == one], (year, "choose")) for one in sorted(set(fold.values()))]
        jobs.append((past, [s for s, r in _races.items() if r["season"] == year], (year, "test")))
    return jobs


# ---------------------------------------------------------------------------- choosing and scoring
def mean_error(scores: dict) -> float:
    return sum(e for _, e in scores.values()) / sum(n for n, _ in scores.values())


def choose(inner: list[dict], question: str, names: list[str]) -> str:
    """The smallest error over the held-out parts of the training seasons; the first one wins a tie."""
    pooled = {name: {sid: v for part in inner for sid, v in part[question][name].items()} for name in names}
    return min(names, key=lambda name: round(mean_error(pooled[name]), 9))


def versus(pairs: list[tuple[dict, dict]], statistics: dict) -> dict:
    """First method against second, race by race over all given seasons."""
    rows = [(a[sid][0], a[sid][1], b[sid][1]) for a, b in pairs for sid in a]
    result = compare(rows, statistics)
    asked = [r for r in rows if r[0]]
    return {**{("other" if k == "simple_rule" else k): v for k, v in result.items()},
            "races_better": sum(r[1] < r[2] for r in asked), "races_worse": sum(r[1] > r[2] for r in asked)}


def score(inner: dict, outer: dict, statistics: dict) -> dict:
    report = {}
    for question in ("rejoin", "rival_pit", "undercut"):
        names = [key(m) for m in candidates(question)]
        current = key(protocol()["current"][question])
        assert current in names
        picked, simple, peeked = {}, {}, {}
        for year, result in outer.items():
            picked[year] = choose(inner[year], question, names)
            fixed = [n for n in result[question] if n.startswith("fixed_")]
            simple[year] = choose(inner[year], question, fixed) if fixed else "simple"
            peeked[year] = min(names, key=lambda n: mean_error(result[question][n]))
        get = lambda chosen, years: [outer[y][question][chosen[y] if isinstance(chosen, dict) else chosen] for y in years]
        both = lambda a, b, years: versus(list(zip(get(a, years), get(b, years))), statistics)
        years = list(outer)
        report[question] = {
            "chosen": picked, "simple_rule": simple, "best_when_peeking": peeked, "candidates": len(names),
            "automatic_vs_simple": both(picked, simple, years), "current_vs_simple": both(current, simple, years),
            "automatic_vs_current": both(picked, current, years), "peeking_vs_automatic": both(peeked, picked, years),
            "by_season": {y: {"automatic_vs_simple": both(picked, simple, [y]), "current_vs_simple": both(current, simple, [y])} for y in years}}
    return report


# ---------------------------------------------------------------------------- report
QUESTIONS = {"rejoin": "現在進站會排第幾", "rival_pit": "對手 5 圈內會不會進站", "undercut": "先進站能不能超過前車"}
WORDS = {"plain": "只算車距", "errors": "加上歷史誤差", "errors_and_rival_stops": "加上歷史誤差和對手進站機率",
         "overall": "全部賽道同一個進站損失", "circuit": "每條賽道自己的進站損失",
         "logistic": "邏輯迴歸", "trees_2": "決策樹（深度 2）", "trees_4": "決策樹（深度 4）", "trees_6": "決策樹（深度 6）",
         "all": "看最近幾台車進站", "without_recent_stops": "不看最近幾台車進站", "True": "有校正", "False": "沒校正",
         "no_gap": "不看車距", "bands_3": "車距分 3 組", "bands_5": "車距分 5 組"}
RACE_NAMES = {"2026_qatar_R": "2026 卡達", "2026_lasvegas_R": "2026 拉斯維加斯", "2026_abudhabi_R": "2026 阿布達比"}


def describe(method: str) -> str:
    return "、".join(f"近 {part} 圈的圈速" if part.isdigit() else WORDS[part] for part in method.split("|"))


def unseen() -> list[dict]:
    """The races scored after everything was fixed: Qatar (the first holdout) and the two of scripts.final_test."""
    rows, read = [], lambda name: json.loads((OUT / name).read_text(encoding="utf-8"))
    others = lambda race: {q: race[q] for q in ("rival_pit", "undercut", "race_order")}
    if (OUT / "holdout_2026.json").exists():
        first, seasons = read("holdout_2026.json"), read("accuracy_by_season.json")
        best = f"fixed_{seasons['luck_2025_2026']['best_fixed_seconds']}"
        stops = [r for r in seasons["stops"] if r["session_id"] == "2026_qatar_R"]
        off = lambda name: round(sum(abs(r[name] - r["actual"]) for r in stops) / len(stops), 4)
        rows.append({"session_id": "2026_qatar_R", "cases": len(stops), "system": off("position"), "best_fixed": off(best), "fixed_23_s": off("simple"),
                     "others": others(first["by_race"][0]), "interrupted": [c for c in first["cases"][0]["rejoin"] if c["neutralised"]]})
    if (OUT / "final_test_2026.json").exists():
        found = read("final_test_2026.json")
        rows += [{"session_id": race["session_id"], **found["rejoin"][race["session_id"]], "others": others(race),
                  "interrupted": [c for c in cases["rejoin"] if c["neutralised"]]} for race, cases in zip(found["by_race"], found["cases"])]
    return rows


def pooled(rows: list[dict], names: tuple = ("system", "best_fixed", "fixed_23_s")) -> dict:
    """Every answer counts once; a race without a scorable case adds nothing."""
    asked = [r for r in rows if r["cases"]]
    cases = sum(r["cases"] for r in asked)
    return {"cases": cases, **{k: sum(r[k] * r["cases"] for r in asked) / cases for k in names}}


def unseen_lines(races: list[dict]) -> list[str]:
    cell = lambda value, digits: "—" if value is None else f"{value:.{digits}f}"
    row = lambda title, r: f"| {title} | {r['cases']} | {cell(r['system'], 2)} | {cell(r['best_fixed'], 2)} | {cell(r['fixed_23_s'], 2)} |"
    lines = ["", "## 做法定案後才考的比賽", "", "用網站現在的模型，每場只考一次。拉斯維加斯和阿布達比拿掉缺資料的 LAW，規則在 `configs/final_test_protocol.json`。", "",
             "現在進站會排第幾（平均差幾名）：", "", "| 比賽 | 次數 | 系統 | 最好的固定秒數（用 2022–2024 年挑） | 固定 23 秒 |", "| --- | ---: | ---: | ---: | ---: |",
             *[row(RACE_NAMES[r["session_id"]], r) for r in races], row("合計", pooled(races)), ""]
    for race in races:
        stops = race["interrupted"]
        if stops and not race["cases"]:
            error = sum(abs(c["position"] - c["actual"]) for c in stops) / len(stops)
            lines += [f"{RACE_NAMES[race['session_id']]}的 {len(stops)} 次進站，都在問完之後碰上 Safety Car，照原本的規則不算進成績。這些平均差 {error:.1f} 名。", ""]
    lines += ["其他題目（系統／簡單規則，括號是題數）：", "", "| 問題 | " + " | ".join(RACE_NAMES[r["session_id"]] for r in races) + " | 合計 |",
              "| --- | " + " | ".join("---" for _ in races) + " | --- |"]
    for name, title, digits in (("rival_pit", QUESTIONS["rival_pit"], 3), ("undercut", QUESTIONS["undercut"], 3), ("race_order", "整場名次", 2)):
        scores = [r["others"][name] for r in races]
        shown = [f"{cell(x['system'], digits)}／{cell(x['simple_rule'], digits)}（{x['cases']:,}）" if x["cases"] else "沒有題目" for x in [*scores, pooled(scores, ("system", "simple_rule"))]]
        lines.append(f"| {title} | " + " | ".join(shown) + " |")
    return lines + ["", f"只有 {len(races)} 場，只能當作確認，不能單獨下結論。"]


def markdown(report: dict, races: list[dict]) -> str:
    questions, years = report["questions"], [str(y) for y in protocol()["test_seasons"]]
    digits = {"rejoin": 2, "rival_pit": 3, "undercut": 3}
    band = lambda r, d: f"{r['difference']:+.{d}f}（{r['difference_95'][0]:+.{d}f}～{r['difference_95'][1]:+.{d}f}）"
    main_question, trained = questions["rejoin"], lambda year: "2022" if year == "2023" else f"2022–{int(year) - 1}"

    def season(label, tested, auto, current, rule):
        return (f"| {label} | {tested} | {auto['cases']:,} | {auto['system']:.2f} | {current['system']:.2f} | {auto['other']:.2f}{rule} | {band(auto, 2)} |")

    lines = ["# 逐年測試：只用過去的比賽，考下一年", "", "由 `python -m scripts.walk_forward` 產生，規則在 `configs/walk_forward_protocol.json`。數字越小越好。", "",
             "- **自動挑選**：模型只用測試年以前的比賽訓練，連做法也由程式只看那些年挑。", "- **現在的做法**：網站用的做法，用同樣的年份重新訓練。",
             "- **固定秒數**：目前車距加固定秒數，秒數也只用過去的年份挑。", "", "## 現在進站會排第幾", "",
             "| 訓練 | 測試 | 次數 | 自動挑選 | 現在的做法 | 固定秒數 | 自動挑選減固定秒數（95% 區間） |", "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for year in years:
        part = main_question["by_season"][year]
        lines.append(season(trained(year), year, part["automatic_vs_simple"], part["current_vs_simple"], f"（{main_question['simple_rule'][year].split('_')[1]} 秒）"))
    whole = main_question["automatic_vs_simple"]
    lines += [season("合計", f"{whole['races']} 場", whole, main_question["current_vs_simple"], ""), "",
              f"逐場比：自動挑選 {whole['races_better']} 場較好、{whole['races_worse']} 場較差、{whole['races'] - whole['races_better'] - whole['races_worse']} 場平手。", "",
              "## 三題合計", "", "| 問題 | 計分 | 場數 | 題數 | 自動挑選 | 現在的做法 | 簡單規則 | 自動挑選減簡單規則（95% 區間） |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for name, title in QUESTIONS.items():
        auto, current, d = questions[name]["automatic_vs_simple"], questions[name]["current_vs_simple"], digits[name]
        lines.append(f"| {title} | {'平均差幾名' if name == 'rejoin' else '機率誤差'} | {auto['races']} | {auto['cases']:,} | {auto['system']:.{d}f} | {current['system']:.{d}f} | {auto['other']:.{d}f} | {band(auto, d)} |")
    lines += ["", "後兩題每一年的成績：", "", "| 問題 | " + " | ".join(years) + " |", "| --- | " + " | ".join("---" for _ in years) + " |"]
    for name in ("rival_pit", "undercut"):
        cells = [questions[name]["by_season"][y]["automatic_vs_simple"] for y in years]
        lines.append(f"| {QUESTIONS[name]}（自動挑選／簡單規則） | " + " | ".join(f"{c['system']:.3f}／{c['other']:.3f}" for c in cells) + " |")
    lines += ["", "## 開發時看過成績，讓分數好看了多少", "",
              "現在的做法是看著成績決定的。拿它和「自動挑選」比，可以估計看過成績占了多少便宜。最後一欄是刻意偷看：直接照測試年的成績，從同一份清單挑最好的做法。", "",
              "| 問題 | 現在的做法 | 自動挑選 | 自動挑選減現在的做法（95% 區間） | 刻意偷看 |", "| --- | ---: | ---: | --- | ---: |"]
    for name, title in QUESTIONS.items():
        both, d = questions[name]["automatic_vs_current"], digits[name] + 1
        lines.append(f"| {title} | {both['other']:.{d}f} | {both['system']:.{d}f} | {band(both, d)} | {questions[name]['peeking_vs_automatic']['system']:.{d}f} |")
    lines += ["", "## 程式每年挑了什麼", "", "| 問題 | 測試年 | 挑到的做法 | 和現在的做法相同 |", "| --- | --- | --- | --- |"]
    for name, title in QUESTIONS.items():
        current = key(protocol()["current"][name])
        lines += [f"| {title}（{questions[name]['candidates']} 種） | {y} | {describe(questions[name]['chosen'][y])} | {'是' if questions[name]['chosen'][y] == current else '否'} |" for y in years]
    if races:
        lines += unseen_lines(races)
    lines += ["", "## 限制", "", "- 題目和候選做法的清單，仍是看過成績的人訂的。程式只能去掉「從清單裡挑」的影響。",
              "- 規則寫好前，已經看過「現在的做法」逐年測試的試跑成績；自動挑選的成績是寫好後才算的。",
              "- 同一場比賽的答案彼此相關，所以區間以場為單位重抽。", "- 途中出現安全車、VSC、紅旗的進站，以及下雨等系統不回答的情況，都沒有算進來。", "- 沒有測整場策略。", ""]
    return "\n".join(lines)


def write_report() -> None:
    report = json.loads((OUT / "walk_forward.json").read_text(encoding="utf-8"))
    (OUT / "WALK_FORWARD.md").write_text(markdown(report, unseen()), encoding="utf-8")


def main() -> dict:
    started, metas = time.perf_counter(), json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    rules, statistics = protocol(), blind.protocol()["statistics"]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        recorded = list(pool.map(record, metas, chunksize=2))
    samples = pit_loss_samples()
    for race in recorded:
        race["losses"] = samples.get(race["meta"]["session_id"], [])
    _races.update({r["meta"]["session_id"]: r for r in recorded})
    print(f"recorded {len(_races)} races, {time.perf_counter() - started:.0f} s", flush=True)

    jobs = plan(rules["test_seasons"])
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "races.pickle"
        path.write_bytes(pickle.dumps(_races))
        with ProcessPoolExecutor(max_workers=WORKERS, initializer=_load, initargs=(str(path),)) as pool:
            results = list(pool.map(answer, jobs))
    inner = {y: [r for r in results if r["name"] == (y, "choose")] for y in rules["test_seasons"]}
    outer = {y: next(r for r in results if r["name"] == (y, "test")) for y in rules["test_seasons"]}
    questions = score(inner, outer, statistics)
    current, chosen = key(rules["current"]["rejoin"]), questions["rejoin"]
    stops = [{"session_id": w[0], "season": y, "driver": w[1], "lap": w[2], "actual": actual, "automatic": outer[y]["positions"][chosen["chosen"][y]][w],
              "current": outer[y]["positions"][current][w], "simple": outer[y]["positions"][chosen["simple_rule"][y]][w]}
             for y in outer for w, actual in outer[y]["truth"].items()]
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "protocol_version": rules["version"], "protocol_sha256": digest(PROTOCOL),
              "races": sum(len(outer[y]["undercut"]["simple"]) for y in outer), "questions": questions, "stops": stops}
    report = json.loads(json.dumps(report, ensure_ascii=False))  # the same keys as when it is read back
    (OUT / "walk_forward.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    write_report()
    print((OUT / "WALK_FORWARD.md").read_text(encoding="utf-8"))
    print(f"{time.perf_counter() - started:.0f} s")
    return report


def _load(path: str) -> None:
    _races.update(pickle.loads(Path(path).read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    write_report() if parser.parse_args().report else main()
