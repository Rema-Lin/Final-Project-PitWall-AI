"""Is the rejoin answer good in every season, or just lucky? Five seasons, one circuit per year, and other ways to guess.

2022-2024 are answered by a model refitted without that season (pit losses too); 2025-2026 by the
saved model. The saved model and the blind-test reports are only read. The 2026 Qatar answers are the
same ones the one-time holdout already scored; this is not a second holdout.

    python -m scripts.accuracy_by_season     # 1-2 minutes; writes reports/blind/accuracy_by_season.json and ACCURACY_BY_SEASON.md
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")  # four workers share the machine

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from math import comb
import time

import numpy as np
import pandas as pd

from data_pipeline.classification import announced_laps
from data_pipeline.store import RaceStore
from data_pipeline.tracks import track_key
from data_pipeline.strategy_scope import event_rule
from ml.short_term import (FIT_SEASONS, PIT_HORIZON, arrivals, field_at, fit, fixed_loss_position, lap_features, pit_loss, race_data,
                           rejoin_distribution)
from scripts.blind_backtest import OUT, ROOT, WORKERS, compare, protocol, score_short_term
from scripts.estimate_pit_loss import stop_losses
import simulator.short_term as served

CIRCUIT, CIRCUIT_NAME = "hungary", "匈牙利"
FIXED_SECONDS = range(17, 27)
SHUFFLES = 200
SURE = (("高", 1, 1), ("中", 2, 3), ("低", 4, 99))  # how many positions the system's 80% range covers
# What the answer looks at, one more thing per row. The last row swaps the machine-learning part for a plain table.
STEPS = (("own_loss", "現在的車距，加上這條賽道的進站損失"), ("with_pace", "再加上每台車最近的速度"), ("with_errors", "再加上過去推算會差多少"),
         ("position", "**再加上對手也可能進站（系統）**"), ("table_stops", "對手進站改用胎齡表，不用機器學習"))
_held: dict = {}  # season -> (model fitted without it, pit losses measured without it)


# ---------------------------------------------------------------------------- answers
def pit_losses_without(season: int) -> dict:
    events = pd.read_parquet(ROOT / "data" / "events.parquet")
    events = events.loc[events["season"].isin(FIT_SEASONS) & events["season"].ne(season)]
    found = {}
    for race, frame in events.groupby("race"):
        losses = [loss for _, group in frame.groupby(["session_id", "driver"]) for loss in stop_losses(group)]
        if losses:
            found[track_key(race)] = round(float(np.median(losses)), 1)
    return {"pit_loss_assumptions_s": found}


def fit_without(job):
    season, metas = job
    rules, store = pit_losses_without(season), RaceStore(ROOT)
    races = [race_data(store.laps(m["session_id"]), m, pit_loss(rules, m["race"]), announced_laps(m, ROOT)) for m in metas if m["season"] != season]
    assert races and all(m["season"] in FIT_SEASONS for m in metas)
    return season, (fit(races), rules)


def _start(held):
    _held.update(held)


def answer_race(meta: dict) -> dict:
    """The blind test's own scoring; only the model and the pit losses are swapped for a fitted season."""
    original = served.ShortTerm
    if meta["season"] in FIT_SEASONS:
        held_model, rules = _held[meta["season"]]

        class WithoutThisSeason(original):
            model = property(lambda self: held_model)

            def loss(self, race):
                return pit_loss(rules, race), track_key(race) in rules["pit_loss_assumptions_s"]

        served.ShortTerm = WithoutThisSeason
    try:
        race = score_short_term(ROOT, meta)
        store = RaceStore(ROOT)
        engine = served.ShortTerm(store, ROOT)
        loss_s, _ = engine.loss(meta["race"])
    finally:
        served.ShortTerm = original
    features, stops = lap_features(store.laps(meta["session_id"]), announced_laps(meta, ROOT)), []
    for case in race["rejoin"]:
        if case["neutralised"]:
            continue
        me, rivals = field_at(features, case["driver"], case["lap"])
        assert fixed_loss_position(me, rivals) == case["simple"]
        model, limit = engine.model, event_rule(meta).get("max_tyre_age")
        table, (mine, arrive) = model.tables["rejoin"], arrivals(me, rivals, loss_s, model.tables["rejoin"]["out_lap_share"])
        answered = lambda chance: rejoin_distribution(me, rivals, loss_s, table, chance)["position"]
        assert answered(np.nan_to_num(model.stop_probability(rivals, 1, limit)) if len(rivals) else None) == case["position"]
        next_lap = 1 - (1 - np.clip(model.tyre_age_rule(rivals), 0, .99)) ** (1 / PIT_HORIZON)  # the table covers five laps
        stops.append({"session_id": meta["session_id"], "season": meta["season"], "track": meta["track"],
                      **{k: case[k] for k in ("driver", "lap", "actual", "position", "low", "high", "simple")},
                      "with_pace": 1 + int((arrive < mine).sum()), "with_errors": answered(None), "table_stops": answered(next_lap),
                      "own_pit_loss": race["own_pit_loss"], "now": 1 + int(rivals["lap"].ge(int(me["lap"])).sum()), "own_loss": fixed_loss_position(me, rivals, loss_s),
                      **{f"fixed_{s}": fixed_loss_position(me, rivals, float(s)) for s in FIXED_SECONDS}})
    return {"session_id": meta["session_id"], "stops": stops}


# ---------------------------------------------------------------------------- scores
def summary(stops: pd.DataFrame, column: str) -> dict:
    off = (stops[column] - stops["actual"]).abs()
    return {"mean_error": round(float(off.mean()), 4), "exact": round(float(off.eq(0).mean()), 4), "within_one": round(float(off.le(1).mean()), 4)}


def against(stops: pd.DataFrame, column: str, statistics: dict) -> dict:
    """The system and another way to guess, on the same stops and race by race."""
    off = pd.DataFrame({"race": stops["session_id"], "system": (stops["position"] - stops["actual"]).abs(), "other": (stops[column] - stops["actual"]).abs()})
    races = off.groupby("race")[["system", "other"]].sum()
    better, worse = int(races["system"].lt(races["other"]).sum()), int(races["system"].gt(races["other"]).sum())
    n = better + worse
    chance = min(1.0, 2 * sum(comb(n, i) for i in range(max(better, worse), n + 1)) / 2 ** n) if n else 1.0
    interval = compare(list(zip(off.groupby("race").size(), races["system"], races["other"])), statistics)["difference_95"]
    return {**summary(stops, column), "races_better": better, "races_worse": worse, "races_tied": len(races) - n, "chance_if_equal": float(f"{chance:.2g}"), "difference_95": interval}


def shuffled(stops: pd.DataFrame, seed: int) -> dict:
    """The system's own answers handed to the wrong cars of the same race."""
    rng, scores = np.random.default_rng(seed), []
    for _ in range(SHUFFLES):
        mixed = stops.groupby("session_id")["position"].transform(lambda v: rng.permutation(v.to_numpy()))
        scores.append(((mixed - stops["actual"]).abs().mean(), mixed.eq(stops["actual"]).mean()))
    error, exact = np.mean(scores, axis=0)
    return {"mean_error": round(float(error), 4), "exact": round(float(exact), 4), "shuffles": SHUFFLES}


def check_against_blind_test(stops: pd.DataFrame) -> dict:
    """The 2025-2026 answers must be the ones already in the blind-test reports."""
    known = [json.loads((OUT / name).read_text(encoding="utf-8"))["by_race"] for name in ("blind_test.json", "holdout_2026.json")]
    mine = {race: summary(g, "position")["mean_error"] for race, g in stops.groupby("session_id")}
    counts, reported = stops.groupby("session_id").size().to_dict(), [r for rows in known for r in rows]
    different = [r["session_id"] for r in reported if (counts.get(r["session_id"], 0), mine.get(r["session_id"])) != (r["rejoin"]["cases"] or 0, r["rejoin"]["system"])]
    return {"races_compared": len(reported), "different": different}


def by_sureness(stops: pd.DataFrame) -> dict:
    """Grouped only by how wide the system's own range is, which is known before the stop."""
    width = stops["high"] - stops["low"] + 1
    groups = {level: stops.loc[width.between(low, high)] for level, low, high in SURE}
    return {level: {"stops": len(g), "share": round(len(g) / len(stops), 4), **summary(g, "position")} for level, g in groups.items() if len(g)}


def score(stops: pd.DataFrame, statistics: dict) -> dict:
    fitted, recent, circuit = (stops.loc[keep].copy() for keep in (stops["season"].isin(FIT_SEASONS), ~stops["season"].isin(FIT_SEASONS), stops["track"].eq(CIRCUIT)))
    # Both rules below are chosen on 2022-2024, then judged on 2025-2026.
    best = min(FIXED_SECONDS, key=lambda s: summary(fitted, f"fixed_{s}")["mean_error"])
    lost = round(float((fitted["actual"] - fitted["now"]).mean()))
    recent["lose"] = (recent["now"] + lost).clip(upper=20)
    by_year = lambda x: {str(year): {"stops": len(g), "system": summary(g, "position"), "simple": summary(g, "simple")} for year, g in x.groupby("season")}
    total = lambda x: {"stops": len(x), "races": x["session_id"].nunique(), "system": summary(x, "position"), "simple": against(x, "simple", statistics)}
    # The 2026 Barcelona race is on the circuit of the 2022-2025 Spanish races.
    tracks = stops.groupby(stops["track"].replace("barcelona", "spain"))[["position", "simple", "actual"]].apply(lambda g: (g["position"] - g["actual"]).abs().mean() - (g["simple"] - g["actual"]).abs().mean())
    return {"all_seasons": {**total(stops), "by_season": by_year(stops), "circuits": len(tracks), "circuits_better": int(tracks.lt(0).sum())},
            "circuit": {"track": CIRCUIT, **total(circuit), "by_season": by_year(circuit)},
            "sureness": {"2025_2026": by_sureness(recent), "2022_2024": by_sureness(fitted),
                         "no_own_pit_loss": by_sureness(recent.loc[~recent["own_pit_loss"].astype(bool)])},
            "steps_2025_2026": {column: summary(recent, column) for column, _ in STEPS},
            "luck_2025_2026": {"stops": len(recent), "races": recent["session_id"].nunique(), "best_fixed_seconds": best, "typical_places_lost": lost,
                               "system": summary(recent, "position"), "shuffled": shuffled(recent, statistics["seed"]),
                               "lose_typical_places": against(recent, "lose", statistics), "fixed_23_s": against(recent, "simple", statistics),
                               "circuit_pit_loss": against(recent, "own_loss", statistics), "best_fixed": against(recent, f"fixed_{best}", statistics)}}


def markdown(report: dict) -> str:
    everything, circuit, luck = report["all_seasons"], report["circuit"], report["luck_2025_2026"]
    year_rows = lambda part: [f"| {year} | {r['stops']} | {r['system']['mean_error']:.2f} | {r['simple']['mean_error']:.2f} | {r['system']['exact']:.0%} | {r['system']['within_one']:.0%} |" for year, r in part["by_season"].items()]
    total = lambda part: f"| 合計 | {part['stops']:,} | {part['system']['mean_error']:.2f} | {part['simple']['mean_error']:.2f} | {part['system']['exact']:.0%} | {part['system']['within_one']:.0%} |"
    head = ["| 年 | 次數 | 系統 | 簡單規則 | 完全猜中 | 差 1 名以內 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    versus = lambda r: f"{r['races_better']}／{r['races_worse']}／{r['races_tied']} | {r['difference_95'][0]:+.2f}～{r['difference_95'][1]:+.2f}"
    guess = lambda name, r: f"| {name} | {r['mean_error']:.2f} | {r['exact']:.0%} | " + (f"{r['within_one']:.0%} | {versus(r)} |" if "races_better" in r else f"{format(r['within_one'], '.0%') if 'within_one' in r else '—'} | — | — |")
    recent, fitted, steps = report["sureness"]["2025_2026"], report["sureness"]["2022_2024"], report["steps_2025_2026"]
    new = report["sureness"]["no_own_pit_loss"]["高"]
    covers = {1: "1 個名次", 2: "2–3 個名次", 4: "4 個以上"}
    cells = lambda g: f"{g['stops']}（{g['share']:.0%}） | {g['exact']:.0%} | {g['within_one']:.0%}"
    sure_rows = [f"| {level} | {covers[low]} | {cells(recent[level])} | {cells(fitted[level])} |" for level, low, _ in SURE]
    return "\n".join([
        "# 五個賽季的準確度，和是不是運氣", "", "由 `python -m scripts.accuracy_by_season` 產生。題目是「現在進站，出站後排第幾」，數字是平均差幾名，越小越好。", "",
        "2022–2024 年：先拿掉那一季的資料重新訓練，再回答那一季。2025–2026 年：用現在的模型。簡單規則是車距加固定 23 秒。", "",
        "## 全部比賽", "", *head, *year_rows(everything), total(everything), "",
        f"{everything['circuits']} 條賽道裡有 {everything['circuits_better']} 條比簡單規則好。", "",
        f"## 同一條賽道：{CIRCUIT_NAME}", "", *head, *year_rows(circuit), total(circuit), "",
        "## 是不是運氣", "", f"2025–2026 年，{luck['races']} 場、{luck['stops']} 次進站。「掉幾名」和「最好的固定秒數」都是用 2022–2024 年挑的。", "",
        "| 猜法 | 平均差幾名 | 完全猜中 | 差 1 名以內 | 系統較好／較差／平手（場） | 差距的 95% 區間 |", "| --- | ---: | ---: | ---: | ---: | ---: |",
        guess("把系統的答案在同一場裡打亂", luck["shuffled"]), guess(f"每次都猜掉 {luck['typical_places_lost']} 名", luck["lose_typical_places"]),
        guess("簡單規則（23 秒）", luck["fixed_23_s"]), guess("每條賽道用自己的進站損失", luck["circuit_pit_loss"]),
        guess(f"最好的固定秒數（{luck['best_fixed_seconds']} 秒）", luck["best_fixed"]), guess("**系統**", luck["system"]), "",
        f"如果系統和最好的固定秒數其實一樣準，出現這種場數差距的機會是 {luck['best_fixed']['chance_if_equal']:.2%}。", "",
        "## 系統知道自己有沒有把握嗎", "", "系統除了名次，也會給一個範圍（它認為八成的機會落在裡面）。只看範圍有多寬來分組，這在進站前就知道。", "",
        "| 把握 | 範圍 | 2025–2026 次數 | 完全猜中 | 差 1 名以內 | 2022–2024 次數 | 完全猜中 | 差 1 名以內 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |", *sure_rows, "",
        "這個分法是看過成績後才想到的，但兩段年份分開算，趨勢一樣。", "",
        f"系統沒有進站資料的賽道不適用：範圍只有 1 個名次的 {new['stops']} 次，只猜中 {new['exact']:.0%}。所以網站在這些賽道不顯示把握。", "",
        "## 每多看一樣東西，準多少", "", f"2025–2026 年，{luck['stops']} 次進站。", "",
        "| 看什麼 | 平均差幾名 | 完全猜中 | 差 1 名以內 |", "| --- | ---: | ---: | ---: |",
        *[f"| {name} | {steps[column]['mean_error']:.2f} | {steps[column]['exact']:.0%} | {steps[column]['within_one']:.0%} |" for column, name in STEPS], "",
        "機器學習只負責猜對手會不會進站。換成簡單的胎齡表，成績幾乎一樣，所以進步主要來自把這些因素一起算進去，不是機器學習本身。", "",
        "## 限制", "", *[f"- {note}" for note in report["notes"]], ""])


def main() -> dict:
    started = time.perf_counter()
    metas = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    fitted = [m for m in metas if m["season"] in FIT_SEASONS]
    with ProcessPoolExecutor(max_workers=len(FIT_SEASONS)) as pool:
        held = dict(pool.map(fit_without, [(season, fitted) for season in FIT_SEASONS]))
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_start, initargs=(held,)) as pool:
        races = list(pool.map(answer_race, metas, chunksize=4))
    stops = pd.DataFrame([row for race in races for row in race["stops"]])
    same = check_against_blind_test(stops.loc[~stops["season"].isin(FIT_SEASONS)])
    if same["different"]:
        raise SystemExit(f"2025–2026 的答案和盲測報告不同，沒有寫檔：{same['different']}")
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "races": len(races), "same_as_blind_test": same, **score(stops, protocol()["statistics"]),
              "notes": ["途中出現安全車、VSC 或紅旗的進站，以及下雨等系統不回答的情況，都沒有算進來。",
                        "2025–2026 年的成績在開發時看過；完全沒碰過的只有 2026 卡達 1 場。", "同一場比賽的答案彼此相關，所以區間以場為單位重抽。"],
              "stops": stops.to_dict("records")}
    (OUT / "accuracy_by_season.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    (OUT / "ACCURACY_BY_SEASON.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))
    print(json.dumps({"same_as_blind_test": same, "elapsed_s": round(time.perf_counter() - started, 1)}, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
