"""Blind test: answer with decision-time data only, then compare with what really happened.

Definitions, simple rules, scores and pass conditions: configs/blind_protocol.json.
The answers come from the same functions the app serves (simulator/short_term.py, simulator/field.py).

    python -m scripts.blind_backtest                                     # 2025 and 2026 rounds 1-20
    python -m scripts.blind_backtest --freeze                            # hash model, code and protocol
    python -m scripts.blind_backtest --holdout --root data/holdout_2026  # once, after freezing
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS", "3")  # four workers share the machine

import numpy as np
import pandas as pd

from data_pipeline.classification import announced_laps, load_classification
from data_pipeline.decision import current_flag
from data_pipeline.strategy_scope import event_rule
from ml.short_term import (DRY, FIT_SEASONS, PIT_HORIZON, WET, askable, field_at, lap_features, neutralised_between,
                           pit_labels, rejoin_cases, undercut_pairs)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "blind"
PROTOCOL = ROOT / "configs" / "blind_protocol.json"
WORKERS = 4
QUESTIONS = ("rejoin", "rival_pit", "undercut", "race_order")


def protocol() -> dict:
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------- one race
def score_short_term(root: Path, meta: dict) -> dict:
    from data_pipeline.store import RaceStore
    from simulator.short_term import ShortTerm, blocked, neighbours, rejoin_answer, undercut_answer
    store = RaceStore(root)
    engine = ShortTerm(store, ROOT)  # model and rules from the project, race data from `root`
    model, sid = engine.model, meta["session_id"]
    frame = store.laps(sid)
    features = lap_features(frame, announced_laps(meta, root))
    loss_s, own_loss = engine.loss(meta["race"])
    limit = event_rule(meta).get("max_tyre_age")  # announced before the race
    nothing, refused = frame.iloc[:0], {q: Counter() for q in QUESTIONS}

    def flag(clock: float) -> str:
        found = current_flag(nothing, clock, root, sid)
        if found["source"] == "unavailable_green_assumption":
            found = current_flag(frame.loc[frame["lap_end_s"].le(clock)], clock, root, sid)
        return found["kind"]

    rejoin = []
    for case in rejoin_cases(frame, features):
        if case["new_compound"] not in DRY:
            continue
        me, rivals = field_at(features, case["driver"], case["lap"])
        reason = blocked(me, rivals, flag(float(me["end_s"])))
        answer = None if reason else rejoin_answer(model, me, rivals, loss_s, limit)
        if reason or not answer["available"]:
            refused["rejoin"][reason or answer["reason"]] += 1
            continue
        gap = case["actual_gap_ahead_s"]
        rejoin.append({"driver": case["driver"], "lap": case["lap"], "position": answer["position"], "low": answer["low"], "high": answer["high"],
                       "simple": answer["simple_rule_position"], "actual": case["actual_position"], "neutralised": case["neutralised"],
                       "traffic_p": answer["traffic_probability"], "traffic": gap is not None and gap < 2.0})

    duels, pairs = [], undercut_pairs(frame, features)
    for pair in pairs.itertuples(index=False):
        me, rivals = field_at(features, pair.attacker, int(pair.lap))
        reason = blocked(me, rivals, flag(float(me["end_s"])))
        answer = None if reason else undercut_answer(model, me, *neighbours(me, rivals))["attack"]
        if answer is None:
            refused["undercut"][reason or "no_car_in_range"] += 1
            continue
        duels.append({"attacker": pair.attacker, "rival": pair.rival, "lap": int(pair.lap), "gap_s": round(pair.gap_s, 3), "rate": answer["success_rate"],
                      "answered": bool(pair.answered), "scored": bool(pair.scored), "won": None if not pair.scored else bool(pair.won)})
        assert answer["driver"] == pair.rival, (sid, pair)

    # Every car on every lap, on its own clock. Wet tyres can only be visible in races that used them.
    labels, wet_race = pit_labels(frame, PIT_HORIZON), bool(features["compound"].isin(WET).any())
    rows = features.assign(y=labels["y"], known=labels["known"])
    rows = rows.loc[rows["laps_left"].gt(PIT_HORIZON)]
    keep = []
    for row in rows.itertuples(index=False):
        rivals = field_at(features, row.driver, row.lap)[1] if wet_race else nothing
        reason = blocked(row._asdict(), rivals, flag(float(row.end_s)))
        if reason:
            refused["rival_pit"][reason] += 1
        keep.append(reason is None)
    asked = rows.loc[keep]
    assert askable(asked).all()
    refused["rival_pit"]["retired_before_answer"] = int((~asked["known"]).sum())
    asked = asked.loc[asked["known"]]
    stops = {"y": asked["y"].to_numpy(np.int8), "p": model.stop_probability(asked, PIT_HORIZON, limit).astype(np.float32),
             "simple": model.tyre_age_rule(asked).astype(np.float32)}
    return {"session_id": sid, "season": int(meta["season"]), "own_pit_loss": own_loss, "rejoin": rejoin, "undercut": duels, "rival_pit": stops,
            "refused": {q: dict(c) for q, c in refused.items() if q != "race_order"}}


def score_race_order(root: Path, meta: dict, fractions: list[float]) -> dict:
    from data_pipeline.store import RaceStore
    from ml.models import PaceModels
    from simulator.engine import StrategyEngine
    from simulator.field import FieldSimulator
    store = RaceStore(root)
    simulator = FieldSimulator(StrategyEngine(store=store, models=PaceModels(ROOT)))
    official = [r["driver"] for r in load_classification(root, meta["session_id"])["rows"]]
    cases, refused = [], Counter()
    for fraction in fractions:
        lap = int(announced_laps(meta, root) * fraction)
        try:
            ctx = simulator._context(meta["session_id"], lap, "model_best", None, "xgboost")
            finish = simulator._race(ctx, ctx.policy_plans, detail=False)["finish"]
        except ValueError as exc:
            refused[str(exc).split(":")[0]] += 1
            continue
        actual = [d for d in official if d in ctx.cars]
        rank = {d: i for i, d in enumerate(actual)}
        error = lambda order: sum(abs(i - rank[d]) for i, d in enumerate([d for d in order if d in rank]))
        cases.append({"lap": lap, "cars": len(actual), "error": error(finish), "simple_error": error(ctx.order),
                      "wet": any(c.compound in WET for c in ctx.cars.values())})
    return {"session_id": meta["session_id"], "season": int(meta["season"]), "race_order": cases, "refused": dict(refused)}


def _task(job):
    kind, root, meta, fractions = job
    return kind, (score_short_term(Path(root), meta) if kind == "short" else score_race_order(Path(root), meta, fractions))


def run_races(root: Path, races: list[dict]) -> list[dict]:
    fractions = protocol()["questions"]["race_order"]["fractions"]
    jobs = [("order", str(root), r, fractions) for r in races] + [("short", str(root), r, fractions) for r in races]
    merged = {r["session_id"]: {} for r in races}
    with ProcessPoolExecutor(max_workers=min(WORKERS, len(jobs))) as pool:
        for kind, result in pool.map(_task, jobs):
            target = merged[result["session_id"]]
            if kind == "short":
                target.update({k: v for k, v in result.items() if k != "refused"})
            else:
                target["race_order"] = result["race_order"]
            target.setdefault("refused", {}).update(result["refused"] if kind == "short" else {"race_order": result["refused"]})
    return [merged[r["session_id"]] for r in races]


# ---------------------------------------------------------------------------- scores
def auc(y: np.ndarray, p: np.ndarray) -> float | None:
    """Chance that a case that happened got a higher score than one that did not; None without both kinds."""
    positive = int(y.sum())
    if positive in (0, len(y)):
        return None
    ranks = pd.Series(p).rank().to_numpy()
    return round(float((ranks[y == 1].sum() - positive * (positive + 1) / 2) / (positive * (len(y) - positive))), 4)


def compare(per_race: list[tuple[float, float, float]], statistics: dict) -> dict:
    """Mean error of system and simple rule, and the race-resampled interval of their difference."""
    table = np.array([row for row in per_race if row[0] > 0], dtype=float).reshape(-1, 3)
    if not len(table):
        return {"races": 0, "cases": 0}
    n, system, simple = table.T
    pick = np.random.default_rng(statistics["seed"]).integers(0, len(table), (statistics["resamples"], len(table)))
    drawn = (system - simple)[pick].sum(axis=1) / n[pick].sum(axis=1)
    tail = (1 - statistics["interval"]) / 2
    return {"races": len(table), "cases": int(n.sum()), "system": round(system.sum() / n.sum(), 4), "simple_rule": round(simple.sum() / n.sum(), 4),
            "difference": round((system - simple).sum() / n.sum(), 4),
            "difference_95": [round(float(x), 4) for x in np.quantile(drawn, [tail, 1 - tail])]}


def rejoin_scores(races: list[dict], statistics: dict, keep=lambda race, case: not case["neutralised"]) -> dict:
    picked = [(race, [c for c in race["rejoin"] if keep(race, c)]) for race in races]
    out = compare([(len(cs), sum(abs(c["position"] - c["actual"]) for c in cs), sum(abs(c["simple"] - c["actual"]) for c in cs)) for _, cs in picked], statistics)
    cases = [c for _, cs in picked for c in cs]
    if cases:
        error = np.array([abs(c["position"] - c["actual"]) for c in cases])
        traffic, chance = np.array([c["traffic"] for c in cases], dtype=float), np.array([c["traffic_p"] for c in cases])
        out.update(exact_share=round(float((error == 0).mean()), 4), within_one_share=round(float((error <= 1).mean()), 4),
                   range_coverage=round(float(np.mean([c["low"] <= c["actual"] <= c["high"] for c in cases])), 4),
                   range_width=round(float(np.mean([c["high"] - c["low"] for c in cases])), 3),
                   mean_signed_error=round(float(np.mean([c["position"] - c["actual"] for c in cases])), 3),
                   traffic={"share": round(float(traffic.mean()), 4), "mean_probability": round(float(chance.mean()), 4),
                            "auc": auc(traffic, chance),
                            "brier": round(float(((chance - traffic) ** 2).mean()), 4)})
    return out


def stop_scores(races: list[dict], statistics: dict) -> dict:
    parts = [r["rival_pit"] for r in races]
    out = compare([(len(p["y"]), float(((p["p"] - p["y"]) ** 2).sum()), float(((p["simple"] - p["y"]) ** 2).sum())) for p in parts], statistics)
    y, p, simple = (np.concatenate([part[k] for part in parts]) if parts else np.zeros(0) for k in ("y", "p", "simple"))
    if len(y):
        edges = [0, .05, .1, .2, .3, .4, .5, 1.0001]
        bins = []
        for low, high in zip(edges, edges[1:]):
            inside = (p >= low) & (p < high)
            if inside.any():
                bins.append({"low": low, "high": min(high, 1.0), "cases": int(inside.sum()), "said": round(float(p[inside].mean()), 4), "happened": round(float(y[inside].mean()), 4)})
        out.update(base_rate=round(float(y.mean()), 4), auc=auc(y, p), simple_rule_auc=auc(y, simple), calibration=bins)
    return out


def undercut_scores(races: list[dict], statistics: dict, base_rate: float) -> dict:
    scored = [[d for d in r["undercut"] if d["scored"]] for r in races]
    out = compare([(len(ds), sum((d["rate"] - d["won"]) ** 2 for d in ds), sum((base_rate - d["won"]) ** 2 for d in ds)) for ds in scored], statistics)
    flat, everything = [d for ds in scored for d in ds], [d for r in races for d in r["undercut"]]
    bands = []
    for rate in sorted({d["rate"] for d in flat}, reverse=True):
        inside = [d for d in flat if d["rate"] == rate]
        bands.append({"said": rate, "cases": len(inside), "happened": round(float(np.mean([d["won"] for d in inside])), 4)})
    won = np.array([d["won"] for d in flat], dtype=float)
    out.update(attempts=len(everything), rival_did_not_answer=sum(not d["answered"] for d in everything), success_rate=round(float(won.mean()), 4) if len(won) else None,
               auc=auc(won, np.array([d["rate"] for d in flat])) if len(won) else None, bands=bands)
    return out


def order_scores(races: list[dict], statistics: dict, keep=lambda case: True) -> dict:
    return compare([(sum(c["cars"] for c in cs), sum(c["error"] for c in cs), sum(c["simple_error"] for c in cs))
                    for cs in ([c for c in r["race_order"] if keep(c)] for r in races)], statistics) | {
        "decisions": sum(keep(c) for r in races for c in r["race_order"]), "refused_decisions": sum(sum(r["refused"]["race_order"].values()) for r in races)}


def score_all(races: list[dict], statistics: dict, base_rate: float) -> dict:
    refused = {q: dict(sum((Counter(r["refused"].get(q, {})) for r in races), Counter())) for q in QUESTIONS}
    return {"races": len(races),
            "rejoin": {**rejoin_scores(races, statistics), "refused": refused["rejoin"],
                       "neutralised_during_stop": rejoin_scores(races, statistics, lambda _, c: c["neutralised"]),
                       "own_pit_loss_estimate": rejoin_scores(races, statistics, lambda r, c: not c["neutralised"] and r["own_pit_loss"]),
                       "assumed_23_s": rejoin_scores(races, statistics, lambda r, c: not c["neutralised"] and not r["own_pit_loss"])},
            "rival_pit": {**stop_scores(races, statistics), "refused": refused["rival_pit"]},
            "undercut": {**undercut_scores(races, statistics, base_rate), "refused": refused["undercut"]},
            "race_order": {**order_scores(races, statistics), "refused": refused["race_order"],
                           "dry_at_decision": order_scores(races, statistics, lambda c: not c["wet"]),
                           "wet_tyres_at_decision": order_scores(races, statistics, lambda c: c["wet"])}}


def verdict(pooled: dict, holdout: dict | None) -> str:
    interval = pooled.get("difference_95")
    if not interval or interval[1] >= 0:
        return "no_advantage"
    if holdout and holdout.get("cases") and holdout["difference"] > 0:
        return "not_confirmed"
    return "advantage"


# ---------------------------------------------------------------------------- freeze and holdout
def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_hashes() -> dict:
    return {name: digest(ROOT / name) for name in protocol()["frozen_files"]}


def freeze() -> dict:
    if (OUT / "holdout_2026.json").exists():
        raise SystemExit("已經跑過保留測試，不能重新凍結。")
    record = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "files": frozen_hashes()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frozen.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return record


def holdout(root: Path) -> dict:
    from data_pipeline.completeness import check_all
    target, stamp = OUT / "holdout_2026.json", OUT / "frozen.json"
    if target.exists():
        raise SystemExit("保留測試只能跑一次，結果已在 reports/blind/holdout_2026.json。")
    if not stamp.exists():
        raise SystemExit("還沒凍結：先執行 --freeze。")
    frozen = json.loads(stamp.read_text(encoding="utf-8"))
    changed = [name for name, value in frozen_hashes().items() if frozen["files"].get(name) != value]
    if changed:
        raise SystemExit(f"凍結後有檔案被改過，不能評分：{changed}")
    names = protocol()["splits"]["holdout"]["sessions"]
    checks = {r["session_id"]: r for r in check_all(root, names)}
    completeness = [checks.get(n, {"session_id": n, "included": False, "problems": ["not_downloaded"]}) for n in names]
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    races = [m for m in manifest if checks.get(m["session_id"], {}).get("included")]
    if not races:
        raise SystemExit(f"三場都不合格，沒有評分：{completeness}")
    scored = run_races(root, races)
    record = {"scored_at_utc": datetime.now(timezone.utc).isoformat(), "frozen_at_utc": frozen["frozen_at_utc"],
              "protocol_version": protocol()["version"], "completeness": completeness,
              "processed_sha256": {m["session_id"]: digest(root / "data" / "processed" / f"{m['session_id']}.parquet") for m in races},
              "scores": score_all(scored, protocol()["statistics"], base_rate()), "by_race": by_race(scored), "cases": case_list(scored)}
    target.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return record


# ---------------------------------------------------------------------------- report
def base_rate() -> float:
    return json.loads((ROOT / "artifacts" / "short_term_metadata.json").read_text(encoding="utf-8"))["tables"]["undercut"]["base_rate"]


def by_race(races: list[dict]) -> list[dict]:
    once = {**protocol()["statistics"], "resamples": 2}
    rows = []
    for race in races:
        part = {"rejoin": rejoin_scores([race], once), "rival_pit": stop_scores([race], once), "undercut": undercut_scores([race], once, base_rate()),
                "race_order": order_scores([race], once)}
        rows.append({"session_id": race["session_id"], **{q: {k: s.get(k) for k in ("cases", "system", "simple_rule")} for q, s in part.items()}})
    return rows


def case_list(races: list[dict]) -> list[dict]:
    """Every single answer except the many thousands of rival-pit rows, for checking by hand."""
    return [{"session_id": r["session_id"], "rejoin": r["rejoin"], "undercut": r["undercut"], "race_order": r["race_order"]} for r in races]


def explored() -> tuple[dict, list[dict]]:
    """2025 and the 2026 races that were cached when the protocol was written."""
    plan = protocol()
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    races = [m for m in manifest if m["season"] in plan["splits"]["seen_in_exploration"]["seasons"] and m["session_id"] not in plan["splits"]["holdout"]["sessions"]]
    assert not {m["season"] for m in races} & set(FIT_SEASONS)
    scored, statistics = run_races(ROOT, races), plan["statistics"]
    seasons = {str(s): score_all([r for r in scored if r["season"] == s], statistics, base_rate()) for s in sorted({r["season"] for r in scored})}
    return {"pooled": score_all(scored, statistics, base_rate()), "by_season": seasons, "by_race": by_race(scored)}, scored


def write_report(results: dict, started: float) -> dict:
    plan, path = protocol(), OUT / "holdout_2026.json"
    final = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    metadata = json.loads((ROOT / "artifacts" / "short_term_metadata.json").read_text(encoding="utf-8"))
    report = {"protocol_version": plan["version"], "model_version": metadata["version"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
              **results, "holdout_2026": None if final is None else {k: v for k, v in final.items() if k != "cases"},
              "development_leave_one_season_out": metadata["development_leave_one_season_out"],
              "verdicts": {q: verdict(results["pooled"][q], final and final["scores"][q]) for q in QUESTIONS},
              "notes": ["2025 與 2026 前 20 站在做法定案前已看過初步成績；只有保留測試是全新資料。", "同一場比賽的答案彼此相關，所以區間以場為單位重抽。"],
              "elapsed_s": round(time.perf_counter() - started, 1)}
    (OUT / "blind_test.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "BLIND_TEST.md").write_text(markdown(report), encoding="utf-8")
    return report


VERDICTS = {"advantage": "比簡單規則好", "not_confirmed": "保留測試沒有確認", "no_advantage": "沒有優勢"}


def markdown(report: dict) -> str:
    plan, final = protocol(), report["holdout_2026"]
    digits = {"rejoin": 2, "rival_pit": 3, "undercut": 3, "race_order": 2}
    columns = [("2025", report["by_season"].get("2025")), ("2026 前 20 站", report["by_season"].get("2026")), ("保留測試", final and final["scores"])]

    def cell(scores, question):
        s = scores and scores[question]
        return "—" if not s or not s.get("cases") else f"{s['system']:.{digits[question]}f}／{s['simple_rule']:.{digits[question]}f}（{s['cases']:,}）"

    lines = ["# 盲測成績單", "", "由 `python -m scripts.blind_backtest` 產生。規則見 `configs/blind_protocol.json`。", "",
             "只給決策當下看得到的資料，先回答，再對照當年真實結果。每格是「系統／簡單規則（題數）」，數字越小越好。", "",
             "| 問題 | 計分 | " + " | ".join(name for name, _ in columns) + " | 合計差距的 95% 區間 | 判定 |", "| --- | --- | " + "--- | " * len(columns) + "--- | --- |"]
    for q in QUESTIONS:
        info, pooled = plan["questions"][q], report["pooled"][q]
        low, high = pooled["difference_95"]
        lines.append(f"| {info['title']} | {info['score'].split('（')[0].split('：')[0]} | " + " | ".join(cell(s, q) for _, s in columns)
                     + f" | {low:+.3f}～{high:+.3f} | {VERDICTS[report['verdicts'][q]]} |")
    pooled = report["pooled"]
    lines += ["", "合計差距＝系統誤差－簡單規則誤差（2025＋2026 前 20 站）；整段小於 0 才算比較好。", "", "簡單規則：" + "；".join(f"{plan['questions'][q]['title']}＝{plan['questions'][q]['simple_rule']}" for q in QUESTIONS) + "。",
              "", "## 出站後排第幾", "", "| 資料 | 題數 | 完全猜對 | 差 1 名以內 | 80% 範圍涵蓋 |", "| --- | ---: | ---: | ---: | ---: |"]
    for name, s in columns:
        if s and s["rejoin"].get("cases"):
            r = s["rejoin"]
            lines.append(f"| {name} | {r['cases']} | {r['exact_share']:.0%} | {r['within_one_share']:.0%} | {r['range_coverage']:.0%} |")
    neutral = pooled["rejoin"]["neutralised_during_stop"]
    lines += ["", f"問完到出站之間才出現安全車的 {neutral.get('cases', 0)} 次沒有算進上表；這些平均差 {neutral.get('system', float('nan')):.2f} 名。"
              f"另有 {sum(pooled['rejoin']['refused'].values())} 次因下雨、安全車等條件沒有回答。",
              "", "## 對手 5 圈內會不會進站", "", f"隨機挑一台真的進站、一台沒進站的車，系統 {pooled['rival_pit']['auc']:.0%} 排對，只看胎齡 {pooled['rival_pit']['simple_rule_auc']:.0%}。", "",
              "| 系統說的機率 | 題數 | 平均說 | 實際進站 |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {b['low']:.0%}–{b['high']:.0%} | {b['cases']:,} | {b['said']:.0%} | {b['happened']:.0%} |" for b in pooled["rival_pit"]["calibration"]]
    duel = pooled["undercut"]
    lines += ["", "## 先進站能不能超過前車", "", f"共 {duel['attempts']} 次，前車 6 圈內沒回應 {duel['rival_did_not_answer']} 次，可評分 {duel['cases']} 次。", "",
              "| 開發年份的成功率（依車距） | 可評分次數 | 2025–2026 實際成功 |", "| ---: | ---: | ---: |"]
    lines += [f"| {b['said']:.0%} | {b['cases']} | {b['happened']:.0%} |" for b in duel["bands"]]
    order = pooled["race_order"]
    lines += ["", "## 整場完賽順序", "", f"{order['decisions']} 個決策點可算，{order['refused_decisions']} 個被拒絕（多半是有車被套圈，現有模擬器不支援）。"
              "和「名次維持不變」差不多，所以整場策略只能當情境比較，不是預測。", "", "## 保留測試", ""]
    if final:
        lines.append(f"凍結時間 {final['frozen_at_utc'][:16]}，評分時間 {final['scored_at_utc'][:16]}（UTC）。")
        lines += [f"- {c['session_id']}：" + ("收錄" if c["included"] else "不收，" + "；".join(c["problems"])) for c in final["completeness"]]
        lines += ["", "場數少，只當作確認，不單獨下結論。"]
    else:
        lines.append("尚未執行。")
    lines += ["", "## 限制", ""] + [f"- {n}" for n in report["notes"]]
    lines += ["- undercut 只統計前車 6 圈內也進站的情況，車隊通常挑有機會時才做，不能當成任何時候的成功率。", "- 進站損失、機率校正都只用 2022–2024。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "holdout_2026")
    args = parser.parse_args()
    started = time.perf_counter()
    if args.freeze:
        print(json.dumps(freeze(), ensure_ascii=False, indent=1))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if args.holdout:
        holdout(args.root)
        results = {k: v for k, v in json.loads((OUT / "blind_test.json").read_text(encoding="utf-8")).items() if k in ("pooled", "by_season", "by_race")}
    else:
        results, scored = explored()
        (OUT / "blind_cases.json").write_text(json.dumps(case_list(scored), ensure_ascii=False), encoding="utf-8")
    report = write_report(results, started)
    print((OUT / "BLIND_TEST.md").read_text(encoding="utf-8"))
    print(json.dumps({"verdicts": report["verdicts"], "elapsed_s": report["elapsed_s"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
