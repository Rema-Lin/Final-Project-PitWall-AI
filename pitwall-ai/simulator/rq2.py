"""RQ2: strategy policies compared on the same candidates, rules and evaluators (2025 held-out season).

    python -m simulator.rq2

Policies at each decision point:
  S0  fixed rule (one change at mid-distance; engine._baseline_plan)
  S1  fastest plan by the linear model (compare_strategies, model=linear)
  S2  fastest plan by XGBoost (compare_strategies, model=xgboost)
  H   what the driver actually did after the decision (historical reference; read from the
      completed race for scoring only, never given to the simulator)

Step 1, reproduction: when the rest of the race stayed green and dry and the actual plan is legal
in the simulator, simulate H and compare with the real remaining time. This is the only part
with a real outcome.
Step 2, simulation: every policy's plan is evaluated by both models. A model evaluating its own
choice is labelled self-evaluation. Regret = plan time - best time found for that evaluator.
No real counterfactual outcome exists for plans that were not driven.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from data_pipeline.store import RaceStore
from ml.models import PaceModels
from simulator.engine import StrategyEngine

ROOT = Path(__file__).resolve().parents[1]
CUTOFF_FRACTIONS = (0.3, 0.5)
POLICIES = ("S0", "S1", "S2", "H")
EVALUATORS = ("linear", "xgboost")
SELF = {"S1": "linear", "S2": "xgboost"}
DRY = {"SOFT", "MEDIUM", "HARD"}


def actual_future(laps, driver: str, cutoff: int, total: int) -> dict:
    """Scoring-only view of what happened after the decision lap."""
    own = laps.loc[laps["driver"].eq(driver)].sort_values("lap").set_index("lap")
    future = own.loc[(own.index > cutoff) & (own.index <= total)]
    stops = []
    for lap, row in own.loc[(own.index >= cutoff) & (own.index < total)].iterrows():
        if bool(row["pit_in"]) and lap + 1 in own.index:
            stops.append({"lap": int(lap), "compound": str(own.loc[lap + 1, "compound"])})
    complete = len(future) == total - cutoff and future["lap_time_s"].notna().all()
    green = complete and future["track_status"].astype(str).eq("1").all()
    dry = complete and not future["rainfall"].fillna(False).astype(bool).any() and all(s["compound"] in DRY for s in stops)
    return {"stops": stops, "complete": bool(complete), "green": bool(green), "dry": bool(dry),
            "remaining_time_s": float(future["lap_time_s"].sum()) if complete else None}


def time_of(engine, sid, driver, cutoff, stops, model):
    try:
        return engine.simulate_strategy(sid, driver, cutoff, stops, model=model)["remaining_time_s"]
    except ValueError:
        return None


def time_beyond_age_domain(engine, state, stops, model):
    """Scoring-only: the actual plan evaluated past the model's tyre-age ceilings (labelled extrapolation)."""
    try:
        cache = engine._predict_cache(state, [stops], model)
        return engine._evaluate(state, stops, cache, model, None)["remaining_time_s"]
    except (ValueError, KeyError):
        return None


def evaluate_case(engine, store, sid, driver, cutoff, total) -> dict | None:
    try:
        state = engine._state(sid, driver, cutoff)
        compare = {m: engine.compare_strategies(sid, driver, cutoff, model=m) for m in EVALUATORS}
    except ValueError as exc:
        return {"session_id": sid, "driver": driver, "as_of_lap": cutoff, "skipped": str(exc)[:120]}
    future = actual_future(store.laps(sid), driver, cutoff, total)
    try:
        s0 = engine._baseline_plan(state)
    except ValueError:
        s0 = None
    plans = {"S0": s0, "S1": compare["linear"]["top_strategies"][0]["stops"],
             "S2": compare["xgboost"]["top_strategies"][0]["stops"], "H": future["stops"]}
    try:
        engine._validate_stops(state, future["stops"])
        h_legal, h_reason = True, None
    except ValueError as exc:
        h_legal, h_reason = False, str(exc).split(":")[0]
    times = {p: {e: (time_of(engine, sid, driver, cutoff, plans[p], e) if plans[p] is not None and (p != "H" or h_legal) else None)
                 for e in EVALUATORS} for p in POLICIES}
    best = {}
    for e in EVALUATORS:
        found = [compare[e]["top_strategies"][0]["remaining_time_s"], *[times[p][e] for p in POLICIES if times[p][e] is not None]]
        best[e] = min(found)
    record = {"session_id": sid, "driver": driver, "as_of_lap": cutoff, "total_laps": total,
              "plans": plans, "times_s": times, "best_found_s": best,
              "regret_s": {p: {e: (round(times[p][e] - best[e], 3) if times[p][e] is not None else None) for e in EVALUATORS} for p in POLICIES},
              "s1_equals_s2": plans["S1"] == plans["S2"], "h_legal_in_simulator": h_legal, "h_rejection": h_reason,
              "actual": {k: future[k] for k in ("complete", "green", "dry", "remaining_time_s")},
              "ranking_status": {e: compare[e]["ranking_status"] for e in EVALUATORS}}
    if future["green"] and future["dry"] and (h_legal or h_reason == "unsupported_tyre_age"):
        simulated = {e: times["H"][e] if h_legal else time_beyond_age_domain(engine, state, future["stops"], e) for e in EVALUATORS}
        if all(v is not None for v in simulated.values()):
            record["reproduction_error_s"] = {e: round(simulated[e] - future["remaining_time_s"], 3) for e in EVALUATORS}
            record["reproduction_domain"] = "within_model_tyre_age" if h_legal else "beyond_model_tyre_age_extrapolated"
    return record


def _stats(values) -> dict:
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return {"n": 0}
    arr = np.array(values)
    return {"n": len(values), "mean": round(float(arr.mean()), 3), "median": round(float(np.median(arr)), 3),
            "p90": round(float(np.quantile(arr, .9)), 3), "mean_abs": round(float(np.abs(arr).mean()), 3)}


def summarise(cases: list[dict]) -> dict:
    done = [c for c in cases if "skipped" not in c]
    repro = [c for c in done if "reproduction_error_s" in c]
    summary = {"decision_points": len(cases), "evaluated": len(done), "skipped": len(cases) - len(done),
               "s1_s2_same_plan": f"{sum(c['s1_equals_s2'] for c in done)}/{len(done)}",
               "h_legal_in_simulator": f"{sum(c['h_legal_in_simulator'] for c in done)}/{len(done)}",
               "h_rejection_reasons": {r: sum(c["h_rejection"] == r for c in done) for r in sorted({c["h_rejection"] for c in done if c["h_rejection"]})},
               "reproduction": {"eligible": len(repro),
                                "rule": "rest of race green and dry; actual stops pass the sporting rules (tyre-age model ceilings may be exceeded, reported separately)",
                                **{e: {"signed_error_s": _stats([c["reproduction_error_s"][e] for c in repro]),
                                       "per_remaining_lap_mae_s": round(statistics.mean(abs(c["reproduction_error_s"][e]) / (c["total_laps"] - c["as_of_lap"]) for c in repro), 3) if repro else None,
                                       "by_domain": {d: _stats([c["reproduction_error_s"][e] for c in repro if c["reproduction_domain"] == d])
                                                     for d in ("within_model_tyre_age", "beyond_model_tyre_age_extrapolated")}}
                                   for e in EVALUATORS},
                                "note": "Single-car simulation without traffic; real laps include traffic, so a positive or negative bias is expected."},
               "regret_s": {}, "share_best": {}}
    for p in POLICIES:
        summary["regret_s"][p] = {}
        summary["share_best"][p] = {}
        for e in EVALUATORS:
            values = [c["regret_s"][p][e] for c in done]
            summary["regret_s"][p][e] = {**_stats(values), "self_evaluation": SELF.get(p) == e}
            available = [v for v in values if v is not None]
            summary["share_best"][p][e] = round(sum(v <= 0.001 for v in available) / len(available), 3) if available else None
    if repro:
        noise = {e: summary["reproduction"][e]["signed_error_s"]["mean_abs"] for e in EVALUATORS}
        gaps = [abs(c["times_s"]["S2"]["xgboost"] - c["times_s"]["H"]["xgboost"]) for c in done if c["times_s"]["H"]["xgboost"] is not None]
        summary["s2_vs_actual_within_reproduction_error"] = {
            "reproduction_mae_xgboost_s": noise["xgboost"], "cases": len(gaps),
            "share_below_reproduction_mae": round(sum(g < noise["xgboost"] for g in gaps) / len(gaps), 3) if gaps else None,
            "meaning": "Share of decisions where XGBoost's simulated gain of S2 over the actual plan is smaller than its own error on real outcomes."}
    return summary


def markdown(report: dict) -> str:
    s = report["summary"]
    rep = s["reproduction"]
    labels = {"S0": "S0 固定策略", "S1": "S1 線性模型選的", "S2": "S2 XGBoost 選的", "H": "當年實際"}
    lines = ["# RQ2：不同策略來源，模擬起來差多少", "",
             f"自動產生：`python -m simulator.rq2`。2025 留出賽季 {report['races']} 場乾地正賽、每位車手在 30% 與 50% 距離各一個決策點。"
             f"數字以 [rq2_evaluation.json](rq2_evaluation.json) 為準。", "",
             f"共 {s['decision_points']} 個決策點，{s['evaluated']} 個可以分析（其餘多半是決策圈正好進站或規則不支援）。", "",
             "## 1. 拿真實結果核對：模擬當年實際策略準不準", "",
             f"只用「決策圈之後全程綠旗、乾地，而且實際進站方案符合比賽規則」的 {rep['eligible']} 個決策點"
             f"（其中 {rep['xgboost']['by_domain']['beyond_model_tyre_age_extrapolated'].get('n', 0)} 個超過模型學過的胎齡上限，以外推計算），"
             "把當年實際進站方案丟進單車模擬，和真實剩餘時間比較。", "",
             "| 評估模型 | 平均誤差（有正負） | 平均絕對誤差 | 90% 分位 | 換算每圈 |", "| --- | ---: | ---: | ---: | ---: |"]
    for e in EVALUATORS:
        st = rep[e]["signed_error_s"]
        lines.append(f"| {e} | {st.get('mean')} 秒 | {st.get('mean_abs')} 秒 | {st.get('p90')} 秒 | {rep[e]['per_remaining_lap_mae_s']} 秒 |")
    lines += ["", "| 評估模型 | 胎齡在模型範圍內：n／平均絕對誤差 | 超過模型胎齡上限（外推）：n／平均絕對誤差 |", "| --- | ---: | ---: |"]
    for e in EVALUATORS:
        d = rep[e]["by_domain"]
        lines.append(f"| {e} | {d['within_model_tyre_age'].get('n')}／{d['within_model_tyre_age'].get('mean_abs')} 秒 | "
                     f"{d['beyond_model_tyre_age_extrapolated'].get('n')}／{d['beyond_model_tyre_age_extrapolated'].get('mean_abs')} 秒 |")
    lines += ["", "單車模擬沒有交通；真實圈速含被卡住的時間，所以誤差會有系統性偏差。這是本研究唯一有真實答案的部分。"
              "實際方案常超過模型學過的最長胎齡；那些案例只在這一節用外推計算並分開列出，第 2 節的比較不使用。", "",
              "## 2. 模擬中的差距（regret）", "",
              "每個決策點用兩個模型分別評估四種方案；regret = 該方案的模擬剩餘時間 − 該模型找到的最快時間（秒，越小越好）。"
              "**粗體是模型評自己選的方案**，必然接近 0，不能當成優勢的證據。", "",
              "| 方案 | 用線性模型評：平均 regret | 中位數 | 最佳比例 | 用 XGBoost 評：平均 regret | 中位數 | 最佳比例 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for p in POLICIES:
        cells = []
        for e in EVALUATORS:
            r = s["regret_s"][p][e]
            fmt = (lambda v: f"**{v}**") if r["self_evaluation"] else (lambda v: f"{v}")
            cells += [fmt(r.get("mean")), fmt(r.get("median")), fmt(s["share_best"][p][e])]
        lines.append(f"| {labels[p]}（n={s['regret_s'][p]['xgboost'].get('n')}） | " + " | ".join(str(c) for c in cells) + " |")
    lines += ["", f"- S1 與 S2 選到同一個方案：{s['s1_s2_same_plan']}。",
              f"- 當年實際方案在模擬器規則內：{s['h_legal_in_simulator']}；被擋的原因：{s['h_rejection_reasons']}。"]
    if "s2_vs_actual_within_reproduction_error" in s:
        w = s["s2_vs_actual_within_reproduction_error"]
        lines.append(f"- XGBoost 認為 S2 比實際方案快的秒數，有 {w['share_below_reproduction_mae'] * 100:.0f}% 的決策點小於它自己對真實結果的平均誤差（{w['reproduction_mae_xgboost_s']} 秒）——這些差距在誤差範圍內，不能說 S2 比較好。")
    lines += ["", "## 要誠實說明的地方", "",
              "- 沒有走過的方案沒有真實結果；第 2 部分只是模型之間互相比較，不證明任何方案在真實比賽更快。",
              "- 當年實際方案是看到真實賽況後做的決定（包括安全車、對手），單車綠旗模擬對它不公平；它的 regret 不代表車隊判斷錯誤。",
              "- 單車、無交通、天氣固定在決策圈；進站損失用各賽道歷史中位數。", ""]
    return "\n".join(lines)


def main():
    started = time.perf_counter()
    store = RaceStore()
    engine = StrategyEngine(store, PaceModels())
    races = [r for r in store.list_races() if r["season"] == 2025 and r.get("supported")]
    cases = []
    for race in races:
        sid, total = race["session_id"], int(race["total_laps"])
        for driver in race["drivers"]:
            for fraction in CUTOFF_FRACTIONS:
                record = evaluate_case(engine, store, sid, driver, max(5, round(total * fraction)), total)
                if record:
                    cases.append(record)
        print(f"{sid}: {len(cases)} cases, {time.perf_counter() - started:.0f}s", flush=True)
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "races": len(races),
              "model_version": engine._metadata().get("version"), "cutoff_fractions": CUTOFF_FRACTIONS,
              "summary": summarise(cases), "cases": cases, "elapsed_s": round(time.perf_counter() - started, 1),
              "scoring_rule": "Completed-race rows are read only after each simulation, to score H and its reproduction error."}
    report["common_seed_evaluators"] = common_seed_evaluators(cases)
    report["elapsed_s"] = round(time.perf_counter() - started, 1)
    out = ROOT / "reports" / "rq2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "rq2_evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    text = markdown(report)
    seed_report = report["common_seed_evaluators"]
    text += "\n\n## 不同訓練種子的共同評估器\n\n固定2024已選參數，只用2022–2024重訓三個種子；各政策由同一組評估器評分。未使用2025調參。這是模擬器內比較，沒有真實反事實結果。\n\n| 種子 | 政策 | 可評案例 | 相對所列政策最佳方案的平均 regret（秒） |\n| --- | --- | ---: | ---: |\n"
    for row in seed_report["summary"]:
        text += f"| {row['seed']} | {row['policy']} | {row['cases']} | {row['mean_regret_s']} |\n"
    (out / "RQ2.md").write_text(text, encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2)[:3000])


def score_common_plans(engine, cases, seed):
    """Compare all three policies on identical eligible cases; record every exclusion."""
    policies = ("S0", "S1", "S2")
    rows, skipped = [], []
    for case in cases:
        context = {k: case[k] for k in ("session_id", "driver", "as_of_lap")}
        if case.get("skipped"):
            skipped.append({"seed": seed, **context, "reason": case["skipped"]})
            continue
        absent = [p for p in policies if case["plans"].get(p) is None]
        if absent:
            skipped.append({"seed": seed, **context, "reason": "policy_plan_unavailable", "policies": absent})
            continue
        times = {p: time_of(engine, context["session_id"], context["driver"], context["as_of_lap"], case["plans"][p], "xgboost")
                 for p in policies}
        invalid = [p for p, value in times.items() if value is None]
        if invalid:
            skipped.append({"seed": seed, **context, "reason": "policy_evaluation_unavailable", "policies": invalid})
            continue
        best = min(times.values())
        rows.extend({"seed": seed, **context, "policy": p, "remaining_time_s": value,
                     "regret_s": round(value - best, 3)} for p, value in times.items())
    return rows, skipped


def common_seed_evaluators(cases, seeds=(7, 23, 99)):
    """Independent training randomness; common data and fixed hyperparameters for all policies."""
    import pandas as pd
    from ml.train import decision_pairs, delta, MAX_ABS_DELTA_S, _refit
    from ml.models import RegimeModel, feature_frame, regime_router

    models = PaceModels()
    models._load()
    selected = models.metadata()["selected_parameters"]
    events = pd.read_parquet(ROOT / "data/events.parquet")
    pairs = decision_pairs(events.loc[events["season"].between(2022, 2024)])
    pairs = pairs.loc[delta(pairs).abs() <= MAX_ABS_DELTA_S]
    prep = models._bundle["preprocessor"]
    x, y = prep.transform(feature_frame(pairs)), delta(pairs).to_numpy()
    fresh = pairs["new_set"].to_numpy() == 1
    rows, skipped = [], []
    for seed in seeds:
        trained = RegimeModel(_refit(selected["same_set"], x[~fresh], y[~fresh], seed),
                              _refit(selected["new_set"], x[fresh], y[fresh], seed), *regime_router(prep))
        models._bundle = {**models._bundle, "xgboost": trained}
        engine = StrategyEngine(RaceStore(), models)
        seed_rows, seed_skipped = score_common_plans(engine, cases, seed)
        rows.extend(seed_rows)
        skipped.extend(seed_skipped)
        print(f"common evaluator seed={seed}: {len(rows)} policy scores", flush=True)
    summary = []
    for seed in seeds:
        for policy in ("S0", "S1", "S2"):
            values = [r["regret_s"] for r in rows if r["seed"] == seed and r["policy"] == policy]
            summary.append({"seed": seed, "policy": policy, "cases": len(values),
                            "mean_regret_s": round(statistics.mean(values), 4) if values else None})
    return {"fit_seasons": [2022, 2023, 2024], "hyperparameter_selection": "frozen 2024 validation parameters",
            "test_season_used_for_selection": False, "seeds": list(seeds), "reference": "best among S0/S1/S2 legal plans, not exhaustive optimum",
            "eligibility": "S0/S1/S2 must all have a legal evaluable plan; identical cases per seed for every policy",
            "summary": summary, "rows": rows, "skipped": skipped}


if __name__ == "__main__":
    main()
