"""RQ1: does the ML model improve lap-time prediction? (proposal §5.1)

    python -m ml.rq1                 # held-out 2025 + GroupKFold(5) + Leave-One-Race-Out + SHAP
    python -m ml.rq1 --skip-loro     # quicker run without the 66-fold LORO

Models: B0 = frozen recent clean pace, B1 = linear regression, M1 = XGBoost (two regimes).
Improvement = (MAE_B1 - MAE_M1) / MAE_B1 on the same rows (proposal target 10-15 %, a research
hypothesis). Pooled (every row weighted equally) and race-mean (every race weighted equally) are
reported separately and never mixed.

- Held-out: the saved artifacts (fitted on 2022-2024) scored on 2025. 2025 has been looked at in
  earlier work; nothing here changes the model.
- Cross-validation: 2022-2024 only, grouped by race. Each fold refits the preprocessor, B1 and
  M1 on its own training races. Hyperparameters stay those chosen on 2024 (not re-tuned per fold),
  which makes folds that hold out 2024 races slightly optimistic. The outlier rule is fixed a priori.
- SHAP: XGBoost TreeSHAP contributions on a fixed sample of 2025 rows. Contributions describe the
  model's associations, not causal effects of tyres or teams.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from xgboost import DMatrix

from ml.models import CATEGORICAL, NUMERIC, ROOT, RegimeModel, feature_frame, regime_router
from ml.train import MAX_ABS_DELTA_S, REGIMES, _refit, decision_pairs, delta, preprocessing

MODELS = ("b0", "b1_linear", "m1_xgboost")
AGE_BUCKETS = ((1, 5), (6, 10), (11, 20), (21, 30), (31, 99))


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    error = predicted - actual
    n = len(actual)
    if n == 0:
        return {"n": 0, "mae_s": None, "rmse_s": None, "r2": None}
    ss_tot = float(((actual - actual.mean()) ** 2).sum())
    return {"n": int(n), "mae_s": round(float(np.abs(error).mean()), 4), "rmse_s": round(float(np.sqrt((error ** 2).mean())), 4),
            "r2": round(1 - float((error ** 2).sum()) / ss_tot, 4) if ss_tot > 0 else None}


def _improvement(base: float | None, model: float | None) -> float | None:
    return None if not base or model is None else round((base - model) / base, 4)


def predict(bundle: dict, frame: pd.DataFrame) -> dict[str, np.ndarray]:
    x = bundle["preprocessor"].transform(feature_frame(frame))
    pace = frame["recent_pace_s"].to_numpy()
    return {"b0": pace, "b1_linear": np.asarray(bundle["linear"].predict(x)) + pace,
            "m1_xgboost": np.asarray(bundle["xgboost"].predict(x)) + pace}


def group_report(frame: pd.DataFrame, preds: dict, mask: np.ndarray) -> dict:
    """Pooled and race-mean metrics for one row group, with B1->M1 and B0->M1 improvements."""
    actual = frame["lap_time_s"].to_numpy()
    sessions = frame["session_id"].to_numpy()
    result = {"pooled": {}, "race_mean": {}}
    for model in MODELS:
        result["pooled"][model] = _metrics(actual[mask], preds[model][mask])
        per_race = [float(np.abs(preds[model][mask & (sessions == s)] - actual[mask & (sessions == s)]).mean())
                    for s in np.unique(sessions[mask])]
        result["race_mean"][model] = {"races": len(per_race), "mae_s": round(float(np.mean(per_race)), 4) if per_race else None,
                                      "race_mae_sd_s": round(float(np.std(per_race)), 4) if per_race else None}
    for scope in ("pooled", "race_mean"):
        mae = {m: result[scope][m]["mae_s"] for m in MODELS}
        result[scope]["improvement_b1_to_m1"] = _improvement(mae["b1_linear"], mae["m1_xgboost"])
        result[scope]["improvement_b0_to_m1"] = _improvement(mae["b0"], mae["m1_xgboost"])
    return result


def stint_end_laps(events: pd.DataFrame) -> pd.Series:
    """Last observed lap of each real stint; used only to group evaluation rows, never as a feature."""
    return events.groupby(["session_id", "driver", "stint"])["lap"].max()


def held_out(bundle: dict, test: pd.DataFrame, events: pd.DataFrame) -> dict:
    preds = predict(bundle, test)
    ahead = test["laps_ahead"].to_numpy()
    new = test["new_set"].to_numpy() == 1
    ends = stint_end_laps(events)
    stint_end = ends.reindex(pd.MultiIndex.from_frame(test[["session_id", "driver", "stint"]])).to_numpy()
    groups = {
        "all_decision_rows": np.ones(len(test), bool),
        "next_lap": test["one_step"].to_numpy(),
        "lap_ahead_5": ahead == 5, "lap_ahead_10": ahead == 10,
        "same_set": ~new, "new_set": new,
        "before_pit_last_3_laps_of_stint": ~new & (test["lap"].to_numpy() >= stint_end - 2),
        "after_pit_first_3_laps": new & (test["tyre_age"].to_numpy() <= 3),
    }
    report = {"groups": {name: group_report(test, preds, mask) for name, mask in groups.items()}}
    report["by_compound"] = {c: group_report(test, preds, test["compound"].to_numpy() == c)["pooled"]
                             for c in sorted(test["compound"].unique())}
    age = test["tyre_age"].to_numpy()
    report["by_tyre_age"] = {f"{lo}-{hi}": group_report(test, preds, (age >= lo) & (age <= hi))["pooled"] for lo, hi in AGE_BUCKETS}
    tracks, track_metrics = {}, {}
    for race in sorted(test["race"].unique()):
        mask = test["race"].to_numpy() == race
        block = group_report(test, preds, mask)["pooled"]
        track_metrics[race] = {model: block[model] for model in MODELS}
        tracks[race] = {m: block[m]["mae_s"] for m in MODELS} | {"n": block["m1_xgboost"]["n"], "improvement_b1_to_m1": block["improvement_b1_to_m1"]}
    report["by_track"] = tracks
    report["by_track_metrics"] = track_metrics
    report["tracks_where_m1_beats_b1"] = f"{sum((v['improvement_b1_to_m1'] or 0) > 0 for v in tracks.values())}/{len(tracks)}"
    report["stint_cumulative"] = stint_cumulative(test, preds, ends)
    return report


def stint_cumulative(test: pd.DataFrame, preds: dict, ends: pd.Series) -> dict:
    """Sum of errors over consecutive same-set laps from a decision anchor: first 1/5/10 laps and to the stint end."""
    rows = test.loc[(test["new_set"] == 0) & (test["as_of_lap"] % 3 == 0)].copy()
    for model in MODELS:
        rows[f"err_{model}"] = preds[model][rows.index.to_numpy()] - rows["lap_time_s"].to_numpy()
    out = {}
    for horizon in (1, 5, 10, "stint_end"):
        sums = {m: [] for m in MODELS}
        laps = []
        for (sid, drv, anchor), g in rows.groupby(["session_id", "driver", "as_of_lap"], sort=False):
            g = g.sort_values("laps_ahead")
            consecutive = g["laps_ahead"].to_numpy() == np.arange(1, len(g) + 1)
            run = int(np.argmin(consecutive)) if not consecutive.all() else len(g)
            if horizon == "stint_end":
                end = ends.get((sid, drv, g["stint"].iloc[0]))
                if run == 0 or end is None or g["lap"].iloc[run - 1] != end:
                    continue
                take = run
            else:
                if run < horizon:
                    continue
                take = horizon
            laps.append(take)
            for m in MODELS:
                sums[m].append(float(g[f"err_{m}"].iloc[:take].sum()))
        entry = {"segments": len(laps), "mean_laps": round(float(np.mean(laps)), 2) if laps else None}
        for m in MODELS:
            values = np.abs(np.array(sums[m]))
            entry[m] = {"cumulative_mae_s": round(float(values.mean()), 3) if len(values) else None,
                        "cumulative_abs_p90_s": round(float(np.quantile(values, .9)), 3) if len(values) else None}
        entry["improvement_b1_to_m1"] = _improvement(entry["b1_linear"]["cumulative_mae_s"], entry["m1_xgboost"]["cumulative_mae_s"])
        out[str(horizon)] = entry
    out["definition"] = ("Decision anchors every third lap; consecutive clean laps still on the decision-lap tyres. "
                         "'stint_end' keeps only runs that reach the stint's last observed lap without a gap.")
    return out


def fit_fold(train: pd.DataFrame, selected: dict) -> dict:
    prep = preprocessing()
    x = prep.fit_transform(feature_frame(train))
    y = delta(train).to_numpy()
    regimes = {}
    for name, flag in REGIMES:
        mask = train["new_set"].eq(flag).to_numpy()
        regimes[name] = _refit(selected[name], x[mask], y[mask])
    return {"preprocessor": prep, "linear": LinearRegression().fit(x, y),
            "xgboost": RegimeModel(regimes["same_set"], regimes["new_set"], *regime_router(prep))}


def cross_validate(dev: pd.DataFrame, selected: dict, splitter, label: str) -> dict:
    started = time.perf_counter()
    groups = dev["session_id"].to_numpy()
    folds = []
    for index, (train_idx, test_idx) in enumerate(splitter.split(dev, groups=groups)):
        train, test = dev.iloc[train_idx], dev.iloc[test_idx]
        preds = predict(fit_fold(train, selected), test)
        one = test["one_step"].to_numpy()
        fold = {"fold": index, "held_out_races": sorted(test["session_id"].unique().tolist()), "rows": int(len(test))}
        for name, mask in (("all_decision_rows", np.ones(len(test), bool)), ("next_lap", one)):
            block = group_report(test, preds, mask)
            fold[name] = {"pooled_mae_s": {m: block["pooled"][m]["mae_s"] for m in MODELS},
                          "race_mean_mae_s": {m: block["race_mean"][m]["mae_s"] for m in MODELS},
                          "improvement_b1_to_m1_pooled": block["pooled"]["improvement_b1_to_m1"],
                          "improvement_b1_to_m1_race_mean": block["race_mean"]["improvement_b1_to_m1"]}
        folds.append(fold)
        print(f"{label} fold {index + 1}: {fold['all_decision_rows']['pooled_mae_s']}", flush=True)
    summary = {}
    for name in ("all_decision_rows", "next_lap"):
        entry = {}
        for m in MODELS:
            values = [f[name]["pooled_mae_s"][m] for f in folds]
            entry[m] = {"fold_mean_mae_s": round(float(np.mean(values)), 4), "fold_sd_mae_s": round(float(np.std(values)), 4)}
        gains = [f[name]["improvement_b1_to_m1_pooled"] for f in folds]
        entry["improvement_b1_to_m1"] = {"fold_mean": round(float(np.mean(gains)), 4), "fold_min": round(float(np.min(gains)), 4),
                                         "fold_max": round(float(np.max(gains)), 4),
                                         "folds_m1_better": f"{sum(g > 0 for g in gains)}/{len(gains)}",
                                         "folds_reaching_10_percent": f"{sum(g >= .10 for g in gains)}/{len(gains)}"}
        summary[name] = entry
    return {"scheme": label, "folds": len(folds), "summary": summary, "fold_results": folds,
            "elapsed_s": round(time.perf_counter() - started, 1)}


def shap_summary(bundle: dict, test: pd.DataFrame, rows: int = 20000, seed: int = 20261112) -> dict:
    prep = bundle["preprocessor"]
    names = list(prep.get_feature_names_out())

    def original(name: str) -> str:
        bare = name.split("__", 1)[1]
        for c in CATEGORICAL:
            if bare.startswith(c + "_"):
                return c
        return bare

    out = {}
    for regime, flag in REGIMES:
        part = test.loc[test["new_set"].eq(flag)]
        part = part.sample(min(rows, len(part)), random_state=seed)
        x = prep.transform(feature_frame(part))
        booster = getattr(bundle["xgboost"], regime).get_booster()
        contrib = booster.predict(DMatrix(x), pred_contribs=True)[:, :-1]  # last column is the bias
        mean_abs = pd.Series(np.abs(contrib).mean(axis=0), index=[original(n) for n in names]).groupby(level=0).sum()
        gain = pd.Series(getattr(bundle["xgboost"], regime).feature_importances_, index=[original(n) for n in names]).groupby(level=0).sum()
        by_compound = {}
        compound_cols = [i for i, n in enumerate(names) if original(n) == "compound"]
        for compound in sorted(part["compound"].unique()):
            mask = part["compound"].to_numpy() == compound
            by_compound[compound] = round(float(contrib[mask][:, compound_cols].sum(axis=1).mean()), 4)
        out[regime] = {"rows": int(len(part)),
                       "mean_abs_shap_s": {k: round(float(v), 4) for k, v in mean_abs.sort_values(ascending=False).items()},
                       "gain_importance": {k: round(float(v), 4) for k, v in gain.sort_values(ascending=False).items()},
                       "mean_compound_contribution_s": by_compound}
    out["note"] = ("TreeSHAP contributions to the predicted change from the frozen pace (seconds). One-hot columns are summed back to "
                   "their feature. These are the model's associations in observational race data, not causal tyre, team or driver effects; "
                   "teams choose compounds where they expect them to work.")
    return out


def run(root: Path = ROOT, loro: bool = True) -> dict:
    started = time.perf_counter()
    metadata = json.loads((root / "artifacts" / "model_metadata.json").read_text(encoding="utf-8"))
    bundle = joblib.load(root / "artifacts" / "pace_models.joblib")
    events = pd.read_parquet(root / "data" / "events.parquet")
    pairs = decision_pairs(events.loc[events["season"].between(2022, 2025)])
    pairs = pairs.loc[delta(pairs).abs() <= MAX_ABS_DELTA_S].reset_index(drop=True)
    test = pairs.loc[pairs["season"].eq(2025)].reset_index(drop=True)
    dev = pairs.loc[pairs["season"].between(2022, 2024)].reset_index(drop=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "model_version": metadata["version"],
        "definitions": {"b0": "frozen recent clean pace (median of last three clean laps at the decision lap)",
                        "b1_linear": "linear regression on the same features and target",
                        "m1_xgboost": "deployed two-regime XGBoost",
                        "improvement": "(MAE_B1 - MAE_M1) / MAE_B1 on the same rows; proposal target 10-15 % (research hypothesis)",
                        "pooled_vs_race_mean": "pooled weights every row equally; race_mean averages per-race MAE. Never mixed."},
        "test_set_history": "2025 has been inspected in earlier pilot reports (ML_PILOT.md, ml_evaluation.json) and in strategy backtests. "
                            "This script does not refit or tune anything on it. A season never used in development is still needed for a clean confirmation.",
        "held_out_2025": held_out(bundle, test, events),
        "shap": shap_summary(bundle, test),
    }
    print("held-out done", flush=True)
    selected = metadata["selected_parameters"]
    report["cross_validation"] = {"data": "2022-2024 development races only; 2025 untouched",
                                  "hyperparameters": "fixed to the 2024-selected values; not re-tuned inside folds (folds holding out 2024 races are slightly optimistic)",
                                  "group_kfold_5": cross_validate(dev, selected, GroupKFold(n_splits=5), "GroupKFold(5)")}
    if loro:
        loro_result = cross_validate(dev, selected, LeaveOneGroupOut(), "Leave-One-Race-Out")
        races = {f["held_out_races"][0]: f["all_decision_rows"]["improvement_b1_to_m1_pooled"] for f in loro_result["fold_results"]}
        loro_result["worst_races_for_m1"] = sorted(races.items(), key=lambda kv: kv[1])[:5]
        report["cross_validation"]["leave_one_race_out"] = loro_result
    report["elapsed_s"] = round(time.perf_counter() - started, 1)
    out = root / "reports" / "rq1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "rq1_evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "RQ1.md").write_text(markdown(report), encoding="utf-8")
    print(f"RQ1 done in {report['elapsed_s']} s -> {out}", flush=True)
    return report


def _pct(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def markdown(r: dict) -> str:
    h = r["held_out_2025"]
    g = h["groups"]
    names = {"all_decision_rows": "決策圈之後的每一圈", "next_lap": "下一圈", "lap_ahead_5": "往後第 5 圈", "lap_ahead_10": "往後第 10 圈",
             "same_set": "還在用決策圈那組胎", "new_set": "換胎後", "before_pit_last_3_laps_of_stint": "進站前最後 3 圈",
             "after_pit_first_3_laps": "換胎後前 3 圈"}
    lines = ["# RQ1：機器學習能不能改善圈速預測", "",
             f"自動產生：`python -m ml.rq1`（模型 {r['model_version']}）。數字以 [rq1_evaluation.json](rq1_evaluation.json) 為準。", "",
             "比較三種預測：**B0** 直接用決策圈的近期圈速、**B1** 線性模型、**M1** XGBoost（目前上線的模型）。"
             "改善率 = (B1 − M1) / B1，原計畫書的目標是 10–15%，屬研究假設；沒達標也照實列出。",
             "「逐圈平均」每一圈權重相同；「各場平均」先算每場的誤差再平均，每場權重相同。兩者分開列，不混用。", "",
             "## 2025 留出賽季（主要測試）", "",
             "| 情況 | 圈數 | B0 | B1 | M1 | 改善率（逐圈） | 改善率（各場平均） |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, label in names.items():
        p = g[key]["pooled"]
        lines.append(f"| {label} | {p['m1_xgboost']['n']:,} | {p['b0']['mae_s']} | {p['b1_linear']['mae_s']} | **{p['m1_xgboost']['mae_s']}** | "
                     f"{_pct(p['improvement_b1_to_m1'])} | {_pct(g[key]['race_mean']['improvement_b1_to_m1'])} |")
    lines += ["", "數字是平均每圈誤差（MAE，秒）。RMSE 與 R² 在 JSON 裡。", "",
              "### 累積誤差（同一組胎、連續正常圈）", "", "| 範圍 | 片段數 | B0 | B1 | M1 | 改善率 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, label in (("1", "前 1 圈"), ("5", "前 5 圈"), ("10", "前 10 圈"), ("stint_end", "一直到這段 stint 結束")):
        s = h["stint_cumulative"][key]
        lines.append(f"| {label} | {s['segments']:,} | {s['b0']['cumulative_mae_s']} | {s['b1_linear']['cumulative_mae_s']} | **{s['m1_xgboost']['cumulative_mae_s']}** | {_pct(s['improvement_b1_to_m1'])} |")
    lines += ["", "### 依輪胎配方與胎齡（逐圈平均 MAE，秒）", "", "| 分組 | 圈數 | B1 | M1 | 改善率 |", "| --- | ---: | ---: | ---: | ---: |"]
    for label, block in [*h["by_compound"].items(), *[(f"胎齡 {k}", v) for k, v in h["by_tyre_age"].items()]]:
        lines.append(f"| {label} | {block['m1_xgboost']['n']:,} | {block['b1_linear']['mae_s']} | {block['m1_xgboost']['mae_s']} | {_pct(block['improvement_b1_to_m1'])} |")
    tracks = sorted(h["by_track"].items(), key=lambda kv: kv[1]["improvement_b1_to_m1"] or 0)
    lines += ["", f"### 依賽道：M1 在 {h['tracks_where_m1_beats_b1']} 條賽道比 B1 準", "",
              "改善最少的五條：" + "、".join(f"{k} {_pct(v['improvement_b1_to_m1'])}" for k, v in tracks[:5]) + "。",
              "改善最多的五條：" + "、".join(f"{k} {_pct(v['improvement_b1_to_m1'])}" for k, v in tracks[-5:][::-1]) + "。", ""]
    lines += ["### 各場／賽道 MAE、RMSE 與 R²", "", "2025每條賽道一場；各模型使用相同資料列。", "",
              "| 賽道 | 模型 | 圈數 | MAE（秒） | RMSE（秒） | R² |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for track, block in sorted(h["by_track_metrics"].items()):
        for model in ("b0", "b1_linear", "m1_xgboost"):
            m = block[model]
            lines.append(f"| {track} | {model} | {m['n']} | {m['mae_s']} | {m['rmse_s']} | {m['r2']} |")
    cv = r["cross_validation"]
    lines += ["## 按比賽分組的交叉驗證（2022–2024，不含 2025）", "",
              "每一折都只用該折的訓練比賽重新建立前處理、B1 與 M1。超參數沿用 2024 年選定的值、沒有在折內重選，所以留出 2024 年比賽的折會略為樂觀。", "",
              "| 方法 | 折數 | 範圍 | B0 | B1 | M1 | 平均改善率 | M1 較好的折 | 達 10% 的折 |", "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, label in (("group_kfold_5", "GroupKFold（一次留出多場）"), ("leave_one_race_out", "Leave-One-Race-Out（每次留出一場）")):
        if key not in cv:
            continue
        for scope, scope_label in (("all_decision_rows", "決策圈後每一圈"), ("next_lap", "下一圈")):
            s = cv[key]["summary"][scope]
            lines.append(f"| {label} | {cv[key]['folds']} | {scope_label} | {s['b0']['fold_mean_mae_s']} | {s['b1_linear']['fold_mean_mae_s']} | "
                         f"**{s['m1_xgboost']['fold_mean_mae_s']}** ± {s['m1_xgboost']['fold_sd_mae_s']} | {_pct(s['improvement_b1_to_m1']['fold_mean'])} | "
                         f"{s['improvement_b1_to_m1']['folds_m1_better']} | {s['improvement_b1_to_m1']['folds_reaching_10_percent']} |")
    if "leave_one_race_out" in cv:
        lines += ["", "每次留出一場時，M1 相對 B1 改善最少的比賽：" + "、".join(f"{k} {_pct(v)}" for k, v in cv["leave_one_race_out"]["worst_races_for_m1"]) + "。"]
    shap = r["shap"]
    lines += ["", "## 模型依賴哪些特徵（SHAP）", "", "數字是平均絕對 SHAP（秒），抽 2025 年各 20,000 圈。", "",
              "| 特徵 | 還在用原胎 | 換胎後 |", "| --- | ---: | ---: |"]
    for feature in shap["new_set"]["mean_abs_shap_s"]:
        lines.append(f"| {feature} | {shap['same_set']['mean_abs_shap_s'].get(feature, '—')} | {shap['new_set']['mean_abs_shap_s'][feature]} |")
    lines += ["", "換胎後各配方對預測的平均貢獻（秒，負數代表模型預測較快）："
              + "、".join(f"{k} {v:+.3f}" for k, v in shap["new_set"]["mean_compound_contribution_s"].items()) + "。", "",
              "這些是模型從真實比賽資料學到的關聯，不是輪胎或車隊的因果效果：車隊只在預期撐得住時才選某種胎。", "",
              "## 要誠實說明的地方", "",
              "- 2025 年在先前的試驗報告（ML_PILOT.md、ml_evaluation.json）與策略回測裡已被看過多次；本腳本沒有用它重新訓練或調參，但要乾淨確認仍需要一個從未用於開發的新賽季。",
              "- 在「決策圈之後的每一圈」這個策略試算真正使用的範圍，M1 只比 B1 好約 2–5%，沒有達到 10–15% 的目標；只有下一圈與前 5–10 圈的累積誤差達標。先前「比舊模型少 35% 誤差」主要來自資料配對方式（B1 用同樣的配對也受惠），不是來自 XGBoost 本身。",
              "- 每條賽道只有一到三個開發賽季；2026 新規則的車沒有學過。",
              "- LightGBM 是原計畫書的選用組，這次沒有做。", ""]
    return "\n".join(lines)


def render_saved(root: Path = ROOT):
    """Repair presentation from saved CV; require identical held-out numerical results."""
    import hashlib
    path = root / "reports/rq1/rq1_evaluation.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    metadata = json.loads((root / "artifacts/model_metadata.json").read_text(encoding="utf-8"))
    if report["model_version"] != metadata["version"]:
        raise ValueError("Saved report model version changed; rerun the complete RQ1 experiment")
    bundle = joblib.load(root / "artifacts/pace_models.joblib")
    events = pd.read_parquet(root / "data/events.parquet")
    pairs = decision_pairs(events.loc[events["season"].between(2022, 2025)])
    pairs = pairs.loc[delta(pairs).abs() <= MAX_ABS_DELTA_S].reset_index(drop=True)
    test = pairs.loc[pairs["season"].eq(2025)].reset_index(drop=True)
    measured = held_out(bundle, test, events)
    original = {k: v for k, v in report["held_out_2025"].items() if k != "by_track_metrics"}
    comparable = {k: v for k, v in measured.items() if k != "by_track_metrics"}
    if comparable != original:
        raise ValueError("Held-out numerical results changed; saved CV cannot be reused")
    report["held_out_2025"] = measured
    report["rendered_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["render_inputs_sha256"] = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("artifacts/pace_models.joblib", "artifacts/model_metadata.json", "data/events.parquet")}
    text = markdown(report)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (path.parent / "RQ1.md").write_text(text, encoding="utf-8")
    print("RQ1 presentation regenerated; existing 5-fold and 66-fold CV results retained", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-loro", action="store_true")
    parser.add_argument("--render-saved", action="store_true", help="regenerate presentation after verifying saved held-out results")
    args = parser.parse_args()
    render_saved() if args.render_saved else run(loro=not args.skip_loro)
