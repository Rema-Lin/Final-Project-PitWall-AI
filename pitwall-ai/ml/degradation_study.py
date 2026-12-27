"""Long-run tyre degradation: do two candidate changes help far from the decision lap?

Experiment only. It fits throw-away models on 2022-2024, writes a report and never touches
`artifacts/` or reads 2025. Runs on a CPU.

Why: RQ1 showed the pace model is weakest far from the decision lap, where the strategy
simulator needs it most. Two changes are compared with the current design:

* monotone_age   - XGBoost may not predict a faster lap for an older tyre, everything else equal
                   (monotone constraint on tyre_age in both regimes). Guards the extrapolation
                   towards the tyre-age ceiling.
* track_slope    - one extra input: how fast lap times drift per lap of tyre age at this circuit
                   on this compound, measured on the training races only (median within-stint
                   slope, shrunk towards the compound's all-circuit value when a circuit has few
                   stints; an unseen circuit gets the all-circuit value).
* both           - the two together.

Protocol, fixed before any result exists:
* rows: the same decision pairs and outlier rule as `ml.train`, seasons 2022-2024 only;
* folds: leave one season out (3 folds); hyperparameters are the ones already in
  `artifacts/model_metadata.json` and are not re-tuned (they were chosen on 2024, so the fold
  that holds out 2024 is slightly optimistic for every candidate alike);
* primary metric: MAE on rows 16 or more laps after the decision lap, averaged over folds;
* a candidate is recommended only if it (a) beats the current design on the primary metric in
  every fold, (b) improves the fold mean by at least 1 %, and (c) does not worsen the MAE over all
  rows by more than 0.5 %. Among candidates that pass, the lowest primary metric wins; otherwise
  the current design stays. A recommendation is not a retrain: that is a separate, later step,
  and 2025 is only looked at after it.

    python -m ml.degradation_study
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.tracks import track_key
from ml.models import CATEGORICAL, NUMERIC, ROOT, feature_frame
from ml.train import DRY, MAX_ABS_DELTA_S, REGIMES, XGB_FIXED, decision_pairs, delta, preprocessing

SEASONS = (2022, 2023, 2024)
CANDIDATES = {"current": {"monotone": False, "slope": False}, "monotone_age": {"monotone": True, "slope": False},
              "track_slope": {"monotone": False, "slope": True}, "both": {"monotone": True, "slope": True}}
SLOPE = "track_deg_slope"
MIN_STINT_LAPS = 8      # clean laps a stint needs before its slope is measured
SHRINK_STINTS = 10      # a circuit with this many stints sits halfway between its own and the pooled slope
LONG_HORIZON = 16
MIN_GAIN, MAX_OVERALL_LOSS = 0.01, 0.005
GROUPS = ("all_rows", "laps_ahead_16_plus", "laps_ahead_16_30", "laps_ahead_31_plus", "same_set", "new_set", "tyre_age_21_plus")
PRIMARY = "laps_ahead_16_plus"


def stint_slopes(events: pd.DataFrame) -> pd.DataFrame:
    """Least-squares slope of lap time on tyre age for every clean dry stint (s per lap)."""
    clean = events.loc[events["clean"] & events["compound"].isin(DRY)].copy()
    clean["tyre_age"] = pd.to_numeric(clean["tyre_age"], errors="coerce")
    clean = clean.dropna(subset=["tyre_age", "lap_time_s", "stint"])
    clean["track"] = clean["race"].map(track_key)
    keys = ["session_id", "driver", "stint", "track", "compound"]
    grouped = clean.groupby(keys, sort=False)
    stats = grouped.agg(n=("lap", "size"), age_mean=("tyre_age", "mean"), time_mean=("lap_time_s", "mean")).reset_index()
    clean = clean.merge(stats, on=keys)
    clean["_xy"] = (clean["tyre_age"] - clean["age_mean"]) * (clean["lap_time_s"] - clean["time_mean"])
    clean["_xx"] = (clean["tyre_age"] - clean["age_mean"]) ** 2
    sums = clean.groupby(keys, sort=False)[["_xy", "_xx"]].sum().reset_index()
    stats = stats.merge(sums, on=keys)
    stats = stats.loc[(stats["n"] >= MIN_STINT_LAPS) & (stats["_xx"] > 0)].copy()
    stats["slope"] = stats["_xy"] / stats["_xx"]
    return stats[["session_id", "track", "compound", "slope"]]


def slope_table(slopes: pd.DataFrame, train_sessions) -> dict:
    """(track, compound) -> shrunken median slope from the training races; ('*', compound) -> pooled."""
    train = slopes.loc[slopes["session_id"].isin(set(train_sessions))]
    pooled = train.groupby("compound")["slope"].median().to_dict()
    table = {("*", str(c)): float(v) for c, v in pooled.items()}
    for (track, compound), group in train.groupby(["track", "compound"]):
        weight = len(group) / (len(group) + SHRINK_STINTS)
        table[(str(track), str(compound))] = float(weight * group["slope"].median() + (1 - weight) * pooled[compound])
    return table


def slope_feature(frame: pd.DataFrame, table: dict) -> np.ndarray:
    fallback = float(np.median([v for (track, _), v in table.items() if track == "*"])) if table else 0.0
    tracks = frame["race"].map(track_key).to_numpy()
    compounds = frame["compound"].astype(str).to_numpy()
    return np.array([table.get((t, c), table.get(("*", c), fallback)) for t, c in zip(tracks, compounds)])


def design(frame: pd.DataFrame, table: dict | None) -> pd.DataFrame:
    features = feature_frame(frame)
    if table is not None:
        features[SLOPE] = slope_feature(frame, table)
    return features


def monotone_constraints(numeric: list[str], width: int) -> tuple:
    """+1 on tyre_age (StandardScaler keeps the direction); every other column is free."""
    return tuple(1 if i == numeric.index("tyre_age") else 0 for i in range(width))


def xgboost_fit(x, y, selected: dict, constraints: tuple | None, device: str):
    from xgboost import XGBRegressor
    params = {**XGB_FIXED, "device": device}
    if constraints is not None:
        params["monotone_constraints"] = constraints
    return XGBRegressor(n_estimators=selected["best_iteration"] + 1, max_depth=selected["max_depth"],
                        learning_rate=selected["learning_rate"], **params).fit(x, y)


def score(test: pd.DataFrame, predicted: np.ndarray) -> dict:
    error = np.abs(predicted - test["lap_time_s"].to_numpy())
    ahead, new, age = test["laps_ahead"].to_numpy(), test["new_set"].to_numpy() == 1, test["tyre_age"].to_numpy()
    masks = {"all_rows": np.ones(len(test), bool), "laps_ahead_16_plus": ahead >= LONG_HORIZON,
             "laps_ahead_16_30": (ahead >= 16) & (ahead <= 30), "laps_ahead_31_plus": ahead >= 31,
             "same_set": ~new, "new_set": new, "tyre_age_21_plus": age >= 21}
    return {name: {"n": int(mask.sum()), "mae_s": round(float(error[mask].mean()), 5) if mask.any() else None} for name, mask in masks.items()}


def fold_predictions(train: pd.DataFrame, test: pd.DataFrame, slopes: pd.DataFrame, selected: dict, options: dict, fit, device: str) -> np.ndarray:
    table = slope_table(slopes, train["session_id"].unique()) if options["slope"] else None
    numeric = NUMERIC + ([SLOPE] if options["slope"] else [])
    prep = preprocessing(numeric, CATEGORICAL)
    x_train, x_test = prep.fit_transform(design(train, table)), prep.transform(design(test, table))
    constraints = monotone_constraints(numeric, x_train.shape[1]) if options["monotone"] else None
    target = delta(train).to_numpy()
    predicted = np.zeros(len(test))
    for name, flag in REGIMES:
        train_mask, test_mask = train["new_set"].eq(flag).to_numpy(), test["new_set"].eq(flag).to_numpy()
        model = fit(x_train[train_mask], target[train_mask], selected[name], constraints, device)
        if test_mask.any():
            predicted[test_mask] = np.asarray(model.predict(x_test[test_mask]))
    return predicted + test["recent_pace_s"].to_numpy()


def decide(folds: dict) -> dict:
    """Apply the fixed recommendation rule to per-fold scores: {candidate: [fold score dict, ...]}."""
    base_primary = [f[PRIMARY]["mae_s"] for f in folds["current"]]
    base_all = float(np.mean([f["all_rows"]["mae_s"] for f in folds["current"]]))
    verdicts, passing = {}, []
    for name, scores in folds.items():
        if name == "current":
            continue
        primary = [f[PRIMARY]["mae_s"] for f in scores]
        gain = (np.mean(base_primary) - np.mean(primary)) / np.mean(base_primary)
        overall_change = (float(np.mean([f["all_rows"]["mae_s"] for f in scores])) - base_all) / base_all
        checks = {"better_in_every_fold": bool(all(p < b for p, b in zip(primary, base_primary))),
                  "fold_mean_gain_at_least_1_percent": bool(gain >= MIN_GAIN),
                  "all_rows_not_worse_than_half_percent": bool(overall_change <= MAX_OVERALL_LOSS)}
        verdicts[name] = {"primary_gain_fraction": round(float(gain), 4), "all_rows_change_fraction": round(float(overall_change), 4),
                          "folds_better": f"{sum(p < b for p, b in zip(primary, base_primary))}/{len(primary)}",
                          **checks, "passes": all(checks.values())}
        if verdicts[name]["passes"]:
            passing.append((float(np.mean(primary)), name))
    return {"recommended": min(passing)[1] if passing else "current", "candidates": verdicts,
            "rule": "better on rows 16+ laps ahead in every fold, fold-mean gain >= 1 %, all-row MAE not worse by more than 0.5 %; lowest primary MAE among those that pass"}


def run(root: Path = ROOT, device: str = "cpu", fit=xgboost_fit, out: Path | None = None) -> dict:
    started = time.perf_counter()
    root = Path(root)
    events = pd.read_parquet(root / "data" / "events.parquet")
    events = events.loc[events["season"].isin(SEASONS)]
    pairs = decision_pairs(events)
    pairs = pairs.loc[delta(pairs).abs() <= MAX_ABS_DELTA_S].reset_index(drop=True)
    selected = json.loads((root / "artifacts" / "model_metadata.json").read_text(encoding="utf-8"))["selected_parameters"]
    slopes = stint_slopes(events)
    folds = {name: [] for name in CANDIDATES}
    for season in SEASONS:
        train, test = pairs.loc[pairs["season"] != season], pairs.loc[pairs["season"] == season]
        for name, options in CANDIDATES.items():
            folds[name].append({"held_out_season": season, "rows": int(len(test)),
                                **score(test, fold_predictions(train, test, slopes, selected, options, fit, device))})
            print(f"{season} {name}: all {folds[name][-1]['all_rows']['mae_s']}  16+ {folds[name][-1][PRIMARY]['mae_s']}", flush=True)
    summary = {name: {group: round(float(np.mean([f[group]["mae_s"] for f in scores])), 5) for group in GROUPS} for name, scores in folds.items()}
    table = slope_table(slopes, events["session_id"].unique())
    by_track = sorted(((v, t, c) for (t, c), v in table.items() if t != "*"))
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "device": device, "seasons": list(SEASONS),
              "test_season_2025_read": False, "production_artifacts_changed": False,
              "rows": int(len(pairs)), "hyperparameters": selected, "fold_mean_mae_s": summary, "folds": folds,
              "decision": decide(folds),
              "track_slope_feature": {"stints_measured": int(len(slopes)), "pooled_s_per_lap": {c: round(v, 4) for (t, c), v in table.items() if t == "*"},
                                      "lowest": [{"track": t, "compound": c, "s_per_lap": round(v, 4)} for v, t, c in by_track[:5]],
                                      "highest": [{"track": t, "compound": c, "s_per_lap": round(v, 4)} for v, t, c in by_track[-5:]],
                                      "note": "Raw within-stint drift: it includes fuel burn-off, which makes most values negative. The model also sees the lap number."},
              "limitations": ["Three folds, one per season: differences of a few thousandths of a second are within fold-to-fold noise.",
                              "Hyperparameters were chosen on 2024 for the current design and reused for every candidate.",
                              "Rows far from the decision lap come only from long real stints and late-race laps, so they over-represent one-stop races.",
                              "A lower lap-time error does not show that the strategy recommendations get better; that needs the backtests after a retrain."],
              "elapsed_s": round(time.perf_counter() - started, 1)}
    out = Path(out) if out else root / "reports" / "degradation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "degradation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "DEGRADATION.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"fold_mean_mae_s": summary, "decision": report["decision"], "elapsed_s": report["elapsed_s"]}, ensure_ascii=False, indent=1), flush=True)
    return report


def markdown(report: dict) -> str:
    names = {"current": "目前的設計", "monotone_age": "胎齡單調限制", "track_slope": "賽道退化斜率特徵", "both": "兩者都加"}
    groups = {"all_rows": "全部列", "laps_ahead_16_plus": "決策圈後 16 圈以上（主要指標）", "laps_ahead_16_30": "16–30 圈", "laps_ahead_31_plus": "31 圈以上",
              "same_set": "留在原胎", "new_set": "換胎後", "tyre_age_21_plus": "胎齡 21 圈以上"}
    summary, decision = report["fold_mean_mae_s"], report["decision"]
    lines = [
        "# 長距離胎耗：兩種改法有沒有幫助？",
        "",
        "由 `python -m ml.degradation_study` 產生。只是實驗：模型用完即丟，沒有改動 `artifacts/`，也沒有讀 2025 年資料。",
        "",
        "## 做法",
        "",
        "- 資料：2022–2024 的「決策圈→之後各圈」配對，和正式模型同一套規則；輪流留一個賽季當驗證，共三輪。",
        "- 參數沿用正式模型的設定，不重新挑選。",
        "- 胎齡單調限制：其他條件相同時，胎越舊預測圈速不能越快。",
        "- 賽道退化斜率：多一個輸入，表示這條賽道這種配方每多跑一圈圈速漂移多少（只用訓練那幾季的資料量測，樣本少的賽道往全體平均收斂）。",
        "- 事先定好的採用條件：主要指標每一輪都比目前好、三輪平均至少進步 1%、全部列的誤差不能變差超過 0.5%。",
        "",
        "## 三輪平均誤差（MAE，秒；越小越好）",
        "",
        "| 範圍 | " + " | ".join(names[n] for n in summary) + " |",
        "| --- | " + " | ".join("---:" for _ in summary) + " |",
    ]
    for group, title in groups.items():
        lines.append(f"| {title} | " + " | ".join(f"{summary[n][group]:.4f}" for n in summary) + " |")
    lines += ["", "## 各賽季的主要指標", "", "| 留出的賽季 | " + " | ".join(names[n] for n in summary) + " |",
              "| --- | " + " | ".join("---:" for _ in summary) + " |"]
    for index, season in enumerate(report["seasons"]):
        lines.append(f"| {season} | " + " | ".join(f"{report['folds'][n][index][PRIMARY]['mae_s']:.4f}" for n in summary) + " |")
    lines += ["", "## 結論", ""]
    for name, verdict in decision["candidates"].items():
        lines.append(f"- {names[name]}：主要指標{'進步' if verdict['primary_gain_fraction'] >= 0 else '退步'} {abs(verdict['primary_gain_fraction']):.1%}"
                     f"（{verdict['folds_better']} 輪比目前好），全部列{'變差' if verdict['all_rows_change_fraction'] > 0 else '變好'} "
                     f"{abs(verdict['all_rows_change_fraction']):.1%}；{'符合' if verdict['passes'] else '不符合'}採用條件。")
    lines += ["", ("沒有候選符合事先定好的條件，維持目前的設計。" if decision["recommended"] == "current" else
                   f"建議採用「{names[decision['recommended']]}」。這只是建議：正式模型還沒重訓，重訓後要重跑殘差庫、回測與報告，2025 年只在那之後看一次。"),
              "", "## 限制", "",
              "- 只有三輪（每個賽季一輪），千分之幾秒的差距在各輪的波動範圍內。",
              "- 參數是先前用 2024 年替目前的設計挑的，所有候選共用。",
              "- 離決策圈很遠的列只來自真實的長 stint 與賽末圈，一停策略的比賽佔比偏高。",
              "- 圈速誤差變小不代表策略建議變好；那要重訓後用回測確認。", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args()
    run(arguments.root, out=arguments.out)
