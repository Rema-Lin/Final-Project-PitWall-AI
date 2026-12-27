"""Incident bank: real safety cars, virtual safety cars and retirements, for random race events.

Built from every cached Grand Prix of the development seasons 2022-2024 (the 2025 test season is
only used for the held-out check below, never for fitting or model choice):

* Lap flags come from the same per-lap classification the hindsight replay uses
  (`FieldSimulator._actual_future`: the field's modal track status; RED > SC > VSC within a lap).
* An event is a maximal run of SC/VSC laps (a run that contains an SC lap is an SC event). Its
  per-lap pace multipliers are measured like the hindsight replay does (front-three cars against
  nearby clean green laps), so a sampled event slows the field the way real ones did.
* "At risk" lap L: lap L-1 was green and dry and L >= 2. Lap-1 incidents, restarts after a red
  flag and wet laps are not counted. An event "starts" at L when L is flagged and L-1 is at risk.
* Retirement: a car that completed `after_lap` >= 1 laps and did not finish. Exposure is the dry
  laps each car attempted from lap 2.

Model choice by leave-one-season-out Poisson deviance on 2022-2024 among: one constant rate;
a rate per race third; per race third times a shrunken circuit factor (gamma-Poisson empirical
Bayes). The chosen variant is then scored once on 2025 next to the others.

Retirement rate: reliability improved every season, so a pooled rate may over-predict. Candidate
season weightings (pooled; exponential recency weights with a half-life of 2, 1 or 0.5 seasons;
latest season only) are compared by forward-chained validation inside 2022-2024: fit on the
seasons before T, score the Poisson deviance of per-race retirement counts in T. Only T = 2024
separates the candidates (one earlier season cannot be weighted), which is disclosed in the report
together with a paired race bootstrap. 2025 is scored once afterwards and never chooses.

    python -m ml.incidents
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from data_pipeline.tracks import track_key

ROOT = Path(__file__).resolve().parents[1]
FIT_SEASONS = (2022, 2023, 2024)
TEST_SEASON = 2025
BINS = 3
WET = ("INTERMEDIATE", "WET")
VARIANTS = ("constant", "race_third", "race_third_x_circuit")
# name -> half-life in seasons (None = every season counts equally, 0 = newest season only).
RETIREMENT_SCHEMES = {"pooled": None, "half_life_2": 2.0, "half_life_1": 1.0, "half_life_0.5": 0.5, "latest_season": 0.0}
BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED = 2000, 20261116


def progress_bin(lap: int, total: int) -> int:
    return min(BINS - 1, int(BINS * (lap - 1) / total))


def race_record(field, meta: dict) -> dict:
    """Events, at-risk laps and retirements of one historical race (whole race: calibration only)."""
    session_id, total = meta["session_id"], int(meta["total_laps"])
    frame = field.store.laps(session_id)
    future = field._actual_future(frame, 0, total, session_id)
    flags, multipliers = future["flags"], future["multipliers"]
    wet_share = frame.groupby("lap")["compound"].agg(lambda s: float(s.isin(WET).mean()))
    wet = {int(lap) for lap, share in wet_share.items() if share > 0.5}
    at_risk = [0] * BINS
    events, wet_events, restarts = [], 0, 0
    lap = 1
    while lap <= total:
        kind = flags.get(lap)
        if kind not in ("SC", "VSC"):
            if lap >= 2 and lap - 1 not in flags and lap - 1 not in wet:
                at_risk[progress_bin(lap, total)] += 1  # a red flag starting here was at risk too
            lap += 1
            continue
        start = lap
        kinds = []
        while lap <= total and flags.get(lap) in ("SC", "VSC"):
            kinds.append(flags[lap])
            lap += 1
        previous = start - 1
        if start >= 2 and previous not in flags and previous not in wet:
            at_risk[progress_bin(start, total)] += 1
            events.append({"kind": "SC" if "SC" in kinds else "VSC", "start_lap": start,
                           "bin": progress_bin(start, total), "laps": len(kinds),
                           "reaches_finish": lap - 1 >= total,
                           "pace_multipliers": [multipliers.get(x) for x in range(start, start + len(kinds))]})
        elif previous in wet:
            wet_events += 1
        elif flags.get(previous) == "RED":
            restarts += 1
    retirements, car_laps = [], 0
    for driver, (laps_done, _, finished) in future["last"].items():
        if laps_done < 1:
            continue
        attempted = range(2, (min(total, laps_done) if finished else min(total, laps_done + 1)) + 1)
        car_laps += sum(1 for x in attempted if x not in wet)
        if not finished and laps_done < total and laps_done + 1 not in wet:
            retirements.append({"driver": driver, "after_lap": int(laps_done)})
    return {"session_id": session_id, "season": int(meta["season"]), "track": track_key(meta["race"]),
            "total_laps": total, "at_risk_laps_by_third": at_risk, "events": events,
            "wet_laps": len(wet), "red_flag_laps": sum(1 for k in flags.values() if k == "RED"),
            "events_on_wet_laps_excluded": wet_events, "restarts_after_red_excluded": restarts,
            "lap1_flagged_excluded": flags.get(1) in ("SC", "VSC"),
            "dry_car_laps": car_laps, "retirements": retirements}


def season_weight(season: int, latest: int, half_life: float | None) -> float:
    if half_life is None:
        return 1.0
    if half_life == 0:
        return 1.0 if season == latest else 0.0
    return 0.5 ** ((latest - season) / half_life)


def retirement_hazard(records: list[dict], scheme: str = "pooled") -> float:
    """Retirements per dry car-lap, seasons weighted relative to the newest season in `records`."""
    if not records:
        return 0.0
    half_life, latest = RETIREMENT_SCHEMES[scheme], max(r["season"] for r in records)
    weights = [season_weight(r["season"], latest, half_life) for r in records]
    exposure = sum(w * r["dry_car_laps"] for w, r in zip(weights, records))
    return sum(w * len(r["retirements"]) for w, r in zip(weights, records)) / max(exposure, 1.0)


def retirement_deviance(hazard: float, records: list[dict]) -> list[float]:
    """Poisson deviance of each race's retirement count (lower is better)."""
    out = []
    for r in records:
        mu, y = max(hazard * r["dry_car_laps"], 1e-9), len(r["retirements"])
        out.append(2 * ((y * math.log(y / mu) if y else 0.0) - (y - mu)))
    return out


def select_retirement_scheme(development: list[dict]) -> dict:
    """Forward-chained choice of the season weighting; 2022-2024 only."""
    seasons = sorted({r["season"] for r in development})
    folds, per_race = {}, {name: [] for name in RETIREMENT_SCHEMES}
    for target in seasons[1:]:
        train = [r for r in development if r["season"] < target]
        held = [r for r in development if r["season"] == target]
        row = {}
        for name in RETIREMENT_SCHEMES:
            hazard = retirement_hazard(train, name)
            scores = retirement_deviance(hazard, held)
            if len({r["season"] for r in train}) > 1:  # one training season: every scheme is the same rate
                per_race[name] += scores
            row[name] = {"hazard_per_car_lap": round(hazard, 6), "poisson_deviance": round(sum(scores), 3),
                         "expected_retirements": round(hazard * sum(r["dry_car_laps"] for r in held), 2)}
        folds[str(target)] = {"train_seasons": sorted({r["season"] for r in train}), "races": len(held),
                              "observed_retirements": sum(len(r["retirements"]) for r in held),
                              "informative": len({r["season"] for r in train}) > 1, "schemes": row}
    totals = {name: round(sum(folds[t]["schemes"][name]["poisson_deviance"] for t in folds), 3) for name in RETIREMENT_SCHEMES}
    chosen = min(RETIREMENT_SCHEMES, key=lambda name: totals[name])  # ties keep the earlier (more pooled) scheme
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(per_race["pooled"])
    draws = rng.integers(n, size=(BOOTSTRAP_RESAMPLES, n)) if n else np.zeros((0, 0), dtype=int)
    pooled = np.array(per_race["pooled"])
    bootstrap = {}
    for name in RETIREMENT_SCHEMES:
        if name == "pooled" or not n:
            continue
        diff = (np.array(per_race[name]) - pooled)[draws].sum(axis=1)
        bootstrap[name] = {"share_resamples_better_than_pooled": round(float(np.mean(diff < 0)), 4),
                           "deviance_difference_p5_p95": [round(float(np.percentile(diff, q)), 3) for q in (5, 95)]}
    return {"method": "forward-chained Poisson deviance of per-race retirement counts (fit on seasons before T, score T)",
            "candidates": {name: ("equal weights" if h is None else "newest season only" if h == 0 else f"half-life {h:g} seasons")
                           for name, h in RETIREMENT_SCHEMES.items()},
            "folds": folds, "total_deviance": totals, "chosen": chosen,
            "informative_folds": [t for t in folds if folds[t]["informative"]], "informative_races": n,
            "paired_race_bootstrap_vs_pooled": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "schemes": bootstrap},
            "by_season": {str(s): {"races": sum(1 for r in development if r["season"] == s),
                                   "retirements": sum(len(r["retirements"]) for r in development if r["season"] == s),
                                   "dry_car_laps": sum(r["dry_car_laps"] for r in development if r["season"] == s)} for s in seasons},
            "caveat": "Only folds with two or more training seasons separate the schemes; the choice rests on that many races and is weak evidence."}


def fit(records: list[dict], variant: str, retirement_scheme: str = "pooled") -> dict:
    """Event-start hazard per at-risk lap; see module docstring."""
    exposure = np.array([sum(r["at_risk_laps_by_third"][b] for r in records) for b in range(BINS)], dtype=float)
    starts = np.array([sum(1 for r in records for e in r["events"] if e["bin"] == b) for b in range(BINS)], dtype=float)
    if variant == "constant":
        base = np.full(BINS, starts.sum() / max(exposure.sum(), 1.0))
    else:
        base = starts / np.maximum(exposure, 1.0)
    factors, inverse_k = {}, 0.0
    if variant == "race_third_x_circuit":
        observed, expected = {}, {}
        for r in records:
            observed[r["track"]] = observed.get(r["track"], 0) + len(r["events"])
            expected[r["track"]] = expected.get(r["track"], 0.0) + float(np.dot(r["at_risk_laps_by_third"], base))
        o = np.array([observed[t] for t in observed], dtype=float)
        e = np.array([expected[t] for t in observed], dtype=float)
        inverse_k = max(0.0, float(((o - e) ** 2 - o).sum() / (e ** 2).sum()))
        for track in observed:
            factors[track] = 1.0 if inverse_k == 0 else (observed[track] + 1 / inverse_k) / (expected[track] + 1 / inverse_k)
    sc = sum(1 for r in records for e in r["events"] if e["kind"] == "SC")
    total_events = sum(len(r["events"]) for r in records)
    retirements = sum(len(r["retirements"]) for r in records)
    car_laps = sum(r["dry_car_laps"] for r in records)
    return {"variant": variant, "base_hazard_by_third": [round(float(x), 6) for x in base],
            "at_risk_laps_by_third": exposure.astype(int).tolist(), "event_starts_by_third": starts.astype(int).tolist(),
            "circuit_factor": {k: round(v, 4) for k, v in sorted(factors.items())},
            "circuit_overdispersion_inverse_k": round(inverse_k, 4),
            "share_sc": round(sc / total_events, 4) if total_events else 0.5,
            "events": total_events, "retirement_hazard_per_car_lap": round(retirement_hazard(records, retirement_scheme), 6),
            "retirement_scheme": retirement_scheme,
            "pooled_retirement_hazard_per_car_lap": round(retirements / max(car_laps, 1), 6),
            "retirements": retirements, "dry_car_laps": car_laps, "sessions": len(records)}


def expected_events(model: dict, record: dict) -> float:
    factor = model["circuit_factor"].get(record["track"], 1.0)
    return float(np.dot(record["at_risk_laps_by_third"], model["base_hazard_by_third"])) * factor


def deviance(model: dict, records: list[dict]) -> float:
    """Poisson deviance of event counts per race (lower is better)."""
    total = 0.0
    for r in records:
        mu, y = max(expected_events(model, r), 1e-9), len(r["events"])
        total += 2 * ((y * math.log(y / mu) if y else 0.0) - (y - mu))
    return total


def held_out(model: dict, records: list[dict]) -> dict:
    observed = sum(len(r["events"]) for r in records)
    expected = sum(expected_events(model, r) for r in records)
    # P(at least one SC/VSC start in the second half of the race): calibration on a per-race event.
    briers = []
    for r in records:
        half = r["total_laps"] // 2
        hazard = [model["base_hazard_by_third"][progress_bin(lap, r["total_laps"])] * model["circuit_factor"].get(r["track"], 1.0)
                  for lap in range(half + 1, r["total_laps"] + 1)]
        p_any = 1 - float(np.prod([1 - h for h in hazard]))
        happened = any(e["start_lap"] > half for e in r["events"])
        briers.append((p_any - happened) ** 2)
    retirements = sum(len(r["retirements"]) for r in records)
    exposure = sum(r["dry_car_laps"] for r in records)
    return {"sessions": len(records), "observed_event_starts": observed, "expected_event_starts": round(expected, 2),
            "poisson_deviance": round(deviance(model, records), 3),
            "brier_any_event_second_half": round(float(np.mean(briers)), 4),
            "observed_retirements": retirements,
            "expected_retirements": round(exposure * model["retirement_hazard_per_car_lap"], 2)}


def build(root: Path = ROOT) -> dict:
    started = time.perf_counter()
    from simulator.field import FieldSimulator
    field = FieldSimulator()
    metas = [m for m in field.store.list_races() if int(m["season"]) in (*FIT_SEASONS, TEST_SEASON)]
    records = [race_record(field, m) for m in metas]
    development = [r for r in records if r["season"] in FIT_SEASONS]
    test = [r for r in records if r["season"] == TEST_SEASON]
    selection = {}
    for variant in VARIANTS:
        scores = []
        for season in FIT_SEASONS:
            train = [r for r in development if r["season"] != season]
            scores.append(deviance(fit(train, variant), [r for r in development if r["season"] == season]))
        selection[variant] = {"leave_one_season_out_deviance": round(float(sum(scores)), 3),
                              "by_held_out_season": dict(zip(map(str, FIT_SEASONS), [round(s, 3) for s in scores]))}
    chosen = min(VARIANTS, key=lambda v: selection[v]["leave_one_season_out_deviance"])
    retirement = select_retirement_scheme(development)
    models = {variant: fit(development, variant, retirement["chosen"]) for variant in VARIANTS}
    check = {variant: held_out(models[variant], test) for variant in VARIANTS}
    test_exposure = sum(r["dry_car_laps"] for r in test)
    retirement_check = {}
    for name in RETIREMENT_SCHEMES:  # scored after the choice; never used to choose
        hazard = retirement_hazard(development, name)
        retirement_check[name] = {"hazard_per_car_lap": round(hazard, 6), "expected_retirements": round(hazard * test_exposure, 2),
                                  "observed_retirements": sum(len(r["retirements"]) for r in test),
                                  "poisson_deviance": round(sum(retirement_deviance(hazard, test)), 3)}
    durations = {kind: sorted(e["laps"] for r in development for e in r["events"] if e["kind"] == kind and not e["reaches_finish"])
                 for kind in ("SC", "VSC")}
    bank = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
            "fit_seasons": list(FIT_SEASONS), "test_season_used_for_fit": False, "test_season": TEST_SEASON,
            "chosen_variant": chosen, "selection": selection,
            "retirement_scheme": retirement["chosen"], "retirement_selection": retirement,
            "definitions": {"at_risk_lap": "lap L >= 2 whose previous lap was green and dry",
                            "event": "maximal run of SC/VSC laps starting on an at-risk lap; SC if any lap is SC",
                            "pace_multipliers": "front-three lap time / nearby clean green laps, clamped 1.0-2.0 (as in the hindsight replay)",
                            "retirement": "did not finish after completing at least one lap; dry laps only",
                            "excluded": "lap-1 incidents, restarts after a red flag, events on wet laps, red flags themselves"},
            "durations_laps_not_reaching_finish": durations,
            "races": development}
    path = root / "artifacts" / "incident_bank.json"
    text = json.dumps(bank, ensure_ascii=False, indent=1)
    path.write_text(text, encoding="utf-8")
    report = {"artifact": "artifacts/incident_bank.json", "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
              "chosen_variant": chosen, "selection_on_development_seasons": selection,
              "fitted_on_2022_2024": models[chosen], "all_variants_fitted": models,
              "held_out_2025": check, "retirement_selection_on_development_seasons": retirement,
              "retirement_held_out_2025": retirement_check, "durations_laps_not_reaching_finish": durations,
              "elapsed_s": round(time.perf_counter() - started, 2)}
    out = root / "reports" / "incidents"
    out.mkdir(parents=True, exist_ok=True)
    (out / "incidents.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "INCIDENTS.md").write_text(markdown(report, records), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("chosen_variant", "selection_on_development_seasons", "held_out_2025",
                                             "retirement_selection_on_development_seasons", "retirement_held_out_2025", "elapsed_s")}, ensure_ascii=False, indent=2), flush=True)
    return report


def markdown(report: dict, records: list[dict]) -> str:
    model = report["fitted_on_2022_2024"]
    check = report["held_out_2025"]
    names = {"constant": "固定機率", "race_third": "依比賽進度（前、中、後三段）", "race_third_x_circuit": "三段 × 賽道係數（往平均收斂）"}
    hazard = model["base_hazard_by_third"]
    factor = model["circuit_factor"]
    scheme_names = {"pooled": "各賽季同權重", "half_life_2": "半衰期 2 個賽季", "half_life_1": "半衰期 1 個賽季",
                    "half_life_0.5": "半衰期 0.5 個賽季", "latest_season": "只用最近一個賽季"}
    lines = [
        "# 隨機安全車／VSC 與退賽：機率校正",
        "",
        "由 `python -m ml.incidents` 產生；全場 Monte Carlo（`run_field_monte_carlo`）用這份機率抽樣。",
        "",
        "## 資料與定義",
        "",
        f"- 校正資料：2022–2024 年快取的每一站正賽（{model['sessions']} 場）；2025 年只做最後核對，不參與估計或挑選模型。",
        "- 每圈旗號沿用賽後重播的判定（全場多數車的賽道狀態；同一圈 RED > SC > VSC）。",
        "- 一次「事件」= 連續的 SC／VSC 圈；其中有任何一圈是 SC 就算 SC。每圈慢速倍率用賽後重播同一套量法（前三名對照前後的乾淨綠旗圈）。",
        "- 「可能出事的圈」：第 2 圈以後、前一圈是綠旗且乾地。第 1 圈事故、紅旗後的重新起跑、雨地上的事件和紅旗本身都不計。",
        "- 退賽：至少跑完一圈後沒有完賽；只算乾地圈。",
        "",
        "## 模型挑選（只用 2022–2024，留一個賽季輪流當驗證）",
        "",
        "| 模型 | 留一賽季 Poisson deviance（越低越好） |",
        "| --- | ---: |",
    ]
    for variant, score in report["selection_on_development_seasons"].items():
        mark = "（採用）" if variant == report["chosen_variant"] else ""
        lines.append(f"| {names[variant]}{mark} | {score['leave_one_season_out_deviance']:.2f} |")
    lines += [
        "",
        "## 採用的機率（2022–2024 全部擬合）",
        "",
        f"- 每個「可能出事的圈」開始一次 SC 或 VSC 的機率：前段 {hazard[0]:.2%}、中段 {hazard[1]:.2%}、後段 {hazard[2]:.2%}"
        f"（{model['events']} 次事件；其中 SC 佔 {model['share_sc']:.0%}）。",
        f"- 退賽：每台車每圈 {model['retirement_hazard_per_car_lap']:.3%}（賽季權重：{scheme_names[model['retirement_scheme']]}；"
        f"不加權是 {model['pooled_retirement_hazard_per_car_lap']:.3%}，{model['retirements']} 次／{model['dry_car_laps']:,} 圈）。",
        f"- 持續圈數從同一批真實事件整段抽樣（SC {len(report['durations_laps_not_reaching_finish']['SC'])} 次、"
        f"VSC {len(report['durations_laps_not_reaching_finish']['VSC'])} 次；直到終點才結束的事件只用來算機率，不用來抽持續圈數）。",
    ]
    if factor:
        top = sorted(factor.items(), key=lambda kv: -kv[1])
        lines.append(f"- 賽道係數（1 = 平均）：最高 {', '.join(f'{k} {v:.2f}' for k, v in top[:4])}；最低 {', '.join(f'{k} {v:.2f}' for k, v in top[-4:])}。")
    else:
        lines.append("- 採用的模型沒有賽道係數：各賽道用同一組機率（資料不足以分辨賽道差異）。")
    lines += [
        "",
        "## 2025 留出核對（模型沒看過）",
        "",
        "| 模型 | 實際事件數 | 預期事件數 | Poisson deviance | 後半段至少一次 SC/VSC 的 Brier | 實際退賽 | 預期退賽 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant, row in check.items():
        lines.append(f"| {names[variant]} | {row['observed_event_starts']} | {row['expected_event_starts']:.1f} | {row['poisson_deviance']:.2f} | "
                     f"{row['brier_any_event_second_half']:.3f} | {row['observed_retirements']} | {row['expected_retirements']:.1f} |")
    chosen, best_2025 = check[report["chosen_variant"]], min(check, key=lambda v: check[v]["poisson_deviance"])
    ratio = chosen["expected_retirements"] / max(chosen["observed_retirements"], 1)
    lines += [
        "",
        f"解讀：採用的模型預期 {chosen['expected_event_starts']:.1f} 次、實際 {chosen['observed_event_starts']} 次，整體頻率吻合。"
        + ("" if best_2025 == report["chosen_variant"] else
           f"但在 2025 上，「{names[best_2025]}」的 deviance 比採用的模型低，表示賽道係數沒有帶來改善；模型是事先用 2022–2024 選定的，不因 2025 結果改選。")
        + f"退賽預期是實際的 {ratio:.2f} 倍"
        + ("，對手退賽的抽樣偏多。" if ratio > 1.1 else "，對手退賽的抽樣偏少。" if ratio < 0.9 else "，大致吻合。"),
    ]
    selection, held = report["retirement_selection_on_development_seasons"], report["retirement_held_out_2025"]
    informative = selection["informative_folds"]
    lines += [
        "",
        "## 退賽率的賽季權重（只用 2022–2024 決定）",
        "",
        "各賽季每台車每圈的退賽率："
        + "、".join(f"{season} 年 {row['retirements'] / max(row['dry_car_laps'], 1):.3%}（{row['retirements']} 次）"
                    for season, row in selection["by_season"].items()) + "。",
        "",
        "做法：用目標賽季之前的資料估計退賽率，預測目標賽季每一場的退賽數，比較 Poisson deviance。"
        f"只有 {'、'.join(informative)} 年這一輪有兩個以上的訓練賽季、分得出不同權重（{selection['informative_races']} 場）；"
        "證據有限，下表同時列出把這些場次重抽 "
        f"{selection['paired_race_bootstrap_vs_pooled']['resamples']:,} 次時，該權重比「同權重」好的比例。",
        "",
        "| 賽季權重 | 內部驗證 deviance（越低越好） | 重抽後優於同權重的比例 | 2022–2024 擬合的退賽率 | 2025 預期退賽 | 2025 deviance |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    bootstrap = selection["paired_race_bootstrap_vs_pooled"]["schemes"]
    for name in selection["candidates"]:
        mark = "（採用）" if name == selection["chosen"] else ""
        share = f"{bootstrap[name]['share_resamples_better_than_pooled']:.0%}" if name in bootstrap else "—"
        lines.append(f"| {scheme_names[name]}{mark} | {selection['total_deviance'][name]:.2f} | {share} | "
                     f"{held[name]['hazard_per_car_lap']:.3%} | {held[name]['expected_retirements']:.1f} | {held[name]['poisson_deviance']:.2f} |")
    observed = held[selection["chosen"]]["observed_retirements"]
    best_held = min(held, key=lambda name: held[name]["poisson_deviance"])
    lines += [
        "",
        f"2025 實際退賽 {observed} 次。2025 兩欄是選定之後才算的核對，不參與選擇"
        + ("；採用的權重在 2025 也是 deviance 最低的。" if best_held == selection["chosen"] else
           f"；在 2025 上 deviance 最低的是「{scheme_names[best_held]}」，不因此改選。"),
    ]
    lines += [
        "",
        "## 限制",
        "",
        "- 機率只依比賽進度（與賽道係數，如有採用）而定；不看天氣、車況、當下車距或前一圈是否有黃旗。",
        "- SC／VSC 與退賽分開抽樣；真實比賽裡很多安全車就是退賽造成的，這個關聯沒有建模。",
        "- 紅旗不隨機抽樣（2022–2024 很少見，而且紅旗會換胎、改變整場策略）；需要時請在「賽道狀況」自己指定。",
        "- 進站損失在 SC／VSC 下的倍率（0.6／0.7）沿用規則設定，不是從資料校正。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    build()
