"""How far off is this kind of answer? Measured numbers from the blind test, in plain words.

Grouping uses only what is known at the decision (season, whether the circuit has its own pit-loss
estimate), never what happened later in the race. Source: reports/blind/blind_test.json, and
final_test_2026.json beside it for the last two unseen races.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "reports" / "blind" / "blind_test.json"
FINAL = "final_test_2026.json"  # beside REPORT
SEASONS = "accuracy_by_season.json"  # beside REPORT
QUESTIONS = ("rejoin", "rival_pit", "undercut", "race_order")
STRATEGY_LABEL = "情境比較：盲測沒有勝過猜名次不變"
TRAINING = "這一年是訓練資料，這裡列的是 2025–2026 的成績。"


@lru_cache(maxsize=4)
def _load(path: str, stamp: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read(path: Path) -> dict | None:
    try:
        return _load(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError):
        return None


def report() -> dict | None:
    return _read(REPORT)


def unseen(data: dict) -> dict | None:
    """The races scored once, after everything was fixed: Qatar, then Las Vegas and Abu Dhabi, averaged over all cases."""
    parts = [part for part in (data.get("holdout_2026"), _read(REPORT.with_name(FINAL))) if part]
    if not parts:
        return None
    races, scores = {}, {}
    for part in parts:  # calendar order comes from the first test, which left out the two races scored later
        stops = {race["session_id"]: race["rejoin"]["cases"] for race in part["by_race"]}
        races.update({race["session_id"]: {**race, "stops": stops.get(race["session_id"])} for race in part["completeness"]})
    for question in QUESTIONS:
        scored = [part["scores"][question] for part in parts if part["scores"][question].get("cases")]
        cases = sum(s["cases"] for s in scored)
        scores[question] = {"cases": cases, **({k: round(sum(s[k] * s["cases"] for s in scored) / cases, 4) for k in ("system", "simple_rule")} if cases else {})}
    return {"scores": scores, "races": list(races.values()), "scored_at_utc": parts[-1]["scored_at_utc"]}


def _group(data: dict, season: int) -> tuple[str, dict]:
    seasons = data["by_season"]
    return (str(season), seasons[str(season)]) if str(season) in seasons else ("2025–2026", data["pooled"])


def reliability(question: str, season: int, *, assumed_pit_loss: bool = False) -> dict:
    """`question`: rejoin, rival_pit, undercut or race_order (whole-race strategy)."""
    data = report()
    if data is None:
        return {"question": question, "verdict": "unknown", "label": "尚未盲測", "simple_label": None, "note": None}
    group, scores = _group(data, int(season))
    score, verdict, notes, extra = scores[question], data["verdicts"][question], [], {}
    if int(season) <= 2024:
        notes.append(TRAINING)
    if question == "rejoin":
        if assumed_pit_loss:
            score = data["pooled"]["rejoin"]["assumed_23_s"]
            verdict, group = "no_advantage" if score["system"] >= score["simple_rule"] else verdict, "新賽道"
            notes.append(f"這條賽道沒有 2022–2024 進站損失資料，只有 {score['races']} 場可比，{'沒有比' if verdict == 'no_advantage' else '比'}簡單規則好。")
        elif verdict == "not_confirmed":
            last = unseen(data)
            races, last = sum(race["included"] for race in last["races"]), last["scores"]["rejoin"]
            notes.append(f"最後 {races} 場全新比賽，能算的 {last['cases']} 次進站平均差 {last['system']:.1f} 名，簡單規則差 {last['simple_rule']:.1f} 名，場數太少，還不能說已確認。")
        safety_car = scores["rejoin"]["neutralised_during_stop"]
        if safety_car.get("cases"):
            notes.append(f"途中出現安全車時不適用（那時平均差 {safety_car['system']:.1f} 名）。")
        label, simple = f"{group} 盲測：平均差 {score['system']:.1f} 名，{score['cases']} 次", f"簡單規則（固定 23 秒）差 {score['simple_rule']:.1f} 名"
    elif question == "rival_pit":
        label = f"{group} 盲測：分辨誰會進站，{score['auc']:.0%} 對"
        simple = f"只看胎齡 {score['simple_rule_auc']:.0%} 對"
    elif question == "undercut":
        score = data["pooled"]["undercut"]
        extra = {"success_rate": score["success_rate"]}
        label, simple = f"盲測 {score['cases']} 次：還沒證明看車距比看平均準", f"2025–2026 實際成功 {score['success_rate']:.0%}"
        notes.append("只算前車 6 圈內也進站的情況。")
    else:
        score = data["pooled"]["race_order"]
        label = STRATEGY_LABEL if verdict == "no_advantage" else f"情境比較：盲測平均差 {score['system']:.1f} 名"
        simple = f"盲測平均差 {score['system']:.2f} 名，猜名次不變差 {score['simple_rule']:.2f} 名（{score['decisions']} 個決策點）"
    return {"question": question, "verdict": verdict, "group": group, "label": label, "simple_label": simple, "note": "".join(notes) or None,
            "system": score["system"], "simple_rule": score["simple_rule"], "cases": score["cases"], "report": "reports/blind/BLIND_TEST.md", **extra}


def confidence(low: int, high: int, *, assumed_pit_loss: bool = False) -> dict | None:
    """How sure is a rejoin answer? The width of its own range, with how often answers that wide were right in 2025-2026.

    None on a circuit without its own pit loss: a narrow range was not a good sign there.
    """
    data = _read(REPORT.with_name(SEASONS))
    if data is None or assumed_pit_loss:
        return None
    covers = high - low + 1
    level = "高" if covers == 1 else "中" if covers <= 3 else "低"
    seen = data["sureness"]["2025_2026"][level]
    return {"level": level, **{k: seen[k] for k in ("stops", "exact", "within_one")},
            "text": f"把握{level}：測試時像這樣的 {seen['stops']} 次，{seen['exact']:.0%} 完全猜中，{seen['within_one']:.0%} 差 1 名以內"}


def observed_frequency(probability: float | None, season: int) -> dict | None:
    """In the blind test, how often did a car really stop when the system gave a probability like this?"""
    data = report()
    if data is None or probability is None:
        return None
    group, scores = _group(data, int(season))
    found = next((b for b in scores["rival_pit"]["calibration"] if b["low"] <= probability < b["high"] or (b["high"] == 1.0 and probability >= b["low"])), None)
    return None if found is None or found["cases"] < 50 else {**found, "group": group, "text": f"系統說 {found['low']:.0%}–{found['high']:.0%} 時，實際 {found['happened']:.0%} 有進站"}


def scorecard() -> dict | None:
    """The blind test in display form for the data page and the assistant."""
    data = report()
    if data is None:
        return None
    plan = json.loads((REPORT.parents[2] / "configs" / "blind_protocol.json").read_text(encoding="utf-8"))
    last = unseen(data)
    rows = []
    for question, info in plan["questions"].items():
        cell = lambda s: None if not s or not s[question].get("cases") else {k: s[question][k] for k in ("system", "simple_rule", "cases")}
        rows.append({"question": question, "title": info["title"], "score": info["score"], "simple_rule": info["simple_rule"], "verdict": data["verdicts"][question],
                     "pooled": cell(data["pooled"]), "difference_95": data["pooled"][question]["difference_95"],
                     "season_2025": cell(data["by_season"].get("2025")), "season_2026": cell(data["by_season"].get("2026")), "holdout": cell(last and last["scores"])})
    return {"rows": rows, "model_version": data["model_version"], "created_at_utc": data["created_at_utc"], "notes": data["notes"],
            "holdout_races": last["races"] if last else [], "holdout_scored_at_utc": last and last["scored_at_utc"]}
