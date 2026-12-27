"""Separate historical validation coverage from conditional strategy availability."""
import json
from functools import lru_cache
from pathlib import Path

from data_pipeline.tracks import track_key

BACKTEST = Path(__file__).resolve().parents[1] / "reports" / "experimental_backtest.json"
GROUP_NAMES = {"wet": "雨戰", "red_flag": "紅旗比賽", "special_rule": "特殊輪胎規定比賽", "season_2026": "2026 比賽"}

EVENT_RULES = {
    "2023_qatar_R": {"max_tyre_age": 18, "source": "https://api.fia.com/news/fia-statement-treatment-tyres-2023-fia-formula-1-qatar-grand-prix-update"},
    "2025_qatar_R": {"max_tyre_age": 25, "source": "https://press.pirelli.com/a-maximum-of-25-laps-per-tyre-set-in-qatar/"},
    "2026_qatar_R": {"max_tyre_age": 27, "source": "https://www.formula1.com/en/latest/article/explained-why-theres-a-27-lap-limit-on-tyres-for-the-qatar-grand-prix.4oeu38BqJh1h7llxUeILBe"},
    "2025_monaco_R": {"minimum_sets": 3, "source": "https://www.fia.com/system/files/documents/fia_2025_formula_1_sporting_regulations_-_issue_4_-_2025-02-26.pdf"},
}


def event_rule(state):
    sid = state.get("session_id") or f"{state['season']}_{track_key(state['race'])}_R"
    return EVENT_RULES.get(sid, {})


def _rule_text(rule):
    parts = []
    if rule.get("max_tyre_age"):
        parts.append(f"每組輪胎最多 {rule['max_tyre_age']} 圈")
    if rule.get("minimum_sets"):
        parts.append(f"至少用 {rule['minimum_sets']} 組輪胎（{rule['minimum_sets'] - 1} 次進站）")
    return "、".join(parts)


def experimental_groups(meta):
    """Why a race is only experimental; a race can be in several groups."""
    reasons = {str(r).split(":")[0] for r in meta.get("unsupported_reasons", [])}
    groups = []
    if "wet_tyres_used" in reasons:
        groups.append("wet")
    if "red_flag" in reasons:
        groups.append("red_flag")
    if any(r.startswith("special_rule") for r in reasons) or meta.get("session_id") in EVENT_RULES:
        groups.append("special_rule")
    if int(meta["season"]) >= 2026:
        groups.append("season_2026")
    return groups


@lru_cache(maxsize=4)
def _backtest_groups(stamp):
    try:
        return json.loads(BACKTEST.read_text(encoding="utf-8"))["by_group"]
    except (OSError, ValueError, KeyError):
        return {}


def backtest_note(groups):
    """Measured hindsight accuracy of this kind of race (scripts/experimental_backtest.py), if run."""
    try:
        data = _backtest_groups(BACKTEST.stat().st_mtime)
    except OSError:
        return ""
    parts = []
    for name in groups:
        group = data.get(name) or {}
        simulated, frozen = group.get("simulated") or {}, group.get("frozen_order") or {}
        if simulated.get("mae_positions") is None:
            continue
        text = (f"{GROUP_NAMES[name]} {group.get('races')} 場：完賽名次平均差 {simulated['mae_positions']:.1f} 名"
                f"（直接凍結名次是 {frozen.get('mae_positions', float('nan')):.1f} 名）")
        if simulated.get("mae_race_time_s") is not None:
            text += f"、完賽時間平均差 {simulated['mae_race_time_s']:.0f} 秒"
        parts.append(text)
    return "賽後回測（各車照當年實際策略重跑）：" + "；".join(parts) + "。" if parts else ""


def scope(meta):
    experimental = not meta.get("supported", False)
    if not experimental:
        return {"strategy_available": True, "strategy_mode": "validated_dry", "strategy_note": "乾地策略試算；未來天氣維持決策圈假設。"}
    # Say only what applies to this race: rain, a real red flag, its one-off tyre rule, 2026 cars.
    reasons = {str(r).split(":")[0] for r in meta.get("unsupported_reasons", [])}
    note = ["實驗試算：只使用決策圈以前的資料，假設之後天氣維持當下狀況。"]
    if "wet_tyres_used" in reasons:
        note.append("雨胎使用近期實測圈速外推，不是乾地模型的驗證結果。")
    if "red_flag" in reasons:
        note.append("這場實際出現過紅旗：即時決策要在「賽道狀況」指定紅旗情境，否則照綠旗計算；賽後檢討會用當年實際的紅旗。")
    rule = EVENT_RULES.get(meta.get("session_id"), {})
    if rule:
        note.append(f"依這場的特殊輪胎規定試算：{_rule_text(rule)}。")
    if int(meta["season"]) >= 2026:
        note.append("2026 車款未經模型驗證；缺少賽道資料時使用跨賽道胎齡與 23 秒進站假設。")
    note.append(backtest_note(experimental_groups(meta)))
    return {"strategy_available": True, "strategy_mode": "experimental", "strategy_note": "".join(note)}
