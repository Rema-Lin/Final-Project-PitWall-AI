"""Programme codes and English terms, and simplified characters, swapped for plain traditional Chinese before an answer is checked and shown.

Only words change. Numbers stay as they are, so what is checked is exactly what the reader sees.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from data_pipeline.names import TYRES

_CHARS = json.loads((Path(__file__).resolve().parents[1] / "configs" / "simplified_chars.json").read_text(encoding="utf-8"))
TRADITIONAL = str.maketrans(_CHARS["simplified"], _CHARS["traditional"])  # the model sometimes slips into simplified characters
_IS = r"\s*(?:目前|仍|仍然|顯示|標示)?\s*(?:為|是|=|＝|:|：)?\s*「?\s*"
_UNSURE = r"(?:insufficient_evidence|uncertain)\s*」?"
_WORD = r"(?<![A-Za-z_]){}(?![A-Za-z_])"
_CODE = r"[a-z]+(?:_[a-z0-9]+)+"
NAMES = {  # evidence fields and values
    "ranking_status": "排序", "insufficient_evidence": "證據不足", "uncertain": "不確定", "field_complete": "全場車輛是否都算進去",
    "historical_improvement_verified": "是否驗證過比當年好", "hindsight_review": "賽後檢討", "decision_time": "當時的資料", "model_best": "對手照自己最快的換法",
    "minimum_sensitivity_margin_s": "換個假設後的最小差距", "base_second_best_gap_s": "和次快方案的差距", "best_plan_vs_second_plan_s": "和次快方案的差距",
    "remaining_time_s": "剩餘時間", "mean_remaining_time_s": "平均剩餘時間", "race_time_from_cutoff_s": "剩餘時間", "mean_race_time_from_cutoff_s": "平均剩餘時間",
    "pure_model_time_s": "不算其他車的時間", "pit_loss_s": "進站多花的時間", "traffic_loss_s": "卡在車後損失的時間", "mean_traffic_loss_s": "卡在車後平均損失的時間",
    "sc_bunching_s": "安全車讓車距變近的時間", "saving_vs_time_best_s": "比只看單車最快的方案省下的時間", "delta_vs_time_best_s": "和只看單車最快的方案的差距",
    "probability_best_faster_than_second": "比次快方案快的模擬比例", "probability_fastest_among_candidates": "在候選方案中最快的模擬比例",
    "stable_with_more_samples": "加大樣本後是否穩定", "random_events": "隨機事件", "strategy_mode": "試算方式", "experimental": "實驗性試算", "validated_dry": "乾地試算",
    "experimental_assumptions": "實驗假設", "tyre_age": "胎齡", "recent_pace_s": "近期每圈秒數", "lap_time_s": "圈速", "current_flag": "賽道狀況",
    "completed_pit_stops": "進站次數", "used_compounds": "用過的胎", "remaining_laps": "剩餘圈數", "total_laps": "總圈數", "excluded_car_count": "沒算進去的車數",
    "predicted_laps": "預測圈速", "gap_ahead_s": "和前車的差距", "session_id": "比賽", "as_of_lap": "已跑完的圈數", "traffic_probability": "卡在車後的機會",
    "rival_stops": "對手進站", "degradation": "變慢的程度", "race-time": "完賽時間",
}
RULES = [(re.compile(pattern, re.I), new) for pattern, new in [
    (r"恢複", "恢復"), (r"准(?=[確備則])|(?<=[標水])准", "準"), (r"干(?=[地胎淨])", "乾"), (r"標志", "標誌"), (r"(?<=[這哪])里", "裡"), (r"(?<=[計規])划", "劃"),  # the right character depends on the word
    (r"stop outside remaining race(?: or|;) replacement tyres must complete at least one lap", "換胎要在剩下的圈數之內，新胎至少要跑一圈"),
    # A bracket that only repeats, as a code, what the sentence already says.
    (rf"\s*[（(]\s*(?:ranking_status{_IS})?{_UNSURE}\s*[）)]", ""),
    (rf"\s*[（(]\s*(?:field_complete|historical_improvement_verified){_IS}false\s*」?\s*[）)]", ""),
    (rf"(?:模型|方案)?(?:的)?(?:ranking_status|排序狀態|排序){_IS}{_UNSURE}", "排序不確定"),
    (rf"ranking_status{_IS}clear\s*」?", "排序明確"),
    (rf"field_complete{_IS}false\s*」?", "有些車的資料不全"), (rf"field_complete{_IS}true\s*」?", "全場車輛都算進去了"),
    (rf"historical_improvement_verified{_IS}false\s*」?", "還沒驗證是否比當年好"),
    *[(_WORD.format(re.escape(code)), chinese) for code, chinese in sorted(NAMES.items(), key=lambda item: -len(item[0]))],
    (rf"\s*[（(]\s*{_CODE}\s*[）)]", ""),
    *[(rf"(?<![A-Za-z_]){code}(?![A-Za-z_])\s*(?:輪胎|胎)?", chinese) for code, chinese in TYRES.items()],
    (r"單一\s*stint", "第一段"), (r"stint\s*(紀錄|歷程)", r"換胎\1"),
    (r"段\s*[（(]\s*stint\s*[）)]|段\s*stint|個\s*stint", "段"), (r"(?<![A-Za-z])stint\s*(\d+)", r"第 \1 段"), (r"(第\s*\d+\s*)stint", r"\1段"), (r"(?<![A-Za-z])stint(?![A-Za-z])", "段"),
    (r"(?<![A-Za-z])lap\s*(\d+)", r"第 \1 圈"), (_WORD.format("undercut"), "先進站"),
    (r"(排序不確定)(?:\s*[，、,；;]\s*排序不確定)+", r"\1"),
    (r"(?<=[\u4e00-\u9fff，。、；：]) +(?=[\u4e00-\u9fff，。、；：（])", ""),
]]


def plain_words(text):
    """The same text without codes; anything that is not text is returned untouched."""
    if not isinstance(text, str):
        return text
    text = text.translate(TRADITIONAL)
    for pattern, new in RULES:
        text = pattern.sub(new, text)
    return text
