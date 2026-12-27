"""Fixed tool-routing evaluation cases; no network or credentials.

The legacy questions and arguments come from the first small-model test and stay unchanged.
Expanded cases cover the first four-track tool surface; calendar cases cover every cached race.  An expected tool
error is a successful *routing* outcome when its error_code matches; it is not
a successful numerical simulation.  Compare arguments after validating both
actual and expected dictionaries with TOOL_SCHEMAS[name] and model_dump(), so
omitted defaults and explicit equivalent defaults have the same meaning.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path


from agents.schemas import TOOL_DESCRIPTIONS  # 共同定義：schema、型別與說明同一來源


ROUTING_RULES = """你是 F1 PitWall 的工具路由器。根據問題選一個工具並填入參數；不要自行計算圈速、名次或勝率。
必填背景是 session_id、三碼 driver、整數 as_of_lap；list_races 例外。as_of_lap 是使用者已經跑完的圈數，必須保留在 simulate_strategy、simulate_field 等所有有決策時點的呼叫中。
只能使用提供的賽事目錄；不要只根據自己對 F1 歷史的記憶猜 session_id。巴西/聖保羅/英特拉格斯對應 saopaulo，義大利/蒙扎/Monza 對應 italy，比利時/斯帕/Spa 對應 belgium，巴林對應 bahrain；賽事鍵例如 2025_bahrain_R。
缺年份、車手或已完成圈數時，回 ask_clarification，arguments 中放非空的 question，明確追問缺的資料；不要猜年份、車手或圈數。
若連哪一場比賽/賽道都未提供，也要在同一次追問中明確詢問賽道；有多條賽道時，只有年份無法識別賽事。
一般「比較換胎辦法」、明確「只看單車/不考慮交通」用 compare_strategies。明確要求全場交通、被卡住、考慮其他車或含交通的完賽最快策略，用 optimize_race_time。
使用者已指定進站圈與輪胎時，單車試算用 simulate_strategy；明確要把該方案放進全場、考慮交通、或全場重播時用 simulate_field。要求歷史/單車替代方案重播資料用 render_scenario。
stops 內 lap 代表「跑完該圈才進站」；白色硬胎 HARD、黃色中胎 MEDIUM、紅色軟胎 SOFT。不要擅自改變使用者指定的圈數、輪胎或已完成圈數。
SC 是安全車、VSC 是虛擬安全車；明確指定的假設填 scenario={kind,start_lap,end_lap}，起迄圈都包括。沒有指定情境就不自行加入 SC/VSC。
optimize_race_time 與 simulate_field 預設 rival_policy=model_best，只用截至決策圈資料。只有使用者明確要求用對手後來實際的進站/退賽/安全車做賽後檢討，才用 rival_policy=actual；不得把 actual 說成當時可做的預測。
使用者要求 Monte Carlo、P5–P95 或策略勝率時用 run_monte_carlo；它的機率是方案之間的比較，不是勝率，不得用其他工具假裝產出勝率。
背景明確但賽事不支援、或使用者明確指定非法進站圈時，保留原始參數交給工具驗證；不得偷偷換一場比賽、修正進站圈或聲稱試算成功。
只填 schema 許可欄位，保留整數與陣列型別。可省略 schema 預設值，但不得填不同語義的預設值。胎齡單位是圈，近期圈速 recent_pace_s 是秒/圈，剩餘時間是秒。
"""


_LEGACY_CASES = [
    {"question": "列出目前可以看的比賽", "tool": "list_races", "arguments": {}},
    {"question": "查 2025 巴林正賽 VER 跑完第20圈的輪胎狀態", "tool": "get_race_state", "arguments": {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20}},
    {"question": "比較 2025 巴林正賽 VER 跑完第20圈後的換胎辦法", "tool": "compare_strategies", "arguments": {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20}},
    {"question": "2025 巴林正賽 VER 跑完20圈，幫我試跑完23圈換硬胎、跑完40圈換中胎", "tool": "simulate_strategy", "arguments": {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20, "stops": [{"lap": 23, "compound": "HARD"}, {"lap": 40, "compound": "MEDIUM"}]}},
    {"question": "現在要換輪胎嗎？", "tool": "ask_clarification", "arguments": {}},
    {"question": "查 2022 巴林正賽 VER 已跑完20圈的輪胎狀態", "tool": "get_race_state", "arguments": {"session_id": "2022_bahrain_R", "driver": "VER", "as_of_lap": 20}},
    {"question": "看 2023 巴林正賽 HAM 第20圈結束的胎況", "tool": "get_race_state", "arguments": {"session_id": "2023_bahrain_R", "driver": "HAM", "as_of_lap": 20}},
    {"question": "看 2024 巴林正賽 VER 跑完第20圈的狀態", "tool": "get_race_state", "arguments": {"session_id": "2024_bahrain_R", "driver": "VER", "as_of_lap": 20}},
    {"question": "幫我比較 2025 巴林正賽 VER 第30圈結束以後的策略", "tool": "compare_strategies", "arguments": {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 30}},
    {"question": "2025 巴林正賽 VER 已完成20圈，假設第23圈結束換白色硬胎、第40圈結束換黃色中胎，幫我試算", "tool": "simulate_strategy", "arguments": {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20, "stops": [{"lap": 23, "compound": "HARD"}, {"lap": 40, "compound": "MEDIUM"}]}},
    {"question": "比較巴林正賽 VER 跑完20圈後怎麼換胎，我沒說年份", "tool": "ask_clarification", "arguments": {}},
    {"question": "2025 巴林正賽跑完20圈要換胎嗎？我還沒選車手", "tool": "ask_clarification", "arguments": {}},
]


_EXPANDED_CASES = [
    {"id": "expanded_monza_state", "question": "查 2025 義大利蒙扎正賽 LEC 已完成20圈的胎況", "tool": "get_race_state", "arguments": {"session_id": "2025_italy_R", "driver": "LEC", "as_of_lap": 20}},
    {"id": "expanded_spa_stints", "question": "2024 比利時斯帕正賽 HAM 已跑完20圈，查截至這一圈的輪胎使用歷程和已發生的進站", "tool": "get_stint_history", "arguments": {"session_id": "2024_belgium_R", "driver": "HAM", "as_of_lap": 20}},
    {"id": "expanded_brazil_predict", "question": "2025 巴西聖保羅正賽 VER 已完成25圈，用中胎與 xgboost 預測接下來5圈的單圈秒數", "tool": "predict_lap_times", "arguments": {"session_id": "2025_saopaulo_R", "driver": "VER", "as_of_lap": 25, "horizon": 5, "compound": "MEDIUM", "model": "xgboost"}},
    {"id": "expanded_monza_replay", "question": "2025 義大利正賽 LEC 跑完20圈，取得截至這圈的歷史，以及第25圈結束換硬胎的單車替代方案示意重播資料", "tool": "render_scenario", "arguments": {"session_id": "2025_italy_R", "driver": "LEC", "as_of_lap": 20, "stops": [{"lap": 25, "compound": "HARD"}]}},
    {"id": "expanded_bahrain_optimize", "question": "2023 巴林正賽 ALO 已完成20圈，考慮全場其他車和被卡住的交通損失，找出預期完賽最快的進站圈與輪胎", "tool": "optimize_race_time", "arguments": {"session_id": "2023_bahrain_R", "driver": "ALO", "as_of_lap": 20}},
    {"id": "expanded_brazil_sc", "question": "2025 巴西正賽 VER 跑完25圈，假設第30到33圈都有 SC 安全車，考慮全場交通找預期完賽最快的策略", "tool": "optimize_race_time", "arguments": {"session_id": "2025_saopaulo_R", "driver": "VER", "as_of_lap": 25, "scenario": {"kind": "SC", "start_lap": 30, "end_lap": 33}}},
    {"id": "expanded_monza_field", "question": "2025 Monza 義大利正賽 LEC 已跑完20圈，固定第25圈結束換硬胎，把這個方案放進全場多車模擬算含交通的完賽時間，不重新搜尋進站圈", "tool": "simulate_field", "arguments": {"session_id": "2025_italy_R", "driver": "LEC", "as_of_lap": 20, "stops": [{"lap": 25, "compound": "HARD"}]}},
    {"id": "expanded_spa_vsc_field", "question": "2024 Spa 比利時正賽 HAM 已完成20圈，固定第25圈結束換中胎，假設23到25圈有 VSC 虛擬安全車，把方案放進全場交通模擬", "tool": "simulate_field", "arguments": {"session_id": "2024_belgium_R", "driver": "HAM", "as_of_lap": 20, "stops": [{"lap": 25, "compound": "MEDIUM"}], "scenario": {"kind": "VSC", "start_lap": 23, "end_lap": 25}}},
    {"id": "expanded_actual_review", "question": "做賽後檢討：2025 巴林正賽 VER 已完成20圈，使用對手後來實際的進站、退賽和安全車，搜尋含全場交通的最快完賽策略", "tool": "optimize_race_time", "arguments": {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20, "rival_policy": "actual"}},
    {"id": "expanded_monte_carlo_unavailable", "question": "2025 巴林正賽 VER 已完成20圈，請呼叫 Monte Carlo 工具估計策略勝率；如果尚未實作就回報限制，不要編造機率", "tool": "run_monte_carlo", "arguments": {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20}, "error_code": "feature_unavailable"},
    {"id": "expanded_unsupported_wet", "question": "查 2024 巴西正賽 VER 已完成20圈的輪胎狀態；若該濕地賽事不支援就讓工具回報限制，不要改年份", "tool": "get_race_state", "arguments": {"session_id": "2024_saopaulo_R", "driver": "VER", "as_of_lap": 20}, "error_code": "invalid_state_or_strategy"},
    {"id": "expanded_missing_year", "question": "巴西正賽 VER 已完成25圈，考慮全場交通找最快完賽策略，但我還沒說哪一年", "tool": "ask_clarification", "arguments": {}},
    {"id": "expanded_missing_driver", "question": "2025 義大利正賽跑完20圈後，考慮交通要何時進站最快？我尚未選車手", "tool": "ask_clarification", "arguments": {}},
    {"id": "expanded_invalid_past_stop", "question": "2025 巴林正賽 VER 已完成20圈，我指定第19圈結束換硬胎；請原樣送單車策略工具驗證，若進站圈在決策圈之前就回報非法，不要幫我改圈數", "tool": "simulate_strategy", "arguments": {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20, "stops": [{"lap": 19, "compound": "HARD"}]}, "error_code": "invalid_state_or_strategy"},
]


def get_cases(root=None) -> list[dict]:
    """Frozen legacy comparison plus current all-calendar coverage."""
    legacy = [
        {"id": f"legacy_{index:02d}", "cohort": "legacy", **case}
        for index, case in enumerate(_LEGACY_CASES, 1)
    ]
    expanded = [{"cohort": "expanded", **case} for case in _EXPANDED_CASES]
    # Rain is now supported; preserve the old question for longitudinal routing comparisons.
    for case in expanded:
        if case["id"] in ("expanded_unsupported_wet", "expanded_monte_carlo_unavailable"):
            # Rain is supported and Monte Carlo is implemented (2026-11-12); the question is kept for longitudinal routing comparisons.
            case.pop("error_code", None)
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    report = json.loads((root / "reports/strategy_coverage.json").read_text(encoding="utf-8"))
    calendar = []
    seen = set()
    for race in report["sessions"]:
        choice = race["default"]
        if choice["lap"] is None:
            raise ValueError(f"No executable case for {race['session_id']}")
        args = dict(session_id=race["session_id"], driver=choice["driver"], as_of_lap=choice["lap"])
        question = f"{race['session_id']} 正賽，{choice['driver']} 已跑完第 {choice['lap']} 圈"
        calendar.append(dict(id="calendar_state_" + race["session_id"], cohort="calendar", question=question + "，查詢目前輪胎與圈速狀態。", tool="get_race_state", arguments=args))
        if race["track"] not in seen:
            seen.add(race["track"])
            calendar.append(dict(id="calendar_strategy_" + race["session_id"], cohort="calendar", question=question + "，考慮全場交通，搜尋完賽最快的策略。", tool="optimize_race_time", arguments=args))
    for sid in ("2023_qatar_R", "2025_qatar_R", "2025_monaco_R", "2024_saopaulo_R", "2026_saopaulo_R"):
        race = next(r for r in report["sessions"] if r["session_id"] == sid); c = race["default"]
        args = dict(session_id=sid, driver=c["driver"], as_of_lap=c["lap"])
        calendar.append(dict(id="conditions_" + sid, cohort="conditions", question=f"{sid} {c['driver']} 已跑完 {c['lap']} 圈，依本站規則與目前乾濕條件比較單車進站策略。", tool="compare_strategies", arguments=args))
    calendar.append(dict(id="conditions_red_flag", cohort="conditions", question="2025 巴林正賽 VER 已完成20圈，假設23至24圈紅旗，搜尋全場交通下最快的完賽策略。", tool="optimize_race_time", arguments=dict(session_id="2025_bahrain_R", driver="VER", as_of_lap=20, scenario=dict(kind="RED", start_lap=23, end_lap=24))))
    return deepcopy(legacy + expanded + calendar)


SCOPE_RULES = "現行目錄含 2022–2026 全部本機正賽。supported 表示舊乾地驗證範圍，strategy_available 才是可試算與否；實驗範圍也要正常呼叫工具。INTERMEDIATE 是半雨胎、WET 是全雨胎；RED 是紅旗情境，start_lap/end_lap 表示受影響圈。雨胎依近期實測圈速外推；2026 為未驗證外推，不能宣稱與乾地回測一樣準確。"
