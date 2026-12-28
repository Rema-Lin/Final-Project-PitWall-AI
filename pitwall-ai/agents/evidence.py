"""Evidence normalisation, programme validation and the verified-data fallback answer.

A tool result is reduced to a small view: facts (original values and types),
units and timing semantics. The language model only ever sees these views, and
a published answer may only cite them. Nothing here infers or computes a new
race number.
"""
from __future__ import annotations

import math
import json
import re
from typing import Any

TYRE_ZH = {"SOFT": "軟胎", "MEDIUM": "中性胎", "HARD": "硬胎", "INTERMEDIATE": "半雨胎", "WET": "全雨胎"}
# "領先第二名 0.75 秒" reads as a gap between cars; no tool returns the gap to the car in second place.
SECOND_CAR = r"(?:領先|落後|超前).{0,8}?第\s*[二2]\s*名(?!\s*的?\s*(?:方案|策略))"
HINDSIGHT_WORDS = ("賽後", "事後", "檢討", "回顧", "實際", "hindsight")


def _pick(source: dict, keys) -> dict:
    return {k: source[k] for k in keys if k in source and source[k] is not None}


RIVAL_STATUS = {"in_pit": "這一圈正在進站", "too_late": "剩餘圈數太少，不預測", "unknown_tyre": "缺少輪胎資料", "not_asked": "這一圈不適用"}


def _outlook_view(data: dict, facts: dict, units: dict, semantics: dict) -> None:
    """The three short-term answers. Refusals carry a reason and no number."""
    rejoin, stops, undercut = data["rejoin"], data["rival_stops"], data["undercut"]
    why = lambda part: str(part.get("reason_text") or "這一圈不適用").rstrip("。").replace("：這三題只適用乾地", "，路面乾的時候才能預測").replace("不估", "無法預測")
    if rejoin["available"]:
        facts["rejoin"] = _pick(rejoin, ["position_now", "position", "low", "high", "places_lost", "pit_lap", "traffic_probability"])
        # Named apart from the cars around us now: a reviewer once took them for the same car.
        facts["rejoin"].update({f"after_stop_{k}": rejoin[k] for k in ("car_ahead", "gap_ahead_s", "car_behind", "gap_behind_s") if rejoin.get(k) is not None})
        sure = rejoin.get("confidence")
        facts["confidence"] = _pick(sure, ["level", "stops", "exact", "within_one"]) if sure else "這條賽道沒有進站資料，不評把握"
    else:
        facts["rejoin"] = why(rejoin)
    if stops["available"]:
        facts["rival_stops"] = {side: ({"driver": car["driver"], "probability": car["probability"]} if car["status"] == "ok" else
                                       {"driver": car["driver"], "status": RIVAL_STATUS.get(car["status"], "不適用")}) if car else "沒有車"
                                for side, car in (("front_car_now", stops["ahead"]), ("rear_car_now", stops["behind"]))}
        facts["rival_stops"]["within_laps"] = stops["horizon_laps"]
    else:
        facts["rival_stops"] = why(stops)
    attack = undercut["attack"]
    if attack:
        facts["undercut"] = {"front_car_now": attack["driver"], "gap_now_s": attack["gap_s"]}
        average = data.get("reliability", {}).get("undercut", {}).get("success_rate")
        if average is not None:
            facts["undercut"]["average_success_rate"] = average
    else:
        facts["undercut"] = why(undercut) if undercut.get("reason_text") else "前車離太遠或條件不符"
    units.update({"rejoin": "position_and_s", "confidence": "fraction_0_1", "rival_stops": "fraction_0_1", "undercut": "s_and_fraction_0_1"})
    semantics.update({
        "rejoin": "跑完 pit_lap 那一圈就進站，出站圈跑完時的預測名次 position；low–high 是可能範圍；traffic_probability 是出站後卡在別台車後面的機會；after_stop 開頭的是出站後前後的車，不是現在的前後車。這是預測，不是真實結果，也不是完賽名次",
        "confidence": "把握高低，看可能範圍有多窄；exact 是測試時這種情況完全猜中的比例，within_one 是差 1 名以內的比例",
        "rival_stops": "front_car_now 是現在賽道上的前車、rear_car_now 是後車；probability 是接下來 within_laps 圈內會進站的機會",
        "undercut": "先進站超過現在的前車 front_car_now：gap_now_s 是我方落後它幾秒；average_success_rate 是 2025–2026 年所有這樣做的平均成功率，不分車距，不是這一次的機率"})


def normalize(output: dict) -> dict:
    """Small evidence view with explicit unit and time-point semantics."""
    data = output.get("data") if isinstance(output.get("data"), dict) else {}
    view = {"trace_id": output.get("trace_id"), "tool": output.get("tool"), "ok": bool(output.get("ok")),
            "session_id": data.get("session_id"), "driver": data.get("driver"),
            "as_of_lap": output.get("data_cutoff_lap"), "facts": {}, "units": {}, "semantics": {}}
    if not view["ok"]:
        error = output.get("error") or {}
        view["facts"] = {"error_code": error.get("code", "unknown_error"), "error_message": str(error.get("message", ""))[:300]}
        view["semantics"] = {"error_code": "工具拒絕或失敗；沒有產生任何策略數字"}
        return view
    tool = view["tool"]
    facts, units, semantics = view["facts"], view["units"], view["semantics"]
    if tool == "list_races":
        races = data.get("races", [])
        facts["race_count"] = len(races)
        facts["strategy_available_count"] = sum(bool(r.get("strategy_available")) for r in races)
        facts["seasons"] = sorted({r.get("season") for r in races if r.get("season") is not None})
        view["catalog"] = [{"session_id": r.get("session_id"), "strategy_available": bool(r.get("strategy_available")),
                            "strategy_mode": r.get("strategy_mode")} for r in races]
        semantics["strategy_available_count"] = "可試算場次數；supported 才是已驗證乾地範圍"
    elif tool == "get_race_state":
        facts.update(_pick(data, ["compound", "tyre_age", "recent_pace_s", "position", "completed_pit_stops",
                                  "used_compounds", "remaining_laps", "total_laps", "lap_time_s", "strategy_mode"]))
        flag = data.get("current_flag") or {}
        if flag.get("kind"):
            facts["current_flag"] = flag["kind"]
            facts["current_flag_verified"] = bool(flag.get("verified"))
        units.update({"tyre_age": "lap", "recent_pace_s": "s/lap", "lap_time_s": "s", "remaining_laps": "lap",
                      "total_laps": "lap", "position": "position_at_cutoff", "completed_pit_stops": "count"})
        semantics.update({"tyre_age": "這套輪胎已使用的圈數，不是年份", "recent_pace_s": "截至決策圈的近期每圈秒數，不是時速",
                          "position": "決策圈當下的觀測名次，不是完賽名次",
                          "current_flag_verified": "false=由圈級狀態推估，非精確事件時間"})
    elif tool == "get_stint_history":
        stints = [_pick(s, ["stint", "compound", "first_lap", "last_observed_lap", "observed_laps", "pit_in_laps"])
                  for s in data.get("stints", [])]
        facts["stints"] = stints
        facts["stint_count"] = len(stints)
        units.update({"stints": "observed_through_cutoff", "stint_count": "count"})
        semantics["stints"] = "只含決策圈以前已觀測的 stint 與進站，不含之後的進站"
    elif tool == "predict_lap_times":
        rows = data.get("predictions", [])
        facts["predicted_laps"] = [_pick(r, ["lap", "compound", "tyre_age", "lap_time_s"]) for r in rows[:10]]
        facts["horizon"] = len(rows)
        units.update({"predicted_laps": "s per lap", "horizon": "lap"})
        semantics["predicted_laps"] = "模型預測的未來單圈秒數（固定目前天氣），不是實際圈速"
        if rows and rows[0].get("tyre_age") == 1:
            semantics["predicted_laps"] += "；這是假設換上一套全新的胎，不是目前這套胎，回答必須說明"
        elif rows:
            semantics["predicted_laps"] += "；沿用目前這套胎"
    elif tool in ("compare_strategies", "simulate_strategy", "render_scenario"):
        if tool == "compare_strategies":
            plans = data.get("top_strategies") or []
            plan = plans[0] if plans else {}
            facts["ranking_status"] = data.get("ranking_status", "insufficient_evidence")
            facts["candidate_count"] = data.get("candidate_count")
            if data.get("second_place_gap_s") is not None:
                facts["best_plan_vs_second_plan_s"] = data["second_place_gap_s"]  # two plans of one car, not two cars
            if len(plans) > 1:
                facts["alternatives"] = [_pick(p, ["plan_id", "stops", "remaining_time_s", "delta_s"]) for p in plans[1:3]]
        elif tool == "render_scenario":
            plan = data.get("simulation") or {}
            facts["observed_laps"] = len(data.get("historical", []))
        else:
            plan = data
        if plan.get("plan_id"):
            view["plan_id"] = plan["plan_id"]
        facts.update(_pick(plan, ["stops", "remaining_time_s", "pit_loss_s"]))
        facts["historical_improvement_verified"] = False
        if data.get("scenario"):
            facts["scenario"] = data["scenario"]
        units.update({"stops": "end_of_completed_lap", "remaining_time_s": "s", "pit_loss_s": "s",
                      "best_plan_vs_second_plan_s": "s", "alternatives": "s", "candidate_count": "count", "observed_laps": "lap"})
        semantics.update({"remaining_time_s": "從決策圈到完賽的單車模擬剩餘時間，不含交通，非整場真值",
                          "stops": "lap 是跑完該圈才進站；下一圈新胎胎齡為 1",
                          "best_plan_vs_second_plan_s": "同一台車的最快方案比次快方案少用幾秒，不是與第二名車手的車距",
                          "ranking_status": "insufficient_evidence=差距小於模型誤差，不足以明確排序",
                          "historical_improvement_verified": "false=尚未驗證真的優於當年，不是驗證失敗"})
    elif tool == "short_term_outlook":
        _outlook_view(data, facts, units, semantics)
    elif tool in ("run_monte_carlo", "run_field_monte_carlo"):
        field_mc = tool == "run_field_monte_carlo"
        candidates = data.get("candidates") or []
        best = candidates[0] if candidates else {}
        if data.get("best_plan_id"):
            view["plan_id"] = data["best_plan_id"]
        facts.update(_pick(best, ["stops", "mean_remaining_time_s", "p5_remaining_time_s", "p95_remaining_time_s",
                                  "deterministic_remaining_time_s", "probability_fastest_among_candidates",
                                  "mean_race_time_from_cutoff_s", "p5_race_time_from_cutoff_s", "p95_race_time_from_cutoff_s",
                                  "mean_traffic_loss_s"]))
        facts.update(_pick(data, ["probability_best_faster_than_second", "ranking_status", "samples", "best_matches_deterministic"]))
        facts["stable_with_more_samples"] = bool((data.get("stability") or {}).get("stable"))
        if len(candidates) > 1:
            facts["alternatives"] = [_pick(c, ["plan_id", "stops", "mean_remaining_time_s", "mean_delta_vs_best_s",
                                               "probability_best_plan_faster_than_this"]) for c in candidates[1:4]]
        if data.get("scenario"):
            facts["scenario"] = data["scenario"]
        facts["historical_improvement_verified"] = False
        units.update({"stops": "end_of_completed_lap", "mean_remaining_time_s": "s", "p5_remaining_time_s": "s",
                      "p95_remaining_time_s": "s", "deterministic_remaining_time_s": "s", "alternatives": "s_and_fraction",
                      "probability_fastest_among_candidates": "fraction_0_1", "probability_best_faster_than_second": "fraction_0_1",
                      "samples": "count"})
        semantics.update({"probability_best_faster_than_second": "抽樣中最佳方案比第二名快的比例；只反映圈速模型誤差與進站損失變動，不是勝率或名次機率",
                          "probability_fastest_among_candidates": "在所列候選方案中最快的抽樣比例，不是贏得比賽的機率",
                          "p5_remaining_time_s": "單車剩餘時間的模擬第 5 百分位，不含安全車、事故、天氣與交通",
                          "p95_remaining_time_s": "單車剩餘時間的模擬第 95 百分位，不含安全車、事故、天氣與交通",
                          "ranking_status": "uncertain=最佳比第二名快的模擬機率未達 90% 或加大樣本後排序有變",
                          "stable_with_more_samples": "以 4,000 次獨立抽樣複驗，排序與差值是否不變",
                          "historical_improvement_verified": "false=尚未驗證真的優於當年，不是驗證失敗"})
        if field_mc:
            facts["mode"] = "decision_time"
            facts["random_events"] = bool(data.get("random_events", True))
            units.update({k: "s" for k in ("mean_race_time_from_cutoff_s", "p5_race_time_from_cutoff_s",
                                           "p95_race_time_from_cutoff_s", "mean_traffic_loss_s")})
            semantics.update({
                "probability_best_faster_than_second": "含全場交通的我方候選方案比較機率，不是勝率、名次或積分機率",
                "mean_race_time_from_cutoff_s": "含交通的模擬剩餘完賽時間，非歷史真值",
                "p5_race_time_from_cutoff_s": "含交通的模擬剩餘時間第 5 百分位",
                "p95_race_time_from_cutoff_s": "含交通的模擬剩餘時間第 95 百分位",
                "stable_with_more_samples": "以同樣樣本數的獨立抽樣合併複驗，排序與差值是否穩定",
                "random_events": "可抽樣安全車、VSC 及對手退賽；不抽紅旗、天氣或對手策略博弈"})
    elif tool in ("optimize_race_time", "simulate_field"):
        plan = data.get("recommended") if tool == "optimize_race_time" else data.get("selected")
        plan = plan or {}
        if plan.get("plan_id"):
            view["plan_id"] = plan["plan_id"]
        facts.update(_pick(plan, ["stops", "race_time_from_cutoff_s", "pure_model_time_s", "pit_loss_s", "traffic_loss_s",
                                  "sc_bunching_s", "position", "gap_ahead_s", "saving_vs_time_best_s", "delta_vs_time_best_s"]))
        facts["mode"] = data.get("mode")
        facts["field_complete"] = bool(data.get("field_complete"))
        facts["excluded_car_count"] = len(data.get("excluded_cars") or [])
        facts["historical_improvement_verified"] = False
        if tool == "optimize_race_time":
            facts["ranking_status"] = data.get("ranking_status")
            margins = [x["margin_s"] for x in data.get("sensitivity", []) if isinstance(x.get("margin_s"), (int, float))]
            if margins:
                facts["minimum_sensitivity_margin_s"] = min(margins)
            if plan.get("second_best_gap_s") is not None:
                facts["base_second_best_gap_s"] = plan["second_best_gap_s"]
        if data.get("scenario"):
            facts["scenario"] = data["scenario"]
        units.update({"stops": "end_of_completed_lap", "race_time_from_cutoff_s": "s", "pure_model_time_s": "s",
                      "pit_loss_s": "s", "traffic_loss_s": "s", "sc_bunching_s": "s", "gap_ahead_s": "s", "saving_vs_time_best_s": "s",
                      "delta_vs_time_best_s": "s", "minimum_sensitivity_margin_s": "s", "base_second_best_gap_s": "s",
                      "position": "reference_position", "excluded_car_count": "count"})
        semantics.update({"race_time_from_cutoff_s": "從決策圈到完賽、含交通損失的模擬時間，不是真實結果",
                          "sc_bunching_s": "安全車收攏車距造成的時間差；工具已計算，負數代表模擬時間縮短，不要自行相減",
                          "gap_ahead_s": "模擬完賽時與前車的時間差，不是出站時的車距",
                          "position": "模擬完賽的參考名次，測試時沒有比直接猜「名次不變」準，只能當參考；不是歷史名次或發車位",
                          "base_second_best_gap_s": "最快方案比次快方案少用幾秒；說「比次快方案快幾秒」時只能用這個欄位",
                          "saving_vs_time_best_s": "比「不考慮其他車時最快的方案」少用幾秒，不是和次快方案的差距",
                          "delta_vs_time_best_s": "和「不考慮其他車時最快的方案」差幾秒，不是和次快方案的差距",
                          "minimum_sensitivity_margin_s": "所列敏感度情境中，最快方案比次佳方案少用秒數的最小值，不是車距",
                          "mode": "hindsight_review 使用對手之後的實際資料，只能賽後檢討；decision_time 才是當時可得資訊",
                          "field_complete": "false=部分車輛狀態未知而被排除，名次與交通為條件式比較",
                          "historical_improvement_verified": "false=尚未驗證，不是驗證失敗"})
    if data.get("strategy_mode"):
        facts["strategy_mode"] = data["strategy_mode"]
    if data.get("strategy_mode") == "experimental":
        facts["experimental_assumptions"] = data.get("assumptions") or data.get("warnings") or ["實驗外推，未經乾地模型驗證"]
        semantics["experimental_assumptions"] = "實驗場次必須揭露假設與未驗證限制"
    return view


def model_view(evidence: dict) -> dict:
    """What a model is shown: the evidence view without bulky catalogue rows beyond 40."""
    if "catalog" in evidence and len(evidence["catalog"]) > 40:
        return {**evidence, "catalog": evidence["catalog"][:40], "catalog_truncated": True}
    return evidence


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def typed_equal(actual: Any, expected: Any) -> bool:
    """JSON-equal: 0 and 0.0 are the same number; a string, bool or rounded number is not."""
    if _number(actual) and _number(expected):
        return actual == expected
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(typed_equal(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(typed_equal(a, b) for a, b in zip(actual, expected))
    return actual == expected


def _numbers(value: Any, into: list[float]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)) and math.isfinite(value):
        into.append(float(value))
    elif isinstance(value, dict):
        for item in value.values():
            _numbers(item, into)
    elif isinstance(value, list):
        into.append(float(len(value)))
        for item in value:
            _numbers(item, into)
    elif isinstance(value, str):
        into.extend(float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", value))
        into.extend(float(x) / 100 for x in re.findall(r"(\d+(?:\.\d+)?)\s*[%％]", value))


def affirmative_claim(text: str, pattern: str) -> bool:
    """Check each claim locally, so denying a claim does not mask a later assertion."""
    for clause in re.split(r"[。！？；;\n]|但是|但|然而", text):
        for match in re.finditer(pattern, clause, re.I):
            before = clause[max(0, match.start() - 18):match.start()]
            if not re.search(r"(?:不是|並非|非|不代表|不屬於|無法|不能|不得|不應|未能|不|沒有)[^，,:：]{0,12}$", before):
                return True
    return False


THOUSANDS = re.compile(r"(?<=\d)[,，](?=\d{3}(?!\d))")  # 3,617 is one number
SECOND_PLAN = re.compile(r"次[快佳]|第二(?:快|佳)|第\s*[二2]\s*名的?\s*(?:方案|策略)")


def _near(token: str, known: float) -> bool:
    """The written number is the known one, rounded to the decimals written; the sign is left out."""
    return abs(float(token) - abs(known)) <= 0.5 * 10 ** -len(token.partition(".")[2]) + 1e-9


def wrong_second_gap(text: str, evidence: list[dict]) -> str | None:
    """The whole-field search gives two gaps: to the second-best plan, and to the plan that ignores other cars. They were mixed up."""
    rights = [r for r in (item["facts"].get("base_second_best_gap_s") for item in evidence) if r is not None]
    for facts in (item["facts"] for item in evidence):
        right, other = facts.get("base_second_best_gap_s"), facts.get("saving_vs_time_best_s")
        if right is None or other is None:
            continue
        for clause in re.split(r"[。；;，,\n]", THOUSANDS.sub("", text)):
            if SECOND_PLAN.search(clause):
                for token in re.findall(r"(\d+(?:\.\d+)?)\s*秒", clause):
                    if _near(token, other) and not any(_near(token, r) for r in rights):
                        return (f"{token} 秒不是和次快方案的差距，是和「不考慮其他車時最快的方案」的差距；和次快方案的差距是 base_second_best_gap_s＝{right} 秒，"
                                "請改寫這個數字並引用該欄位，或刪去這句")
    return None


FLAG_ZH = {"SC": "安全車", "VSC": "虛擬安全車", "RED": "紅旗"}
_FLAGS = r"(?:虛擬安全車|安全車|紅旗|Virtual Safety Car|Safety Car|VSC|SC)"
FLAG_STATE = re.compile(rf"(?P<both>(?:不管|無論|不論|有沒有|有無)[^，。；\n]{{0,16}}{_FLAGS})|(?P<without>(?:沒有|沒出現?|沒|不出|無)[^，。；\n]{{0,8}}{_FLAGS}|{_FLAGS}(?:沒有?|不)(?:出現?|出來|發生))"
                        rf"|(?P<with>(?:有|出現?|發生|遇到)[^，。；\n]{{0,6}}{_FLAGS}|{_FLAGS}(?:的|出現?|出來|發生|出動)?(?:情境|情況|期間|時))", re.I)
PLAN_WRITTEN = re.compile(r"第\s*(?P<lap>\d+)\s*圈[^，。；、\n第]{0,8}?換(?:上|成|到|回)?\s*(?:全?新的?)?(?P<tyre>軟胎|中性胎|中胎|硬胎|半雨胎|全雨胎|雨胎)")
_TYRE_CODE = {**{zh: code for code, zh in TYRE_ZH.items()}, "中胎": "MEDIUM"}


def _searches(evidence: list[dict]) -> list[dict]:
    """The simulations that gave a plan, newest first."""
    return [e for e in reversed(evidence) if e.get("ok") and e.get("tool") in SIMULATIONS and e["facts"].get("stops") is not None]


def _plans(search: dict) -> set[tuple]:
    return {(s["lap"], s["compound"]) for p in [search["facts"], *search["facts"].get("alternatives", [])] for s in p["stops"]}


def flag_pairs(evidence: list[dict]) -> list[tuple[dict, dict]]:
    """Searches made with a flag and again without it: the same tool, car and lap. Newest first, one pair for each tool."""
    key = lambda e: tuple(e.get(k) for k in ("tool", "session_id", "driver", "as_of_lap"))
    flagged, clear = {}, {}
    for search in _searches(evidence):
        (flagged if search["facts"].get("scenario") else clear).setdefault(key(search), search)
    return [(search, clear[k]) for k, search in flagged.items() if k in clear]


def swapped_flag_plans(text: str, evidence: list[dict]) -> str | None:
    """With a flag and without it are two results. Each plan and gap written must belong to the case it is written under,
    and both cases must come from the same tool: one car alone and the whole field give different plans."""
    known = set().union(*map(_plans, _searches(evidence)))
    problems = [_swapped(THOUSANDS.sub("", text), pair, known) for pair in flag_pairs(evidence)]
    return None if None in problems or not problems else problems[0]


def _swapped(text: str, pair: tuple[dict, dict], known: set[tuple]) -> str | None:
    plans = [_plans(e) for e in pair]
    gaps = [e["facts"].get("base_second_best_gap_s", e["facts"].get("best_plan_vs_second_plan_s")) for e in pair]
    flag = FLAG_ZH.get(pair[0]["facts"]["scenario"].get("kind"), "安全車")
    names = (f"有{flag}", f"沒有{flag}")
    marks = []
    for m in FLAG_STATE.finditer(text):  # 「比沒有安全車時晚 3 圈」 only holds for its own clause
        beside = re.search(r"[比跟和與]\s*$", text[:m.start()])
        marks.append((m.end(), m.lastgroup, m.end() + len(re.match(r"[^，。；,;\n]*", text[m.end():])[0]) if beside else len(text) + 1))

    def case_at(position):
        return next((name for end, name, limit in reversed(marks) if end <= position < limit), None)

    for match in PLAN_WRITTEN.finditer(text):
        bracket = re.match(r"\s*[（(]([^）)]*)", text[match.end():])  # 「第 27 圈換硬胎（有安全車）」
        named = FLAG_STATE.search(bracket[1]) if bracket else None
        case, stop = named.lastgroup if named else case_at(match.start()), (int(match["lap"]), _TYRE_CODE.get(match["tyre"]))
        inside = [stop in own for own in plans]
        if case and not any(inside):
            if stop in known:
                return f"「{match[0]}」不是 {pair[0]['tool']} 的結果。「{names[0]}」和「{names[1]}」要用同一個工具的結果比較，請改寫並引用同一個工具的兩筆 stops"
            tyres = {TYRE_ZH.get(tyre, tyre) for lap, tyre in plans[0] | plans[1] if lap == stop[0]}
            if tyres:
                return f"「{match[0]}」的輪胎寫錯，第 {stop[0]} 圈換的是{'或'.join(sorted(tyres))}"
        if case == "both" and inside.count(True) == 1:
            return f"「{match[0]}」只是「{names[inside.index(True)]}」時的換法，兩種情況不一樣，請分開寫"
        if case in ("with", "without"):
            own = case == "without"
            if inside[not own] and not inside[own]:
                return f"「{match[0]}」是「{names[not own]}」時的換法，不是「{names[own]}」時的，請改成正確的那一種"
    if None not in gaps:
        for clause in re.finditer(r"[^。；;，,\n]+", text):
            case = case_at(clause.end())
            if case in ("with", "without") and SECOND_PLAN.search(clause[0]):
                own = case == "without"
                for token in re.findall(r"(\d+(?:\.\d+)?)\s*秒", clause[0]):
                    if _near(token, gaps[not own]) and not _near(token, gaps[own]):
                        return f"和次快方案差 {token} 秒是「{names[not own]}」時的結果，「{names[own]}」時是 {gaps[own]} 秒，請改正並引用那一筆"
    return None


LAPPED_CLAIM = re.compile(r"有車(?:輛)?(?:落後[^，。；\n]{0,6}圈|被套圈)")


def lapped_field(evidence: list[dict]) -> bool:
    """A whole-field tool refused because a car is too many laps behind."""
    return any(not e.get("ok", True) and "unsupported_lapped_field" in json.dumps(e, ensure_ascii=False, default=str) for e in evidence)


def ungrounded_numbers(text: str, evidence: list[dict], question: str = "") -> list[str]:
    """Numbers written in the answer that no cited evidence, context or the question contains."""
    allowed: list[float] = []
    for item in evidence:
        _numbers(item.get("facts"), allowed)
        _numbers([item.get("as_of_lap"), item.get("session_id"), item.get("flag_laps")], allowed)
    _numbers(question, allowed)
    missing = []
    for token, percent in re.findall(r"(?<![A-Za-z0-9_.\-])(-?\d+(?:\.\d+)?)\s*(%|％)?", THOUSANDS.sub("", text or "")):
        decimals = len(token.split(".")[1]) if "." in token else 0
        tolerance = 0.5 * 10 ** -decimals + 1e-9
        value = float(token)
        # A written percentage must match a 0-1 fraction in the evidence (53% -> 0.53).
        targets = [value / 100] if percent else [value]
        scale = 1 / 100 if percent else 1
        if not any(abs(target - known) <= tolerance * scale for target in targets for known in allowed):
            missing.append(token + (percent or ""))
    return missing


def number_advice(tokens: list[str], cited: list[dict], evidence: list[dict], question: str = "", text: str = "") -> str:
    """How to repair each rejected number. Advice only: it never changes which numbers are rejected."""
    notes = []
    gaps = {f"E{index}.{field}": item["facts"][field] for index, item in enumerate(evidence, 1)
            for field in ("base_second_best_gap_s", "best_plan_vs_second_plan_s") if item.get("facts", {}).get(field) is not None}
    second = {token for clause in re.split(r"[。；;，,\n]", THOUSANDS.sub("", text)) if SECOND_PLAN.search(clause)
              for token in re.findall(r"(\d+(?:\.\d+)?)\s*秒", clause)}
    for token in tokens:
        bare = token.rstrip("%％")
        if bare in second and gaps and not any(_near(bare, gap) for gap in gaps.values()):
            notes.append(f"{token}：這不是和次快方案的差距，請改成正確的值並引用該欄位（{'、'.join(f'{ref}＝{gap}' for ref, gap in gaps.items())}），或刪去這句")
            continue
        flipped = bare[1:] if bare.startswith("-") else "-" + bare
        if not ungrounded_numbers(flipped + token[len(bare):], cited, question):
            notes.append(f"{token}：已引用的證據值正負號相反，請照原值（含負號）寫，並依欄位說明解釋方向")
            continue
        fields = [f"E{index}.{field}" for index, item in enumerate(evidence, 1) for field, value in item.get("facts", {}).items()
                  if not ungrounded_numbers(token, [{"facts": {field: value}}])]
        if fields:
            notes.append(f"{token}：出現在尚未引用的 {'、'.join(fields[:3])}，要寫這個數字就必須補引用該欄位")
        else:
            notes.append(f"{token}：所有工具證據都沒有這個值（可能是自行相加減或換算），請刪除")
    return "。修正方式：" + "；".join(notes) if notes else ""


def validate_answer(answer: Any, evidence: list[dict], question: str = "") -> list[dict]:
    """Programme validation. An empty list means every cited value is traceable."""
    problems = []

    def add(code, detail):
        problems.append({"code": code, "detail": detail})

    if not isinstance(answer, dict) or set(answer) != {"summary_zh", "facts"}:
        return [{"code": "schema", "detail": "答案必須只有 summary_zh 與 facts 兩個欄位"}]
    summary, facts = answer["summary_zh"], answer["facts"]
    if not isinstance(summary, str) or not summary.strip() or len(summary) > 1200:
        add("schema", "summary_zh 必須是 1–1200 字的文字")
        summary = ""
    if not isinstance(facts, list) or not facts:
        return problems + [{"code": "schema", "detail": "facts 至少要引用一筆工具證據"}]
    sources = {e["trace_id"]: e for e in evidence}
    cited = []
    for index, fact in enumerate(facts):
        if not isinstance(fact, dict) or set(fact) != {"trace_id", "field", "value", "unit"}:
            add("schema", f"facts[{index}] 必須只有 trace_id、field、value、unit")
            continue
        if not all(isinstance(fact[k], str) and fact[k] for k in ("trace_id", "field", "unit")):
            add("schema", f"facts[{index}] 的 trace_id、field、unit 必須為非空文字")
            continue
        source = sources.get(fact["trace_id"])
        if source is None:
            add("source_mismatch", f"facts[{index}] 的 trace_id 不是本次分析的工具結果")
            continue
        if fact["field"] not in source["facts"]:
            add("field_mismatch", f"facts[{index}] 的欄位 {fact['field']!r} 不在該筆證據的 facts")
            continue
        if not typed_equal(fact["value"], source["facts"][fact["field"]]):
            add("value_mismatch", f"facts[{index}] {fact['field']} 的值或型別與工具結果不同")
        if fact["unit"] != source["units"].get(fact["field"], "not_applicable"):
            add("unit_mismatch", f"facts[{index}] {fact['field']} 的單位應為 {source['units'].get(fact['field'], 'not_applicable')}")
        cited.append(source)
    contexts = {(e["session_id"], e["driver"], e["as_of_lap"]) for e in cited if e["session_id"]}
    if len(contexts) > 1:
        add("context_mismatch", "引用的證據來自不同的賽事、車手或決策圈")
    if summary:
        numeric_sources = [{**source, "flag_laps": [(source["facts"].get("scenario") or {}).get(k) for k in ("start_lap", "end_lap")],
                            "facts": {f["field"]: source["facts"][f["field"]] for f in facts
                                      if isinstance(f, dict) and f.get("trace_id") == source["trace_id"]
                                      and isinstance(f.get("field"), str) and f["field"] in source["facts"]}}
                           for source in cited]
        for source in numeric_sources:
            source["facts"]["_field_descriptions"] = {k: source["semantics"][k] for k in source["facts"] if k in source["semantics"]}
        loose = ungrounded_numbers(summary, numeric_sources, question)
        if loose:
            add("ungrounded_number", "說明中的數字沒有工具來源：" + "、".join(loose[:6])
                + number_advice(loose[:6], numeric_sources, evidence, question, summary))
        mixed_up = wrong_second_gap(summary, evidence)
        if mixed_up:
            add("value_mismatch", mixed_up)
        if LAPPED_CLAIM.search(summary) and not lapped_field(evidence):
            add("unsupported_claim", "這次沒有發生「有車落後太多圈」，請刪去這句")
        swapped = swapped_flag_plans(summary, evidence)
        if swapped:
            add("scenario_mix", swapped)
        if any(e["facts"].get("mode") == "hindsight_review" for e in cited) and not affirmative_claim(summary, r"賽後|事後|hindsight"):
            add("hindsight_not_disclosed", "引用賽後檢討（使用對手之後的實際資料）時，說明必須明講是事後資訊")
        if not any(e["facts"].get("mode") == "hindsight_review" for e in cited) and affirmative_claim(
                summary, r"賽後(?:檢討|回顧|分析)?|事後(?:資訊|檢討|回顧|分析)|hindsight"):
            add("hindsight_mode_mismatch", "本次沒有賽後檢討工具證據，不得把當下決策說成賽後檢討")
        if re.search(r"[一二三四五六七八九]成(?!為|績|功|本|立|員)", summary):
            add("ungrounded_number", "比例要寫成百分比（例如 53%），程式才能和工具結果核對；不要寫「五成」")
        if re.search(r"胎齡[^。，]{0,6}\d+\s*年|\d+\s*年的?輪胎", summary):
            add("unit_error", "胎齡單位是圈，不是年")
        if any("秒" in clause and re.search(SECOND_CAR, clause) for clause in re.split(r"[。；;，,\n]", summary)):
            add("unsupported_claim", "工具沒有提供與第二名車手的車距；方案之間的差距請寫成「比次快的方案快幾秒」")
        if affirmative_claim(summary, r"保證|一定(會)?贏|必勝"):
            add("unsupported_claim", "模擬結果不能保證名次或勝負")
        if any(e["facts"].get("error_code") == "feature_unavailable" for e in cited) and re.search(r"\d+(\.\d+)?\s*%", summary):
            add("unsupported_claim", "工具未提供機率，不得寫出機率")
        if affirmative_claim(summary, r"勝率|贏得比賽的機率|奪冠機率|贏過前車的機率|積分機率"):
            add("unsupported_claim", "Monte Carlo 的機率是方案之間的比較，不是勝率；說明必須講清楚")
    return problems


def evidence_refs(answer: dict, evidence: list[dict]) -> list[dict]:
    sources = {e["trace_id"]: e for e in evidence}
    refs = []
    for fact in answer["facts"]:
        source = sources[fact["trace_id"]]
        refs.append({"trace_id": fact["trace_id"], "tool": source["tool"], "field": fact["field"], "value": fact["value"],
                     "unit": fact["unit"], "plan_id": source.get("plan_id"), "session_id": source["session_id"],
                     "driver": source["driver"], "as_of_lap": source["as_of_lap"],
                     "semantics": source["semantics"].get(fact["field"])})
    return refs


def _stops_text(stops: list[dict]) -> str:
    return "、".join(f"跑完第 {s['lap']} 圈換{TYRE_ZH.get(s['compound'], s['compound'])}" for s in stops) or "不再進站"


SIMULATIONS = ("run_monte_carlo", "run_field_monte_carlo", "optimize_race_time", "simulate_field", "compare_strategies", "simulate_strategy")


def outlook_text(f: dict) -> str:
    """The short-term answers in words; each number is one the tool gave."""
    r, sure, rivals, undercut = f["rejoin"], f.get("confidence"), f["rival_stops"], f["undercut"]
    if isinstance(r, str):
        return f"現在進站會排第幾，這一圈不能預測：{r}。"
    text = f"現在進站，大約會排第 {r['position']} 名（現在第 {r['position_now']} 名"
    text += f"，可能範圍第 {r['low']}–{r['high']} 名）。" if r["low"] != r["high"] else "）。"
    if isinstance(sure, dict):
        text += f"把握{sure['level']}：測試時這種情況完全猜中 {sure['exact']:.0%}，差 1 名以內 {sure['within_one']:.0%}。"
    if r["traffic_probability"] >= .5:
        text += f"出站後卡在別台車後面的機會是 {r['traffic_probability']:.0%}。"
    if isinstance(rivals, dict):
        said = [f"{name} {car['driver']} {car['probability']:.0%}" for name, car in (("前車", rivals["front_car_now"]), ("後車", rivals["rear_car_now"])) if isinstance(car, dict) and "probability" in car]
        if said:
            text += f"{rivals['within_laps']} 圈內會進站的機會：{'、'.join(said)}。"
    if isinstance(undercut, dict) and "average_success_rate" in undercut:
        text += f"先進站超過前車，過去比賽平均 {undercut['average_success_rate']:.0%} 成功。"
    return text


def template_answer(evidence: list[dict]) -> dict | None:
    """Deterministic Traditional-Chinese answer built only from verified evidence values."""
    if not evidence:
        return None
    outlook = next((e for e in reversed(evidence) if e["ok"] and e["tool"] == "short_term_outlook"), None)
    if outlook:
        answer = {"summary_zh": outlook_text(outlook["facts"]),
                  "facts": [{"trace_id": outlook["trace_id"], "field": k, "value": v, "unit": outlook["units"].get(k, "not_applicable")} for k, v in outlook["facts"].items()]}
        rest = template_answer([e for e in evidence if e["ok"] and e["tool"] in SIMULATIONS])
        return {"summary_zh": answer["summary_zh"] + rest["summary_zh"], "facts": answer["facts"] + rest["facts"]} if rest else answer
    pair = next(iter(flag_pairs(evidence)), None)  # the question is about the flag, whichever search ran last
    primary = pair[0] if pair else next((e for e in reversed(evidence) if e["ok"] and e["tool"] in SIMULATIONS), None)
    primary = primary or next((e for e in reversed(evidence) if e["ok"]), None) or evidence[-1]
    f, units = primary["facts"], primary["units"]
    if not f:
        return None
    cite = []

    def use(field):
        if field in f:
            cite.append({"trace_id": primary["trace_id"], "field": field, "value": f[field],
                         "unit": units.get(field, "not_applicable")})
            return True
        return False

    if not primary["ok"]:
        use("error_code")
        use("error_message")
        text = f"工具沒有完成這次查詢（{f['error_code']}）：{f['error_message']} 因此沒有可引用的策略數字。"
    elif primary["tool"] in ("optimize_race_time", "simulate_field"):
        use("stops"); use("race_time_from_cutoff_s")
        text = f"含全場交通的模擬：{_stops_text(f.get('stops', []))}，從決策圈到完賽約 {f['race_time_from_cutoff_s']:.1f} 秒"
        if use("traffic_loss_s"):
            text += f"，其中交通損失 {f['traffic_loss_s']} 秒"
        text += "。"
        if f.get("mode") == "hindsight_review":
            use("mode")
            text += "這是賽後檢討，使用了對手之後的實際進站資料，不是當時可做的決策。"
        if f.get("field_complete") is False:
            use("field_complete")
            text += "部分車輛狀態未知而被排除，名次與交通只是條件式比較。"
        if f.get("ranking_status") and f["ranking_status"] != "clear":
            use("ranking_status")
            text += "前幾個方案差距很小，排序不確定。"
        text += "這是模擬，尚未驗證優於當年實際策略。"
    elif primary["tool"] == "run_field_monte_carlo" and "mean_race_time_from_cutoff_s" in f:
        for name in ("stops", "mean_race_time_from_cutoff_s", "p5_race_time_from_cutoff_s", "p95_race_time_from_cutoff_s", "samples"):
            use(name)
        text = (f"含全場交通的 Monte Carlo 模擬：{_stops_text(f.get('stops', []))}，"
                f"剩餘時間平均 {f['mean_race_time_from_cutoff_s']} 秒，"
                f"P5–P95 為 {f.get('p5_race_time_from_cutoff_s')}–{f.get('p95_race_time_from_cutoff_s')} 秒。")
        if use("probability_best_faster_than_second"):
            text += f"比第二名方案快的模擬比例是 {f['probability_best_faster_than_second']}，不是勝率或名次機率。"
        if f.get("ranking_status") != "clear":
            use("ranking_status")
            text += "排序不確定。"
    elif primary["tool"] == "run_monte_carlo" and "mean_remaining_time_s" in f:
        use("stops"); use("mean_remaining_time_s"); use("p5_remaining_time_s"); use("p95_remaining_time_s")
        text = (f"Monte Carlo 單車模擬（{f.get('samples', '')} 次抽樣）：平均最快的是{_stops_text(f.get('stops', []))}，"
                f"剩餘時間平均 {f['mean_remaining_time_s']} 秒，P5–P95 為 {f.get('p5_remaining_time_s')}–{f.get('p95_remaining_time_s')} 秒。")
        if use("samples"):
            pass
        if use("probability_best_faster_than_second"):
            text += f"它比第二名快的模擬機率是 {f['probability_best_faster_than_second']}，這是方案之間的比較，不是勝率。"
        if f.get("ranking_status") != "clear":
            use("ranking_status")
            text += "排序不確定。"
        text += "抽樣不含安全車、事故、天氣與交通。"
    elif primary["tool"] in ("compare_strategies", "simulate_strategy", "render_scenario") and "remaining_time_s" in f:
        use("stops"); use("remaining_time_s")
        text = f"單車模擬（不含交通）：{_stops_text(f.get('stops', []))}，預估剩餘時間 {f['remaining_time_s']:.1f} 秒。"
        if f.get("ranking_status") == "insufficient_evidence":
            use("ranking_status")
            text += "候選之間的差距小於模型誤差，不足以明確排序。"
        text += "這是模擬，尚未驗證優於當年實際策略。"
    elif primary["tool"] == "get_race_state":
        use("compound"); use("tyre_age")
        text = f"決策圈當下使用{TYRE_ZH.get(f.get('compound'), f.get('compound'))}，這套輪胎已跑 {f.get('tyre_age')} 圈"
        if use("recent_pace_s"):
            text += f"，近期每圈約 {f['recent_pace_s']} 秒"
        text += "。"
    elif primary["tool"] == "get_stint_history":
        use("stint_count")
        text = f"截至決策圈共用過 {f['stint_count']} 套胎；不含之後的進站。"
    elif primary["tool"] == "predict_lap_times":
        use("horizon")
        text = f"模型預測了接下來 {f['horizon']} 圈的單圈時間；這是預測值，不是實際圈速。"
    else:
        field = next(iter(f))
        use(field)
        text = "已取得工具結果，詳見引用的證據。"
    if pair:
        flag, clear = f["scenario"], pair[1]
        name, laps = FLAG_ZH.get(flag["kind"], "安全車"), f"{flag['start_lap']}" + (f" 到 {flag['end_lap']}" if flag["end_lap"] != flag["start_lap"] else "")
        use("scenario")
        cite.append({"trace_id": clear["trace_id"], "field": "stops", "value": clear["facts"]["stops"], "unit": clear["units"].get("stops", "not_applicable")})
        text = f"如果第 {laps} 圈有{name}，{text}沒有{name}時，最快的是{_stops_text(clear['facts']['stops'])}。"
    if f.get("strategy_mode") == "experimental":
        use("strategy_mode"); use("experimental_assumptions")
        text += "這是實驗試算，依假設外推，未經乾地模型驗證。"
    return {"summary_zh": text, "facts": cite}
