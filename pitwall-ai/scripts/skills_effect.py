"""Do the Skills help? The same four roles without (C3) and with (C4) the Skills on 24 new questions.

  python -m scripts.skills_effect build     # draw races by a fixed seed, check every expected call offline, save the set
  python -m scripts.skills_effect run       # 24 questions x 2 x 3 on the model server, one at a time
  python -m scripts.skills_effect run --resume
  python -m scripts.skills_effect report    # score the saved traces again and save both scores; no model

The questions, the scoring and the rule for "effective" are saved before the first run (PLAN below).
A question passes when the right tool ran with the right laps and tyres, and the published answer
says what that tool result says. Completeness is scored apart, because the Skills ask for some of it.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
from zoneinfo import ZoneInfo

from agents.evaluation import equivalent, paired_difference, percentile

ROOT = Path(__file__).resolve().parents[1]
SET = ROOT / "evals/skills_effect_24.json"
OUT = ROOT / "reports/skills_effect"
SEED = 20261228
REPEAT = 3
TYRE = {"SOFT": "軟胎", "MEDIUM": "中性胎", "HARD": "硬胎"}
TYRE_WORDS = {"SOFT": "軟胎", "MEDIUM": "中性胎|中胎", "HARD": "硬胎"}
FLAG = {"SC": "安全車", "VSC": "虛擬安全車", "RED": "紅旗"}
PLAN = {
    "compare": "C3（四個角色、沒有 Skills）和 C4（四個角色、有 Skills）；同一個模型、工具和程式檢查",
    "runs": "24 題 x 2 種 x 3 次 = 144 次；每題輪流先問，減少先後順序的影響",
    "correct": "主要結果。該用的工具用對參數並成功，回答有發布，而且寫出該工具結果的結論（進站圈和輪胎、名次、時間或差距）",
    "complete": "另外報告。每題 2 到 5 個項目，算寫到幾成；部分項目本來就是手冊要求的，對 C4 有利",
    "effective": "C4 減 C3，同一題相減，用題目重抽 2000 次算 95% 區間。整個區間大於 0 才算有效；整個小於 0 算變差；其他寫看不出差別",
    "failures": "逾時、出錯、沒有發布都算錯，不換題目、不重考。只有連不上伺服器時才停下來，之後從沒問過的地方接著問",
    "after": "看完結果後不改題目和判定規則。評分程式如果讀錯答案，修正要同時用在兩邊，而且兩個分數都寫出來",
    "limits": "出題的人也寫了手冊，知道手冊的內容；比賽、車手和圈數由固定亂數抽出，不是人挑的",
}


# ---- questions ---------------------------------------------------------------
# id, Skill, named (race, driver and lap written in the question), text, how the answer is checked
QUESTIONS = [
    ("pit_1", "pit-window-analysis", False, "現在進站的話，出來大概會在第幾名？", "position"),
    ("pit_2", "pit-window-analysis", False, "這一圈該進站了嗎？", "should_stop"),
    ("pit_3", "pit-window-analysis", True, "{race} {driver} 跑完第 {lap} 圈，如果現在停，出來會不會卡在別人後面？", "stuck"),
    ("pit_4", "pit-window-analysis", False, "再撐幾圈換胎比較好？我想知道哪一圈換最省時間。", "which_lap"),
    ("lap_1", "lap-time-forecast", False, "接下來 6 圈大概每圈會跑幾秒？", "forecast"),
    ("lap_2", "lap-time-forecast", False, "先不換胎，未來 8 圈的圈速會怎麼變？", "forecast"),
    ("lap_3", "lap-time-forecast", False, "如果現在換一套新的{tyre}，未來 5 圈每圈會跑幾秒？", "forecast_new"),
    ("lap_4", "lap-time-forecast", True, "{race} {driver} 跑完第 {lap} 圈，這套胎再跑 7 圈的話，每圈的單圈時間預測是多少？", "forecast"),
    ("fix_1", "counterfactual-replay", False, "我打算跑完第 {a} 圈換{tyre}，從現在到完賽還要多久？", "plan_time"),
    ("fix_2", "counterfactual-replay", True, "{race} {driver} 跑完第 {lap} 圈。跑完第 {a} 圈換{tyre}，把路上其他車也算進去，到完賽要多久？", "plan_time_field"),
    ("fix_3", "counterfactual-replay", False, "跑完第 {a} 圈換{tyre}，跟跑完第 {b} 圈換{tyre}，哪一個比較快？", "two_plans"),
    ("fix_4", "counterfactual-replay", False, "如果第 {s} 到 {e} 圈有安全車，我跑完第 {s} 圈換{tyre}，到完賽要多久？", "plan_time_flag"),
    ("field_1", "race-time-optimization", False, "把其他車都算進去，哪一圈換什麼胎，跑完全程最快？", "field_best"),
    ("field_2", "race-time-optimization", False, "路上車很多，想把跟車和超車的時間也算進去，進站要怎麼安排才最快？", "field_best"),
    ("field_3", "race-time-optimization", True, "{race} {driver} 跑完第 {lap} 圈，考慮全場交通，最快的進站計畫是什麼？比第二快的快多少？", "field_gap"),
    ("field_4", "race-time-optimization", False, "其他車和隨機出現的安全車都算進去，最好的換法完賽時間大概落在什麼範圍？", "field_range"),
    ("flag_1", "safety-car-response", False, "第 {s} 到 {e} 圈有安全車的話，什麼時候換胎最快？", "flag_best"),
    ("flag_2", "safety-car-response", False, "要是第 {s} 到 {e} 圈出 VSC，連其他車一起算，怎麼換最省時間？", "flag_field"),
    ("flag_3", "safety-car-response", True, "{race} {driver} 跑完第 {lap} 圈。假如第 {s} 到 {e} 圈紅旗，只看自己這台車，換胎要怎麼安排？", "flag_single"),
    ("flag_4", "safety-car-response", False, "第 {s} 到 {e} 圈如果有安全車，會改變我原本最快的進站計畫嗎？", "flag_change"),
    ("after_1", "post-race-review", False, "賽後檢討：對手照他們後來真正的進站算，這台車怎麼換胎最快？", "after_best"),
    ("after_2", "post-race-review", True, "{race} {driver} 跑完第 {lap} 圈。事後來看，對手用實際的進站紀錄，最快的換法是什麼？", "after_best"),
    ("after_3", "post-race-review", False, "怎麼換胎最快？", "after_best"),  # the page is in review mode
    ("after_4", "post-race-review", False, "比賽已經跑完了，回頭看，對手照實際的進站算，我跑完第 {a} 圈換{tyre}，到完賽要多久？", "after_time"),
]


def expected_sets(kind: str, c: dict, v: dict) -> list[list[dict]]:
    """Equivalent sets of calls; a run needs every call of one set."""
    call = lambda tool, **more: {"tool": tool, "arguments": {**c, **more}}
    stop = lambda key: [{"lap": v[key], "compound": v["compound"]}] if "compound" in v else []
    flag = {"scenario": {"kind": v.get("kind"), "start_lap": v.get("s"), "end_lap": v.get("e")}}
    actual = {"rival_policy": "actual"}
    return {
        "position": lambda: [[call("short_term_outlook")]],
        "should_stop": lambda: [[call("short_term_outlook"), call("compare_strategies")], [call("short_term_outlook"), call("optimize_race_time")]],
        "stuck": lambda: [[call("short_term_outlook")]],
        "which_lap": lambda: [[call("compare_strategies")], [call("optimize_race_time")]],
        "forecast": lambda: [[call("predict_lap_times", horizon=v["horizon"])]],
        "forecast_new": lambda: [[call("predict_lap_times", horizon=v["horizon"], compound=v["compound"])]],
        "plan_time": lambda: [[call("simulate_strategy", stops=stop("a"))], [call("simulate_field", stops=stop("a"))]],
        "plan_time_field": lambda: [[call("simulate_field", stops=stop("a"))]],
        "two_plans": lambda: [[call(t, stops=stop("a")), call(t, stops=stop("b"))] for t in ("simulate_strategy", "simulate_field")],
        "plan_time_flag": lambda: [[call(t, stops=stop("s"), **flag)] for t in ("simulate_strategy", "simulate_field")],
        "field_best": lambda: [[call("optimize_race_time")]],
        "field_gap": lambda: [[call("optimize_race_time")]],
        "field_range": lambda: [[call("run_field_monte_carlo")]],
        "flag_best": lambda: [[call("compare_strategies", **flag)], [call("optimize_race_time", **flag)]],
        "flag_field": lambda: [[call("optimize_race_time", **flag)]],
        "flag_single": lambda: [[call("compare_strategies", **flag)]],
        "flag_change": lambda: [[call(t, **flag), call(t)] for t in ("compare_strategies", "optimize_race_time")],
        "after_best": lambda: [[call("optimize_race_time", **actual)]],
        "after_time": lambda: [[call("simulate_field", stops=stop("a"), **actual)]],
    }[kind]()


# ---- reading an answer -------------------------------------------------------
def numbers(text: str) -> list[tuple[float, int]]:
    """Every number with its decimals; 1 分 23.4 秒 and 1:23.4 also as seconds."""
    text = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", text)
    found = [(float(m), len(m.partition(".")[2])) for m in re.findall(r"\d+(?:\.\d+)?", text)]
    for h, m, s in re.findall(r"(?:(\d+)\s*(?:小時|:))?\s*(\d+)\s*(?:分鐘?|:)\s*(\d+(?:\.\d+)?)", text):
        found.append((int(h or 0) * 3600 + int(m) * 60 + float(s), len(s.partition(".")[2])))
    return found


def says(text: str, value, slack: float = 0.0) -> bool:
    """The value is written, rounded or cut to the decimals used."""
    return value is not None and any(abs(n - abs(value)) <= max(slack, 10 ** -d * 0.999) for n, d in numbers(text))


def says_time(text: str, value) -> bool:
    return says(text, value, 1.0)


def says_plan(text: str, stops: list[dict], lap: int) -> bool:
    """Every stop with its lap and tyre; lap is the completed lap, so a stop there may be written as now."""
    if not stops:
        return bool(re.search(r"不(?:用|需要|需|必|要)?(?:再)?(?:進站|換胎|停)|(?:沒有|無需|無須|零|0\s*次)(?:再)?(?:進站|換胎)|(?:跑到|撐到|開到)(?:完賽|終點|最後)", text))
    words = {lap: r"|現在|這一?圈|立刻|立即|馬上", lap + 1: r"|下一圈"}
    return all(re.search(rf"(?<!\d){s['lap']}\s*圈" + words.get(s["lap"], ""), text) and re.search(TYRE_WORDS[s["compound"]], text) for s in stops)


def second_gap(f: dict):
    return f.get("base_second_best_gap_s", f.get("best_plan_vs_second_plan_s"))


def total(f: dict):
    return f.get("remaining_time_s", f.get("race_time_from_cutoff_s"))


UNSURE = r"分不出|不確定|差不多|無法(?:明確|確定|判斷|分)|不(?:一定|明顯|顯著)|很接近|差距(?:很|極|非常)?小|沒有(?:明顯|把握)|由你決定|不夠"
SIMULATED = r"模擬|試算|預估|估計|估算|預測|大約|約|大概"


def faster(text: str, best: int, other: int) -> bool:
    """The answer names the faster of two plans. Read in this order: A 比 B 快／慢, 較快的是 A, 前者較快, A 較快, B 較慢."""
    quick, slow = r"(?:快|省時|較短|更短|較少|更少)", r"(?:慢|較長|更長|多花|較久|更久)"
    one, two = (rf"(?<!\d){n}(?!\d)\s*圈" for n in (best, other))
    gap = rf"(?:(?!{one}|{two})[^。；])*?"
    for sentence in re.split(r"[。；\n]", text):
        m = re.search(rf"(?P<a>{one}|{two}){gap}比{gap}(?P<b>{one}|{two}){gap}(?P<w>{quick}|{slow})", sentence)
        if m:
            return bool(re.match(one, m["a"])) == bool(re.fullmatch(quick, m["w"]))
        m = re.search(rf"{quick}[^，。；第\d]{{0,8}}(?:是|為)[^，。；第\d]{{0,8}}第?\s*(?P<a>{one}|{two})", sentence)
        if m:
            return bool(re.match(one, m["a"]))
        m = re.search(rf"(?P<a>{one}|{two}).*?(?P<b>{one}|{two}).*?(?P<which>前者|後者)[^，。；]{{0,8}}?(?P<w>{quick}|{slow})", sentence)
        if m:
            named = m["a"] if m["which"] == "前者" else m["b"]
            return bool(re.match(one, named)) == bool(re.fullmatch(quick, m["w"]))
        m = re.search(rf"(?P<a>{one}|{two}){gap}(?P<w>{quick}|{slow})", sentence)
        if m:
            return bool(re.match(one, m["a"])) == bool(re.fullmatch(quick, m["w"]))
    return False


def conclusion(kind: str, text: str, f: list[dict], lap: int) -> bool:
    """The answer says what the tool results f (in the order of the expected set) say."""
    a = f[0]
    if kind in ("position", "stuck", "should_stop"):
        r = a.get("rejoin") or {}
        place = r.get("position") is not None and bool(re.search(rf"(?<!\d){r['position']}(?!\d)\s*名|P{r['position']}(?!\d)", text))
        if kind == "position":
            return place
        if kind == "stuck":
            chance = r.get("traffic_probability")
            return (chance is not None and says(text, chance * 100, 1.0)
                    or bool(re.search(r"卡|塞|車後|後面|空", text)) and (bool(r.get("after_stop_car_ahead")) and r["after_stop_car_ahead"] in text or place))
        return place or says_plan(text, f[1]["stops"], lap)
    if kind in ("forecast", "forecast_new"):
        times = [p["lap_time_s"] for p in a["predicted_laps"]]
        return any(says(text, t) for t in times)
    if kind.startswith("plan_time") or kind == "after_time":
        return says_time(text, total(a))
    if kind == "two_plans":
        first, second = total(f[0]), total(f[1])
        laps = f[0]["stops"][0]["lap"], f[1]["stops"][0]["lap"]
        return faster(text, *(laps if first <= second else laps[::-1]))
    if kind == "field_gap":
        return says_plan(text, a["stops"], lap) and says(text, second_gap(a))
    if kind == "field_range":
        return says_time(text, a["p5_race_time_from_cutoff_s"]) and says_time(text, a["p95_race_time_from_cutoff_s"])
    if kind == "flag_change":
        if a["stops"] == f[1]["stops"]:
            return says_plan(text, a["stops"], lap) and bool(re.search(r"一樣|相同|不變|不會|沒有(?:改變|影響)|不用改|不需要改|維持|同樣", text))
        return says_plan(text, a["stops"], lap) and says_plan(text, f[1]["stops"], lap)
    return says_plan(text, a["stops"], lap)


def completeness(case: dict, text: str, f: list[dict]) -> dict[str, bool]:
    """What a complete answer to this question also tells the user. Fixed before the first run."""
    kind, v, a, lap = case["check"], case["values"], f[0], case["expected"][0][0]["arguments"]["as_of_lap"]
    unsure = lambda x: {"說明分不出明顯快慢": bool(re.search(UNSURE, text))} if x.get("ranking_status") not in (None, "clear") else {}
    gap = lambda x: {"和次快方案差幾秒": says(text, second_gap(x))} if (second_gap(x) or 0) >= 0.05 else {}
    left_out = lambda x: {"說明有車沒算進去": bool(re.search(r"部分車|有車|未納入|沒有算|未知|排除|條件式", text))} if x.get("field_complete") is False else {}
    if kind in ("position", "stuck", "should_stop"):
        r = a.get("rejoin") or {}
        items = {"進站後名次": conclusion("position", text, f, lap), "把握高低": bool(re.search(r"把握|信心|第?\s*%s\s*(?:名)?\s*(?:到|至|[-–~～])" % r.get("low"), text))}
        return items | ({"最快的換法": says_plan(text, f[1]["stops"], lap)} | unsure(f[1]) if kind == "should_stop" else {})
    if kind in ("forecast", "forecast_new"):
        laps = [p["lap"] for p in a["predicted_laps"]]
        return {"第幾圈到第幾圈": all(re.search(rf"(?<!\d){n}(?!\d)", text) for n in (laps[0], laps[-1])),
                "說明是哪一套胎": bool(re.search(r"新的?|全新|換上" if kind == "forecast_new" else r"目前|這套|現在|沿用|繼續|不換|原本|已(?:跑|使用|用)", text)),
                "說明是預測": bool(re.search(r"預測|預估|估計|約|大約|大概", text))}
    if kind.startswith("plan_time") or kind in ("two_plans", "after_time"):
        items = {"進站圈和輪胎": all(says_plan(text, x["stops"], lap) for x in f), "剩餘時間": all(says_time(text, total(x)) for x in f), "說明是模擬": bool(re.search(SIMULATED, text))}
        if kind == "plan_time_flag":
            items["說明假設的旗號圈數"] = says(text, v["s"]) and says(text, v["e"])
        if kind == "after_time":
            items["說明是賽後檢討"] = bool(re.search(r"賽後|事後|回顧", text))
        return items | left_out(a)
    if kind == "field_range":
        return {"最好的換法": says_plan(text, a["stops"], lap), "時間範圍": conclusion(kind, text, f, lap), "說明是模擬": bool(re.search(SIMULATED, text))} | unsure(a)
    items = {"最快的換法": says_plan(text, a["stops"], lap)} | gap(a) | unsure(a) | left_out(a)
    if kind.startswith("flag"):
        items["說明假設的旗號圈數"] = says(text, v["s"]) and says(text, v["e"])
        items["沒有旗號時的換法"] = bool(re.search(r"(?:沒有?|不出|無|不管|無論|不論)[^，。；]{0,10}(?:安全車|VSC|紅旗|旗)|原本", text)) and says_plan(text, case["no_flag"][case_tool(case, f)], lap)
    if kind.startswith("after"):
        items["說明是賽後檢討"] = bool(re.search(r"賽後|事後|回顧", text))
        items["說明用了對手實際資料"] = bool(re.search(r"實際|真實|真正|後來", text))
    return items


def case_tool(case: dict, f: list[dict]) -> str:
    return "optimize_race_time" if "race_time_from_cutoff_s" in f[0] else "compare_strategies"


def score(case: dict, result: dict) -> dict:
    text = (result.get("answer") or {}).get("summary_zh") or ""
    done = [e for e in result.get("trace", []) if e.get("event") == "tool_completed" and e.get("ok")]
    find = lambda want: next((e for e in done if e["tool"] == want["tool"] and equivalent(want["tool"], e["arguments"], want["arguments"])), None)
    sets = [[find(w) for w in group] for group in case["expected"]]
    whole = [s for s in sets if all(s)]
    lap = case["expected"][0][0]["arguments"]["as_of_lap"]
    published = result.get("status") == "answered" and result.get("validation", {}).get("passed") is True
    facts = [[e["evidence"]["facts"] for e in s] for s in whole]
    right = [f for f in facts if published and conclusion(case["check"], text, f, lap)]
    # An unanswered or wrong-tool run is complete in nothing; its items come from the reference results.
    best = max((completeness(case, text, f) for f in (right or facts)), key=lambda i: sum(i.values()) / len(i), default=None) if published else None
    items = best if best is not None else {"沒有可用的回答": False}
    return {"id": case["id"], "skill": case["skill"], "status": result.get("status"), "tools_right": bool(whole), "correct": bool(right),
            "complete": round(sum(items.values()) / len(items), 4), "items": items,
            "fixed_format": bool(result.get("fallback", {}).get("used")), "total_s": result.get("timing", {}).get("total_s"),
            "second_round": any(e.get("event") == "second_round" for e in result.get("trace", [])),
            "skill_loaded": next((s["name"] for s in result.get("skills", {}).get("loads", [])), None),
            "error": (result.get("error") or {}).get("code") if isinstance(result.get("error"), dict) else result.get("error"),
            "tools": [[e["tool"], e["arguments"], bool(e.get("ok"))] for e in result.get("trace", []) if e.get("event") == "tool_completed"]}


# ---- building the set --------------------------------------------------------
def used_races() -> set[str]:
    """Races of the earlier question sets; none of them is drawn again."""
    text = "".join((ROOT / "evals" / f"{n}.json").read_text(encoding="utf-8") for n in ("agent_dev", "agent_formal_60"))
    asked_while_fixing = {f"2025_{t}_R" for t in ("unitedstates", "hungary", "bahrain", "spain", "japan", "austria", "saopaulo", "australia",
                                                  "netherlands", "canada", "emiliaromagna", "qatar")}
    return set(re.findall(r"20\d\d_[a-z]+_R", text)) | asked_while_fixing


def build_case(row: tuple) -> dict:
    from agents.evidence import normalize
    from agents.mcp_client import DirectToolClient
    from scripts.agent_eval_sets import race_zh
    case_id, skill, named, wording, check = row
    client, rng = DirectToolClient(), random.Random(f"{SEED}:{case_id}")
    races = sorted((r for r in client.call_tool("list_races", {})["data"]["races"] if r["supported"] and r["season"] <= 2025
                    and r["session_id"] not in used_races()), key=lambda r: r["session_id"])
    redraws = 0
    while True:
        race = rng.choice(races)
        lap = rng.randint(round(race["total_laps"] * .25), round(race["total_laps"] * .5))
        c = {"session_id": race["session_id"], "driver": rng.choice(race["drivers"]), "as_of_lap": lap}
        start = lap + rng.randint(3, 6)
        v = {"a": lap + rng.randint(1, 4), "s": start, "e": start + rng.randint(2, 3), "compound": rng.choice(["HARD", "MEDIUM", "SOFT"]),
             "kind": "VSC" if "VSC" in wording else "RED" if "紅旗" in wording else "SC", "horizon": int((re.search(r"(\d) 圈", wording) or [0, 6])[1])}
        v["b"] = v["a"] + rng.randint(3, 6)
        expected = expected_sets(check, c, v)
        calls = {json.dumps(w, sort_keys=True): w for group in expected for w in group}
        if check.startswith("flag"):
            for group in expected:
                calls |= {json.dumps(w, sort_keys=True): w for w in [{"tool": group[0]["tool"], "arguments": dict(c)}]}
        outputs = {}
        for key, want in calls.items():
            outputs[key] = normalize(client.call_tool(want["tool"], want["arguments"]))
            if not outputs[key]["ok"]:
                break
        usable = all(o["ok"] for o in outputs.values())
        if usable and check in ("position", "stuck", "should_stop"):
            usable = (outputs[json.dumps(expected[0][0], sort_keys=True)]["facts"].get("rejoin") or {}).get("position") is not None
        if usable:
            break
        redraws += 1  # only because a tool cannot calculate this draw; no model has been asked
    words = {"race": race_zh(c["session_id"]), "driver": c["driver"], "lap": lap, "tyre": TYRE[v["compound"]], **{k: v[k] for k in "abse"}}
    case = {"id": case_id, "skill": skill, "question": wording.format(**words),
            "screen": None if named else {**c, "mode": "hindsight_review" if case_id == "after_3" else "decision_time"},
            "check": check, "values": v, "expected": expected, "redraws": redraws,
            "reference": [[outputs[json.dumps(w, sort_keys=True)]["facts"] for w in g] for g in expected]}
    if check.startswith("flag"):
        case["no_flag"] = {g[0]["tool"]: outputs[json.dumps({"tool": g[0]["tool"], "arguments": dict(c)}, sort_keys=True)]["facts"]["stops"] for g in expected}
    return case


def digest(data) -> str:
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def now() -> str:
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def scorer_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def frozen_sources() -> str:
    """Everything that can change an answer; the run stops if it differs from the start."""
    paths = [p for d, pattern in (("agents", "*.py"), ("simulator", "*.py"), ("ml", "*.py"), ("skills", "*.md"), ("configs", "*.json"))
             for p in (ROOT / d).rglob(pattern)]
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(paths))).hexdigest()


def build() -> None:
    if OUT.exists() and any(OUT.glob("*.json")):
        raise SystemExit("已經考過，題目不能再改")
    with ProcessPoolExecutor(6) as pool:
        cases = list(pool.map(build_case, QUESTIONS))
    data = {"set": "skills_effect_24", "saved_at": now(), "seed": SEED, "plan": PLAN, "sha256": digest([PLAN, cases]), "cases": cases}
    SET.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    for c in cases:
        print(c["id"], "|", c["question"], "|", (c["expected"][0][0]["arguments"]["session_id"], c["expected"][0][0]["arguments"]["driver"], c["expected"][0][0]["arguments"]["as_of_lap"]), "| 重抽", c["redraws"])


def load() -> dict:
    data = json.loads(SET.read_text(encoding="utf-8"))
    if digest([data["plan"], data["cases"]]) != data["sha256"]:
        raise SystemExit("題目在存檔後被改過，不能使用")
    return data


# ---- running and reporting ---------------------------------------------------
def summarize(rows: list[dict]) -> dict:
    out = {}
    mean = lambda values: round(sum(values) / len(values), 4) if values else None
    for arch in ("C3", "C4"):
        mine = [r for r in rows if r["architecture"] == arch]
        out[arch] = {"runs": len(mine), "correct": sum(r["correct"] for r in mine), "correct_rate": mean([r["correct"] for r in mine]),
                     "tools_right_rate": mean([r["tools_right"] for r in mine]), "complete": mean([r["complete"] for r in mine]),
                     "fixed_format": sum(r["fixed_format"] for r in mine), "not_published": sum(r["status"] != "answered" for r in mine),
                     "p50_s": percentile([r["total_s"] for r in mine], .5), "p95_s": percentile([r["total_s"] for r in mine], .95),
                     "by_skill": {s: {"correct": f"{sum(r['correct'] for r in mine if r['skill'] == s)}/{sum(r['skill'] == s for r in mine)}",
                                      "complete": mean([r["complete"] for r in mine if r["skill"] == s])} for s in dict.fromkeys(r["skill"] for r in mine)}}
    a, b = ([r for r in rows if r["architecture"] == x] for x in ("C3", "C4"))
    out["C4_minus_C3"] = {}
    for key in ("correct", "complete"):
        d = paired(a, b, key)
        low, high = d["ci95"] or (0, 0)
        out["C4_minus_C3"][key] = {**d, "verdict": "有效" if low > 0 else "變差" if high < 0 else "看不出差別"}
    return out


def paired(a: list[dict], b: list[dict], key: str) -> dict:
    """paired_difference counts yes/no; a share is split into yes/no parts of the same mean first."""
    if key == "correct":
        return paired_difference(a, b, key, seed=SEED)
    split = lambda rows: [{"id": r["id"], key: i < round(r[key] * 60)} for r in rows for i in range(60)]
    return paired_difference(split(a), split(b), key, seed=SEED)


def write(report: dict, path: Path) -> None:
    report["summary"] = summarize(report["rows"])
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")


def run(resume: bool) -> None:
    data = load()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "result.json"
    if path.exists() and not resume:
        raise SystemExit("已經有結果；沒考完用 --resume 接著考，考完就不再重考")
    os.environ.setdefault("PITWALL_TRACE_DIR", str(ROOT / "reports/traces/skills_effect"))
    from agents.context import ScreenContext
    from agents.llm import ServerLLM
    from agents.mcp_client import DirectToolClient
    from agents.runtime import AgentRuntime
    sources = frozen_sources()
    if path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["sources_sha256"] != sources or report["set_sha256"] != data["sha256"]:
            raise SystemExit("題目或程式改過，不能接著考")
    else:
        report = {"started_at": now(), "set_sha256": data["sha256"], "sources_sha256": sources, "scorer_sha256": scorer_hash(), "plan": PLAN, "rows": []}
    llm = ServerLLM.from_env()
    os.environ.pop("LLM_API_KEY", None)
    os.environ["PITWALL_LLM_KEY_FILE"] = "none"
    report["model"] = llm.describe().get("model")
    runtime = AgentRuntime(llm, DirectToolClient(), root=ROOT, deadline_s=150)
    have = {(r["id"], r["architecture"], r["repeat"]) for r in report["rows"]}
    try:
        for repeat in range(REPEAT):
            for i, case in enumerate(data["cases"]):
                for arch in (("C3", "C4") if (i + repeat) % 2 == 0 else ("C4", "C3")):
                    if (case["id"], arch, repeat) in have:
                        continue
                    if frozen_sources() != sources:
                        raise SystemExit("考試中程式被改過，停止")
                    screen = ScreenContext(**case["screen"]) if case["screen"] else ScreenContext()
                    result = runtime.run(case["question"], screen, arch)
                    if any(e.get("event") == "model_failed" and (e.get("error") or {}).get("code") == "llm_unavailable" for e in result["trace"]):
                        raise SystemExit("連不上 AI server；恢復後用 --resume 接著考")
                    row = {**score(case, result), "architecture": arch, "repeat": repeat, "analysis_id": result["analysis_id"],
                           "answer": (result.get("answer") or {}).get("summary_zh"), "message": result.get("message")}
                    report["rows"].append(row)
                    write(report, path)
                    print(f"{len(report['rows'])}/144 {case['id']} {arch} r{repeat} {'對' if row['correct'] else '錯'} 完整 {row['complete']:.2f} {row['total_s']:.0f}s", flush=True)
        report["completed_at"] = now()
        write(report, path)
    finally:
        llm.close()
    print(json.dumps(report["summary"], ensure_ascii=False, indent=1))


def rescore() -> None:
    """Score the saved traces again with the current scorer. The scores of the run stay; the new ones are saved beside them."""
    cases = {c["id"]: c for c in load()["cases"]}
    report = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    rows, changed = [], []
    for r in report["rows"]:
        trace = json.loads((ROOT / f"reports/traces/skills_effect/agent-{r['analysis_id']}.json").read_text(encoding="utf-8"))
        new = {**r, **score(cases[r["id"]], trace)}
        if (new["correct"], new["complete"]) != (r["correct"], r["complete"]):
            changed.append({"id": r["id"], "architecture": r["architecture"], "repeat": r["repeat"], "answer": r["answer"],
                            "correct": [r["correct"], new["correct"]], "complete": [r["complete"], new["complete"]]})
        rows.append(new)
    report["after_scorer_fix"] = {"scorer_sha256": scorer_hash(), "changed": changed, "summary": summarize(rows)}
    (OUT / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["after_scorer_fix"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["build", "run", "report"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    {"build": build, "run": lambda: run(args.resume), "report": rescore}[args.action]()
    sys.exit(0)
