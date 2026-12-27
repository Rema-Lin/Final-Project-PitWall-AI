"""Tool results written as short plain sentences. No model is involved; every number is read from a tool field."""
from __future__ import annotations

import re

from data_pipeline.history_query import MEASURES
from data_pipeline.names import FLAGS, TYRES, race_name

stops_text = lambda stops: "、".join(f"第 {s['lap']} 圈換{TYRES.get(s['compound'], s['compound'])}" for s in stops) or "不再進站"
clock = lambda s: f"{int(s // 60)} 分 {s % 60:04.1f} 秒"
GROUPS = {"none": "全部", "season": "年份", "race": "比賽", "track": "賽道", "driver": "車手", "team": "車隊", "compound": "輪胎", "flag": "旗號"}

# What each measure counts, as it reads in a sentence, and the words for the largest and the smallest.
PHRASES = {
    ("pit_stops", "count"): ("進站換胎次數", "最多", "最少"), ("pit_stops", "average_places_lost"): ("每次進站平均掉的名次", "最多", "最少"), ("pit_stops", "average_lap"): ("平均進站圈", "最晚", "最早"),
    ("stints", "count"): ("使用次數", "最多", "最少"), ("stints", "average_laps"): ("一套輪胎平均用的圈數", "最多", "最少"), ("stints", "longest_laps"): ("一套輪胎最多用的圈數", "最多", "最少"),
    ("undercuts", "success_rate"): ("先進站超過前車的成功率", "最高", "最低"), ("undercuts", "count"): ("先進站的次數", "最多", "最少"),
    ("safety_car_choices", "pit_share"): ("安全車期間的進站比例", "最高", "最低"), ("safety_car_choices", "count"): ("遇到安全車的次數", "最多", "最少"),
    ("race_results", "average_finish"): ("平均完賽名次", "最差", "最好"), ("race_results", "wins"): ("勝場", "最多", "最少"), ("race_results", "podiums"): ("前三名次數", "最多", "最少"),
    ("race_results", "points"): ("積分", "最高", "最低"), ("race_results", "retirements"): ("沒完賽次數", "最多", "最少"), ("race_results", "average_stops"): ("平均換胎次數", "最多", "最少"),
    ("race_results", "count"): ("出賽次數", "最多", "最少"), ("safety_cars", "count"): ("出現次數", "最多", "最少"), ("safety_cars", "race_share"): ("有出現的比賽比例", "最高", "最低"),
    ("safety_cars", "average_start_lap"): ("平均開始圈", "最晚", "最早"),
    ("race_results", "average_gained"): ("第 1 圈到完賽平均前進的名次", "最多", "最少"), ("race_results", "most_gained"): ("第 1 圈到完賽單場前進的名次", "最多", "最少"),
}

REFUSALS = (
    (r"unsupported_tyre_age: (\w+) total age (\d+) exceeds model limit (\d+)", lambda m: f"這樣{TYRES.get(m[1], m[1])}要跑到 {m[2]} 圈，模型只學過 {m[3]} 圈以內，算不出可靠結果。可以改晚一點進站，或多換一次。"),
    (r"two distinct dry compounds", lambda m: "乾地賽規定至少用兩種乾胎，這樣跑完不合規。"),
    (r"unsupported_weather_strategy", lambda m: "輪胎和當時的乾濕不合，模型不算這種換法。"),
    (r"stop outside remaining race", lambda m: "那一圈已經跑完，或剩下不到一圈，不能進站。"),
    (r"no_supported_candidates|no_rival_plan", lambda m: "找不到合規又在模型範圍內的辦法。"),
    (r"unsupported_lapped_field", lambda m: "有車被套圈，算不了全場。"),
    (r"no_such_value: (.+)", lambda m: m[1] + "。"), (r"unsupported_query: (.+)", lambda m: m[1] + "。"),
    (r"pit_transition_state", lambda m: "這一圈正在進站，請換前一圈或後一圈。"), (r"tyre age unavailable|unknown (?:tyre )?compound", lambda m: "這一圈缺輪胎紀錄，算不了。"),
    (r"no (?:usable )?prior (?:clean )?pace", lambda m: "前面沒有正常圈速可以參考，算不了。"), (r"missing_state|driver_not_in_field", lambda m: "這台車沒有跑完這一圈。"), (r"invalid_cutoff", lambda m: "這一圈之後比賽就結束了，沒有東西可算。"),
    (r"illegal_tyre_age", lambda m: "超過這場規定的每組輪胎圈數。"),
    (r"model_unavailable|data_or_model|FileNotFound|還沒有|過期", lambda m: "本機資料或模型還沒建立完成。"),
)


def refusal(message: str) -> str:
    """Why a tool declined, in plain words."""
    for pattern, words in REFUSALS:
        found = re.search(pattern, message or "")
        if found:
            return words(found)
    return "這一圈算不出來，請換一圈試試。"


spaced = lambda text: re.sub(r"(?<=[一-鿿])(?=[A-Za-z0-9])|(?<=[A-Za-z0-9])(?=[一-鿿])", " ", text)


def number(value: float, unit: str, measure: str = "") -> str:
    if measure == "average_finish":
        return f"第 {value:.1f} 名"
    if unit == "%":
        return f"{value * 100:.0f}%"
    if measure in ("average_gained", "most_gained") and value < 0:
        return f"倒退 {-value:.0f} {unit}" if float(value).is_integer() else f"倒退 {-value:.1f} {unit}"
    return f"{value:.0f} {unit}" if float(value).is_integer() else f"{value:.1f} {unit}"


# ---------------------------------------------------------------------------- cross-race statistics
def history_conditions(query: dict, data: dict) -> list[str]:
    out = [f"{data['subject']}：{data['measure']}", *data["conditions"]]
    if query.get("group_by", "none") != "none":
        out.append("依年份列出" if query["group_by"] == "season" else f"依{GROUPS[query['group_by']]}比較，由{'小到大' if query.get('order') == 'asc' else '大到小'}")
    return out


def history(query: dict, data: dict, about: str | None = None) -> dict:
    rows, unit, share = data["rows"], data["unit"], data["unit"] == "%"
    where = "、".join(data["conditions"])
    size = lambda r: f"{r['cases']} 場裡 {r['hits']} 場" if query["measure"] == "race_share" else f"{r['cases']} 次裡 {r['hits']} 次" if share else f"{r['cases']} 筆"
    if not rows:
        small = data["small_groups_left_out"]
        text = f"{where}：每組都不到 {data['min_cases']} 筆，太少，不能比較。" if small else f"{where}：沒有符合的紀錄。"
        return {"summary_zh": text, "table": None}
    kind, (phrase, most, least) = MEASURES[query["measure"]][2], PHRASES[query["subject"], query["measure"]]
    if query.get("group_by", "none") == "none":
        return {"summary_zh": spaced(f"{where}：{phrase}{number(rows[0]['value'], unit, query['measure'])}" + ("" if kind in ("count", "max") else f"（{size(rows[0])}）") + "。"), "table": None}
    tied = [r for r in rows if r["value"] == rows[0]["value"]]
    lead = "、".join(r["label"] for r in tied[:3]) + (f"等 {len(tied)} 個" if len(tied) > 3 else "")
    text = f"{where}：{phrase}{least if query.get('order') == 'asc' else most}的是{lead}，" + ("都是 " if len(tied) > 1 else "") + number(rows[0]["value"], unit, query["measure"])
    text += (f"（{size(rows[0])}）" if len(tied) == 1 and kind not in ("count", "max") else "") + "。"
    if data["small_groups_left_out"]:
        text += f"另有 {data['small_groups_left_out']} 組不到 {data['min_cases']} 筆，沒有列入。"
    if min(r["cases"] for r in rows) < 10 and kind in ("mean", "share", "race_share"):
        text += "有的只有幾筆，差一兩次結果就會變。"
    if about:  # "is X the most ...?": say where X stands, not only who is first
        at = next((i for i, r in enumerate(data["ranking"], 1) if r["key"] == about), None)
        text += f"{data['ranking'][at - 1]['label']}排第 {at}，{number(data['ranking'][at - 1]['value'], unit, query['measure'])}。" if at else f"{about} 的紀錄太少，沒有列入。"
    if query["group_by"] == "season" and len(rows) > 1:  # years are read in order: "is it getting less?"
        rows = sorted(rows, key=lambda r: r["key"])
        text += "各年依序是" + "、".join(f"{r['label']} {number(r['value'], unit, query['measure'])}" for r in rows) + "。"
    sample = {"share": "次數", "race_share": "場數"}.get(kind, "筆數")
    table = {"columns": [GROUPS[query["group_by"]], data["measure"], sample], "rows": [[r["label"], number(r["value"], unit, query["measure"]), size(r) if share else str(r["cases"])] for r in rows]}
    if kind in ("count", "max"):
        table = {"columns": table["columns"][:2], "rows": [r[:2] for r in table["rows"]]}
    return {"summary_zh": spaced(text), "table": table}


def history_links(data: dict) -> list[dict]:
    return [{"label": " ".join(filter(None, [e["race"], e.get("driver"), f"第 {e['lap']} 圈" if e.get("lap") else None])), "session_id": e["session_id"], "driver": e.get("driver"), "lap": e.get("lap")}
            for e in data["examples"]]


# ---------------------------------------------------------------------------- this lap
def outlook(data: dict) -> dict:
    """The three short answers of the 策略 tab in sentences, each with its blind-test score."""
    if data["blocked"]:
        return {"summary_zh": data["rejoin"]["reason_text"] or "這一圈不適用。", "lines": []}
    r, score, lines = data["rejoin"], data["reliability"], []
    if r["available"]:
        span = "" if r["low"] == r["high"] else f"（可能 {r['low']}–{r['high']}）"
        cars = "，".join(filter(None, [f"前面 {r['car_ahead']} {r['gap_ahead_s']:.1f} 秒" if r["car_ahead"] else None, f"後面 {r['car_behind']} {r['gap_behind_s']:.1f} 秒" if r["car_behind"] else None]))
        lost = f"掉 {r['places_lost']} 名" if r["places_lost"] > 0 else "名次不變" if r["places_lost"] == 0 else f"進 {-r['places_lost']} 名"
        summary = f"現在進站，出站大約第 {r['position']} 名{span}，{lost}。{cars}{'，容易卡在車後' if r['traffic_probability'] >= .5 else ''}。"
        lines.append(score["rejoin"]["label"])
    else:
        summary = r["reason_text"] or "現在進站會排第幾，這一圈算不出來。"
    stops = data["rival_stops"]
    if stops["available"]:
        said = [f"{name} {car['driver']} 5 圈內進站機率 {car['probability'] * 100:.0f}%" for name, car in (("前車", stops["ahead"]), ("後車", stops["behind"])) if car and car.get("probability") is not None]
        if said:
            lines.append("，".join(said) + f"（{score['rival_pit']['label']}）")
    attack = data["undercut"]["attack"]
    if attack:
        lines.append(f"先進站超過 {attack['driver']}：{score['undercut']['simple_label']}；類似車距 {attack['cases']} 次成功 {attack['successes']} 次")
    return {"summary_zh": summary, "lines": lines}


def status(state: dict, stints: list[dict], typical: dict | None) -> dict:
    tyre = TYRES.get(state["compound"], "輪胎不明")
    place = f"排第 {state['position']:g}，" if state.get("position") else "，"
    text = f"跑完第 {state['lap']} 圈{place}用{tyre} {state['tyre_age']:g} 圈" + (f"，最近每圈約 {state['recent_pace_s']:.1f} 秒" if state.get("recent_pace_s") else "") + "。"
    stops = [lap for s in stints for lap in s["pit_in_laps"]]
    lines = [f"已進站 {len(stops)} 次（第 {'、'.join(map(str, stops))} 圈）" if stops else "還沒進站"]
    if typical and typical["rows"]:
        lines.append(f"過去{typical['conditions'][-2] if len(typical['conditions']) > 1 else ''}{tyre}平均用 {typical['rows'][0]['value']:.0f} 圈（{typical['rows'][0]['cases']} 套）")
    return {"summary_zh": text, "lines": lines}


# ---------------------------------------------------------------------------- whole-race comparison
def why_unclear(data: dict, top: list[dict]) -> str | None:
    """Why nobody is called the fastest, by the reason the simulator actually had; None when the ranking holds."""
    if data["ranking_status"] == "clear":
        return None
    if len(top) < 2:
        return "只有一個辦法能算。"
    if top[1]["delta_s"] < 1:
        return "前幾個辦法差不到 1 秒，分不出高下。"
    if not all(v["same_winner"] for v in data.get("sensitivity") or []):
        return "進站損失或超車難度稍微不同，最快的辦法就會換，還不能確定。"
    if data.get("field_complete") is False:
        return "有車缺資料沒算進去，排名只能參考。"
    return "差距小於模型誤差，分不出高下。"


def plans(data: dict, single_car: bool = False) -> dict:
    """Best plans of a simulation. When the ranking is not stable nobody is called the fastest."""
    top = data.get("top_plans") or data["top_strategies"]
    best, why = top[0], why_unclear(data, top)
    if why is None:
        text = f"模擬最快：{stops_text(best['stops'])}" + (f"，比第二快的快 {top[1]['delta_s']:.1f} 秒" if len(top) > 1 else "") + "。"
    else:
        text = f"{why}目前最快的是{stops_text(best['stops'])}。"
    if best.get("position"):
        text += f"這樣模擬完賽第 {best['position']}。"
    rows = [[stops_text(p["stops"]), "—" if i == 0 else f"慢 {p['delta_s']:.1f} 秒", f"第 {p['position']}" if p.get("position") else "—"] for i, p in enumerate(top[:3])]
    columns = ["進站", "和第一個比", "模擬名次"]
    if single_car:
        columns, rows = columns[:2], [r[:2] for r in rows]
    return {"summary_zh": text, "table": {"columns": columns, "rows": rows}, "why_unclear": why}


def scenario_text(scenario: dict | None) -> str:
    if not scenario:
        return "沒有安全車"
    a, b = scenario["start_lap"], scenario["end_lap"]
    return f"第 {a} 圈{FLAGS[scenario['kind']]}" if a == b else f"第 {a}–{b} 圈{FLAGS[scenario['kind']]}"


def compare_plan(mine: dict, best: dict | None, why: str | None, stops: list[dict]) -> str:
    """The user's plan against the simulated best one under the same scenario."""
    text = f"{stops_text(stops)}：模擬完賽第 {mine['position']} 名"
    if not best:
        return text + "。"
    gap = mine["race_time_from_cutoff_s"] - best["race_time_from_cutoff_s"]
    if gap <= .05:
        return text + ("，是模擬裡最快的辦法。" if why is None else f"，目前最快。{why}")
    low, high = best.get("time_range_s") or (best["race_time_from_cutoff_s"],) * 2
    if gap <= high - low:
        return text + f"，比模擬最快的（{stops_text(best['stops'])}）慢 {gap:.1f} 秒，還在模擬誤差內，分不出高下。"
    return text + f"，比模擬最快的（{stops_text(best['stops'])}）慢 {gap:.1f} 秒。"


__all__ = ["REFUSALS", "clock", "compare_plan", "history", "history_conditions", "history_links", "number", "outlook", "plans", "race_name", "refusal", "scenario_text", "status", "stops_text"]
