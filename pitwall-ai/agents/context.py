"""Screen-selected decision context and the grounding rule for model tool calls.

The model may only analyse the race, driver and lap the user selected on screen
or named in the question. Anything else is rejected in code, so the agent must
ask instead of choosing a race by itself.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

TRACK_ALIASES = {
    "abudhabi": ["阿布達比", "亞斯碼頭", "abu dhabi", "yas marina"], "australia": ["澳洲", "墨爾本", "melbourne"],
    "austria": ["奧地利", "紅牛環", "red bull ring", "spielberg"], "azerbaijan": ["亞塞拜然", "巴庫", "baku"],
    "bahrain": ["巴林", "sakhir"], "belgium": ["比利時", "斯帕", "spa"], "canada": ["加拿大", "蒙特婁", "montreal"],
    "china": ["中國", "上海", "shanghai"], "emiliaromagna": ["艾米利亞", "伊莫拉", "imola"], "france": ["法國", "保羅里卡", "paul ricard"],
    "greatbritain": ["英國", "銀石", "silverstone"], "hungary": ["匈牙利", "hungaroring"],
    "italy": ["義大利", "蒙扎", "monza"], "japan": ["日本", "鈴鹿", "suzuka"], "kualalumpur": ["吉隆坡", "馬來西亞", "sepang"],
    "lasvegas": ["拉斯維加斯", "las vegas", "vegas"], "madrid": ["馬德里", "madring"], "mexicocity": ["墨西哥", "mexico"],
    "miami": ["邁阿密"], "monaco": ["摩納哥"], "netherlands": ["荷蘭", "贊德沃特", "zandvoort"], "qatar": ["卡達", "lusail"],
    "saopaulo": ["巴西", "聖保羅", "英特拉格斯", "interlagos", "sao paulo", "brazil"],
    "saudiarabia": ["沙烏地", "吉達", "jeddah", "saudi"], "singapore": ["新加坡"], "spain": ["西班牙", "巴塞隆納", "barcelona"],
    "unitedstates": ["美國", "奧斯汀", "austin", "cota"],
}
DRIVER_ALIASES = {
    "VER": ["verstappen"], "HAM": ["hamilton"], "LEC": ["leclerc"], "NOR": ["norris"], "PIA": ["piastri"],
    "RUS": ["russell"], "SAI": ["sainz"], "ALO": ["alonso"], "PER": ["perez", "pérez"], "GAS": ["gasly"],
    "OCO": ["ocon"], "STR": ["stroll"], "ALB": ["albon"], "TSU": ["tsunoda"], "HUL": ["hulkenberg", "hülkenberg"],
    "BOT": ["bottas"], "RIC": ["ricciardo"], "MAG": ["magnussen"], "ANT": ["antonelli"], "BEA": ["bearman"],
    "HAD": ["hadjar"], "LAW": ["lawson"], "BOR": ["bortoleto"], "COL": ["colapinto"], "DOO": ["doohan"],
    "ZHO": ["zhou"], "VET": ["vettel"], "SAR": ["sargeant"], "MSC": ["schumacher"],
}


@dataclass(frozen=True)
class ScreenContext:
    """What the UI had selected when the question was sent; any field may be absent."""
    session_id: str | None = None
    driver: str | None = None
    as_of_lap: int | None = None
    mode: str = "decision_time"  # or hindsight_review
    scenario: dict | None = None
    context_version: str | None = None

    def describe(self) -> str:
        if not (self.session_id and self.driver and self.as_of_lap):
            parts = [f"賽事 {self.session_id}" if self.session_id else None, f"車手 {self.driver}" if self.driver else None,
                     f"已完成第 {self.as_of_lap} 圈" if self.as_of_lap else None]
            known = "、".join(p for p in parts if p)
            return f"畫面上尚未選齊（已選：{known or '無'}）。缺少的資料若問題也沒寫，必須追問。"
        text = f"畫面已選：session_id={self.session_id}、driver={self.driver}、as_of_lap={self.as_of_lap}（已跑完的圈數）"
        text += "；模式=賽後檢討（可用對手之後的實際資料）" if self.mode == "hindsight_review" else "；模式=當下決策（只能用截點以前的資料）"
        if self.scenario:
            text += f"；畫面指定情境={self.scenario}"
        return (text + "。問題沒有另外指定時，就用畫面已選的這一組。"
                "問題已明確寫出年份與賽道、車手或已完成圈數時，以問題寫的為準直接分析，不要因為與畫面不同而追問確認；只有問題與畫面都缺的資料才追問。")


def question_names_full_context(question: str) -> bool:
    """True when the question itself states year + track, a driver and a completed lap, so nothing is left to confirm."""
    q = question.lower()
    year = re.search(r"(?<!\d)20\d\d(?!\d)", question)
    track = any(name in q for key, aliases in TRACK_ALIASES.items() for name in (key, *aliases))
    driver = any(re.search(rf"(?<![A-Za-z]){code}(?![A-Za-z])", question) or any(a in q for a in aliases)
                 for code, aliases in DRIVER_ALIASES.items())
    return bool(year and track and driver and lap_mentions(question)[0])


def named_context(question: str) -> dict | None:
    """The one race, driver and completed lap the question itself states; None when any is missing or could be two things."""
    def named(name):
        if not re.search(r"[A-Za-z]", name):
            return name in question
        return bool(re.search(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", question, re.I))
    years = set(re.findall(r"(?<!\d)20\d\d(?!\d)", question))
    tracks = {key for key, aliases in TRACK_ALIASES.items() if any(named(a) for a in (key, *aliases))}
    drivers = {code for code, aliases in DRIVER_ALIASES.items() if any(named(a) for a in (code, *aliases))}
    laps, _ = lap_mentions(question)
    if not len(years) == len(tracks) == len(drivers) == len(laps) == 1:
        return None
    year, track = years.pop(), tracks.pop()
    if (year, track) == ("2026", "spain"):  # two races in Spain that year
        return None
    return {"session_id": f"{year}_{track}_R", "driver": drivers.pop(), "as_of_lap": laps.pop()}


# `compound` in predict_lap_times means a fresh set, so the question has to be about fitting one.
TYRE_CHANGE = re.compile(r"(?<!不)換|新胎|新的.{0,4}胎")
TYRE_NAMED = re.compile(r"軟|中性|中胎|硬|雨胎|soft|medium|hard|inter|wet", re.I)
TYRE_KEPT = re.compile(r"不換|不進站|繼續|(?:目前|現在)(?:這|的|用).{0,6}胎")


def track_of(session_id: str) -> str:
    parts = session_id.split("_")
    return "_".join(parts[1:-1]) if len(parts) >= 3 else ""


def lap_mentions(question: str) -> tuple[set[int], set[int]]:
    """Separate a future pit plan from a decision cutoff; ambiguous lap mentions stay explicit."""
    planned = set()
    masked = question
    patterns = (
        r"(?:第|跑完|完成)?\s*(\d+)\s*圈\s*(?:(?:結束|之後|後|時|再|就|才)\s*){0,3}(?:進站|換(?:上)?[^\d，。；\n]{0,6}胎)",
        r"(?:pit|box|stop)\s+(?:(?:at|on|after|the|end|of)\s+)*(?:lap\s*)?(\d+)\b",
        r"lap\s*(\d+)\s*(?:pit|box|stop)\b",
    )
    for pattern in patterns:
        def mask(match):
            planned.add(int(match[1]))
            return " " * len(match[0])
        masked = re.sub(pattern, mask, masked, flags=re.I)
    decision = {int(n) for n in re.findall(r"(?:完成|跑完|第|截點(?:為|到|是)?|截止(?:到)?)\s*(\d+)\s*圈", masked)}
    decision.update(int(n) for n in re.findall(r"\blap\s*(\d+)\b", masked, re.I))
    decision.update(int(n) for n in re.findall(r"(?:已(?:經)?(?:完成|跑完)|目前(?:已)?(?:完成|跑完)?|現在)\s*(?:第)?\s*(\d+)\s*圈", question))
    decision.update(int(n) for n in re.findall(r"\bas_of_lap\s*[=:：]\s*(\d+)\b", question, re.I))
    return decision, planned


def grounding_problem(arguments: dict, screen: ScreenContext, question: str, known_laps=frozenset()) -> str | None:
    """Why this tool call's context is not grounded in the screen or the question; None when it is."""
    q = question.lower()
    numbers = {int(n) for n in re.findall(r"(?<![\d.])\d{1,4}(?![\d.])", question)}
    session = arguments.get("session_id")
    if session is not None and session != screen.session_id:
        year, track = session[:4], track_of(session)
        named = session.lower() in q or (year in question and any(a in q for a in [track, *TRACK_ALIASES.get(track, [])] if a))
        if not named:
            return (f"session_id={session} 不是畫面已選的賽事，問題裡也沒有同時寫出年份與賽道。"
                    "不得自行挑選比賽：請用畫面已選的賽事，或用 ask_clarification 追問。")
    driver = arguments.get("driver")
    if driver is not None and driver != screen.driver:
        named = re.search(rf"(?<![A-Za-z]){re.escape(driver)}(?![A-Za-z])", question, re.I) or any(a in q for a in DRIVER_ALIASES.get(driver, []))
        if not named:
            return f"driver={driver} 不是畫面已選的車手，問題裡也沒有提到。請用畫面已選的車手，或用 ask_clarification 追問。"
    lap = arguments.get("as_of_lap")
    if lap is not None and lap != screen.as_of_lap and lap not in numbers:
        return f"as_of_lap={lap} 不是畫面已選的決策圈，問題裡也沒有這個圈數。請用畫面已選的圈數，或用 ask_clarification 追問。"
    decision_laps, pit_laps = lap_mentions(question)
    if lap is not None and lap != screen.as_of_lap and lap in pit_laps and lap not in decision_laps:
        return f"第{lap}圈是問題指定的進站方案，不是分析截點；as_of_lap 請維持畫面已選的{screen.as_of_lap}圈。"
    if arguments.get("rival_policy") == "actual" and screen.mode != "hindsight_review" and not any(
            w in q for w in ("賽後", "事後", "檢討", "回顧", "實際", "hindsight")):
        return "rival_policy=actual 會使用對手之後的實際資料，只有使用者明確要求賽後檢討時才能用；請改用 model_best。"
    if arguments.get("compound") and not TYRE_CHANGE.search(question) and (TYRE_KEPT.search(question) or not TYRE_NAMED.search(question)):
        return ("compound 代表換上一套全新的胎，但使用者沒有要換胎。請拿掉 compound 再呼叫一次，就會沿用目前這套胎和它的胎齡。")
    scenario = arguments.get("scenario")
    if scenario and scenario != screen.scenario:
        if not {scenario.get("start_lap"), scenario.get("end_lap")} <= numbers:
            return "scenario 的起迄圈不是畫面指定的情境，問題裡也沒有寫；不得自行加入 SC/VSC/紅旗情境。"
    for stop in arguments.get("stops") or []:
        # 使用者寫的圈數、「現在進站」(=決策圈) 或本次分析工具已回傳的方案圈數
        if stop.get("lap") not in numbers and stop.get("lap") != arguments.get("as_of_lap") and stop.get("lap") not in known_laps:
            return f"進站圈 {stop.get('lap')} 不在使用者的問題裡；指定方案的工具只能用使用者給的進站圈與輪胎。要搜尋最佳方案請改用 compare_strategies 或 optimize_race_time。"
    return None
