"""HINDSIGHT ONLY: one car's race as a list of checked events, so "why" can be answered from records.

Every place gained or lost is booked to one of five causes by comparing the order at consecutive laps:
own stop, the other car's stop, retirement, both stopping, or on the track. Times of penalties, spins and
stopped cars come from the official race-control messages. Reasons inside a team are not in the data.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from data_pipeline.classification import announced_laps, load_classification
from data_pipeline.names import FLAGS, TYRES
from data_pipeline.race_control import race_control
from ml.short_term import DRY, WET, lap_features, tyre_stops

CAUSES = {"own_stop": "自己進站", "their_stop": "對手進站", "both_stops": "兩台都進站", "retired": "對手退賽", "track": "賽道上"}
OFFENCES = {"CAUSING A COLLISION": "造成碰撞", "SPEEDING IN THE PIT LANE": "維修道超速", "TRACK LIMITS": "多次超出賽道", "UNSAFE RELEASE": "維修站放車危險",
            "LEAVING THE TRACK AND GAINING AN ADVANTAGE": "出賽道並得利", "FORCING ANOTHER DRIVER OFF THE TRACK": "把別人擠出賽道", "FALSE START": "偷跑",
            "YELLOW FLAG INFRINGEMENT": "黃旗違規", "SAFETY CAR INFRINGEMENT": "安全車違規", "STARTING PROCEDURE INFRINGEMENT": "起跑程序違規"}
names = lambda drivers, limit=6: "、".join(drivers[:limit]) + (f" 等 {len(drivers)} 台" if len(drivers) > limit else " ")
tyre = lambda compound: TYRES.get(compound, "輪胎不明")


class Race:
    """Order, stops and flags of one race, shared by every driver asked about."""

    def __init__(self, store, session_id: str):
        root = Path(store.root)
        meta = next(r for r in store.list_races() if r["session_id"] == session_id)
        frame = store.laps(session_id)
        self.session_id, self.features = session_id, lap_features(frame, announced_laps(meta, root))
        self.total = int(self.features["lap"].max())
        self.order = self.features.sort_values("end_s").groupby("lap")["driver"].agg(list).to_dict()
        self.last = self.features.groupby("driver")["lap"].max().astype(int).to_dict()
        stops = tyre_stops(frame)
        self.stops = {d: dict(zip(g["lap"].astype(int), g["new_compound"])) for d, g in stops.loc[stops["stop"]].groupby("driver")}
        pitted = frame.loc[frame["pit_in"].astype(bool)]
        self.pit_laps = {d: set(g["lap"].astype(int)) for d, g in pitted.groupby("driver")}
        self.at = self.features.set_index(["driver", "lap"]).sort_index()
        self.clean = frame.loc[frame["clean"].astype(bool)].groupby("driver")
        leader = self.features.groupby("lap")["end_s"].min().sort_index().to_numpy()
        lap_of = lambda t: int(min(np.searchsorted(leader, t) + 1, len(leader)))
        control = race_control(root, session_id, frame) or {"periods": [], "alignment": {}}
        self.periods = [{"kind": p["kind"], "from": lap_of(p["start_s"]), "to": lap_of(p["end_s"]), "start_s": p["start_s"], "end_s": p["end_s"]}
                        for p in control["periods"] if p["kind"] in FLAGS]
        self.rain = bool(frame["rainfall"].fillna(False).astype(bool).any() or frame["compound"].isin(WET).any())
        path = root / "data" / "raw" / f"{session_id}_archive" / "rcm.json"
        raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"msg": [], "lap": []}
        self.messages = [(int(lap), str(msg)) for msg, lap in zip(raw["msg"], raw["lap"]) if msg and str(lap).isdigit()]
        self.result = {r["driver"]: r for r in (load_classification(root, session_id) or {"rows": []})["rows"]}

    def place(self, driver: str, lap: int) -> int | None:
        order = self.order.get(lap, [])
        return order.index(driver) + 1 if driver in order else None

    def flips(self, driver: str) -> list[dict]:
        """Every car that changed sides with ours between two consecutive laps, with the cause."""
        out, pits = [], lambda d, lap: bool(self.pit_laps.get(d, set()) & {lap - 1, lap})
        for lap in range(2, self.last.get(driver, 0) + 1):
            before, now = self.order.get(lap - 1, []), self.order.get(lap, [])
            if driver not in before or driver not in now:
                continue
            ahead_before, ahead_now = before[:before.index(driver)], now[:now.index(driver)]  # in running order, so the text is stable
            for car in ahead_now:
                if car in before and car not in ahead_before:
                    cause = "both_stops" if pits(driver, lap) and pits(car, lap) else "own_stop" if pits(driver, lap) else "track"
                    out.append({"lap": lap, "car": car, "change": -1, "cause": cause})
            for car in ahead_before:
                if car in ahead_now:
                    continue
                cause = "retired" if car not in now else "both_stops" if pits(driver, lap) and pits(car, lap) else "their_stop" if pits(car, lap) else "track"
                out.append({"lap": lap, "car": car, "change": 1, "cause": cause})
        # A car on its way into the pits can cross the timing line first and be behind again a lap later: nobody passed anybody.
        after = {(f["lap"], f["car"]): f for f in out}
        for f in out:
            back = after.get((f["lap"] + 1, f["car"]))
            stopping, cause = (f["car"], "their_stop") if f["change"] < 0 else (driver, "own_stop")
            if f["cause"] == "track" and back and back["change"] == -f["change"] and back["cause"] == cause and f["lap"] in self.pit_laps.get(stopping, ()):
                f["cause"], f["line"], back["line"] = cause, True, True
        return out

    def tyre_at(self, driver: str, lap: int) -> str:
        if (driver, lap) not in self.at.index:
            return "輪胎不明"
        row = self.at.loc[(driver, lap)]
        return f"{tyre(row['compound'])}" + (f" {int(row['tyre_age'])} 圈" if np.isfinite(row["tyre_age"]) else "")

    def pace_gap(self, driver: str, other: str, lap: int) -> float | None:
        """Mean lap-time difference over the shared clean laps of the last six (positive: the other car was faster)."""
        times = []
        for car in (driver, other):
            if car not in self.clean.groups:
                return None
            laps = self.clean.get_group(car)
            times.append(laps.loc[laps["lap"].between(lap - 6, lap - 1)].set_index("lap")["lap_time_s"])
        shared = (times[0] - times[1]).dropna()
        return round(float(shared.mean()), 1) if len(shared) >= 3 else None


@lru_cache(maxsize=16)
def _race(store, session_id: str) -> Race:
    return Race(store, session_id)


def race_story(store, session_id: str, driver: str) -> dict:
    race = _race(store, session_id)
    if driver not in race.last:
        raise ValueError(f"driver_not_in_race: {driver} 沒有跑這場")
    flips, end, events = race.flips(driver), race.last[driver], []
    by_lap = defaultdict(list)
    for f in flips:
        by_lap[f["lap"]].append(f)

    def add(kind, lap, text, to=None, cars=(), **known):
        events.append({"type": kind, "lap": int(lap), "to_lap": int(to or lap), "text": text, "cars": sorted(set(cars) - {driver}), **known})

    add("start", 1, f"{driver} 用{tyre(race.at.loc[(driver, 1)]['compound']) if (driver, 1) in race.at.index else '輪胎不明'}起跑，第 1 圈結束排第 {race.place(driver, 1)}。")
    own = race.stops.get(driver, {})
    for nth, lap in enumerate(sorted(own), 1):
        before, after = race.place(driver, lap - 1), race.place(driver, lap + 1)
        flag = next((FLAGS[p["kind"]] for p in race.periods if p["start_s"] <= race.at.loc[(driver, lap)]["end_s"] <= p["end_s"]), None)
        text = f"{driver} 第 {lap} 圈進站，換下{race.tyre_at(driver, lap)}，換上{tyre(own[lap])}" + (f"（{flag}期間）" if flag else "") + "。"
        earlier = sum(any(lap - 5 <= x < lap for x in stops) for car, stops in race.stops.items() if car != driver)
        if earlier and not flag:
            text += f"之前 5 圈內有 {earlier} 台進站。"
        passed = [f["car"] for f in flips if f["lap"] in (lap, lap + 1) and f["change"] < 0 and not f.get("line")]
        if before and after:
            text += f"進站前第 {before}，出站後第 {after}，" + (f"掉 {after - before} 名" if after > before else f"進 {before - after} 名" if after < before else "名次不變") + "。"
        if passed:
            waiting = [c for c in passed if not any(x <= lap + 1 for x in race.stops.get(c, {}))]  # no new tyres at all so far, which is what the words say
            text += f"進站時被 {names(passed)}超前" + ("，當時都還沒換胎" if len(waiting) == len(passed) > 1 else "，當時還沒換胎" if len(waiting) == len(passed) else f"，其中 {len(waiting)} 台當時還沒換胎" if waiting else "") + "。"
            back = Counter(f["car"] for f in flips if f["change"] > 0 and f["cause"] == "their_stop" and not f.get("line") and lap + 1 < f["lap"] <= lap + 15 and f["car"] in passed)
            if back:
                text += f"之後 {names(list(back))}進站，又落到後面。"
        add("stop", lap, text, lap + 1, passed, before=before, after=after, compound=own[lap], nth=nth)

    for lap in sorted(race.pit_laps.get(driver, set()) - set(own)):  # through the pit lane on the same tyres, usually to serve a penalty
        before, after = race.place(driver, lap - 1), race.place(driver, lap + 1)
        if before and after and not any(p["kind"] == "RED" and p["from"] <= lap <= p["to"] for p in race.periods):
            moved = f"掉 {after - before} 名" if after > before else f"進 {before - after} 名" if after < before else "名次不變"
            add("pit", lap, f"{driver} 第 {lap} 圈開進維修道，輪胎沒換。進站前第 {before}，出站後第 {after}，{moved}。", lap + 1, before=before, after=after)

    for period in race.periods:
        if period["from"] > end:
            continue
        cars = [d for d, stops in race.stops.items() if any(period["start_s"] <= race.at.loc[(d, x)]["end_s"] <= period["end_s"] for x in stops)]
        cause = [c for lap, msg in race.messages if period["from"] - 2 <= lap <= period["from"] for c in re.findall(r"CAR \d+ \(([A-Z]{3})\) STOPPED", msg)]
        span = f"{period['from']}" + (f"–{period['to']}" if period["to"] > period["from"] else "")
        text = f"第 {span} 圈{FLAGS[period['kind']]}" + (f"，之前 {names(sorted(set(cause)))}停在賽道上" if cause else "") + "。"
        if period["kind"] != "RED":
            text += (f"期間 {len(cars)} 台進站換胎" if cars else "期間沒有車換胎") + f"，{driver} {'也有進站' if driver in cars else '沒有進站'}。"
        before, after = race.place(driver, max(period["from"] - 1, 1)), race.place(driver, min(period["to"] + 1, end))
        if before and after:
            causes = Counter()
            for f in flips:
                if max(period["from"] - 1, 1) < f["lap"] <= min(period["to"] + 1, end):
                    causes[f["cause"]] += f["change"]
            why = _parts(causes)
            text += f"{driver} 從第 {before} 變第 {after}" + (f"（{why}）" if why else "") + "。" if before != after else f"{driver} 前後都是第 {after}。"
        add("flag", period["from"], text, period["to"], cars if len(cars) <= 4 else (), flag=period["kind"], pitted=driver in cars)

    for lap, items in sorted(by_lap.items()):
        for f in items:
            if f["cause"] == "track" and not any(p["from"] <= lap < p["to"] for p in race.periods) and lap > 2:
                gap, other = race.pace_gap(driver, f["car"], lap), f["car"]
                restart = next((FLAGS[p["kind"]] for p in race.periods if p["to"] <= lap <= p["to"] + 1), None)
                text = f"第 {lap} 圈在賽道上{'被 ' + other + ' 超過' if f['change'] < 0 else '超過 ' + other}，這圈結束排第 {race.place(driver, lap)}。當時 {driver} 用{race.tyre_at(driver, lap - 1)}、{other} 用{race.tyre_at(other, lap - 1)}"
                if restart:
                    text += f"（{restart}剛結束）"
                elif gap is not None and abs(gap) >= .1:
                    text += f"，前幾圈 {other} 平均每圈{'快' if gap > 0 else '慢'} {abs(gap):.1f} 秒"
                add("pass", lap, text + "。", cars=[other])
    gained = [f for f in flips if f["cause"] in ("their_stop", "retired") and f["change"] > 0 and not f.get("line")]
    for group in _windows(gained):
        stop, out = [f["car"] for f in group if f["cause"] == "their_stop"], [f["car"] for f in group if f["cause"] == "retired"]
        # The order changes on the lap after a stop, so name the lap of the stop itself.
        when = sorted(max(race.pit_laps[f["car"]] & {f["lap"] - 1, f["lap"]}) if f["cause"] == "their_stop" else f["lap"] for f in group)
        low, high = when[0], group[-1]["lap"]
        text = f"第 {low}{f'–{when[-1]}' if when[-1] > low else ''} 圈，" + "，".join(filter(None, [f"{names(stop)}進站" if stop else "", f"{names(out)}退賽" if out else ""]))
        add("others", low, f"{text}，{driver} 因此前進 {len(group)} 名，第 {high} 圈結束排第 {race.place(driver, high)}。", high, stop + out)

    switch = defaultdict(list)
    for car, stops in race.stops.items():
        for lap, new in stops.items():
            old = race.at.loc[(car, lap)]["compound"]
            if old in DRY and new in WET or old in WET and new in DRY:
                switch[new in WET].append((lap, car))
    for wet, changes in switch.items():
        for group in _windows([{"lap": lap, "car": car} for lap, car in sorted(changes)], gap=2):
            if len(group) >= 3:
                add("weather", group[0]["lap"], f"第 {group[0]['lap']}–{group[-1]['lap']} 圈有 {len(group)} 台從{'乾胎換上雨胎' if wet else '雨胎換回乾胎'}。", group[-1]["lap"])

    for lap, msg in race.messages:
        if f"({driver})" not in msg or lap > end + 1:
            continue
        offence = next((zh for en, zh in OFFENCES.items() if en in msg), None)
        penalty = re.search(r"(\d+) SECOND (TIME|STOP)", msg)
        if penalty and "PENALTY SERVED" not in msg:
            add("official", lap, f"第 {lap} 圈賽會判 {driver} 加罰 {penalty[1]} 秒" + (f"，原因是{offence}" if offence else "") + "。")
        elif "DRIVE THROUGH" in msg and "PENALTY" in msg and "SERVED" not in msg:
            add("official", lap, f"第 {lap} 圈賽會判 {driver} 通過維修道的處罰" + (f"，原因是{offence}" if offence else "") + "。")
        elif "PENALTY SERVED" in msg:
            add("official", lap, f"第 {lap} 圈 {driver} 完成處罰。")
        elif re.search(rf"CAR \d+ \({driver}\) (STOPPED|SPUN|OFF TRACK)", msg):
            add("official", lap, f"第 {lap} 圈賽會訊息：{driver} " + ("停在賽道上" if "STOPPED" in msg else "打滑後繼續" if "SPUN" in msg else "衝出賽道後繼續") + "。")
        elif "CAUSING A COLLISION" in msg and "NOTED" in msg:
            others = sorted(set(re.findall(r"\(([A-Z]{3})\)", msg)) - {driver})
            add("official", lap, f"第 {lap} 圈賽會記錄 {driver}" + (f" 和 {names(others).strip()}" if others else "") + " 有碰撞事件。", cars=others)

    official = race.result.get(driver)
    crossed = race.place(driver, end)
    if official:
        if official["position"] is None or not official["finished"]:
            add("finish", end, f"{driver} 跑完第 {end} 圈後沒有完賽（官方：{official['status']}）。資料沒有記錄原因。" if official["position_text"] not in {"DQ", "DSQ"} else f"{driver} 賽後被取消資格。", place=None, finished=False)
        else:
            text = f"{driver} 官方名次第 {official['position']}。"
            if end == race.total and crossed and crossed != official["position"]:
                text = f"{driver} 第 {crossed} 個衝線，官方名次第 {official['position']}（賽後調整）。"
            places = [p for lap in range(1, end + 1) if (p := race.place(driver, lap))]
            before = next((p for p in reversed(places) if p != official["position"]), None)  # the place before it last changed to the final one
            add("finish", end, text, place=int(official["position"]), finished=True, came=None if before is None or places[-1] != official["position"] else "up" if before > official["position"] else "down")
    order = {"start": 0, "flag": 1, "weather": 2, "official": 3, "stop": 4, "pit": 4, "others": 5, "pass": 6, "finish": 9}
    events.sort(key=lambda e: (e["lap"], order[e["type"]]))
    for index, event in enumerate(events, 1):
        event["id"] = f"e{index}"
    return {"session_id": session_id, "driver": driver, "mode": "hindsight_review", "total_laps": race.total, "last_lap": end, "events": events, "rain": race.rain, "flags": [{"kind": p["kind"], "lap": p["from"]} for p in race.periods],
            "places": [race.place(driver, lap) for lap in range(1, end + 1)], "changes": flips}


def _windows(items: list[dict], gap: int = 3) -> list[list[dict]]:
    """Consecutive items whose laps are at most `gap` apart."""
    groups: list[list[dict]] = []
    for item in items:
        if groups and item["lap"] - groups[-1][-1]["lap"] <= gap and item["lap"] - groups[-1][0]["lap"] <= 8:
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def _parts(causes: dict) -> str:
    return "、".join(f"{CAUSES[k]}{'進' if causes[k] > 0 else '掉'} {abs(causes[k])} 名" for k in CAUSES if causes.get(k))


def balance(story: dict, first: int, last: int) -> dict:
    """Place change between two laps of a story, split exactly by cause."""
    first, last = max(1, first), min(last, story["last_lap"])
    begin, finish = story["places"][first - 1], story["places"][last - 1]
    parts = Counter()
    for change in story["changes"]:
        if first < change["lap"] <= last:
            parts[change["cause"]] += change["change"]
    return {"from_lap": first, "to_lap": last, "place_from": begin, "place_to": finish, "change": None if begin is None or finish is None else begin - finish,
            "parts": {k: parts[k] for k in CAUSES if parts[k]}}


def balance_text(b: dict, driver: str) -> str | None:
    if b["change"] is None or b["from_lap"] >= b["to_lap"]:
        return None
    parts = _parts(b["parts"])
    moved = "名次不變" if b["change"] == 0 else f"{'進' if b['change'] > 0 else '掉'} {abs(b['change'])} 名"
    return f"{driver} 第 {b['from_lap']} 圈排第 {b['place_from']}，第 {b['to_lap']} 圈排第 {b['place_to']}，{moved}" + (f"（{parts}）" if parts else "") + "。"
