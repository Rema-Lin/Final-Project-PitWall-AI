"""Relations in a sentence about a race: who, which way, and with whom.

Events and sentences are read by the same patterns, so a sentence can only repeat a relation that its event has.
Shared words and numbers are not enough: "NOR 有 50 圈排在 PIA 前面" uses every one of the event that says the opposite.
"""
from __future__ import annotations

import re

from agents.assistant_parse import DIGITS, tidy
from data_pipeline.names import DRIVERS

ONE = r"(?<![a-z])([a-z]{3})(?![a-z])"
LIST = r"(?<![a-z])([a-z]{3}(?![a-z])(?:\s*[、和與及跟]\s*[a-z]{3}(?![a-z]))*)"
LAP = r"第\s*(\d+)\s*圈"
PLACE = r"第\s*(\d+)(?!\d|\s*[圈次停個]|\s*[–\-~到至]\s*第?\s*\d+\s*圈|\s*、\s*\d)"
TYRE = r"(半雨胎|全雨胎|雨胎|乾胎|中性胎|軟胎|硬胎)"
STOPS = r"(?:進站|停站|換胎)"
ABSENT = r"(?:沒有?|未|無)(?:出現|發生|出|有|下|任何|\s)*(虛安|安全車|紅旗|雨(?!胎))"  # "no red flag in this race"
NOT = r"(?:不是|沒有?|未|並非|不)\s*(?:再|曾|從|在|有|被|能|[a-z]{3}|\s)*$"
SUBJECTS = r"(?<![a-z])[a-z]{3}(?![a-z])|\d+\s*[台輛]|(?:好幾|多|幾|數)\s*[台輛]|對手|其他車|有車|自己"
# Names behind these words are objects or causes, never the subject of the next verb.
OBJECTS = (rf"(?:被|遭)\s*{LIST}", rf"讓\s*{LIST}[^,]{{0,6}}超", rf"(?:超[過越車前]了?|追過|領先|落後|輸給|輸了?|擊敗|勝過|贏過|贏了?)\s*{LIST}",
           rf"(?:排|跑|落|掉|回|衝|在|到)+\s*{LIST}\s*的?[前後][面方頭]", rf"(?:因為?|由於|隨著|趁著?|待|等|靠)\s*{LIST}")
cars = lambda text: re.findall(ONE, text)


def number(word: str) -> int:
    if "十" not in word:
        return int("".join(str(DIGITS[c]) for c in word))
    tens, ones = word.split("十")
    return (DIGITS[tens] if tens else 1) * 10 + (DIGITS[ones] if ones else 0)


def normal(text: str, driver: str) -> str:
    """Half-width, digits, a code for every driver name, and our driver for "he"."""
    text = tidy(text)
    for code, words in DRIVERS.items():
        for word in words:
            text = text.replace(word, f" {code.lower()} ") if word in text else text
    text = re.sub(r"第\s*([一二三四五六七八九十]+)", lambda m: f"第 {number(m[1])}", text)
    text = re.sub(r"(\d\s*名)\s*、", r"\1,", text)  # 自己進站掉 7 名、對手進站進 3 名: two statements
    return re.sub(r"(?<!其)他(?!們)", f" {driver.lower()} ", text.replace("虛擬安全車", "虛安").replace("vsc", "虛安"))


class _Clause:
    def __init__(self, text: str, who: str, me: str, after_stop: bool):
        self.text, self.bare, self.who, self.me, self.after_stop, self.found = text, text, who, me, after_stop, set()
        for pattern in OBJECTS:
            self.bare = re.sub(pattern, lambda m: re.sub(r"[a-z]", "·", m[0]), self.bare)

    def put(self, at: int, *relation) -> None:
        self.found.add(("not", relation) if re.search(NOT, self.text[:at]) else relation)

    def subject(self, at: int, start: int = 0) -> str:
        """The nearest subject before a position; "#" is a group of unnamed cars."""
        seen = re.findall(SUBJECTS, self.bare[start:at])
        while seen and seen[-1] == "自己":
            seen = [s for s in seen[:-1] if re.match("[a-z]", s)] or [self.who]
        return self.who if not seen else seen[-1] if re.match("[a-z]", seen[-1]) else "#"

    def cause(self, at: int, up: bool) -> tuple[str | None, int]:
        """What the clause gives as the way places were won or lost, and where that phrase ends."""
        for m in reversed(list(re.finditer(rf"{STOPS}|出站|退賽|賽道上", self.text[:at]))):
            if re.search(r"(?:沒有?|未|不)\s*$", self.text[:m.start()]):
                continue
            if m[0] in ("退賽", "賽道上"):
                return {"退賽": "retired", "賽道上": "track"}[m[0]], m.end()
            if re.search(r"2\s*台都\s*$", self.text[:m.start()]):
                return "both_stops", m.end()
            who = self.subject(m.start())  # "LEC 進站掉 2 名" is LEC's own stop, "LEC 進站後前進 2 名" is a stop of another car
            return "own_stop" if who == self.me or who != "#" and not up else "their_stop", m.end()
        return None, 0

    def owner(self, at: int, up: bool, why: str | None, end: int) -> str:
        """Whose place changed: "LEC 進站後前進 2 名" is about our car, not about LEC."""
        if up and why in ("their_stop", "retired", "both_stops"):
            return self.subject(at, end) if re.search(SUBJECTS, self.bare[end:at]) else self.me
        who = self.subject(at)
        return self.me if up and self.after_stop and who == self.who and not cars(self.bare[:at]) else who

    def read(self) -> tuple[str, bool]:
        t, put, placed = self.text, self.put, set()
        for m in re.finditer(r"(?:(前進|進步|追回|回升|上升|推進|升|賺|進)|(掉|損失|少|退|跌|丟))了?\s*(\d+)\s*個?[名位]", t):
            why, end = self.cause(m.start(), bool(m[1]))
            put(m.start(), "moves", self.owner(m.start(), bool(m[1]), why, end), 1 if m[1] else -1, int(m[3]), why)
        for m in re.finditer(rf"(?:(掉|跌|退(?!賽)|落(?!後)|滑)|(升|進(?!站|行)|追|爬|回|衝))[^,\da-z第]{{0,3}}{PLACE}", t):
            put(m.start(), "reaches", self.owner(m.start(), bool(m[2]), *self.cause(m.start(), bool(m[2]))), "down" if m[1] else "up", int(m[3]))
            placed.add(m.start(3))
        for m in re.finditer(rf"{PLACE}\s*名?[^,\d第]{{0,10}}?(?:掉|跌|退|落|滑|升|進(?!站)|追|爬|衝|變|回|到|至)[^,\d第]{{0,4}}{PLACE}", t):
            put(m.start(), "from", self.subject(m.start()), int(m[1]), int(m[2]))
            placed |= {m.start(1), m.start(2)}
        for m in re.finditer(rf"{LAP}(?:結束|時|後|還|就|仍|已經?|是|在|以|排|位居|跑|{ONE}|\s)*?{PLACE}", t):
            put(m.start(), "place_at", m[2] or self.subject(m.start()), int(m[1]), int(m[3]))
            placed.add(m.start(3))
        for m in re.finditer(PLACE, t):
            if m.start(1) not in placed:
                put(m.start(), "at", self.subject(m.start()), int(m[1]))
        self._tyres()
        self._order()
        self._stops()
        for m in re.finditer(r"被罰|受罰|加罰|處罰|判罰|罰時|違規", t):
            put(m.start(), "penalised", self.subject(m.start()))
        for m in re.finditer(r"每圈[^,]{0,4}?(快|慢)", t):
            put(m.start(), "pace", self.subject(m.start()), m[1])
        for m in re.finditer(r"名次[^,]{0,3}(?:不變|沒有?變|維持|保持)|維持|保持|守住|仍|前後都是|(沒有?掉名次)", t):
            self.found.add(("no_loss" if m[1] else "same", self.subject(m.start())))
        if re.search(rf"(?:起跑|起步|發車|出發)[^,\d第]{{0,6}}{PLACE}|{PLACE}[^,\d第]{{0,3}}(?:起跑|起步|發車|出發)", t):
            self.found.add(("grid",))  # starting positions are not in the data
        self.found |= {("none", m[1]) for m in re.finditer(ABSENT, t)}
        if re.search(r"整場|全場|整個比賽", t):
            self.found.add(("whole",))
        named = cars(self.bare)
        only_a_stop = bool(re.search(rf"{ONE}[^,a-z]{{0,16}}(?:進站|退賽|停站)[^,a-z]{{0,3}}$", self.bare))
        return (named[-1], only_a_stop) if named else (self.who, self.after_stop)

    def _tyres(self) -> None:
        rest = self.text
        for kind, pattern in (("on", rf"換(?:上|成|到|為|回|了|的是|\s)*(?:新的?|1\s*套)?\s*{TYRE}"), ("off", rf"(?:換下|換掉|卸下|從)[^,換]{{0,12}}?{TYRE}")):
            for m in list(re.finditer(pattern, rest)):
                self.put(m.start(), kind, self.subject(m.start()), m[1])
                rest = rest[:m.start()] + "·" * len(m[0]) + rest[m.end():]
        for m in re.finditer(TYRE, rest):
            self.put(m.start(), "uses", self.subject(m.start()), m[1])
        counts = re.sub(r"第\s*\d+(?:\s*圈?\s*[–\-~到至、和與及]\s*第?\s*\d+)*\s*[圈名次停個位]?", lambda m: "·" * len(m[0]), self.text)
        for m in re.finditer(r"(?<![\d.])(\d+)\s*圈", counts):
            self.found.add(("laps", self.subject(m.start()), int(m[1])))

    def _order(self) -> None:
        t, put = self.text, self.put
        for m in re.finditer(rf"(?:被|遭|讓)\s*{LIST}[^,第]{{0,12}}?(?:超|追過|搶)", t):
            for car in cars(m[1]):
                put(m.start(), "passes", car, self.subject(m.start()))
        for m in re.finditer(r"被[^,第]{0,60}?超", t):
            put(m.start(), "passed_over", self.subject(m.start()))
            t = t[:m.start()] + "·" * len(m[0]) + t[m.end():]
        for kind, pattern, theirs in (("passes", r"超[過越車前]了?|追過", False), ("ahead", r"領先", False), ("ahead", r"落後", True), ("beats", r"擊敗|贏過|勝過|贏了?", False), ("beats", r"輸給|輸了?", True)):
            for m in re.finditer(rf"(?:{pattern})\s*{LIST}", t):  # "beats" is about the result, "ahead" about some laps
                for car in cars(m[1]):
                    put(m.start(), kind, *((car, self.subject(m.start())) if theirs else (self.subject(m.start()), car)))
        for m in re.finditer(rf"(?:排|跑|落|掉|回|衝|在|到)+\s*{LIST}\s*的?([前後])[面方頭]", t):
            for car in cars(m[1]):
                put(m.start(), "ahead", *((self.subject(m.start()), car) if m[2] == "前" else (car, self.subject(m.start()))))
        for m in re.finditer(rf"([前後])[面方頭]\s*(?:還|就)?(?:有|是|排)[^,a-z]{{0,8}}{LIST}", t):
            for car in cars(m[2]):
                put(m.start(), "ahead", *((car, self.subject(m.start())) if m[1] == "前" else (self.subject(m.start()), car)))

    def _stops(self) -> None:
        t, covered = self.text, set()
        for m in re.finditer(rf"{LIST}([^,a-z超]{{0,16}}?)({STOPS}|退賽|沒有?完賽|未完賽|沒跑完)", t):
            covered.add(m.start(3))
            for car in cars(m[1]):
                self.found.add(("out", car) if not re.match(STOPS, m[3]) else ("stays" if re.search(r"沒|未|不", m[2]) else "pits", car))
        for m in re.finditer(rf"{STOPS}|退賽|沒有?完賽|未完賽|沒跑完", t):
            who = self.subject(m.start())
            if m.start() in covered or who == "#":
                continue
            still = re.search(r"(?:沒有?|未|不)[^,]{0,2}$", t[:m.start()])
            if not re.match(STOPS, m[0]):
                self.put(m.start(), "out", who)
            elif still and re.search(r"當時|這時|都|他們", t[:m.start()]) and not cars(self.bare[:m.start()]):
                self.found.add(("others_stay",))
            else:
                self.found.add(("stays" if still else "pits", who))
        for m in re.finditer(rf"第\s*\d+\s*圈?(?:\s*[、和與及]\s*第?\s*\d+\s*圈?)*([^,第]{{0,16}}?){STOPS}", t):
            between = m[1]
            if re.search(r"沒|未|不|超|台|對手|有車", between) or "圈" not in t[m.start():m.start(1)] or re.match(r"\s*[–\-~到至]", between):
                continue
            for lap in re.findall(r"\d+", t[m.start():m.start(1)]):
                for car in cars(between) or [self.subject(m.start())]:
                    self.found.add(("stop_lap", car, int(lap)))
        for m in re.finditer(rf"(\d+)\s*[台輛]車?([^,a-z\d]{{0,8}}?)({STOPS}|退賽|超)", t):
            kind = {"退賽": "out", "超": "passed"}.get(m[3]) or ("stays" if re.search(r"沒|未|不", m[2]) else "pits")
            self.found.add(("count", kind, int(m[1])))
        for m in re.finditer(rf"(?:好幾|多|幾|數)\s*[台輛](?:車手?)?([^,a-z\d]{{0,8}}?)({STOPS}|退賽|超)", t):
            self.found.add(("many", {"退賽": "out", "超": "passed"}.get(m[2]) or ("stays" if re.search(r"沒|未|不", m[1]) else "pits")))


def read(text: str, driver: str, carry: tuple[str, bool] | None = None) -> tuple[set[tuple], tuple[str, bool]]:
    """(relations, subject to carry on). A clause without a name is about `carry`; without one, about our driver."""
    me, out = driver.lower(), set()
    now = carry or (me, False)
    for part in re.split(r"[,。;!?()]", normal(text, driver)):
        if part.strip():
            clause = _Clause(part, now[0], me, now[1])
            after = clause.read()
            out |= clause.found
            now = after if carry is not None else (me, False)
    return out, now


def of_event(fact: dict, driver: str, total_laps: int) -> set[tuple]:
    """Every relation one event states, with what follows directly from it."""
    me, kind = driver.lower(), fact["type"]
    text = normal(re.sub(r"[，,]?\s*(?:而)?(?:不是|並非)[^，,。；;]*", "", fact["text"]), driver)
    out, others = read(text, driver)[0], [c.lower() for c in fact["cars"]]
    step = lambda a, b: {("from", me, a, b)} | (set() if a == b else {("reaches", me, "up" if b < a else "down", b), ("moves", me, 1 if b < a else -1, abs(a - b), None)})
    for pattern in (r"進站前第 (\d+),出站後第 (\d+)", r"從第 (\d+) 變第 (\d+)", r"圈排第 (\d+),第 \d+ 圈排第 (\d+)"):
        for a, b in re.findall(pattern, text):
            out |= step(int(a), int(b))
    ends = re.search(r"圈結束排第 (\d+)", text)
    if ends and kind in ("pass", "others"):
        out |= {("reaches", me, "down" if ("passed_over", me) in out else "up", int(ends[1])), ("place_at", me, fact["to_lap"], int(ends[1]))}
    if kind == "finish":
        out |= {("place_at", me, fact["lap"], int(p)) for p in re.findall(r"名次第 (\d+)", text)}
        if fact.get("came"):  # which way it last moved, so "back to third at the finish" can be checked
            out |= {("reaches", me, fact["came"], int(p)) for p in re.findall(r"名次第 (\d+)", text)}
    if kind == "correction" and "沒有從" in text:  # names places only to say that they never happened
        out = {r for r in out if r[0] != "at"}
    elif kind != "pair":
        out |= {("at", me, int(p)) for p in re.findall(PLACE, text)} - {("at", me, r[2]) for r in out if r[0] == "at" and r[1] != me}
    stopped, retired = ([r[1] for r in out if r[0] == k and r[1] != me] for k in ("pits", "out"))
    passed = [r[1] for r in out if r[0] == "passes" and r[2] == me]
    nets = [r for r in out if r[0] == "moves" and r[4] is None]
    if kind == "stop":
        out |= {(*r[:4], "own_stop") for r in nets} | {("count", "passed", max(len(passed), *(int(n) for n in re.findall(r"等 (\d+) 台", text)), 0))}
        back = re.search(rf"之後 {LIST}[^,]*進站,又落到後面", text)
        out |= {("ahead", me, c) for c in cars(back[1])} | {("count", "pits", len(cars(back[1])))} if back else set()
        if re.search(r"當時都?還沒換胎", text) and not re.search(r"其中 \d+ 台", text):
            out |= {("stays", c) for c in passed} | {("others_stay",), ("count", "stays", len(others))}
    if kind == "pit":
        out |= {(*r[:4], "own_stop") for r in nets} | {("stop_lap", me, fact["lap"])}
    if kind == "others":
        out |= {("count", "pits", len(stopped)), ("count", "out", len(retired))}
        out |= {(*r[:4], "retired" if not stopped else "their_stop") for r in nets if not (stopped and retired)}
        single = re.match(r"\s*第 (\d+) 圈", text)  # a range does not say who stopped on which lap
        out |= {("stop_lap", c, int(single[1])) for c in stopped} if single else set()
    if kind == "pair":
        both = [me, *others]
        out |= {("laps", c, r[2]) for r in out if r[0] == "laps" and r[1] == "#" for c in both} | {("whole",)}
    if kind in ("pair", "correction"):  # the final results of two cars
        placed = {r[1]: r[2] for r in out if r[0] == "at"} | {c: 99 for c in re.findall(rf"{ONE}\s*(?:沒有完賽|被取消資格)", text)}
        won = {(a, b) for a in placed for b in placed if placed[a] < placed[b]}
        out |= {("ahead", *x) for x in won if kind == "pair"} | {("beats", *x) for x in won} | {("not", ("beats", b, a)) for a, b in won}
    if fact["lap"] <= 1 and fact["to_lap"] >= total_laps:
        out.add(("whole",))
    for r in list(out):
        if r[0] == "passes":
            out |= {("ahead", *r[1:]), ("passed_over", r[2])}
        elif r[0] == "count" and r[2] >= 3:
            out.add(("many", r[1]))
        elif r[0] == "same" or r[0] == "moves" and r[2] > 0 and r[4] is None:
            out.add(("no_loss", r[1]))
        elif r[0] == "pace":  # "PIA 0.4 faster" is "NOR 0.4 slower"
            out |= {("pace", c, "慢" if r[2] == "快" else "快") for c in (others[:1] if r[1] == me else [me])}
        elif r[0] in ("on", "off", "uses"):
            family = "雨胎" if "雨" in r[2] else "乾胎"
            out |= {("uses", r[1], r[2]), ("uses", r[1], family), (r[0], r[1], family)}
    return out


def unsupported(said: set[tuple], have: set[tuple], fact: dict, driver: str) -> list[tuple]:
    """Relations of a sentence that this event does not have."""
    everyone = [driver.lower(), *(c.lower() for c in fact["cars"])]

    def backed(r) -> bool:
        if r in have:
            return True
        if r[0] in ("uses", "laps") and r[1] == "#":  # "both on medium tyres"
            return all((r[0], c, r[2]) in have for c in everyone)
        return False
    return sorted((r for r in said if not backed(r)), key=str)


COUNTED = {"pits": "進站", "stays": "還沒進站", "out": "退賽", "passed": "超過我方"}
WORDING = {
    "moves": lambda c, sign, n, why: f"{c} {'前進' if sign > 0 else '掉'} {n} 名", "reaches": lambda c, way, p: f"{c} {'升' if way == 'up' else '掉'}到第 {p}", "from": lambda c, a, b: f"{c} 從第 {a} 到第 {b}",
    "at": lambda c, p: f"{c} 排第 {p}", "place_at": lambda c, lap, p: f"{c} 第 {lap} 圈排第 {p}", "on": lambda c, x: f"{c} 換上{x}", "off": lambda c, x: f"{c} 換下{x}", "uses": lambda c, x: f"{c} 用{x}", "laps": lambda c, n: f"{c} {n} 圈",
    "passes": lambda a, b: f"{a} 超過 {b}", "ahead": lambda a, b: f"{a} 在 {b} 前面", "beats": lambda a, b: f"{a} 贏過 {b}", "passed_over": lambda c: f"{c} 被超過", "pits": lambda c: f"{c} 進站", "stays": lambda c: f"{c} 沒進站", "others_stay": lambda: "對手都還沒換胎",
    "stop_lap": lambda c, lap: f"{c} 第 {lap} 圈進站", "out": lambda c: f"{c} 退賽", "penalised": lambda c: f"{c} 被罰", "pace": lambda c, way: f"{c} 每圈{way}", "same": lambda c: f"{c} 名次不變", "no_loss": lambda c: f"{c} 沒掉名次",
    "none": lambda x: f"沒有{x.replace('虛安', '虛擬安全車')}", "whole": lambda: "整場", "grid": lambda: "起跑排位", "count": lambda kind, n: f"{n} 台{COUNTED[kind]}", "many": lambda kind: f"多台{COUNTED[kind]}"}


def describe(relation: tuple) -> str:
    """A relation in plain words, for the note that goes back to the model."""
    if relation[0] == "not":
        return "沒有「" + describe(relation[1]) + "」"
    return WORDING[relation[0]](*("幾台車" if x == "#" else x.upper() if isinstance(x, str) and re.fullmatch("[a-z]{3}", x) else x for x in relation[1:]))
