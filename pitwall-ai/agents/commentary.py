"""Post-race "why" answers: which laps the question is about, what it got wrong, and a check for every written sentence.

The events come from data_pipeline/race_story.py. A language model may only rephrase them: a sentence is
kept when it names its events and every lap, place, number, driver, tyre and flag in it is in those events.
"""
from __future__ import annotations

from functools import lru_cache
import re

from agents.assistant_parse import COMPOUNDS, tidy
from agents.claims import ABSENT, cars, describe, normal, number, of_event, read, unsupported
from data_pipeline.names import DRIVERS, FLAGS, TYRES
from data_pipeline.race_story import balance, balance_text

MAX_EVENTS, MAX_SENTENCES, MAX_LENGTH = 8, 3, 90
NO_REASON = "車隊當時為什麼這樣決定，資料沒有紀錄；下面是當時的狀況。"
NO_CAUSE = "資料沒有失誤或故障的原因，只有下面這些紀錄。"
NO_GRID = "資料沒有起跑排位，只有每圈結束的名次。"
PENALTY = r"罰|處分|違規|偷跑|超速"
INCIDENT = r"撞|碰撞|事故|打滑|衝出|停在賽道"


# ---------------------------------------------------------------------------- what the question is about
def _flag_asked(q: str) -> str | None:
    return "RED" if "紅旗" in q else "VSC" if re.search("虛擬安全車|vsc", q) else "SC" if "安全車" in q else None


def _never_out(q: str, story: dict) -> str | None:
    """A flag or rain the question speaks of that this race, or this car's part of it, did not have."""
    end, kind = story["last_lap"], _flag_asked(q)
    said_absent = re.search(r"(?:沒有?|未)(?:出|有|下|發生|出現|任何|\s)*(?:虛擬|安全車|vsc|紅旗|雨)", q)
    if said_absent:
        return None
    if kind and not any(f["kind"] == kind and f["lap"] <= end for f in story["flags"]):
        late = next((f["lap"] for f in story["flags"] if f["kind"] == kind), None)
        if late:
            return f"紀錄上{FLAGS[kind]}在第 {late} 圈才出現，{story['driver']} 只跑到第 {end} 圈。"
        others = [FLAGS[k] for k in ("SC", "VSC", "RED") if any(f["kind"] == k and f["lap"] <= end for f in story["flags"])]
        return f"紀錄上這場沒有{FLAGS[kind]}" + (f"，只有{'和'.join(others)}" if others else "") + "。"
    if re.search(r"雨(?!胎)", q) and not story["rain"]:
        return "紀錄上這場沒有下雨。"
    return None


def _near(items: list[dict], lap: int | None) -> dict | None:
    """The last one up to the lap on screen, otherwise the first one after it."""
    if not items:
        return None
    before = [e for e in items if lap is None or e["lap"] <= lap + 1]
    return before[-1] if before else items[0]


LAP_SPAN = r"第?\s*(\d+)\s*圈?\s*(?:到|至|~|-|–)\s*第?\s*(\d+)\s*圈"


def _window(q: str, story: dict, lap: int | None, other: str | None) -> tuple[int, int, str]:
    events, end, places = story["events"], story["last_lap"], story["places"]
    of = lambda *kinds: [e for e in events if e["type"] in kinds]
    span = re.search(LAP_SPAN, q)
    if span:
        first, last = sorted((int(span[1]), int(span[2])))
        return max(1, min(first, end - 2)), max(1, min(last, end)), "laps"
    stops, single = of("stop", "pit"), re.search(r"第\s*(\d+)\s*圈", q)
    if single:
        at = min(int(single[1]), end)
        stop = min(stops, key=lambda e: abs(e["lap"] - at), default=None)
        return (stop["lap"] - 1, stop["lap"] + 1, "stop") if stop and abs(stop["lap"] - at) <= 1 else (max(1, at - 2), min(end, at + 2), "laps")
    lost_lead = _lost_lead(q, places, lap) if not other else None
    if lost_lead and lost_lead < end:
        stop = next((e for e in stops if lost_lead <= e["lap"] <= lost_lead + 1), None)
        return (max(1, stop["lap"] - 1), min(end, stop["lap"] + 1), "stop") if stop else (max(1, lost_lead - 1), min(end, lost_lead + 3), "laps")
    at_stop = stops and re.search(r"進站|出站|換胎|換(?:上|成|完|個)?[^,。?]{0,4}胎|那?1?停", q)
    if other and not at_stop:
        shared = [e["lap"] for e in events if other in e["cars"]]
        if shared:
            return max(1, min(shared) - 1), min(end, max(shared) + 1), "other"
    place = re.search(r"(?:掉|跌|退|落|滑|升|追|爬|衝|進|跑|跳)[^,。?第]{0,3}(?:到|至)?\s*第\s*(\d+)(?!\d|\s*圈)", q)
    later = place and int(place[1]) not in places[:6]  # "started last, how did it get to seventh" is about the race, like "started tenth and still won"
    if re.search(r"(?<!重新)(?:起跑|開局|開場|發車|1?開始)|頭幾圈", q) and not later and not re.search(r"贏|奪冠|冠軍|勝利|獲勝|頒獎台", q):
        return 1, min(6, end), "start"
    if re.search(r"安全車|vsc|紅旗", q):
        exact = [e for e in of("flag") if e["flag"] == _flag_asked(q)]
        flag = _near(exact if _flag_asked(q) != "SC" or any(lap is None or e["lap"] <= lap + 1 for e in exact) else of("flag"), lap)  # people call a virtual one 安全車 too
        if flag:
            return max(1, flag["lap"] - 1), min(end, flag["to_lap"] + 1), "flag"
    rain = _near([e for e in of("weather") if e["lap"] <= end], lap) if "雨" in q else None
    if rain:
        return max(1, rain["lap"] - 1), min(end, rain["to_lap"] + 1), "weather"
    if at_stop:
        nth, real = re.search(r"第\s*(\d)\s*(?:次|停)", q), of("stop") or stops
        stop = real[-1] if "最後" in q else real[int(nth[1]) - 1] if nth and int(nth[1]) <= len(real) else _near(stops, lap)
        return max(1, stop["lap"] - 1), min(end, stop["lap"] + 1), "stop"
    closing = re.search(r"最後[這那]?\s*(\d+|幾)\s*圈", q)
    if closing:
        return max(1, end - (int(closing[1]) if closing[1].isdigit() else 10)), end, "laps"  # from the lap before, so a change on the first of them counts
    if re.search(r"最後|最終|完賽|結果", q):  # about the result, so the whole race
        return 1, end, "race"
    move = _from_to(q)
    if move:
        spans = [(max(i for i in range(j) if places[i] == move[0]), j) for j in range(1, len(places)) if places[j] == move[1] and move[0] in places[:j]]
        if spans:  # the shortest stretch between the two places, nearest to the lap on screen
            a, b = (x + 1 for x in min(spans, key=lambda s: (s[1] - s[0], abs(s[1] + 1 - (lap or 0)))))
            stop = next((e for e in stops if a <= e["lap"] <= b), None)
            return (max(1, stop["lap"] - 1), min(end, stop["lap"] + 1), "stop") if stop and b - a <= 3 else (a, b, "place")
    if place and int(place[1]) in places[1:]:
        arrived = [i + 1 for i in range(1, len(places)) if places[i] == int(place[1]) and places[i - 1] != int(place[1])]
        if arrived:
            at = min(arrived, key=lambda x: abs(x - (lap or 0)))
            return max(1, at - 10), at, "place"
    if lap and re.search(r"(?:那|這)[次時個一][^,。?]{0,4}(?:之後|以後)|後來|接下來", q):  # what followed the lap on screen
        return max(1, min(lap, end) - 1), end, "laps"
    return 1, end, "race"


LOST_LEAD = r"(?:領先|第\s*1(?!\d|\s*[圈次停]))[^,。]{0,14}(?:沒了|不見|飛了|丟|被搶|搶走|保不住|沒守住)"


def _lost_lead(q: str, places: list, lap: int | None) -> int | None:
    """"Wasn't he leading? Where did it go": the last lap in front, up to the lap on screen."""
    if not re.search(LOST_LEAD, q):
        return None
    led = [i for i, p in enumerate(places, 1) if p == 1]
    return next((i for i in reversed(led) if lap is None or i <= lap), led[0] if led else None)


def _from_to(q: str) -> tuple[int, int] | None:
    found = re.search(r"從\s*第?\s*(\d+)\s*(?:名|位)?(?!\s*圈)[^,。?\d]{0,6}(?:到|至|成|變|剩)[^,。?\d]{0,2}第?\s*(\d+)(?!\d|\s*圈)", q)
    return (int(found[1]), int(found[2])) if found and found[1] != found[2] else None


def _corrections(q: str, story: dict, first: int, last: int, scope: str, rival: dict | None = None) -> list[str]:
    """Things the question takes for granted that the record says otherwise."""
    out, events = [], [e for e in story["events"] if first <= e["lap"] <= last]
    stop = next((e for e in events if e["type"] == "stop"), None)
    if scope == "stop" and stop and stop["before"] and stop["after"]:
        change = stop["before"] - stop["after"]
    else:
        change = balance(story, first, last)["change"]
    lost, gained = re.search(r"(?:掉|丟|少|損失)了?[^,。?第\d]{0,3}(\d+)\s*名", q), re.search(r"(?:進步|前進|追回|追|升|超)了?[^,。?第\d]{0,3}(\d+)\s*(?:名|台)", q)
    said = -int(lost[1]) if lost else int(gained[1]) if gained else None
    never_ahead = None
    if rival and re.search(r"讓給|讓出|丟給|送給|搶走|輸給|被[^,。?]{0,8}[超過]|超[過了]*他|前面|前頭", q):
        a, b = story["places"], rival["places"]
        inside = range(first - 1, min(last, len(a), len(b)))
        if not any(a[i] and b[i] and b[i] < a[i] for i in range(min(len(a), len(b)))):
            never_ahead = f"紀錄上 {rival['driver']} 沒有排到 {story['driver']} 前面。"
        elif scope == "stop" and not any(a[i] and b[i] and b[i] < a[i] for i in inside):
            never_ahead = f"紀錄上這次進站 {rival['driver']} 沒有排到 {story['driver']} 前面。"
    actual = lambda c: "名次沒有變" if c == 0 else f"{'進' if c > 0 else '掉'} {abs(c)} 名"
    when = "" if scope in ("stop", "race") else f"第 {first} 到第 {last} 圈"  # only these laps were checked, so the sentence says so
    instead = lambda wrong: f"紀錄上{when}名次沒有變。" if change == 0 else f"紀錄上{when}{wrong}，是{actual(change)}。"
    asked = re.search(r"(?:掉|進|進步|前進|追|升)了?(?:幾|多少)", q)  # "掉幾名" asks, it does not claim
    checked = change is not None and said is None and not asked and scope in ("stop", "flag", "laps", "weather")
    asked_laps = [int(n) for n in (re.search(LAP_SPAN, q) or re.search(r"第\s*(\d+)\s*圈", q) or re.match("", "")).groups()]
    if asked_laps and min(asked_laps) > story["last_lap"]:
        out.append(f"紀錄上 {story['driver']} 只跑到第 {story['last_lap']} 圈。")
    never_out = _never_out(q, story)
    if never_out:
        out.append(never_out)
    if not rival and re.search(LOST_LEAD, q):
        lead, kind = _lost_lead(q, story["places"], None), _flag_asked(q)
        if lead is None:
            out.append(f"紀錄上 {story['driver']} 每一圈結束時都沒有排第 1。")
        elif kind and not never_out and (late := next((f["lap"] for f in story["flags"] if f["kind"] == kind and f["lap"] >= last), None)) and not any(f["kind"] == kind and f["lap"] <= last for f in story["flags"]):
            out.append(f"紀錄上{FLAGS[kind]}第 {late} 圈才出現，在那之前就不是第 1 了。")
    if scope == "start":  # places lost before the end of lap 1 are not on record, so the claim itself is not called wrong
        kept = re.search(r"(?:沒有?|不)(?:再)?掉", q)
        down, up = not kept and re.search(r"掉|損失|落後|退步|跌", q), re.search(r"進步|往前|前進|追上|追回|升|衝", q)
        if change is not None and (said is not None and said != change or said is None and not asked and (down and change >= 0 or up and change <= 0)):
            out.append(f"紀錄上第 1 到第 {last} 圈{actual(change)}；起跑到第 1 圈結束之間沒有資料。")
    elif change is not None and said is not None and said != change:
        out.append(f"紀錄上{when}是{actual(change)}，不是{actual(said)}。")
    elif never_ahead:
        out.append(never_ahead)
    elif change is not None and change < 0 and re.search(r"(?:沒有?|不)(?:再)?掉", q):
        out.append(f"紀錄上{when}有掉名次，是{actual(change)}。")
    elif checked and change <= 0 and re.search(r"進步|往前|前進|追上|追回|升|賺", q):
        out.append(instead("沒有前進"))
    elif checked and change >= 0 and not re.search(r"(?:沒有?|不)(?:再)?掉", q) and re.search(r"掉|損失|落後|讓給|讓出|丟|失去|搶走|被[^,。?]{0,6}超", q):
        out.append(instead("沒有掉名次"))
    move, places = _from_to(q), story["places"]
    if scope == "race" and change is not None and said is None and not asked and not rival and not move:  # only when the car never made such a move at any point
        line = [p for p in places if p]
        climb, drop = (max((sign * (p - best(line[:i])) for i, p in enumerate(line) if i), default=0) for sign, best in ((-1, max), (1, min)))
        if climb <= 2 and change <= 0 and re.search(r"[衝殺追爬升]上|追到|追回|往前|前進|進步", q):
            out.append(instead("沒有前進"))
        elif drop <= 2 and change >= 0 and re.search(r"掉(?!出)|落後|退步|跌", q):
            out.append(instead("沒有掉名次"))
    became = re.search(r"(?:變成?|升到|掉到|跌到|回到|衝到|追到|爬到|拿到)[^,。?第]{0,2}第\s*(\d+)(?!\d|\s*圈)", q)
    if became and not move and scope in ("stop", "flag", "laps") and places[first - 1] == places[last - 1] == int(became[1]):
        out.append(f"紀錄上那之前就已經是第 {became[1]}。")
    if move and not any(places[j] == move[1] and move[0] in places[:j] for j in range(1, len(places))):
        out.append(f"紀錄上沒有從第 {move[0]} 變成第 {move[1]} 這一段。")
    if re.search(PENALTY, q) and not any(e["type"] == "official" and re.search(r"判|處罰", e["text"]) for e in story["events"]):
        out.append(f"紀錄上沒有 {story['driver']} 被罰的訊息。")
    lap = re.search(r"第\s*(\d+)\s*圈[^,。?]{0,3}(?:就|才)?\s*(?:進站|換胎)", q)
    if lap and stop and stop["lap"] != int(lap[1]):
        out.append(f"紀錄上是第 {stop['lap']} 圈進站，不是第 {lap[1]} 圈。")
    elif lap and not stop:
        out.append(f"紀錄上第 {lap[1]} 圈沒有進站換胎。")
    named = [name for name, pattern in COMPOUNDS if re.search(rf"換(?:上|成)?(?:了)?(?:{pattern})", q) and not re.search(rf"(?:不|沒)[^,。?]{{0,3}}換(?:上|成)?(?:{pattern})", q)]
    if stop and scope == "stop" and named and stop["compound"] not in named:
        out.append(f"紀錄上換的是{TYRES.get(stop['compound'], '不明輪胎')}，不是{TYRES[named[0]]}。")
    result = lambda s: next((e["place"] for e in s["events"] if e["type"] == "finish"), None)
    if rival and not never_ahead and result(story) and result(rival) and re.search(r"輸", q) and result(story) < result(rival):
        out.append(f"紀錄上沒有輸，{story['driver']} 第 {result(story)}、{rival['driver']} 第 {result(rival)}。")
    finish = next((e for e in story["events"] if e["type"] == "finish"), None)
    if finish and not rival:
        place = finish["place"]
        if re.search(r"退賽|沒完賽|沒跑完", q) and finish["finished"] and not re.search(r"[a-z]{3}\s*退賽|對手退賽", q):
            out.append(f"紀錄上 {story['driver']} 有完賽，名次第 {place}。")
        elif re.search(r"(?:會|能|怎麼|為什麼)[^,。?不沒]{0,4}(?:贏|奪冠|拿[^,。?]{0,2}冠軍)", q) and place != 1:
            out.append(f"紀錄上 {story['driver']} 沒有贏，" + (f"名次第 {place}。" if place else "也沒有完賽。"))
        elif (final := re.search(r"(?:只|拿|跑|完賽|最後|結果)[^,。?第圈]{0,4}第\s*(\d+)(?!\d|\s*圈)", q)) and place != int(final[1]) \
                and (int(final[1]) not in story["places"] or re.search(r"完賽|最後|結果|[只拿]", q)):  # "how did he get up to second" is about the race, not the finish
            out.append(f"紀錄上 {story['driver']} 名次第 {place}，不是第 {final[1]}。" if place else f"紀錄上 {story['driver']} 沒有完賽。")
    return out


def head_to_head(story: dict, rival: dict) -> list[str]:
    """Two cars of one race next to each other: laps ahead, results and stops."""
    a, b = story["driver"], rival["driver"]
    both = [(x, y) for x, y in zip(story["places"], rival["places"]) if x and y]
    result = lambda s: next((f"第 {e['place']}" if e["place"] else "被取消資格" if "取消資格" in e["text"] else "沒有完賽" for e in s["events"] if e["type"] == "finish"), "沒有成績")
    stops = lambda s: "、".join(str(e["lap"]) for e in s["events"] if e["type"] == "stop")
    out = [f"兩台都有紀錄的 {len(both)} 圈裡，{b} 有 {sum(y < x for x, y in both)} 圈排在 {a} 前面；官方名次 {a} {result(story)}、{b} {result(rival)}。"]
    out.append("；".join(f"{s['driver']} 在第 {stops(s)} 圈進站" if stops(s) else f"{s['driver']} 沒有進站" for s in (story, rival)) + "。")
    return out


def lead_change(story: dict, rival: dict, theirs: bool, lap: int | None) -> dict | None:
    """The last time the other car got ahead of ours (or ours of it) up to the lap on screen, and how; then who ended up ahead."""
    flips = [c for c in story["changes"] if c["car"] == rival["driver"] and not c.get("line")]
    flip = _near([c for c in flips if (c["change"] < 0) == theirs], lap)
    if not flip:
        return None
    text, at = _swap(story, rival, flip)
    later = [c for c in flips if c["lap"] > flip["lap"]]
    if later:
        text += ("後來" if len(later) == 1 else f"後來又換過 {len(later)} 次，最後一次是") + _swap(story, rival, later[-1])[0]
    return {"id": "h3", "type": "lead", "lap": at, "to_lap": (later or [flip])[-1]["lap"], "text": text, "cars": [rival["driver"]]}


def _swap(story: dict, rival: dict, flip: dict) -> tuple[str, int]:
    """One change of order between the two, in words, and the lap it is booked on."""
    a, b, theirs = story["driver"], rival["driver"], flip["change"] < 0
    ahead, behind, at = *((b, a) if theirs else (a, b)), flip["lap"]
    if flip["cause"] in ("own_stop", "their_stop", "both_stops"):  # the order changes on the lap after a stop; name the lap of the stop itself
        cars_in = {"own_stop": (story,), "their_stop": (rival,), "both_stops": (story, rival)}[flip["cause"]]
        laps = sorted({e["lap"] for s in cars_in for e in s["events"] if e["type"] == "stop" and at - 1 <= e["lap"] <= at}) or [at]
        at = f"{laps[0]}–{laps[-1]}" if len(laps) > 1 else laps[0]
    how = {"own_stop": f" {a} 進站後，", "their_stop": f" {b} 進站後，", "both_stops": "兩台都進站，", "retired": f" {b} 退賽，"}
    text = f"第 {at} 圈 {ahead} 在賽道上超過 {behind}。" if flip["cause"] == "track" else f"第 {at} 圈{how[flip['cause']]}{ahead} 排到 {behind} 前面。"
    return text, int(str(at).split("–")[0])


def places_in_digits(q: str) -> str:
    """第六 → 第6, and a bare number after "to" is a place too: 掉到十四 → 掉到第14, 從第三變十六 → 變第16."""
    digits = lambda word: word if word.isdigit() else str(number(word))
    q = re.sub(r"第([一二三四五六七八九十]+)", lambda m: "第" + digits(m[1]), q)
    return re.sub(r"(從|到|變成?|剩)\s*(\d+|[一二三四五六七八九十]+)(?=$|[,。?!\s名去了跳掉升追衝變跌的啊阿呢嗎])(?!\s*(?:圈|台|輛|次|秒|停|分|人|個|年))", lambda m: f"{m[1]}第{digits(m[2])}", q)


def pick(question: str, story: dict, lap: int | None = None, rival: dict | None = None) -> dict:
    """Laps, corrected premises, the events to show and the place balance for one "why" question."""
    other = rival["driver"] if rival else None
    q = places_in_digits(tidy(question))
    first, last, scope = _window(q, story, lap, other)
    events = [e for e in story["events"] if e["to_lap"] >= first and e["lap"] <= last]
    if scope == "other":
        events = [e for e in events if other in e["cars"] or e["type"] == "finish"]
    if scope != "stop" and len(events) > MAX_EVENTS:
        weight = {"stop": 1, "pit": 1, "official": 1, "finish": 0, "flag": 2, "weather": 2, "others": 3, "pass": 4, "start": 5}
        # The lap from which the final place never changed again: what happened there decided the result.
        settled = next((i + 2 for i in range(last - 2, -1, -1) if story["places"][i] != story["places"][last - 1]), 1)
        about = PENALTY if re.search(PENALTY, q) else INCIDENT if re.search(INCIDENT, q) else None
        decided = lambda e: about and e["type"] == "official" or e["type"] in ("pass", "others", "stop", "pit", "flag") and e["lap"] <= settled <= e["to_lap"] + 1
        ranked = sorted(events, key=lambda e: (0 if decided(e) else weight[e["type"]] - (e["type"] == "others" and len(e["cars"]) >= 3), -e["lap"]))
        events = [e for e in events if e in ranked[:MAX_EVENTS]]
    if scope == "stop":  # the stop itself, and what gave the places back
        events = [e for e in events if e["type"] in ("stop", "pit", "flag", "official", "weather")] + [e for e in story["events"] if e["type"] == "others" and e["to_lap"] > last and e["lap"] <= last + 15][:2]
    ruled = [e for e in story["events"] if e["type"] == "official" and re.search(r"會判", e["text"]) and e["lap"] <= last]
    if re.search(PENALTY, q) and ruled and not any(e in events for e in ruled):  # the ruling comes before the laps on which it costs places
        events = [ruled[-1], *events]
    facts = [{k: e[k] for k in ("id", "type", "lap", "to_lap", "text", "cars", "came", "nth") if k in e} for e in events]
    moved = balance_text(balance(story, first, last), story["driver"]) if scope != "stop" else None
    if moved:
        facts.insert(0, {"id": "b1", "type": "balance", "lap": first, "to_lap": last, "text": moved, "cars": []})
    for index, text in enumerate(head_to_head(story, rival) if rival else [], 1):
        facts.insert(index - 1, {"id": f"h{index}", "type": "pair", "lap": first, "to_lap": last, "text": text, "cars": [other]})
    if rival and re.search(r"前面|前頭|超|贏|追過|甩開|被[^,。?]{0,8}過", q):
        # "how did X get ahead of him" or "how did he get ahead of X"
        theirs = bool(re.search(r"前面|前頭", q) or re.search(rf"被|輸|(?:{'|'.join(map(re.escape, (other.lower(), *DRIVERS[other], '隊友')))})[^,。?]{{0,6}}(?:超|贏)", q))
        change = lead_change(story, rival, theirs, lap)
        if change:
            facts.insert(0, change)
    corrections = _corrections(q, story, first, last, scope, rival)
    for index, text in enumerate(corrections, 1):
        facts.insert(index - 1, {"id": f"c{index}", "type": "correction", "lap": first, "to_lap": last, "text": text, "cars": []})
    notes = []
    if re.search(r"(?:不|沒|選|決定|要|這麼|那麼|提[早前]|急著|拖|才|就)[^,。?名]{0,5}(?:進站|換|停|留)|策略|車隊", q) and not re.search(r"進站[^,。?]{0,4}(?:掉|損失)", q):
        notes.append(NO_REASON)
    if re.search(r"故障|壞掉?|爆|失誤|撞|衝出|打滑|漏|卡住|引擎|油門|煞車|變速箱|轉向|無線電|吵|心態", q):
        notes.append(NO_CAUSE)
    if scope == "start" or re.search(r"起跑|發車|桿位", q):
        notes.append(NO_GRID)
    ended = next((f for f in facts if f["type"] == "finish"), None)
    official = [f for f in facts if f["type"] == "official"]
    verdicts = [f for f in official if "會判" in f["text"]]
    seconds = re.search(r"(\d+)\s*秒", q)
    if re.search(PENALTY, q) and verdicts:
        main = next((f for f in verdicts if seconds and f"{seconds[1]} 秒" in f["text"]), verdicts[0] if scope == "race" else _near(verdicts, last))
    elif re.search(INCIDENT, q) and (incidents := [f for f in official if f not in verdicts and "完成處罰" not in f["text"]]):
        main = incidents[0]
    elif ended and (NO_CAUSE in notes and "沒有完賽" in ended["text"] or re.search(r"退賽|沒完賽|沒跑完", q)):
        main = ended
        notes = [n for n in notes if n != NO_CAUSE or "資料沒有記錄原因" not in ended["text"]]  # said once is enough
    else:
        main = next((f for f in facts if f["type"] in ("stop", "pit")), None) if scope == "stop" else next((f for f in facts if f["type"] in ("lead", "pair", "balance")), None)
    also = next((f for f in facts if f["type"] in ("stop", "pit")), None) if scope == "stop" and main in verdicts else None  # what the penalty cost
    return {"scope": scope, "from_lap": first, "to_lap": last, "facts": facts, "corrections": corrections, "notes": notes, "main": main, "also": also}


# ---------------------------------------------------------------------------- checking what the model wrote
_flags = lambda text: text.lower().replace("虛擬安全車", "vsc")  # so that 安全車 alone never matches a virtual one
KEYWORDS = ("vsc", "安全車", "紅旗", "半雨胎", "全雨胎", "雨胎", "中性胎", "軟胎", "硬胎", "乾胎", "退賽", "罰", "碰撞", "打滑", "停在賽道", "衝出賽道", "偷跑", "超速", "取消資格", "完賽", "維修道", "換胎",
            "進站", "超", "賽道上", "領先", "雨", "勝利", "奪冠", "獲勝", "冠軍", "贏", "頒獎台")
# Reasons and judgements the data cannot support; allowed only when the cited event says the same word.
UNSUPPORTED = ("失誤", "判斷", "決策", "策略", "戰術", "車隊", "抓地", "老化", "衰退", "衰減", "磨損", "磨耗", "過熱", "溫度", "油", "引擎", "動力", "故障", "機械", "壓力", "心理", "無線電", "尾流", "空氣", "狀態", "優勢", "劣勢",
               "運氣", "可惜", "原本", "應該", "可能", "或許", "如果", "否則", "預期", "希望", "想要", "打算", "為了", "以便", "試圖", "防守", "窗口", "undercut", "overcut", "極", "嚴重", "大幅", "顯著", "明顯", "非常", "相當",
               "行進", "撞上", "撞到", "被撞", "追撞", "連續", "接連", "驚人", "完美", "出色", "精彩", "糟", "慘", "輕鬆", "輕易", "果斷", "致命", "關鍵", "徹底", "急劇", "迅速", "強勢", "遙遙", "最佳", "最好", "成功", "快", "慢", "新胎", "舊胎", "卡在",
               "名稱", "事件", "出發", "從未", "不曾", "始終", "一直", "全程", "掉過", "先出站", "先進站", "先換", "提早", "提前", "較早", "較晚", "延後")
# "Because" is a claim of its own: only events that book a cause may carry it.
CAUSAL = r"因為|因此|因而|由於|原因(?:是|在|為)|導致|造成|使得|所以|多虧|歸功|害(?:他|得)"
SHOWN = {"lap": "第 {} 圈", "place": "第 {}", "nth": "第 {} 次", "order": "第 {} 個", "laps": "{} 圈", "places": "{} 名", "cars": "{} 台", "seconds": "{} 秒", "times": "{} 次", "points": "{} 分", "number": "{}"}
UNITS = {"圈": "laps", "名": "places", "台": "cars", "輛": "cars", "位": "cars", "秒": "seconds", "次": "times", "分": "points", "人": "cars"}


def tokens(text: str) -> set[tuple]:
    """Numbers with their meaning: 第 45 圈 is a lap, 第 5 a place, 3 名 a change of places."""
    text, out = tidy(text), set()
    text = re.sub(r"第\s*([一二三四五六七八九十]+)", lambda m: f"第 {number(m[1])}", text)

    def ordinal(match):
        kind = {"圈": "lap", "次": "nth", "停": "nth", "個": "order"}.get(match[3], "place")
        out.update((kind, float(n)) for n in (match[1], match[2]) if n)
        return " "
    rest = re.sub(r"第\s*(\d+)(?:\s*[–\-~到至]\s*第?\s*(\d+))?\s*(圈|次|停|個|名|位)?", ordinal, text)
    for value, unit in re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(圈|名|台|輛|位|秒|次|分|人)?", rest):
        out.add((UNITS.get(unit, "number"), float(value)))
    return out


# "passed RUS on lap 52 and finished third" is two statements: the pass, and the result
ENDING = r"(?=(?:並|而|後|最後|最終|再|\s)*(?:以|拿下|拿到|獲得|回到|升到|掉到|跌到|落到)[^，,。；;第]{0,3}第\s*\d+\s*[名位]?[^，,。；;第]{0,4}完賽)(?<=[^並而後最終再\s])"


CITED = r"[\[(（【](?:\s*[ebch]\d+\s*[,、，;；]?)+[\])）】]"


def check_sentence(line: str, facts: list[dict], driver: str, total_laps: int, seen: set[str] = frozenset(), question: str = "") -> tuple[dict | None, str | None]:
    """(sentence with its events, None) when everything in it is in the cited events, else (None, reason)."""
    refs = re.findall(r"(?<![A-Za-z0-9])([ebch]\d+)(?![A-Za-z0-9])", " ".join(re.findall(r"[\[(（【][^\])）】]*[\])）】]", line)))
    text = re.sub(rf"\s*{CITED}", "", line).strip(" -•*　").strip()
    text = re.sub(r"^\d+[.、)]\s*", "", text)
    text = re.sub(r"^事件(?:的?內容|資料|紀錄)?(?:中|裡)?(?=沒有|未|無)", "資料", text)  # talk about the list itself is not part of the claim
    text = re.sub(r"^(?:根據|依據|依照|從|在)?事件(?:的?內容|資料|紀錄)?(?:(?:中|裡|來看|顯示)+\s*[，,:：]?|[，,:：])\s*", "", text)
    if not re.search(r"[一-鿿]", text):
        return None, "empty"
    if len(text) > MAX_LENGTH:
        return None, "too_long"
    if text in seen:
        return None, "repeated"
    known = {f["id"]: f for f in facts}
    refs = [r for r in dict.fromkeys(refs) if r in known]
    if not refs:
        return None, "no_event_cited"
    absence = re.search(r"(?:沒有|未|無)(?:記錄|紀錄|記載|寫|說明)|無法(?:確認|判斷|得知)|看不出", text)  # saying that something is not on record may name it
    used, laps, carry = [], set(), (driver.lower(), False)
    squeeze = lambda s: re.sub(r"[\s，,。]", "", s)
    for clause in filter(str.strip, re.split(rf"[，,。；;！？]|(?<=超過|超前|進站)、(?=第)|{ENDING}", text)):
        need, carry = _needs(clause, driver, total_laps, question if absence else None, carry)
        echo = next((i for i in refs if known[i]["type"] == "correction" and squeeze(clause) in squeeze(known[i]["text"])), None)
        if echo:  # "不是掉 4 名" repeats the correction word for word
            used.append(echo)
            continue
        here = {t for t in need["numbers"] if t[0] == "lap"}
        if not here and re.search(r"^\s*(?:但|而|並)?(?:之後|後來|接著|隨後|再|結果)|最後|最終|官方|完賽", clause):
            laps = set()  # the story moves on
        laps = here or laps
        need["numbers"] = need["numbers"] | laps
        # One event has to carry the whole clause; joining halves of two events can state something that never happened.
        order = sorted(known, key=lambda i: (i not in refs, min(abs(known[i]["lap"] - known[r]["lap"]) for r in refs)))
        if need["because"]:  # a cause has to be in the event the sentence itself names
            order = refs
        missing = lambda i, wanted: _missing(wanted, known[i], driver, total_laps)
        event = next((i for i in order if not missing(i, need)), None)
        if event is None and len(here) > 1:  # "stopped on lap 16 and lap 43, losing 4 places each time": every lap needs an event with all the rest
            parts = [next((i for i in order if not missing(i, _only(need, here, lap))), None) for lap in sorted(here)]
            if None not in parts:
                used += parts
                continue
        if event is None and len(need["cars"]) > 1:  # "passed by ANT, RUS and LAW on lap 3": every car needs its own event with all the rest
            parts = [next((i for i in order if not missing(i, _only_car(need, car))), None) for car in sorted(need["cars"])]
            if None not in parts:
                used += sorted(parts, key=lambda i: (known[i]["lap"], i))
                continue
        if event is None:
            return None, "not_in_events: " + "、".join(missing(refs[0], need)[:4])
        if used and known[used[-1]]["type"] == "finish" and known[event]["type"] != "finish" and re.match(r"\s*(?:但|卻|之後|隨後|接著|後來|然後|再)", clause):
            return None, "not_in_events: 完賽之後"
        used.append(event)
    return {"text": text if text[-1] in "。！？" else text.rstrip("，,；;：:") + "。", "events": list(dict.fromkeys(used))}, None


def _needs(clause: str, driver: str, total_laps: int, question: str | None, carry: tuple) -> tuple[dict, tuple]:
    plain = normal(clause, driver)
    others = {c.upper() for c in cars(plain)} - {driver}
    words = {w for w in (*KEYWORDS, *UNSUPPORTED) if w in re.sub(ABSENT, "", _flags(clause).replace("vsc", "虛安")).replace("虛安", "vsc")}
    if re.search(r"贏(?:過|了)?\s*[a-z]{3}(?![a-z])", plain):  # "beat X" is checked as a relation, it does not claim the race win
        words.discard("贏")
    if question is not None:
        words -= {w for w in words if w in question.lower()} | {"原因", "策略", "決策", "車隊", "失誤", "故障", "事件"}
    ahead = re.search(r"前(?:方|面|頭)(?:還|就)?(?:有|是|排)", clause)  # "four cars in front" is a count of its own
    count = next((int(n) for k, n in tokens(clause) if k == "cars"), len(others)) if ahead else None
    said, carry = read(clause, driver, carry)
    return {"in_front": count, "because": question is None and bool(re.search(CAUSAL, clause)), "cars": others, "words": words,
            "numbers": tokens(clause) - {("laps", float(total_laps)), ("cars", float(len(others)))}, "relations": {r for r in said if r[0] != "laps" or r[2] != total_laps}}, carry


def _only(need: dict, laps: set, lap: tuple) -> dict:
    """The same clause for one of its laps."""
    other = {n for _, n in laps - {lap}}
    return {**need, "numbers": need["numbers"] - laps | {lap}, "relations": {r for r in need["relations"] if not (r[0] in ("stop_lap", "place_at") and other & set(r[2:]))}}


def _only_car(need: dict, car: str) -> dict:
    """The same clause for one of its cars."""
    other = {c.lower() for c in need["cars"] - {car}}
    return {**need, "cars": {car}, "numbers": need["numbers"], "relations": {r for r in need["relations"] if not other & set(map(str, r))}}


@lru_cache(maxsize=512)
def _event(text: str, kind: str, lap: int, to_lap: int, others: tuple, came: str | None, nth: int | None, driver: str, total_laps: int) -> tuple[str, set, set]:
    """(what the event says in words, its numbers, its relations)."""
    fact = {"text": text, "type": kind, "lap": lap, "to_lap": to_lap, "cars": others, "came": came}
    said = re.sub(rf"[，,]?\s*(?:不是|並非)[^，,。；;]*|{ABSENT}", "", text.replace("虛擬安全車", "虛安")).replace("虛安", "虛擬安全車")
    numbers = tokens(said) | ({("cars", float(len(others)))} if others else set()) | ({("nth", float(nth))} if nth else set())
    official = re.search(r"官方名次第 (\d+)", text)
    words = [_flags(said)] + ["完賽"] * ("官方名次" in text) + ["退賽"] * ("沒有完賽" in text) + ["領先"] * (("place", 1.0) in numbers) + ["乾胎"] * bool(re.search("軟胎|中性胎|硬胎", text))
    words += ["換胎"] * ("進站" in said and kind != "pit")
    if official:
        words += ["勝利 奪冠 獲勝 冠軍 贏"] * (official[1] == "1") + ["頒獎台"] * (int(official[1]) <= 3)
    return " ".join(words), numbers, of_event(fact, driver, total_laps)


def _missing(need: dict, fact: dict, driver: str, total_laps: int) -> list[str]:
    """What the clause says that this one event does not."""
    words, numbers, relations = _event(fact["text"], fact["type"], fact["lap"], fact["to_lap"], tuple(fact["cars"]), fact.get("came"), fact.get("nth"), driver, total_laps)
    laps = {float(n) for n in range(fact["lap"], fact["to_lap"] + 1)}
    absent = {t for t in need["numbers"] - numbers if not (t[0] == "lap" and t[1] in laps and fact["type"] in ("stop", "pit", "flag", "weather", "finish"))}
    placed = re.search(r"出站後第 (\d+)|這圈結束排第 (\d+)", fact["text"])
    in_front = need["in_front"] is None or placed and need["in_front"] == int(placed[1] or placed[2]) - 1
    booked = "因" in fact["text"] or fact["type"] in ("balance", "others", "correction", "lead") or fact["type"] == "flag" and "（" in fact["text"]
    return (["前方台數"] * (not in_front) + ["因果"] * (need["because"] and not booked) + [SHOWN[kind].format(f"{value:g}") for kind, value in sorted(absent)]
            + sorted(need["cars"] - set(re.findall(r"[A-Z]{3}", fact["text"])) - set(fact["cars"])) + sorted(w for w in need["words"] if w not in words)
            + [describe(r) for r in unsupported(need["relations"], relations, fact, driver)])


def prompt_text(question: str, picked: dict, driver: str, race: str, total_laps: int) -> str:
    facts = "\n".join(f"{f['id']} {f['text']}" for f in picked["facts"])
    for code, words in DRIVERS.items():  # nicknames in the question confuse the model; the events only have codes
        for word in words:
            question = re.sub(re.escape(word), code, question, flags=re.I)
    return f"問題：{question}\n比賽：{race}，共 {total_laps} 圈。車手：{driver}\n事件：\n{facts}"


class Checker:
    """Feeds on streamed text and hands over each sentence once it has passed."""

    def __init__(self, facts, driver, total_laps, question="", publish=None):
        self.facts, self.driver, self.total, self.question, self.publish = facts, driver, total_laps, question, publish
        self.buffer, self.kept, self.dropped = "", [], []

    def feed(self, piece: str) -> None:
        self.buffer += piece
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            self._line(line)

    def close(self) -> None:
        self._line(self.buffer)
        self.buffer = ""

    def _line(self, line: str) -> None:
        # two sentences on one line share the citations at its end
        ends = re.findall(CITED, line)
        parts = [m[0] for m in re.finditer(rf"[^。]*(?:。|$)(?:\s*{CITED})*", line) if m[0].strip()]  # a citation inside a sentence does not end it
        for part in parts:
            if len(self.kept) >= MAX_SENTENCES or self.dropped and not self.kept:  # enough, or the opening sentence failed
                return
            if not re.search(r"[ebch]\d+", part) and ends:
                part += ends[-1]
            try:
                sentence, reason = check_sentence(part, self.facts, self.driver, self.total, {s["text"] for s in self.kept}, self.question)
            except Exception as exc:  # what cannot be checked is not shown, and the program's answer stays
                sentence, reason = None, f"check_failed: {type(exc).__name__}"
            if sentence:
                self.kept.append(sentence)
                if self.publish:
                    self.publish(sentence)
            elif reason != "empty":
                self.dropped.append({"text": part.strip()[:160], "reason": reason})
