"""Turn a question into fixed fields. Rules answer the plain ones; the language model only fills fields for the rest.

Kinds: now (stop now? rejoin where?), plan (which tyre, when), status (tyre, stints), history (cross-race statistics),
scenario (what if), explain (why did it happen), cannot (not in the data), unclear.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata

from data_pipeline.history_query import MEASURES, SUBJECTS
from data_pipeline.names import DRIVERS, TEAMS, TRACK_WORDS, find_driver, find_team, find_tracks

THIS_YEAR = 2026  # the newest season in the data
VARIANTS = str.maketrans("甚麽臺裏着爲圏", "什麼台裡著為圈")
DIGITS = {c: i for i, c in enumerate("零一二三四五六七八九")} | {"兩": 2}
COMPOUNDS = (("INTERMEDIATE", r"半雨胎|中雨胎|綠胎|inter(?:mediate)?s?"), ("WET", r"全雨胎|大雨胎|藍胎|full ?wets?"), ("MEDIUM", r"中性胎|中胎|黃胎|mediums?"),
             ("HARD", r"硬胎|白胎|hards?(?: tyres?)?"), ("SOFT", r"軟胎|紅胎|softs?"))
FLAGS = (("VSC", r"虛擬安全車|vsc"), ("SC", r"安全車|(?<![a-z])sc(?![a-z])"), ("RED", r"紅旗"))
CANNOT = r"下注|賠率|買誰|明年|下一?季|下一?場|下一?站|極速|尾速|最高速度|幾度|氣溫|胎溫|胎壓|排位|桿位|無線電|薪水|轉會|合約"

PACE = r"[省保護顧養]著?輪?胎|省著?油|收油|慢慢[開跑]|放慢|減速|開(?:得|的)?(?:更|再|太)?[快慢]|(?:全力|用力|拚命|拼命)[推跑攻衝開]|推進"
NO_PACE = "省胎、省油、開快或開慢的效果算不了，模擬只會照他最近的圈速跑。可以改問「如果不再進站會怎樣」"
ONLY_THESE = "這種假設模擬不了，只能設定安全車、虛擬安全車、紅旗，和自己在第幾圈換什麼胎。"
IF = r"如果|假如|假設|要是|萬一|(?:^|[,。])若|的話"
# "how come" asks about what happened; "how should we" does not
WHY = r"為什麼|為何|為啥|怎會|怎麼(?!辦(?!到)|樣|做(?!到)|選|算|換(?!個|完)|進站|安排|應對)|什麼原因|發生(?:了)?什麼|是不是[^,。?]*(?:壞|故障|失誤|爆|撞|漏|卡)|(?:被|怎麼)罰|罰(?:了)?(?:什麼|幾秒|多少)"
# "which lap did it stop on, how many places did that cost": past facts of the race on screen
HAPPENED = r"(?:第幾圈|哪一?圈|什麼時候|何時|幾圈)[^,。?]{0,3}(?:進站|換胎|停)(?:的|了)|(?<!會)(?:進完站?|出站後?|出來後?|換完胎?|停完)[^,。?會]{0,4}(?:掉|排|剩|變)[^,。?會]{0,3}(?:幾|多少)"
START_GAIN = r"(?:起跑|第\s*1\s*圈|首圈|發車)[^,。?]{0,10}(?:賺|進步|前進|追|衝|掉|丟|損失)"
NO_START = "資料沒有起跑排位，只有每圈結束的名次，算不出起跑時進退幾名。"
THIS_CAR = r"那台|這台|這場|那次|這次|剛才|剛剛"
MANY_RACES = r"總是|每次|每場|常常|經常|通常|歷年|普遍|大家|都會|這幾年|近幾年"
# another car doing something is not a setting of the simulator
RIVAL_ACTS = r"(?:後面|前面|後車|前車|對手|隊友|別人|人家|其他|別的|別隊|那台)[^,。?]{0,10}(?:進站|換胎|退賽|停下|爆|撞|故障|拋錨|先進|undercut|超[我他過])"
PROPOSAL = r"(?:行不行|可行|行嗎|可以嗎|好嗎|好不好|划算|值得|會怎|如何|比較[好快]|來得及|撐得到|有沒有[機搞]|能不能|會掉|第幾)"

@dataclass
class Parsed:
    kind: str
    fields: dict = field(default_factory=dict)
    by: str = "rules"
    sure: bool = False
    note: str | None = None


def tidy(question: str) -> str:
    """Half-width, lower-case, one name for the safety car, and Chinese numbers before a counter written as digits."""
    text = unicodedata.normalize("NFKC", question).lower().translate(VARIANTS)
    text = re.sub(r"(virtual[\s-]*)?safety[\s-]*cars?", lambda m: "虛擬安全車" if m[1] else "安全車", text)  # the page itself writes Safety Car

    def number(match):
        word = match[1]
        if word == "十":
            return "10" + match[2]
        if "十" in word:
            tens, ones = word.split("十")
            return str((DIGITS.get(tens, 1) if tens else 1) * 10 + (DIGITS.get(ones, 0) if ones else 0)) + match[2]
        return "".join(str(DIGITS[c]) for c in word) + match[2]
    return re.sub(r"(?<![哪下上這每同任])([零一二兩三四五六七八九十]+)(\s*(?:圈|次|停|名|年|季|場|站|套|個|台))", number, text)


class Reader:
    """Takes recognised words out of the question; what is left tells whether anything was missed."""

    # Only words that change no condition: a lone 不, 他 or 前 must stay behind, so the question counts as not understood.
    FILLER = re.compile(r"^那(?![場次站圈個年])|是不是|有沒有|歷年來?|這幾年|出動|出來|[阿耶欸呀](?=[\s·?？!！。]*$)|[\s·,，。.?？!！、~:：()（）「」\-–~]|請問|我想(?:要)?知道|想知道|幫我|查一下|看一下|告訴我|的|了|嗎|呢|啊|喔|吧|是|有|會|在|被|把|就|都|也|裡|中|時候?|期間|過去|歷史上|到底|總共|"
                        r"[1一]場比賽|一共|一|出現?|發生|大概|通常|平均|到|哪|誰|幾|多少|什麼|位|個|隊|車隊|車手|場|站|比賽|賽季|賽道|年|季|次數?|圈數?|名次?|最|多|少|常|高|低|容易|比例|機率|比較|和|跟|與|還是|或|每|各|用")

    def __init__(self, question: str):
        self.left = tidy(question)

    def take(self, pattern: str) -> list[re.Match]:
        found = list(re.finditer(pattern, self.left))
        for match in found:
            self.left = self.left[:match.start()] + "·" * len(match[0]) + self.left[match.end():]
        return found

    def leftover(self) -> str:
        return self.FILLER.sub("", self.left)


def read_names(reader: Reader, seasons: list[int]) -> dict:
    """Tracks first (紅牛環 is not the team 紅牛), then teams, then drivers."""
    word = lambda w: rf"(?<![a-z]){re.escape(w.strip())}(?![a-z])"
    tracks, teams, drivers = [], [], []
    for words in TRACK_WORDS.values():
        for w in sorted(words, key=len, reverse=True):
            for match in reader.take(word(w) + r"(?:站|gp|大獎賽)?"):
                tracks += [t for t in find_tracks(w, seasons) if t not in tracks]
    for name, words in TEAMS.items():
        for w in words:
            if reader.take(word(w)) and name not in teams:
                teams.append(name)
    for code, words in DRIVERS.items():
        for w in (code.lower(), *words):
            if reader.take(word(w)) and code not in drivers:
                drivers.append(code)
    return {"tracks": tracks, "teams": teams, "drivers": drivers}


def read_seasons(reader: Reader) -> list[int]:
    years: set[int] = set()
    for m in reader.take(r"(20\d\d)\s*年?\s*(?:到|至|~|-|–)\s*(20\d\d)\s*年?"):
        years |= set(range(int(m[1]), int(m[2]) + 1))
    for m in reader.take(r"(20\d\d)\s*(?:年|賽季|季)?"):
        years.add(int(m[1]))
    for m in reader.take(r"(?<!\d)(2[2-6])\s*(?:年|賽季|季)"):
        years.add(2000 + int(m[1]))
    for pattern, values in ((r"今年|這一?季|本季|這賽季|這個賽季", [THIS_YEAR]), (r"去年|上一?季|上賽季", [THIS_YEAR - 1]), (r"前年", [THIS_YEAR - 2])):
        if reader.take(pattern):
            years |= set(values)
    for m in reader.take(r"(?:近|這|最近|過去)\s*(\d)\s*(?:年|季|個賽季)"):
        years |= set(range(THIS_YEAR - int(m[1]) + 1, THIS_YEAR + 1))
    return sorted(y for y in years if 2000 < y < 2100)


# (subject, measure, pattern); the first match wins, so the specific ones come first
HISTORY_WORDS = (
    ("undercuts", "count", r"(?:undercut|先進站)[^,。?]{0,8}(?:幾次|次數|最多次)|最[常愛][^,。?]{0,4}(?:undercut|先進站)"), ("undercuts", "success_rate", r"undercut|(?:提早|提前|搶先|先)進站[^,。?]{0,14}(?:成功|超[車過]|超越)(?:率)?"),
    ("race_results", "average_stops", r"平均[^,。?]{0,6}(?:換[^,。?]{0,2}幾次胎|幾停|進站幾次|停幾次|換胎次數)"),
    ("race_results", "wins", r"勝場數?|贏[^,。?]{0,4}(?:幾場|最多場?|多少場)|拿[^,。?]{0,3}(?:冠軍|勝)|幾勝|幾場?冠軍|奪冠次數"), ("race_results", "podiums", r"頒獎台|上台次數|(?:拿|進)[^,。?]{0,4}前\s*3\s*名?[^,。?]{0,3}(?:幾次|最多)"),
    ("race_results", "average_gained", r"平均[^,。?]{0,6}(?:進步|前進|追)[^,。?]{0,4}名"), ("race_results", "most_gained", r"(?:進步|前進|往前追|往前|追)[^,。?]{0,6}最多(?:名)?|最多[^,。?]{0,4}(?:進步|前進|追)[^,。?]{0,3}名|(?:進步|前進|追)了?最多"),
    ("race_results", "points", r"積分|幾分|得分|拿[^,。?]{0,4}分"), ("race_results", "retirements", r"退賽|沒完賽|沒跑完|dnf"), ("race_results", "average_finish", r"平均(?:完賽)?名次|平均(?:跑)?第幾"),
    ("stints", "longest_laps", r"(?:最久|最長|最多)[^,。?]{0,6}(?:撐|跑|用)?[^,。?]{0,4}圈|撐最久"), ("stints", "average_laps", r"耐用|耐跑|(?:平均|通常|大概|可以|能)[^,。?]{0,6}(?:撐|跑|用|換)[^,。?]{0,4}幾圈|壽命"),
    ("pit_stops", "average_places_lost", r"(?:掉|損失|丟)[^,。?]{0,4}(?:幾|多少)?[^,。?]{0,2}名次?|掉最[多少]"), ("pit_stops", "average_lap", r"(?:第幾圈|幾圈)[^,。?]{0,6}進站|進站[^,。?]{0,6}(?:第幾圈|幾圈|多早)"),
)


def rule_history(question: str, screen_driver: str | None = None) -> Parsed:
    reader = Reader(question)
    seasons = read_seasons(reader)
    named = read_names(reader, seasons)
    flags = [name for name, pattern in FLAGS if reader.take(pattern)]
    compounds = [name for name, pattern in COMPOUNDS if reader.take(pattern)]
    q: dict = {"seasons": seasons, **named, "flags": flags, "compounds": compounds}
    if reader.take(r"雨戰|下雨天?|雨天|雨中|濕地"):
        q["weather"] = "rain"
    elif reader.take(r"乾地|沒下雨|晴天"):
        q["weather"] = "dry"
    start_tyre = "胎" in reader.left and reader.take(r"(?:起跑|開場|開局|發車)(?:時|用|的)*")
    for m in reader.take(r"第\s*(\d)\s*(?:停|次進站|次換胎)|首停"):
        q["nth"] = int(m[1] or 1)
    found = next(((s, m) for s, m, pattern in HISTORY_WORDS if reader.take(pattern)), None)
    if start_tyre and not found:
        found, q["nth"] = ("stints", "count"), 1
    if flags and not found:
        found = ("safety_car_choices", "pit_share") if reader.take(r"進站|換胎|進來") else \
                ("safety_cars", "average_start_lap") if reader.take(r"第幾圈|多早") else ("safety_cars", "count") if reader.take(r"幾次|次數|最多次?") else ("safety_cars", "race_share")
    if not found and reader.take(r"(?:進站|換胎)[^,。?]{0,4}(?:幾次|次數|最多|最少)|幾次(?:進站|換胎)|最[常愛](?:進站|換胎)"):
        found = ("pit_stops", "count")
    group = next((g for g, pattern in (("compound", r"(?:哪[一種個]*|什麼|各種)(?:輪胎|胎|配方)"), ("season", r"哪一?[年季]|每[年季]|各[年季]"), ("team", r"哪[一個支]*(?:車)?隊|各隊|每隊"),
                                       ("driver", r"誰|哪[一位個]*車手|各車手"), ("race", r"哪[一幾]*場"), ("track", r"哪[一幾個條座]*(?:賽道|站)")) if reader.take(pattern)), None)
    if group is None:
        group = next((g for g, values in (("driver", named["drivers"]), ("team", named["teams"]), ("season", seasons), ("track", named["tracks"]), ("compound", compounds)) if len(values) > 1), "none")
    q["group_by"] = group
    if reader.take(r"最少|最低|最早|最短|名次最好|最好的名次"):
        q["order"] = "asc"
    if found and found[1] == "average_finish" and group != "none":  # 1st is best, so "highest place" is the smallest number
        q["order"] = "desc" if reader.take(r"最差|最後|墊底") else "asc"
        reader.take(r"最好|最高|最前|最佳")
    for m in reader.take(r"前\s*(\d+)\s*名|頒獎台|冠軍|贏家"):
        q["finish_within"] = int(m[1]) if m[1] else 3 if "頒獎" in m[0] else 1
    if not found:
        return Parsed("history", {}, sure=False)
    asks_which = re.search(r"誰|哪|什麼", tidy(question)) and group == "none"  # "which one" was asked, but not of what
    q = {"subject": found[0], "measure": found[1], **{k: v for k, v in q.items() if v not in ([], None)}}
    return Parsed("history", clean_history(ranked_instead(q, question)), sure=not reader.leftover() and not asks_which)


def ranked_instead(q: dict, question: str) -> dict:
    """"紅牛是不是最常先進站" asks for all teams next to each other, not for one team's number."""
    text = tidy(question)
    if not re.search(r"(?:是不是|是否|算不算)[^,。?]{0,14}最|最[^,。?]{0,14}是不是|是[^,。?]{0,14}最[^,。?]{0,10}(?:嗎|吧|對不對)", text) or re.search(r"哪|誰|什麼", text):
        return q
    named = [(key, column) for key, column in (("drivers", "driver"), ("teams", "team"), ("tracks", "track"), ("compounds", "compound")) if len(q.get(key) or []) == 1 and column in SUBJECTS[q["subject"]]["group_by"]]
    return {**{k: v for k, v in q.items() if k != named[0][0]}, "group_by": named[0][1], "about": q[named[0][0]][0]} if len(named) == 1 and q.get("group_by", "none") in ("none", named[0][1]) else q


def clean_history(q: dict) -> dict:
    """Same question, one spelling: defaults left out, five seasons mean "all"."""
    out = {k: q[k] for k in ("subject", "measure")}
    for key in ("seasons", "tracks", "drivers", "teams", "compounds", "flags"):
        values = sorted(set(q.get(key) or []))
        if values and not (key == "seasons" and values == [2022, 2023, 2024, 2025, 2026]):
            out[key] = values
    column = {"driver": "drivers", "team": "teams", "track": "tracks", "season": "seasons", "compound": "compounds", "flag": "flags"}.get(q.get("group_by"))
    if column and len(out.get(column, [])) == 1:  # one group only: the plain number is the same answer
        q = {**q, "group_by": "none", "order": "desc"}
    for key, default in (("group_by", "none"), ("weather", "any"), ("nth", None), ("finish_within", None), ("lap_from", None), ("lap_to", None), ("order", "desc")):
        if q.get(key) not in (None, default):
            out[key] = q[key]
    if q.get("limit") and q["limit"] != 5:
        out["limit"] = max(1, min(int(q["limit"]), 20))
    return {**out, "about": q["about"]} if q.get("about") else out


# ---------------------------------------------------------------------------- scenario
def rule_scenario(question: str, lap: int) -> Parsed:
    """第 45 圈出安全車、換硬胎……: explicit laps, "now", "next lap" and "in N laps"."""
    reader = Reader(question)
    reader.left = re.sub(r"再(?:過|等|撐|跑|開)\s*(\d+)\s*圈(?:後)?|(?<!第)(?<!\d)(\d+)\s*圈(?:後|之後|以後)", lambda m: f"第{lap + int(m[1] or m[2])}圈", reader.left)
    reader.left = re.sub(r"下一?圈", f"第{lap + 1}圈", reader.left)
    reader.left = re.sub(r"現在|這一?圈|馬上|立刻", f"第{lap}圈", reader.left)
    kind = next((name for name, pattern in FLAGS if re.search(pattern, reader.left)), None)
    scenario = None
    if kind:
        words = next(pattern for name, pattern in FLAGS if name == kind)
        at = r"第?\s*(\d+)\s*(?:圈)?\s*(?:到|至|~|-|–)\s*第?\s*(\d+)\s*圈"
        found = reader.take(rf"{at}[^,。?]{{0,8}}(?:{words})|(?:{words})[^,。?]{{0,8}}{at}")
        if found:
            a, b = [int(x) for x in found[0].groups() if x]
            scenario = {"kind": kind, "start_lap": a, "end_lap": b}
        else:
            found = reader.take(rf"第\s*(\d+)\s*圈[^,。?進換]{{0,8}}(?:{words})|(?:{words})[^,。?進換]{{0,8}}第\s*(\d+)\s*圈")
            if found:
                start = int(next(x for x in found[0].groups() if x))
                lasts = reader.take(r"(?:持續|跑|出|共|待)?(?<![第\d])(?<!第\s)(?:\s*(?<!第\s)(\d+))\s*圈(?:安全車|的安全車|vsc)?")
                scenario = {"kind": kind, "start_lap": start, "end_lap": start + int(lasts[0][1]) - 1 if lasts else None}
            else:
                return Parsed("scenario", {}, sure=False)
        reader.take(words)
    stops = []
    tyres = "|".join(f"(?P<{name}{{0}}>{pattern})" for name, pattern in COMPOUNDS)
    for m in reader.take(rf"(?:(第)?\s*(\d+)\s*圈)?[^,。?第\d]{{0,8}}?(?:換(?:上|成)?|用|上)[^,。?第]{{0,4}}?(?:{tyres.format('')})"):
        compound = next(name for name, _ in COMPOUNDS if m[name])
        # "20 圈換硬胎" without 第 may be a lap or a tyre age, so its lap stays open
        stops.append({"lap": int(m[2]) if m[1] else scenario["start_lap"] if scenario and not m[2] else None, "compound": compound})
    if not stops:
        for m in reader.take(r"第\s*(\d+)\s*圈[^,。?第]{0,6}(?:進站|換胎)"):
            stops.append({"lap": int(m[1]), "compound": None})
    if re.search(r"(?:不|都不|不再|不要|沒)(?:再)?(?:進站|換胎)", reader.left):
        reader.take(r"(?:不|都不|不再|不要|沒)(?:再)?(?:進站|換胎)")
        stops = stops or []
        fields = {"scenario": scenario, "stops": stops}
    else:
        fields = {"scenario": scenario, "stops": stops or None}
    filler = re.sub(r"如果|假如|假設|要是|萬一|若|出現|出來|出|來|進站|換胎|會怎樣|怎麼辦|怎麼樣?|怎樣|會如何|如何|結果|行不行|可行|可以|行|划算|值得|掉|排|第?幾|差|變|能|該|好不好|比較好|比較快|還|再|一|車|他|我|們|那|這|第|跑|完|賽|的話|話|圈", "", reader.leftover())
    sure = (scenario is not None or fields["stops"] is not None) and not filler and all(s["lap"] for s in stops)
    return Parsed("scenario", fields, sure=sure)


# ---------------------------------------------------------------------------- which kind
def classify(question: str, lap: int | None) -> Parsed:
    """The kind of question by rules alone; `sure` is False when the language model should decide."""
    q = tidy(question)
    if re.search(r"排位|桿位", q):
        return Parsed("cannot", {"reason": "資料沒有排位賽與起跑排位，只有每圈結束的名次。"}, sure=not re.search(r"為什麼|如果|假如", q))
    if re.search(CANNOT, q):
        return Parsed("cannot", {"reason": "資料只有 2022–2026 年正賽的圈速、進站、輪胎、名次與賽會訊息，沒有這項。"}, sure=not re.search(r"為什麼|如果|假如", q))
    if re.search(PACE, q) and (re.search(IF, q) or not re.search(rf"{WHY}|{HAPPENED}", q)):  # how hard to drive; "why did he slow down" is still a question about the race
        return Parsed("cannot", {"reason": NO_PACE}, sure=True)
    if re.search(IF, q) and lap:
        if re.search(r"下[^,。?]{0,2}雨|雨[^,。?]{0,3}[下停]|變天|罰|溫度|排位", q) or re.search(RIVAL_ACTS, q) and not re.search(r"安全車|vsc|紅旗", q):
            return Parsed("cannot", {"reason": ONLY_THESE}, sure=True)
        return rule_scenario(question, lap)
    if re.search(WHY, q):
        return Parsed("explain", {}, sure=not re.search(MANY_RACES, q))  # a pattern over many races is not one race's story
    if lap and re.search(HAPPENED, q) and not re.search(rf"{MANY_RACES}|20\d\d|平均|總共|現在|最", q):
        return Parsed("explain", {}, sure=True)
    if lap and re.search(PROPOSAL, q) and not re.search(r"20\d\d|去年|前年|歷年|通常|平均", q):  # a plan of one's own, asked about without "if"
        proposed = rule_scenario(question, lap)
        stops = proposed.fields.get("stops")
        if stops and len(stops) == 1 and stops[0]["compound"] is None and stops[0]["lap"] in (lap, lap + 1) and not proposed.fields["scenario"]:
            return Parsed("now", {}, sure=True)  # "stop now, how many places?" is the short-term question
        if stops:
            return proposed
    past = re.search(r"20\d\d|哪[一幾]?[場站年季]|歷年|歷史|過去|通常|每[年場季]|最[常多少愛]|耐用|耐跑|勝場|冠軍|頒獎台|積分|今年|去年|前年|這\d年|平均|總共|幾次|最久|最長|誰", q)
    plain = not (read_seasons(Reader(question)) or any(read_names(Reader(question), []).values()) or re.search(r"安全車|vsc|紅旗|雨", q))
    present = re.search(r"現在|這一?圈|目前|該|要不要|應不應|需不需要|undercut|超過前車|前車|後車|對手|會[^,。?]{0,3}(?:掉|排|剩)[^,。?]{0,3}幾|出站[^,。?]{0,3}第幾", q)
    if re.search(r"(?:該|要|應該|適合|建議)?\s*換(?:成|上)?\s*(?:什麼|哪[一種個]*)\s*胎|(?:什麼時候|何時|第幾圈|哪一?圈)[^,。?]{0,5}(?:進站|換胎|停)|(?:最快|最好|最佳)的?(?:策略|方案|辦法)|幾停", q) and not past:
        return Parsed("plan", {}, sure=plain)
    if re.search(r"(?:用|是|裝)(?:的是|著)?\s*(?:什麼|哪[一種個]*)\s*胎|胎況|輪胎狀況|(?:用|跑)了?幾圈|目前第幾|現在第幾名|(?:進站|換)過幾次|換過(?:什麼|哪些)胎|近期圈速|stint", q) and not past:
        return Parsed("status", {}, sure=plain)
    if present and re.search(r"進站|換胎|停|超|出站|undercut", q) and not re.search(rf"{MANY_RACES}|20\d\d|平均|哪[一幾]?[場站年季]|最常", q):
        return Parsed("now", {}, sure=plain)
    if past:
        return rule_history(question)
    return Parsed("unclear", {}, sure=False)


# ---------------------------------------------------------------------------- language model
LIST = lambda text: {"type": "array", "items": {"type": "string"}, "description": text}
LAP = lambda text: {"type": "integer", "description": text}
HISTORY_TOOL = {"name": "history", "description": "很多場比賽的統計。只填問題有講的條件。", "input_schema": {"type": "object", "properties": {
    "subject": {"type": "string", "enum": list(SUBJECTS), "description": "pit_stops 進站換胎；stints 一套輪胎用幾圈、起跑胎；undercuts 先進站能否超過前車；safety_car_choices 安全車時車手進不進站；race_results 名次勝場積分退賽；safety_cars 安全車或紅旗本身"},
    "measure": {"type": "string", "enum": list(MEASURES), "description": "pit_stops: count, average_places_lost 掉幾名, average_lap 第幾圈進站｜stints: count, average_laps 用幾圈, longest_laps 最久｜undercuts: success_rate 成功, count 做幾次、最常｜safety_car_choices: pit_share, count｜"
                "race_results: average_finish, wins, podiums, points, retirements, average_stops 換幾次胎, average_gained 平均前進幾名, most_gained 單場追最多名, count 出賽｜safety_cars: count 幾次, race_share 多少比賽有, average_start_lap"},
    "group_by": {"type": "string", "enum": ["none", "season", "race", "track", "driver", "team", "compound", "flag"], "description": "問哪一個、誰、排名，或比較兩個以上時要分組；只問一個數字用 none"},
    "seasons": {"type": "array", "items": {"type": "integer"}, "description": "年份；沒講就不填"}, "tracks": LIST("賽道或站名，照問題寫"), "drivers": LIST("車手三碼"), "teams": LIST("車隊"),
    "compounds": LIST("SOFT/MEDIUM/HARD/INTERMEDIATE/WET；進站題是換上的胎"), "flags": LIST("安全車=SC，虛擬安全車=VSC，紅旗=RED，正常=GREEN"),
    "weather": {"type": "string", "enum": ["any", "rain", "dry"], "description": "雨戰 rain"}, "nth": LAP("第幾次進站；stints 的 1 是起跑胎"),
    "finish_within": LAP("只算完賽名次在前幾名的：冠軍 1、頒獎台 3、積分區 10"), "lap_from": LAP("從第幾圈"), "lap_to": LAP("到第幾圈"),
    "order": {"type": "string", "enum": ["desc", "asc"], "description": "找最少、最早、最短、平均名次最好時用 asc"}}, "required": ["subject", "measure"]}}
WHAT_IF_TOOL = {"name": "what_if", "description": "畫面這場比賽的假設：如果出安全車會怎樣；或使用者自己提的進站辦法（第幾圈換什麼胎、都不進站）行不行。", "input_schema": {"type": "object", "properties": {
    "event": {"type": "string", "enum": ["none", "SC", "VSC", "RED"]}, "start_lap": LAP("事件開始圈"), "end_lap": LAP("事件最後一圈；沒講多久就不填"),
    "stops": {"type": "array", "description": "使用者自己指定的進站，最多 2 次；沒指定就不填", "items": {"type": "object", "properties": {"lap": LAP("跑完第幾圈進站"),
              "tyre": {"type": "string", "enum": ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "unknown"], "description": "紅胎=SOFT，黃胎=MEDIUM，白胎=HARD，綠胎=INTERMEDIATE，藍胎=WET；沒講用 unknown"}}, "required": ["lap", "tyre"]}},
    "no_more_stops": {"type": "boolean", "description": "使用者說不再進站時填 true"}}, "required": ["event"]}}
OTHER_TOOLS = [
    {"name": "explain", "description": "畫面這場比賽裡已經發生的事：為什麼掉名次、被超過、被罰、退賽、輸贏，或那次第幾圈進站、掉幾名。「如果、要是」這種假設不要用。", "input_schema": {"type": "object", "properties": {"driver": {"type": "string", "description": "問哪位車手，三碼"}}}},
    {"name": "current", "description": "畫面這一圈的狀況：現在要不要進站(now)、要系統建議換什麼胎或何時進站(plan)、目前輪胎與名次(status)。",
     "input_schema": {"type": "object", "properties": {"topic": {"type": "string", "enum": ["now", "plan", "status"]}}, "required": ["topic"]}},
    {"name": "cannot", "description": "資料沒有或工具做不到：速度、溫度、下雨、排位、無線電、換胎花幾秒、駕駛方式、超車次數、未來比賽、下注、三次以上進站；以及假設下雨、罰時、別的車手退賽或進站。",
     "input_schema": {"type": "object", "properties": {"reason": {"type": "string", "description": "一句話說缺什麼"}}, "required": ["reason"]}},
]
PARSE_TOOLS = [HISTORY_TOOL, WHAT_IF_TOOL, *OTHER_TOOLS]
PARSE_RULES = """你把 F1 問題轉成一次工具呼叫。不要回答問題，不要猜。
資料是 2022–2026 年正賽；今年是 2026，去年是 2025。
只填問題有講的條件；問題有講但工具沒有的條件，用 cannot。
例：「2025 誰贏最多場」→ history(subject=race_results, measure=wins, group_by=driver, seasons=[2025])
例：「冠軍都用什麼胎起跑」→ history(subject=stints, measure=count, group_by=compound, nth=1, finish_within=1)
例：「法拉利碰到安全車愛不愛進站」→ history(subject=safety_car_choices, measure=pit_share, teams=[Ferrari], flags=[SC])"""


def screen_line(session: str | None, driver: str | None, lap: int | None) -> str:
    if not (session and driver and lap):
        return "畫面沒有選比賽。"
    return f"畫面：{session}，車手 {driver}（問題說「他」「這台」就是 {driver}），已跑完第 {lap} 圈。現在＝{lap}，下一圈＝{lap + 1}，再過 5 圈＝{lap + 5}。"


def settle_now(stops: list[dict] | None, question: str, lap: int | None) -> list[dict] | None:
    """"Now" and "next lap" are laps the program knows; the model is sometimes one off."""
    q = tidy(question)
    if len(stops or []) != 1 or not lap or re.search(r"\d+\s*圈|安全車|vsc|紅旗", q):
        return stops
    at = lap + 1 if re.search(r"下一?圈", q) else lap if re.search(r"現在|這一?圈|馬上|立刻", q) else None
    return [{**stops[0], "lap": at}] if at else stops


def from_llm(name: str, raw: dict, question: str, screen_driver: str | None) -> Parsed:
    """Check and tidy the model's fields; anything the data does not have becomes "cannot".

    Words the program can read by itself (years, tyre colours, flags, names) overrule the model's copy of them.
    """
    seen = Reader(question)
    years = read_seasons(seen)
    names = read_names(seen, years)
    said_flags = [flag for flag, pattern in FLAGS if seen.take(pattern)]
    said_tyres = [tyre for _, tyre in sorted((m.start(), tyre) for tyre, pattern in COMPOUNDS for m in seen.take(pattern))]
    text = tidy(question)
    if name == "history" and screen_driver and re.search(THIS_CAR, text) and not re.search(rf"{MANY_RACES}|20\d\d|平均|總共|歷史|過去|最", text):
        return Parsed("explain", {"driver": screen_driver}, by="llm", sure=True)
    if name == "history" and re.search(START_GAIN, text):
        return Parsed("cannot", {"reason": NO_START}, by="llm", sure=True)
    if name == "history":
        subject, measure = raw.get("subject"), raw.get("measure")
        if measure not in SUBJECTS.get(subject, {"measures": ()})["measures"]:
            owners = [s for s, info in SUBJECTS.items() if measure in info["measures"]]
            if len(owners) != 1:
                return Parsed("unclear", {}, by="llm")
            subject = owners[0]
        seasons = years or sorted({int(y) for y in raw.get("seasons") or [] if str(y).isdigit()})
        if any(y not in range(2022, THIS_YEAR + 1) for y in seasons):
            return Parsed("cannot", {"reason": "資料只有 2022–2026 年。"}, by="llm", sure=True)
        q, missing = {"subject": subject, "measure": measure, "seasons": seasons}, []
        for key, find in (("drivers", find_driver), ("teams", find_team)):
            q[key] = [found for value in raw.get(key) or [] if (found := find(value)) or missing.append(value)]
        q["tracks"] = [t for value in raw.get("tracks") or [] for t in (find_tracks(value, seasons) or missing.append(value) or [])]
        columns = SUBJECTS[subject]["group_by"]
        for key, column in (("drivers", "driver"), ("teams", "team"), ("tracks", "track")):  # a name in the question is a condition
            mine = names[key] if column in columns else []
            q[key] = mine if len(mine) >= len(q[key]) else list(dict.fromkeys(q[key] + mine))
        q["compounds"] = list(dict.fromkeys(said_tyres)) or [c for c in raw.get("compounds") or [] if "compound" in columns and c in {name for name, _ in COMPOUNDS}]
        q["flags"] = said_flags or [f for f in raw.get("flags") or [] if "flag" in columns and f in ("GREEN", "SC", "VSC", "RED")]
        for key in ("group_by", "weather", "nth", "finish_within", "lap_from", "lap_to", "order"):
            if raw.get(key) not in (None, "", 0):
                q[key] = raw[key]
        if len(q["drivers"]) > 1 and re.search(r"跑[贏輸]|對戰|[贏輸]過?(?:對方|隊友)", text):  # who beat whom in each race is not one of the statistics
            return Parsed("cannot", {"reason": "沒有兩位車手每場互比的統計，可以改問兩人的平均名次、勝場或積分。"}, by="llm", sure=True)
        if missing:
            return Parsed("cannot", {"reason": f"資料裡找不到 {'、'.join(map(str, missing))}。"}, by="llm", sure=True)
        q = ranked_instead(q, question)
        if screen_driver and q.get("group_by") == "driver" and not q["drivers"] and not q.get("about") and re.search(r"是不是[^,。?]{0,2}[他她]|[他她][^,。?]{0,2}是不是", text):
            q["about"] = screen_driver  # "is he the one with the most retirements?"
        return Parsed("history", clean_history(q), by="llm", sure=True)
    if name == "what_if" and re.search(RIVAL_ACTS, tidy(question)) and not said_flags:
        return Parsed("cannot", {"reason": ONLY_THESE}, by="llm", sure=True)
    if name == "what_if":
        event = said_flags[0] if len(said_flags) == 1 else raw.get("event")
        end = raw.get("end_lap")
        if end and raw.get("start_lap") and not {int(end), int(end) - int(raw["start_lap"]) + 1, int(end) - int(raw["start_lap"])} & {int(n) for n in re.findall(r"\d+", text)}:
            raw = {**raw, "end_lap": None}  # how long it lasts was not said, so the usual length is used and shown
        scenario = None if event not in ("SC", "VSC", "RED") or not raw.get("start_lap") else {"kind": event, "start_lap": int(raw["start_lap"]), "end_lap": int(raw["end_lap"]) if raw.get("end_lap") else None}
        stops = [{"lap": int(s["lap"]), "compound": None if s.get("tyre") in (None, "unknown") else s["tyre"]} for s in raw.get("stops") or [] if s.get("lap")]
        if not scenario and not said_flags and not stops and raw.get("start_lap"):  # "晚五圈再進呢": a lap without an event is the stop
            stops = [{"lap": int(raw["start_lap"]), "compound": None}]
        if len(said_tyres) == len(stops):
            stops = [{**s, "compound": tyre} for s, tyre in zip(sorted(stops, key=lambda s: s["lap"]), said_tyres)]
        if len(stops) > 2:
            return Parsed("cannot", {"reason": "模擬最多只能算兩次進站。"}, by="llm", sure=True)
        fields = {"scenario": scenario, "stops": [] if raw.get("no_more_stops") and not stops else stops or None}
        return Parsed("scenario", fields, by="llm", sure=True) if scenario or fields["stops"] is not None else Parsed("unclear", {}, by="llm")
    if name == "explain" and re.search(IF, tidy(question)):
        return Parsed("cannot", {"reason": ONLY_THESE}, by="llm", sure=True)
    if name == "explain":
        return Parsed("explain", {"driver": find_driver(raw.get("driver") or "") or screen_driver}, by="llm", sure=True)
    if name == "current" and raw.get("topic") in ("now", "plan", "status"):
        return Parsed(raw["topic"], {}, by="llm", sure=True)
    if name == "cannot":
        return Parsed("cannot", {"reason": str(raw.get("reason") or "資料沒有這項。")[:80]}, by="llm", sure=True)
    return Parsed("unclear", {}, by="llm")
