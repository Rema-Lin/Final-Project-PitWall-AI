"""Plain Chinese names for races, teams and tyres, and the way back from what a person types."""
from __future__ import annotations

import re

TYRES = {"SOFT": "軟胎", "MEDIUM": "中性胎", "HARD": "硬胎", "INTERMEDIATE": "半雨胎", "WET": "全雨胎"}
FLAGS = {"GREEN": "正常", "SC": "安全車", "VSC": "虛擬安全車", "RED": "紅旗"}
# Same station names as the race menu on screen (TRACK_LABELS in frontend/app.js).
TRACKS = {
    "abudhabi": "阿布達比站", "australia": "澳洲站", "austria": "奧地利站", "azerbaijan": "亞塞拜然站", "bahrain": "巴林站", "barcelona": "巴塞隆納站",
    "belgium": "比利時站", "canada": "加拿大站", "china": "中國站", "emiliaromagna": "艾米利亞－羅馬涅站", "france": "法國站", "greatbritain": "英國站",
    "hungary": "匈牙利站", "italy": "義大利站", "japan": "日本站", "kualalumpur": "巴林站（吉隆坡）", "lasvegas": "拉斯維加斯站", "madrid": "西班牙站（馬德里）",
    "mexicocity": "墨西哥城站", "miami": "邁阿密站", "monaco": "摩納哥站", "netherlands": "荷蘭站", "qatar": "卡達站", "saopaulo": "巴西站",
    "saudiarabia": "沙烏地阿拉伯站", "singapore": "新加坡站", "spain": "西班牙站", "unitedstates": "美國站",
}
TRACK_WORDS = {
    "abudhabi": ("阿布達比", "阿布扎比", "亞斯碼頭", "abu dhabi", "yas marina"), "australia": ("澳洲", "澳大利亞", "墨爾本", "melbourne", "australia"),
    "austria": ("奧地利", "紅牛環", "red bull ring", "spielberg", "austria"), "azerbaijan": ("亞塞拜然", "巴庫", "baku", "azerbaijan"),
    "bahrain": ("巴林", "sakhir", "bahrain"), "barcelona": ("巴塞隆納", "巴塞羅那", "barcelona"), "belgium": ("比利時", "斯帕", "spa", "belgium"),
    "canada": ("加拿大", "蒙特婁", "montreal", "canada"), "china": ("中國", "上海", "shanghai", "china"),
    "emiliaromagna": ("艾米利亞", "伊莫拉", "imola", "emilia"), "france": ("法國", "保羅里卡", "paul ricard", "france"),
    "greatbritain": ("英國", "銀石", "silverstone", "britain", "british"), "hungary": ("匈牙利", "布達佩斯", "hungaroring", "hungary"),
    "italy": ("義大利", "蒙扎", "蒙札", "monza", "italy"), "japan": ("日本", "鈴鹿", "suzuka", "japan"), "kualalumpur": ("吉隆坡", "馬來西亞", "雪邦", "sepang", "kuala lumpur"),
    "lasvegas": ("拉斯維加斯", "賭城", "las vegas", "vegas"), "madrid": ("馬德里", "madring", "madrid"), "mexicocity": ("墨西哥", "mexico"),
    "miami": ("邁阿密", "miami"), "monaco": ("摩納哥", "monaco"), "netherlands": ("荷蘭", "贊德沃特", "zandvoort", "netherlands", "dutch"),
    "qatar": ("卡達", "盧賽爾", "losail", "lusail", "qatar"), "saopaulo": ("巴西", "聖保羅", "英特拉格斯", "interlagos", "sao paulo", "são paulo", "brazil"),
    "saudiarabia": ("沙烏地", "沙特", "吉達", "jeddah", "saudi"), "singapore": ("新加坡", "濱海灣", "singapore"), "spain": ("西班牙", "spain", "spanish"),
    "unitedstates": ("美國", "奧斯汀", "austin", "cota", "united states"),
}
DRIVERS = {
    "ALB": ("albon", "阿爾本", "艾朋"), "ALO": ("alonso", "阿隆索", "頭哥"), "ANT": ("antonelli", "安東內利"), "BEA": ("bearman", "貝爾曼"), "BOR": ("bortoleto", "博托萊托"),
    "BOT": ("bottas", "波塔斯", "博塔斯"), "CAM": ("camara", "câmara"), "COL": ("colapinto", "科拉平托"), "DEV": ("de vries", "德弗里斯"), "DOO": ("doohan", "杜漢"),
    "GAS": ("gasly", "加斯利"), "HAD": ("hadjar", "哈賈爾"), "HAM": ("hamilton", "漢米爾頓", "漢密爾頓", "老漢"), "HIR": ("hirakawa", "平川亮"),
    "HUL": ("hulkenberg", "hülkenberg", "霍肯伯格", "浩肯伯格", "綠巨人"), "LAT": ("latifi", "拉提菲"), "LAW": ("lawson", "勞森", "洛森"), "LEC": ("leclerc", "勒克萊爾", "雷克萊爾", "勒克雷爾", "勒克雷", "小勒"),
    "LIN": ("lindblad", "林德布拉德"), "MAG": ("magnussen", "馬格努森"), "MSC": ("mick schumacher", "schumacher", "舒馬赫", "舒馬克"), "NOR": ("norris", "諾里斯"),
    "OCO": ("ocon", "奧康", "歐康"), "PER": ("perez", "pérez", "培瑞茲", "佩雷茲", "裴瑞茲"), "PIA": ("piastri", "皮亞斯特里"), "RIC": ("ricciardo", "里卡多"), "RUS": ("russell", "羅素", "拉塞爾"),
    "SAI": ("sainz", "塞恩斯", "賽恩斯"), "SAR": ("sargeant", "薩金特"), "STR": ("stroll", "史托爾", "斯托爾", "史特羅爾", "太子"), "TSU": ("tsunoda", "角田"), "VER": ("verstappen", "維斯塔潘", "維斯塔本", "潘子", "小潘"),
    "VET": ("vettel", "維特爾", "維泰爾", "小維"), "ZHO": ("zhou", "周冠宇"),
}
# One name per team across seasons; the official pages append the engine maker ("McLaren Mercedes").
TEAMS = {
    "Sauber": ("alfa romeo", "kick sauber", "sauber", "愛快", "索伯"), "Racing Bulls": ("alphatauri", "racing bulls", "rb ", "小紅牛"), "Red Bull": ("red bull", "紅牛"),
    "Alpine": ("alpine",), "Aston Martin": ("aston martin", "奧斯頓馬丁", "阿斯頓馬丁"), "Haas": ("haas", "哈斯"), "McLaren": ("mclaren", "麥拉倫", "邁凱倫"),
    "Mercedes": ("mercedes", "賓士", "梅賽德斯"), "Williams": ("williams", "威廉斯"), "Ferrari": ("ferrari", "法拉利"), "Audi": ("audi", "奧迪"), "Cadillac": ("cadillac", "凱迪拉克"),
}


def race_name(session_id: str) -> str:
    season, track = session_id[:4], session_id[5:].rsplit("_", 1)[0]
    return f"{season} 年{TRACKS.get(track, track)}"


def team_name(text: str) -> str:
    """Canonical team; the longest leading match wins so "McLaren Mercedes" is McLaren."""
    low = str(text).strip().lower() + " "
    return next((name for name, words in TEAMS.items() for word in words if low.startswith(word)), str(text).strip())


def find_driver(text: str) -> str | None:
    low = str(text).strip().lower()
    if low.upper() in DRIVERS:
        return low.upper()
    return next((code for code, words in DRIVERS.items() if any(word in low for word in words)), None)


def find_team(text: str) -> str | None:
    low = str(text).strip().lower() + " "
    return next((name for name, words in TEAMS.items() if any(re.search(rf"(?<![a-z]){re.escape(word)}", low) for word in words)), None)


def find_tracks(text: str, seasons=()) -> list[str]:
    """Track keys for a place name. 2026 moved stations: Bahrain ran at Kuala Lumpur, Spain at Madrid, and
    the Barcelona circuit kept its own round, so one name can mean different keys in different years."""
    low = str(text).strip().lower()
    key = low if low in TRACKS else next((k for k, words in TRACK_WORDS.items() if any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", low) for w in words)), None)
    if key is None:
        return []
    by_year = {"bahrain": ("bahrain", "kualalumpur"), "spain": ("spain", "madrid"), "barcelona": ("spain", "barcelona")}.get(key)
    if by_year is None:
        return [key]
    years = set(seasons) or {2025, 2026}
    return [name for name, wanted in zip(by_year, (any(y != 2026 for y in years), 2026 in years)) if wanted]
