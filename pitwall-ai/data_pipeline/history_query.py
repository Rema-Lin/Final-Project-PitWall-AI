"""Cross-race statistics from the cached races: a fixed menu of tables, filters and measures.

Everything describes the past ("what happened"), never a prediction. A query can only name things on
the menu below; there is no SQL and no free text, so an unsupported question is refused instead of
being answered with a guess.

    python -m data_pipeline.history_query        # rebuild data/history after adding races
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.classification import announced_laps, load_classification
from data_pipeline.names import FLAGS, TRACKS, TYRES, race_name, team_name
from data_pipeline.race_control import race_control
from ml.short_term import WET, lap_features, tyre_stops, undercut_pairs

ROOT = Path(__file__).resolve().parents[1]
TABLE_VERSION = 3  # raise when race_tables() changes
COMMON = ("season", "race", "track", "driver", "team")
# subject -> what one row is, the measures it allows, and the columns that may group it.
SUBJECTS = {
    "pit_stops": {"row": "進站換胎", "measures": ("count", "average_places_lost", "average_lap"), "group_by": (*COMMON, "compound", "flag"), "nth": True, "finish": True},
    "stints": {"row": "一套輪胎的使用", "measures": ("count", "average_laps", "longest_laps"), "group_by": (*COMMON, "compound"), "nth": True, "finish": True},
    "undercuts": {"row": "先進站", "measures": ("success_rate", "count"), "group_by": COMMON},
    "safety_car_choices": {"row": "安全車或虛擬安全車期間的選擇", "measures": ("pit_share", "count"), "group_by": (*COMMON, "flag", "compound")},
    "race_results": {"row": "車手的一場比賽", "measures": ("average_finish", "wins", "podiums", "points", "retirements", "average_stops", "average_gained", "most_gained", "count"), "group_by": COMMON, "finish": True},
    "safety_cars": {"row": "安全車、虛擬安全車或紅旗", "measures": ("count", "race_share", "average_start_lap"), "group_by": ("season", "race", "track", "flag")},
}
# measure -> name, unit, how to combine rows, column
MEASURES = {
    "count": ("次數", "次", "count", None), "average_places_lost": ("平均掉幾名", "名", "mean", "places_lost"), "average_lap": ("平均在第幾圈", "圈", "mean", "lap"),
    "average_laps": ("平均用幾圈", "圈", "mean", "laps"), "longest_laps": ("最多用幾圈", "圈", "max", "laps"), "success_rate": ("成功率", "%", "share", "won"),
    "pit_share": ("進站比例", "%", "share", "pitted"), "average_finish": ("平均完賽名次", "名", "mean", "finish"), "wins": ("勝場", "場", "sum", "win"),
    "podiums": ("前三名次數", "次", "sum", "podium"), "retirements": ("沒完賽次數", "次", "sum", "retired"), "average_stops": ("平均換胎次數", "次", "mean", "stops"),
    "points": ("積分", "分", "sum", "points"), "race_share": ("有出現的比賽比例", "%", "race_share", None), "average_start_lap": ("平均在第幾圈開始", "圈", "mean", "lap"),
    "average_gained": ("平均前進幾名", "名", "mean", "gained"), "most_gained": ("單場前進幾名", "名", "max", "gained"),
}


# ---------------------------------------------------------------------------- tables
def race_tables(root: Path, meta: dict) -> dict[str, list[dict]]:
    sid = meta["session_id"]
    frame = pd.read_parquet(root / "data" / "processed" / f"{sid}.parquet")
    features = lap_features(frame, announced_laps(meta, root))
    # A rain race: at least half of the cars used rain tyres.
    rain = frame.loc[frame["compound"].isin(WET), "driver"].nunique() >= frame["driver"].nunique() / 2
    base = {"session_id": sid, "season": int(meta["season"]), "track": meta["track"], "race": sid, "rain": bool(rain)}
    teams = {d: team_name(t) for d, t in features.groupby("driver")["team"].last().items()}
    official = (load_classification(root, sid) or {"rows": []})["rows"]
    finish = {r["driver"]: r["position"] for r in official}
    index = features.set_index(["driver", "lap"])
    order = features.sort_values("end_s").groupby("lap")["driver"].agg(list).to_dict()
    place = lambda driver, lap: order[lap].index(driver) + 1 if driver in order.get(lap, []) else None
    neutral = [p for p in (race_control(root, sid, frame) or {"periods": []})["periods"] if p["kind"] in ("SC", "VSC", "RED")]
    known = lambda compound: compound if compound in TYRES else None
    leader = features.groupby("lap")["end_s"].min().sort_index()
    lap_of = lambda t: int(min(np.searchsorted(leader.to_numpy(), t) + 1, len(leader)))

    stops = tyre_stops(frame)
    stops = stops.loc[stops["stop"]].sort_values(["driver", "lap"])
    pits, by_car = [], {}
    for row in stops.itertuples(index=False):
        entry = index.loc[(row.driver, row.lap)]
        by_car.setdefault(row.driver, []).append((float(entry["end_s"]), int(row.lap)))
        flag = next((p["kind"] for p in neutral if p["start_s"] <= entry["end_s"] <= p["end_s"]), "GREEN")
        before, after = place(row.driver, row.lap - 1), place(row.driver, row.lap + 1)
        pits.append({**base, "driver": row.driver, "team": teams[row.driver], "lap": int(row.lap), "nth": len(by_car[row.driver]), "compound": known(row.new_compound),
                     "old_compound": known(entry["compound"]), "flag": flag, "position_before": before, "position_after": after,
                     "places_lost": None if before is None or after is None else after - before, "finish": finish.get(row.driver)})

    stints = []
    for driver, group in features.groupby("driver", sort=False):
        laps, edges = group["lap"].astype(int), [0, *[n for _, n in by_car.get(driver, [])], 999]
        for nth, (low, high) in enumerate(zip(edges, edges[1:]), 1):
            used = group.loc[laps.gt(low) & laps.le(high)]
            single = used["compound"].nunique() == 1  # a gap in the tyre record can hide a stop: such a stint stays unknown
            if len(used):
                stints.append({**base, "driver": driver, "team": teams[driver], "nth": nth, "lap": int(used["lap"].min()),
                               "compound": known(used["compound"].iloc[0]) if single else None,
                               "laps": len(used) if single and known(used["compound"].iloc[0]) else None, "finish": finish.get(driver)})

    duels = [{**base, "driver": p.attacker, "team": teams[p.attacker], "rival": p.rival, "lap": int(p.lap) + 1, "gap_s": round(p.gap_s, 2),
              "answered": bool(p.answered), "won": None if not p.scored else float(p.won)} for p in undercut_pairs(frame, features).itertuples(index=False)]

    choices, flags = [], []
    for period in neutral:
        lap = lap_of(period["start_s"])
        flags.append({**base, "flag": period["kind"], "lap": lap, "minutes": round((period["end_s"] - period["start_s"]) / 60, 1)})
        if period["kind"] == "RED":
            continue
        running = features.loc[features["end_s"].le(period["start_s"])].sort_values("lap").groupby("driver").tail(1)
        for car in running.itertuples(index=False):
            if period["start_s"] - car.end_s > 200 or car.laps_left < 1:
                continue  # already out of the race, or finishing
            stopped = [n for t, n in by_car.get(car.driver, []) if period["start_s"] <= t <= period["end_s"]]
            choices.append({**base, "flag": period["kind"], "driver": car.driver, "team": teams[car.driver], "lap": lap, "compound": known(car.compound),
                            "pitted": float(bool(stopped)), "pit_lap": stopped[0] if stopped else None})

    results = [{**base, "driver": r["driver"], "team": team_name(r["team"]), "lap": None, "finish": r["position"], "win": float(r["position"] == 1),
                "podium": float(r["position"] is not None and r["position"] <= 3), "retired": float(not r["finished"] and r["status"] != "DNS"), "points": r["points"],
                "stops": len(by_car.get(r["driver"], [])) if r["laps_completed"] else None,
                "gained": first - r["position"] if (first := place(r["driver"], 1)) and r["position"] and r["finished"] else None} for r in official]
    return {"pit_stops": pits, "stints": stints, "undercuts": duels, "safety_car_choices": choices, "race_results": results, "safety_cars": flags}


def _job(job):
    return race_tables(Path(job[0]), job[1])


def _manifest(root: Path) -> list[dict]:
    return json.loads((Path(root) / "data" / "manifest.json").read_text(encoding="utf-8"))


def signature(root: Path) -> str:
    """Changes when a race is added or its processed file changes, so stale tables are never used."""
    digest = hashlib.sha256(str(TABLE_VERSION).encode())
    for meta in _manifest(root):
        digest.update(f"{meta['session_id']}:{(Path(root) / 'data' / 'processed' / (meta['session_id'] + '.parquet')).stat().st_size}".encode())
    return digest.hexdigest()


def build(root: Path = ROOT, workers: int = 4) -> dict:
    manifest, out = _manifest(root), Path(root) / "data" / "history"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_job, [(str(root), m) for m in manifest], chunksize=4))
    out.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for name in SUBJECTS:
        table = pd.DataFrame([row for part in parts for row in part[name]])
        table.to_parquet(out / f"{name}.parquet", index=False)
        sizes[name] = len(table)
    (out / "signature.json").write_text(json.dumps({"signature": signature(root), "races": len(manifest), "rows": sizes}, indent=1), encoding="utf-8")
    _read.cache_clear()
    return sizes


@lru_cache(maxsize=2)
def _read(root: str, stamp: int) -> dict[str, pd.DataFrame]:
    path = Path(root) / "data" / "history"
    if json.loads((path / "signature.json").read_text(encoding="utf-8"))["signature"] != signature(Path(root)):
        raise FileNotFoundError("跨場統計表過期，請執行 python -m data_pipeline.history_query")
    tables = {name: pd.read_parquet(path / f"{name}.parquet") for name in SUBJECTS}
    rain = tables["race_results"].drop_duplicates("session_id").set_index("session_id")["rain"].to_dict()
    tables["races"] = pd.DataFrame([{"session_id": m["session_id"], "race": m["session_id"], "season": int(m["season"]), "track": m["track"],
                                     "rain": rain.get(m["session_id"], False)} for m in _manifest(Path(root))])
    return tables


def tables(root: Path) -> dict[str, pd.DataFrame]:
    stamp = Path(root) / "data" / "history" / "signature.json"
    if not stamp.exists():
        raise FileNotFoundError("還沒有跨場統計表，請執行 python -m data_pipeline.history_query")
    return _read(str(root), stamp.stat().st_mtime_ns)


# ---------------------------------------------------------------------------- queries
def refuse(text: str):
    raise ValueError(f"unsupported_query: {text}")


def label(group: str, value) -> str:
    return {"race": race_name, "track": lambda v: TRACKS.get(v, v), "compound": lambda v: TYRES.get(v, v), "flag": lambda v: FLAGS.get(v, v),
            "season": lambda v: f"{v} 年"}.get(group, str)(value)


def run(root: Path, query: dict) -> dict:
    subject, measure, group = query["subject"], query["measure"], query.get("group_by", "none")
    menu, data = SUBJECTS[subject], tables(root)
    if measure not in menu["measures"]:
        refuse(f"「{menu['row']}」只能算：{'、'.join(MEASURES[m][0] for m in menu['measures'])}")
    if group != "none" and group not in menu["group_by"]:
        refuse(f"「{menu['row']}」不能依 {group} 分組")
    rows, scope, words = data[subject], data["races"], []
    for key, column in (("seasons", "season"), ("tracks", "track"), ("drivers", "driver"), ("teams", "team"), ("compounds", "compound"), ("flags", "flag")):
        wanted = [team_name(v) for v in query.get(key) or []] if key == "teams" else list(query.get(key) or [])
        if not wanted:
            continue
        if column not in rows:
            refuse(f"「{menu['row']}」沒有這個條件：{column}")
        unknown = [v for v in wanted if v not in set(rows[column].dropna().unique()) and not (column in scope and v in set(scope[column]))]
        if unknown:
            raise ValueError(f"no_such_value: 資料裡沒有 {'、'.join(label(column, v) for v in unknown)}")
        rows = rows.loc[rows[column].isin(wanted)]
        if column in scope:
            scope = scope.loc[scope[column].isin(wanted)]
        words.append("或".join(label(column, v) for v in wanted))
    if query.get("weather", "any") != "any":
        rain = query["weather"] == "rain"
        rows, scope = rows.loc[rows["rain"].eq(rain)], scope.loc[scope["rain"].eq(rain)]
        words.append("雨戰" if rain else "沒下雨的比賽")
    if query.get("nth") is not None:
        if not menu.get("nth"):
            refuse(f"「{menu['row']}」沒有第幾次的條件")
        rows = rows.loc[rows["nth"].eq(query["nth"])]
        words.append(("起跑胎" if query["nth"] == 1 else f"第 {query['nth']} 套輪胎") if subject == "stints" else f"第 {query['nth']} 次進站")
    if query.get("finish_within") is not None:
        if not menu.get("finish"):
            refuse(f"「{menu['row']}」沒有名次條件")
        rows = rows.loc[rows["finish"].le(query["finish_within"])]
        words.append("冠軍" if query["finish_within"] == 1 else f"前 {query['finish_within']} 名")
    low, high = query.get("lap_from"), query.get("lap_to")
    if low is not None or high is not None:
        if subject == "race_results":
            refuse("比賽結果沒有圈數條件")
        rows = rows.loc[rows["lap"].between(low or 1, high or 999)]
        words.append(f"第 {low} 圈以後" if high is None else f"第 {high} 圈以前" if low is None else f"第 {low}–{high} 圈")
    name, unit, kind, column = MEASURES[measure]
    used = rows if column is None else rows.loc[rows[column].notna()]
    found = []
    if kind == "race_share":
        parts = [("全部", scope)] if group == "none" else [(k, scope.loc[scope[group].eq(k)]) for k in scope[group].unique()] if group in scope else refuse("這個比例只能依年份、賽道或比賽分組")
        happened = set(used["session_id"])
        found = [{"key": k, "value": float(p["session_id"].isin(happened).mean()), "cases": len(p), "hits": int(p["session_id"].isin(happened).sum())} for k, p in parts if len(p)]
    else:
        for key, part in used.groupby(used[group] if group != "none" else pd.Series("全部", index=used.index), sort=False):
            value = {"count": len(part)}.get(kind) if kind == "count" else {"mean": "mean", "share": "mean", "sum": "sum", "max": "max"}[kind]
            found.append({"key": key, "value": float(value if kind == "count" else getattr(part[column], value)()), "cases": len(part),
                          **({"hits": int(part[column].sum())} if kind == "share" else {})})
    once = group == "race" and subject == "race_results" and len(query.get("drivers") or []) == 1  # one driver has one result per race
    minimum = query.get("min_cases", 3) if group != "none" and kind in ("mean", "share", "race_share") and not once else 1
    kept = [r for r in found if r["cases"] >= minimum]
    sign = -1 if query.get("order", "desc") == "desc" else 1
    kept.sort(key=lambda r: (sign * r["value"], -r["cases"], str(r["key"])))
    shown = [{**r, "key": r["key"].item() if isinstance(r["key"], np.generic) else r["key"], "label": label(group, r["key"]), "value": round(r["value"], 4)} for r in kept[:query.get("limit", 5)]]
    return {"mode": "historical_statistics", "query": query, "subject": menu["row"], "measure": name, "unit": unit, "conditions": words or ["2022–2026 全部比賽"], "group_by": group,
            "rows": shown, "groups": len(found), "small_groups_left_out": len(found) - len(kept), "min_cases": minimum, "matching_rows": len(rows), "used_rows": len(used),
            "races": int(len(scope) if kind == "race_share" else used["session_id"].nunique()), "examples": _examples(used, group, shown, column, kind),
            "note": "歷史統計，不是預測。" + ("只算前車 6 圈內也進站、途中沒有安全車的情況。" if measure == "success_rate" else "從第 1 圈結束算到完賽，資料沒有起跑排位。" if measure in ("average_gained", "most_gained") else "")}


def _examples(rows: pd.DataFrame, group: str, shown: list[dict], column: str | None, kind: str) -> list[dict]:
    """Races the reader can open: from the groups shown first, only rows where the counted thing happened."""
    picked = rows if group == "none" else rows.loc[rows[group].isin([r["key"] for r in shown])]
    if column in ("won", "pitted", "win", "podium", "retired"):
        picked = picked.loc[picked[column].eq(1)]
    elif kind == "max" and len(picked):
        picked = picked.loc[picked[column].eq(picked.groupby(group)[column].transform("max") if group != "none" else picked[column].max())]
    if group != "none":
        picked = picked.assign(_rank=picked[group].map({r["key"]: i for i, r in enumerate(shown)}))
    else:
        picked = picked.assign(_rank=0)
    picked = picked.sort_values(["_rank", "season", "session_id"], ascending=[True, False, True], kind="stable").drop_duplicates("session_id").head(5)
    return [{"session_id": r["session_id"], "race": race_name(r["session_id"]), "driver": r.get("driver"), "lap": None if pd.isna(r.get("lap")) else int(r["lap"])}
            for r in picked.to_dict("records")]


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
