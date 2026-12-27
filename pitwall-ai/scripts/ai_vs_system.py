"""The same AI model with and without the system: where does a car rejoin if it stops now?

Real 2025-2026 stops, so the answer is what happened. Each stop is asked three ways: the model with only the race, driver
and lap; the model with the numbers the tool uses, working it out itself; and the website's four roles. The stops, the
wording and the scoring are saved before the first question, and every reply is kept.

These races were seen while the system was built. This compares ways of using the AI; it is not a new score for the system.

    python -m scripts.ai_vs_system --plan      # choose the stops and freeze the wording; asks nothing
    python -m scripts.ai_vs_system             # ask what is still missing (about half an hour), then write the report
    python -m scripts.ai_vs_system --report    # rewrite the report from the saved replies
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import time

import numpy as np
import pandas as pd

from agents.context import ScreenContext
from data_pipeline.classification import announced_laps
from data_pipeline.names import TRACKS, TYRES
from data_pipeline.store import RaceStore
from ml.short_term import field_at, lap_features
from scripts.blind_backtest import ROOT, compare, protocol

OUT = ROOT / "reports" / "ai_vs_system"
STOPS = ROOT / "reports" / "blind" / "accuracy_by_season.json"
SEED, PER_RACE, SEASONS = 20261227, 3, (2025, 2026)
ALONE, WITH_DATA, WEBSITE = "alone", "with_data", "website"
WAYS = {ALONE: "同一個 AI，只告訴它比賽、車手和圈數", WITH_DATA: "同一個 AI，給它工具用的資料，自己推算", WEBSITE: "**網站的 AI 助理（四個角色＋工具）**"}
OTHERS = {"position": "系統的工具，不經過 AI", "fixed_18": "固定算 18 秒，不用 AI", "simple": "固定算 23 秒，不用 AI"}
SYSTEM = "你是 F1 比賽分析師，用繁體中文回答。"
TASK = ("{race}正賽，{driver} 已經跑完第 {lap} 圈，現在第 {now} 名。如果 {driver} 在第 {pit} 圈結束時進站換胎，到第 {out} 圈（出站圈）跑完時，會排第幾名？\n")
ALONE_TEXT = TASK + "可以先用一兩句話說明，最後一行只寫「名次：數字」。如果沒辦法判斷，最後一行寫「名次：不知道」。"
DATA_TEXT = TASK + ("這條賽道進站一次大約多花 {loss} 秒。{driver} 最近每圈 {pace} 秒，{tyre}。\n"
                    "其他車現在的狀況（差距：負數是在 {driver} 前面幾秒，正數是在後面幾秒）：\n{cars}\n"
                    "其他車也可能在這兩圈進站。請先簡短推算，最後一行只寫「名次：數字」。")
WEBSITE_TEXT = "現在進站會排第幾？"
SCORING = "平均差幾名、完全猜中、差 1 名以內，都只算有給名次的回答；沒給名次的另外列。和工具比時，只比兩邊都有名次的同一批進站，區間以場為單位重抽。"


# ---------------------------------------------------------------------------- questions
def choose() -> list[dict]:
    """Up to three real stops from each race, drawn with a fixed seed."""
    stops = pd.DataFrame(json.loads(STOPS.read_text(encoding="utf-8"))["stops"])
    stops = stops.loc[stops["season"].isin(SEASONS)].sort_values(["session_id", "lap", "driver"])
    rng, picked = np.random.default_rng(SEED), []
    for _, race in stops.groupby("session_id"):
        picked.append(race.iloc[sorted(rng.choice(len(race), min(PER_RACE, len(race)), replace=False))])
    kept = ["session_id", "driver", "lap", "now", "actual", *OTHERS]
    return [{"id": f"{r['session_id']}-{r['driver']}-{r['lap']}", **r} for r in pd.concat(picked)[kept].to_dict("records")]


def race_name(session_id: str) -> str:
    season, track = session_id.split("_")[:2]
    return f"{season} 年{TRACKS[track]}"


def wording(case: dict, store, engine, metas: dict) -> dict:
    """The two questions for the model on its own. The data are the tool's own inputs at that moment."""
    meta = metas[case["session_id"]]
    me, rivals = field_at(lap_features(store.laps(case["session_id"]), announced_laps(meta, ROOT)), case["driver"], case["lap"])
    gap = rivals["end_s"] + np.maximum(int(me["lap"]) - rivals["lap"], 0) * rivals["pace_s"] - me["end_s"]
    rows = rivals.assign(gap=gap).sort_values("gap")
    tyre = lambda car: f"{TYRES.get(car.compound, '輪胎不明')}，胎齡" + (f" {car.tyre_age:.0f} 圈" if np.isfinite(car.tyre_age) else "不明")
    cars = "\n".join(f"{r.driver}：差距 {r.gap:+.1f} 秒，最近每圈 {r.pace_s:.2f} 秒，{tyre(r)}，進站過 {int(r.stops_done)} 次"
                     + ("，正在進站" if r.pit_in else "") for r in rows.itertuples())
    told = {"race": race_name(case["session_id"]), "driver": case["driver"], "lap": case["lap"], "now": case["now"], "pit": case["lap"] + 1, "out": case["lap"] + 2,
            "loss": engine.loss(meta["race"])[0], "pace": f"{me['pace_s']:.2f}", "tyre": tyre(me), "cars": cars}
    return {ALONE: ALONE_TEXT.format(**told), WITH_DATA: DATA_TEXT.format(**told), WEBSITE: WEBSITE_TEXT}


def plan() -> dict:
    from simulator.short_term import ShortTerm
    target = OUT / "plan.json"
    if target.exists():
        raise SystemExit("題目已經定好，不能重選：reports/ai_vs_system/plan.json")
    store = RaceStore(ROOT)
    engine, metas = ShortTerm(store, ROOT), {m["session_id"]: m for m in json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))}
    cases = [{**case, "questions": wording(case, store, engine, metas)} for case in choose()]
    record = {"planned_at_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED, "per_race": PER_RACE, "scoring": SCORING, "system_prompt": SYSTEM,
              "races": len({c["session_id"] for c in cases}), "cases": cases}
    record["sha256"] = digest(cases)
    OUT.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return record


def digest(cases: list[dict]) -> str:
    return hashlib.sha256(json.dumps(cases, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------- answers
def last_position(text: str) -> int | None:
    """The number on the last 「名次：」 line; None when the model says it does not know or the reply was cut short."""
    found = re.findall(r"名次\s*[：:]\s*\**\s*第?\s*(\d+|不知道)", text or "")
    return int(found[-1]) if found and found[-1].isdigit() else None


def told_position(text: str) -> int | None:
    """The rejoin position in a website answer. 「現在第 3 名」 is where the car is now, not the answer."""
    for found in re.finditer(r"第\s*(\d+)\s*名", text or ""):
        before = re.split(r"[。；\n]", text[:found.start()])[-1]
        now = re.split(r"現在|目前|原本", before)
        if len(now) > 1 and not re.search(r"進站|出站|預測|預計|掉|落", now[-1]) or re.search(r"[從由]\s*$", before):
            continue  # where the car is now
        return int(found[1])
    return None


def read_again(saved: dict) -> dict:
    """Positions are always read from the saved words, so a better reading rule never needs the model again."""
    for row in saved["rows"]:
        row["position"] = None if row["status"] == "cut_off" else (told_position if row["way"] == WEBSITE else last_position)(row["said"])
    return saved


def ask(way: str, case: dict, llm, runtime) -> dict:
    started = time.perf_counter()
    if way == WEBSITE:
        result = runtime.run(case["questions"][way], ScreenContext(session_id=case["session_id"], driver=case["driver"], as_of_lap=case["lap"]), "C4")
        said = (result.get("answer") or {}).get("summary_zh") or result.get("message") or ""
        tool = next((e["facts"]["rejoin"] for e in result["evidence"] if e["tool"] == "short_term_outlook" and e["ok"]), None)
        row = {"said": said, "position": told_position(said), "tool_position": tool.get("position") if isinstance(tool, dict) else None,
               "status": result["status"], "fixed_format": result["fallback"]["used"]}
    else:
        from agents.llm import LLMError
        try:
            reply = llm.chat(SYSTEM, [{"role": "user", "content": case["questions"][way]}], max_tokens=300 if way == ALONE else 2000)
            row = {"said": reply.text, "position": last_position(reply.text), "status": "cut_off" if reply.cut_off else "answered"}
        except LLMError as exc:
            row = {"said": "", "position": None, "status": exc.code}
    return {"id": case["id"], "way": way, **row, "seconds": round(time.perf_counter() - started, 2)}


def run(limit: int | None = None) -> dict:
    """Every way is asked about a stop before the next stop, so a slow spell of the server touches all of them."""
    from agents.llm import ServerLLM
    from agents.mcp_client import MCPToolClient
    from agents.runtime import AgentRuntime
    planned = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
    if digest(planned["cases"]) != planned["sha256"]:
        raise SystemExit("題目在定好之後被改過，不能問。")
    target = OUT / "answers.json"
    saved = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {"plan_sha256": planned["sha256"], "rows": []}
    if saved["plan_sha256"] != planned["sha256"]:
        raise SystemExit("已有的回答是另一份題目的。")
    llm = ServerLLM.from_env()
    if llm.problem():
        raise SystemExit(llm.problem())
    os.environ.pop("LLM_API_KEY", None)
    os.environ["PITWALL_LLM_KEY_FILE"] = "none"  # the tool process never sees the key
    tools = MCPToolClient(ROOT).start()
    runtime = AgentRuntime(llm, tools, root=ROOT, save_traces=False)
    done, saved["model"] = {(r["id"], r["way"]) for r in saved["rows"]}, llm.model
    try:
        for number, case in enumerate(planned["cases"][:limit], 1):
            for way in WAYS:
                if (case["id"], way) in done:
                    continue
                saved["rows"].append(ask(way, case, llm, runtime))
                saved["last_asked_utc"] = datetime.now(timezone.utc).isoformat()
                temporary = target.with_suffix(".tmp")
                temporary.write_text(llm.redact(json.dumps(saved, ensure_ascii=False, indent=1)), encoding="utf-8")
                temporary.replace(target)
            print(number, case["id"], "真實", case["actual"], {r["way"]: r["position"] for r in saved["rows"] if r["id"] == case["id"]}, flush=True)
    finally:
        tools.close()
        llm.close()
    return saved


# ---------------------------------------------------------------------------- scores
def score(planned: dict, saved: dict) -> dict:
    cases = pd.DataFrame(planned["cases"]).set_index("id")
    rows = pd.DataFrame(saved["rows"])
    asked = cases.loc[[i for i in cases.index if set(rows.loc[rows["id"].eq(i), "way"]) == set(WAYS)]]
    answers = {way: rows.loc[rows["way"].eq(way)].set_index("id")["position"].reindex(asked.index).astype(float) for way in WAYS}
    answers |= {column: asked[column].astype(float) for column in OTHERS}

    def one(name: str) -> dict:
        given = answers[name].dropna()
        off = (given - asked.loc[given.index, "actual"]).abs()
        tool = (asked.loc[given.index, "position"] - asked.loc[given.index, "actual"]).abs()
        by_race = pd.DataFrame({"race": asked.loc[given.index, "session_id"], "tool": tool, "this": off}).groupby("race")
        out = {"answered": len(given), "no_position": len(asked) - len(given), "mean_error": round(float(off.mean()), 4), "exact": round(float(off.eq(0).mean()), 4),
               "within_one": round(float(off.le(1).mean()), 4), "tool_on_the_same_stops": round(float(tool.mean()), 4),
               "tool_minus_this_95": compare(list(zip(by_race.size(), by_race["tool"].sum(), by_race["this"].sum())), protocol()["statistics"])["difference_95"]}
        if name in WAYS:
            out["median_s"] = round(float(rows.loc[rows["way"].eq(name) & rows["id"].isin(asked.index), "seconds"].median()), 1)
        return out

    web = rows.loc[rows["way"].eq(WEBSITE) & rows["id"].isin(asked.index)]
    return {"stops": len(asked), "races": int(asked["session_id"].nunique()), "ways": {name: one(name) for name in answers},
            "website": {"same_as_tool": int((web["position"] == web["tool_position"]).sum()), "fixed_format": int(web["fixed_format"].astype(bool).sum())}}


def markdown(planned: dict, saved: dict, scores: dict) -> str:
    names, web = {**WAYS, **OTHERS}, scores["website"]
    line = lambda k, r: (f"| {names[k]} | {r['answered']} | {r['no_position']} | {r['mean_error']:.2f} | {r['exact']:.0%} | {r['within_one']:.0%} | "
                         + (f"{r['median_s']:.1f} 秒 |" if "median_s" in r else "— |"))
    versus = lambda k, r: f"| {names[k]} | {r['answered']} | {r['mean_error']:.2f} | {r['tool_on_the_same_stops']:.2f} | {r['tool_minus_this_95'][0]:+.2f}～{r['tool_minus_this_95'][1]:+.2f} |"
    return "\n".join([
        "# 同一個 AI，有沒有系統差多少", "", "由 `python -m scripts.ai_vs_system` 產生。題目是「現在進站，出站後排第幾」，標準答案是當年真正的名次。", "",
        f"從 {SEASONS[0]}–{SEASONS[1]} 年的真實進站，用固定亂數每場最多抽 {planned['per_race']} 次，共 {scores['stops']} 次、{scores['races']} 場。題目、問法和計分方式在開始問之前就存好（`plan.json`），每個回答都留在 `answers.json`。模型都是 {saved['model']}。", "",
        "## 結果", "", "| 做法 | 有給名次 | 沒給名次 | 平均差幾名 | 完全猜中 | 差 1 名以內 | 每題時間（中位數） |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[line(k, scores["ways"][k]) for k in names], "",
        f"網站的 AI 助理說的名次，{scores['stops']} 次裡有 {web['same_as_tool']} 次和工具算的一樣，其中 {web['fixed_format']} 次用固定格式回答。", "",
        "## 和系統的工具比", "", "只比兩邊都有名次的同一批進站。差距是工具減去這個做法，負數代表工具比較準；區間沒有跨過 0 才算有差。", "",
        "| 做法 | 次數 | 這個做法平均差 | 工具平均差 | 差距的 95% 區間 |", "| --- | ---: | ---: | ---: | ---: |", *[versus(k, scores["ways"][k]) for k in names if k not in ("position", WEBSITE)], "",
        "## 限制", "", f"- {SCORING}", "- 這些比賽在開發時看過，所以這裡比的是「怎麼用 AI」，不是系統的新成績。系統的成績看盲測和逐年測試。",
        "- 只考一個模型、一種問法，換模型或換問法結果可能不同。",
        "- 讀答案的規則在看過回答後改過：原本把「現在（第 13 圈、第 5 名）」當成網站的答案，讀錯 17 則；寫到一半被截斷的 1 則改算沒給名次。題目、回答和計分方式都沒有改，17 則都逐一對過原文。", "- 只問「現在進站會排第幾」，不代表其他問題也有一樣的差距。", ""])


def report() -> dict:
    planned, saved = (json.loads((OUT / name).read_text(encoding="utf-8")) for name in ("plan.json", "answers.json"))
    (OUT / "answers.json").write_text(json.dumps(read_again(saved), ensure_ascii=False, indent=1), encoding="utf-8")
    scores = score(planned, saved)
    (OUT / "scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "AI_VS_SYSTEM.md").write_text(markdown(planned, saved, scores), encoding="utf-8")
    print(markdown(planned, saved, scores))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--limit", type=int, help="only the first N stops")
    args = parser.parse_args()
    if args.plan:
        made = plan()
        print(f"{len(made['cases'])} 次進站，{made['races']} 場")
        return
    if not args.report:
        run(args.limit)
    report()


if __name__ == "__main__":
    main()
