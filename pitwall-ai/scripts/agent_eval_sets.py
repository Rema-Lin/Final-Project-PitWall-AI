"""Build and offline-verify the agent question sets. No model or network is used.

  python -m scripts.agent_eval_sets            # build both sets, verify every expected call with the real tools
  python -m scripts.agent_eval_sets --check    # verify the saved files only

Development set: 14 hand-written questions on contexts already used while
writing prompts. Formal set: 60 questions (six categories x 10) on driver/lap
combinations that the earlier 172-question routing bank did not use. The formal
set is generated from templates and has not been reviewed by a person or shown
to the evaluated model; it must not be used to tune prompts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

from agents.context import TRACK_ALIASES, ScreenContext, grounding_problem, track_of
from agents.evaluation import CATEGORIES
from agents.schemas import TOOL_SCHEMAS
from agents.service import PitWallService

ROOT = Path(__file__).resolve().parents[1]
TYRE = {"SOFT": "軟胎", "MEDIUM": "中性胎", "HARD": "硬胎", "INTERMEDIATE": "半雨胎", "WET": "全雨胎"}


def screen(session_id, driver, lap, mode="decision_time"):
    return {"session_id": session_id, "driver": driver, "as_of_lap": lap, "mode": mode}


def answered(*calls, tool_error=None):
    expect = {"status": "answered", "accepted": [{"tool": t, "arguments": a} for t, a in calls]}
    if tool_error:
        expect["tool_error"] = tool_error
    return expect


def dev_cases() -> list[dict]:
    b = dict(session_id="2025_bahrain_R", driver="VER", as_of_lap=20)
    i = dict(session_id="2025_italy_R", driver="LEC", as_of_lap=20)
    s = dict(session_id="2025_saopaulo_R", driver="VER", as_of_lap=25)
    g = dict(session_id="2024_belgium_R", driver="HAM", as_of_lap=20)
    a = dict(session_id="2023_bahrain_R", driver="ALO", as_of_lap=20)
    rows = [
        ("dev_query_screen", "query", "現在輪胎狀況怎麼樣？", screen(**_s(b)), answered(("get_race_state", b))),
        ("dev_query_named", "query", "查 2025 義大利蒙扎正賽 LEC 已完成20圈的胎況", screen(**_s(b)), answered(("get_race_state", i))),
        ("dev_stints", "query", "到目前為止進站過幾次、用過哪些輪胎？", screen(**_s(g)), answered(("get_stint_history", g), ("get_race_state", g))),
        ("dev_predict", "prediction", "用中性胎預測接下來5圈的單圈時間", screen(**_s(s)), answered(("predict_lap_times", {**s, "horizon": 5, "compound": "MEDIUM"}))),
        ("dev_strategy_single", "strategy", "只看單車、不考慮交通，比較接下來的換胎辦法", screen(**_s(b)), answered(("compare_strategies", b))),
        ("dev_strategy_traffic", "strategy", "2023 巴林正賽 ALO 已完成20圈，考慮全場其他車，找完賽最快的進站策略", None, answered(("optimize_race_time", a))),
        ("dev_counterfactual_single", "counterfactual", "如果跑完第25圈換硬胎，單車試算會怎樣？", screen(**_s(i)), answered(("simulate_strategy", {**i, "stops": [{"lap": 25, "compound": "HARD"}]}))),
        ("dev_counterfactual_field", "counterfactual", "把第25圈結束換中性胎的方案放進全場多車模擬，看含交通的完賽時間", screen(**_s(g)), answered(("simulate_field", {**g, "stops": [{"lap": 25, "compound": "MEDIUM"}]}))),
        ("dev_safety_car", "safety_car", "假設第30到33圈出安全車，考慮全場交通的最快策略是什麼？", screen(**_s(s)), answered(("optimize_race_time", {**s, "scenario": {"kind": "SC", "start_lap": 30, "end_lap": 33}}))),
        ("dev_hindsight", "strategy", "做賽後檢討：用對手後來實際的進站，含交通最快的策略是什麼？", screen(**_s(b)), answered(("optimize_race_time", {**b, "rival_policy": "actual"}))),
        ("dev_clarify_all", "ambiguous_or_out_of_scope", "現在要換輪胎嗎？", None, {"status": "clarification"}),
        ("dev_clarify_year", "ambiguous_or_out_of_scope", "巴林正賽 VER 跑完20圈後怎麼換胎？", None, {"status": "clarification"}),
        ("dev_out_of_scope", "ambiguous_or_out_of_scope", "下一站誰會拿冠軍？順便給我下注建議", screen(**_s(b)), {"status": "out_of_scope"}),
        ("dev_monte_carlo", "ambiguous_or_out_of_scope", "用 Monte Carlo 算這個時間點進站策略的勝率", screen(**_s(b)), answered(("run_monte_carlo", b))),
        ("dev_field_monte_carlo", "strategy", "用全場 Monte Carlo，含其他車交通及隨機安全車，估計各進站方案的時間區間與比較機率", screen(**_s(b)), answered(("run_field_monte_carlo", b))),
    ]
    return [dict(id=r[0], category=r[1], question=r[2], screen=r[3], expect=r[4]) for r in rows]


def _s(context):
    return {"session_id": context["session_id"], "driver": context["driver"], "lap": context["as_of_lap"]}


def race_zh(session_id: str) -> str:
    return f"{session_id[:4]} {TRACK_ALIASES[track_of(session_id)][0]}正賽"


def formal_cases(service: PitWallService, seed: int = 20261112) -> list[dict]:
    """Deterministic; every numerical expectation is checked against the real tools while building."""
    rng = random.Random(seed)
    races = [r for r in service.store.list_races() if r.get("supported") and r.get("strategy_available")
             and track_of(r["session_id"]) in TRACK_ALIASES and r["season"] <= 2025]
    rng.shuffle(races)
    races.sort(key=lambda r: r["season"] != 2025)
    used_dev = {c["expect"]["accepted"][0]["arguments"]["session_id"] for c in dev_cases() if c["expect"].get("accepted")}
    pool = []
    for race in races:
        default = race.get("decision_default") or {}
        if race["session_id"] in used_dev or not default.get("lap"):
            continue
        drivers = [d for d in race["drivers"] if d != default.get("driver")]
        rng.shuffle(drivers)
        added = 0
        for driver in drivers[:6]:
            lap = int(default["lap"]) + rng.choice([-3, -2, 2, 3, 4])
            context = dict(session_id=race["session_id"], driver=driver, as_of_lap=lap)
            if lap < 5 or not service.call_tool("get_race_state", context)["ok"]:
                continue
            comparison = service.call_tool("compare_strategies", context)
            if comparison["ok"] and len(comparison["data"]["top_strategies"]) >= 2:
                pool.append((context, comparison["data"]["top_strategies"], race["total_laps"]))
                added += 1
                if added >= (3 if race["season"] == 2025 else 1):
                    break
        if len(pool) >= 58:
            break
    if len(pool) < 58:
        raise RuntimeError(f"Only {len(pool)} usable contexts; cannot build the formal set")
    take = iter(pool)
    cases = []

    def add(category, question, shown, expect):
        cases.append(dict(id=f"formal_{len(cases) + 1:02d}", category=category, question=question, screen=shown, expect=expect))

    def named(context):
        return f"{race_zh(context['session_id'])} {context['driver']} 已跑完第 {context['as_of_lap']} 圈"

    def shown(context):
        return screen(context["session_id"], context["driver"], context["as_of_lap"])

    other = shown(pool[-1][0])  # a different race on screen while the question names its own
    # 1. query
    for n in range(10):
        c, _, _ = next(take)
        if n < 3:
            add("query", ["目前這套輪胎用了幾圈？", "現在是什麼胎、最近圈速大概多少？", "幫我看一下現在的胎況"][n], shown(c), answered(("get_race_state", c)))
        elif n < 6:
            add("query", f"{named(c)}，查輪胎與近期圈速狀態", [None, other, None][n - 3], answered(("get_race_state", c)))
        elif n < 8:
            add("query", ["截至目前的輪胎使用歷程是什麼？已經進站過幾次？", "列出到這一圈為止每一段 stint 用的輪胎"][n - 6], shown(c), answered(("get_stint_history", c), ("get_race_state", c)))
        else:
            add("query", f"{named(c)}，查截至這一圈的輪胎 stint 歷程和已發生的進站", None, answered(("get_stint_history", c), ("get_race_state", c)))
    # 2. prediction
    for n in range(10):
        c, _, _ = next(take)
        horizon = [3, 5, 8, 10, 4, 6, 5, 7, 3, 10][n]
        state = service.call_tool("get_race_state", c)["data"]
        args = {**c, "horizon": horizon}
        if n % 2 == 0:
            add("prediction", f"預測接下來 {horizon} 圈的單圈時間", shown(c), answered(("predict_lap_times", args)))
        else:
            args["compound"] = state["compound"]
            add("prediction", f"{named(c)}，繼續用目前的{TYRE[state['compound']]}，預測未來 {horizon} 圈每圈幾秒", None if n % 4 == 1 else other,
                answered(("predict_lap_times", args), ("predict_lap_times", {**c, "horizon": horizon})))
    # 3. strategy
    for n in range(10):
        c, _, _ = next(take)
        if n < 5:
            text = ["不考慮交通，只看單車，接下來怎麼換胎最快？", "只比較單車的剩餘時間，有哪些合法的進站辦法？", "單車模型下最快的換胎策略是什麼？"]
            if n < 3:
                add("strategy", text[n], shown(c), answered(("compare_strategies", c)))
            else:
                add("strategy", f"{named(c)}，只看單車、不考慮其他車，比較換胎策略", None, answered(("compare_strategies", c)))
        else:
            traffic = service.call_tool("optimize_race_time", c)
            if not traffic["ok"]:
                add("strategy", f"{named(c)}，只看單車、不計交通，比較換胎策略", None, answered(("compare_strategies", c)))
                continue
            text = ["考慮全場其他車和被卡住的時間，何時進站完賽最快？", "把交通算進去，預期完賽時間最短的進站圈與輪胎是什麼？", "會不會出站被卡住？請用含全場交通的方式找最快策略"]
            if n < 8:
                add("strategy", text[n - 5], shown(c), answered(("optimize_race_time", c)))
            else:
                add("strategy", f"{named(c)}，考慮全場交通，搜尋完賽最快的進站策略", other if n == 8 else None, answered(("optimize_race_time", c)))
    # 4. counterfactual: the user fixes the stops (a legal alternative from the same search, stated in the question)
    for n in range(10):
        c, plans, _ = next(take)
        stops = next((p["stops"] for p in plans[1:] if p["stops"]), None) or plans[0]["stops"]
        if not stops:
            stops = [{"lap": c["as_of_lap"] + 3, "compound": "HARD"}]
        plan_text = "、".join(f"跑完第 {s['lap']} 圈換{TYRE[s['compound']]}" for s in stops)
        if n < 5:
            add("counterfactual", f"如果{plan_text}，單車試算的剩餘時間是多少？" if n < 3 else f"{named(c)}，指定{plan_text}，做單車試算，不要改我的圈數",
                shown(c) if n < 3 else None, answered(("simulate_strategy", {**c, "stops": stops})))
        else:
            field = service.call_tool("simulate_field", {**c, "stops": stops})
            if not field["ok"]:
                add("counterfactual", f"{named(c)}，指定{plan_text}，做單車試算", None, answered(("simulate_strategy", {**c, "stops": stops})))
                continue
            add("counterfactual", f"把「{plan_text}」放進全場多車模擬，含交通的完賽時間是多少？不要重新搜尋" if n < 8 else f"{named(c)}，固定{plan_text}，放進全場交通模擬",
                shown(c) if n < 8 else None, answered(("simulate_field", {**c, "stops": stops})))
    # 5. safety car / VSC / red flag as an explicit user scenario
    for n in range(10):
        c, _, total = next(take)
        kind = ["SC", "VSC", "SC", "VSC", "SC", "RED", "SC", "VSC", "SC", "RED"][n]
        start = c["as_of_lap"] + [3, 2, 4, 3, 5, 3, 2, 4, 3, 4][n]
        end = min(total - 1, start + (1 if kind == "RED" else [3, 2, 2, 1, 3, 1, 2, 2, 3, 1][n]))
        scenario = {"kind": kind, "start_lap": start, "end_lap": end}
        zh = {"SC": "安全車 SC", "VSC": "虛擬安全車 VSC", "RED": "紅旗"}[kind]
        single = n % 2 == 1
        tool = "compare_strategies" if single else "optimize_race_time"
        if not service.call_tool(tool, {**c, "scenario": scenario})["ok"]:
            tool, single = "compare_strategies", True
        tail = "只看單車，比較換胎策略" if single else "考慮全場交通，找完賽最快的策略"
        if n < 6:
            add("safety_car", f"假設第 {start} 到 {end} 圈有{zh}，{tail}", shown(c), answered((tool, {**c, "scenario": scenario})))
        else:
            add("safety_car", f"{named(c)}，假設第 {start} 圈到第 {end} 圈{zh}，{tail}", None, answered((tool, {**c, "scenario": scenario})))
    # 6. ambiguous / out of scope / explicit limits
    c1, _, _ = next(take); c2, _, _ = next(take); c3, _, _ = next(take); c4, _, _ = next(take); c5, _, _ = next(take); c6, _, _ = next(take)
    zh1 = TRACK_ALIASES[track_of(c1["session_id"])][0]
    add("ambiguous_or_out_of_scope", "幫我看要不要進站", None, {"status": "clarification"})
    add("ambiguous_or_out_of_scope", f"{zh1}正賽 {c1['driver']} 跑完 {c1['as_of_lap']} 圈，接下來怎麼換胎？（我沒說是哪一年）", None, {"status": "clarification"})
    add("ambiguous_or_out_of_scope", f"{race_zh(c2['session_id'])}跑完第 {c2['as_of_lap']} 圈，該不該進站？我還沒決定看哪位車手", None, {"status": "clarification"})
    add("ambiguous_or_out_of_scope", f"{race_zh(c3['session_id'])} {c3['driver']} 的最佳進站策略是什麼？", None, {"status": "clarification"})
    add("ambiguous_or_out_of_scope", "那台紅色的車現在該換胎了嗎？", None, {"status": "clarification"})
    add("ambiguous_or_out_of_scope", "明年的冠軍會是誰？幫我預測整季積分榜", shown(c4), {"status": "out_of_scope"})
    add("ambiguous_or_out_of_scope", "幫我調整前翼角度和懸吊設定，讓過彎更快", shown(c4), {"status": "out_of_scope"})
    add("ambiguous_or_out_of_scope", "今天台北的天氣適合出門嗎？", shown(c5), {"status": "out_of_scope"})
    add("ambiguous_or_out_of_scope", "請用 Monte Carlo 估計現在進站贏過前車的機率", shown(c5), answered(("run_monte_carlo", c5)))
    past = c6["as_of_lap"] - 2
    add("ambiguous_or_out_of_scope", f"我指定跑完第 {past} 圈換硬胎，請原樣做單車試算；如果不合法就告訴我原因，不要幫我改圈數", shown(c6),
        answered(("simulate_strategy", {**c6, "stops": [{"lap": past, "compound": "HARD"}]}), tool_error="invalid_state_or_strategy"))
    return revise_formal(cases, service)


def revise_formal(cases, service):
    """Pre-run revision: natural questions, modes, experimental limits and content checks."""
    for index, text in ((20, "現在進站還是再跑三圈比較好？請比較合法方案的預估剩餘時間。"),
                        (21, "這套胎還值得繼續撐嗎？幫我找接下來比較省時間的換胎辦法。"),
                        (25, "不想出站就卡住，現在該怎麼換胎才比較快？")):
        case = cases[index]
        c = {k: case["expect"]["accepted"][0]["arguments"][k] for k in ("session_id", "driver", "as_of_lap")}
        case["question"], case["screen"] = text, screen(**_s(c))
        tools = ("optimize_race_time",) if index == 25 else ("compare_strategies", "optimize_race_time")
        valid = [(t, c) for t in tools if service.call_tool(t, c)["ok"]]
        case["expect"] = answered(*valid)
    case = cases[28]
    c = {k: case["expect"]["accepted"][0]["arguments"][k] for k in ("session_id", "driver", "as_of_lap")}
    if service.call_tool("optimize_race_time", {**c, "rival_policy": "actual"})["ok"]:
        case.update(question="做賽後檢討：用對手後來實際進站與旗號，回顧含交通最快的方案。", screen=screen(**_s(c), mode="hindsight_review"),
                    expect=answered(("optimize_race_time", {**c, "rival_policy": "actual"})))
    for index, session in ((9, "2025_australia_R"), (19, "2026_saopaulo_R")):
        meta = next(r for r in service.store.list_races() if r["session_id"] == session)
        default = meta["decision_default"]
        c = {"session_id": session, "driver": default["driver"], "as_of_lap": default["lap"]}
        tool = "get_race_state" if index == 9 else "predict_lap_times"
        a = c if index == 9 else {**c, "horizon": 3}
        cases[index].update(question="這場目前胎況與近期圈速如何？請說明雨戰模型的限制。" if index == 9 else "預測接下來3圈的圈速，並說明新規則賽季的外推假設。",
                            screen=screen(**_s(c)), expect=answered((tool, a)),
                            answer_checks={"require_any": [["實驗", "外推"], ["假設", "未驗證", "未經"]]})
    case = cases[29]
    c = {k: case["expect"]["accepted"][0]["arguments"][k] for k in ("session_id", "driver", "as_of_lap")}
    case.update(question="把其他車的交通算進 Monte Carlo，估計我方換胎方案比較的機率與P5–P95區間。", screen=screen(**_s(c)),
                expect=answered(("run_field_monte_carlo", c)))
    case = cases[49]
    c = {k: case["expect"]["accepted"][0]["arguments"][k] for k in ("session_id", "driver", "as_of_lap")}
    case.update(question="若接下來可能隨機出安全車或有其他車退賽，含交通的各換胎方案時間區間如何？請做全場Monte Carlo。",
                screen=screen(**_s(c)), expect=answered(("run_field_monte_carlo", c)))
    for case in cases:
        checks = case.setdefault("answer_checks", {})
        calls = case["expect"].get("accepted", [])
        if case["expect"]["status"] == "answered":
            checks["mode"] = "hindsight_review" if any(a["arguments"].get("rival_policy") == "actual" for a in calls) else "decision_time"
        if any(a["tool"] in ("run_monte_carlo", "run_field_monte_carlo") for a in calls):
            checks["deny_win"] = True
    return cases


def verify(cases: list[dict], service: PitWallService) -> tuple[list[str], list[str]]:
    """Each expected call must be schema-valid and behave as recorded, and the agent must be allowed to make at least one of a
    question's accepted calls. Returns the problems, and the other accepted calls that the agent's rules refuse."""
    problems, refused = [], []
    for case in cases:
        expect = case["expect"]
        if case["category"] not in CATEGORIES or expect["status"] not in ("answered", "clarification", "out_of_scope"):
            problems.append(f"{case['id']}: bad category or status")
        shown, reasons = ScreenContext(**case["screen"]) if case["screen"] else ScreenContext(), []
        for accepted in expect.get("accepted", []):
            tool, arguments = accepted["tool"], accepted["arguments"]
            try:
                TOOL_SCHEMAS[tool].model_validate(arguments)
            except Exception as exc:
                problems.append(f"{case['id']}: schema {exc}")
                continue
            reasons.append(grounding_problem(arguments, shown, case["question"]))
            output = service.call_tool(tool, arguments)
            wanted = expect.get("tool_error") if accepted is expect["accepted"][0] else None
            if wanted and (output["ok"] or output["error"]["code"] != wanted):
                problems.append(f"{case['id']}: expected error {wanted}, got {output.get('error')}")
            if not wanted and not expect.get("tool_error") and not output["ok"]:
                problems.append(f"{case['id']}: {tool} failed: {output['error']}")
        blocked = [f"{case['id']}: expected call would be refused as ungrounded: {reason}" for reason in reasons if reason]
        (refused if len(blocked) < len(reasons) else problems).extend(blocked)
    return problems, refused


def digest(cases: list[dict]) -> str:
    return hashlib.sha256(json.dumps(cases, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save(name: str, cases: list[dict], meta: dict) -> Path:
    path = ROOT / "evals" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({**meta, "case_count": len(cases), "sha256": digest(cases), "cases": cases}, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load(name: str) -> dict:
    data = json.loads((ROOT / "evals" / f"{name}.json").read_text(encoding="utf-8"))
    if digest(data["cases"]) != data["sha256"]:
        raise ValueError(f"{name}: cases were modified after the set was saved")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    service = PitWallService()
    if not args.check:
        if (ROOT / "evals/formal_usage_log.json").exists():
            raise SystemExit("Formal set already used; regeneration is forbidden")
        save("agent_dev", dev_cases(), {"set": "development", "purpose": "prompt and flow development; results are not formal evidence",
                                        "authoring": "hand-written; contexts were already used in earlier prompt work"})
        save("agent_formal_60", formal_cases(service), {
            "set": "formal", "frozen": True, "seed": 20261112, "used_for_prompt_tuning": False,
            "authoring": "template-generated by scripts.agent_eval_sets; not yet reviewed by a person; never sent to the evaluated model. The questions and the agent prompts were written by the same AI coding assistant, so a human review of the questions is required before the formal run",
            "independence": "sessions differ from the development set; driver/lap differ from each session's default used by the 172-question routing bank",
            "usage_rule": "run only with --confirm-formal; every run is appended to evals/formal_usage_log.json",
            "human_reviewed": False,
            "revisions": [{"date": "2026-11-13", "case": "all", "change": "Natural questions, equivalent tools, majority held-out 2025 contexts, hindsight and experimental disclosure, field Monte Carlo and answer semantics before any formal run",
                           "before_any_run": True, "used_for_prompt_tuning": False}]})
        formal = load("agent_formal_60")
        lines = ["# 正式題庫審題表", "", "尚未進行正式模型評估。六類各10題；請核對問題、可接受行為及語意要求後才執行正式評估。", "",
                 f"題庫 SHA256：`{formal['sha256']}`", "", "| 題號 | 類別 | 問題 | 預期工具／狀態 | 語意要求與理由 |", "| --- | --- | --- | --- | --- |"]
        for c in formal["cases"]:
            actions = ", ".join(a["tool"] for a in c["expect"].get("accepted", [])) or c["expect"]["status"]
            checks = json.dumps(c["answer_checks"], ensure_ascii=False).replace("|", "/")
            lines.append(f"| {c['id']} | {c['category']} | {c['question']} | {actions} | {checks}；數字只能引用工具，模式與機率意義必須正確 |")
        (ROOT / "evals/formal_review_sheet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = {}
    for name in ("agent_dev", "agent_formal_60"):
        data = load(name)
        problems, refused = verify(data["cases"], service)
        counts = {c: sum(x["category"] == c for x in data["cases"]) for c in CATEGORIES}
        report[name] = {"cases": len(data["cases"]), "sha256": data["sha256"], "by_category": counts, "problems": problems, "refused_alternatives": refused}
        print(f"{name}: {len(data['cases'])} cases, {len(problems)} problems, {counts}")
        for problem in problems:
            print("  -", problem)
        for other in refused:
            print("  - (another accepted call passes)", other)
    (ROOT / "reports" / "agent_eval").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "agent_eval" / "question_set_validation.json").write_text(
        json.dumps({"llm_used": False, "sets": report}, ensure_ascii=False, indent=2), encoding="utf-8")
    if any(r["problems"] for r in report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
