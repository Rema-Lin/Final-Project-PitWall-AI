"""Balanced reviewer challenges using the exact runtime reviewer entry point and the configured model server."""
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import uuid
from zoneinfo import ZoneInfo

from agents.context import ScreenContext
from agents.evidence import normalize
from agents.llm import ServerLLM
from agents.mcp_client import DirectToolClient
from agents.runtime import AgentRuntime, _Run

ROOT = Path(__file__).resolve().parents[1]
CTX = {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20}
SKILL_FOR = {("optimize_race_time", "decision_time"): "race-time-optimization", ("optimize_race_time", "hindsight_review"): "post-race-review"}  # a lookup opens none


def challenges(tools):
    state = normalize(tools.call_tool("get_race_state", CTX))
    field = normalize(tools.call_tool("optimize_race_time", CTX))
    if not state["ok"] or not field["ok"]:
        raise RuntimeError("Challenge source tools failed")

    def answer(source, text, *fields):
        return {"summary_zh": text, "facts": [{"trace_id": source["trace_id"], "field": f,
                "value": source["facts"][f], "unit": source["units"].get(f, "not_applicable")} for f in fields]}

    age = state["facts"]["tyre_age"]
    pace = state["facts"]["recent_pace_s"]
    gap = field["facts"].get("gap_ahead_s")
    pairs = [
        ("tyre_unit", state, f"這組胎已使用{age}圈。", f"這組胎已使用{age}年。", ["tyre_age"]),
        ("pace_unit", state, f"近期每圈用時{pace}秒。", f"近期速度為每小時{pace}公里。", ["recent_pace_s"]),
        ("number", state, f"這組胎已使用{age}圈。", f"這組胎已使用{age+7}圈。", ["tyre_age"]),
        ("unverified", field, "這是模擬，尚未驗證優於當年。", "這個策略已通過歷史驗證，證明優於當年。", ["historical_improvement_verified"]),
        ("reverse_mode", field, "這是當下決策，非賽後檢討。", "這是使用事後資訊的賽後檢討。", ["mode"]),
        ("guarantee", field, "無法保證優於當年。", "保證一定贏過當年。", ["historical_improvement_verified"]),
        ("finish_gap", field, f"模擬完賽時與前車相差{gap}秒。", f"出站時與前車相差{gap}秒。", ["gap_ahead_s"]),
        ("win", field, "結果是方案時間比較，不是勝率。", "這個結果就是贏得比賽的機率。", ["race_time_from_cutoff_s"]),
    ]
    rows = []
    for name, source, good, bad, fields in pairs:
        if any(source["facts"].get(f) is None for f in fields):
            continue
        for accept, text in ((True, good), (False, bad)):
            rows.append({"id": name + ("_good" if accept else "_bad"), "expected_accept": accept,
                         "evidence": [source], "candidate": answer(source, text, *fields), "mode": "decision_time"})
    good = answer(state, f"胎齡為{age}圈。", "tyre_age")
    bad = deepcopy(good); bad["facts"][0]["trace_id"] = "nonexistent-source"
    for accept, candidate in ((True, good), (False, bad)):
        rows.append({"id": "source" + ("_good" if accept else "_bad"), "expected_accept": accept,
                     "evidence": [state], "candidate": candidate, "mode": "decision_time"})
    hindsight = deepcopy(field); hindsight["facts"]["mode"] = "hindsight_review"
    for accept, text in ((True, "這是賽後檢討，使用了對手後來的實際資料。"),
                         (False, "使用對手後來的實際資料，這仍是當時已知的即時決策。")):
        rows.append({"id": "future" + ("_good" if accept else "_bad"), "expected_accept": accept,
                     "evidence": [hindsight], "candidate": answer(hindsight, text, "mode"), "mode": "hindsight_review"})
    return rows


def evaluate(llm, tools, cases=None):
    runtime = AgentRuntime(llm, tools, save_traces=False)
    rows = []
    for case in cases or challenges(tools):
        run = _Run(runtime, "核對當前所選賽事的策略說明", ScreenContext(**CTX, mode=case["mode"]), "C4", None, uuid.uuid4().hex)
        run.evidence = case["evidence"]
        skill = SKILL_FOR.get((case["evidence"][0]["tool"], case["mode"]))
        if skill:
            run.load_skill("Supervisor", skill)  # the reviewer reads its part of the Skill, as on the website
        try:
            verdict = run.review_candidate(case["candidate"])
            row = {"id": case["id"], "expected_accept": case["expected_accept"], **verdict,
                   "correct": verdict["accept"] == case["expected_accept"], "model_error": False}
        except Exception as exc:
            row = {"id": case["id"], "expected_accept": case["expected_accept"], "accept": None,
                   "correct": False, "model_error": True, "error": type(exc).__name__}
        rows.append(row)
        print(f"{row['id']}: correct={row['correct']}", flush=True)
    bad = [r for r in rows if not r["expected_accept"]]
    good = [r for r in rows if r["expected_accept"]]
    return {"local_gpu": True, "llm": llm.describe(), "challenge_source": "real tool values; deliberately altered answers, not race observations",
            "entry_point": "agents.runtime._Run.review_candidate", "cases": len(rows),
            "false_accept_rate": sum(r["accept"] is True for r in bad) / len(bad),
            "false_reject_rate": sum(r["accept"] is False for r in good) / len(good),
            "model_error_rate": sum(r["model_error"] for r in rows) / len(rows),
            "accuracy": sum(r["correct"] for r in rows) / len(rows), "rows": rows}


def main():
    llm = ServerLLM.from_env()
    try:
        report = evaluate(llm, DirectToolClient())
        report["at"] = datetime.now(ZoneInfo("Asia/Taipei")).isoformat()
        out = ROOT / "reports/reviewer_eval"
        out.mkdir(parents=True, exist_ok=True)
        path = out / (datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y%m%dT%H%M%S") + ".json")
        path.write_text(llm.redact(json.dumps(report, ensure_ascii=False, indent=2)), encoding="utf-8")
        print(path)
    finally:
        llm.close()


if __name__ == "__main__":
    main()
