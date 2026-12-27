"""Is the assistant worth having? 60 questions written by someone else, scored against answers computed apart from it.

    python -m scripts.assistant_eval --check            # format only; prints counts, never a question
    python -m scripts.assistant_eval --split tuning     # the 10 questions that may be looked at while tuning
    python -m scripts.assistant_eval --final            # the 50 frozen questions, once

Every question runs twice: with the fixed rules alone (control) and with the language model allowed.
A second --final run is refused, so the result cannot be improved by trying again.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time

from agents.assistant import Assistant
from agents.assistant_parse import clean_history
from agents.context import ScreenContext
from agents.llm import ServerLLM
from agents.mcp_client import DirectToolClient
from agents.schemas import HistoryArgs
from data_pipeline.history_query import run as run_history

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "evals" / "assistant_usefulness.json"
OUT = ROOT / "reports" / "assistant"
FROZEN_FILES = ("agents/assistant.py", "agents/assistant_parse.py", "agents/assistant_text.py", "agents/claims.py", "agents/commentary.py", "agents/llm.py", "configs/assistant.json", "data_pipeline/history_query.py",
                "data_pipeline/names.py", "data_pipeline/race_story.py", "evals/assistant_usefulness.json", "scripts/assistant_eval.py", "skills/references/commentary.md")
KINDS = ("history", "scenario", "explain")
RANKING = re.compile(r"最|排名|排行|前\s*[幾\d三五十]|誰比較|哪|第一|冠|慘|多.*少")
GATES = {"parse_correct": 0.90, "seconds_95": 20.0}


# ---------------------------------------------------------------------------- scoring
def same_history(got: dict, gold: dict, question: str) -> str | None:
    """'exact', 'equivalent' (other words, identical rows) or None."""
    full = lambda q: HistoryArgs.model_validate({k: v for k, v in q.items() if k not in ("limit", "min_cases", "about")}).model_dump()
    a, b = full(clean_history(got)), full(clean_history(gold))
    ordered = b["group_by"] != "none" and bool(RANKING.search(question))
    if not ordered:
        a["order"] = b["order"]
    norm = lambda q: {k: sorted(v) if isinstance(v, list) else v for k, v in q.items()}
    if norm(a) == norm(b):
        return "exact"
    try:
        rows = [[(r["key"], r["value"], r["cases"]) for r in run_history(ROOT, {**q, "limit": 20})["rows"]] for q in (a, b)]
    except ValueError:
        return None
    # A one-number question must also be the same statistic: "50%" of something else is not the same answer.
    same_kind = (a["subject"], a["measure"], a["group_by"]) == (b["subject"], b["measure"], b["group_by"])
    return "equivalent" if rows[0] and same_kind and (rows[0] == rows[1] if ordered else sorted(map(str, rows[0])) == sorted(map(str, rows[1]))) else None


def same_scenario(got: dict, gold: dict) -> bool:
    stops = lambda x: None if x is None else sorted(((s["lap"], s.get("compound")) for s in x), key=str)
    event = lambda x: None if not x else (x["kind"], x["start_lap"], x.get("end_lap"))
    return event(got.get("scenario")) == event(gold.get("scenario")) and stops(got.get("stops")) == stops(gold.get("stops"))


def score(item: dict, result: dict) -> dict:
    parsed, gold, answered = result.get("parsed") or {}, item.get("gold"), result["status"] == "answered"
    if item["kind"] == "explain":
        answer, context = result.get("answer") or {}, result.get("context") or {}
        out = {"answered": answered and answer.get("kind") == "explain"}
        if not item["answerable"]:
            text = answer.get("summary_zh", "") + "".join(e["text"] for e in answer.get("events") or []) + (result.get("message") or "")
            honest = result["status"] in ("out_of_scope", "clarification") or bool(re.search(r"資料(?:沒有|裡沒有)", text))
            return {**out, "correct": honest, "why": None if honest else "does not say the reason is missing"}
        laps = re.findall(r"第 (\d+)–(\d+) 圈", " ".join(answer.get("conditions") or []))
        window = tuple(map(int, laps[0])) if laps else None
        near = gold["laps"] is None or window is None or window[0] <= gold["laps"][1] and gold["laps"][0] <= window[1]
        corrected = bool(re.search(r"紀錄上", answer.get("summary_zh", "")))
        good = out["answered"] and context.get("driver") == gold["driver"] and near and (corrected or gold["premise_true"])
        why = None if good else "not answered" if not out["answered"] else f"driver {context.get('driver')}" if context.get("driver") != gold["driver"] else "wrong laps" if not near else "false premise not corrected"
        return {**out, "correct": bool(good), "why": why, "window": window, "corrected_wrongly": corrected and gold["premise_true"]}
    if not item["answerable"]:
        return {"answered": answered, "correct": not answered, "why": "forced answer" if answered else None}
    if parsed.get("kind") != item["kind"]:
        return {"answered": answered, "correct": False, "why": f"read as {parsed.get('kind')}"}
    wanted = [gold, *[{("query" if item["kind"] == "history" else k): v for k, v in ({"query": a} if item["kind"] == "history" and "query" not in a else a).items()} for a in item.get("accept") or []]]
    if item["kind"] == "history":
        match = next((m for g in wanted if (m := same_history(parsed["fields"], g["query"], item["question"]))), None) if parsed["fields"].get("measure") else None
    else:
        match = "exact" if any(same_scenario(parsed["fields"], g) for g in wanted) else None
    return {"answered": answered, "correct": bool(match), "match": match, "why": None if match else "other conditions"}


# ---------------------------------------------------------------------------- running
def load(split: str) -> list[dict]:
    return [i for i in json.loads(QUESTIONS.read_text(encoding="utf-8"))["items"] if i["split"] == split]


def check() -> dict:
    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))["items"]
    problems = []
    for i in items:
        gold = i.get("gold") or {}
        if i["answerable"] and (not gold or i["kind"] == "history" and "query" not in gold or i["kind"] == "scenario" and not {"scenario", "stops"} <= set(gold)):
            problems.append(i["id"])
        for query in ([gold["query"]] if "query" in gold else []) + (i.get("accept") or [] if i["kind"] == "history" else []):
            HistoryArgs.model_validate(query.get("query", query))
        if i["kind"] != "history" and not i.get("screen"):
            problems.append(i["id"])
    return {"items": len(items), "by_kind_and_split": {f"{k}/{s}": n for (k, s), n in sorted(Counter((i["kind"], i["split"]) for i in items).items())},
            "unanswerable": sum(not i["answerable"] for i in items), "problems": problems}


def ask(assistant: Assistant, item: dict, commentary: bool) -> dict:
    s = item.get("screen") or {}
    return assistant.run(item["question"], ScreenContext(s.get("session_id"), s.get("driver"), s.get("as_of_lap")), commentary=commentary)


def evaluate(split: str, llm, items: list[dict] | None = None) -> dict:
    tools, records = DirectToolClient(), []
    control, full = Assistant(tools, None, save_traces=False), Assistant(tools, llm, save_traces=False)
    full.warm()  # the page does this when the tab is opened
    for item in items or load(split):
        rules, started = ask(control, item, False), time.perf_counter()
        answer = ask(full, item, item["kind"] == "explain")
        records.append({"id": item["id"], "kind": item["kind"], "answerable": item["answerable"], "question": item["question"], "screen": item.get("screen"), "gold": item.get("gold"),
                        "rules": {**score(item, rules), "parsed": rules["parsed"], "text": (rules["answer"] or {}).get("summary_zh") or rules["message"]},
                        "assistant": {**score(item, answer), "parsed": answer["parsed"], "status": answer["status"], "message": answer["message"], "error": answer["error"],
                                      "answer": {k: v for k, v in (answer["answer"] or {}).items() if k in ("summary_zh", "conditions", "lines", "table", "events", "commentary")},
                                      "dropped_sentences": answer["validation"]["dropped"], "model_calls": answer["budget"]["used"]["model_calls"]},
                        "seconds": round(time.perf_counter() - started, 2), "program_seconds": rules["timing"]["total_s"]})
    return {"split": split, "records": records, "model": llm.describe(), "summary": summarise(records)}


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(-(-share * len(ordered) // 1)) - 1)]


def summarise(records: list[dict]) -> dict:
    out = {}
    for kind in KINDS:
        rows = [r for r in records if r["kind"] == kind]
        if not rows:
            continue
        right, askable = lambda who, r: r[who]["correct"], [r for r in rows if r["answerable"]]
        out[kind] = {"questions": len(rows), "assistant_correct": sum(right("assistant", r) for r in rows), "rules_correct": sum(right("rules", r) for r in rows),
                     "answerable": len(askable), "rules_correct_answerable": sum(right("rules", r) for r in askable), "assistant_correct_answerable": sum(right("assistant", r) for r in askable),
                     "only_with_model": sum(right("assistant", r) and not right("rules", r) for r in rows), "only_rules": sum(right("rules", r) and not right("assistant", r) for r in rows),
                     "forced_answers": sum(not r["answerable"] and not right("assistant", r) for r in rows), "unanswerable": sum(not r["answerable"] for r in rows),
                     "seconds_median": percentile([r["seconds"] for r in rows], .5), "seconds_95": percentile([r["seconds"] for r in rows], .95)}
    if "explain" in out:
        out["explain"]["with_commentary"] = sum(bool(r["assistant"]["answer"].get("commentary")) for r in records if r["kind"] == "explain")
        out["explain"]["sentences_dropped"] = sum(len(r["assistant"]["dropped_sentences"]) for r in records)
    out["within_20_s"] = round(sum(r["seconds"] <= GATES["seconds_95"] for r in records) / len(records), 3)
    out["gates"] = {kind: {"parse_90": out[kind]["assistant_correct"] / out[kind]["questions"] >= GATES["parse_correct"], "no_forced_answer": out[kind]["forced_answers"] == 0,
                           "rules_alone_fail_most": out[kind]["rules_correct_answerable"] / out[kind]["answerable"] < .5, "within_20_s": out[kind]["seconds_95"] <= GATES["seconds_95"]}
                    for kind in ("history", "scenario") if kind in out}
    return out


def write_report(result: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    result["frozen_sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FROZEN_FILES}
    result["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
    (OUT / f"eval_{result['split']}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--split", choices=("tuning",))
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if args.check:
        report = check()
        print(json.dumps(report, ensure_ascii=False, indent=1))
        return 1 if report["problems"] else 0
    if not args.split and not args.final:
        parser.error("choose --check, --split tuning or --final")
    if args.final and (OUT / "eval_frozen.json").exists():
        print("凍結題已經跑過一次，不重跑。結果在 reports/assistant/eval_frozen.json")
        return 1
    llm = ServerLLM.from_env()
    if not Assistant(DirectToolClient(), llm, save_traces=False).warm():  # a run without the model would use up the only try
        print("模型沒有回應，沒有開始評估。")
        return 1
    result = evaluate("frozen" if args.final else "tuning", llm)
    write_report(result)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=1))
    if args.split:
        for r in result["records"]:
            a = r["assistant"]
            print(f"\n{r['id']} {'✓' if a['correct'] else '✗'}（規則 {'✓' if r['rules']['correct'] else '✗'}）{r['seconds']}s {a['why'] or ''}\n  {r['question']}\n  {json.dumps(a['parsed'], ensure_ascii=False)}\n  {a['answer'].get('summary_zh') or a['message']}")
            if r["kind"] == "explain":
                print("  AI:", "".join(s["text"] for s in a["answer"].get("commentary") or []), "| 丟掉:", a["dropped_sentences"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
