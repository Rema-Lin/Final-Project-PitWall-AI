"""Which Qwen does this project's work best? Same questions, prompts, tools and card for every model.

The tests ended on 2026-12-27 and one model is in use, so the part that ran the models is gone. This makes the scores again
from the saved answers in .runtime/qwen_compare and .runtime/qwen_round2 (not in git); no model is called:

    python -m scripts.qwen_compare --out .runtime/qwen_compare --to reports/qwen_compare/results.json
    python -m scripts.qwen_compare --out .runtime/qwen_round2 --against .runtime/qwen_compare --to reports/qwen_compare/results_round2.json

The rules below were fixed before the first formal question was sent:
- Main score: the model's own success rate (right outcome, tool, arguments and answer; a template rescue does not count).
- Service failures (connection, timeout, HTTP) are listed apart and leave the denominator. A run that failed after a reply
  was cut at max_tokens is counted as "truncated", not as "wrong".
- One model beats another only if the 95% interval of the paired per-question difference excludes 0; otherwise it is a tie.
- Every request is sequential, temperature 0, at most 2 retries, 300 s timeout, one uncounted warm-up per model.

Changed in `report` after the run; both ways of counting are written out:
- An HTTP 400 "exceed_context_size" is the model repeating tool calls until the text no longer fits. It counts as "overflow"
  (wrong), not as a service failure. `original_rule` keeps the score as first planned.
- `lenient_right` also accepts 「非…勝率」, which the scorer misses because it only knows 「不是／並非／不代表…勝率」.
- `tool_timeout_runs` lists runs where a tool on this PC timed out, which is not the model's fault. They stay in the score.
- The answer key was wrong in the four questions of KEEPS_TYRES: they ask to go on with the current tyres, but the key also
  accepted a call that names a tyre, which computes a brand-new set, about 0.5 to 1.0 s a lap too fast. Such a run now counts as
  wrong, in the answer and in the arguments (2026-12-27). `old_key_right` and `old_key_tool_and_arguments` keep the first
  count, and `original_rule` uses the old key. The question set itself was not changed.

Round 2 (Strata server, other quantisation, MTP on) uses the same questions, prompts, tools and scoring. Its own rules:
- The server cannot be told which model to use, so GET /v1/models had to name it before and after each model.
- Thinking is switched off in every request. A reply with a thinking block would be a setting error and not scored; there were none.
- Input plus output stays within 16384 tokens, as in round 1: a longer input is not sent and counts as "overflow".
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import re
from pathlib import Path

MODELS = ["Qwen3-4B", "Qwen3-8B", "Qwen3.5-9B", "Qwen3.5-27B", "Qwen3.6-27B", "Qwen3.8-27B",
          "Qwen3.5-35B-A3B", "Qwen3.6-35B-A3B", "Qwen4-35B-A3B"]
ROUND2 = ["qwen4-35b-a3b-ud-q5_k_xl", "qwen3.8-flash-next-unsloth-ud-q4_k_xl"]
LADDERS = [("27B 版本", ["Qwen3.5-27B", "Qwen3.6-27B", "Qwen3.8-27B"]),
           ("35B-A3B 版本", ["Qwen3.5-35B-A3B", "Qwen3.6-35B-A3B", "Qwen4-35B-A3B"]),
           ("大小（3.5 版）", ["Qwen3.5-9B", "Qwen3.5-27B"]), ("小模型", ["Qwen3-4B", "Qwen3-8B", "Qwen3.5-9B"])]

KEEPS_TYRES = ("formal_12", "formal_14", "formal_16", "formal_18")


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def run_notes(raw: Path) -> tuple[set, set]:
    """(id, repeat) of the runs that outgrew the context, and of those where a local tool timed out."""
    overflow, timeout = set(), set()
    for r in lines(raw):
        if r.get("set") != "agent":
            continue
        if "exceed_context_size" in ((r["error"] or {}).get("message") or ""):
            overflow.add((r["id"], r["repeat"]))
        if re.search("timeout|timed_out|逾時", json.dumps(r["new_messages"][-1:], ensure_ascii=False)):
            timeout.add((r["id"], r["repeat"]))
    return overflow, timeout


def fresh_tyres(raw: Path) -> set:
    """(id, repeat) of the runs that had to keep the current tyres but ended with the lap times of a new set."""
    last = {}
    for r in lines(raw):
        if r.get("set") != "agent" or r["id"] not in KEEPS_TYRES or not r.get("response"):
            continue
        for part in json.loads(r["response"]).get("content") or []:
            if part.get("type") == "tool_use" and part["name"] == "predict_lap_times":
                last[r["id"], r["repeat"]] = bool(part["input"].get("compound"))
    return {run for run, new_set in last.items() if new_set}


def scored(folder: Path, model: str) -> list[dict]:
    """The runs of one model, scored with the corrected answer key; the first score stays beside it."""
    rows, wrong = lines(folder / "rows" / f"{model}.jsonl"), fresh_tyres(folder / "raw" / f"{model}.jsonl")
    for r in rows:
        r["old_key_success"], r["old_key_tools"] = r["model_success"], r["tool_and_arguments_correct"]
        if (r["id"], r["repeat"]) in wrong:
            r["model_success"] = r["tool_and_arguments_correct"] = False
    return rows


def lenient(row: dict) -> bool:
    return row["model_success"] or (row["answer_check_problems"] == ["missing_probability_limit"] and row["tool_and_arguments_correct"]
                                    and not row["fallback_used"] and bool(re.search(r"非[^。]{0,24}(?:勝率|贏過前車|贏得比賽|奪冠|積分|名次)", row["answer"] or "")))


def outcome(row: dict) -> str:
    if row.get("overflow"):
        return "overflow"
    if row["service_failure"]:
        return "service"
    if row["model_success"]:
        return "right"
    return "truncated" if row["requests"]["truncated"] else "wrong"


def against(old: Path, new: Path) -> dict:
    """Round 2 against round 1, paired by question. Server, quantisation and MTP all differ, so no single cause can be named."""
    from agents.evaluation import paired_difference
    read = lambda out, model: scored(out / "main", model)
    pairs = {}
    for b in ROUND2:
        for a in MODELS:
            if read(new, b) and read(old, a):
                p = pairs[f"{b} - {a}"] = paired_difference(read(old, a), read(new, b), "model_success")
                p["verdict"] = "tie" if p["ci95"][0] <= 0 <= p["ci95"][1] else "better" if p["difference"] > 0 else "worse"
    return pairs


def first_pass(out: Path, stage: str) -> dict:
    """Only the first time each question was asked, so an unfinished model is compared on the same 60 questions."""
    from agents.evaluation import percentile
    found = {}
    for model in MODELS + ROUND2:
        rows = [r for r in scored(out / stage, model) if r["repeat"] == 0]
        if rows:
            found[model] = {"questions": len(rows), "right": sum(r["model_success"] for r in rows), "model_s": {p: percentile([r["model_s"] for r in rows], q) for p, q in (("p50", .5), ("p95", .95))}}
    return found


def report(out: Path, stage: str) -> dict:
    from agents.evaluation import paired_difference, percentile
    folder, models, kept = out / stage, {}, {}
    rates = lines(folder / "speed.jsonl")
    for model in MODELS + ROUND2:
        rows = scored(folder, model)
        if not rows:
            continue
        overflow, timeout = run_notes(folder / "raw" / f"{model}.jsonl")
        for r in rows:
            r["overflow"], r["lenient"] = (r["id"], r["repeat"]) in overflow, lenient(r)
        planned = [r for r in rows if not r["service_failure"]]
        valid = kept[model] = [r for r in rows if outcome(r) != "service"]
        share = lambda key, group=valid: round(sum(bool(r[key]) for r in group) / len(group), 4) if group else None
        refuse = [r for r in valid if r["expected_status"] in ("clarification", "out_of_scope")]
        timing = [r["timings"] for r in rates if r["model"] == model and r.get("timings")]
        middle = lambda key: percentile([t.get(key) for t in timing], .5)
        entry = {"runs": len(rows), **{k: sum(outcome(r) == k for r in rows) for k in ("right", "wrong", "truncated", "overflow", "service")},
                 "model_success": share("model_success"), "original_rule": [sum(r["old_key_success"] for r in planned), len(planned)],
                 "old_key_right": sum(r["old_key_success"] for r in valid), "old_key_tool_and_arguments": share("old_key_tools"),
                 "lenient_right": sum(r["lenient"] for r in valid), "tool_timeout_runs": sorted(f"{i} r{n}" for i, n in timeout),
                 "right_by_question": {i: sum(r["model_success"] for r in rows if r["id"] == i) for i in sorted({r["id"] for r in rows})}, "tool_and_arguments": share("tool_and_arguments_correct"), "refuse_or_ask": share("status_correct", refuse),
                 "template_rescues": sum(bool(r["fallback_used"]) for r in valid), "retries": sum(r["requests"]["retries"] for r in rows),
                 "model_s": {p: percentile([r["model_s"] for r in valid], q) for p, q in (("p50", .5), ("p95", .95))},
                 "total_s": {p: percentile([r["total_s"] for r in valid], q) for p, q in (("p50", .5), ("p95", .95))},
                 "read_tokens_per_s": percentile([t["prompt_per_second"] for t in timing if not t.get("cache_n")], .5), "write_tokens_per_s": middle("predicted_per_second"),
                 "by_category": {c: share("model_success", [r for r in valid if r["category"] == c]) for c in sorted({r["category"] for r in valid})}}
        path = folder / "colloquial" / f"{model}.json"
        if path.exists():
            summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
            entry["colloquial"] = {k: [summary[k]["assistant_correct"], summary[k]["questions"]] for k in ("history", "scenario", "explain") if k in summary}
        models[model] = entry
    names = list(models)

    def compare(groups: dict, field: str) -> dict:
        pairs = {f"{b} - {a}": paired_difference(groups[a], groups[b], field) for i, a in enumerate(names) for b in names[i + 1:]}
        for p in pairs.values():
            p["verdict"] = "tie" if not p["ci95"] or p["ci95"][0] <= 0 <= p["ci95"][1] else "better" if p["difference"] > 0 else "worse"
        return pairs

    return {"generated_at": now(), "stage": stage, "models": models, "pairs": compare(kept, "model_success"),
            "pairs_original_rule": compare({m: [r for r in g if not r["service_failure"]] for m, g in kept.items()}, "old_key_success"),
            "pairs_lenient": compare(kept, "lenient"), "ladders": LADDERS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="folder with the saved answers")
    parser.add_argument("--of", choices=("pilot", "main"), default="main")
    parser.add_argument("--to", type=Path)
    parser.add_argument("--against", type=Path, help="the round 1 folder, to compare round 2 with")
    args = parser.parse_args()
    result = report(args.out, args.of)
    if args.against:
        result.update(first_pass=first_pass(args.out, args.of), against_round_1=against(args.against, args.out))
    text = json.dumps(result, ensure_ascii=False, indent=1)
    args.to.write_text(text, encoding="utf-8") if args.to else print(text)


if __name__ == "__main__":
    main()
