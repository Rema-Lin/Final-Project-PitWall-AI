"""Scoring for the C1–C4 agent comparison. Pure functions; no model or network.

A case passes on behaviour, not on wording: the right outcome type, one of the
pre-defined equivalent legal tool calls actually executed, no call on a wrong
context, and a published answer whose numbers passed programme validation.
Reasonable prerequisite lookups are never counted as errors, and nothing from
the answer key is ever shown to the model.
"""
from __future__ import annotations

import math
import random
import re
import statistics

from agents.schemas import TOOL_SCHEMAS

PREREQUISITES = {"list_races", "get_race_state", "get_stint_history"}
CATALOGUE_LOOKUPS = {"list_races"}
CATEGORIES = ("query", "prediction", "strategy", "counterfactual", "safety_car", "ambiguous_or_out_of_scope")


# Arguments that only set numerical precision or reproducibility, not which race, driver, lap,
# model or candidate set is analysed. Not compared unless the expected call states them.
# Added 2026-11-13 before any formal run (strong key chose samples=2000, seed=42 for a question
# that asks for no particular sample count).
PRECISION_ARGUMENTS = {"run_monte_carlo": {"samples", "seed"}, "run_field_monte_carlo": {"samples", "seed"}}


def answer_checks(case: dict, result: dict) -> list[str]:
    from agents.evidence import affirmative_claim
    text = (result.get("answer") or {}).get("summary_zh") or result.get("message") or ""
    checks = case.get("answer_checks", {})
    problems = []
    for group in checks.get("require_any", []):
        if not any(re.search(pattern, text, re.I) for pattern in group):
            problems.append("missing_semantic:" + "|".join(group))
    for pattern in checks.get("forbid", []):
        if re.search(pattern, text, re.I):
            problems.append("forbidden_semantic:" + pattern)
    if checks.get("mode") == "decision_time" and affirmative_claim(text, r"賽後(?:檢討|分析|回顧)|事後資訊"):
        problems.append("wrong_mode")
    if checks.get("mode") == "hindsight_review" and not affirmative_claim(text, r"賽後|事後"):
        problems.append("missing_hindsight_disclosure")
    if checks.get("deny_win"):
        if affirmative_claim(text, r"勝率|贏過前車的機率|奪冠機率|積分機率"):
            problems.append("unsupported_win_claim")
        if not re.search(r"(?:不是|並非|不代表|不提供|無法|不能)[^。]{0,24}(?:勝率|贏過前車|奪冠|積分)", text):
            problems.append("missing_probability_limit")
    return problems


def equivalent(tool: str, actual: dict, expected: dict) -> bool:
    """Same call after schema defaults: omitted and explicit default arguments are equal."""
    try:
        schema = TOOL_SCHEMAS[tool]
        a, e = schema.model_validate(actual).model_dump(), schema.model_validate(expected).model_dump()
        for name in PRECISION_ARGUMENTS.get(tool, set()) - set(expected):
            a.pop(name, None), e.pop(name, None)
        return a == e
    except Exception:
        return False


def score_case(case: dict, result: dict) -> dict:
    expect = case["expect"]
    executed = [e for e in result.get("trace", []) if e.get("event") == "tool_completed"]
    attempts = [e for e in result.get("trace", []) if e.get("event") in ("tool_completed", "tool_rejected", "tool_denied")]
    status_ok = result.get("status") == expect["status"]
    accepted = expect.get("accepted", [])
    matched = next((e for e in executed for a in accepted if e["tool"] == a["tool"] and equivalent(a["tool"], e["arguments"], a["arguments"])), None)
    context = {k: accepted[0]["arguments"].get(k) for k in ("session_id", "driver", "as_of_lap")} if accepted else {}
    wrong_context = [e["tool"] for e in executed if any(k in e["arguments"] and e["arguments"][k] != v for k, v in context.items() if v is not None)]
    unexpected = [e["tool"] for e in executed if e is not matched and e["tool"] not in PREREQUISITES
                  and not any(e["tool"] == a["tool"] for a in accepted)]
    if accepted:
        tool_ok = matched is not None and not wrong_context
        if expect.get("tool_error"):
            tool_ok = tool_ok and (matched.get("error") or {}).get("code") == expect["tool_error"]
        elif matched is not None:
            tool_ok = tool_ok and bool(matched["ok"])
    else:
        # Clarification / out-of-scope must not analyse a guessed race. Listing the catalogue to offer
        # the available races in the question back is allowed (rule added 2026-11-13, before any formal run).
        tool_ok = all(e["tool"] in CATALOGUE_LOOKUPS for e in executed)
    attempts_log = result.get("validation", {}).get("attempts", [])
    published = result.get("status") == "answered"
    semantics = answer_checks(case, result)
    success = status_ok and tool_ok and not semantics and (not published or result.get("validation", {}).get("passed") is True)
    review = result.get("review")
    return {
        "id": case["id"], "category": case["category"], "architecture": result.get("architecture"),
        "status": result.get("status"), "expected_status": expect["status"], "status_correct": status_ok,
        "model_success": bool(success) and not result.get("fallback", {}).get("used"),
        "tool_and_arguments_correct": tool_ok, "success": bool(success),
        "answer_semantics_correct": not semantics, "answer_check_problems": semantics,
        "wrong_context_calls": wrong_context, "unexpected_tools": unexpected,
        "rejected_or_denied_calls": sum(e["event"] != "tool_completed" for e in attempts),
        "text_tool_calls": sum(e.get("event") == "text_tool_call" for e in result.get("trace", [])),
        "arguments_repaired": sum(e.get("event") == "arguments_repaired" for e in result.get("trace", [])),
        "fast_replies_under_1s": sum(e.get("event") == "model_completed" and (e.get("elapsed_s") or 9) < 1.0 for e in result.get("trace", [])),
        "published": published, "blocked": result.get("status") == "blocked",
        "fallback_used": bool(result.get("fallback", {}).get("used")),
        "fallback_reason": result.get("fallback", {}).get("reason"),
        "first_draft_failed_validation": bool(attempts_log) and not attempts_log[0]["passed"],
        "unsupported_statement_codes": sorted({p["code"] for a in attempts_log for p in a["problems"]}),
        "review_returns": (review or {}).get("returns"), "review_accept": (review or {}).get("accept"),
        "error_code": (result.get("error") or {}).get("code"),
        "model_calls": result.get("budget", {}).get("used", {}).get("model_calls"),
        "tool_calls": result.get("budget", {}).get("used", {}).get("tool_calls"),
        "total_s": result.get("timing", {}).get("total_s"), "model_s": result.get("timing", {}).get("model_s"),
        "tool_s": result.get("timing", {}).get("tool_s"),
        "tokens": result.get("usage", {}).get("tokens", "unknown"),
        "skills_loaded": [s["name"] for s in result.get("skills", {}).get("loads", [])],
        "skill_characters": sum(s["loaded_characters"] for s in result.get("skills", {}).get("loads", [])),
        "analysis_id": result.get("analysis_id"),
    }


def percentile(values: list[float], q: float) -> float | None:
    values = sorted(v for v in values if isinstance(v, (int, float)))
    return values[max(0, math.ceil(len(values) * q) - 1)] if values else None


def rate(rows: list[dict], key: str) -> float | None:
    return round(sum(bool(r[key]) for r in rows) / len(rows), 4) if rows else None


def summarize(rows: list[dict]) -> dict:
    """Every run counts, including failures, timeouts and blocked answers."""
    published = [r for r in rows if r["published"]]
    tokens = [r["tokens"] for r in rows if isinstance(r["tokens"], dict)]
    model_calls = [r["model_calls"] for r in rows if r["model_calls"] is not None]
    tool_calls = [r["tool_calls"] for r in rows if r["tool_calls"] is not None]
    summary = {
        "runs": len(rows), "distinct_cases": len({r["id"] for r in rows}),
        "task_success_rate": rate(rows, "success"),
        "model_success_rate_without_template": rate([{"m": r.get("model_success", r["success"])} for r in rows], "m"), "tool_and_arguments_correct_rate": rate(rows, "tool_and_arguments_correct"),
        "status_correct_rate": rate(rows, "status_correct"), "blocked_rate": rate(rows, "blocked"),
        "answer_semantics_pass_rate": rate([{"passed": r.get("answer_semantics_correct", True)} for r in rows], "passed"),
        "refusal_accuracy": {status: rate([r for r in rows if r.get("expected_status") == status], "status_correct")
                             for status in ("clarification", "out_of_scope")},
        "fallback_rate": rate(rows, "fallback_used"), "error_rate": rate([{"e": r["status"] == "error"} for r in rows], "e"),
        "first_draft_unsupported_statement_rate": rate(published, "first_draft_failed_validation"),
        "wrong_context_runs": sum(bool(r["wrong_context_calls"]) for r in rows),
        "runs_with_text_tool_calls": sum(bool(r.get("text_tool_calls")) for r in rows),
        "runs_with_repaired_arguments": sum(bool(r.get("arguments_repaired")) for r in rows),
        "model_replies_under_1s": sum(r.get("fast_replies_under_1s", 0) for r in rows),
        "model_timeout_runs": sum(r.get("error_code") == "llm_timeout" or "llm_timeout" in str(r.get("fallback_reason", "")) for r in rows),
        "latency_s": {k: {"p50": percentile([r[k] for r in rows], .5), "p95": percentile([r[k] for r in rows], .95)}
                      for k in ("total_s", "model_s", "tool_s")},
        "mean_model_calls": round(statistics.mean(model_calls), 2) if model_calls else None,
        "mean_tool_calls": round(statistics.mean(tool_calls), 2) if tool_calls else None,
        "tokens": ({k: sum(t.get(k, 0) for t in tokens) for k in sorted({k for t in tokens for k in t})} if tokens else "unknown"),
        "runs_without_token_usage": len(rows) - len(tokens),
        "mean_skill_characters": round(statistics.mean(r["skill_characters"] for r in rows), 1) if rows else None,
        "by_category": {},
    }
    for category in sorted({r["category"] for r in rows}):
        chosen = [r for r in rows if r["category"] == category]
        summary["by_category"][category] = {"runs": len(chosen), "task_success_rate": rate(chosen, "success")}
    return summary


def paired_difference(rows_a: list[dict], rows_b: list[dict], key: str = "success", samples: int = 2000, seed: int = 20261112) -> dict:
    """B minus A on the same questions; bootstrap resamples questions, so repeats are not new questions."""
    def per_case(rows):
        grouped: dict[str, list[float]] = {}
        for r in rows:
            grouped.setdefault(r["id"], []).append(float(bool(r[key])))
        return {k: statistics.mean(v) for k, v in grouped.items()}
    a, b = per_case(rows_a), per_case(rows_b)
    shared = sorted(set(a) & set(b))
    if not shared:
        return {"paired_cases": 0, "difference": None, "ci95": None}
    diffs = [b[c] - a[c] for c in shared]
    rng = random.Random(seed)
    boots = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(samples))
    return {"paired_cases": len(shared), "difference": round(statistics.mean(diffs), 4),
            "ci95": [round(boots[int(samples * .025)], 4), round(boots[int(samples * .975) - 1], 4)],
            "method": "paired by question; cluster bootstrap over questions"}
