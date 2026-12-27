"""C1–C4 agent comparison on the project's own model server.

  python -m scripts.agent_eval --set dev                       # 15 development questions x C1..C4
  python -m scripts.agent_eval --set dev --arch C1 C2 --limit 3
  python -m scripts.agent_eval --set formal --confirm-formal   # frozen 60 questions; every run is logged

LLM_API_KEY comes from the process environment or the project's authorized .env. All four
architectures share the same model, tools, grounding rule and programme
validation. Failed, timed-out, blocked and incomplete runs stay in the report.
The server's hardware label (LLM_HARDWARE) is stored in the report's llm block.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import uuid
from zoneinfo import ZoneInfo

from agents.context import ScreenContext
from agents.evaluation import paired_difference, score_case, summarize
from agents.llm import ServerLLM, LLMError
from agents.mcp_client import DirectToolClient, MCPToolClient
from agents.runtime import ARCHITECTURES, LIMITS, AgentRuntime
from scripts.agent_eval_sets import load

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["scripts/agent_eval.py", "scripts/agent_eval_sets.py", "data/manifest.json", "reports/strategy_coverage.json"]
PAIRS = [("C1", "C2"), ("C3", "C4"), ("C1", "C3"), ("C2", "C4"), ("C1", "C4")]


def now():
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat()


def source_paths(root=None):
    """All executable tools and immutable numerical inputs, excluding credentials and caches."""
    root = Path(root) if root is not None else ROOT
    paths = {root / source for source in SOURCES}
    for directory in ("agents", "data_pipeline", "ml", "simulator", "mcp_server"):
        paths.update((root / directory).rglob("*.py"))
    for directory, pattern in (("skills", "*.md"), ("configs", "*.json"), ("artifacts", "*"),
                               ("data/processed", "*.parquet"), ("data/official", "*.json"),
                               ("data/raw", "*.json"), ("data/raw", "*.parquet"),
                               ("data/fastf1-cache", "track_status_data.ff1pkl")):
        paths.update((root / directory).rglob(pattern))
    return sorted(p for p in paths if p.is_file() and "__pycache__" not in p.parts
                  and not p.name.startswith(".env"))


def source_fingerprints(root=None):
    root = Path(root) if root is not None else ROOT
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths(root)}


def source_signature(root=None):
    root = Path(root) if root is not None else ROOT
    return {p.relative_to(root).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size) for p in source_paths(root)}


def row_keys(rows):
    return [(r["id"], r["architecture"], r["repeat"]) for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=["dev", "formal"], default="dev")
    parser.add_argument("--arch", nargs="+", choices=list(ARCHITECTURES), default=list(ARCHITECTURES))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--limit", type=int, help="first N questions only (development use)")
    parser.add_argument("--case-id", action="append")
    parser.add_argument("--transport", choices=["mcp", "direct"], default="mcp")
    parser.add_argument("--deadline", type=float, default=150, help="seconds per analysis")
    parser.add_argument("--confirm-formal", action="store_true", help="required for the frozen formal set")
    parser.add_argument("--label", default="", help="free-text label stored in the report, e.g. which key/service tier")
    parser.add_argument("--resume", help="resume a saved run_id, enforcing unchanged questions and source hashes")
    args = parser.parse_args()
    resumed = None
    if args.resume:
        matches = [p for p in (ROOT / "reports/agent_eval").glob("*.json") if p.stem.endswith(args.resume)]
        if len(matches) != 1:
            raise SystemExit("Resume requires exactly one saved run_id")
        path = matches[0]
        resumed = json.loads(path.read_text(encoding="utf-8"))
        args.set = "dev" if resumed["set"] == "agent_dev" else "formal"
        args.arch, args.repeat = resumed["architectures"], resumed["repeat"]
        args.transport, args.deadline = resumed["transport_name"], resumed["deadline_s"]
        args.label = resumed["label"]
        args.case_id, args.limit = resumed["case_ids"], None
    name = "agent_dev" if args.set == "dev" else "agent_formal_60"
    data = load(name)  # refuses a set whose cases changed after it was saved
    if args.set == "formal" and not args.confirm_formal and not resumed:
        raise SystemExit("正式題庫只用於正式評估：確認提示與流程已凍結後，加上 --confirm-formal 再執行。")
    cases = data["cases"]
    if args.case_id:
        cases = [c for c in cases if c["id"] in args.case_id]
    if args.limit:
        cases = cases[:args.limit]
    if args.repeat < 1 or not cases:
        raise SystemExit("At least one case and a positive repeat count are required")
    fingerprints = source_fingerprints()
    signature = source_signature()
    if resumed and (resumed["source_sha256"] != fingerprints or resumed["set_sha256"] != data["sha256"]):
        raise SystemExit("Cannot resume: model, sources or question set changed; start a new run")
    expected_keys = {(c["id"], arch, repeat) for c in cases for arch in args.arch for repeat in range(args.repeat)}
    if resumed:
        saved_keys = row_keys(resumed["rows"])
        if len(saved_keys) != len(set(saved_keys)) or not set(saved_keys).issubset(expected_keys):
            raise SystemExit("Cannot resume: saved rows contain duplicate or unexpected case/architecture/repeat keys")
        if args.set == "formal":
            log = ROOT / "evals/formal_usage_log.json"
            history = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
            if not any(entry.get("run_id") == resumed["run_id"] and entry.get("set_sha256") == data["sha256"] for entry in history):
                raise SystemExit("Cannot resume a formal run without its original usage record")
    try:
        llm = ServerLLM.from_env()
    except LLMError as exc:
        raise SystemExit(f"{exc}（此腳本需要模型服務；離線只能執行 python -m scripts.agent_eval_sets --check）")
    if resumed and any(llm.describe().get(k) != resumed["llm"].get(k) for k in ("provider", "model", "hardware")):
        llm.close()
        raise SystemExit("Cannot resume with a different model or server")
    os.environ.pop("LLM_API_KEY", None)  # the MCP subprocess and reports never see the key
    os.environ["PITWALL_LLM_KEY_FILE"] = "none"
    try:
        tools = MCPToolClient(ROOT).start() if args.transport == "mcp" else DirectToolClient()
    except BaseException:
        llm.close()
        raise
    run_id = resumed["run_id"] if resumed else datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    runtime = AgentRuntime(llm, tools, root=ROOT, deadline_s=args.deadline, save_traces=True)
    out = ROOT / "reports" / "agent_eval"
    out.mkdir(parents=True, exist_ok=True)
    filename_label = re.sub(r"[^A-Za-z0-9_-]+", "_", args.label).strip("_")[:80]
    path = path if resumed else out / f"{args.set}-{(filename_label + '-') if filename_label else ''}{run_id}.json"
    report = resumed or {"run_id": run_id, "started_at": now(), "set": name, "set_sha256": data["sha256"], "questions": len(cases),
              "case_ids": [c["id"] for c in cases], "transport_name": args.transport, "completed": False,
              "architectures": args.arch, "repeat": args.repeat, "llm": llm.describe(), "tool_transport": tools.describe(),
              "limits": LIMITS, "deadline_s": args.deadline, "local_gpu": True, "label": args.label,
              "source_sha256": fingerprints,
              "note": f"Self-hosted model server, hardware: {llm.describe().get('hardware', 'unknown')}. Repeats are not independent questions. Chinese explanation quality needs blind human scoring.",
              "rows": [], "summary": {}, "paired": {}}
    if resumed:
        report.setdefault("resumed_at", []).append(now())
    for field in ("paused_at", "pause_reason", "stopped_at", "completed_at"):
        report.pop(field, None)
    report.update(completed=False, state="running")
    if args.set == "formal" and not resumed:
        log = ROOT / "evals" / "formal_usage_log.json"
        history = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
        history.append({"run_id": run_id, "at": report["started_at"], "model": llm.model, "architectures": args.arch,
                        "questions": len(cases), "source_sha256": report["source_sha256"], "set_sha256": data["sha256"], "completed": False})
        log.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    def save():
        for arch in args.arch:
            report["summary"][arch] = summarize([r for r in report["rows"] if r["architecture"] == arch])
        for a, b in PAIRS:
            if a in args.arch and b in args.arch:
                rows_a = [r for r in report["rows"] if r["architecture"] == a]
                rows_b = [r for r in report["rows"] if r["architecture"] == b]
                report["paired"][f"{b}_minus_{a}"] = {k: paired_difference(rows_a, rows_b, k) for k in ("success", "tool_and_arguments_correct")}
        temporary = path.with_suffix(".tmp")
        temporary.write_text(llm.redact(json.dumps(report, ensure_ascii=False, indent=2, default=str)), encoding="utf-8")
        temporary.replace(path)

    try:
        save()
        completed = set(row_keys(report["rows"]))
        for repeat in range(args.repeat):
            for case in cases:
                for arch in args.arch:  # interleaved so service drift affects every architecture alike
                    if (case["id"], arch, repeat) in completed:
                        continue
                    latest_signature = source_signature()
                    if latest_signature != signature:
                        if source_fingerprints() != fingerprints:
                            report["stop_reason"] = "source_or_numerical_inputs_changed"
                            raise RuntimeError("Sources or numerical inputs changed during evaluation; start a new run")
                        signature = latest_signature
                    screen = ScreenContext(**case["screen"]) if case["screen"] else ScreenContext()
                    try:
                        result = runtime.run(case["question"], screen, arch)
                    except Exception as exc:  # a runner fault is recorded as a failed run, never dropped
                        result = {"status": "error", "architecture": arch, "trace": [],
                                  "error": {"code": "runner_exception", "message": llm.redact(f"{type(exc).__name__}: {exc}")}}
                    row = {**score_case(case, result), "architecture": arch, "repeat": repeat, "question": case["question"],
                           "answer": (result.get("answer") or {}).get("summary_zh"), "message": result.get("message")}
                    report["rows"].append(row)
                    completed.add((case["id"], arch, repeat))
                    save()
                    print(f"{case['id']} {arch} r{repeat}: {row['status']} success={row['success']} {row['total_s']}s", flush=True)
        if source_fingerprints() != fingerprints:
            report["stop_reason"] = "source_or_numerical_inputs_changed"
            raise RuntimeError("Sources or numerical inputs changed before evaluation completed")
        report["completed"] = set(row_keys(report["rows"])) == expected_keys
        report["completed_at"] = now()
        report["state"] = "completed" if report["completed"] else "incomplete"
    finally:
        report["stopped_at"] = now()
        if not report["completed"]:
            report["state"] = "interrupted"
        save()
        if args.set == "formal":
            log = ROOT / "evals/formal_usage_log.json"
            history = json.loads(log.read_text(encoding="utf-8"))
            for entry in history:
                if entry["run_id"] == run_id:
                    entry.update(completed=report.get("completed", False), rows_completed=len(report["rows"]), stopped_at=now())
            log.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        tools.close()
        llm.close()
    brief = {a: {**{k: s[k] for k in ("runs", "task_success_rate", "tool_and_arguments_correct_rate", "blocked_rate", "fallback_rate")},
                 "p95_s": s["latency_s"]["total_s"]["p95"]} for a, s in report["summary"].items()}
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    print(path)


if __name__ == "__main__":
    main()
