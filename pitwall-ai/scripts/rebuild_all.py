"""CPU report rebuild with resumable steps and recorded before/after metrics."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ("train", ["ml.train"]), ("residuals", ["ml.residuals"]), ("incidents", ["ml.incidents"]),
    ("field_backtest", ["scripts.field_backtest"]), ("experimental_backtest", ["scripts.experimental_backtest"]),
    ("traffic_scan", ["scripts.traffic_scan", "--workers", "6"]), ("refresh_scope", ["scripts.refresh_scope"]),
    ("history", ["data_pipeline.history_query"]),
    ("verify_calendar", ["scripts.verify_calendar"]), ("rq1", ["ml.rq1"]), ("rq2", ["simulator.rq2"]),
    ("benchmark", ["scripts.benchmark"]), ("summarize", ["scripts.summarize"]),
]


def metrics():
    result = {}
    for name in ("ml_evaluation", "field_backtest", "experimental_backtest", "traffic_scan", "prototype_summary"):
        path = ROOT / "reports" / f"{name}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            result[name] = {k: data[k] for k in ("test_decision_mae_s", "test_2025", "overall", "not_computable", "skipped", "decision_mae_s", "by_group") if k in data}
    return result


def now():
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat()


def save_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="start", choices=[n for n, _ in STEPS], default="train")
    parser.add_argument("--through", choices=[n for n, _ in STEPS])
    parser.add_argument("--rq1-render-saved", action="store_true", help="finish only RQ1 presentation using verified saved numerical results")
    args = parser.parse_args()
    if args.rq1_render_saved and (args.start != "rq1" or args.through != "rq1"):
        parser.error("--rq1-render-saved requires --from rq1 --through rq1")
    out = ROOT / "reports/rebuild"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "rebuild.json"
    report = json.loads(path.read_text(encoding="utf-8")) if args.start != "train" and path.exists() else {
        "started_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(), "before": metrics(), "steps": {},
        "authorization": "User requested executing the correction and testing plan; existing generated models and reports are rebuilt in place.",
        "local_gpu": False, "llm_called": False}
    begin = [n for n, _ in STEPS].index(args.start)
    end = [n for n, _ in STEPS].index(args.through) if args.through else len(STEPS) - 1
    if end < begin:
        parser.error("--through must not precede --from")
    report.setdefault("invocations", []).append({"started_at": now(), "from": args.start, "through": STEPS[end][0]})
    for field in ("paused_at", "pause_reason", "completed_at", "incomplete_step"):
        report.pop(field, None)
    report.update(status="running", completed=False)
    env = {k: v for k, v in os.environ.items() if k != "LLM_API_KEY"}
    env["PITWALL_LLM_KEY_FILE"] = "none"
    save_report(path, report)
    with tempfile.TemporaryDirectory(prefix="pitwall-rebuild-") as trace_dir:
        env["PITWALL_TRACE_DIR"] = trace_dir
        for name, command in STEPS[begin:end + 1]:
            command = [*command, "--render-saved"] if name == "rq1" and args.rq1_render_saved else command
            started = time.perf_counter()
            print(f"START {name}", flush=True)
            report["incomplete_step"] = name
            previous = report["steps"].get(name)
            attempts = [] if previous is None else [*previous.get("previous_attempts", []),
                {k: v for k, v in previous.items() if k != "previous_attempts"}]
            log_name = "rq1_render" if name == "rq1" and args.rq1_render_saved else name
            report["steps"][name] = {"status": "running", "started_at": now(), "returncode": None,
                                     "command": command, "previous_attempts": attempts,
                                     "log": f"reports/rebuild/{log_name}.log"}
            save_report(path, report)
            try:
                with (out / f"{log_name}.log").open("w", encoding="utf-8") as log:
                    process = subprocess.run([sys.executable, "-X", "utf8", "-m", *command], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            except BaseException as exc:
                report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", stopped_at=now())
                report["steps"][name].update(status=report["status"], error=type(exc).__name__, elapsed_s=round(time.perf_counter() - started, 2))
                save_report(path, report)
                raise
            report["steps"][name].update(returncode=process.returncode, status="passed" if process.returncode == 0 else "failed",
                                         elapsed_s=round(time.perf_counter() - started, 2), completed_at=now())
            report["after"] = metrics()
            save_report(path, report)
            print(f"END {name}: exit={process.returncode}, {report['steps'][name]['elapsed_s']}s", flush=True)
            if process.returncode:
                report.update(status="failed", stopped_at=now())
                save_report(path, report)
                raise SystemExit(process.returncode)
    report.pop("incomplete_step", None)
    report["completed"] = all(report["steps"].get(name, {}).get("returncode") == 0 for name, _ in STEPS)
    report.update(status="completed" if report["completed"] else "partial", stopped_at=now())
    if report["completed"]:
        report["completed_at"] = now()
    save_report(path, report)


if __name__ == "__main__":
    main()
