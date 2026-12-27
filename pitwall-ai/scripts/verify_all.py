"""One entry point for offline integration checks; never starts port 3300 or calls an LLM."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-ui", action="store_true")
    parser.add_argument("--skip-calendar", action="store_true")
    args = parser.parse_args()
    py = [sys.executable, "-X", "utf8", "-m"]
    checks = [("pytest", [*py, "pytest", "-q", "--tb=short", "--junitxml=reports/verification/pytest.xml"])]
    checks += [(name, ["node", f"tests/{name}.cjs"]) for name in ("plain_smoke", "app_smoke", "scene_smoke", "chat_smoke", "agent_flow_smoke", "montecarlo_smoke", "field_montecarlo_smoke")]
    checks += [("mcp", [*py, "scripts.mcp_wire_smoke"]), ("question_sets", [*py, "scripts.agent_eval_sets", "--check"])]
    if not args.skip_calendar:
        checks.append(("calendar", [*py, "scripts.verify_calendar"]))
    if not args.skip_ui:
        checks += [(f"browser_{i+1}", [*py, "scripts.ui_check"]) for i in range(3)]
    report = {"started_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(), "llm_called": False,
              "local_gpu": False, "port_3300_started": False, "skipped": {"ui": args.skip_ui, "calendar": args.skip_calendar},
              "completed": False, "passed": False, "checks": []}
    logdir = ROOT / "reports/verification"
    out = logdir / "summary.json"
    logdir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "LLM_API_KEY"}
    env["PITWALL_LLM_KEY_FILE"] = "none"

    def save():
        temporary = out.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(out)

    save()
    with tempfile.TemporaryDirectory(prefix="pitwall-verify-") as trace_dir:
        env["PITWALL_TRACE_DIR"] = trace_dir
        for name, command in checks:
            started = time.perf_counter()
            print(f"START {name}", flush=True)
            report["running_check"] = name
            save()
            browser_path = ROOT / "reports/ui_check/ui_check.json"
            before_browser_stamp = browser_path.stat().st_mtime_ns if browser_path.exists() else None
            try:
                with (logdir / f"{name}.log").open("w", encoding="utf-8") as log:
                    result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            except BaseException as exc:
                report.update(stopped_at=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(), error=type(exc).__name__)
                save()
                raise
            report["checks"].append({"name": name, "passed": result.returncode == 0, "returncode": result.returncode,
                                     "elapsed_s": round(time.perf_counter() - started, 2), "log": f"reports/verification/{name}.log"})
            if name.startswith("browser_") and browser_path.exists() and browser_path.stat().st_mtime_ns != before_browser_stamp:
                artifact = logdir / f"{name}.json"
                artifact.write_bytes(browser_path.read_bytes())
                report["checks"][-1]["result_artifact"] = artifact.relative_to(ROOT).as_posix()
            report["checks_passed_so_far"] = all(c["passed"] for c in report["checks"])
            save()
            print(f"END {name}: {result.returncode}", flush=True)
    report.pop("running_check", None)
    report["completed"] = len(report["checks"]) == len(checks)
    report["passed"] = report["completed"] and all(c["passed"] for c in report["checks"])
    report["completed_at"] = datetime.now(ZoneInfo("Asia/Taipei")).isoformat()
    save()
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
