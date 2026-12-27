"""Reproduce local speed observations without an LLM or GPU."""
from __future__ import annotations

import json
import os
import platform
import statistics
import time
import tempfile
from pathlib import Path

import numpy as np
import psutil
from fastapi.testclient import TestClient

from backend import accounts
from backend.app import ROOT, app, service
from data_pipeline.store import RaceStore


def run_benchmark():
    client, store = TestClient(app), RaceStore()
    accounts.user_of = lambda token: "benchmark"  # inside this process only: measures the calculation, not the login
    cases = []
    for race in store.list_races():
        if race["season"] != 2025:
            continue
        for lap in (20, 30, 40):
            try:
                row = store.state(race["session_id"], "VER", lap)
                if row.get("pit_in"):
                    continue
                cases.append({"session_id": race["session_id"], "driver": "VER", "as_of_lap": lap})
            except ValueError:
                continue
    if not cases:
        raise RuntimeError("No genuine 2025 dry decision states available")
    observations, rss = [], []
    process = psutil.Process()
    for repeat in range(3):
        for case in cases:
            started = time.perf_counter()
            data = service().analyze(**case)
            elapsed = time.perf_counter() - started
            comparison = data.get("data", {}).get("comparison", {})
            review = data.get("data", {}).get("review", {})
            observations.append({**case, "repeat": repeat + 1, "elapsed_s": elapsed,
                                 "ok": data.get("ok", False), "review_passed": review.get("passed", False),
                                 "candidate_count": comparison.get("candidate_count"),
                                 "ranking_status": comparison.get("ranking_status"), "trace_id": data.get("trace_id")})
            rss.append(process.memory_info().rss)
            print(f"{case['session_id']} L{case['as_of_lap']} repeat={repeat+1} ok={data.get('ok', False)} {elapsed:.3f}s", flush=True)
    success = [o["elapsed_s"] for o in observations if o["ok"]]
    performance = performance_checks(client)
    result = {"kind": "CPU local integration pilot, not formal RQ3/RQ4", "gpu_used": False, "llm_used": False,
              "performance": performance,
              "hardware": {"platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                           "ram_total_gib": round(psutil.virtual_memory().total / 1024**3, 2)},
              "analysis_runs": len(observations), "successes": len(success), "case_count": len(cases),
              "analysis_p50_s": statistics.median(success) if success else None,
              "analysis_p95_s": float(np.percentile(success, 95)) if success else None,
              "rss_sampled_max_mib": max(rss) / 1024**2,
              "memory_note": "Process RSS sampled after each request; not continuous peak or total system memory.",
              "observations": observations}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "integration_benchmark.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("observations", "hardware")},ensure_ascii=False,indent=2))
    if len(success) != len(observations):
        raise SystemExit("Some integration pilot runs failed; inspect report")
    if not all(p["passed"] for p in performance):
        raise SystemExit("Performance threshold exceeded; inspect integration_benchmark.json")


def performance_checks(client):
    context = {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20}
    rows = []
    checks = [("optimize_race_time", 8., lambda: service().call_tool("optimize_race_time", context)["ok"])]
    for path, threshold in (("/api/montecarlo", 10.), ("/api/field/montecarlo", 30.)):
        checks.append((path, threshold, lambda path=path: client.post(path, json=context).json().get("ok") is True))
    for endpoint, threshold, run in checks:
        timings, statuses = [], []
        for _ in range(3):
            started = time.perf_counter()
            statuses.append(run())
            timings.append(round(time.perf_counter() - started, 3))
        p95 = float(np.percentile(timings, 95))
        rows.append({"endpoint": endpoint, "elapsed_s": timings, "p95_s": p95, "threshold_s": threshold,
                     "passed": all(statuses) and p95 <= threshold,
                     "scope": "CPU local regression guard, not the 30-second LLM research target"})
    return rows


def main():
    previous = os.environ.get("PITWALL_TRACE_DIR")
    with tempfile.TemporaryDirectory(prefix="pitwall-benchmark-") as trace_dir:
        os.environ["PITWALL_TRACE_DIR"] = trace_dir
        try:
            run_benchmark()
        finally:
            if previous is None:
                os.environ.pop("PITWALL_TRACE_DIR", None)
            else:
                os.environ["PITWALL_TRACE_DIR"] = previous


if __name__ == "__main__":
    main()
