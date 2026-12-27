"""Run the real whole-field strategy search once per cached race, no remote LLM."""
import json
import time
from pathlib import Path
from simulator.field import FieldSimulator

ROOT = Path(__file__).resolve().parents[1]


def main():
    coverage = json.loads((ROOT / "reports/strategy_coverage.json").read_text(encoding="utf-8"))
    sim = FieldSimulator(); records = []
    for race in coverage["sessions"]:
        default = race["default"]; started = time.perf_counter()
        try:
            result = sim.optimize_time(race["session_id"], default["driver"], default["lap"])
            records.append({"session_id": race["session_id"], **default, "ok": True, "elapsed_s": round(time.perf_counter()-started, 2), "plan": result["recommended"]})
            print(race["session_id"], "OK", records[-1]["elapsed_s"], flush=True)
        except Exception as exc:
            records.append({"session_id": race["session_id"], **default, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
            print(race["session_id"], records[-1]["error"], flush=True)
        report = {"races": len(records), "passed": sum(r["ok"] for r in records), "llm_executed": False, "cases": records}
        (ROOT / "reports/calendar_simulation_validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if any(not r["ok"] for r in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
