"""Where does traffic change the answer? Decision-time scan over every supported race.

For each supported dry race, every driver and cutoffs 15/20/25/30, run
FieldSimulator.optimize_time (rival_policy='model_best', no scenario) and record whether the
traffic-aware best plan differs from the single-car time-best plan, and by how much. This is a
comparison inside the simulator only; it does not show that real races would go this way.
Writes reports/traffic_scan.json and an atomic, version-checked progress checkpoint.

    python -m scripts.traffic_scan --workers 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUTOFFS = (15, 20, 25, 30)
_SIM = None


def _plan(stops):
    return " + ".join(f"L{s['lap']} {s['compound']}" for s in stops) or "no stop"


def run_cutoff(task):
    """All drivers of one race at one cutoff in one process, so the field pace table is built once."""
    global _SIM
    if _SIM is None:
        from simulator.field import FieldSimulator
        _SIM = FieldSimulator()
    session_id, track, season, cutoff, drivers = task
    rows = []
    for driver in drivers:
        row = {"session_id": session_id, "track": track, "season": season, "driver": driver, "as_of_lap": cutoff}
        try:
            result = _SIM.optimize_time(session_id, driver, cutoff)
        except ValueError as exc:
            rows.append(row | {"ok": False, "reason": str(exc).split(":")[0]})
            continue
        rec, best = result["recommended"], result["references"]["time_best"]
        rows.append(row | {"ok": True, "recommended": _plan(rec["stops"]), "time_best": _plan(best["stops"]),
                           "differs": rec["plan_id"] != best["plan_id"], "saving_s": rec["saving_vs_time_best_s"],
                           "recommended_traffic_s": rec["traffic_loss_s"], "time_best_traffic_s": best["traffic_loss_s"],
                           "time_best_car_ahead": best.get("car_ahead"), "status": result["ranking_status"],
                           "second_best_gap_s": rec["second_best_gap_s"], "elapsed_s": result["elapsed_s"]})
    return rows


def main(workers: int):
    started = time.perf_counter()
    races = [r for r in json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8")) if r.get("supported")]
    tasks = [(r["session_id"], r["track"], r["season"], cutoff, r["drivers"]) for r in races for cutoff in CUTOFFS if cutoff < r["total_laps"] - 5]
    source_files = [*sorted((ROOT / "simulator").glob("*.py")), *sorted((ROOT / "data_pipeline").glob("*.py")),
                    *sorted((ROOT / "ml").glob("*.py")), *sorted((ROOT / "configs").glob("*.json")),
                    *sorted((ROOT / "data").rglob("*.json")), *sorted((ROOT / "data").rglob("*.parquet")),
                    *sorted((ROOT / "data/fastf1-cache").rglob("track_status_data.ff1pkl")),
                    ROOT / "artifacts/pace_models.joblib", ROOT / "artifacts/model_metadata.json", ROOT / "scripts/traffic_scan.py"]
    signature = hashlib.sha256(json.dumps({
        "tasks": tasks, "sources": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in source_files if p.exists()}
    }, sort_keys=True).encode()).hexdigest()
    checkpoint_path = ROOT / "reports/rebuild/traffic_scan_progress.json"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {"signature": signature, "chunks": {}, "completed": False}
    if checkpoint_path.exists():
        previous = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if previous.get("signature") == signature:
            checkpoint = previous
    def key(task):
        return f"{task[0]}:{task[3]}"
    def save_progress():
        temporary = checkpoint_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(checkpoint, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        temporary.replace(checkpoint_path)
    pending = [task for task in tasks if key(task) not in checkpoint["chunks"]]
    if len(pending) != len(tasks):
        print(f"Resuming {len(tasks) - len(pending)}/{len(tasks)} race-cutoffs", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, (task, chunk) in enumerate(zip(pending, pool.map(run_cutoff, pending)), len(tasks) - len(pending) + 1):
            checkpoint["chunks"][key(task)] = chunk
            save_progress()
            if index % 20 == 0:
                print(f"{index}/{len(tasks)} race-cutoffs", flush=True)
    rows = [row for task in tasks for row in checkpoint["chunks"][key(task)]]
    ok = [r for r in rows if r["ok"]]

    def summary(items):
        return {"cases": len(items), "differs": sum(r["differs"] for r in items),
                "saving_2s_or_more": sum(r["saving_s"] >= 2 for r in items),
                "clear_and_saving_5s_or_more": sum(r["status"] == "clear" and r["saving_s"] >= 5 for r in items)}

    report = {
        "purpose": "Decision-time comparison of the traffic-aware best plan with the single-car time-best plan, inside the simulator.",
        "cutoffs": list(CUTOFFS), "rival_policy": "model_best", "races": len(races),
        "overall": summary(ok), "not_computable": dict(Counter(r["reason"] for r in rows if not r["ok"])),
        "by_track": {t: summary([r for r in ok if r["track"] == t]) for t in sorted({r["track"] for r in ok})},
        "showcase_candidates": sorted([r for r in ok if r["status"] == "clear" and r["saving_s"] >= 5],
                                      key=lambda r: -r["saving_s"])[:60],
        "cases": rows, "elapsed_s": round(time.perf_counter() - started, 1),
        "caveat": "Simulator-internal: model pace plus simple follow/overtake rules. Not evidence that a real race would go this way.",
    }
    (ROOT / "reports" / "traffic_scan.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    checkpoint["completed"] = True
    save_progress()
    print(json.dumps({k: report[k] for k in ("races", "overall", "not_computable", "elapsed_s")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args().workers)
