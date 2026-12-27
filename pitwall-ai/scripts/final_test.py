"""The last unseen races: 2026 Las Vegas and Abu Dhabi, without the one car whose data are incomplete.

Rules: configs/final_test_protocol.json. The served system answers; nothing is fitted or changed here.

    python -m scripts.final_test --freeze     # checks that the old answers come out again, then hashes everything
    python -m scripts.final_test              # once; writes reports/blind/final_test_2026.json
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile

import pandas as pd

from data_pipeline import completeness, store as race_store
from data_pipeline.classification import announced_laps
from ml.short_term import field_at, fixed_loss_position, lap_features
from scripts import blind_backtest as blind
from scripts.blind_backtest import OUT, ROOT, digest

PROTOCOL = ROOT / "configs" / "final_test_protocol.json"
RACES = ROOT / "data" / "holdout_2026"
TARGET, STAMP = OUT / "final_test_2026.json", OUT / "final_test_frozen.json"
EXTRA = ("configs/final_test_protocol.json", "scripts/final_test.py")


def protocol() -> dict:
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


@contextmanager
def without(cars: dict[str, list[str]]):
    """Every reader of the lap table sees the race as if these cars had not been there."""
    original = race_store.RaceStore.laps

    def laps(self, session_id):
        frame = original(self, session_id)
        return frame.loc[~frame["driver"].isin(cars.get(session_id, []))].reset_index(drop=True)

    race_store.RaceStore.laps = laps
    try:
        yield
    finally:
        race_store.RaceStore.laps = original


def quality(root: Path, session_id: str, cars: list[str]) -> dict:
    """The blind test's own completeness rules, on a temporary copy without these cars."""
    data = root / "data"
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "data"
        for name in ("processed", "raw", "official"):
            (copy / name).mkdir(parents=True)
        shutil.copytree(data / "raw" / f"{session_id}_archive", copy / "raw" / f"{session_id}_archive")
        for name, column in ((f"processed/{session_id}.parquet", "driver"), (f"raw/{session_id}_laps.parquet", "Driver")):
            frame = pd.read_parquet(data / name)
            frame.loc[~frame[column].astype(str).isin(cars)].to_parquet(copy / name)
        for path in (data / "official").iterdir():
            shutil.copy(path, copy / "official" / path.name)
        original = completeness.load_classification

        def load(*args):  # the stored result is checked against its source first, then the car is left out
            official = original(*args)
            return {**official, "rows": [r for r in official["rows"] if r["driver"] not in cars]}

        completeness.load_classification = load
        try:
            return completeness.check_session(Path(folder), session_id)
        finally:
            completeness.load_classification = original


def hashes() -> dict:
    return {**blind.frozen_hashes(), **{name: digest(ROOT / name) for name in EXTRA}}


def freeze() -> dict:
    """Only after the present code gives every score of the 45 races that were already answered."""
    if TARGET.exists():
        raise SystemExit("已經評分過，不能重新凍結。")
    known = {r["session_id"]: r for name in ("blind_test.json", "holdout_2026.json") for r in json.loads((OUT / name).read_text(encoding="utf-8"))["by_race"]}
    metas = [m for m in json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8")) if m["session_id"] in known]
    again = json.loads(json.dumps(blind.by_race(blind.run_races(ROOT, metas)), default=float))
    allowed = protocol()["known_difference"]
    different = {r["session_id"]: found for r in again if (found := [k for k in r if r[k] != known[r["session_id"]][k]])}
    if len(again) != len(known) or different != allowed:
        raise SystemExit(f"現在的程式和之前的成績不同，沒有凍結：{different}")
    files, before = hashes(), json.loads((OUT / "frozen.json").read_text(encoding="utf-8"))["files"]
    record = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "races_answered_again": len(again), "different_from_before": different,
              "changed_since_first_freeze": [name for name, value in before.items() if files[name] != value], "files": files}
    STAMP.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in record.items() if k != "files"}, ensure_ascii=False))
    return record


def answer(root: Path, metas: list[dict], cars: dict[str, list[str]], seconds: int) -> list[dict]:
    fractions, races = blind.protocol()["questions"]["race_order"]["fractions"], []
    with without(cars):
        for meta in metas:
            short, order = blind.score_short_term(root, meta), blind.score_race_order(root, meta, fractions)
            features = lap_features(race_store.RaceStore(root).laps(meta["session_id"]), announced_laps(meta, root))
            for case in short["rejoin"]:
                assert case["driver"] not in cars.get(meta["session_id"], [])
                case["best_fixed"] = fixed_loss_position(*field_at(features, case["driver"], case["lap"]), float(seconds))
            races.append({**short, "race_order": order["race_order"], "refused": {**short["refused"], "race_order": order["refused"]}})
    return races


def rejoin_table(cases: list[dict]) -> dict:
    """Mean places off for the system and both simple rules; `cases` are clean stops only."""
    off = lambda name: round(sum(abs(c[name] - c["actual"]) for c in cases) / len(cases), 4) if cases else None
    return {"cases": len(cases), "system": off("position"), "best_fixed": off("best_fixed"), "fixed_23_s": off("simple")}


def main() -> dict:
    if TARGET.exists():
        raise SystemExit(f"這兩場只能評分一次，結果已在 {TARGET.relative_to(ROOT)}。")
    if not STAMP.exists():
        raise SystemExit("還沒凍結：先執行 --freeze。")
    rules, frozen = protocol(), json.loads(STAMP.read_text(encoding="utf-8"))
    changed = [name for name, value in hashes().items() if frozen["files"].get(name) != value]
    if changed:
        raise SystemExit(f"凍結後有檔案被改過，不能評分：{changed}")
    seconds = int(json.loads((OUT / "walk_forward.json").read_text(encoding="utf-8"))["questions"]["rejoin"]["simple_rule"]["2025"].split("_")[1])
    checks = [quality(RACES, sid, cars) for sid, cars in rules["sessions"].items()]
    if not all(c["included"] for c in checks):
        raise SystemExit(f"拿掉那台車後資料還是不完整，沒有評分：{checks}")
    metas = [m for m in json.loads((RACES / "data" / "manifest.json").read_text(encoding="utf-8")) if m["session_id"] in rules["sessions"]]
    assert len(metas) == len(rules["sessions"])
    races = answer(RACES, metas, rules["sessions"], seconds)
    clean = {r["session_id"]: [c for c in r["rejoin"] if not c["neutralised"]] for r in races}
    record = {"scored_at_utc": datetime.now(timezone.utc).isoformat(), "frozen_at_utc": frozen["frozen_at_utc"], "protocol_version": rules["version"],
              "protocol_sha256": digest(PROTOCOL), "removed_cars": rules["sessions"], "best_fixed_seconds": seconds, "completeness": checks,
              "processed_sha256": {sid: digest(RACES / "data" / "processed" / f"{sid}.parquet") for sid in rules["sessions"]},
              "rejoin": {"all": rejoin_table([c for cases in clean.values() for c in cases]), **{sid: rejoin_table(cases) for sid, cases in clean.items()}},
              "scores": blind.score_all(races, blind.protocol()["statistics"], blind.base_rate()), "by_race": blind.by_race(races), "cases": blind.case_list(races)}
    TARGET.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"best_fixed_seconds": seconds, "rejoin": record["rejoin"], "by_race": record["by_race"]}, ensure_ascii=False, indent=1))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    freeze() if parser.parse_args().freeze else main()
