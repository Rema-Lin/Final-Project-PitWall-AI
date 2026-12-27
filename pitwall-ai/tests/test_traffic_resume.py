"""Traffic checkpoints skip completed work and reject changed numerical input versions."""
import json

from scripts import traffic_scan


def test_traffic_resume_keeps_versions_separate(tmp_path, monkeypatch):
    data = tmp_path / "data"
    processed = data / "processed"
    processed.mkdir(parents=True)
    (tmp_path / "reports").mkdir()
    (data / "manifest.json").write_text(json.dumps([{"supported": True, "session_id": "fixture",
        "track": "fixture", "season": 2024, "drivers": ["AAA"], "total_laps": 57}]), encoding="utf-8")
    numerical = processed / "fixture.parquet"
    numerical.write_bytes(b"synthetic-version-one")
    calls = []
    def run(task):
        calls.append(task)
        return [{"ok": True, "differs": False, "saving_s": 0., "status": "uncertain", "track": "fixture"}]
    class Pool:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def map(self, function, tasks): return map(function, tasks)
    monkeypatch.setattr(traffic_scan, "ROOT", tmp_path)
    monkeypatch.setattr(traffic_scan, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(traffic_scan, "run_cutoff", run)
    traffic_scan.main(1)
    assert len(calls) == len(traffic_scan.CUTOFFS)
    traffic_scan.main(1)
    assert len(calls) == len(traffic_scan.CUTOFFS), "unchanged inputs must skip finished cutoffs"
    numerical.write_bytes(b"synthetic-version-two")
    traffic_scan.main(1)
    assert len(calls) == 2 * len(traffic_scan.CUTOFFS), "changed data must not mix with old chunks"
