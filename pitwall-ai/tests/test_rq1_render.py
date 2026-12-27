"""Full per-track metric tables must render measured results without treating MAE as a dict."""
import json
from pathlib import Path

from ml.rq1 import markdown


def test_measured_per_track_metric_table_renders():
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "reports/rq1/rq1_evaluation.json").read_text(encoding="utf-8"))
    blocks = report["held_out_2025"]["by_track_metrics"]
    assert len(blocks) == len(report["held_out_2025"]["by_track"])
    text = markdown(report)
    for race, block in blocks.items():
        for model, metrics in block.items():
            assert set(("n", "mae_s", "rmse_s", "r2")).issubset(metrics)
            assert f"| {race} | {model} | {metrics['n']} | {metrics['mae_s']} | {metrics['rmse_s']} | {metrics['r2']} |" in text
