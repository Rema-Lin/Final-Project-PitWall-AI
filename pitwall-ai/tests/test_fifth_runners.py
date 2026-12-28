"""Runner bookkeeping and numerical-input isolation without models or subprocesses."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scripts import agent_eval, agent_report, rebuild_all, verify_all
from scripts.qwen_compare import KEEPS_TYRES
from simulator import rq2


def write(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")
    return path


def test_agent_fingerprints_cover_numerical_inputs_and_never_credentials(tmp_path):
    paths = ["agents/service.py", "data_pipeline/decision.py", "simulator/montecarlo.py", "ml/models.py",
             "mcp_server/server.py", "configs/field_sim.json", "artifacts/pace_models.joblib",
             "artifacts/residual_bank.parquet", "artifacts/incident_bank.json", "data/manifest.json",
             "data/processed/race.parquet", "data/raw/race_archive/rcm.json", "data/official/race.json"]
    for name in paths:
        write(tmp_path, name, "synthetic fixture")
    write(tmp_path, ".env", "synthetic excluded credential")
    write(tmp_path, "artifacts/.env.private", "synthetic excluded credential")
    before = agent_eval.source_fingerprints(tmp_path)
    assert set(paths) <= before.keys()
    assert not any(Path(name).name.startswith(".env") for name in before)
    write(tmp_path, "artifacts/pace_models.joblib", "changed numerical model")
    assert agent_eval.source_fingerprints(tmp_path) != before


def fake_evaluation(monkeypatch, tmp_path, cases, on_run=None):
    monkeypatch.setattr(agent_eval, "ROOT", tmp_path)
    write(tmp_path, "scripts/agent_eval.py", "fixture runner fingerprint")
    write(tmp_path, "data/manifest.json", "original input")
    data = {"cases": cases, "sha256": "fixture-set"}
    monkeypatch.setattr(agent_eval, "load", lambda name: data)
    llm = SimpleNamespace(describe=lambda: {"provider": "fixture", "base_url": "http://mock.invalid", "model": "fixture"},
                          redact=lambda value: value, close=lambda: None)
    monkeypatch.setattr(agent_eval.ServerLLM, "from_env", lambda: llm)
    tools = SimpleNamespace(describe=lambda: {"transport": "fixture"}, close=lambda: None)
    monkeypatch.setattr(agent_eval, "DirectToolClient", lambda: tools)
    calls = []

    class Runtime:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, question, screen, arch):
            calls.append(question)
            if on_run:
                on_run(question)
            return {"status": "answered"}

    monkeypatch.setattr(agent_eval, "AgentRuntime", Runtime)
    monkeypatch.setattr(agent_eval, "score_case", lambda case, result: {
        "id": case["id"], "status": "answered", "success": True, "total_s": 0.01})
    monkeypatch.setattr(agent_eval, "summarize", lambda rows: {
        "runs": len(rows), "task_success_rate": 1, "tool_and_arguments_correct_rate": 1,
        "blocked_rate": 0, "fallback_rate": 0, "latency_s": {"total_s": {"p95": .01}}})
    return llm, calls


def test_agent_resume_skips_completed_rows_and_clears_pause(monkeypatch, tmp_path):
    cases = [{"id": name, "question": name, "screen": None} for name in ("a", "b")]
    llm, calls = fake_evaluation(monkeypatch, tmp_path, cases)
    path = write(tmp_path, "reports/agent_eval/dev-resume-r1.json", "")
    report = {"run_id": "r1", "set": "agent_dev", "set_sha256": "fixture-set", "architectures": ["C1"], "repeat": 1,
              "transport_name": "direct", "deadline_s": 150, "label": "resume", "case_ids": ["a", "b"],
              "source_sha256": agent_eval.source_fingerprints(), "llm": llm.describe(), "completed": False,
              "paused_at": "old", "pause_reason": "old", "stopped_at": "old",
              "rows": [{"id": "a", "architecture": "C1", "repeat": 0}], "summary": {}, "paired": {}}
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["agent_eval", "--resume", "r1"])
    agent_eval.main()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert calls == ["b"] and len(saved["rows"]) == 2
    assert saved["completed"] and saved["state"] == "completed"
    assert "paused_at" not in saved and "pause_reason" not in saved and saved["stopped_at"] != "old"


def test_agent_stops_if_numerical_inputs_change_midrun(monkeypatch, tmp_path):
    cases = [{"id": name, "question": name, "screen": None} for name in ("a", "b")]
    _, calls = fake_evaluation(monkeypatch, tmp_path, cases, lambda _: write(tmp_path, "data/manifest.json", "changed input"))
    monkeypatch.setattr(sys, "argv", ["agent_eval", "--set", "dev", "--arch", "C1", "--transport", "direct"])
    with pytest.raises(RuntimeError, match="changed"):
        agent_eval.main()
    saved = json.loads(next((tmp_path / "reports/agent_eval").glob("*.json")).read_text(encoding="utf-8"))
    assert calls == ["a"] and len(saved["rows"]) == 1
    assert not saved["completed"] and saved["state"] == "interrupted"
    assert saved["stop_reason"] == "source_or_numerical_inputs_changed"


def test_rebuild_resume_keeps_before_metrics_and_removes_temporary_traces(monkeypatch, tmp_path):
    monkeypatch.setattr(rebuild_all, "ROOT", tmp_path)
    monkeypatch.setattr(rebuild_all, "STEPS", [("train", ["fixture_train"]), ("traffic_scan", ["fixture_scan"])])
    monkeypatch.setattr(rebuild_all, "metrics", lambda: {"current": 1})
    path = write(tmp_path, "reports/rebuild/rebuild.json", json.dumps({
        "before": {"original": 2}, "steps": {"train": {"returncode": 0}}, "paused_at": "old", "pause_reason": "old"}))
    trace_dirs = []

    def run(command, **kwargs):
        trace = Path(kwargs["env"]["PITWALL_TRACE_DIR"])
        assert trace.exists() and kwargs["env"]["PITWALL_LLM_KEY_FILE"] == "none"
        assert "LLM_API_KEY" not in kwargs["env"]
        trace_dirs.append(trace)
        state = json.loads(path.read_text(encoding="utf-8"))
        assert state["steps"]["traffic_scan"]["status"] == "running"
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(rebuild_all.subprocess, "run", run)
    monkeypatch.setenv("LLM_API_KEY", "synthetic-unused-key")
    monkeypatch.setattr(rebuild_all.sys, "argv", ["rebuild_all", "--from", "traffic_scan"])
    rebuild_all.main()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["before"] == {"original": 2} and saved["completed"]
    assert saved["status"] == "completed" and "paused_at" not in saved
    assert not any(p.exists() for p in trace_dirs)


def test_rebuild_failed_step_is_checkpointed(monkeypatch, tmp_path):
    monkeypatch.setattr(rebuild_all, "ROOT", tmp_path)
    monkeypatch.setattr(rebuild_all, "STEPS", [("train", ["fixture"])])
    monkeypatch.setattr(rebuild_all, "metrics", lambda: {})
    monkeypatch.setattr(rebuild_all.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=7))
    monkeypatch.setattr(rebuild_all.sys, "argv", ["rebuild_all"])
    with pytest.raises(SystemExit) as stopped:
        rebuild_all.main()
    saved = json.loads((tmp_path / "reports/rebuild/rebuild.json").read_text(encoding="utf-8"))
    assert stopped.value.code == 7 and saved["status"] == "failed" and not saved["completed"]
    assert saved["incomplete_step"] == "train" and saved["steps"]["train"]["returncode"] == 7


def test_verify_does_not_claim_success_before_all_selected_checks_finish(monkeypatch, tmp_path):
    monkeypatch.setattr(verify_all, "ROOT", tmp_path)
    path = tmp_path / "reports/verification/summary.json"

    def run(*args, **kwargs):
        state = json.loads(path.read_text(encoding="utf-8"))
        assert state["completed"] is False and state["passed"] is False
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(verify_all.subprocess, "run", run)
    monkeypatch.setattr(verify_all.sys, "argv", ["verify_all", "--skip-ui", "--skip-calendar"])
    with pytest.raises(SystemExit) as stopped:
        verify_all.main()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert stopped.value.code == 0 and saved["completed"] and saved["passed"]
    assert saved["skipped"] == {"ui": True, "calendar": True}


def test_agent_report_accepts_relative_path_and_matches_reviewer_model(monkeypatch, tmp_path):
    monkeypatch.setattr(agent_report, "ROOT", tmp_path)
    llm = {"provider": "fixture", "base_url": "http://mock.invalid", "model": "one"}
    source = "reports/agent_eval/dev-fixture.json"
    write(tmp_path, source, json.dumps({"set": "agent_dev", "set_sha256": "fixture", "llm": llm,
                                      "summary": {}, "completed": False, "state": "interrupted"}))
    reviewer = {"llm": llm, "cases": 20, "false_accept_rate": 0, "false_reject_rate": 0, "model_error_rate": 0}
    write(tmp_path, "reports/reviewer_eval/01.json", json.dumps(reviewer))
    write(tmp_path, "reports/reviewer_eval/02.json", json.dumps({**reviewer, "llm": {**llm, "model": "other"}}))
    agent_report.generate(Path(source))
    saved = json.loads((tmp_path / "reports/rq4/rq4_evaluation.json").read_text(encoding="utf-8"))
    assert not saved["formal"] and not saved["completed"]
    assert saved["reviewer_source"].endswith("01.json")
    assert saved["followup"] is None


def test_rq3_is_about_model_size_and_rq4_about_skills_and_roles():
    """The saved reports must answer the questions in the project plan and agree with their sources."""
    root = agent_report.ROOT / "reports"
    size = json.loads((root / "rq3/rq3_evaluation.json").read_text(encoding="utf-8"))
    source = json.loads((root / "qwen_compare/results.json").read_text(encoding="utf-8"))["models"]
    rows = {row["model"]: row for row in size["models"]}
    assert all(rows[m]["model_success"] == source[m]["model_success"] for m in ("Qwen3-4B", "Qwen3-8B", "Qwen3.5-9B", "Qwen3.5-27B"))
    # With the corrected answer key two models just reach the task target and none reaches the tool target.
    assert {m for m, row in rows.items() if row["meets_targets"]["model_success"]} == {"Qwen3.6-27B", "Qwen4-35B-A3B（網站使用）"}
    assert not any(row["meets_targets"]["tool_and_arguments"] for row in rows.values())
    assert not any(m["right_by_question"][q] for m in source.values() for q in KEEPS_TYRES)
    text = (root / "rq3/RQ3.md").read_text(encoding="utf-8")
    assert "沒有一組三項目標都達到" in text and "標準答案寫錯" in text and "96.7%" in text
    roles = (root / "rq4/RQ4.md").read_text(encoding="utf-8")
    assert all(pair in roles for pair in ("C2 − C1", "C4 − C3", "C3 − C1", "C4 − C2")) and "還不能說" in roles
    # The same 60 questions with and without Skills: the counts in the report are the ones in the saved run.
    skills = json.loads((root / "rq4/rq4_evaluation.json").read_text(encoding="utf-8"))["skills_on_60"]
    run = json.loads((root.parent / skills["source"]).read_text(encoding="utf-8"))
    right = {a: sum(r["model_success"] for r in run["rows"] if r["architecture"] == a) for a in ("C3", "C4")}
    assert run["completed"] and f"| 模型自己答對 | {right['C3']}／60 | {right['C4']}／60 |" in roles
    low, high = skills["paired"]["model_success"]["ci95"]
    assert low <= 0 <= high and "看不出 Skills 有沒有幫助" in roles
    # The 24 new questions: both scores are shown, the one of the run and the one after the scorer fix.
    new = json.loads((root / "skills_effect/result.json").read_text(encoding="utf-8"))
    for name, scores in (("開考時的評分", new["summary"]), ("修正評分後", new["after_scorer_fix"]["summary"])):
        assert f"| 答對，{name} | {scores['C3']['correct']}／72 | {scores['C4']['correct']}／72 |" in roles
    assert "不能說已經證明更準" in roles


def test_agent_report_shows_partial_retest_separately_and_rejects_other_question_sets(monkeypatch, tmp_path):
    monkeypatch.setattr(agent_report, "ROOT", tmp_path)
    llm = {"provider": "fixture", "base_url": "http://mock.invalid", "model": "one"}

    def summary(fallback, p95):
        return {"runs": 15, "task_success_rate": 1.0, "model_success_rate_without_template": 1 - fallback,
                "tool_and_arguments_correct_rate": 1.0, "answer_semantics_pass_rate": 1.0, "fallback_rate": fallback,
                "latency_s": {"total_s": {"p50": 20.0, "p95": p95}}, "tokens": {"output_tokens": 100}}

    base = {"set": "agent_dev", "set_sha256": "fixture", "llm": llm, "completed": True, "state": "completed",
            "summary": {arch: summary(0.25, 111.0) for arch in ("C1", "C2", "C3", "C4")}}
    later = {**base, "summary": {"C3": summary(0.0, 55.5)}, "resumed_at": ["2026-11-16T10:00:00+08:00"],
             "paired": {"C4_minus_C3": {"success": {"difference": 0.0, "ci95": [0.0, 0.0], "paired_cases": 15}}}}
    write(tmp_path, "reports/agent_eval/dev-base.json", json.dumps(base))
    write(tmp_path, "reports/agent_eval/dev-later.json", json.dumps(later))
    agent_report.generate(Path("reports/agent_eval/dev-base.json"), Path("reports/agent_eval/dev-later.json"))
    text = (tmp_path / "reports/rq4/RQ4.md").read_text(encoding="utf-8")
    main_table, section = text.split("## 續修後重測")
    assert "| C3 | 15 | 1.0 | 0.75 |" in main_table and "55.5" not in main_table
    assert "| C3 | 15 | 1.0 | 1.0 | 1.0 | 0.0 | 20.0 | 55.5 | 100 |" in section and "暫停後" in section
    saved = json.loads((tmp_path / "reports/rq4/rq4_evaluation.json").read_text(encoding="utf-8"))
    assert saved["summary"]["C3"]["fallback_rate"] == 0.25 and saved["followup"]["summary"]["C3"]["fallback_rate"] == 0.0
    write(tmp_path, "reports/agent_eval/dev-other.json", json.dumps({**later, "set_sha256": "other"}))
    with pytest.raises(SystemExit):
        agent_report.generate(Path("reports/agent_eval/dev-base.json"), Path("reports/agent_eval/dev-other.json"))


def test_agent_report_combines_only_identical_frozen_versions_with_disjoint_architectures(monkeypatch, tmp_path):
    monkeypatch.setattr(agent_report, "ROOT", tmp_path)
    monkeypatch.setattr("agents.evaluation.summarize", lambda rows: {"runs": len(rows)})
    monkeypatch.setattr("agents.evaluation.paired_difference", lambda a, b, key: {"paired_cases": len(a)})

    def run(arches, **changes):
        base = {"run_id": "-".join(arches), "set": "agent_dev", "set_sha256": "s", "source_sha256": {"agents/a.py": "1"},
                "case_ids": ["q1"], "questions": 1, "repeat": 1, "transport_name": "mcp", "deadline_s": 150, "limits": {},
                "llm": {"provider": "p", "base_url": "u", "model": "m"}, "tool_transport": {}, "local_gpu": False,
                "completed": True, "architectures": arches, "started_at": "1", "completed_at": "2",
                "rows": [{"id": "q1", "architecture": arch, "repeat": 0} for arch in arches]}
        return json.dumps({**base, **changes})

    write(tmp_path, "reports/agent_eval/a.json", run(["C3", "C4"]))
    write(tmp_path, "reports/agent_eval/b.json", run(["C1", "C2"]))
    out = agent_report.combine([Path("reports/agent_eval/a.json"), Path("reports/agent_eval/b.json")], Path("reports/agent_eval/c.json"))
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["architectures"] == ["C1", "C2", "C3", "C4"] and len(saved["rows"]) == 4
    assert set(saved["paired"]) == {"C2_minus_C1", "C4_minus_C3", "C3_minus_C1", "C4_minus_C2", "C4_minus_C1"}
    assert saved["combined_from"] == ["reports/agent_eval/a.json", "reports/agent_eval/b.json"]
    for name, changes in (("version", {"source_sha256": {"agents/a.py": "2"}}), ("overlap", {"architectures": ["C1", "C3"]}),
                          ("unfinished", {"completed": False}), ("model", {"llm": {"provider": "p", "base_url": "u", "model": "x"}})):
        write(tmp_path, f"reports/agent_eval/{name}.json", run(["C1", "C2"], **changes))
        with pytest.raises(SystemExit):
            agent_report.combine([Path("reports/agent_eval/a.json"), Path(f"reports/agent_eval/{name}.json")], Path("reports/agent_eval/x.json"))


def test_seed_evaluators_compare_identical_cases_for_every_policy(monkeypatch):
    cases = [
        {"session_id": "fixture", "driver": "AAA", "as_of_lap": 10, "plans": {"S0": [1], "S1": [2], "S2": [3]}},
        {"session_id": "fixture", "driver": "BBB", "as_of_lap": 10, "plans": {"S0": None, "S1": [2], "S2": [3]}},
        {"session_id": "fixture", "driver": "CCC", "as_of_lap": 10, "plans": {"S0": [4], "S1": [2], "S2": [3]}},
    ]
    monkeypatch.setattr(rq2, "time_of", lambda engine, sid, driver, cutoff, stops, model: None if stops == [4] else float(stops[0]))
    rows, skipped = rq2.score_common_plans(None, cases, 7)
    assert {r["driver"] for r in rows} == {"AAA"}
    assert {r["policy"] for r in rows} == {"S0", "S1", "S2"}
    assert [r["regret_s"] for r in rows] == [0, 1, 2]
    assert {r["reason"] for r in skipped} == {"policy_plan_unavailable", "policy_evaluation_unavailable"}
