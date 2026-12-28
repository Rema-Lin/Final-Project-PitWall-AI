"""Write RQ3 (model size, from the Qwen comparison) and RQ4 (Skills and four roles, from the C1–C4 runs)."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from agents.evaluation import paired_difference
from agents.llm import MODEL

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {"tool_and_arguments": 0.95, "model_success": 0.90, "total_p95_s": 30}  # from the project plan
# file, key in the file, name shown, size, compression. The last two have more parameters in total but use about 3B per token.
MODELS = (("results.json", "Qwen3-4B", "Qwen3-4B", "4B", "Q4_K_M"),
          ("results.json", "Qwen3-8B", "Qwen3-8B", "8B", "Q4_K_M"),
          ("results.json", "Qwen3.5-9B", "Qwen3.5-9B", "9B", "Q4_K_M"),
          ("results.json", "Qwen3.5-27B", "Qwen3.5-27B", "27B", "Q4_K_M"),
          ("results.json", "Qwen3.6-27B", "Qwen3.6-27B", "27B", "Q4_K_M"),
          ("results.json", "Qwen3.8-27B", "Qwen3.8-27B", "27B", "Q4_K_M"),
          ("results.json", "Qwen3.5-35B-A3B", "Qwen3.5-35B-A3B", "35B（每次用 3B）", "Q4_K_M"),
          ("results.json", "Qwen3.6-35B-A3B", "Qwen3.6-35B-A3B", "35B（每次用 3B）", "Q4_K_M"),
          ("results.json", "Qwen4-35B-A3B", "Qwen4-35B-A3B", "35B（每次用 3B）", "Q4_K_M"),
          ("results_round2.json", "qwen4-35b-a3b-ud-q5_k_xl", "Qwen4-35B-A3B（網站使用）", "35B（每次用 3B）", "Q5_K_XL"))
SIZE_PAIRS = (("Qwen3-8B - Qwen3-4B", "同為 Qwen3"), ("Qwen3.5-27B - Qwen3.5-9B", "同為 Qwen3.5"),
              ("Qwen3.5-27B - Qwen3-4B", "版本也不同"))


def model_size():
    """RQ3: can a small local model do the tool work? Reads the finished comparison; asks nothing."""
    folder = ROOT / "reports/qwen_compare"
    saved = {name: json.loads((folder / name).read_text(encoding="utf-8")) for name in ("results.json", "results_round2.json")}
    rows = []
    for file, key, name, size, compression in MODELS:
        m = saved[file]["models"][key]
        row = {"model": name, "size": size, "compression": compression, "source": f"reports/qwen_compare/{file}", "runs": m["runs"],
               "right": m["right"], "model_success": m["model_success"], "tool_and_arguments": m["tool_and_arguments"],
               "refuse_or_ask": m["refuse_or_ask"], "total_p50_s": m["total_s"]["p50"], "total_p95_s": m["total_s"]["p95"],
               "before_correction": {"right": m["old_key_right"], "tool_and_arguments": m["old_key_tool_and_arguments"]}}
        row["meets_targets"] = {"tool_and_arguments": row["tool_and_arguments"] >= TARGETS["tool_and_arguments"],
                                "model_success": row["model_success"] >= TARGETS["model_success"],
                                "total_p95_s": row["total_p95_s"] <= TARGETS["total_p95_s"]}
        rows.append(row)
    pairs = {name: {**saved["results.json"]["pairs"][name], "note": note} for name, note in SIZE_PAIRS}
    passed = [r["model"] for r in rows if all(r["meets_targets"].values())]
    able = [r["model"] for r in rows if r["meets_targets"]["model_success"]]
    span = lambda group, value: f"{min(map(value, group)) * 100:.1f}–{max(map(value, group)):.1%}"
    success, tools, first = (lambda r: r["model_success"]), (lambda r: r["tool_and_arguments"]), (lambda r: r["before_correction"]["right"] / r["runs"])
    small, large = rows[:3], rows[3:]  # 4B, 8B, 9B; then 27B and 35B-A3B
    lines = ["# RQ3：多大的本地模型才能做好策略工具的工作？", "",
             f"**答案：4B、8B、9B 不夠可靠，只答對 {span(small, success)}。27B 和 35B-A3B 好很多，答對 {span(large, success)}，但{'沒有一組' if not passed else f'只有 {len(passed)} 組'}三項目標都達到。**", "",
             "計畫書的原題是「小型本地 LLM 能否可靠執行 MCP 策略任務？」並列出 4B、8B、27B。", "", "## 結果", "",
             "同樣 60 題，每題問 3 次，共 180 次。只算模型自己答對的，由程式用固定格式補救的不算。", "",
             "| 模型 | 大小 | 量化 | 任務成功 | 工具和參數正確 | 該拒絕或反問時做對 | 每題時間中位數 | 95% 在幾秒內 | 達到哪些目標 |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in rows:
        met = "、".join(name for key, name in (("model_success", "任務"), ("tool_and_arguments", "工具"), ("total_p95_s", "時間")) if r["meets_targets"][key]) or "沒有"
        lines.append(f"| {r['model']} | {r['size']} | {r['compression']} | {r['model_success']:.1%}（{r['right']}／{r['runs']}） | {r['tool_and_arguments']:.1%} "
                     f"| {r['refuse_or_ask']:.1%} | {r['total_p50_s']:.1f} 秒 | {r['total_p95_s']:.1f} 秒 | {met} |")
    lines += ["", "三項目標來自計畫書：工具正確率至少 95%、任務成功率至少 90%、95% 的問題在 30 秒內完成。時間包含工具計算。", "",
              f"- 三項都達到：{'、'.join(passed) or '沒有'}。", f"- 任務成功率達到 90%：{'、'.join(able)}。",
              f"- 工具和參數正確率最高 {max(map(tools, rows)):.1%}，沒達到 95%。" if max(map(tools, rows)) < TARGETS["tool_and_arguments"] else "- 有模型的工具和參數正確率達到 95%。", "",
              "## 更正：4 題的標準答案寫錯", "",
              "2026-12-27 發現 formal_12、14、16、18 的標準答案有錯。題目問「繼續用目前的硬胎」，標準答案卻也接受換成新胎的算法，每圈約快 0.5–1.0 秒。"
              "當時的工具說明沒寫清楚，每個模型都這樣算，也都算答對。現在改算答錯。", "",
              f"- 更正前，任務成功率是 {span(rows, first)}，工具和參數正確率是 {span(rows, lambda r: r['before_correction']['tool_and_arguments'])}，有 {sum(first(r) >= TARGETS['model_success'] and r['before_correction']['tool_and_arguments'] >= TARGETS['tool_and_arguments'] and r['meets_targets']['total_p95_s'] for r in rows)} 組三項都達到。",
              f"- 每個模型的任務成功率都少了 {span(rows, lambda r: first(r) - success(r)).rstrip('%')} 個百分點。前幾名還是分不出高下，選用的模型也不變。",
              "- 網站的工具說明和檢查在同一天修好，但沒有再用這些模型重考。", "", "## 大小的差別", "",
              "| 比較 | 差距（百分點） | 95% 範圍 | 說明 |", "| --- | ---: | ---: | --- |"]
    for name, p in pairs.items():
        big, small = name.split(" - ")
        lines.append(f"| {big} 比 {small} | {p['difference'] * 100:+.1f} | {p['ci95'][0] * 100:.1f} 到 {p['ci95'][1] * 100:.1f} | {p['note']} |".replace("| -", "| −"))
    lines += ["", "95% 範圍包含 0 就算平手。", "", "## 限制", "",
              "- 這 60 題只考「一個 AI」模式（C1），**不是網站現在使用的 C4 的正確率**。",
              "- 只有 Qwen 系列、一台自行架設的 AI server、4-bit 或 5-bit 量化。2B 和 14B 沒有測。",
              "- 不同大小的模型大多也是不同版本，只有上表標「同為」的比較能單看大小。",
              "- 最後一列的伺服器程式和量化都和前面不同，不能和前面九列直接比高下。",
              "- 提示詞是用 Qwen3.8-27B 和 Qwen4 調整的，可能對它們比較有利。",
              "- 完整說明、口語題和計分規則見 [QWEN.md](../qwen_compare/QWEN.md)。", ""]
    out = ROOT / "reports/rq3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "RQ3.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "rq3_evaluation.json").write_text(json.dumps({"generated_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
        "question": "local model size", "questions": 60, "repeat": 3, "architecture": "C1", "targets": TARGETS,
        "models": rows, "size_pairs": pairs, "not_tested": ["2B", "14B"]}, ensure_ascii=False, indent=2), encoding="utf-8")


def followup_section(report, source, baseline):
    """Later partial retest, shown beside (never merged into) the same-version table above."""
    if report["set_sha256"] != baseline["set_sha256"]:
        raise SystemExit("Follow-up run used a different question set; it cannot be shown beside this report")
    lines = ["", "## 續修後重測（不併入上表）", "",
             f"來源：`{source}`；測試完成：{report.get('completed', False)}；題庫與上表相同，程式版本較新。",
             f"只重測{', '.join(report['summary'])}，其餘架構沒有同版成績；上表的跨架構配對不因此更新。", "",
             "| 架構 | 次數 | 任務成功率 | 模型直接成功率 | 工具與參數正確率 | 模板回退率 | P50（秒） | P95（秒） | 輸出tokens |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arch, s in report["summary"].items():
        lines.append(f"| {arch} | {s['runs']} | {s['task_success_rate']} | {s.get('model_success_rate_without_template')} | {s['tool_and_arguments_correct_rate']} | {s['fallback_rate']} | {s['latency_s']['total_s']['p50']} | {s['latency_s']['total_s']['p95']} | {s['tokens']['output_tokens']} |")
    lines.append("")
    for name, paired in report.get("paired", {}).items():
        p = paired.get("success")
        if p:
            b, a = name.split("_minus_")
            lines.append(f"- 同版 {b} − {a}：成功率差異 {p['difference']}，95%區間 {p['ci95']}，共 {p['paired_cases']} 題。")
    if report.get("resumed_at"):
        lines.append(f"- 測試曾暫停後以同一版本接續（{len(report['resumed_at'])}次），延遲跨不同時段量測，僅作描述。")
    lines.append("- 與上表的前後差異來自不同程式版本與不同時段的閘道負載，不是受控實驗。")
    return lines


def combine(paths, out: Path):
    """Join completed runs of one frozen version that tested different architectures; refuses anything else."""
    from agents.evaluation import paired_difference, summarize
    from scripts.agent_eval import PAIRS

    resolved = [Path(p).resolve() if Path(p).is_absolute() else (ROOT / p).resolve() for p in paths]
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in resolved]
    first = runs[0]
    for run in runs:
        if not run.get("completed"):
            raise SystemExit("Cannot combine: every run must be completed")
        for field in ("set", "set_sha256", "source_sha256", "case_ids", "repeat", "transport_name", "deadline_s", "limits"):
            if run[field] != first[field]:
                raise SystemExit(f"Cannot combine: {field} differs, so the runs are not the same frozen version")
        if any(run["llm"].get(k) != first["llm"].get(k) for k in ("provider", "model", "hardware")):
            raise SystemExit("Cannot combine: model or server differs")
    architectures = [arch for run in runs for arch in run["architectures"]]
    if len(set(architectures)) != len(architectures):
        raise SystemExit("Cannot combine: an architecture appears in more than one run")
    architectures.sort()
    rows = [row for run in runs for row in run["rows"]]
    by_arch = {arch: [row for row in rows if row["architecture"] == arch] for arch in architectures}
    sources = [p.relative_to(ROOT).as_posix() for p in resolved]
    combined = {key: first[key] for key in ("set", "set_sha256", "questions", "case_ids", "transport_name", "repeat", "llm",
                                            "tool_transport", "limits", "deadline_s", "local_gpu", "source_sha256")}
    combined.update(
        run_id="combined-" + "-".join(run["run_id"] for run in runs), combined_from=sources, architectures=architectures,
        completed=True, state="completed", started_at=min(run["started_at"] for run in runs),
        completed_at=max(run["completed_at"] for run in runs),
        resumed_at=[stamp for run in runs for stamp in run.get("resumed_at", [])],
        label="combined same-version runs",
        note="Rows copied unchanged from same-version runs. Architectures from different runs were not interleaved in time, so cross-run latency differences include server load.",
        rows=rows, summary={arch: summarize(by_arch[arch]) for arch in architectures},
        paired={f"{b}_minus_{a}": {k: paired_difference(by_arch[a], by_arch[b], k) for k in ("success", "tool_and_arguments_correct")}
                for a, b in PAIRS if a in by_arch and b in by_arch})
    out = Path(out) if Path(out).is_absolute() else ROOT / out
    out.write_text(json.dumps(combined, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return out


def skills_on_60(model: str) -> tuple[dict | None, str | None]:
    """The newest completed run that asked the 60 questions with and without Skills, for the same model."""
    for path in sorted((ROOT / "reports/agent_eval").glob("formal-skill-*.json"), reverse=True):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("completed") and run["llm"]["model"] == model and {"C3", "C4"} <= set(run["summary"]):
            rows = {a: [r for r in run["rows"] if r["architecture"] == a] for a in ("C3", "C4")}
            return {"rows": rows, "paired": {k: paired_difference(rows["C3"], rows["C4"], k)
                                             for k in ("model_success", "success", "tool_and_arguments_correct")}}, path.relative_to(ROOT).as_posix()
    return None, None


def skills_section(run: dict, source: str) -> list[str]:
    counts = {a: {k: sum(bool(r[k]) for r in rows) for k in run["paired"]} for a, rows in run["rows"].items()}
    total = len(run["rows"]["C3"])
    lines = ["", f"## 有沒有 Skills：{total} 題", "", f"來源：`{source}`。同一個模型、同一版程式，每題各問一次。", "",
             "| 項目 | C3 沒有 Skills | C4 有 Skills | C4 − C3 | 95% 範圍 |", "| --- | ---: | ---: | ---: | ---: |"]
    for key, label in (("model_success", "模型自己答對"), ("success", "加上固定格式補救"), ("tool_and_arguments_correct", "工具和參數正確")):
        p = run["paired"][key]
        lines.append(f"| {label} | {counts['C3'][key]}／{total} | {counts['C4'][key]}／{total} | {p['difference']} | {p['ci95'][0]} 到 {p['ci95'][1]} |")
    low, high = run["paired"]["model_success"]["ci95"]
    verdict = "Skills 有幫助。" if low > 0 else "有 Skills 反而比較差。" if high < 0 else "**看不出 Skills 有沒有幫助。**"
    return lines + ["", f"跑之前先訂好：看「模型自己答對」，95% 範圍完全大於 0 才算有幫助。結果：{verdict}",
                    "這些題目在修正程式時看過，而且每題只問一次。",
                    "這是 Skills 分段以前考的，當時只有策略角色讀得到 Skill。分段後的比較見下一節。"]


def new_questions_section(model: str) -> tuple[list[str], dict | None]:
    """The 24 new questions with and without Skills (scripts.skills_effect): the scores of the run and those after the scorer fix."""
    source = "reports/skills_effect/result.json"
    if not (ROOT / source).exists():
        return [], None
    run = json.loads((ROOT / source).read_text(encoding="utf-8"))
    if run.get("model") != model or not run.get("completed_at"):
        return [], None
    first, fixed = run["summary"], run.get("after_scorer_fix", {}).get("summary", run["summary"])
    gap = lambda s, key: f"{s['C4_minus_C3'][key]['difference']} | {s['C4_minus_C3'][key]['ci95'][0] + 0.0} 到 {s['C4_minus_C3'][key]['ci95'][1]}"
    right = lambda s, arch: f"{s[arch]['correct']}／{s[arch]['runs']}"
    lines = ["", "## 有沒有 Skills：24 題新題目", "", f"來源：`{source}`。Skills 分段後考的；題目、評分和判定規則在開考前存好，每題各問 3 次。", "",
             "| 項目 | C3 沒有 Skills | C4 有 Skills | C4 − C3 | 95% 範圍 |", "| --- | ---: | ---: | ---: | ---: |",
             f"| 答對，開考時的評分 | {right(first, 'C3')} | {right(first, 'C4')} | {gap(first, 'correct')} |",
             f"| 答對，修正評分後 | {right(fixed, 'C3')} | {right(fixed, 'C4')} | {gap(fixed, 'correct')} |",
             f"| 該寫的內容寫了幾成（修正評分後） | {fixed['C3']['complete']} | {fixed['C4']['complete']} | {gap(fixed, 'complete')} |", "",
             "95% 範圍完全大於 0 才算有幫助。答對率在開考時的評分沒有過，修正 1 個讀錯的答案後剛好過，所以是**有幫助的跡象，不能說已經證明更準**。",
             "內容完整有過，但主要是因為 C3 比較常用錯工具而沒有可用的答案。"]
    return lines, {"source": source, "first": first["C4_minus_C3"], "after_scorer_fix": fixed["C4_minus_C3"]}


def generate(path: Path, followup: Path = None):
    path = Path(path)
    path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    report = json.loads(path.read_text(encoding="utf-8"))
    later, later_source = None, None
    if followup is not None:
        followup = Path(followup)
        followup = followup.resolve() if followup.is_absolute() else (ROOT / followup).resolve()
        later, later_source = json.loads(followup.read_text(encoding="utf-8")), followup.relative_to(ROOT).as_posix()
    reviewers = sorted((ROOT / "reports/reviewer_eval").glob("*.json"))
    reviewer, reviewer_source = None, None
    for candidate in reversed(reviewers):
        saved = json.loads(candidate.read_text(encoding="utf-8"))
        if all(saved.get("llm", {}).get(k) == report["llm"].get(k) for k in ("provider", "model", "hardware")):
            reviewer, reviewer_source = saved, candidate.relative_to(ROOT).as_posix()
            break
    formal = report["set"] == "agent_formal_60"
    all_right = all(s["task_success_rate"] == 1 for s in report["summary"].values())
    skills, skills_source = (None, None) if formal else skills_on_60(report["llm"]["model"])
    new_lines, new_result = ([], None) if formal else new_questions_section(report["llm"]["model"])
    names = {"C1": "一個 AI", "C2": "一個 AI＋Skills", "C3": "四角色", "C4": "四角色＋Skills（網站使用）"}
    lines = ["# RQ4：Skills 和四個角色能不能讓 AI 更可靠？", "",
             "資料範圍：正式評估。" if formal else "**答案：還不能說。** 只考了開發題" + ("，每種架構都完成全部題目，分不出高下" if all_right else "") + (("；另外用 60 題和 24 題新題目比過有沒有 Skills（見下方）。" if new_lines else "；60 題只比過有沒有 Skills（見下方）。") if skills else "；正式測試沒有做。"), "",
             f"來源：`{path.relative_to(ROOT).as_posix()}`；模型：`{report['llm']['model']}`；測試完成：{report.get('completed', '舊報告未標示')}。", "",
             "| 架構 | 次數 | 任務成功率 | 模型直接成功率 | 工具與參數正確率 | 答案語意通過率 | 模板回退率 | P95（秒） |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    if report.get("combined_from"):
        lines[6:6] = ["由同一固定版本的測試合併，各列原樣保留：" + "、".join(f"`{s}`" for s in report["combined_from"]) + "。",
                      "不同測試的架構不是交錯執行，延遲差異包含伺服器當時的忙碌程度，只作描述。", ""]
    for arch, s in report["summary"].items():
        lines.append(f"| {arch} | {s['runs']} | {s['task_success_rate']} | {s.get('model_success_rate_without_template')} | {s['tool_and_arguments_correct_rate']} | {s.get('answer_semantics_pass_rate')} | {s['fallback_rate']} | {s['latency_s']['total_s']['p95']} |")
    lines += ["", "、".join(f"{arch}＝{names[arch]}" for arch in report["summary"] if arch in names) + "。",
              "「任務成功」包含由程式用固定格式補救的回答；「模型直接成功」不包含。", ""]
    if not set(names).issubset(report["summary"]):
        lines += ["這次只重測部分架構；沒有同版測試的配對不作比較，也不混入舊版成績。", ""]
    lines += ["## 同題比較", "", "| 比較 | 看什麼 | 成功率差異 | 95% 範圍 | 題數 |", "| --- | --- | ---: | ---: | ---: |"]
    for a, b, what in (("C1", "C2", "Skills"), ("C3", "C4", "Skills"), ("C1", "C3", "四角色"), ("C2", "C4", "四角色")):
        p = report.get("paired", {}).get(f"{b}_minus_{a}", {}).get("success")
        if p:
            lines.append(f"| {b} − {a} | {what} | {p['difference']} | {p['ci95'][0]} 到 {p['ci95'][1]} | {p['paired_cases']} |")
    lines += ["", "差異是 0 是因為兩邊都完成全部題目，題目太少也太簡單，**不能證明兩者一樣好**。" if all_right and not formal else ""]
    if skills:
        lines += skills_section(skills, skills_source)
    lines += new_lines
    if later:
        lines += followup_section(later, later_source, report)
    if reviewer:
        lines += ["", "## 審查角色的挑戰題", "",
                  f"來源：`{reviewer_source}`。",
                  f"共 {reviewer['cases']} 題：放行錯誤答案的比例 {reviewer['false_accept_rate']}、擋下正確答案的比例 {reviewer['false_reject_rate']}、服務錯誤 {reviewer['model_error_rate']}。",
                  "錯誤答案是刻意改出來的，不等於平常使用時的誤判率。"]
    lines += ["", "## 限制", "",
              "- 計畫書目標：工具正確率至少 95%、任務成功率至少 90%、P95 在 30 秒內。是否達到以上表為準。",
              f"- 上表的模型和網站現在使用的{'相同' if report['llm']['model'] == MODEL else '不同，還沒有用網站的模型重跑'}。",
              "- 正式測試（60 題 × 四種架構 × 3 次，共 720 次）沒有執行。" if not formal else "- 失敗、回退和逾時都保留在來源報告裡。",
              "- 組員人工評分沒有做，所以沒有驗證中文說明的品質。",
              "- 這 15 題調整過提示詞，不能代表沒看過的題目。" if not formal else "- 正式題不能拿來調整提示詞。", ""]
    out = ROOT / "reports/rq4"
    out.mkdir(parents=True, exist_ok=True)
    (out / "RQ4.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "rq4_evaluation.json").write_text(json.dumps({"generated_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
        "source": path.relative_to(ROOT).as_posix(), "formal": formal, "human_ratings": "not_done",
        "completed": report.get("completed", False), "state": report.get("state", "unknown"),
        "summary": report["summary"], "paired": report.get("paired", {}),
        "followup": {"source": later_source, "completed": later.get("completed", False), "summary": later["summary"],
                     "paired": later.get("paired", {}), "resumed_at": later.get("resumed_at", [])} if later else None,
        "skills_on_60": {"source": skills_source, "paired": skills["paired"]} if skills else None,
        "skills_on_24_new": new_result,
        "reviewer_source": reviewer_source,
        "reviewer": reviewer}, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--followup", type=Path, help="later partial retest on the same question set, reported in its own section")
    parser.add_argument("--combine", type=Path, nargs="+", help="completed same-version runs covering different architectures")
    parser.add_argument("--combined-out", type=Path, help="where to save the combined report (required with --combine)")
    args = parser.parse_args()
    if args.combine:
        if args.run or not args.combined_out:
            parser.error("--combine needs --combined-out and cannot be used with --run")
        args.run = combine(args.combine, args.combined_out)
    path = args.run
    if path is None:
        # newest by the time stamp in the file name
        candidates = sorted((ROOT / "reports/agent_eval").glob("dev-*.json"), key=lambda p: re.findall(r"\d{8}T\d{6}", p.name)[-1:])
        if not candidates:
            raise SystemExit("No measured development report exists")
        path = candidates[-1]
    generate(path, args.followup)
    model_size()


if __name__ == "__main__":
    main()
