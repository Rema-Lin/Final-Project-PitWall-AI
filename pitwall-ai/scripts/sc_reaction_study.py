"""Do cars pit when a safety car comes out? Calibrate the field Monte Carlo's reaction rule.

For every real SC/VSC event of 2022-2025 (the same event definition as `ml.incidents`), every
car is rebuilt at the end of the lap before the event from the laps completed so far (its
model-best plan, no later data). Each candidate reaction rule then says which cars stop during
the neutralisation, and that is compared with what the cars really did.

Rules compared (fixed before looking at any result):
* move_only            - the previous behaviour: only bring the next planned stop forward;
* extra_stop_gain_X    - also allow one extra stop for a fresh set when the car's own model time
                         is at least X seconds faster than its plan (X in 0, 2, ... 20);
* replan_gain_X        - or stop on the event's first lap and re-plan the rest of the race (any
                         compound, at most one later stop) when that is at least X seconds faster.
                         This family was added after the first run showed that an extra stop alone
                         barely changes anything; the first run's printout included 2025, but the
                         choice below still uses 2022-2024 agreement only.

The rule with the highest per-car agreement on 2022-2024 events is written to
`configs/sc_reaction.json`; ties keep the more conservative rule. 2025 events are scored once
afterwards and never choose. The pace model was fitted on 2022-2024, so the development score is
in-sample for lap times (not for pit decisions, which the model never saw); 2025 is clean.

    python -m scripts.sc_reaction_study
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml.incidents import FIT_SEASONS, TEST_SEASON, race_record
from data_pipeline.classification import distance_reference
from data_pipeline.strategy_scope import event_rule
from simulator.field import Context, FieldSimulator
from simulator.field_montecarlo import FieldMonteCarlo

ROOT = Path(__file__).resolve().parents[1]
MARGINS = (20.0, 15.0, 10.0, 8.0, 6.0, 4.0, 2.0, 0.0)  # most conservative first
RULES = {"move_only": {"mode": "move_only", "min_gain_s": 0.0},
         **{f"extra_stop_gain_{m:g}": {"mode": "extra_stop", "min_gain_s": m} for m in MARGINS},
         **{f"replan_gain_{m:g}": {"mode": "replan", "min_gain_s": m} for m in MARGINS}}
BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED = 2000, 20261116


def lap_context(field: FieldSimulator, session_id: str, cutoff: int, model: str = "xgboost"):
    """Every car at the end of its own lap `cutoff`, with its model-best plan from there.

    The live field context synchronises all cars on the leader's clock and refuses fields with
    lapped cars, which removed most late-race events (the ones where an extra stop matters). The
    reaction rule only reads a car's own pace tables, so each car is taken at its own completed
    lap instead. Only laps <= cutoff are read; the flag after the cutoff is assumed green.
    """
    meta = field._meta(session_id)
    total = int(distance_reference(session_id)["decision_total_laps"] or meta["total_laps"])
    frame = field.store.laps(session_id)
    cars, _ = field._cars(session_id, frame.loc[frame["lap"] <= cutoff], cutoff, None, model=model)
    state_like = {"race": meta["race"], "season": meta["season"], "session_id": session_id}
    usage = field.engine.tyre_usage_limits(state_like)
    official = usage["official_max_total_age_laps"]
    ctx = Context(session_id=session_id, season=int(meta["season"]), race=meta["race"], cutoff=cutoff, total=total, cars=cars,
                  flags={}, tables=field._tables(cars, cutoff, total, {}, model, lambda lap: 1.0),
                  sc=field.engine.rules["sc_assumptions"], pit_loss=field.engine._pit_loss(state_like),
                  limits={c: min(n, official) if official else n for c, n in usage["model_max_total_age_laps"].items()},
                  official_limit=official, minimum_sets=event_rule(state_like).get("minimum_sets", 1))
    ctx.policy_plans = {}
    for driver in cars:
        candidates = field._enumerate(ctx, driver, strict=True) or field._enumerate(ctx, driver, strict=False)
        if candidates:
            ctx.policy_plans[driver] = min(candidates)[1]
    return ctx


def collect(field: FieldSimulator, mc: FieldMonteCarlo, seasons) -> tuple[list[dict], list[dict]]:
    """One row per (event, running car): what it did and what each rule predicts."""
    rows, skipped = [], []
    for meta in field.store.list_races():
        if int(meta["season"]) not in seasons:
            continue
        sid = meta["session_id"]
        record = race_record(field, meta)
        if not record["events"]:
            continue
        frame = field.store.laps(sid)
        for event in record["events"]:
            start, cutoff = event["start_lap"], event["start_lap"] - 1
            window = range(start, start + event["laps"])
            try:
                ctx = lap_context(field, sid, cutoff)
            except ValueError as exc:
                skipped.append({"session_id": sid, "start_lap": start, "kind": event["kind"], "reason": str(exc).split(":", 1)[0]})
                continue
            during = frame.loc[frame["lap"].isin(window)]
            running = set(during.loc[during["lap"] == start, "driver"].astype(str))
            pitted = set(during.loc[during["pit_in"].astype(bool), "driver"].astype(str))
            for driver, plan in ctx.policy_plans.items():
                if driver not in running:
                    continue  # stopped on track before the event's first lap (often its cause)
                row = {"session_id": sid, "season": int(meta["season"]), "event": f"{sid}:{start}", "kind": event["kind"],
                       "driver": driver, "actual_pit": driver in pitted, "planned_stops": len(plan)}
                for name, rule in RULES.items():
                    reacted = mc._react(ctx, driver, plan, [{"kind": event["kind"], "start_lap": start}], reaction=rule)
                    row[name] = any(lap in window for lap, _ in reacted)
                    row[name + ":extra"] = len(reacted) > len(plan)
                rows.append(row)
    return rows, skipped


def score(rows: list[dict], name: str) -> dict:
    if not rows:
        return {"cars": 0}
    actual = np.array([r["actual_pit"] for r in rows])
    predicted = np.array([r[name] for r in rows])
    hit = int((actual & predicted).sum())
    return {"cars": len(rows), "events": len({r["event"] for r in rows}),
            "actual_pit_share": round(float(actual.mean()), 4), "predicted_pit_share": round(float(predicted.mean()), 4),
            "agreement": round(float((actual == predicted).mean()), 4),
            "precision": round(hit / int(predicted.sum()), 4) if predicted.any() else None,
            "recall": round(hit / int(actual.sum()), 4) if actual.any() else None,
            "predicted_extra_stop_share": round(float(np.mean([r[name + ":extra"] for r in rows])), 4)}


def table(rows: list[dict]) -> dict:
    out = {}
    for name in RULES:
        out[name] = {"all": score(rows, name), **{kind: score([r for r in rows if r["kind"] == kind], name) for kind in ("SC", "VSC")}}
    return out


def event_bootstrap(rows: list[dict], name: str) -> dict:
    """Resample whole events: how often does `name` agree with reality more than move_only?"""
    events = sorted({r["event"] for r in rows})
    gain = np.array([sum((r[name] == r["actual_pit"]) - (r["move_only"] == r["actual_pit"]) for r in rows if r["event"] == e) for e in events])
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(events), size=(BOOTSTRAP_RESAMPLES, len(events)))
    totals = gain[draws].sum(axis=1)
    return {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "events": len(events),
            "share_resamples_better_than_move_only": round(float(np.mean(totals > 0)), 4),
            "cars_gained_p5_p95": [int(np.percentile(totals, 5)), int(np.percentile(totals, 95))]}


def run(root: Path = ROOT) -> dict:
    started = time.perf_counter()
    field = FieldSimulator()
    mc = FieldMonteCarlo(field, root)
    rows, skipped = collect(field, mc, (*FIT_SEASONS, TEST_SEASON))
    development = [r for r in rows if r["season"] in FIT_SEASONS]
    held_out = [r for r in rows if r["season"] == TEST_SEASON]
    dev_table, test_table = table(development), table(held_out)
    best = max(r["all"]["agreement"] for r in dev_table.values())
    chosen = next(name for name in RULES if dev_table[name]["all"]["agreement"] == best)  # ties: most conservative
    config = {**RULES[chosen], "rule": chosen, "selected_on_seasons": list(FIT_SEASONS),
              "source": "scripts.sc_reaction_study: highest per-car agreement with real pit stops during 2022-2024 SC/VSC events",
              "created_at_utc": datetime.now(timezone.utc).isoformat()}
    (root / "configs" / "sc_reaction.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stops_before = {}
    for label, subset in (("development_2022_2024", development), ("held_out_2025", held_out)):
        done = [r for r in subset if r["planned_stops"] == 0]
        stops_before[label] = {"cars_with_no_planned_stop_left": len(done),
                               "of_which_really_pitted": int(sum(r["actual_pit"] for r in done)),
                               "share": round(float(np.mean([r["actual_pit"] for r in done])), 4) if done else None}
    report = {"chosen_rule": chosen, "config": config, "rules": RULES,
              "selection_metric": "share of running cars whose 'stops during the neutralisation: yes/no' matches the real race",
              "development_2022_2024": dev_table, "held_out_2025": test_table,
              "bootstrap_chosen_vs_move_only_development": event_bootstrap(development, chosen) if chosen != "move_only" else None,
              "cars_without_a_planned_stop": stops_before,
              "skipped_events": skipped,
              "definitions": {"event": "ml.incidents event: maximal SC/VSC run starting on a lap whose previous lap was green and dry, lap >= 2",
                              "actual_pit": "the car entered the pits on any lap of the event",
                              "predicted_pit": "after the rule reacts to the event's first lap, the car's plan has a stop on a lap of the event",
                              "field": "every car at the end of its own lap before the event with its model-best plan; no later data, green flag assumed ahead",
                              "running_car": "has a timed row on the event's first lap"},
              "caveats": ["Pit decisions also depend on track position, tyre sets left and what rivals do; the rule only compares the car's own model time.",
                          "The pace model was fitted on 2022-2024 laps, so development agreement is in-sample for lap times; 2025 is the clean check.",
                          "A real stop during an event may have been the planned stop anyway; the study scores the yes/no outcome, not the reason.",
                          "The re-plan family was added after a first run of move_only and extra_stop (whose printout included 2025); selection uses 2022-2024 agreement only.",
                          "Every rule predicts far fewer stops than really happen; the chosen rule is the least wrong of these, not a validated model of team behaviour."],
              "elapsed_s": round(time.perf_counter() - started, 1)}
    out = root / "reports" / "sc_reaction"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sc_reaction.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "SC_REACTION.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"chosen_rule": chosen, "development": {k: v["all"] for k, v in dev_table.items()},
                      "held_out_2025": {k: v["all"] for k, v in test_table.items()},
                      "skipped": len(skipped), "elapsed_s": report["elapsed_s"]}, ensure_ascii=False, indent=1), flush=True)
    return report


def _label(name: str) -> str:
    if name == "move_only":
        return "只提早下一次進站（原本做法）"
    margin = name.rsplit("_", 1)[1]
    return f"可多停一次，至少快 {margin} 秒" if name.startswith("extra_stop") else f"進站並重新規劃，至少快 {margin} 秒"


def markdown(report: dict) -> str:
    dev, test, chosen = report["development_2022_2024"], report["held_out_2025"], report["chosen_rule"]
    lines = [
        "# 安全車／VSC 出現時，車子會不會進站？",
        "",
        "由 `python -m scripts.sc_reaction_study` 產生；全場 Monte Carlo 的安全車反應規則（`configs/sc_reaction.json`）由這份結果決定。",
        "",
        "## 做法",
        "",
        "- 事件：2022–2025 每一次真實 SC／VSC（定義同 `ml.incidents`：前一圈是綠旗乾地、第 2 圈以後開始）。",
        "- 每次事件都回到「事件前一圈」，用每台車到那一圈為止的資料重建它模型最快的辦法（不讀之後的資料），再套用各種反應規則。",
        "- 比較：規則說這台車「會在安全車期間進站」與否，和真實比賽是否一致（事件第一圈還在跑的車才算）。",
        "- 規則只用 2022–2024 的事件挑選；一致率相同時選比較保守的。2025 是選定後才算的核對。",
        "- 三類規則：只提早下一次進站；另外允許多停一次；或在那一圈進站並重新安排之後的進站（可換配方、之後最多再停一次）。"
        "第三類是第一輪結果顯示「多停一次」幾乎沒有差別後才加入的，當時的輸出也印了 2025；挑選仍只看 2022–2024。",
        "",
        f"## 2022–2024（用來挑選；{dev['move_only']['all']['events']} 次事件、{dev['move_only']['all']['cars']} 台次）",
        "",
        f"真實比賽裡有 {dev['move_only']['all']['actual_pit_share']:.0%} 的車在安全車期間進站。",
        "",
        "| 規則 | 與真實一致 | 預測進站比例 | 預測進站中真的進站 | 真的進站中被預測到 | 預測為多停一次 | 只看 SC | 只看 VSC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def row(name, block):
        a = block["all"]
        fmt = lambda v: "—" if v is None else f"{v:.0%}"
        mark = "（採用）" if name == chosen else ""
        return (f"| {_label(name)}{mark} | {a['agreement']:.1%} | {a['predicted_pit_share']:.0%} | {fmt(a['precision'])} | {fmt(a['recall'])} | "
                f"{a['predicted_extra_stop_share']:.0%} | {block['SC'].get('agreement', 0):.1%} | {block['VSC'].get('agreement', 0):.1%} |")

    lines += [row(name, block) for name, block in dev.items()]
    boot = report["bootstrap_chosen_vs_move_only_development"]
    if boot:
        lines += ["", f"把 {boot['events']} 次事件整次重抽 {boot['resamples']:,} 次，採用的規則比原本做法一致的台次較多的比例是 "
                      f"{boot['share_resamples_better_than_move_only']:.0%}（多對的台次 P5–P95：{boot['cars_gained_p5_p95'][0]}～{boot['cars_gained_p5_p95'][1]}）。"]
    else:
        lines += ["", "沒有任何「可多停一次」的門檻比原本做法更接近真實，所以維持原本做法。"]
    lines += [
        "",
        f"## 2025 核對（沒有參與挑選；{test['move_only']['all']['events']} 次事件、{test['move_only']['all']['cars']} 台次）",
        "",
        f"真實比賽裡有 {test['move_only']['all']['actual_pit_share']:.0%} 的車在安全車期間進站。",
        "",
        "| 規則 | 與真實一致 | 預測進站比例 | 預測進站中真的進站 | 真的進站中被預測到 | 預測為多停一次 | 只看 SC | 只看 VSC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines += [row(name, block) for name, block in test.items()]
    best_test = max(test, key=lambda name: test[name]["all"]["agreement"])
    lines += ["", ("採用的規則在 2025 也是一致率最高的。" if test[best_test]["all"]["agreement"] == test[chosen]["all"]["agreement"] else
                   f"在 2025 上一致率最高的是「{_label(best_test)}」（{test[best_test]['all']['agreement']:.1%}），"
                   f"採用的規則是 {test[chosen]['all']['agreement']:.1%}；規則已事先選定，不因 2025 改選。")]
    lines += ["", "## 已經沒有預定進站的車", ""]
    for label, title in (("development_2022_2024", "2022–2024"), ("held_out_2025", "2025")):
        block = report["cars_without_a_planned_stop"][label]
        if block["cars_with_no_planned_stop_left"]:
            lines.append(f"- {title}：{block['cars_with_no_planned_stop_left']} 台次照模型已不需再進站，其中 {block['of_which_really_pitted']} 台次"
                         f"（{block['share']:.0%}）真的在安全車期間進站；原本做法對這些車一律預測「不進站」。")
    lines += ["", "## 沒有算進來的事件", ""]
    if report["skipped_events"]:
        reasons = {}
        for item in report["skipped_events"]:
            reasons[item["reason"]] = reasons.get(item["reason"], 0) + 1
        lines.append(f"{len(report['skipped_events'])} 次事件無法在事件前一圈重建全場（"
                     + "、".join(f"{k} {v} 次" for k, v in sorted(reasons.items())) + "），沒有納入；清單在 `sc_reaction.json`。")
    else:
        lines.append("沒有。")
    lines += [
        "",
        "## 限制",
        "",
        "- 每一條規則預測的進站數都遠少於真實；採用的規則只是這幾條裡最接近的，不代表已經能重現車隊的決定。",
        "- 規則只比較這台車自己的模型時間；真實車隊還會看賽道位置、剩下的輪胎組、對手怎麼做。",
        "- 圈速模型用 2022–2024 訓練，所以 2022–2024 的一致率對圈速而言是樣本內；模型沒看過進站決定。2025 才是乾淨的核對。",
        "- 只比對「安全車期間有沒有進站」，不區分那是原本就預定的進站還是多停的一次。",
        "- 決策圈之後每台車最多進站三次；進站損失在 SC／VSC 下的倍率（0.6／0.7）仍是規則設定。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    run()
