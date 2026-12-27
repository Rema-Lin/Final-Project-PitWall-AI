"""Blind choice sheet: for each frozen "why" question, the program's answer and the AI's rewording, unlabelled.

    python -m scripts.assistant_preference      # writes reports/assistant/preference.html

Open the page, pick the better answer for each question, then press 看結果. Which side is the AI is shuffled
per question and only shown at the end. The AI text stays 「試用」 until it wins at least 60% of the choices.
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
import random

from data_pipeline.names import race_name

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "assistant" / "eval_frozen.json"
NEEDED = 0.60

PAGE = """<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>哪一段回答比較好？</title>
<style>
:root{color-scheme:light dark;--bg:#f6f7f9;--card:#fff;--line:#d5dae2;--text:#1a2130;--muted:#5b6678;--pick:#2459d8;--soft:#e9effc}
@media(prefers-color-scheme:dark){:root{--bg:#0f141d;--card:#171e2a;--line:#2d3748;--text:#e8edf6;--muted:#9aa6b8;--pick:#7ea6ff;--soft:#1c2a47}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.75 "Microsoft JhengHei",system-ui,sans-serif}
main{max-width:980px;margin:auto;padding:28px 18px 120px}h1{font-size:26px;margin:0 0 4px}p{margin:0}.muted{color:var(--muted);font-size:14px}
section{margin-top:26px}h2{font-size:18px;margin:0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:10px 0}
@media(max-width:700px){.pair{grid-template-columns:1fr}}
label.text{display:block;padding:14px 16px;border:2px solid var(--line);border-radius:10px;background:var(--card);cursor:pointer}
label.text:has(input:checked){border-color:var(--pick);background:var(--soft)}label.text:has(input:focus-visible){outline:3px solid var(--pick)}
label.text b{display:block;font-size:14px;color:var(--muted)}input{accent-color:var(--pick)}.same{font-size:14px}
footer{position:fixed;inset:auto 0 0;padding:12px 18px;background:var(--card);border-top:1px solid var(--line);display:flex;gap:16px;align-items:center;justify-content:center;flex-wrap:wrap}
button{font:inherit;padding:8px 22px;border:0;border-radius:8px;background:var(--pick);color:#fff;cursor:pointer}@media(prefers-color-scheme:dark){button{color:#0f141d}}button:disabled{opacity:.4;cursor:default}
.who{font-size:13px;color:var(--pick)}
</style></head><body><main>
<h1>哪一段回答比較好？</h1><p class="muted">__COUNT__ 題，每題點選比較清楚、比較有回答到問題的那一段。全部選完才會告訴你哪一段是 AI 寫的。</p>
__ROWS__
</main><footer><span id="left" class="muted"></span><button id="show" disabled>看結果</button><strong id="result" aria-live="polite"></strong></footer>
<script>
const key = JSON.parse(atob("__KEY__")), total = __COUNT__, saved = "pitwall-preference-__STAMP__";
const chosen = () => Object.fromEntries([...document.querySelectorAll("input:checked")].map(x => [x.name, x.value]));
try { Object.entries(JSON.parse(localStorage.getItem(saved) || "{}")).forEach(([n, v]) => { const x = document.querySelector(`input[name="${n}"][value="${v}"]`); if (x) x.checked = true; }); } catch (e) {}
function refresh() { const n = Object.keys(chosen()).length; document.getElementById("left").textContent = n < total ? `已選 ${n} / ${total}` : "都選好了"; document.getElementById("show").disabled = n < total; try { localStorage.setItem(saved, JSON.stringify(chosen())); } catch (e) {} }
document.addEventListener("change", refresh); refresh();
document.getElementById("show").addEventListener("click", () => {
  const picks = Object.entries(chosen()), ai = picks.filter(([n, v]) => v === key[n]).length, same = picks.filter(([, v]) => v === "same").length, share = Math.round(ai / total * 100);
  document.getElementById("result").textContent = `選 AI ${ai} 題、程式 ${total - ai - same} 題、差不多 ${same} 題：AI ${share}%，${ai / total >= __NEEDED__ ? "達到" : "沒有達到"} __PERCENT__%`;
  picks.forEach(([n]) => document.querySelectorAll(`input[name="${n}"]`).forEach(x => { const w = x.parentElement.querySelector(".who"); if (w) w.textContent = x.value === key[n] ? "AI 寫的" : "程式寫的"; }));
});
</script></body></html>
"""


def build(source: Path = SOURCE) -> dict:
    data = json.loads(source.read_text(encoding="utf-8"))
    pairs = [(r, r["assistant"]["answer"]["summary_zh"], "".join(s["text"] for s in r["assistant"]["answer"]["commentary"])) for r in data["records"]
             if r["kind"] == "explain" and r["assistant"]["answer"].get("commentary")]
    shuffle, key, rows = random.Random(data["recorded_at_utc"]), {}, []
    for number, (record, program, ai) in enumerate(pairs, 1):
        name, ai_first = f"q{number}", shuffle.random() < .5
        key[name] = "A" if ai_first else "B"
        s = record["screen"]
        sides = "".join(f'<label class="text"><b><input type="radio" name="{name}" value="{side}"> {side} <span class="who"></span></b>{html.escape(text)}</label>'
                        for side, text in zip("AB", (ai, program) if ai_first else (program, ai)))
        rows.append(f'<section><h2>{number}. {html.escape(record["question"])}</h2><p class="muted">{html.escape(race_name(s["session_id"]))}・{html.escape(s["driver"])}・已跑完第 {s["as_of_lap"]} 圈</p>'
                    f'<div class="pair">{sides}</div><label class="same"><input type="radio" name="{name}" value="same"> 差不多</label></section>')
    page = PAGE
    for mark, value in (("__ROWS__", "\n".join(rows)), ("__KEY__", base64.b64encode(json.dumps(key).encode()).decode()), ("__COUNT__", str(len(pairs))), ("__NEEDED__", str(NEEDED)),
                        ("__PERCENT__", f"{NEEDED * 100:.0f}"), ("__STAMP__", data["recorded_at_utc"][:19])):
        page = page.replace(mark, value)
    target = source.with_name("preference.html")
    target.write_text(page, encoding="utf-8")
    return {"questions": len(pairs), "page": str(target)}


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False))
