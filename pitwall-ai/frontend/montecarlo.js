"use strict";
// Monte Carlo 不確定性：單車前幾名方案的剩餘時間範圍與「方案 A 比 B 快」的模擬機率（不是勝率）。
(function () {
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? "").replace(/[&<>"']/g, x => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[x]));
  const TYRE = { SOFT: "軟胎", MEDIUM: "中性胎", HARD: "硬胎", INTERMEDIATE: "半雨胎", WET: "全雨胎" };
  const mc = { sequence: 0, clock: null };
  const stopsText = stops => (stops || []).map(s => `第 ${s.lap} 圈換${TYRE[s.compound] || s.compound}`).join("、") || "不再進站";
  const pct = v => v == null ? "—" : `${Math.round(v * 100)}%`;
  const mmss = s => { const n = Math.round(Number(s)); return `${Math.floor(n / 60)}:${String(n % 60).padStart(2, "0")}`; };

  function request() {
    const body = { session_id: $("race").value, driver: $("driver").value, as_of_lap: Number($("lap").value) };
    if ($("scenario").value !== "green") body.scenario = { kind: $("scenario").value, start_lap: Number($("sc-start").value), end_lap: Number($("sc-end").value) };
    return body;
  }
  const keyOf = body => JSON.stringify(body);

  const PLAIN = "百分比是電腦反覆模擬的結果，不是贏得比賽的機會";
  const verdictOf = data => { const p = pct(data.probability_best_faster_than_second); return data.ranking_status === "clear" ? `排第一的換法很可靠：有 ${p} 的機會比第二個快` : `還不能確定：排第一的換法，有 ${p} 的機會比第二個快`; };
  function render(data) {
    const rows = data.candidates.map(c => `<tr${c.rank_by_mean === 1 ? ' class="mc-best"' : ""}><td>${esc(c.rank_by_mean)}</td><td>${esc(stopsText(c.stops))}<small>還要跑 ${mmss(c.p5_remaining_time_s)}–${mmss(c.p95_remaining_time_s)}</small></td>` +
      `<td>${c.rank_by_mean === 1 ? "最快" : `慢 ${Number(c.mean_delta_vs_best_s).toFixed(1)} 秒`}</td><td>${pct(c.probability_fastest_among_candidates)}</td></tr>`).join("");
    $("mc-result").innerHTML = `<p class="mc-verdict">${esc(verdictOf(data))}</p>` +
      `<table class="mc-table"><thead><tr><th>排名</th><th>換胎方式</th><th>差多少</th><th>最快的機會</th></tr></thead><tbody>${rows}</tbody></table><p class="caption">${PLAIN}</p>`;
  }

  async function run() {
    const body = request();
    const sequence = ++mc.sequence;
    const key = keyOf(body);
    $("mc-run").disabled = true;
    $("mc-run").textContent = "計算中…";
    const clock = mc.clock = window.pitwallRecords?.clock("mc-run", "計算中…");
    $("mc-result").innerHTML = '<p class="empty">計算中，請稍等…</p>';
    try {
      const response = await fetch("/api/montecarlo", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const raw = await response.json(), result = window.pitwallUI?.english?.(raw) ?? raw;
      if (sequence !== mc.sequence || key !== keyOf(request())) return;  // 已切換比賽或時間：舊結果不顯示
      if (!result.ok) { $("mc-result").innerHTML = `<p class="mc-error">${esc(window.pitwallPlain?.error(result.error?.message || result.detail, `系統計算時出錯（代碼 ${result.error?.code || response.status}），請換一圈試試。`) ?? "計算失敗，請再試一次")}</p>`; return; }
      const seconds = clock?.stop();
      render(result.data);
      window.pitwallRecords?.add({ view: "single", kind: "只看我方", title: window.pitwallRecords.where(true), result: verdictOf(result.data), data: result.data, seconds });
      window.pitwallUI?.toast("計算完成");
    } catch (error) {
      if (sequence === mc.sequence) $("mc-result").innerHTML = '<p class="mc-error">連線失敗，請再試一次</p>';
    } finally {
      clock?.stop();
      if (sequence === mc.sequence) { $("mc-run").disabled = false; $("mc-run").textContent = "開始計算"; }
    }
  }

  function invalidate() {
    mc.sequence++;
    mc.clock?.stop();
    if ($("mc-result").innerHTML) $("mc-result").innerHTML = '<p class="empty">選項已改，請重新計算</p>';
    $("mc-run").disabled = false;
    $("mc-run").textContent = "開始計算";
  }

  document.addEventListener("DOMContentLoaded", () => {
    if (!$("mc-run")) return;
    $("mc-run").addEventListener("click", run);
    ["race", "driver", "lap", "lap-number", "scenario", "sc-start", "sc-end"].forEach(id => $(id)?.addEventListener("change", invalidate));
    $("mc-run").disabled = false;
  });
  window.pitwallRecords?.on("single", data => {
    render(data);
    window.pitwallUI?.show("trust");
    document.querySelector("[data-pane=single-mc]").click();
  });
  window.pitwallMonteCarlo = { run, render, request };
})();
