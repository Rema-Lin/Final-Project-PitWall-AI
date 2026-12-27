"use strict";
// 全場 Monte Carlo：含交通、圈速誤差、進站時間、隨機安全車／VSC 與對手退賽。機率是「方案 A 比 B 快」，不是勝率。
(function () {
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? "").replace(/[&<>"']/g, x => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[x]));
  const TYRE = { SOFT: "軟胎", MEDIUM: "中性胎", HARD: "硬胎", INTERMEDIATE: "半雨胎", WET: "全雨胎" };
  const SOURCE = { single_car_time_best: "只看我方時最快", baseline_s0: "跑到一半換胎" };
  const KIND = { SC: " Safety Car", VSC: " Virtual Safety Car", RED: "紅旗" };
  const IDLE = "開始計算";
  const fmc = { sequence: 0, shownKey: null, running: false, clock: null };
  const stopsText = stops => (stops || []).map(s => `第 ${s.lap} 圈換${TYRE[s.compound] || s.compound}`).join("、") || "不再進站";
  const pct = v => v == null ? "—" : `${Math.round(v * 100)}%`;
  const mmss = s => { const n = Math.round(Number(s)); return `${Math.floor(n / 60)}:${String(n % 60).padStart(2, "0")}`; };

  function request() {
    const body = { session_id: $("race").value, driver: $("driver").value, as_of_lap: Number($("lap").value) };
    // 沒有指定狀況才隨機抽 Safety Car 和退賽；指定了就只算那個狀況。
    body.random_events = $("scenario").value === "green";
    if (!body.random_events) body.scenario = { kind: $("scenario").value, start_lap: Number($("sc-start").value), end_lap: Number($("sc-end").value) };
    return body;
  }
  const keyOf = body => JSON.stringify(body);

  const PLAIN = "百分比是電腦反覆模擬的結果，不是贏得比賽的機會";
  const verdictOf = data => { const p = pct(data.probability_best_faster_than_second); return data.ranking_status === "clear" ? `排第一的換法很可靠：有 ${p} 的機會比第二個快` : `還不能確定：排第一的換法，有 ${p} 的機會比第二個快`; };
  function render(data) {
    const assumed = data.scenario, events = (assumed ? `<p class="mc-events">假設第 ${esc(assumed.start_lap)}–${esc(assumed.end_lap)} 圈${esc(KIND[assumed.kind] || assumed.kind)}</p>` : "") +
      (data.random_events ? `<p class="mc-events">Safety Car 和退賽會隨機發生，出現 Safety Car 的機會：${pct(data.events?.share_samples_with_event)}</p>` : "");
    const rows = data.candidates.map(c => `<tr${c.rank_by_mean === 1 ? ' class="mc-best"' : ""}><td>${esc(c.rank_by_mean)}</td>` +
      `<td>${esc(stopsText(c.stops))}<small>還要跑 ${mmss(c.p5_race_time_from_cutoff_s)}–${mmss(c.p95_race_time_from_cutoff_s)}</small>${SOURCE[c.source] ? `<small class="mc-source">${esc(SOURCE[c.source])}</small>` : ""}</td>` +
      `<td>${c.rank_by_mean === 1 ? "最快" : `慢 ${Number(c.mean_delta_vs_best_s).toFixed(1)} 秒`}</td><td>${pct(c.probability_fastest_among_candidates)}</td></tr>`).join("");
    $("field-mc-result").innerHTML = `<p class="mc-verdict">${esc(verdictOf(data))}</p>${events}` +
      `<table class="mc-table"><thead><tr><th>排名</th><th>換胎方式</th><th>差多少</th><th>最快的機會</th></tr></thead><tbody>${rows}</tbody></table><p class="caption">${PLAIN}</p>`;
  }

  async function run() {
    const body = request();
    const sequence = ++fmc.sequence;
    const key = keyOf(body);
    fmc.running = true;
    $("field-mc-run").disabled = true;
    $("field-mc-run").textContent = "計算中…";
    const clock = fmc.clock = window.pitwallRecords?.clock("field-mc-run", "計算中…");
    $("field-mc-result").innerHTML = '<p class="empty">計算中，請稍等…</p>';
    fmc.shownKey = null;
    try {
      const response = await fetch("/api/field/montecarlo", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const raw = await response.json(), result = window.pitwallUI?.english?.(raw) ?? raw;
      if (sequence !== fmc.sequence || key !== keyOf(request())) return;  // 已切換比賽或時間：舊結果不顯示
      if (!result.ok) { $("field-mc-result").innerHTML = `<p class="mc-error">${esc(window.pitwallPlain?.error(result.error?.message || result.detail, `系統計算時出錯（代碼 ${result.error?.code || response.status}），請換一圈試試。`) ?? "計算失敗，請再試一次")}</p>`; return; }
      const seconds = clock?.stop();
      render(result.data);
      window.pitwallRecords?.add({ view: "field", kind: "全場比賽", title: window.pitwallRecords.where(true), result: verdictOf(result.data), data: result.data, seconds });
      window.pitwallUI?.toast("計算完成");
      fmc.shownKey = key;
    } catch (error) {
      if (sequence === fmc.sequence) $("field-mc-result").innerHTML = '<p class="mc-error">連線失敗，請再試一次</p>';
    } finally {
      clock?.stop();
      if (sequence === fmc.sequence) { fmc.running = false; refresh(); }
    }
  }

  function refresh() {
    $("field-mc-run").disabled = !$("race").value || !$("driver").value;
    $("field-mc-run").textContent = IDLE;
  }

  function invalidate() {
    fmc.sequence++;
    fmc.running = false;
    fmc.clock?.stop();
    if ($("field-mc-result").innerHTML) $("field-mc-result").innerHTML = '<p class="empty">選項已改，請重新計算</p>';
    fmc.shownKey = null;
    refresh();
  }

  document.addEventListener("DOMContentLoaded", () => {
    if (!$("field-mc-run")) return;
    $("field-mc-run").addEventListener("click", run);
    ["race", "driver", "lap", "lap-number", "scenario", "sc-start", "sc-end"].forEach(id => {
      $(id)?.addEventListener("change", invalidate);
      if (id === "lap") $(id)?.addEventListener("input", invalidate);
    });
    // app.js also sets the selectors in code without change events: compare the request instead.
    setInterval(() => {
      if (fmc.shownKey && fmc.shownKey !== keyOf(request())) invalidate();
      else if (!fmc.running) refresh();  // selectors are filled asynchronously after the page loads
    }, 700);
    refresh();
  });
  window.pitwallRecords?.on("field", data => {
    render(data);
    fmc.shownKey = keyOf(request());
    window.pitwallUI?.show("trust");
    document.querySelector("[data-pane=field-mc]").click();
  });
  window.pitwallFieldMonteCarlo = { run, render, request };
})();
