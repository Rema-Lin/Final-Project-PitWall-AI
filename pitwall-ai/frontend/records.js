"use strict";
// 登入的人、測試紀錄和按鈕上的計時。
// 紀錄存在伺服器的資料庫：誰、幾點、測了什麼。每個帳號的測試都會記，只有管理員看得到（伺服器也會擋）。點一筆，畫面會變回當時的樣子（用存下來的結果，不重算）。
(function () {
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? "").replace(/[&<>"']/g, x => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[x]));
  const toast = (message, error) => window.pitwallUI?.toast(message, error);
  const restorers = {};  // 每種測試自己知道怎麼把結果放回畫面

  // 登入過期時，任何一個要求被拒絕都回到登入頁；別人正在測試時跳出提示。
  async function call(path, body) {
    const response = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined);
    if (!response.ok) throw Object.assign(Error((await response.json().catch(() => ({}))).detail), { status: response.status });
    return response.json();
  }
  const realFetch = window.fetch?.bind(window);
  if (realFetch) window.fetch = async (...request) => {
    const response = await realFetch(...request);
    if (response.status === 401) location.replace("/login");
    if (response.status === 409) response.clone().json().then(busy => toast(busy.detail || busy.error?.message, true));  // 別人正在測試
    return response;
  };

  // 計算中的按鈕顯示「計算中… 3 秒」。stop() 停止並回傳總秒數，重複呼叫不會變。
  function clock(id, label) {
    const started = performance.now(), passed = () => (performance.now() - started) / 1000;
    const draw = () => { $(id).textContent = `${label} ${Math.floor(passed())} 秒`; };
    let total = null;
    const timer = setInterval(draw, 200);
    draw();
    return { stop() { if (total === null) { clearInterval(timer); total = passed(); } return total; } };
  }

  // 畫面上選的比賽、車手、圈數；withScenario：連同假設的賽道狀況。
  function where(withScenario = false) {
    const race = $("race").selectedOptions?.[0]?.textContent || $("race").value, kind = $("scenario").value;
    return [race, $("driver").value, `第 ${$("lap").value} 圈`, withScenario && kind !== "green" && `假設第 ${$("sc-start").value}–${$("sc-end").value} 圈${$("scenario").selectedOptions?.[0]?.textContent || kind}`].filter(Boolean).join("・");
  }
  const screen = () => ({ race: $("race").value, driver: $("driver").value, lap: Number($("lap").value), scenario: $("scenario").value, sc_start: Number($("sc-start").value), sc_end: Number($("sc-end").value) });

  // view：哪一種測試；data：還原畫面要用的結果。誰、幾點由伺服器填。
  async function add({ view, kind, title, result, seconds, data }) {
    try { await call("/api/records", { kind, title, result: String(result ?? ""), seconds: seconds ?? null, snapshot: { view, screen: screen(), data } }); }
    catch (e) { toast("這筆沒有存到測試紀錄", true); }
  }

  const time = at => new Date(at).toLocaleString("zh-TW", { year: "numeric", month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
  async function open() {
    $("records-list").innerHTML = '<p class="empty">讀取中…</p>';
    $("records").showModal();
    try {
      const { records, keep } = await call("/api/records");
      $("records-title").textContent = `測試紀錄（最近 ${keep} 筆）`;
      $("records-list").innerHTML = records.map(r => `<button type="button" class="record" data-id="${Number(r.id)}"><span class="tag">${esc(r.kind)}</span><strong>${esc(r.title)}</strong>`
        + `<small><b>${esc(r.user)}</b>・${esc(time(r.created_at))}${Number.isFinite(r.seconds) ? `・用了 ${r.seconds.toFixed(1)} 秒` : ""}</small><span class="record-result">${esc(r.result)}</span></button>`).join("")
        || '<p class="empty">還沒有紀錄。按「對答案」、「開始計算」或問 AI 助理後，結果會記在這裡。</p>';
    } catch (e) { $("records-list").innerHTML = '<p class="empty">讀不到紀錄，請再試一次</p>'; }
  }

  let restoring = false;
  async function restore(id) {
    if (restoring) return;
    restoring = true;
    $("records-list").inert = true; $("records-title").textContent = "還原中…";
    try {
      const record = await call(`/api/records/${id}`), { view, screen: saved, data } = record.snapshot;
      if (!restorers[view] || !await window.pitwallApp.openScreen(saved)) throw Error();
      restorers[view](data);
      toast(`已還原：${record.user}・${time(record.created_at)}`);
    } catch (e) { toast(e.status === 404 ? "這筆紀錄已經刪除" : "這筆沒辦法還原", true); }
    finally { restoring = false; $("records-list").inert = false; $("records").close(); }
  }

  $("records-open").addEventListener("click", open);
  $("records-close").addEventListener("click", () => $("records").close());
  $("records-list").addEventListener("click", event => { const id = event.target.closest("[data-id]")?.dataset.id; if (id) return restore(id); });
  $("records").addEventListener("click", event => { if (event.target === $("records")) $("records").close(); });  // 點旁邊也能關
  $("logout").addEventListener("click", async () => { try { await call("/api/logout", {}); } catch (e) { /* 一樣回登入頁 */ } location.replace("/login"); });
  call("/api/me").then(me => { $("account").textContent = me.user; $("records-open").hidden = $("settings-open").hidden = !me.can_see_records; }).catch(() => {});

  window.pitwallRecords = { call, clock, where, add, on: (view, show) => { restorers[view] = show; } };
})();
