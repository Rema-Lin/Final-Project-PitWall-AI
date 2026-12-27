"use strict";
// 單一視窗：上方切換頁面、右側分頁切換功能，以及短提示。
(function () {
  let timer = null;

  function toast(message, error = false) {
    const box = document.getElementById("notice");
    clearTimeout(timer);
    box.textContent = `${error ? "⚠" : "✓"} ${message}`;
    box.classList.toggle("error", error);
    box.hidden = false;
    timer = setTimeout(() => { box.hidden = true; }, error ? 5000 : 1600);
  }

  // 畫面一律寫 Safety Car；引擎和 AI 助理內部仍用中文名稱，所以只在顯示前、送出前轉換。
  // 同時換成白話（plain.js）。
  function english(value) {
    if (typeof value === "string") value = window.pitwallPlain?.plain(value) ?? value;
    if (typeof value === "string") return !value.includes("安全車") ? value : value.replace(/虛擬安全車/g, "Virtual Safety Car").replace(/安全車/g, "Safety Car")
      .replace(/([\p{Script=Han}\d])(?=(?:Virtual )?Safety Car)/gu, "$1 ").replace(/(Safety Car)(?=[\p{Script=Han}\d])/gu, "$1 ");
    if (value && typeof value === "object") for (const key of Object.keys(value)) {
      const item = value[key];
      if (typeof item === "string" || item && typeof item === "object") value[key] = english(item);
    }
    return value;
  }
  const chinese = question => question.replace(/\s*virtual\s*safety\s*cars?\s*/gi, "虛擬安全車").replace(/\s*safety\s*cars?\s*/gi, "安全車");

  const all = selector => document.querySelectorAll(selector);
  // name：data（數據頁）或右側分頁 plan／driver／trust／ask。選「AI 助理」時，中間換成 AI 場景。
  function show(name) {
    const data = name === "data", panel = data ? null : name === "main" ? "" : name;
    const place = (el, active) => { el.classList.toggle("is-active", active); el.inert = !active; };
    place(document.getElementById("view-main"), !data);
    place(document.getElementById("view-data"), data);
    all("[data-view]").forEach(button => button.setAttribute("aria-pressed", String((button.dataset.view === "data") === data)));
    if (!panel) return;
    document.getElementById("view-main").classList.toggle("is-asking", panel === "ask");
    all("[role=tab]").forEach(tab => {
      const active = tab.dataset.panel === panel;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      document.getElementById(`panel-${tab.dataset.panel}`).hidden = !active;
    });
    document.getElementById("scenario-row").hidden = panel === "plan" || panel === "driver";
    place(document.getElementById("stage-race"), panel !== "ask");
    place(document.getElementById("agent-flow"), panel === "ask");
  }

  all("[data-view]").forEach(button => button.addEventListener("click", () => show(button.dataset.view)));
  all("[role=tab]").forEach((tab, index, tabs) => {
    tab.addEventListener("click", () => show(tab.dataset.panel));
    tab.addEventListener("keydown", event => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (!step) return;
      const next = tabs[(index + step + tabs.length) % tabs.length];
      show(next.dataset.panel); next.focus();
    });
  });
  // 分頁內的小切換：一次只顯示一塊，不用往下滑。
  all("[data-sub]").forEach(group => group.querySelectorAll("button").forEach((button, _, buttons) => button.addEventListener("click", () => {
    buttons.forEach(b => { b.setAttribute("aria-pressed", String(b === button)); document.getElementById(b.dataset.pane).hidden = b !== button; });
  })));

  // 按鈕式選單：背後仍是 <select>，其他程式照舊讀寫；程式改值後呼叫 sync() 更新外觀。
  all("[data-segment]").forEach(group => {
    const select = document.getElementById(group.dataset.segment);
    group.innerHTML = [...select.options].map(o => `<button type="button" data-value="${o.value}">${o.textContent}</button>`).join("");
    group.addEventListener("click", event => {
      const value = event.target.closest("button")?.dataset.value;
      if (!value || value === select.value) return;
      select.value = value;
      select.dispatchEvent(new Event("change", { bubbles: true }));
      sync();
    });
  });
  function sync() {
    all("[data-segment]").forEach(group => {
      const select = document.getElementById(group.dataset.segment);
      [...group.children].forEach((button, i) => { button.disabled = select.options[i].disabled; button.setAttribute("aria-pressed", String(button.dataset.value === select.value)); });
    });
  }
  // 名次欄播放時一直重畫，用 pointerdown 才不會漏掉點擊。
  document.getElementById("live-standings").addEventListener("pointerdown", event => {
    const code = event.target.closest("[data-driver]")?.dataset.driver, select = document.getElementById("driver");
    if (!code || code === select.value || ![...select.options].some(o => o.value === code)) return;
    select.value = code;
    select.dispatchEvent(new Event("change", { bubbles: true }));
  });
  // 左右側欄都可拖曳邊界調整寬度，雙擊還原；寬度記在這台電腦的瀏覽器。
  // wider：往哪個方向拖會變寬（1 往右、-1 往左）。
  function resizable(gripId, property, key, wider) {
    const grip = document.getElementById(gripId), panel = grip.parentElement, view = document.getElementById("view-main");
    function setWidth(px) {
      if (px) view.style.setProperty(property, `${Math.round(px)}px`);
      else view.style.removeProperty(property);
      try { if (px) localStorage.setItem(key, Math.round(px)); else localStorage.removeItem(key); } catch (e) { /* 瀏覽器不給存就不記 */ }
    }
    try { const saved = Number(localStorage.getItem(key)); if (saved > 0) setWidth(saved); } catch (e) { /* ignore */ }
    let from = null;
    grip.addEventListener("pointerdown", event => { from = { x: event.clientX, width: panel.offsetWidth }; grip.setPointerCapture(event.pointerId); event.preventDefault(); });
    grip.addEventListener("pointermove", event => { if (from && event.clientX !== from.x) setWidth(from.width + (event.clientX - from.x) * wider); });
    // 拖過頭時，存下實際的寬度，下次拖曳才不會有空行程。
    const drop = () => { if (from && panel.offsetWidth !== from.width) setWidth(panel.offsetWidth); from = null; };
    grip.addEventListener("pointerup", drop);
    grip.addEventListener("pointercancel", drop);
    grip.addEventListener("dblclick", () => setWidth(0));
    grip.addEventListener("keydown", event => {
      const step = { ArrowLeft: -40, ArrowRight: 40 }[event.key];
      if (step) { event.preventDefault(); setWidth(panel.offsetWidth + step * wider); setWidth(panel.offsetWidth); }
    });
  }
  resizable("side-resize", "--side-width", "pitwall-chat-width", -1);
  resizable("tower-resize", "--tower-width", "pitwall-tower-width", 1);
  show("plan"); sync();

  // 填錯數字才提示；圈數由 app.js 自動改成範圍內的值。
  document.addEventListener("change", event => {
    const el = event.target;
    if (el.id !== "lap-number" && el.matches("input[type=number]") && (!el.value || !el.checkValidity())) toast(`請填 ${el.min} 到 ${el.max} 之間的數字`, true);
  }, true);

  window.pitwallUI = { english, chinese, toast, show, sync };
})();
