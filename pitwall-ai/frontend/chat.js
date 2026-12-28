"use strict";
// 自然語言 Chat：把問題與「畫面已選」的賽事／車手／圈數送給後端。一律由四個 AI 分工、照手冊（Skill）回答。
// 每個步驟一完成就由 WebSocket 推進來；切換賽事或時間後，舊分析的事件與結果一律作廢。
(function () {
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? "").replace(/[&<>"']/g, x => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[x]));
  const chat = { current: null, pendingClarification: null, lastQuestion: "", configured: false, ready: false, warmed: false, clock: null, results: new Map() };
  const ARCH = "C4";
  const canSend = () => chat.ready && !window.pitwallApp?.settling?.() && chat.configured;
  const STATUS = { answered: "已回答", clarification: "需要你補充", out_of_scope: "無法回答這題", blocked: "檢查沒通過", error: "沒有完成" };
  const ROLE_ZH = { "Single Agent": "AI", Supervisor: "主管", "Data Analyst": "資料員", Strategy: "策略員",
    "Risk Reviewer": "審查員", "Program Validator": "數字核對", System: "系統" };

  function screenContext() {
    const kind = $("scenario").value;
    const context = { session_id: $("race").value || null, driver: $("driver").value || null, as_of_lap: Number($("lap").value) || null,
      mode: "decision_time" };
    if (kind !== "green") context.scenario = { kind, start_lap: Number($("sc-start").value), end_lap: Number($("sc-end").value) };
    return context;
  }
  const versionOf = c => [c.session_id, c.driver, c.as_of_lap, c.mode, c.scenario ? `${c.scenario.kind}:${c.scenario.start_lap}-${c.scenario.end_lap}` : "green"].join("|");
  const newId = () => (window.crypto && crypto.randomUUID ? crypto.randomUUID() : `a${Date.now()}${Math.random().toString(16).slice(2, 10)}`).replace(/[^A-Za-z0-9-]/g, "");

  function stepText(e) {
    const err = e.error ? `（${window.pitwallPlain?.error(e.error.message || e.error, "原因請看電腦上的紀錄檔") ?? ""}）` : "";
    switch (e.event) {
      case "started": return ["開始", ""];
      case "model_completed": return ["AI 想好了", `${e.elapsed_s} 秒${e.tool_calls?.length ? "，接著" + e.tool_calls.map(toolName).join("、") : ""}`];
      case "model_failed": return ["AI 沒有回應", err];
      case "text_tool_call": return ["AI 沒有照規定的方式查資料", "請它重來"];
      case "tool_completed": return [toolName(e.tool), `${e.elapsed_s} 秒${e.ok ? "" : " " + err}`];
      case "tool_rejected": return [`${toolName(e.tool)}：填錯了，沒有執行`, err];
      case "tool_denied": return [`${toolName(e.tool)}：不是這個角色的工作，沒有執行`, ""];
      case "skill_loaded": return [`翻開手冊：${skillName(e.skill)}`, `${e.loaded_characters} 字`];
      case "skill_reference_loaded": return ["翻開手冊的參考資料", `${e.loaded_characters} 字`];
      case "assignment": return ["分派工作", e.assignment?.skill ? `手冊：${skillName(e.assignment.skill)}` : ""];
      case "second_round": return ["第一輪算好了", "照手冊再算一輪來比較"];
      case "assignment_rejected": return ["分派有誤，請它重來", err];
      case "validation": return [e.ok ? "每個數字都查得到來源" : "有數字查不到來源，請它重寫", ""];
      case "fallback_template": return ["改用核對過的數字，照固定格式回答", ""];
      case "review": return [e.ok ? "審查通過" : "審查退回", (e.issues || []).map(i => i.reason).filter(Boolean).join("；")];
      case "review_return": return [`退回給${ROLE_ZH[e.to] || e.to}`, `第 ${e.count} 次`];
      case "clarification": return ["需要你補充資料", ""];
      case "out_of_scope": return ["這題答不了", ""];
      case "result": return ["完成", STATUS[e.status] || e.status];
      default: return [e.event, ""];
    }
  }

  // 目前工具列：模型、Skill、MCP。執行中顯示正在用的，答完顯示用過的；點一下看清單。
  const kit = { model: "", skills: [], tools: [], mcp: true, usedSkills: new Set(), usedTools: new Set(), active: "", nowTool: "", open: "" };
  const skillName = name => window.pitwallFlow?.skillName?.(name) || name;
  const toolName = name => window.pitwallFlow?.toolName?.(name) || name;
  function renderKit() {
    const box = $("ai-tools");
    if (!box) return;
    const skills = [...kit.usedSkills], text = {
      model: kit.model || "未設定",
      skill: skills.length ? skills.map(skillName).join("、") : `${kit.skills.length} 本可用`,
      mcp: kit.nowTool ? toolName(kit.nowTool) : kit.usedTools.size ? `用了 ${kit.usedTools.size} 個` : `${kit.tools.length} 個可用`,
    };
    box.querySelectorAll("[data-tool]").forEach(button => {
      const key = button.dataset.tool;
      button.querySelector("strong").textContent = text[key];
      button.title = text[key];
      button.classList.toggle("is-active", kit.active === key);
      button.setAttribute("aria-expanded", String(kit.open === key));
      if (key === "mcp") button.querySelector("span").textContent = kit.mcp ? "工具 MCP" : "工具";
    });
    const list = $("ai-tools-list"), row = (name, code, used) => `<li class="${used ? "is-used" : ""}"><span>${esc(name)}<small>${esc(code)}</small></span>${used ? "<b>✓ 已使用</b>" : ""}</li>`;
    list.hidden = !kit.open;
    if (kit.open === "model") list.innerHTML = `<ul>${row(kit.model || "未設定", "目前只設定這一個模型", false)}</ul>`;
    else if (kit.open === "skill") list.innerHTML = `<ul>${kit.skills.map(n => row(skillName(n), n, kit.usedSkills.has(n))).join("")}</ul>`;
    else if (kit.open === "mcp") list.innerHTML = `<ul>${kit.tools.map(n => row(toolName(n), n, kit.usedTools.has(n))).join("")}</ul>`;
  }
  function resetKit() { kit.usedSkills.clear(); kit.usedTools.clear(); kit.active = kit.nowTool = ""; renderKit(); }
  function trackKit(e) {
    if (e.event === "model_started") kit.active = "model";
    else if (e.event === "tool_started") { kit.active = "mcp"; kit.nowTool = e.tool; }
    else if (e.event === "tool_completed") { kit.active = kit.nowTool = ""; if (e.ok !== false) kit.usedTools.add(e.tool); }
    else if (e.event === "skill_loaded") { kit.active = "skill"; kit.usedSkills.add(e.skill); }
    else if (e.event === "model_completed" || e.event === "model_failed") kit.active = "";
    else return;
    renderKit();
  }
  function initKit() {
    const box = $("ai-tools");
    if (!box) return;
    const open = key => { kit.open = key; renderKit(); };
    box.querySelectorAll("[data-tool]").forEach(button => button.addEventListener("click", () => open(kit.open === button.dataset.tool ? "" : button.dataset.tool)));
    document.addEventListener("pointerdown", event => { if (kit.open && !box.contains(event.target)) open(""); });
    document.addEventListener("keydown", event => { if (kit.open && event.key === "Escape") open(""); });
  }

  // 上方的 GPU 狀態每次檢查完會呼叫 server()，這行字才不會和它不一樣。
  const problemNote = problem => problem ? `${problem}，可能問不了；其他分頁照常可用` : "";
  function server(problem) {
    if (!chat.configured) return;
    chat.note = problemNote(problem);
    if (!chat.current) showNote();
  }

  // 分頁上方的一行字：排隊時顯示前面還有幾個，其他時候顯示 AI 伺服器的狀況。
  function showNote(waiting = "") {
    const text = waiting || chat.note || "";
    $("chat-service").textContent = text;
    $("chat-service").hidden = !text;
  }

  function addStep(e) {
    if (e.event === "queued") { showNote(`等待中：${e.who ? `${e.who}正在使用，` : ""}前面還有 ${e.ahead} 個`); return; }
    showNote();
    window.pitwallFlow?.step(e);
    trackKit(e);
    if (e.live) return;  // 即時「開始」通知只更新機器人圖；詳細紀錄只列完成的步驟
    const [title, info] = stepText(e);
    const item = document.createElement("li");
    item.className = e.ok === false ? "chat-step failed" : "chat-step";
    item.innerHTML = `<span class="chat-step-role">${esc(ROLE_ZH[e.role] || e.role)}</span><span class="chat-step-title">${esc(title)}</span><span class="chat-step-info">${esc(info)}</span><span class="chat-step-time">${esc(e.t_s ?? "")} 秒</span>`;
    if (e.arguments) { item.title = JSON.stringify(e.arguments); }
    $("chat-steps").appendChild(item);
    $("chat-steps").scrollTop = $("chat-steps").scrollHeight;
  }

  const raceName = id => [...($("race").options || [])].find(o => o.value === id)?.textContent || id;
  function showEvidence(resultId, index) {
    const ref = chat.results.get(resultId)?.answer?.evidence_refs?.[index];
    if (!ref) return;
    const value = typeof ref.value === "object" ? JSON.stringify(ref.value) : String(ref.value);
    $("chat-evidence").hidden = false;
    $("chat-evidence").innerHTML = `<strong>這個數字怎麼來的</strong><dl><dt>怎麼查的</dt><dd>${esc(toolName(ref.tool))}</dd><dt>資料名稱</dt><dd>${esc(ref.field)}</dd><dt>數字</dt><dd>${esc(value)} <small>${esc(ref.unit === "not_applicable" ? "" : ref.unit)}</small></dd>${ref.semantics ? `<dt>代表什麼</dt><dd>${esc(ref.semantics)}</dd>` : ""}<dt>哪一場</dt><dd>${esc(raceName(ref.session_id))} ／ ${esc(ref.driver)} ／ 已跑完第 ${esc(ref.as_of_lap)} 圈</dd>${ref.plan_id ? `<dt>哪個辦法</dt><dd>${esc(ref.plan_id)}</dd>` : ""}<dt>紀錄編號</dt><dd>${esc(ref.trace_id)}</dd></dl>`;
  }

  const plain = question => window.pitwallUI?.chinese?.(question) ?? question;
  function renderResult(result, question) {
    const id = result.analysis_id || newId();
    chat.results.set(id, result);
    const box = document.createElement("article");
    box.className = `chat-turn ${result.status}`;
    // 一般人看得到的：問題、狀態、回答。工程細節（數字來源、耗時、識別碼、錯誤代碼）收在「技術細節」裡，展開才看得到。
    let body = "", tech = "";
    if (result.status === "answered") {
      const refs = result.answer.evidence_refs || [];
      body = `<p class="chat-answer">${esc(result.answer.summary_zh)}</p>`;
      tech += `<div class="chat-refs">${refs.map((r, i) => `<button type="button" class="chat-ref" data-result="${esc(id)}" data-ref="${i}">${esc(r.semantics || r.field)}<small>${esc(toolName(r.tool))}</small></button>`).join("")}</div>`;
    } else if (result.status === "clarification" || result.status === "out_of_scope") {
      body = `<p class="chat-answer">${esc(result.message)}</p>`;
    } else {
      const issues = (result.error?.issues || []).map(i => i.reason).filter(Boolean).join("；");
      body = `<p class="chat-answer">${esc(window.pitwallPlain?.error(result.error?.message, "這次沒有完成。") ?? result.error?.message ?? "這次沒有完成。")}</p><button type="button" class="secondary chat-retry">再試一次</button>`;
      if (issues) tech += `<p>${esc(issues)}</p>`;
    }
    if (result.notice) body += `<p class="warn">${esc(result.notice)}</p>`;  // 回答被截斷，或 AI 沒有連上
    const b = result.budget, t = result.timing;
    const meta = b ? `${esc(result.architecture_label || result.architecture)} ・ ${Number(t.total_s).toFixed(1)} 秒${b.used.model_calls ? ` ・ 問了 AI ${esc(b.used.model_calls)} 次` : ""}` : "";
    const where = result.context ? `${esc(raceName(result.context.session_id))} ／ ${esc(result.context.driver)} ／ ${result.context.as_of_lap ? `已跑完第 ${esc(result.context.as_of_lap)} 圈` : "整場"}` : "";
    tech = `${where ? `<p class="chat-where">${where}</p>` : ""}${tech}<p class="chat-meta">${meta}</p>`;
    const badge = result.fallback?.used ? '<span class="tag chat-fallback">固定格式回答</span>' : "";
    box.innerHTML = `<div class="chat-turn-head"><p class="chat-question">${esc(question)}</p><span class="tag chat-status">${esc(STATUS[result.status] || result.status)}</span>${badge}</div>${body}<details class="chat-turn-tech"><summary>數字來源</summary>${tech}</details>`;
    $("chat-log").querySelector(".empty")?.remove();  // the "no question yet" hint stayed under the first answer
    $("chat-log").prepend(box);
    if ($("chat-examples")) $("chat-examples").hidden = true;  // 問過就不用再教，把位置留給回答
    box.querySelectorAll(".chat-ref").forEach(button => button.addEventListener("click", () => showEvidence(button.dataset.result, Number(button.dataset.ref))));
    box.querySelector(".chat-retry")?.addEventListener("click", () => send(chat.lastQuestion));
  }

  function setBusy(busy) {
    $("chat-send").disabled = busy || !canSend();
    chat.clock?.stop();
    $("chat-send").textContent = busy ? "思考中…" : "送出";
    if (busy) chat.clock = window.pitwallRecords?.clock("chat-send", "思考中…");
    $("chat-examples")?.querySelectorAll("button").forEach(button => { button.disabled = busy || !canSend(); });
  }

  function finish(run, result) {
    if (chat.current !== run) return;  // 已切換情境或已有新分析：舊結果不得覆蓋畫面
    chat.current = null;
    showNote();
    const seconds = chat.clock?.stop();
    setBusy(false);
    kit.active = kit.nowTool = "";
    if (result.llm?.model) kit.model = result.llm.model;  // 這次實際使用的模型
    renderKit();
    if (result.context_version && result.context_version !== versionOf(screenContext())) { stale("選項已改，請再問一次"); return; }
    showResult(result, run.question);
    if (result.error?.code === "busy") window.pitwallUI?.toast(result.error.message, true);  // 別人正在測試
    if (result.status !== "error") window.pitwallRecords?.add({ view: "chat", kind: "AI 助理", title: run.question, result: result.answer?.summary_zh || result.message || result.error?.message || STATUS[result.status],
      data: { result, question: run.question, payload: run.payload }, seconds });
  }
  function showResult(result, question) {
    chat.pendingClarification = result.status === "clarification" ? question : null;
    $("chat-input").placeholder = chat.pendingClarification ? "請補充資料…" : "用平常說話的方式問";
    window.pitwallFlow?.finish(result);
    renderResult(result, question);
  }

  // 還原測試紀錄：只留這一題，步驟照當時的順序重放，不再問 AI。
  window.pitwallRecords?.on("chat", ({ result, question, payload }) => {
    window.pitwallUI?.show("ask");
    $("chat-log").innerHTML = $("chat-steps").innerHTML = "";
    $("chat-evidence").hidden = true;
    resetKit();
    window.pitwallFlow?.start(payload.architecture);
    (result.trace || []).forEach(addStep);
    if (result.llm?.model) kit.model = result.llm.model;
    chat.lastQuestion = question;
    showResult(result, question);
    renderKit();
  });

  function stale(message) {
    window.pitwallFlow?.cancel(message);
    if (chat.current) { try { chat.current.socket?.close(); } catch (e) { /* ignore */ } }
    chat.current = null;
    showNote();
    setBusy(false);
    resetKit();
    window.pitwallUI?.toast(message, true);
  }

  async function postFallback(run, payload) {
    try {
      const response = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      const raw = await response.json(), result = window.pitwallUI?.english?.(raw) ?? raw;
      (result.trace || []).forEach(e => { if (chat.current === run) addStep(e); });
      finish(run, result.status ? result : { status: "error", error: { code: "http_" + response.status, message: JSON.stringify(result).slice(0, 200) } });
    } catch (error) {
      finish(run, { status: "error", analysis_id: run.id, error: { code: "network_error", message: "連線失敗，請再試一次。" } });
    }
  }

  function send(text) {
    const typed = String(text ?? $("chat-input").value).trim();
    if (!typed || chat.current || !canSend()) return;
    // 追問後的補充與原問題一起送出，讓程式能核對補充的年份、車手與圈數。
    const question = chat.pendingClarification ? `${chat.pendingClarification}\n補充：${typed}` : typed;
    chat.lastQuestion = question;
    const context = screenContext(), payload = { question: plain(question).slice(0, 500), architecture: ARCH, context_version: versionOf(context) };
    chat.pendingClarification = null;
    Object.entries(context).forEach(([key, value]) => { if (value != null) payload[key] = value; });
    $("chat-input").value = "";
    ask(payload, question);
  }

  function ask(base, question) {
    if (chat.current) return;
    const run = { id: newId(), version: base.context_version, question, socket: null, gotResult: false };
    const payload = run.payload = { ...base, analysis_id: run.id };
    chat.current = run;
    setBusy(true);
    $("chat-steps").innerHTML = "";
    $("chat-evidence").hidden = true;
    resetKit();
    window.pitwallFlow?.start(payload.architecture);
    let socket;
    try { socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/chat`); } catch (error) { postFallback(run, payload); return; }
    run.socket = socket;
    socket.onopen = () => socket.send(JSON.stringify(payload));
    socket.onmessage = message => {
      if (chat.current !== run) return;
      const raw = JSON.parse(message.data), data = window.pitwallUI?.english?.(raw) ?? raw;
      if (data.event === "step" && data.data.analysis_id === run.id) addStep(data.data);
      else if (data.event === "result") { run.gotResult = true; finish(run, data.data); }
      else if (data.event === "error") { run.gotResult = true; finish(run, { status: "error", analysis_id: run.id, error: { code: "request_error", message: data.message } }); }
    };
    socket.onerror = () => { if (chat.current === run && !run.gotResult && !$("chat-steps").children.length) { run.gotResult = true; postFallback(run, payload); } };
    socket.onclose = () => { if (chat.current === run && !run.gotResult) finish(run, { status: "error", analysis_id: run.id, error: { code: "connection_closed", message: "連線中斷，請再試一次。" } }); };
  }

  // 範例問題：固定 9 題，都用真的模型問過。每次打開網頁隨機出 3 題，不和上次重複。
  // 前五題是拿當年結果測試過的短期問題。
  const EXAMPLES = ["現在進站會排第幾？", "現在該進站嗎？", "前後的對手快要進站了嗎？", "先進站能不能超過前車？", "現在進站會不會卡在車後？", "考慮其他車，怎麼換胎最快？",
    "現在輪胎用了幾圈？", "用中性胎預測接下來 5 圈的圈速", "到目前為止換過幾次胎？"];
  function pickExamples() {
    const key = "pitwall-chat-examples";
    let last = [];
    try { last = JSON.parse(localStorage.getItem(key)) || []; } catch (e) { /* 瀏覽器不給存就不記 */ }
    const left = EXAMPLES.filter(q => !last.includes(q)), picked = [];
    while (picked.length < 3) picked.push(...left.splice(Math.floor(Math.random() * left.length), 1));
    try { localStorage.setItem(key, JSON.stringify(picked)); } catch (e) { /* ignore */ }
    return picked;
  }
  function renderExamples() {
    const box = $("chat-examples");
    if (!box) return;
    box.innerHTML = pickExamples().map(q => `<button type="button" class="secondary">${esc(q)}</button>`).join("");
    box.querySelectorAll("button").forEach(button => button.addEventListener("click", () => send(button.textContent)));
  }

  async function init() {
    if (!$("chat-send")) return;
    initKit();
    renderExamples();
    $("chat-send").addEventListener("click", () => send());
    $("chat-input").addEventListener("keydown", event => { if (event.key === "Enter" && !event.isComposing) send(); });
    // 打開分頁時先讓工具和模型就緒，第一題才不用等。
    document.querySelector?.("[data-panel=ask]")?.addEventListener("click", () => {
      if (!chat.warmed) { chat.warmed = true; fetch("/api/agent/warm", { method: "POST" }).catch(() => {}); }
    });
    window.pitwallFlow?.preview(ARCH);
    ["race", "driver", "lap", "lap-number", "scenario", "sc-start", "sc-end"].forEach(id => $(id)?.addEventListener("change", () => {
      if (chat.current) stale("選項已改，請再問一次");
      chat.pendingClarification = null;
    }));
    try {
      const status = await (await fetch("/api/agent/status")).json();
      chat.configured = Boolean(status.llm_configured);
      chat.ready = true;
      kit.model = chat.configured ? status.model || "" : "";
      kit.skills = (status.skills || []).map(skill => skill.name);
      kit.tools = [...new Set(Object.values(status.role_tools || {}).flat())];
      kit.mcp = String(status.tool_transport || "").startsWith("mcp");
      chat.note = !chat.configured ? "AI 尚未設定，現在不能問；其他分頁照常可用" : problemNote(status.problem);
      showNote();
      renderKit();
    } catch (error) {
      chat.note = "AI 連線失敗，請重新整理";
      showNote();
    }
    setBusy(false);
  }
  document.addEventListener("DOMContentLoaded", init);
  // 比賽、車手、圈數換好時由 app.js 呼叫，更新能不能送出。
  const sync = () => { if (!chat.current) setBusy(false); };
  window.pitwallChat = { send, sync, server, versionOf, screenContext };
})();
