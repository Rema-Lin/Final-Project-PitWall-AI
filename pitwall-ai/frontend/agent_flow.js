"use strict";
// Agent 運作狀態：把後端推來的步驟事件變成「誰正在做什麼」。真正的 3D 場景在 agent_flow_3d.js（three.js），
// 這裡只維護狀態、對話框文字與一份給螢幕閱讀器（以及沒有 WebGL 時）看的狀態清單。不呼叫任何 API。
(function () {
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? "").replace(/[&<>"']/g, x => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[x]));

  const LABEL = { user: "你", agent: "AI", supervisor: "主管", data: "資料員", strategy: "策略員", review: "審查員",
    check: "數字核對", db: "資料庫", sim: "模擬器" };
  // Robots share one look; the chest light tells the roles apart.
  const ROBOT = { agent: "#ffb36b", supervisor: "#ffb36b", data: "#6fd3ff", strategy: "#74f0b0", review: "#c49bff" };
  // Board grid (i, j); edges are circuit traces through grid points. The 3D module maps the grid onto the floor.
  const LAYOUT = {
    multi: {
      hub: "supervisor",
      grid: { user: [0, 0], supervisor: [1, 0], data: [2, 0], strategy: [3, 0], review: [0, 1], check: [1, 1], db: [2, 1], sim: [3, 1] },
      edges: { q: { pts: [[0, 0], [1, 0]] }, assign: { pts: [[1, 0], [2, 0]] }, handoff: { pts: [[2, 0], [3, 0]] },
        dbq: { pts: [[2, 0], [2, 1]] }, simq: { pts: [[3, 0], [3, 1]] },
        back: { pts: [[3, 0], [3, -0.55], [1, -0.55], [1, 0]] }, lookup: { pts: [[2, 0], [2, -0.32], [1, -0.32], [1, 0]], hidden: true },
        draft: { pts: [[1, 0], [1, 1]] }, pass: { pts: [[1, 1], [0, 1]] }, deliver: { pts: [[0, 1], [0, 0]] },
        redo: { pts: [[0, 1], [0.5, 1], [0.5, 0.5], [1, 0.5], [1, 0]], hidden: true } },
    },
    single: {
      hub: "agent",
      grid: { user: [0, 0], agent: [1.3, 0], check: [2.6, 0], db: [0.75, 1], sim: [1.85, 1] },
      edges: { q: { pts: [[0, 0], [1.3, 0]] }, dbq: { pts: [[1.3, 0], [1.3, 0.5], [0.75, 0.5], [0.75, 1]] },
        simq: { pts: [[1.3, 0], [1.3, 0.5], [1.85, 0.5], [1.85, 1]] },
        draft: { pts: [[1.3, 0], [2.6, 0]] }, deliver: { pts: [[2.6, 0], [2.6, -0.6], [0, -0.6], [0, 0]] } },
    },
  };
  const DATA_TOOLS = new Set(["list_races", "get_race_state", "get_stint_history", "query_history", "blind_review"]);
  const META = new Set(["ask_clarification", "out_of_scope", "submit_answer", "load_skill", "read_skill_reference", "assign_work"]);
  const DOING = { list_races: "確認是哪一場比賽", get_race_state: "看目前的狀況", get_stint_history: "翻換胎紀錄", predict_lap_times: "預測之後的圈速",
    simulate_strategy: "模擬一種進站辦法", compare_strategies: "比較幾種進站辦法", run_monte_carlo: "跑幾百次隨機模擬", run_field_monte_carlo: "跑幾百次全場隨機模擬",
    render_scenario: "準備播放畫面", optimize_race_time: "找完賽最快的進站辦法", simulate_field: "模擬全場比賽",
    short_term_outlook: "算現在進站會排第幾", query_history: "查歷年紀錄", blind_review: "翻這場比賽的紀錄" };
  const SKILL_ZH = { "pit-window-analysis": "進站時機分析", "race-time-optimization": "全場最快完賽", "safety-car-response": "Safety Car 應對",
    "post-race-review": "賽後檢討", "counterfactual-replay": "指定換法試算", "lap-time-forecast": "圈速預測" };
  const STATE_ZH = { idle: "等待中", active: "正在做", done: "完成", failed: "被擋下", skipped: "這次沒用到" };

  let s = null, clock = null, slot = 0;

  function fresh(arch) {
    const multi = arch === "C3" || arch === "C4";
    const layout = LAYOUT[multi ? "multi" : "single"];
    const nodes = {};
    Object.keys(layout.grid).forEach(key => { nodes[key] = { state: "idle", book: null }; });
    return { arch, multi, layout, nodes, used: new Set(), running: false, started: 0, assigned: false, needStrategy: true,
      pending: {}, roundFailed: {}, bubble: null, outcome: null, live: false, calls: {} };
  }

  // ---- state out: the 3D scene, the bubble text and an accessible status list ----
  const kindOf = key => (ROBOT[key] ? "robot" : key === "user" ? "person" : "tool");
  const scene3d = () => (window.pitwallFlow3d && window.pitwallFlow3d.ready ? window.pitwallFlow3d : null);

  function snapshot() {
    if (!s) return null;
    return { arch: s.arch, multi: s.multi, layout: s.layout, labels: LABEL, robots: ROBOT, running: s.running, outcome: s.outcome,
      nodes: Object.fromEntries(Object.entries(s.nodes).map(([k, n]) => [k, { state: n.state, book: n.book }])),
      used: [...s.used], bubble: s.bubble ? { node: s.bubble.node, tone: s.bubble.tone } : null };
  }

  function render() {
    const body = $("flow-body");
    if (!body || !s) return;
    body.innerHTML = Object.keys(s.layout.grid).map(key => {
      const n = s.nodes[key];
      return `<li class="fnode ${kindOf(key)} ${n.state}" data-key="${key}">${esc(LABEL[key])}${n.book ? `（作業手冊：${esc(n.book)}）` : ""}：${STATE_ZH[n.state]}</li>`;
    }).join("") + [...s.used].map(key => `<li class="edge used" data-edge="${key}"></li>`).join("");
    const bubble = $("flow-bubble");
    if (s.bubble && s.layout.grid[s.bubble.node]) {
      bubble.hidden = false;
      bubble.textContent = bubbleText();
      bubble.className = `flow-bubble ${s.bubble.tone || ""}`;
      bubble.dataset.node = s.bubble.node;
    } else {
      bubble.hidden = true;
    }
    if (!s.running && !s.outcome) { $("flow-clock").hidden = true; $("flow-clock").textContent = ""; }
    $("agent-flow").classList.toggle("is-running", s.running);
    $("agent-flow").classList.toggle("no3d", !scene3d());
    scene3d()?.update(snapshot());
  }

  // A light travels along a trace. Lights are spaced out so a burst of events still reads as a sequence.
  function packet(key, { reverse = false, tone = "" } = {}) {
    if (!s.layout.edges[key]) return;
    s.used.add(key);
    const now = performance.now(), at = Math.max(now, slot);
    slot = at + 330;
    setTimeout(() => scene3d()?.packet(key, reverse, tone), at - now);
  }

  function setState(key, state) { if (s.nodes[key]) s.nodes[key].state = state; }
  function work(key, text, tone, since = null) {
    Object.entries(s.nodes).forEach(([k, n]) => { if (n.state === "active" && k !== key && !["db", "sim"].includes(k)) n.state = "done"; });
    setState(key, "active");
    say(key, text, tone, since);
  }

  // Live notices from the backend: a model or tool call has just begun.
  function thinkingText(who) {
    const n = s.calls[who];
    if (who === "supervisor") return !s.assigned ? "我正在讀你的問題，想怎麼分工…" : s.nodes.check.state === "failed" ? "我正在把對不上的數字改掉…" : "我正在把算好的數字寫成回答…";
    if (who === "data") return n === 1 ? "我正在想要查哪些資料…" : "我正在修正查詢…";
    if (who === "strategy") return n === 1 ? "我正在想要怎麼算…" : "我正在重新規劃計算…";
    if (who === "review") return "我正在檢查回答有沒有說錯…";
    if (n === 1) return "我正在讀你的問題，想先查什麼…";
    return s.nodes.check.state === "failed" ? "我正在把對不上的數字改掉…" : "我正在看結果，想下一步…";
  }
  // since: when the backend reported this step as started; the bubble then counts the seconds live.
  function say(node, text, tone = "", since = null) { s.bubble = { node, text, tone, since }; }
  function bubbleText() {
    const b = s.bubble;
    if (b.since == null || !s.running) return b.text;
    return `${b.text}（${Math.floor((performance.now() - b.since) / 1000)} 秒）`;
  }
  const robotOf = e => (!s.multi ? "agent" : { Supervisor: "supervisor", "Data Analyst": "data", Strategy: "strategy", "Risk Reviewer": "review" }[e.role]);
  const writer = () => (s.multi ? "supervisor" : "agent");

  function afterTools(who) {
    if (s.roundFailed[who]) { work(who, "有個地方填錯了，我改一下再試…", "warn"); return; }
    if (!s.multi) { work("agent", "拿到結果了，我想想下一步…"); return; }
    if (who === "data" && s.needStrategy) { packet("handoff"); work("strategy", "收到資料！我來想要算什麼…"); }
    else if (who === "data") { packet("lookup"); work("supervisor", "資料夠了，這題不用算策略，我來寫回答…"); }
    else if (who === "strategy") { packet("back"); work("supervisor", "算好了！我把數字寫成白話回答…"); }
  }

  function step(e) {
    if (!s || !s.running) return;
    const who = robotOf(e);
    switch (e.event) {
      case "started":
        setState("user", "done");
        packet("q");
        work(s.multi ? "supervisor" : "agent", "我看一下你問什麼…");
        break;
      case "model_started":
        s.live = true;
        if (!who) break;
        s.calls[who] = (s.calls[who] || 0) + 1;
        work(who, thinkingText(who), "", performance.now());
        break;
      case "tool_started": {
        s.live = true;
        if (!who) break;
        const viaDb = DATA_TOOLS.has(e.tool);
        packet(viaDb ? "dbq" : "simq");
        setState(viaDb ? "db" : "sim", "active");
        work(who, `${viaDb ? "我正在去資料庫" : "我正在請模擬器"}${DOING[e.tool] || "幫忙計算"}…`, "", performance.now());
        break;
      }
      case "model_completed": {
        const calls = e.tool_calls || [];
        const tools = calls.filter(t => !META.has(t));
        if (!who) break;
        if (tools.length) {
          s.pending[who] = tools.length;
          s.roundFailed[who] = false;
          if (s.live) break;  // the backend announces each tool call itself (tool_started)
          const toDb = tools.filter(t => DATA_TOOLS.has(t)), toSim = tools.filter(t => !DATA_TOOLS.has(t));
          if (toDb.length) { packet("dbq"); setState("db", "active"); }
          if (toSim.length) { packet("simq"); setState("sim", "active"); }
          const first = toSim[0] || toDb[0];
          work(who, `${toSim.length ? "我請模擬器" : "我去資料庫"}${DOING[first] || "幫忙計算"}…`);
        } else if (calls.includes("submit_answer") || (s.multi && who === "supervisor" && s.assigned)) {
          packet("draft");
          setState(writer(), "done");
          work("check", "我逐一核對回答裡的每個數字…");
        } else if (calls.includes("load_skill") || calls.includes("read_skill_reference")) {
          work(who, "我先翻一下作業手冊…");
        } else if (calls.includes("ask_clarification")) {
          work(who, "資料不夠，想請你補充一下…", "ask");
        } else if (calls.includes("out_of_scope")) {
          work(who, "這題我答不了…", "ask");
        } else if (who === "supervisor") {
          work("supervisor", "我想好要怎麼分工了…");
        } else if (who !== "review") {
          work(who, "我看完了，交給下一位…");
        }
        break;
      }
      case "model_failed":
        if (who) { setState(who, "failed"); say(who, "AI 沒有回應…", "bad"); }
        break;
      case "skill_loaded":
      case "skill_reference_loaded": {
        const name = SKILL_ZH[e.skill] || e.skill || "規則說明";
        if (who && s.nodes[who]) s.nodes[who].book = name;
        say(who || writer(), `我拿到作業手冊「${name}」，照步驟做！`);
        break;
      }
      case "assignment":
        s.assigned = true;
        s.needStrategy = Boolean(String(e.assignment?.strategy_task || "").trim());
        setState("supervisor", "done");
        packet("assign");
        work("data", s.needStrategy ? "主管要我先查資料，再交給策略員…" : "主管要我查資料，這題不用算策略…");
        break;
      case "assignment_rejected":
      case "supervisor_retry":
      case "text_tool_call":
        if (who) say(who, "格式不對，我重來一次…", "warn");
        break;
      case "role_reminded":
        if (who) say(who, "我還沒查資料，馬上去查…", "warn");
        break;
      case "second_round":
        if (who) say(who, "第一輪算好了，照手冊再算一輪來比較…");
        break;
      case "clarification_refused":
        say(writer(), "問題已經寫清楚了，我直接分析！", "warn");
        break;
      case "tool_completed":
      case "tool_rejected":
      case "tool_denied": {
        if (!who) break;
        const ok = e.event === "tool_completed" && e.ok !== false;
        const viaDb = DATA_TOOLS.has(e.tool);
        if (ok) { packet(viaDb ? "dbq" : "simq", { reverse: true }); setState(viaDb ? "db" : "sim", "done"); }
        else { s.roundFailed[who] = true; say(who, "有個地方填錯了，我改一下…", "warn"); }
        s.pending[who] = Math.max(0, (s.pending[who] || 1) - 1);
        if (!s.pending[who]) afterTools(who);
        break;
      }
      case "validation":
        if (e.ok) {
          setState("check", "done");
          if (s.multi) { packet("pass"); work("review", "數字都對！我再檢查有沒有說錯或說過頭…"); }
          else { packet("deliver"); say("check", "數字都對，可以交給你了！"); }
        } else {
          packet("draft", { reverse: true, tone: "bad" });
          setState("check", "failed");
          work(writer(), "有數字對不上被退回，我重寫一次…", "warn");
          setState("check", "failed");
        }
        break;
      case "fallback_template":
        setState("check", "done");
        if (s.multi) { packet("pass"); work("review", "改用核對過的數字、照固定格式回答，我再看一次…", "warn"); }
        else { packet("deliver"); say("check", "改用核對過的數字，照固定格式回答", "warn"); }
        break;
      case "review":
        if (e.ok) { setState("review", "done"); packet("deliver"); say("review", "沒問題，交給你！"); }
        else setState("review", "failed");
        break;
      case "review_return":
        packet("redo", { tone: "bad" });
        if (e.to === "Strategy") { packet("back", { reverse: true, tone: "bad" }); work("strategy", "被審查員退回，我重算一次…", "warn"); }
        else work("supervisor", "被審查員退回，我重寫一次…", "warn");
        setState("review", "failed");
        break;
      case "clarification":
      case "out_of_scope":
        if (who) { packet("q", { reverse: true }); say(who, e.event === "clarification" ? "資料不夠，想請你補充一下…" : "這題我答不了。", "ask"); }
        break;
      default: break;
    }
    render();
  }

  function finish(result) {
    if (!s || !s.running) return;
    stopClock();
    s.running = false;
    s.outcome = result.status;
    const t = result.timing;
    if (t) $("flow-clock").textContent = `${Number(t.total_s).toFixed(1)} 秒`;
    const ok = result.status === "answered";
    Object.entries(s.nodes).forEach(([key, n]) => {
      if (n.state === "active") n.state = ok || result.status === "clarification" || result.status === "out_of_scope" ? "done" : "failed";
      else if (n.state === "idle" && key !== "user") n.state = "skipped";
    });
    if (ok) {
      setState("user", "done");
      say("user", `${result.fallback?.used ? "收到固定格式的回答" : "收到回答"}！共 ${t ? Number(t.total_s).toFixed(1) : "?"} 秒`);
    } else if (result.status === "clarification" || result.status === "out_of_scope") {
      setState("user", "active");
      say("user", result.status === "clarification" ? "輪到你補充資料了" : "這題換個問法試試", "ask");
    } else {
      const where = s.bubble?.node && s.bubble.node !== "user" ? s.bubble.node : writer();
      say(where, result.status === "blocked" ? "檢查沒通過，這次不顯示回答" : "這次沒有完成，可以再試一次", "bad");
    }
    render();
  }

  function cancel(message) {
    if (!s || !s.running) return;
    stopClock();
    s.running = false;
    s.outcome = "cancelled";
    Object.values(s.nodes).forEach(n => { if (n.state === "active") n.state = "failed"; });
    say("user", message || "這次不算，請再問一次", "bad");
    render();
  }

  function start(arch) {
    s = fresh(arch);
    s.running = true;
    s.started = performance.now();
    slot = 0;
    setState("user", "active");
    say("user", "問題送出去了！");
    stopClock();
    $("flow-clock").hidden = false;
    $("flow-clock").textContent = "0 秒";
    clock = setInterval(() => {
      if (!s?.running) return;
      $("flow-clock").textContent = `${Math.floor((performance.now() - s.started) / 1000)} 秒`;
      if (s.bubble?.since != null) $("flow-bubble").textContent = bubbleText();
    }, 500);
    render();
  }

  function preview(arch) {
    if (s?.running) return;
    s = fresh(arch || "C4");
    say("user", "問我問題吧！");
    render();
  }

  function stopClock() { if (clock) { clearInterval(clock); clock = null; } }

  window.pitwallFlow = { start, step, finish, cancel, preview, snapshot, label: key => LABEL[key],
    toolName: name => DOING[name] || name, skillName: name => SKILL_ZH[name] || name };
})();
