// VM smoke for frontend/chat.js: live step events, analysis_id/context_version tagging and stale-result rejection.
// Not a browser visual check and not a language-model test.
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');

function element(id) {
  const listeners = {};
  const el = { id, value: '', textContent: '', hidden: false, disabled: false, children: [], dataset: {}, placeholder: '', title: '', className: '',
    scrollTop: 0, scrollHeight: 0, selectedOptions: [{ textContent: '2025 Bahrain' }], _html: '',
    classList: { toggle() {} }, addEventListener(type, fn) { (listeners[type] ||= []).push(fn); }, fire(type, event = {}) { (listeners[type] || []).forEach(fn => fn(event)); },
    appendChild(child) { el.children.push(child); }, prepend(child) { el.children.unshift(child); },
    parts: {}, querySelectorAll(q) { return el.parts[q] ? [el.parts[q]] : []; }, querySelector(q) { return el.parts[q] || null; } };
  Object.defineProperty(el, 'innerHTML', { get() { return el._html; }, set(v) { el._html = v; if (v === '') el.children = []; } });
  return el;
}

function boot(configured, storage) {
  const elements = {};
  const $ = id => (elements[id] ||= element(id));
  Object.assign($('race'), { value: '2025_bahrain_R' }); Object.assign($('driver'), { value: 'VER' }); Object.assign($('lap'), { value: '20' });
  Object.assign($('scenario'), { value: 'green' });
  ['lap-number', 'sc-start', 'sc-end', 'chat-send', 'chat-input', 'chat-steps', 'chat-log', 'chat-evidence', 'chat-service'].forEach($);
  const sockets = [], domReady = [];
  class FakeSocket { constructor(url) { this.url = url; this.sent = []; this.closed = false; sockets.push(this); } send(text) { this.sent.push(JSON.parse(text)); } close() { this.closed = true; } }
  const status = { llm_configured: configured, model: 'test-model', architecture: 'C4', architecture_label: '四角色＋Skills',
    tool_transport: 'mcp_stdio_official_sdk_client', limits: { model_calls: 12, tool_calls: 16, review_returns: 2 }, setup_hint: '設定 LLM_API_KEY',
    skills: [{ name: 'pit-window-analysis' }], role_tools: { 'Single Agent': ['get_race_state', 'compare_strategies'], Strategy: ['compare_strategies'], Supervisor: [] } };
  const toasts = [], fetched = [];
  const sandbox = { window: { pitwallUI: { toast: message => toasts.push(message) }, pitwallApp: {} }, location: { protocol: 'http:', host: 'localhost:1' }, WebSocket: FakeSocket, JSON, Date, Math, Number, String, Object, Boolean, Map,
    MutationObserver: class { observe() {} }, fetch: async url => { fetched.push(url); return { json: async () => status, status: 200 }; },
    document: { getElementById: id => elements[id] || null, createElement: () => element('new'), addEventListener: (type, fn) => domReady.push(fn) } };
  if (storage) sandbox.localStorage = { getItem: key => storage[key] ?? null, setItem: (key, value) => { storage[key] = value; } };
  sandbox.window.crypto = { randomUUID: () => `id-${sockets.length + 1}-abcdef` };
  sandbox.crypto = sandbox.window.crypto;
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../frontend/chat.js'), 'utf8'), sandbox);
  return { $, sockets, toasts, fetched, document: sandbox.document, ready: async () => { await domReady[0](); }, chat: sandbox.window.pitwallChat, app: sandbox.window.pitwallApp };
}

const result = (id, version, extra = {}) => ({ event: 'result', data: { ok: true, status: 'answered', analysis_id: id, context_version: version, architecture: 'C4', architecture_label: '四角色＋Skills',
  context: { session_id: '2025_bahrain_R', driver: 'VER', as_of_lap: 20 }, answer: { summary_zh: '單車模擬預估剩餘 3636.5 秒。', evidence_refs: [{ tool: 'compare_strategies', field: 'remaining_time_s', value: 3636.5, unit: 's', trace_id: 't' }] },
  budget: { used: { model_calls: 3, tool_calls: 2, review_returns: 0 }, limits: { model_calls: 12, tool_calls: 16, review_returns: 2 } }, timing: { total_s: 9, model_s: 8, tool_s: 1 }, fallback: { used: false }, skills: { loads: [] }, ...extra } });
const step = (id, seq, event, more = {}) => ({ event: 'step', data: { analysis_id: id, seq, event, role: 'Single Agent', t_s: seq, ok: true, ...more } });

(async () => {
  // 1. Configured: payload carries the screen context, ids; steps appear before the result.
  let app = boot(true); await app.ready();
  assert.strictEqual(app.$('chat-send').disabled, false);
  app.$('chat-input').value = '現在應不應該進站？';
  app.$('chat-send').fire('click');
  let socket = app.sockets[0]; socket.onopen();
  const sent = socket.sent[0];
  assert.deepStrictEqual({ s: sent.session_id, d: sent.driver, l: sent.as_of_lap, m: sent.mode, a: sent.architecture }, { s: '2025_bahrain_R', d: 'VER', l: 20, m: 'decision_time', a: 'C4' }, 'every question goes to four roles with Skills');
  assert.ok(/^[A-Za-z0-9-]{8,64}$/.test(sent.analysis_id) && sent.context_version === '2025_bahrain_R|VER|20|decision_time|green');
  assert.strictEqual(app.$('chat-send').disabled, true, 'no second question while one is running');
  socket.onmessage({ data: JSON.stringify(step(sent.analysis_id, 1, 'tool_completed', { tool: 'get_race_state', elapsed_s: 0.1 })) });
  assert.strictEqual(app.$('chat-steps').children.length, 1, 'step shown as soon as it arrives');
  socket.onmessage({ data: JSON.stringify(step('someone-else', 2, 'tool_completed', { tool: 'x' })) });
  assert.strictEqual(app.$('chat-steps').children.length, 1, 'events of another analysis are ignored');
  assert.strictEqual(app.$('chat-log').children.length, 0, 'no answer before the result event');
  socket.onmessage({ data: JSON.stringify(result(sent.analysis_id, sent.context_version)) });
  assert.strictEqual(app.$('chat-log').children.length, 1);
  assert.ok(app.$('chat-log').children[0].innerHTML.includes('3636.5') && app.$('chat-log').children[0].innerHTML.includes('remaining_time_s'));
  assert.strictEqual(app.$('chat-send').disabled, false);

  // 2. The user switches lap while the analysis runs: its steps and result never reach the page.
  app = boot(true); await app.ready();
  app.$('chat-input').value = '現在應不應該進站？'; app.$('chat-send').fire('click');
  socket = app.sockets[0]; socket.onopen();
  const old = socket.sent[0];
  app.$('lap').value = '30'; app.$('lap').fire('change');
  assert.ok(socket.closed && app.toasts.at(-1).includes('請再問一次'));
  socket.onmessage({ data: JSON.stringify(step(old.analysis_id, 1, 'tool_completed', { tool: 'get_race_state' })) });
  socket.onmessage({ data: JSON.stringify(result(old.analysis_id, old.context_version)) });
  socket.onclose && socket.onclose();
  assert.strictEqual(app.$('chat-log').children.length, 0, 'stale result does not overwrite the new screen');
  assert.strictEqual(app.$('chat-steps').children.length, 0);
  assert.strictEqual(app.$('chat-send').disabled, false, 'the user can ask again for the new context');
  app.$('chat-input').value = '再問一次'; app.$('chat-send').fire('click');
  app.sockets[1].onopen();
  assert.strictEqual(app.sockets[1].sent[0].as_of_lap, 30);
  assert.notStrictEqual(app.sockets[1].sent[0].analysis_id, old.analysis_id);

  // 3. Clarification: the follow-up is sent together with the original question.
  app = boot(true); await app.ready();
  app.$('chat-input').value = '要換胎嗎'; app.$('chat-send').fire('click');
  socket = app.sockets[0]; socket.onopen();
  socket.onmessage({ data: JSON.stringify({ event: 'result', data: { ok: true, status: 'clarification', message: '請問哪位車手？', analysis_id: socket.sent[0].analysis_id, context_version: socket.sent[0].context_version } }) });
  app.$('chat-input').value = 'HAM'; app.$('chat-send').fire('click');
  app.sockets[1].onopen();
  assert.strictEqual(app.sockets[1].sent[0].question, '要換胎嗎\n補充：HAM');

  // 4. Dropped connection is an explicit, retryable error; without a model nothing can be sent.
  app = boot(true); await app.ready();
  app.$('chat-input').value = '問題'; app.$('chat-send').fire('click');
  app.sockets[0].onopen(); app.sockets[0].onmessage({ data: JSON.stringify(step(app.sockets[0].sent[0].analysis_id, 1, 'started')) }); app.sockets[0].onclose();
  assert.ok(app.$('chat-log').children[0].innerHTML.includes('連線中斷') && app.$('chat-log').children[0].innerHTML.includes('chat-retry'));
  // 排隊時顯示前面還有幾個，輪到了就收起來；回答被截斷要提示。
  app = boot(true); await app.ready();
  app.$('chat-input').value = '問題'; app.$('chat-send').fire('click');
  socket = app.sockets[0]; socket.onopen();
  socket.onmessage({ data: JSON.stringify(step(socket.sent[0].analysis_id, null, 'queued', { live: true, ahead: 2, who: '管理員' })) });
  assert.strictEqual(app.$('chat-service').textContent, '等待中：管理員正在使用，前面還有 2 個');
  assert.strictEqual(app.$('chat-service').hidden, false);
  socket.onmessage({ data: JSON.stringify(step(socket.sent[0].analysis_id, 1, 'started')) });
  assert.strictEqual(app.$('chat-service').hidden, true);
  socket.onmessage({ data: JSON.stringify(result(socket.sent[0].analysis_id, socket.sent[0].context_version, { notice: '被截斷過' })) });
  assert.ok(app.$('chat-log').children[0].innerHTML.includes('被截斷過'));
  // GPU 斷線和恢復時，這行字跟著變；沒設定 AI 時不改。
  app = boot(true); await app.ready();
  app.chat.server('連不上 AI 伺服器');
  assert.ok(!app.$('chat-service').hidden && app.$('chat-service').textContent.startsWith('連不上 AI 伺服器'));
  app.chat.server(null);
  assert.strictEqual(app.$('chat-service').hidden, true);
  app = boot(false); await app.ready();
  assert.strictEqual(app.$('chat-send').disabled, true);
  app.chat.server(null);
  assert.ok(app.$('chat-service').textContent.includes('尚未設定'));
  assert.ok(app.$('chat-service').textContent.includes('尚未設定'));
  app.$('chat-input').value = '問題'; app.$('chat-send').fire('click');
  assert.strictEqual(app.sockets.length, 0);
  // 5. 目前工具列：執行中顯示正在用的工具，答完顯示用過的 Skill 與工具數；沒有選 AI 的地方。
  app = boot(true);
  const chips = Object.fromEntries(['model', 'skill', 'mcp'].map(key => { const strong = element('strong'), span = element('span'), button = element(key);
    Object.assign(button, { dataset: { tool: key }, setAttribute() {}, querySelector: q => q === 'strong' ? strong : span, strong }); return [key, button]; }));
  app.$('ai-tools').querySelectorAll = () => Object.values(chips); app.$('ai-tools-list');
  const shown = () => Object.values(chips).map(c => c.strong.textContent);
  await app.ready();
  assert.deepStrictEqual(shown(), ['test-model', '1 本可用', '2 個可用']);
  app.$('chat-input').value = '問題'; app.$('chat-send').fire('click');
  socket = app.sockets[0]; socket.onopen();
  const push = (event, more) => socket.onmessage({ data: JSON.stringify(step(socket.sent[0].analysis_id, 1, event, more)) });
  push('skill_loaded', { skill: 'pit-window-analysis', loaded_characters: 9 });
  push('tool_started', { tool: 'get_race_state', live: true });
  assert.deepStrictEqual(shown().slice(1), ['pit-window-analysis', 'get_race_state']);
  push('tool_completed', { tool: 'get_race_state' }); push('tool_completed', { tool: 'compare_strategies', ok: false });
  chips.mcp.fire('click');
  assert.strictEqual((app.$('ai-tools-list').innerHTML.match(/已使用/g) || []).length, 1, 'a failed tool is not listed as used');
  socket.onmessage({ data: JSON.stringify(result(socket.sent[0].analysis_id, socket.sent[0].context_version, { llm: { model: 'actual-model' } })) });
  assert.deepStrictEqual(shown(), ['actual-model', 'pit-window-analysis', '用了 1 個']);

  // 6. 範例問題：每次打開出 3 題，不和上次重複，總共只有 9 題；換圈數不會換題目。瀏覽器不給存也照樣出 3 題。
  const storage = {}, seen = new Set();
  const shownIn = page => [...page.$('chat-examples').innerHTML.matchAll(/<button[^>]*>([^<]+)</g)].map(m => m[1]);
  let previous = [];
  for (let i = 0; i < 200; i++) {
    app = boot(true, storage); app.$('chat-examples'); await app.ready();
    const now = shownIn(app);
    assert.ok(new Set(now).size === 3 && !now.some(q => previous.includes(q)), now.join());
    app.$('lap').value = '30'; app.$('lap').fire('change');
    assert.deepStrictEqual(shownIn(app), now);
    now.forEach(q => seen.add(q)); previous = now;
  }
  assert.strictEqual(seen.size, 9);
  app = boot(true); app.$('chat-examples'); await app.ready();
  assert.strictEqual(shownIn(app).length, 3);

  // 7. 比賽、車手、圈數還在自動決定時不能送出，字留著；定好了就可以。
  app = boot(true); let settling = true;
  app.app.settling = () => settling;
  await app.ready();
  app.$('chat-input').value = '現在該進站嗎？'; app.$('chat-send').fire('click');
  assert.ok(app.$('chat-send').disabled && app.sockets.length === 0 && app.$('chat-input').value === '現在該進站嗎？');
  settling = false; app.chat.sync();
  assert.strictEqual(app.$('chat-send').disabled, false);
  app.$('chat-send').fire('click');
  assert.strictEqual(app.sockets.length, 1);
  app.chat.sync();
  assert.strictEqual(app.$('chat-send').disabled, true, 'a running question stays running');
  console.log('Chat smoke passed: screen context + ids in payload, live steps, foreign/stale events rejected, clarification follow-up, dropped connection, unconfigured service, tools in use, example questions.');
})().catch(error => { console.error(error); process.exit(1); });
