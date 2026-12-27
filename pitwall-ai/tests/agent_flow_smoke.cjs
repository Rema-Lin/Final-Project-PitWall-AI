// VM smoke for frontend/agent_flow.js: recorded step events move the right robot, edge and speech bubble.
// Not a browser visual check and not a language-model test.
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');

function boot() {
  const elements = {};
  const clock = { now: 0, tick: null };
  const $ = id => (elements[id] ||= { id, textContent: '', hidden: false, className: '', innerHTML: '', dataset: {}, style: {}, classList: { toggle() {} } });
  ['agent-flow', 'flow-body', 'flow-packets', 'flow-bubble', 'flow-arch-note', 'flow-clock'].forEach($);
  const sandbox = { window: {}, document: { getElementById: id => elements[id] || null }, performance: { now: () => clock.now },
    setInterval: fn => { clock.tick = fn; return 1; }, clearInterval() {}, setTimeout: () => 0, JSON, Math, Number, String, Object, Boolean, Set };
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../frontend/agent_flow.js'), 'utf8'), sandbox);
  const states = () => Object.fromEntries([...$('flow-body').innerHTML.matchAll(/class="fnode \w+ (\w+)" data-key="(\w+)"/g)].map(m => [m[2], m[1]]));
  const used = () => ($('flow-body').innerHTML.match(/class="edge used"/g) || []).length;
  const bubble = () => [$('flow-bubble').dataset.node, $('flow-bubble').textContent];
  return { flow: sandbox.window.pitwallFlow, $, states, used, bubble, clock };
}
const ev = (event, role, more = {}) => ({ event, role, ok: true, t_s: 1, ...more });
const done = { status: 'answered', timing: { total_s: 42.7 }, fallback: { used: false } };

// 1. Preview: robots wait, nothing has flowed yet, the user is invited to ask.
let app = boot();
app.flow.preview('C4');
assert.deepStrictEqual(Object.keys(app.states()).sort(), ['check', 'data', 'db', 'review', 'sim', 'strategy', 'supervisor', 'user']);
assert.ok(Object.values(app.states()).every(v => v === 'idle'));
assert.strictEqual(app.used(), 0);
assert.strictEqual(app.bubble()[0], 'user');
app.flow.preview('C1');
assert.deepStrictEqual(Object.keys(app.states()).sort(), ['agent', 'check', 'db', 'sim', 'user'], 'single agent: one robot');

// 2. C4 strategy question (event order recorded from a real model run on 2026-11-17), with one rewrite.
app = boot();
app.flow.start('C4');
app.flow.step(ev('started', 'System'));
assert.strictEqual(app.states().supervisor, 'active');
assert.deepStrictEqual(app.bubble(), ['supervisor', '我看一下你問什麼…']);
app.flow.step(ev('model_completed', 'Supervisor', { tool_calls: ['assign_work'], elapsed_s: 9.2 }));
app.flow.step(ev('skill_loaded', 'Supervisor', { skill: 'race-time-optimization' }));
assert.match(app.$('flow-body').innerHTML, /作業手冊：全場最快完賽/, 'skill shown as a book next to the robot');
app.flow.step(ev('assignment', 'Supervisor', { assignment: { strategy_task: '找最快' } }));
assert.strictEqual(app.states().data, 'active');
app.flow.step(ev('model_completed', 'Data Analyst', { tool_calls: ['get_race_state', 'get_stint_history'], elapsed_s: 6.7 }));
assert.strictEqual(app.states().db, 'active');
assert.match(app.bubble()[1], /^我去資料庫看目前的狀況/);
app.flow.step(ev('tool_completed', 'Data Analyst', { tool: 'get_race_state' }));
assert.strictEqual(app.states().data, 'active', 'waits for the second tool before handing over');
app.flow.step(ev('tool_completed', 'Data Analyst', { tool: 'get_stint_history' }));
assert.strictEqual(app.states().strategy, 'active');
app.flow.step(ev('model_completed', 'Strategy', { tool_calls: ['optimize_race_time'], elapsed_s: 11.4 }));
assert.deepStrictEqual(app.bubble(), ['strategy', '我請模擬器找完賽最快的進站辦法…']);
assert.strictEqual(app.states().sim, 'active');
app.flow.step(ev('tool_completed', 'Strategy', { tool: 'optimize_race_time' }));
assert.strictEqual(app.states().supervisor, 'active', 'results go back to the supervisor to write the answer');
app.flow.step(ev('model_completed', 'Supervisor', { tool_calls: [] }));
assert.strictEqual(app.states().check, 'active');
app.flow.step(ev('validation', 'Program Validator', { ok: false, problems: [{ code: 'ungrounded_number' }] }));
assert.strictEqual(app.states().check, 'failed');
assert.deepStrictEqual(app.bubble(), ['supervisor', '有數字對不上被退回，我重寫一次…']);
app.flow.step(ev('model_completed', 'Supervisor', { tool_calls: [] }));
app.flow.step(ev('validation', 'Program Validator', { ok: true }));
assert.strictEqual(app.states().review, 'active');
app.flow.step(ev('model_completed', 'Risk Reviewer', {}));
app.flow.step(ev('review', 'Risk Reviewer', { ok: true }));
app.flow.step(ev('result', 'System', { status: 'answered' }));
app.flow.finish(done);
assert.ok(Object.values(app.states()).every(v => v === 'done'), JSON.stringify(app.states()));
assert.deepStrictEqual(app.bubble(), ['user', '收到回答！共 42.7 秒']);
assert.strictEqual(app.used(), 9, 'every edge of the main route lit up');

// 3. Pure lookup: Strategy and the simulator stay unused and fade out.
app = boot();
app.flow.start('C3');
app.flow.step(ev('started', 'System'));
app.flow.step(ev('assignment', 'Supervisor', { assignment: { strategy_task: '' } }));
app.flow.step(ev('model_completed', 'Data Analyst', { tool_calls: ['get_stint_history'] }));
app.flow.step(ev('tool_completed', 'Data Analyst', { tool: 'get_stint_history' }));
assert.strictEqual(app.states().supervisor, 'active', 'lookup skips Strategy');
assert.match(app.$('flow-body').innerHTML, /class="edge used" data-edge="lookup"/, 'lookup trace drawn once used');
app.flow.finish(done);
assert.strictEqual(app.states().strategy, 'skipped');
assert.strictEqual(app.states().sim, 'skipped');

// 4. A rejected tool keeps the robot working instead of handing over.
app = boot();
app.flow.start('C1');
app.flow.step(ev('started', 'System'));
app.flow.step(ev('model_completed', 'Single Agent', { tool_calls: ['simulate_field'] }));
app.flow.step(ev('tool_rejected', 'Single Agent', { tool: 'simulate_field', ok: false }));
assert.strictEqual(app.states().agent, 'active');
assert.strictEqual(app.bubble()[0], 'agent');
assert.strictEqual($cls(app), 'flow-bubble warn');

// 5. Clarification ends with the user's turn; cancel after finish is a no-op.
app = boot();
app.flow.start('C2');
app.flow.step(ev('started', 'System'));
app.flow.step(ev('model_completed', 'Single Agent', { tool_calls: ['ask_clarification'] }));
app.flow.step(ev('clarification', 'Single Agent'));
app.flow.finish({ status: 'clarification', message: '請補充車手' });
assert.deepStrictEqual(app.bubble(), ['user', '輪到你補充資料了']);
assert.strictEqual(app.states().check, 'skipped');
app.flow.cancel('ignored');
assert.notStrictEqual(app.bubble()[1], 'ignored');

// 6. Stale analysis: the working robot is stopped and the reason is said to the user.
app = boot();
app.flow.start('C4');
app.flow.step(ev('started', 'System'));
app.flow.cancel('你切換了賽事');
assert.strictEqual(app.states().supervisor, 'failed');
assert.deepStrictEqual(app.bubble(), ['user', '你切換了賽事']);

// 7. Live notices: the robot starts working the moment the backend says a model or tool call began,
//    and the bubble counts the seconds while the model is still thinking.
app = boot();
app.flow.start('C4');
app.flow.step(ev('started', 'System'));
app.flow.step(ev('skill_loaded', 'Supervisor', { skill: 'pit-window-analysis' }));
app.flow.step(ev('assignment', 'Supervisor', { assignment: { strategy_task: '比較' } }));
app.clock.now = 1000;
app.flow.step(ev('model_started', 'Data Analyst', { live: true, seq: null }));
assert.strictEqual(app.states().data, 'active');
app.clock.now = 7400; app.clock.tick();
assert.strictEqual(app.$('flow-bubble').textContent, '我正在想要查哪些資料…（6 秒）', 'seconds count up while the model thinks');
app.flow.step(ev('model_completed', 'Data Analyst', { tool_calls: ['get_race_state'] }));
assert.strictEqual(app.states().db, 'idle', 'with live notices the tool lights up only when it really starts');
app.flow.step(ev('tool_started', 'Data Analyst', { live: true, tool: 'get_race_state' }));
assert.strictEqual(app.states().db, 'active');
assert.deepStrictEqual(app.bubble(), ['data', '我正在去資料庫看目前的狀況…（0 秒）']);
app.flow.step(ev('tool_completed', 'Data Analyst', { tool: 'get_race_state' }));
assert.strictEqual(app.states().strategy, 'active');
app.flow.step(ev('model_started', 'Strategy', { live: true }));
assert.strictEqual(app.bubble()[1], '我正在想要怎麼算…（0 秒）');
app.flow.step(ev('model_completed', 'Strategy', { tool_calls: ['compare_strategies'] }));
app.flow.step(ev('tool_started', 'Strategy', { live: true, tool: 'compare_strategies' }));
assert.deepStrictEqual([app.states().sim, app.bubble()[1]], ['active', '我正在請模擬器比較幾種進站辦法…（0 秒）']);
app.flow.step(ev('tool_completed', 'Strategy', { tool: 'compare_strategies' }));
app.flow.step(ev('model_started', 'Supervisor', { live: true }));
assert.deepStrictEqual(app.bubble(), ['supervisor', '我正在把算好的數字寫成回答…（0 秒）']);
app.flow.step(ev('model_completed', 'Supervisor', { tool_calls: [] }));
app.flow.step(ev('validation', 'Program Validator', { ok: true }));
app.flow.step(ev('model_started', 'Risk Reviewer', { live: true }));
assert.deepStrictEqual([app.states().review, app.bubble()[1]], ['active', '我正在檢查回答有沒有說錯…（0 秒）']);
app.flow.step(ev('model_completed', 'Risk Reviewer', {}));
app.flow.step(ev('review', 'Risk Reviewer', { ok: true }));
app.flow.finish(done);
assert.deepStrictEqual(app.bubble(), ['user', '收到回答！共 42.7 秒'], 'no counter once finished');

function $cls(a) { return a.$('flow-bubble').className; }
console.log('Agent flow smoke passed: preview, C4 route with rewrite, lookup skips Strategy, rejected tool, clarification, stale cancel, live start notices.');
