// VM smoke for frontend/montecarlo.js: request built from the screen, result rendered, stale result discarded.
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
function element(id) {
  const listeners = {};
  return { id, value: '', textContent: '', innerHTML: '', disabled: true, addEventListener(t, f) { (listeners[t] ||= []).push(f); }, fire(t) { (listeners[t] || []).forEach(f => f({})); } };
}
const elements = {}; const $ = id => (elements[id] ||= element(id));
Object.assign($('race'), { value: '2025_bahrain_R' }); Object.assign($('driver'), { value: 'VER' }); Object.assign($('lap'), { value: '20' });
Object.assign($('scenario'), { value: 'SC' }); Object.assign($('sc-start'), { value: '25' }); Object.assign($('sc-end'), { value: '27' });
['lap-number', 'mc-run', 'mc-result'].forEach($);
const pending = []; const ready = [];
const data = { ok: true, data: { samples: 1000, ranking_status: 'uncertain', probability_best_faster_than_second: 0.533, best_matches_deterministic: true,
  probability_meaning: '「方案 A 比 B 快」的模擬機率，不是贏得比賽的機率。', stability: { stable: true, check_samples: 4000 },
  candidates: [{ rank_by_mean: 1, stops: [{ lap: 27, compound: 'HARD' }], mean_remaining_time_s: 3637.6, p5_remaining_time_s: 3602.8, p95_remaining_time_s: 3668.1, mean_delta_vs_best_s: 0, probability_fastest_among_candidates: 0.454, probability_best_plan_faster_than_this: null },
               { rank_by_mean: 2, stops: [{ lap: 34, compound: 'SOFT' }], mean_remaining_time_s: 3637.7, p5_remaining_time_s: 3603.8, p95_remaining_time_s: 3665.7, mean_delta_vs_best_s: 0.087, probability_fastest_among_candidates: 0.366, probability_best_plan_faster_than_this: 0.533 }] } };
const sandbox = { window: {}, JSON, Number, String, Math, Promise,
  fetch: (url, options) => new Promise(resolve => pending.push({ url, body: JSON.parse(options.body), resolve: () => resolve({ status: 200, json: async () => data }) })),
  document: { getElementById: id => elements[id] || null, addEventListener: (t, f) => ready.push(f) } };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(__dirname, '../frontend/montecarlo.js'), 'utf8'), sandbox);
(async () => {
  ready[0]();
  assert.strictEqual($('mc-run').disabled, false);
  $('mc-run').fire('click');
  assert.deepStrictEqual(pending[0].body, { session_id: '2025_bahrain_R', driver: 'VER', as_of_lap: 20, scenario: { kind: 'SC', start_lap: 25, end_lap: 27 } });
  assert.strictEqual(pending[0].url, '/api/montecarlo');
  pending[0].resolve(); await new Promise(r => setTimeout(r, 0)); await new Promise(r => setTimeout(r, 0));
  assert.ok($('mc-result').innerHTML.includes('53%') && $('mc-result').innerHTML.includes('還不能確定') && $('mc-result').innerHTML.includes('不是贏得比賽的機會'));
  // Switch lap while a second request is in flight: its answer must not appear.
  $('mc-run').fire('click');
  $('lap').value = '30'; $('lap').fire('change');
  pending[1].resolve(); await new Promise(r => setTimeout(r, 0)); await new Promise(r => setTimeout(r, 0));
  assert.ok($('mc-result').innerHTML.includes('請重新計算'), 'stale result discarded');
  assert.strictEqual($('mc-run').disabled, false);
  console.log('Monte Carlo smoke passed: screen request, rendered probabilities with meaning, stale result discarded.');
})().catch(e => { console.error(e); process.exit(1); });
