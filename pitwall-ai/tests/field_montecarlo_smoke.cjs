// VM smoke for frontend/field_montecarlo.js: request from the screen, rendered result with meaning, stale result discarded.
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
function element(id) {
  const listeners = {};
  return { id, value: '', textContent: '', innerHTML: '', disabled: true, hidden: false, checked: false,
    addEventListener(t, f) { (listeners[t] ||= []).push(f); }, fire(t) { (listeners[t] || []).forEach(f => f({})); } };
}
const elements = {}; const $ = id => (elements[id] ||= element(id));
Object.assign($('race'), { value: '2023_italy_R', selectedOptions: [{ textContent: '2023 義大利（蒙扎）' }] });
Object.assign($('driver'), { value: 'HAM', selectedOptions: [{ textContent: 'Lewis Hamilton' }] });
Object.assign($('lap'), { value: '15' }); Object.assign($('scenario'), { value: 'green' });
['lap-number', 'sc-start', 'sc-end', 'field-mc-run', 'field-mc-result'].forEach($);
const pending = [], ready = [], timers = [];
const candidate = (rank, lap, compound, extra) => ({ rank_by_mean: rank, stops: [{ lap, compound }], source: 'time_search_with_traffic',
  mean_race_time_from_cutoff_s: 3180.5 + rank, p5_race_time_from_cutoff_s: 3113.5, p95_race_time_from_cutoff_s: 3367.7,
  mean_delta_vs_best_s: rank === 1 ? 0 : 4.06, mean_traffic_loss_s: 4.7, probability_fastest_among_candidates: rank === 1 ? 0.6 : 0.4,
  probability_best_plan_faster_than_this: rank === 1 ? null : 0.656, stop_moved_by_neutralisation_share: 0.1, ...extra });
const data = { ok: true, data: { samples: 1000, random_events: true, ranking_status: 'uncertain', probability_best_faster_than_second: 0.656,
  best_matches_deterministic: true, stability: { stable: true, check_samples: 2000 },
  probability_meaning: '「方案 A 比 B 快」的模擬機率；不是勝率、名次或積分機率。',
  events: { share_samples_with_event: 0.452, share_samples_with_sc: 0.261, share_samples_with_vsc: 0.224, mean_rival_retirements_per_sample: 1.3,
    best_with_events: { best_plan_id: 'a', best_stops: [{ lap: 17, compound: 'MEDIUM' }] }, best_without_events: { best_plan_id: 'a', best_stops: [{ lap: 17, compound: 'MEDIUM' }] } },
  candidates: [candidate(1, 17, 'MEDIUM'), candidate(2, 21, 'SOFT', { source: 'single_car_time_best' })] } };
const sandbox = { window: {}, JSON, Number, String, Math, Promise, setInterval: (f) => timers.push(f),
  fetch: (url, options) => new Promise(resolve => pending.push({ url, body: JSON.parse(options.body), resolve: () => resolve({ status: 200, json: async () => data }) })),
  document: { getElementById: id => elements[id] || null, addEventListener: (t, f) => ready.push(f) } };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(__dirname, '../frontend/field_montecarlo.js'), 'utf8'), sandbox);
const tick = () => new Promise(r => setTimeout(r, 0));
(async () => {
  ready[0]();
  assert.strictEqual($('field-mc-run').disabled, false);
  $('field-mc-run').fire('click');
  assert.strictEqual(pending[0].url, '/api/field/montecarlo');
  assert.deepStrictEqual(pending[0].body, { session_id: '2023_italy_R', driver: 'HAM', as_of_lap: 15, random_events: true });
  pending[0].resolve(); await tick(); await tick();
  const html = $('field-mc-result').innerHTML;
  assert.ok(html.includes('66%') && html.includes('還不能確定') && html.includes('不是贏得比賽的機會') && html.includes('45%'), html);
  assert.ok(html.includes('只看我方時最快'), 'source tag');
  // app.js can change the lap without a change event: the periodic check must clear the old answer.
  $('lap').value = '20'; timers.forEach(f => f());
  assert.ok($('field-mc-result').innerHTML.includes('請重新計算'));
  // A response for a superseded request is discarded.
  $('field-mc-run').fire('click'); $('scenario').value = 'VSC'; $('sc-start').value = '21'; $('sc-end').value = '25'; $('scenario').fire('change');
  pending[1].resolve(); await tick(); await tick();
  assert.ok($('field-mc-result').innerHTML.includes('請重新計算'));
  // A chosen track condition is the only one calculated: nothing random is added to it.
  $('field-mc-run').fire('click');
  assert.deepStrictEqual(pending[2].body, { session_id: '2023_italy_R', driver: 'HAM', as_of_lap: 20, random_events: false, scenario: { kind: 'VSC', start_lap: 21, end_lap: 25 } });
  sandbox.window.pitwallFieldMonteCarlo.render({ ...data.data, random_events: false, scenario: { kind: 'VSC', start_lap: 21, end_lap: 25 } });
  assert.ok($('field-mc-result').innerHTML.includes('假設第 21–25 圈 Virtual Safety Car') && !$('field-mc-result').innerHTML.includes('隨機發生'));
  console.log('Field Monte Carlo smoke passed: screen request, events summary, stale results discarded, one track condition at a time.');
})().catch(e => { console.error(e); process.exit(1); });
