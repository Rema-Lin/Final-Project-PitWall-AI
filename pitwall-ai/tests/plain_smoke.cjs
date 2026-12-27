// The plain-wording table: real server text comes out without jargon, numbers unchanged, and every entry still matches text the server can send.
const fs = require('node:fs'), vm = require('node:vm'), path = require('node:path'), assert = require('node:assert/strict');
const root = path.join(__dirname, '..'), sandbox = { window: {} };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(root, 'frontend/plain.js'), 'utf8'), sandbox);
const { plain, error, WORDS } = sandbox.window.pitwallPlain;

const JARGON = /盲測|決策圈|胎齡|外推|回測|訓練資料|反事實|簡單規則|進站損失|Supervisor|Risk Reviewer|Agent/;
const samples = [
  '實驗試算：只使用決策圈以前的資料，假設之後天氣維持當下狀況。雨胎使用近期實測圈速外推，不是乾地模型的驗證結果。2026 車款未經模型驗證；缺少賽道資料時使用跨賽道胎齡與 23 秒進站假設。賽後回測（各車照當年實際策略重跑）：雨戰 15 場：完賽名次平均差 1.5 名（直接凍結名次是 1.9 名）、完賽時間平均差 151 秒。',
  '這一年是訓練資料，這裡列的是 2025–2026 的成績。最後 3 場全新比賽，能算的 59 次進站平均差 0.7 名，簡單規則差 0.8 名，場數太少，還不能說已確認。途中出現安全車時不適用（那時平均差 2.8 名）。',
  '實驗試算：目前條件未經乾地模型驗證，假設之後天氣維持決策圈狀況。2026 新車規未經模型驗證；缺少賽道資料時採跨賽道胎齡與進站時間假設。依決策時刻已完成的觀測試算；未來天氣與圈速情境須另行指定。',
  '2025–2026 盲測：分辨誰會進站，79% 對', '只看胎齡 72% 對', '盲測平均差 2.31 名，猜名次不變差 2.32 名（81 個決策點）', '情境比較：盲測沒有勝過猜名次不變',
  '要不要進站由你決定：整場策略的盲測沒有勝過猜名次不變。', '進站損失或超車難度稍微不同，最快的辦法就會換，還不能確定。', 'Supervisor 沒有產生可用的分派。', '單 Agent＋Skills'];
for (const said of samples) {
  const out = plain(said);
  assert.doesNotMatch(out, JARGON, out);
  assert.deepEqual(out.match(/\d+(?:\.\d+)?/g), said.match(/\d+(?:\.\d+)?/g), `numbers are kept: ${out}`);
  assert.equal(plain(out), out, 'saying it twice changes nothing');
}
assert.equal(plain('第 14 名'), '第 14 名');
assert.equal(error('unsupported_tyre_age: HARD total age 60 exceeds model limit 45', 'x'), '輪胎要用太多圈，超過系統學過的範圍，請換一圈。');
assert.equal(error('some_new_code: only English here', '請換一圈'), '請換一圈'); assert.equal(error([{ msg: 'x' }], '請換一圈'), '請換一圈');
assert.equal(error('some_code: 這場沒有資料', 'x'), '這場沒有資料');

// Every reason the calculations can refuse with has its own explanation; the rest are values the page never sends.
const code = ['simulator/engine.py', 'simulator/field.py', 'simulator/field_montecarlo.py', 'simulator/montecarlo.py', 'simulator/incidents.py', 'data_pipeline/store.py', 'data_pipeline/decision.py', 'agents/service.py']
  .map(f => fs.readFileSync(path.join(root, f), 'utf8')).join('\n');
const NOT_FROM_PAGE = /must be an? (?:integer|list|string)|laps must be integers|must have kind|requires exactly|max_stops must|rival_policy must|unsupported compound|unknown mode|invalid_decision_c|Unknown skill|budget exceeded|No legal strategy/;
const refusals = [...code.matchAll(/raise (?:ValueError|FileNotFoundError)\(f?"([^"]+)"/g)].map(m => m[1]);
assert.ok(refusals.length > 30);
assert.equal(refusals.filter(said => !NOT_FROM_PAGE.test(said) && error(said, '') === '').join('\n'), '', 'refusals without an explanation');
assert.match(error('Scenario must start after the completed decision lap', 'x'), /還沒跑的圈/);

// A reworded server sentence would silently slip past the table: every entry must still exist in the server code.
const read = dir => fs.readdirSync(path.join(root, dir)).filter(f => /\.py$/.test(f)).map(f => fs.readFileSync(path.join(root, dir, f), 'utf8')).join('\n');
const server = fs.readFileSync(path.join(root, 'configs/rules_dry.json'), 'utf8') + ['agents', 'backend', 'data_pipeline', 'simulator'].map(read).join('\n').replace(/" *\+ *f?"|"\s*\n\s*f?"/g, '');
const gone = WORDS.map(([from]) => from).filter(from => !server.includes(from));
assert.equal(gone.join('\n'), '', 'entries no longer sent by the server');
console.log(`Plain wording smoke passed: ${WORDS.length} entries, numbers kept, no stale entries.`);
