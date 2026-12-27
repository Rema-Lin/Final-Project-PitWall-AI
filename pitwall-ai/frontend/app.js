"use strict";
const $ = id => document.getElementById(id);
const state = { races: [], rows: [], playback: null, sequence: 0, ready: false, settling: 1,
  towerKey: '', unsupported: null, preferred: null, history: null,
  outlook: null, outlookSequence: 0, revealing: false, answered: '', reviews: new Map(), clock: null, truth: {} };
const text = (id, value) => { $(id).textContent = value; };
const fmt = (v, digits = 2) => Number.isFinite(Number(v)) && v != null ? Number(v).toFixed(digits) : "—";
const escapeHTML = value => String(value ?? "").replace(/[&<>"']/g, x => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[x]));
// 所有回饋都是一句短提示（ui.js 的 toast）。
const notify = (message, error = false) => window.pitwallUI?.toast(message, error);
const showView = name => window.pitwallUI?.show(name);
function setRaceTag(label, detail = '') { text('race-tag', label); $('race-tag').title = detail; $('race-tag').hidden = !label; }
// Display order, colours and names for every compound a race can show (slicks plus intermediate and full wet).
const TYRE_ORDER = ['SOFT','MEDIUM','HARD','INTERMEDIATE','WET'];
const TYRE_NAMES = {SOFT:'軟胎',MEDIUM:'中性胎',HARD:'硬胎',INTERMEDIATE:'半雨胎',WET:'全雨胎'};
const TYRE_DOTS = {SOFT:'#ff8c79',MEDIUM:'#e3cb7a',HARD:'#d9ccc8',INTERMEDIATE:'#5fd16b',WET:'#4aa3ff'};
const RAIN_TYRES = new Set(['INTERMEDIATE','WET']);
const driverLabels = {ALB:'Alexander Albon',ALO:'Fernando Alonso',ANT:'Kimi Antonelli',BEA:'Oliver Bearman',BOR:'Gabriel Bortoleto',BOT:'Valtteri Bottas',CAM:'Rafael Câmara',COL:'Franco Colapinto',DEV:'Nyck de Vries',DOO:'Jack Doohan',GAS:'Pierre Gasly',HAD:'Isack Hadjar',HAM:'Lewis Hamilton',HIR:'Ryo Hirakawa',HUL:'Nico Hulkenberg',LAT:'Nicholas Latifi',LAW:'Liam Lawson',LEC:'Charles Leclerc',LIN:'Arvid Lindblad',MAG:'Kevin Magnussen',MSC:'Mick Schumacher',NOR:'Lando Norris',OCO:'Esteban Ocon',PER:'Sergio Perez',PIA:'Oscar Piastri',RIC:'Daniel Ricciardo',RUS:'George Russell',SAI:'Carlos Sainz',SAR:'Logan Sargeant',STR:'Lance Stroll',TSU:'Yuki Tsunoda',VER:'Max Verstappen',VET:'Sebastian Vettel',ZHO:'Guanyu Zhou'};
const timeText = seconds => { const v = Number(seconds); if (!Number.isFinite(v)) return '—'; const m = Math.floor(v / 60); return `${m} 分 ${(v - m * 60).toFixed(1).padStart(4, '0')} 秒`; };
const TRACK_LABELS = {bahrain: '巴林站', saopaulo: '巴西站（聖保羅）', kualalumpur: '巴林站（移至吉隆坡）', italy: '義大利站（蒙扎）', belgium: '比利時站（斯帕）',
  saudiarabia: '沙烏地阿拉伯站（吉達）', australia: '澳洲站（墨爾本）', emiliaromagna: '艾米利亞－羅馬涅站（伊莫拉）', miami: '邁阿密站', spain: '西班牙站（巴塞隆納）',
  monaco: '摩納哥站', azerbaijan: '亞塞拜然站（巴庫）', canada: '加拿大站（蒙特婁）', greatbritain: '英國站（銀石）', austria: '奧地利站（紅牛環）',
  france: '法國站（保羅．里卡德）', hungary: '匈牙利站（布達佩斯）', netherlands: '荷蘭站（贊德沃特）', singapore: '新加坡站', japan: '日本站（鈴鹿）',
  qatar: '卡達站（盧賽爾）', unitedstates: '美國站（奧斯汀）', mexicocity: '墨西哥城站', lasvegas: '拉斯維加斯站', abudhabi: '阿布達比站', china: '中國站（上海）',
  barcelona: '巴塞隆納站', madrid: '西班牙站（移至馬德里）'};
const trackOf = race => race?.track || String(race?.session_id || '').split('_')[1] || '';
const raceLabel = race => `${race?.season ?? ''} 年 · ${TRACK_LABELS[trackOf(race)] || race?.race || ''}`;
const isSupported = race => race?.strategy_available === true || race?.supported !== false;
const reasonText = race => (race?.unsupported_reasons || []).map(r => String(r).split(': ').slice(1).join(': ') || r).join('；');
const teamColor = driver => window.RACE_TEAMS?.[$("race").value]?.[driver]?.color || '#aab6c2';
// Actual historical positions (display only; from /api/history, never used by the calculations).
const historyCar = driver => state.history?.drivers?.find(c => c.driver === driver);
const actualPositionAt = (driver, lap) => historyCar(driver)?.laps?.find(r => r.lap === lap)?.position ?? null;
const statusText = car => !car ? '—' : ['DSQ','DQ'].includes(car.status) ? '取消資格' : car.status === 'DNS' ? '未起跑' : car.status === 'finished' ? '完賽' : car.status.startsWith('+') ? `完賽（落後 ${car.status.replace(/[^0-9]/g, '')} 圈）` : `第 ${car.status.replace(/[^0-9]/g, '')} 圈後退賽`;
const flagOf = status => { const v = String(status ?? ''); return v.includes('5') ? 'RED' : v.includes('4') ? 'SC' : /[67]/.test(v) ? 'VSC' : v.includes('2') ? 'YELLOW' : 'GREEN'; };
function historyTimeline(driver) {
  // Every car on its recorded laps; the clock starts when the first car starts lap 1.
  // A car that never started has an empty lap 1 in the timing data; it is left off the grid and the track.
  const cars = (state.history?.drivers || []).filter(c => c.status !== 'DNS' || c.driver === driver);
  const starts = cars.flatMap(c => c.laps.filter(r => r.lap === 1 && Number.isFinite(r.lap_start_s)).map(r => r.lap_start_s));
  const t0 = starts.length ? Math.min(...starts) : 0;
  const timeline = cars.map(c => {
    // Lap 1 starts in grid order: the official grid, or the order after lap 1 when no grid is stored.
    const grid = c.grid_position ?? c.laps[0]?.position ?? null;
    const segments = []; let recorded = grid, resume = null;
    c.laps.forEach((r, i) => {
      const end = r.lap_end_s; let start = Number.isFinite(r.lap_start_s) ? r.lap_start_s : end - r.lap_time_s;
      // After a real stop this lap starts when the car leaves the pit lane, not at the line crossing inside it.
      if (Number.isFinite(resume) && resume > start && resume < end) start = resume;
      resume = null;
      if (!Number.isFinite(end) || !Number.isFinite(start) || end <= start) return;
      const shown = recorded ?? r.position, duration = end - start;
      const pitIn = Number(r.pit_in_time_s), pitOut = Number(c.laps[i + 1]?.pit_out_time_s);
      const realPit = r.pit_in && Number.isFinite(pitIn) && Number.isFinite(pitOut) && pitIn > start && pitIn <= end + 10 && pitOut > Math.max(end, pitIn);
      const pitDuration = realPit ? 0 : r.pit_in ? Math.min(22, duration * .25) : 0;
      const lapEnd = realPit ? pitIn : end - pitDuration;
      const common = {lap: r.lap, compound: r.compound, tyre_age: r.tyre_age, recorded_position: shown, scenario: flagOf(r.track_status)};
      segments.push({...common, ...(r.lap === 1 ? {grid_position: grid} : {}), kind: 'lap', start_time_s: start - t0, end_time_s: lapEnd - t0, duration_s: lapEnd - start, progress_from: r.lap - 1, progress_to: r.lap});
      const pit = (from, to, real) => segments.push({...common, kind: 'pit', start_time_s: from - t0, end_time_s: to - t0, duration_s: to - from, pit_loss_s: null, real_pit_lane: real,
        progress_from: r.lap, progress_to: r.lap, from_compound: r.compound, from_tyre_age: r.tyre_age, compound: c.laps[i + 1]?.compound || r.compound, tyre_age: 0});
      // Real pit-lane entry -> exit times when the snapshot has them; otherwise a short animation inside the lap.
      if (realPit) { pit(pitIn, pitOut, true); resume = pitOut; }
      else if (pitDuration) pit(end - pitDuration, end, false);
      recorded = r.position ?? recorded;
    });
    return {driver: c.driver, team: c.team, segments, retired_after_lap: c.finished ? null : c.laps_completed, finish_position: c.final_position};
  }).filter(c => c.segments.length);
  // Race control on the same clock: real safety car / VSC / red flag / yellow times (display only).
  const rc = state.history?.race_control;
  const shift = v => Number.isFinite(v) ? v - t0 : v;
  const raceControl = rc?.periods ? {alignment: rc.alignment, chequered_s: shift(rc.chequered_s),
    periods: rc.periods.map(p => ({...p, start_s: shift(p.start_s), end_s: shift(p.end_s), in_lap_s: shift(p.in_lap_s), ending_s: shift(p.ending_s),
      through_pit_lane_s: (p.through_pit_lane_s || []).map(shift)}))} : null;
  if (!timeline.some(c => c.driver === driver)) return null;
  return {historical: true, cars: timeline, selected_driver: driver, t0, race_control: raceControl, duration_s: Math.max(...timeline.map(c => c.segments.at(-1).end_time_s))};
}
// 數據頁每一塊的資料來源。比賽的網址來自 /api/races（data/manifest.json），跟著選的比賽換。
const sourceLink = (label, url) => /^https:\/\//.test(url || '') ? `<a href="${escapeHTML(url)}" target="_blank" rel="noopener">${escapeHTML(label)}</a>` : escapeHTML(label);
const setSource = (id, html) => { $(id).innerHTML = html ? `<b>資料來源</b>${html}` : ''; };
function raceSources() {
  const race = state.races.find(r => r.session_id === $("race").value);
  const raw = /^https:\/\/raw\.githubusercontent\.com\/([^/]+\/[^/]+)\/([^/]+)\/(.+?)\/?$/.exec(race?.api_path || '');
  const archive = raw && `https://github.com/${raw[1]}/tree/${raw[2]}/${raw[3]}`, direct = !raw && race?.source?.startsWith('FastF1');
  return {
    laps: direct ? sourceLink('FastF1 每圈時間', 'https://github.com/theOehrly/Fast-F1') : sourceLink('TracingInsights 每圈時間', archive),
    // 2022 巴林的圈速直接來自 FastF1，但賽會訊息仍取自 TracingInsights 封存。
    control: sourceLink('TracingInsights 賽會公告', archive || (direct && race.event_name ? `https://github.com/TracingInsights-Archive/${race.season}/tree/main/${encodeURIComponent(race.event_name)}/Race` : null)),
  };
}
function renderActualOrder() {
  // The real classification of this race, with positions at the decision lap.
  const cars = state.history?.drivers || [], lap = Number($("lap").value), me = $("driver").value;
  if (!cars.length) { $("field-order").hidden = true; return; }
  const mate = cars.find(c => c.driver !== me && c.team === historyCar(me)?.team)?.driver;
  $("field-classification").innerHTML = `<table class="class-table"><thead><tr><th>名次</th><th>車手</th><th>第 ${lap} 圈時</th><th>變化</th><th>結果</th><th>進站</th></tr></thead><tbody>${cars.map(c => {
    const at = actualPositionAt(c.driver, lap), change = at != null && c.finished ? at - c.final_position : null;
    return `<tr class="${c.driver === me ? 'is-target' : c.driver === mate ? 'is-mate' : ''}"><td>${c.finished ? c.final_position : '—'}</td><td><i class="team-dot" style="--team-color:${escapeHTML(teamColor(c.driver))}"></i>${escapeHTML(c.driver)}${c.driver === me ? ' <b class="me-tag">我方</b>' : c.driver === mate ? ' <b class="mate-tag">隊友</b>' : ''}</td><td>${at != null ? `第 ${at} 名` : '—'}</td><td class="${change > 0 ? 'up' : change < 0 ? 'down' : ''}">${change > 0 ? `▲${change}` : change < 0 ? `▼${-change}` : change === 0 ? '–' : ''}</td><td>${escapeHTML(statusText(c))}</td><td>${c.pit_stops} 次</td></tr>`;
  }).join('')}</tbody></table>`;
  $("field-order").hidden = false;
  const official = state.history.classification_verified !== false;
  setSource('order-source', `名次、結果：${official ? sourceLink('F1 官方賽果', state.history.classification_source_url) : '照每圈時間推算，不是官方賽果'}；第 ${lap} 圈名次、進站次數：${raceSources().laps}；變化：兩個名次相減`);
}
// 當年的 Safety Car、紅旗、黃旗（賽後紀錄，只給人看，不進任何計算）。
const EVENT_NAMES = {SC: 'Safety Car', VSC: 'Virtual Safety Car', RED: '紅旗', YELLOW: '黃旗'};
// 有換胎才算進站，和 AI 助理的算法相同；胎齡沒有紀錄時，進站就當作有換。
const changed = (r, next) => r.pit_in && next && (next.compound !== r.compound || !(r.tyre_age != null && next.tyre_age > r.tyre_age + .5));
function raceEvents(history) {
  const cars = history?.drivers || [], leader = [];
  cars.forEach(c => c.laps.forEach(r => { if (Number.isFinite(r.lap_end_s)) leader[r.lap - 1] = Math.min(leader[r.lap - 1] ?? Infinity, r.lap_end_s); }));
  const lapOf = t => { const i = leader.findIndex(end => end >= t); return i < 0 ? leader.length : i + 1; };
  // 紅旗不算：停賽時換的胎，那一圈要等重新起跑才結束，台數會少算。
  const events = [];
  let yellow = null;
  for (const p of history?.race_control?.periods || []) {
    // 找不到解除訊息的黃旗，後端用 900 秒代替；那不是真的長度，不顯示。
    const known = p.kind !== 'YELLOW' || p.end_s - p.start_s < 899.9, end = known ? p.end_s : p.start_s;
    const event = {kind: p.kind, from: lapOf(p.start_s), to: lapOf(end), end, seconds: known ? end - p.start_s : null, stops: null};
    if (p.kind === 'YELLOW') {
      // 各路段分開舉旗，同一圈接著出現的合成一筆；重疊的時間只算一次。
      if (yellow && event.from <= yellow.to) {
        if (known) yellow.seconds = (yellow.seconds || 0) + Math.max(0, end - Math.max(p.start_s, yellow.end));
        yellow.end = Math.max(yellow.end, end); yellow.to = Math.max(yellow.to, event.to);
        continue;
      }
      yellow = event;
    } else if (p.kind !== 'RED') event.stops = cars.filter(c => c.laps.some((r, i) => r.lap_end_s >= p.start_s && r.lap_end_s <= p.end_s && changed(r, c.laps[i + 1]))).length;
    events.push(event);
  }
  return events;
}
function renderRaceEvents() {
  const known = state.history?.race_control?.alignment?.method, events = known ? raceEvents(state.history) : [];
  const lasted = s => s == null ? '沒有紀錄' : s < 59.5 ? `${Math.round(s)} 秒` : `${Math.floor(Math.round(s) / 60)} 分 ${Math.round(s) % 60} 秒`;
  $("race-events").innerHTML = !known ? '<div class="empty">沒有資料</div>' : !events.length ? '<div class="empty">這場沒有 Safety Car、紅旗或黃旗</div>'
    : `<table class="class-table"><thead><tr><th>事件</th><th>第幾圈</th><th>多久</th><th>期間換胎</th></tr></thead><tbody>${events.map(e =>
      `<tr><td><i class="event-dot ${e.kind.toLowerCase()}"></i>${EVENT_NAMES[e.kind]}</td><td>${e.from}${e.to > e.from ? `–${e.to}` : ''}</td><td>${lasted(e.seconds)}</td><td>${e.stops == null ? '—' : `${e.stops} 台`}</td></tr>`).join('')}</tbody></table>`;
  const from = raceSources();
  setSource('events-source', known ? `事件、多久：${from.control}；第幾圈、期間換胎：對照${from.laps}算出來` : '');
}

function updateControls() {
  $('sc-range').hidden = $('scenario').value === 'green';
  $('reveal').disabled = !state.outlook || !!state.outlook.blocked || state.revealing || !!window.pitwallPlan?.busy();
  window.pitwallPlan?.sync();
  // The real-race replay is loaded as soon as a race/driver/lap is chosen, so it is playable at once.
  const playable = state.rows.length > 0 && !!state.playback;
  $('scene-motion').disabled = !playable;
  $('playback-time').disabled = !playable;
  $('playback-next-pit').disabled = !playable || state.playback?.next_pit_s == null;
  window.pitwallUI?.sync?.();
}
async function api(path, body) {
  const response = await fetch(path, body ? {method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(body)} : undefined);
  const raw = await response.json(), result = window.pitwallUI?.english?.(raw) ?? raw;
  if (!response.ok || result.ok === false) {
    const message = result.error?.message || (typeof result.detail === "string" ? result.detail : JSON.stringify(result.detail)) || "分析失敗";
    const said = window.pitwallPlain?.error(message);
    throw Object.assign(Error(said || message), {friendly: Boolean(said), raw: message});
  }
  return result;
}
const failText = (e, fallback) => e.friendly ? e.message : fallback;
const payload = () => ({session_id: $("race").value, driver: $("driver").value, as_of_lap: Number($("lap").value)});
function stopPlayback() { window.raceScene?.pause(); }
const raceContext = () => ({race: state.races.find(r => r.session_id === $("race").value), rows: state.rows, selectedDriver: $("driver").value});
const clock = seconds => { const n = Math.max(0, Math.floor(Number(seconds) || 0)); return `${String(Math.floor(n/60)).padStart(2,"0")}:${String(n%60).padStart(2,"0")}`; };
const FLAG_TEXT = {RED: 'Red Flag', SC: 'Safety Car', VSC: 'Virtual Safety Car', VSC_ENDING: 'VSC Ending', YELLOW: 'Yellow Flag', CHEQUERED: 'Finished'};
const raceClock = seconds => {
  if (!Number.isFinite(seconds)) return '—';
  const n = Math.max(0, Math.floor(seconds)), h = Math.floor(n / 3600), m = Math.floor(n % 3600 / 60), sec = String(n % 60).padStart(2, '0');
  return h ? `${h}:${String(m).padStart(2, '0')}:${sec}` : `${String(m).padStart(2, '0')}:${sec}`;
};
// Broadcast-style timing tower: centred lap counter, position / team colour / driver / interval to the
// car ahead (updated at the line, like real timing) / tyre, and the race clock that turns into the flag.
function renderTower(info) {
  const standings = info?.standings || [];
  const historical = !!state.playback?.historical, flag = FLAG_TEXT[info?.flag] ? info.flag : 'GREEN';
  const total = raceContext().race?.total_laps ?? '—';
  const foot = flag === 'GREEN' ? raceClock(info?.race_time_s) : FLAG_TEXT[flag];
  const rows = standings.map(r => `${r.driver}${r.interval?.text || ''}${r.compound || ''}${r.selected ? '*' : ''}`).join(',');
  // Real recorded weather for the leader's lap (F1 timing weather feed); shown as a badge, not as on-track rain.
  const wx = !state.blindReplay && state.history?.session_id === $("race").value ? state.history?.weather?.find(w => w.lap === info?.leader_lap) : null;
  const raining = wx?.rainfall === true;
  // Wet track without recorded rainfall (e.g. 2026 São Paulo start): most running cars on intermediates / full wets.
  const running = standings.filter(r => !r.out && !r.finished && r.compound);
  const wetShare = running.length ? running.filter(r => RAIN_TYRES.has(String(r.compound).toUpperCase())).length / running.length : 0;
  const wetLabel = raining ? 'Rain' : wetShare >= .5 ? 'Wet Track' : '';
  const wetTitle = raining ? `Official weather: rain on this lap${wx.track_temp_c != null ? `, track ${wx.track_temp_c}°C` : ''}`
    : `Official weather: no rain on this lap, but ${Math.round(wetShare * 100)}% of cars are on intermediate or wet tyres`;
  const key = `${historical ? 'H' : 'S'}|${info?.leader_lap}|${foot}|${wetLabel}|${rows}`;
  if (key === state.towerKey) return;
  state.towerKey = key;
  const letters = {SOFT: 'S', MEDIUM: 'M', HARD: 'H', INTERMEDIATE: 'I', WET: 'W'};
  $("live-standings").innerHTML =
    `<li class="tower-lap">Lap <b>${escapeHTML(String(info?.leader_lap ?? '—'))}</b> / ${escapeHTML(String(total))}</li>`
    + (wetLabel ? `<li class="tower-rain${raining ? '' : ' is-damp'}" title="${escapeHTML(wetTitle)}">${wetLabel}</li>` : '')
    + standings.map((r, i) => {
      const compound = String(r.compound || '').toUpperCase(), gap = r.interval?.text || '';
      const gapClass = i === 0 && !r.out && !r.pit ? 'gap is-label' : /PIT|OUT/.test(gap) ? 'gap is-status' : 'gap';
      return `<li data-driver="${escapeHTML(r.driver)}" class="tower-row ${r.selected ? 'is-target' : r.mate ? 'is-mate' : ''}"><span class="pos">${r.out ? '—' : i + 1}</span>`
        + `<i style="--team-color:${escapeHTML(r.team?.color || '#aab6c2')}"></i><span class="code">${escapeHTML(r.driver)}</span>`
        + `<span class="${gapClass}">${escapeHTML(gap)}</span>`
        + `<span class="tyre tyre-${escapeHTML(compound.toLowerCase())}" title="${escapeHTML(compound)}">${escapeHTML(letters[compound] || '—')}</span></li>`;
    }).join('')
    + `<li class="tower-foot flag-${flag.toLowerCase()}">${escapeHTML(foot)}</li>`;
}
function playbackFrame(info) {
  state.playback = info;
  $("playback-time").max = Math.max(1, info.duration_s || 1);
  $("playback-time").value = info.time_s || 0;
  text("playback-clock", `${clock(info.time_s)} / ${clock(info.duration_s)}`);
  if (info.standings) renderTower(info);
  window.pitwallCompare?.frame(info);
  $("live-standings").hidden = !info.standings;
  $("playback-next-pit").disabled = info.next_pit_s == null || !state.rows.length;
  text("scene-motion", info.playing ? "❚❚" : "▶"); $("scene-motion").setAttribute("aria-label", info.playing ? "暫停" : "播放");
  $("scene-motion").setAttribute("aria-pressed", String(!!info.playing));
}
// 時間軸上方的圓點：我方每次進站，顏色＝換上的輪胎。others：3D 上的模擬車，外框＝那台車的顏色。
function renderPitMarks(segments, others = []) {
  const total = Number($("playback-time").max) || 1;
  const marks = (list, name = '', border = '') => (Array.isArray(list) ? list : []).filter(s => s.kind === 'pit').map(s => `<i style="left:${Math.min(100, s.start_time_s / total * 100).toFixed(2)}%;background:${TYRE_DOTS[s.compound] || TYRE_DOTS.HARD}${border && `;border-color:${border}`}" title="${name}第 ${s.lap} 圈進站"></i>`).join('');
  $("pit-marks").innerHTML = marks(segments) + others.map(c => marks(c.segments, `${c.name}：`, c.color)).join('');
}
// 當年在第幾圈換胎一開始就列出；換成哪種胎要按過「對答案」才顯示，還沒按就只到目前這一圈。換比賽或車手要重新按。
// state.reviews：按過「對答案」的每一圈的結果，換圈再回來直接顯示；和 state.answered 一起，換比賽或車手才清掉。
const nowChosen = () => `${$("race").value}|${$("driver").value}`;
const mayShow = lap => state.answered === nowChosen() || lap <= Number($("lap").value);
// 當年換胎：一段一種輪胎，寬度＝圈數。
function renderStints() {
  const stints = [];
  for (const lap of (historyCar($("driver").value)?.laps || []).filter(r => mayShow(r.lap))) {
    const last = stints.at(-1);
    if (last && last.compound === lap.compound && !last.ended) last.laps++; else stints.push({compound: lap.compound, laps: 1, from: lap.lap});
    stints.at(-1).ended = !!lap.pit_in;
  }
  $("stints").innerHTML = stints.map(s => `<span class="stint tyre-${escapeHTML(String(s.compound || '').toLowerCase())}" style="flex:${s.laps}" title="第 ${s.from} 圈起，${s.laps} 圈">${TYRE_NAMES[s.compound]?.replace(/胎$/, '') || '—'}</span>`).join('') || '—';
}
// 當年在哪幾圈換胎（賽後紀錄，只用來選圈，不進任何計算）。
// ask：換胎的前一圈。換胎那一圈跑完時車還在進站，系統不回答，所以選圈都停在前一圈。
function tyreChanges(driver) {
  const laps = historyCar(driver)?.laps || [];
  return laps.flatMap((r, i) => changed(r, laps[i + 1]) ? [{lap: r.lap, ask: Math.max(1, r.lap - 1), compound: laps[i + 1].compound}] : []);
}
const FIRST_ANSWERED_LAP = 5;  // 前 4 圈系統不回答
const suggestedStop = driver => { const stops = tyreChanges(driver); return stops.find(s => s.ask >= FIRST_ANSWERED_LAP) || stops[0]; };
function renderLapStops() {
  const stops = tyreChanges($("driver").value), lap = Number($("lap").value);
  $("lap-stops").innerHTML = `<span>${stops.length ? '當年換胎' : '當年沒有換胎'}</span>${stops.map(s => `<button type="button" data-lap="${s.ask}" aria-pressed="${s.ask === lap}" title="${mayShow(s.lap) ? `換${TYRE_NAMES[s.compound] || '胎'}；` : ''}點了會到前一圈（第 ${s.ask} 圈）">${mayShow(s.lap) ? `<i style="background:${TYRE_DOTS[s.compound] || TYRE_DOTS.HARD}"></i>` : ''}第 ${s.lap} 圈</button>`).join('')}`;
  $("lap-stops").hidden = !historyCar($("driver").value);
}
const renderRealPitMarks = (field, others) => renderPitMarks(field?.cars?.find(c => c.driver === $("driver").value)?.segments.filter(s => mayShow(s.lap)), others);
// 當年的真實比賽，停在選的那一圈跑完的時候。
function installPlayback() {
  if (!window.raceScene || !state.rows.length) return;
  const field = state.history?.session_id === $("race").value ? historyTimeline($("driver").value) : null, lap = Number($("lap").value);
  stopPlayback(); window.raceScene.update({...raceContext(), lap});
  state.towerKey = '';
  window.raceScene.loadPlayback({...raceContext(), field, onFrame: playbackFrame});
  window.raceScene.setSpeed(Number($("playback-speed").value));
  window.pitwallUI?.sync?.();
  renderRealPitMarks(field);
  const cutoff = historyCar($("driver").value)?.laps?.find(r => r.lap === lap);
  state.decisionAt = field && Number.isFinite(cutoff?.lap_end_s) ? cutoff.lap_end_s - field.t0 : state.rows.filter(r => r.lap <= lap).reduce((sum, r) => sum + (Number(r.lap_time_s) || 0), 0);
  window.raceScene.seek(state.decisionAt);
}

// ---------------------------------------------------------------- 三個短期答案（只用當下資料）與「對答案」（賽後資料）
const percent = v => `${Math.round(Number(v) * 100)}%`;
const placesText = n => n > 0 ? `掉 ${n} 名` : n < 0 ? `進 ${-n} 名` : '名次不變';
const RIVAL_STATUS = {in_pit: '正在進站', too_late: '剩不到 5 圈', unknown_tyre: '沒有輪胎資料', not_asked: '現在不適用'};
// 「當年結果」：一句話，顏色只是輔助。
function setTruth(id, line, correct = null) {
  const el = $(`${id}-truth`);
  state.truth[id] = line;
  el.innerHTML = line ? `<b>當年結果</b>${escapeHTML(line)}` : '';
  el.hidden = !line;
  el.className = `truth${correct === true ? ' right' : correct === false ? ' wrong' : ''}`;
}
// 「細節」：一行一個項目，沒有值的不列。
const setDetail = (id, rows) => { $(`${id}-detail`).innerHTML = rows.filter(([, value]) => value).map(([name, value]) => `<dt>${escapeHTML(name)}</dt><dd>${escapeHTML(value)}</dd>`).join(''); };
// 「準不準」：白話寫法，數字和但書都照後端給的。say(測試範圍, 盲測成績) 回傳成績那一句。
const percentIn = value => String(value || '').match(/\d+%/)?.[0];
function setScore(id, label, say) {
  if (!Number.isFinite(label?.system)) { text(`${id}-score`, '還沒測試過'); return; }
  const learned = /[^。]*學過這一年[^。]*。/, note = label.note || '', season = $("race").value.slice(0, 4);
  text(`${id}-score`, [say(`用系統沒學過的${/^\d/.test(label.group) ? ` ${label.group} ` : label.group}比賽測試`, label),
    note.replace(learned, ''),
    learned.test(note) && `這場是 ${season} 年，系統學過，所以不拿來算成績。`].filter(Boolean).join('\n'));
}
function clearOutlook() {
  ++state.outlookSequence; state.outlook = null; state.revealing = false; state.clock?.stop();
  text('reveal', '對答案'); $('reveal').hidden = false; $('real-strategy').hidden = true; $('outlook-note').hidden = true; $('outlook-cards').hidden = false;
  for (const id of ['rejoin', 'rivals', 'undercut']) { setTruth(id, ''); setDetail(id, []); text(`${id}-score`, ''); $(`${id}-more`).hidden = true; }
  for (const id of ['rejoin', 'undercut']) { text(`${id}-answer`, '—'); text(`${id}-brief`, ''); }
  $('rivals-answer').innerHTML = '';
  window.pitwallPlan?.reset();
}
function outlookNote(message) { text('outlook-note', message); $('outlook-note').hidden = false; $('outlook-cards').hidden = true; }
const carGap = (driver, gap) => driver && `${driver}，差 ${fmt(gap, 1)} 秒`;
const seenOff = car => { const seen = car.observed_frequency; return seen && Math.abs(seen.happened - car.probability) > .1 ? (seen.happened < car.probability ? '可能高估' : '可能低估') : ''; };
function rivalRow(side, car) {
  if (!car) return `<div class="rival"><span>${side}</span><em>沒有車</em></div>`;
  const name = `${side} ${escapeHTML(car.driver)}`;
  if (car.status !== 'ok') return `<div class="rival"><span>${name}</span><em>${RIVAL_STATUS[car.status] || '不適用'}</em></div>`;
  const off = seenOff(car);
  return `<div class="rival"><span>${name}</span><i style="--p:${percent(car.probability)}"></i><b>${percent(car.probability)}</b>${off ? `<small class="off">${off}</small>` : ''}</div>`;
}
const seenText = seen => seen && `測試時，系統說 ${percent(seen.low)}–${percent(seen.high)} 的車，真的進站的有 ${percent(seen.happened)}`;
const rivalDetails = data => [data.ahead, data.behind].filter(car => car?.status === 'ok').map(car => [car.driver, seenText(car.observed_frequency)]);
function renderOutlook(data) {
  state.outlook = data;
  if (data.blocked) { outlookNote(data.rejoin.reason_text || '這一圈不適用。'); return; }
  const r = data.rejoin, score = data.reliability || {};
  if (r.available) {
    text('rejoin-answer', `約第 ${r.position} 名`);
    const sure = r.confidence;
    text('rejoin-brief', [r.position_now && `現在第 ${r.position_now} 名`, placesText(r.places_lost), sure && `把握${sure.level}`].filter(Boolean).join('，'));
    setDetail('rejoin', [['可能範圍', r.low === r.high ? `第 ${r.low} 名` : `第 ${r.low}–${r.high} 名`], ['把握', sure && `${sure.level}：測試時像這樣的 ${sure.stops} 次，${percent(sure.exact)} 完全猜中，${percent(sure.within_one)} 差 1 名以內`], ['前面的車', carGap(r.car_ahead, r.gap_ahead_s)], ['後面的車', carGap(r.car_behind, r.gap_behind_s)],
      ['路況', r.traffic_probability >= .5 && '容易卡在車後']]);
    setScore('rejoin', score.rejoin, (tested, s) => `${tested} ${s.cases} 次：平均差 ${fmt(s.system, 1)} 名。簡單算法（進站固定算 23 秒）平均差 ${fmt(s.simple_rule, 1)} 名，這題它猜第 ${r.simple_rule_position} 名。`);
    $('rejoin-more').hidden = false;
  } else text('rejoin-brief', r.reason_text || '');
  if (data.rival_stops.available) {
    $('rivals-answer').innerHTML = rivalRow('前車', data.rival_stops.ahead) + rivalRow('後車', data.rival_stops.behind);
    setDetail('rivals', rivalDetails(data.rival_stops));
    setScore('rivals', score.rival_pit, (tested, s) => `${tested}：一台有進站、一台沒進站，${percentIn(s.label)} 分得出是哪台。只看輪胎新舊是 ${percentIn(s.simple_label)}。`);
    $('rivals-more').hidden = false;
  } else $('rivals-answer').innerHTML = `<p>${escapeHTML(data.rival_stops.reason_text || '')}</p>`;
  const u = data.undercut;
  if (u.attack) {
    // 盲測沒有證明看車距比較準，所以大字只放平均成功率，同車距的次數僅供參考。
    const average = score.undercut?.simple_label || '';
    text('undercut-answer', /\d+%/.test(average) ? `平均 ${average.match(/\d+%/)[0]} 成功` : average || '—');
    text('undercut-brief', '過去比賽的平均，不是這場的預測');
    setDetail('undercut', [['平均', average], ['離前車', `${u.attack.driver}，${fmt(u.attack.gap_s, 1)} 秒`], ['車距差不多', `${u.attack.cases} 次成功 ${u.attack.successes} 次，僅供參考`], ['小心後車', undercutThreat(u)]]);
  } else {
    text('undercut-answer', '不適用'); text('undercut-brief', u.threat ? '前車離太遠或條件不符' : (u.reason_text || '前車離太遠'));
    setDetail('undercut', [['小心後車', undercutThreat(u)]]);
  }
  // 這題不分年份，一律用 2025–2026 合計的成績。
  setScore('undercut', score.undercut && {...score.undercut, group: '2025–2026'}, (tested, s) => `${tested} ${s.cases} 次：${s.verdict === 'advantage' ? '看車距來猜，比直接用平均準。' : '看車距來猜，還沒證明比直接用平均準。'}`);
  $('undercut-more').hidden = !u.attack && !u.threat;
}
const undercutThreat = u => u.threat && `${u.threat.driver}（${fmt(u.threat.gap_s, 1)} 秒）也可能用這招`;
async function loadOutlook() {
  clearOutlook(); const sequence = state.outlookSequence, request = payload(), kept = state.reviews.get(request.as_of_lap);
  if (kept) { renderOutlook(kept.outlook); const drawing = showReview(kept.review, 'kept'); updateControls(); return drawing; }
  try {
    const result = await api(`/api/outlook?${new URLSearchParams({session_id: request.session_id, driver: request.driver, as_of_lap: request.as_of_lap})}`);
    if (sequence === state.outlookSequence) { renderOutlook(result.data); window.pitwallCompare?.refresh(); }
  } catch (e) { if (sequence === state.outlookSequence) outlookNote(e.friendly ? e.message : '這一圈沒有短期答案，請換一圈。'); }
  updateControls();
}
// 模型在這條賽道實際學過幾圈（artifacts/model_metadata.json 的 track_max_observed_age）。
// 只列資料太少、上限改借其他賽道的；其他的上限就是學過的圈數，不會超過。
const LEARNED_LAPS = {abudhabi: {SOFT: 24}, australia: {SOFT: 6}, austria: {SOFT: 10}, azerbaijan: {SOFT: 15}, canada: {SOFT: 9}, china: {SOFT: 19}, emiliaromagna: {SOFT: 13}, france: {SOFT: 0}, hungary: {SOFT: 18}, italy: {SOFT: 24}, japan: {SOFT: 18}, lasvegas: {SOFT: 9}, miami: {SOFT: 29}, monaco: {SOFT: 28}, qatar: {SOFT: 19}, saopaulo: {HARD: 11}, saudiarabia: {SOFT: 19}, unitedstates: {SOFT: 8}};
// 換法裡哪套輪胎跑得比模型學過的久，就提醒。
function longStints(name, stops) {
  const learned = LEARNED_LAPS[$('race').value.split('_')[1]], lap = Number($('lap').value), now = state.rows.find(r => r.lap === lap), total = raceContext().race?.total_laps;
  if (!learned || !stops || !total) return [];
  const sets = [{compound: now?.compound, from: lap - (now?.tyre_age ?? 0)}, ...stops.map(x => ({compound: x.compound, from: x.lap}))];
  // 同一種胎有好幾套時，只寫最長的那套。
  return Object.entries(learned).flatMap(([tyre, known]) => {
    const laps = Math.max(0, ...sets.map((set, i) => set.compound === tyre ? (stops[i]?.lap ?? total) - set.from : 0));
    return laps > known ? [`${name}的${TYRE_NAMES[tyre]}要跑 ${laps} 圈，模型在這條賽道${known ? `只學過 ${known} 圈` : '沒學過這種胎'}，僅供參考。`] : [];
  });
}
function renderRealStrategy(s) {
  const plain = v => v?.replace('差不多', '分不出誰快');
  const time = v => v == null ? '—' : timeText(v), full = plain(s?.text) || '這一圈沒得比。', place = n => n ? `第 ${n} 名` : '—';
  const row = (name, value) => value == null ? '' : `<dt>${name}</dt><dd>${value}</dd>`, own = s?.own, seconds = v => Math.abs(v).toFixed(1);
  const against = (verdict, gap) => ({same: '一樣', about_equal: '分不出誰快', system_faster: `快 ${seconds(gap)} 秒`, actual_faster: `慢 ${seconds(gap)} 秒`, not_comparable: '不能比'})[verdict] || '—';
  // 你的（有模擬過才有）、系統、當年並排。
  const plans = !s?.available ? [] : [own && ['你的', own, against(own.verdict, own.difference_s)], [s.basis === 'hindsight' ? '系統（賽後才排）' : '系統', s.system, against(s.verdict, s.difference_s)], ['當年', s.actual, '—']].filter(Boolean);
  const line = (name, value) => `<tr><th>${name}</th>${plans.map(p => `<td>${escapeHTML(value(p))}</td>`).join('')}</tr>`;
  // 外面只放結論；冒號後面的理由和秒數放在細節。
  $('real-strategy').innerHTML = `<h2>整場怎麼換胎比較好？</h2>` + (!s?.available ? `<p>${escapeHTML(full)}</p>`
    : `<strong>${escapeHTML((plain(own?.conclusion) || full).split('：')[0].replace(/。$/, ''))}</strong><table class="mc-table plans"><thead><tr><th></th>${plans.map(p => `<th>${p[0]}</th>`).join('')}</tr></thead><tbody>`
      + line('換胎', p => p[1].text || '—') + line('事前猜名次', p => p[1].expected === null ? '算不了' : place(p[1].expected?.position)) + line('模擬名次', p => place(p[1].position)) + line('真正名次', p => p[1] !== s.actual ? '—' : s.actual.retired_after_lap != null ? '退賽' : place(s.actual.real_position)) + line('模擬時間', p => time(p[1].simulated_s)) + line('和當年比', p => p[2])
      + '</tbody></table>' + [...new Set([...longStints('你', own?.stops), ...longStints('系統', s.system.stops)])].map(t => `<p class="caution">${escapeHTML(t)}</p>`).join('')
      + '<p>「模擬名次」是電腦照這種換法重跑一次的完賽名次，會有誤差；「真正名次」才是當年的比賽結果。</p>'
      + `<details class="more"><summary>細節</summary><dl>${row('你的', own && escapeHTML(plain(own.conclusion)))}${row('系統', escapeHTML(full))}${row('事前猜名次', '只看這一圈為止的資料，猜完賽第幾名')}${row('模擬名次', '每種換法都放進當年真正的對手、Safety Car 和退賽，各模擬一次')}`
      + `${row('模擬時間', '從這一圈起，到完賽的時間')}${row('當年真實', time(s.actual.real_s))}${row('輪胎', '系統找換法時，硬胎最多跑 35 圈、中性胎 30 圈、軟胎 20 圈，這是人工設定。假設換上的都是新胎，沒有查車隊還剩哪些胎')}${row('注意', '用到比賽後才知道的資料，不算進測試成績')}</dl></details>`);
  $('real-strategy').hidden = false;
}
// 把當年結果放到三個答案下面；對答案、還原測試紀錄（'record'）和回到按過的圈（'kept'）共用。
function showReview(data, restored = '') {
  const placed = data.rejoin.status === 'scored' ? data.rejoin.correct : null;
  setTruth('rejoin', `${placed == null ? '' : placed ? '✓ ' : '✗ '}${data.rejoin.text}`, placed);
  const rivals = [data.rival_stops.ahead, data.rival_stops.behind].filter(Boolean), judged = rivals.filter(r => r.correct != null), right = judged.filter(r => r.correct).length;
  setTruth('rivals', judged.length ? `前後車 ${judged.length} 台，猜對 ${right} 台` : data.rival_stops.text, judged.length ? right === judged.length : null);
  setDetail('rivals', [...rivalDetails(state.outlook.rival_stops), ['當年結果', [...rivals.map(r => `${r.correct == null ? '' : r.correct ? '✓ ' : '✗ '}${r.text}`), data.rival_stops.text].filter(Boolean).join('\n')]]);
  setTruth('undercut', (data.undercut.attack || data.undercut.threat)?.text);
  renderRealStrategy(data.strategy);
  $('reveal').hidden = true;
  state.answered = nowChosen(); state.reviews.set(Number($("lap").value), {outlook: state.outlook, review: data}); renderLapStops(); renderStints(); drawChart();
  if (state.playback?.historical) renderRealPitMarks(historyTimeline($("driver").value));
  window.pitwallCompare?.review(data);
  return window.pitwallPlan?.revealed(data.strategy, restored);
}
window.pitwallRecords?.on('review', data => { showView('plan'); clearOutlook(); renderOutlook(data.outlook); const drawing = showReview(data.review, 'record'); updateControls(); return drawing; });
async function reveal() {
  if (!state.outlook || state.outlook.blocked || state.revealing) return;
  const sequence = state.outlookSequence, request = payload();
  state.revealing = true; text('reveal', '對照中…'); updateControls();
  const clock = state.clock = window.pitwallRecords?.clock('reveal', '對照中…');
  try {
    const {data} = await api(`/api/review?${new URLSearchParams({session_id: request.session_id, driver: request.driver, as_of_lap: request.as_of_lap, strategy: true, ...window.pitwallPlan?.query()})}`);
    if (sequence !== state.outlookSequence) return;
    showReview(data);
    // 猜錯也照記。
    window.pitwallRecords?.add({view: 'review', kind: '對答案', title: window.pitwallRecords.where(), result: state.truth.rejoin || '這一圈不能比', seconds: clock?.stop(), data: {outlook: state.outlook, review: data}});
  } catch (e) { if (sequence === state.outlookSequence) notify(failText(e, '對照失敗，請再試一次'), true); }
  finally { clock?.stop(); if (sequence === state.outlookSequence) { state.revealing = false; text('reveal', '對答案'); updateControls(); } }
}

// ---------------------------------------------------------------- race, driver, lap
function clearRace() {
  stopPlayback(); state.towerKey = '';
  $("field-classification").innerHTML = ''; $("live-standings").hidden = true;
  updateControls();
}
function renderState(data) { text("pace", `${fmt(data.recent_pace_s)} 秒`); }
// Remember the chosen race and driver so a page refresh reopens them (per-browser convenience only).
const SELECTION_KEY = 'pitwall.selection';
const savedSelection = () => { try { return JSON.parse(localStorage.getItem(SELECTION_KEY) || 'null'); } catch (e) { return null; } };
const saveSelection = () => { try { localStorage.setItem(SELECTION_KEY, JSON.stringify({race: $("race").value, driver: $("driver").value})); } catch (e) {} };
// 比賽、車手、圈數還在自動決定時，AI 助理先不能送出，不然答的會是另一圈。打開網頁時從 1 開始，載完才歸 0。
async function settling(load) {
  state.settling++; window.pitwallChat?.sync();
  try { return await load(); } finally { settled(); }
}
function settled() { state.settling--; window.pitwallChat?.sync(); }
const loadRace = () => settling(readRace), loadDriver = keepLap => settling(() => readDriver(keepLap));
async function readRace() {
  // A red flag / SC chosen for one race is a what-if for that race only; a new race starts green.
  $("scenario").value = 'green'; setRaceTag('');
  clearRace();
  const race = state.races.find(r => r.session_id === $("race").value);
  const previous = $("driver").value;
  const drivers = race?.drivers || [];
  const teams = window.RACE_TEAMS?.[race?.session_id] || {};
  state.unsupported = isSupported(race) ? null : (reasonText(race) || '這場比賽不在已支援的範圍');
  if (state.history?.session_id !== race?.session_id) {
    state.history = null;
    try { state.history = await api(`/api/history?${new URLSearchParams({session_id: race.session_id})}`); } catch (e) { state.history = null; }
  }
  renderRaceTyres(); renderRaceEvents();
  // 同車隊的車手排在一起，車隊照英文字母排，每一場的順序都一樣。
  const byTeam = new Map();
  for (const code of drivers.map(d => typeof d === 'string' ? d : d.driver)) { const team = teams[code]?.name || ''; byTeam.set(team, [...(byTeam.get(team) || []), code]); }
  $("driver").innerHTML = [...byTeam].sort(([a], [b]) => !a - !b || a.localeCompare(b, 'en')).map(([team, codes]) =>
    `<optgroup label="${escapeHTML(team || '其他')}">${codes.map(code => `<option value="${escapeHTML(code)}">${escapeHTML(`${driverLabels[code] || '車手'}（${code}）`)}</option>`).join('')}</optgroup>`).join('');
  const preferred = state.preferred; state.preferred = null;
  if (preferred && drivers.includes(preferred.driver)) $("driver").value = preferred.driver;
  else if (race?.decision_default?.driver && drivers.includes(race.decision_default.driver)) $("driver").value = race.decision_default.driver;
  else if (drivers.includes(previous)) $("driver").value = previous;
  else if (drivers.includes("VER")) $("driver").value = "VER";
  $("lap").max = Math.max(1, Number(race?.total_laps || 57) - 1);
  $("lap").value = Math.min(preferred?.lap || race?.decision_default?.lap || 20, Number($("lap").max));
  // An explicitly chosen case (opened from an AI answer) keeps its lap; otherwise suggest a usable lap.
  await loadDriver(Boolean(preferred?.lap));
  saveSelection();
}
function setWholeRaceLabel(label = '', title = '') { text('whole-race-label-mc', label); $('whole-race-label-mc').title = title; }
async function readDriver(keepLap = false) {
  state.ready = false;
  clearRace();
  if (state.answered !== nowChosen()) { state.answered = ''; state.reviews.clear(); }
  state.rows = []; drawChart(); renderLapStops(); clearOutlook(); setWholeRaceLabel();
  const sequence = ++state.sequence;
  try {
    const result = await api(`/api/replay?${new URLSearchParams({session_id: $("race").value, driver: $("driver").value})}`);
    if (sequence !== state.sequence) return;
    state.rows = result.laps;
    // keepLap === true only from loadRace; as a change-event handler the first argument is the event.
    const stop = keepLap === true ? null : suggestedStop($("driver").value);
    if (stop) $("lap").value = stop.ask;
    else if (raceContext().race?.strategy_available && keepLap !== true) {
      const suggestion = await api(`/api/decision-default?${new URLSearchParams({session_id: $("race").value, driver: $("driver").value})}`);
      if (sequence !== state.sequence) return;
      if (suggestion.lap != null) $("lap").value = suggestion.lap;
    }
    if (!state.history?.drivers?.length) renderRaceTyres();
    $("lap").max = Math.max(1, Math.max(...state.rows.map(r => r.lap)) - 1);
    $("lap").value = Math.min(Number($("lap").value), Number($("lap").max));
    await updateLap();
  } catch (e) { if (sequence === state.sequence) { updateControls(); notify(failText(e, '這位車手不能選，請換一位'), true); } }
}
// 假設的狀況只能從下一圈開始，結束不能比開始早；超出範圍就改成最接近的圈數。
function fitScenario() {
  const start = $("sc-start"), end = $("sc-end");
  const fit = (el, min) => { el.min = min; el.value = Math.max(min, Math.min(Number(el.max), Math.round(Number(el.value)) || min)); };
  fit(start, Number($("lap").value) + 1);
  fit(end, Number(start.value));
}
async function updateLap() {
  state.ready = false;
  clearRace(); const sequence = ++state.sequence;
  text("pace", "—");
  const request = payload(); text("lap-label", `第 ${request.as_of_lap} 圈`);
  $("lap-number").max = $("lap").max; $("lap-number").value = request.as_of_lap;
  $("sc-start").value = request.as_of_lap + 1; $("sc-end").value = Math.min(request.as_of_lap + 3, Number($("lap").max) + 1);
  $("sc-start").max = Number($("lap").max) + 1; $("sc-end").max = Number($("lap").max) + 1;
  fitScenario();
  drawChart(); renderStints(); renderLapStops(); installPlayback();
  state.outlookReady = loadOutlook();
  if (state.unsupported) {
    // Replay only: whole-race tools fail closed for this session.
    setRaceTag('這場只能看比賽', state.unsupported);
    renderActualOrder(); updateControls(); return;
  }
  try {
    const result = await api(`/api/state?${new URLSearchParams({session_id: request.session_id, driver: request.driver, as_of_lap: request.as_of_lap})}`);
    if (sequence !== state.sequence) return;
    const data = result.data?.state || result.data;
    renderState(data);
    state.ready = true; renderActualOrder(); updateControls();
    // 整場模擬不論哪一場都標同一句盲測結果；這一場的假設放在滑鼠提示。
    const label = data.strategy_reliability;
    setRaceTag(''); setWholeRaceLabel(label?.label, [label?.simple_label, data.strategy_note].filter(Boolean).join('。'));
  } catch (e) { if (sequence === state.sequence) { state.ready = false; updateControls(); text("pace", "—"); notify(failText(e, '這一圈不能選，請換一圈'), true); } }
}
function renderRaceTyres() {
  // Every compound any car used in this race (from the recorded laps), so intermediates/wets appear only when really used.
  const target = $("race-tyres"); if (!target) return;
  const cars = state.history?.drivers || [];
  const usage = {};
  for (const car of cars) for (const lap of car.laps || []) { const c = String(lap.compound || '').toUpperCase(); if (!TYRE_NAMES[c]) continue; (usage[c] ||= {laps: 0, drivers: new Set()}).laps++; usage[c].drivers.add(car.driver); }
  if (!cars.length) for (const r of state.rows) { const c = String(r.compound || '').toUpperCase(); if (TYRE_NAMES[c]) (usage[c] ||= {laps: 0, drivers: new Set([$("driver").value])}).laps++; }
  const used = TYRE_ORDER.filter(c => usage[c]);
  target.innerHTML = used.length ? used.map(c => `<span class="tyre-chip tyre-${c.toLowerCase()}${RAIN_TYRES.has(c) ? ' is-rain' : ''}" title="${usage[c].drivers.size} 位車手、共 ${usage[c].laps} 圈"><i></i>${TYRE_NAMES[c]}${RAIN_TYRES.has(c) ? `<small>${usage[c].drivers.size} 位車手</small>` : ''}</span>`).join('') : '—';
}
function drawChart() {
  const width = 400, height = 190, left = 43, right = 14, top = 15, bottom = 28;
  const timed = state.rows.filter(r => Number.isFinite(r.lap_time_s)), historical = timed.filter(r => mayShow(r.lap));
  if (!historical.length) { $("chart").textContent = "—"; return; }
  // Intermediate / full-wet laps are never "clean" (dry-model scope) but are still shown, as hollow green/blue dots.
  const rainLaps = historical.filter(r => RAIN_TYRES.has(r.compound) && !r.pit_in && !r.pit_out && (r.track_status == null || String(r.track_status) === '1'));
  const values = [...historical.filter(r => r.clean).map(r => r.lap_time_s), ...rainLaps.map(r => r.lap_time_s)];
  if (!values.length) { $("chart").textContent = "—"; return; }
  let low = Math.floor(Math.min(...values) - 1), high = Math.ceil(Math.max(...values) + 1);
  if (high <= low) high = low + 5;
  const maxLap = Math.max(...timed.map(r => r.lap));
  const x = lap => left + (lap - 1) / Math.max(maxLap - 1, 1) * (width - left - right);
  const y = seconds => top + (high - seconds) / (high - low) * (height - top - bottom);
  const cutoff = Number($("lap").value), cutoffX = x(cutoff);
  let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="每圈秒數，單位秒">`;
  for (let n = 0; n <= 4; n++) {
    const v = low + (high-low)*n/4, yy = y(v);
    svg += `<line x1="${left}" x2="${width-right}" y1="${yy}" y2="${yy}" stroke="#2a3240" stroke-dasharray="3 4"/><text x="${left-8}" y="${yy+3}" text-anchor="end">${v.toFixed(0)}s</text>`;
  }
  for (let lap = 1; lap <= maxLap; lap += Math.max(1, Math.floor(maxLap/5))) svg += `<text x="${x(lap)}" y="${height-7}" text-anchor="middle">${lap} 圈</text>`;
  svg += `<rect x="${cutoffX}" y="${top}" width="${width-right-cutoffX}" height="${height-top-bottom}" fill="#0a0d13" opacity=".65"/>`;
  const clean = historical.filter(r => r.clean && r.lap_time_s >= low && r.lap_time_s <= high);
  // Gaps stay gaps: never draw across missing or excluded laps.
  for (let i = 1; i < clean.length; i++) {
    const a = clean[i-1], b = clean[i]; if (b.lap-a.lap !== 1) continue;
    svg += `<line x1="${x(a.lap)}" y1="${y(a.lap_time_s)}" x2="${x(b.lap)}" y2="${y(b.lap_time_s)}" stroke="#94a3b8" opacity="${b.lap <= cutoff ? 1 : .28}" stroke-width="1.6"/>`;
  }
  clean.forEach(r => { svg += `<circle cx="${x(r.lap)}" cy="${y(r.lap_time_s)}" r="2" fill="${TYRE_DOTS[r.compound] || TYRE_DOTS.HARD}" opacity="${r.lap <= cutoff ? .9 : .25}"><title>第 ${r.lap} 圈：${fmt(r.lap_time_s)} 秒 · ${TYRE_NAMES[r.compound] || r.compound}</title></circle>`; });
  rainLaps.filter(r => r.lap_time_s >= low && r.lap_time_s <= high).forEach(r => { svg += `<circle cx="${x(r.lap)}" cy="${y(r.lap_time_s)}" r="2.6" fill="none" stroke="${TYRE_DOTS[r.compound]}" stroke-width="1.4" opacity="${r.lap <= cutoff ? .95 : .3}"><title>第 ${r.lap} 圈：${fmt(r.lap_time_s)} 秒 · ${TYRE_NAMES[r.compound]}</title></circle>`; });
  svg += `<line x1="${cutoffX}" x2="${cutoffX}" y1="${top}" y2="${height-bottom}" stroke="#e10600" stroke-dasharray="2 4" opacity=".65"/><text x="${Math.min(cutoffX+5,width-100)}" y="${top+9}" fill="#e10600">目前第 ${cutoff} 圈</text></svg>`;
  $("chart").innerHTML = svg;
}
// 測試紀錄：把比賽、車手、圈數和假設的狀況改回當時的樣子。這場不在了，或中途被改掉，就回傳 false。
async function openScreen(saved) {
  if (!state.races.some(r => r.session_id === saved.race)) return false;
  $("race").value = saved.race; state.preferred = {driver: saved.driver, lap: saved.lap};
  await loadRace();
  if ($("race").value !== saved.race || $("driver").value !== saved.driver || Number($("lap").value) !== saved.lap) return false;
  $("scenario").value = saved.scenario; $("sc-start").value = saved.sc_start; $("sc-end").value = saved.sc_end; fitScenario();
  $("scenario").dispatchEvent(new Event('change'));  // 其他分頁的舊結果一起作廢
  return true;
}
window.pitwallApp = {openScreen, settling: () => state.settling > 0};
function metric(label, value) { return `<div class="metric"><span>${escapeHTML(label)}</span><strong>${escapeHTML(value)}</strong></div>`; }
async function loadMetrics() {
  try {
    const result = await api("/api/evaluation");
    renderScorecard(result.blind_test);
    const summary = result.reports?.prototype_summary, field = result.reports?.field_backtest?.test_2025?.simulated;
    let html = '';
    if (field) html += metric("完賽時間平均差", `${fmt(field.mae_race_time_s, 1)} 秒`) + metric("完賽名次平均差", `${fmt(field.mae_positions)} 名`);
    if (summary?.decision_mae_s != null) html += metric("每圈時間平均差", `${fmt(summary.decision_mae_s)} 秒`);
    setSource('metrics-source', [field && `<span title="reports/field_backtest.json">完賽時間、名次：拿 2025 年路面乾的比賽，從 ${field.cases ?? '—'} 個時間點重跑，名次對照 F1 官方賽果</span>`,
      summary?.decision_mae_s != null && '<span title="reports/ml_evaluation.json">每圈時間：系統猜的秒數，對照 2025 年真正的每圈時間</span>'].filter(Boolean).join('；'));
    $("metrics").innerHTML = html ? `<p class="warn">先把當年真正的進站和 Safety Car 告訴系統，再重跑一次，看結果差多少。這不代表系統能預測比賽。</p>${html}` : '<div class="empty">沒有資料</div>';
  } catch(e) { renderScorecard(null); $("metrics").innerHTML = '<div class="empty">沒有資料</div>'; }
}
const SCORE_TITLES = {rejoin: '現在進站會排第幾', rival_pit: '對手 5 圈內會不會進站', undercut: '先進站能不能超過前車', race_order: '整場名次'};
const VERDICTS = {advantage: ['比簡單算法準', 'up'], not_confirmed: ['比較準，但還不能確定', ''], no_advantage: ['沒有比較準', 'down']};
function renderScorecard(card) {
  const days = [...new Set([card?.created_at_utc, card?.holdout_scored_at_utc].map(at => new Date(at ?? NaN)).filter(at => !Number.isNaN(at.getTime())).map(at => at.toLocaleDateString('zh-TW', {timeZone: 'Asia/Taipei'})))].join('、');
  setSource('score-source', card ? `<span title="reports/blind/BLIND_TEST.md、final_test_2026.json">我們自己做的測試${days && `（${days}）`}；真正的結果取自每圈時間紀錄，整場名次用 F1 官方賽果</span>` : '');
  if (!card) { $('scorecard').innerHTML = '<div class="empty">沒有資料</div>'; return; }
  const value = (row, v) => v == null ? '—' : ['rejoin', 'race_order'].includes(row.question) ? `${fmt(v)} 名` : fmt(v, 3);
  // Races scored once, after everything was fixed; one of them can have no stop that counts.
  const last = card.rows.find(r => r.question === 'rejoin')?.holdout, fresh = (card.holdout_races || []).filter(r => r.included);
  const names = races => races.map(r => (TRACK_LABELS[r.session_id.split('_')[1]] || r.session_id).replace(/站.*$/, '')).join('、'), none = fresh.filter(r => r.stops === 0);
  $('scorecard').innerHTML = `<p>拿系統沒學過的 2025–2026 比賽考它，只給當時看得到的資料，再對照真正的結果。</p><p>數字越小越準。寫「名」的是平均猜差幾名；沒寫的是誤差分數，0 分代表全對。</p><p>簡單算法：不用這套系統，照固定方式猜，例如進站一律多花 23 秒、名次都不變。</p><table class="mc-table"><thead><tr><th>問題</th><th>系統</th><th>簡單算法</th><th>次數</th><th>結果</th></tr></thead><tbody>`
    + card.rows.map(r => `<tr><td>${SCORE_TITLES[r.question] || escapeHTML(r.title)}</td><td>${value(r, r.pooled?.system)}</td><td>${value(r, r.pooled?.simple_rule)}</td><td>${r.pooled?.cases ?? '—'}</td><td class="${VERDICTS[r.verdict]?.[1] || ''}">${VERDICTS[r.verdict]?.[0] || '—'}</td></tr>`).join('')
    + `</tbody></table>${last && fresh.length ? `<p class="warn">最後用 ${fresh.length} 場全新的比賽來考（2026 ${escapeHTML(names(fresh))}）：進站後的名次平均差 ${fmt(last.system)} 名，簡單算法差 ${fmt(last.simple_rule)} 名。能算的只有 ${last.cases} 次進站${none.length ? `（${escapeHTML(names(none))}的進站都受 Safety Car 影響，沒有算）` : ''}，太少，所以還不能確定。</p>` : ''}`;
}

// ---------------------------------------------------------------- events
$("race").addEventListener("change", () => loadRace());
$("driver").addEventListener("change", () => { saveSelection(); return loadDriver(); });
$("lap").addEventListener("input", () => { stopPlayback(); return updateLap(); });
$("lap-number").addEventListener("change",()=>{ const value=Number($("lap-number").value); $("lap").value=Math.max(1,Math.min(Number($("lap").max),Number.isFinite(value)?Math.round(value):1)); $("lap").dispatchEvent(new Event("input")); });
$("lap-stops").addEventListener("click", event => { const lap = event.target.closest("[data-lap]")?.dataset.lap; if (lap) { $("lap").value = lap; $("lap").dispatchEvent(new Event("input")); } });
$("reveal").addEventListener("click", reveal);
$("scenario").addEventListener("change", updateControls);
["sc-start", "sc-end"].forEach(id => $(id).addEventListener("change", fitScenario));
const togglePlayback = () => {
  if (window.raceScene?.getPlaybackState()?.playing) stopPlayback();
  else window.raceScene?.play();
  updateControls();
};
$("scene-motion").onclick = () => {
  togglePlayback();
};
$("playback-speed").addEventListener("change",()=>window.raceScene?.setSpeed(Number($("playback-speed").value)));
$("playback-time").addEventListener("input",()=>{const time=Number($("playback-time").value); stopPlayback(); window.raceScene?.seek(time);});
$("playback-next-pit").addEventListener("click",()=>{ const next=state.playback?.next_pit_s; if(next != null) { stopPlayback(); window.raceScene?.seek(Math.max(0,next-3)); } });
(async()=>{
  try {
    const result = await api("/api/races");
    state.races = Array.isArray(result.data) ? result.data : result.data?.races || result.races || [];
    if(!state.races.length) throw Error("沒有比賽資料");
    // Newest season first, each season in calendar (round) order, one group per season.
    state.races.sort((a,b)=>(b.season-a.season)||((a.round ?? 99)-(b.round ?? 99))||String(a.race).localeCompare(String(b.race)));
    // Keep validation for the default selection; show only year and station in the menu.
    const validated = r => isSupported(r) && r.supported !== false && r.strategy_mode !== 'experimental';
    const option = r => `<option value="${escapeHTML(r.session_id)}">${escapeHTML(raceLabel(r).replace(/（[^）]*）/g, '').trim())}</option>`;
    $("race").innerHTML=[...new Set(state.races.map(r=>r.season))].map(season=>{ const group=state.races.filter(r=>r.season===season);
      return `<optgroup label="${escapeHTML(`${season} 年`)}">${group.map(option).join('')}</optgroup>`; }).join('');
    // Open on the newest validated dry race, not an experimental 2026 one.
    $("race").value = (state.races.find(validated) || state.races.find(isSupported) || state.races[0]).session_id;
    // After a refresh, reopen the race (and driver) that was selected before.
    const saved = savedSelection();
    if (saved?.race && state.races.some(r => r.session_id === saved.race)) { $("race").value = saved.race; if (saved.driver) state.preferred = {driver: saved.driver}; }
    await loadMetrics(); await loadRace();
  } catch(e) { notify('讀不到資料，請重新整理', true); }
  finally { settled(); }
})();
