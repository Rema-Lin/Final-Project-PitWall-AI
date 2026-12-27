"use strict";
// 策略分頁的「自己換胎」：先只看當時的資料模擬，再和系統、當年的換法並排；3D 賽道上同時跑給你看。
// 用 app.js 的共用函式（$、state、api、payload…）和 compare.js 的模擬車，所以要排在它們後面載入。
(function () {
  let own = null, review = null, showing = "real", sequence = 0, busy = false, sent = false;
  const kept = new Map();  // 同一場、同一位車手算過的結果，切換 3D 或換圈再回來時不用重算
  let keptFor = "";

  const form = () => [1, 2].flatMap(n => $(`own-tyre-${n}`).value ? [{ lap: Number($(`own-lap-${n}`).value), compound: $(`own-tyre-${n}`).value }] : []);
  function fill(stops) {
    [1, 2].forEach(n => { const stop = stops[n - 1]; $(`own-tyre-${n}`).value = stop?.compound || ""; if (stop) $(`own-lap-${n}`).value = stop.lap; });
    dimLaps();
  }
  const dimLaps = () => [1, 2].forEach(n => { $(`own-lap-${n}`).disabled = !$(`own-tyre-${n}`).value; });

  // hindsight：放進當年真正的對手、Safety Car 和退賽；沒有按過「對答案」就不能用。
  const requestOf = (stops, hindsight) => ({ ...payload(), stops, hindsight });
  async function simulate(stops, hindsight) {
    const request = requestOf(stops, hindsight), key = JSON.stringify(request);
    if (!kept.has(key)) {
      // 伺服器一次只算一個：回來之前，會再送出計算的按鈕都先停用。
      sent = true; updateControls();
      try { kept.set(key, (await api("/api/plan", request)).data); }
      finally { sent = false; updateControls(); }
    }
    return kept.get(key);
  }

  function answer(position, rows) {
    text("own-answer", position ? `約第 ${position} 名` : "");
    $("own-answer").hidden = !position;
    text("own-brief", position ? `完賽名次，只看第 ${$("lap").value} 圈為止的資料` : "");
    setDetail("own", rows); $("own-more").hidden = !position;
  }

  // ---------------------------------------------------------------- 3D 賽道上顯示哪幾台我方車
  // 第一台是主車，決定其他車、名次欄和時間軸；後面的是半透明的模擬車，同一個時鐘一起跑。
  const wanted = new Set(), wantAll = () => { for (const kind of ["real", "own", "system"]) wanted.add(kind); };
  wantAll();
  const available = () => ["real", own && (own.position || review) && "own", review?.available && "system"].filter(Boolean);
  const onTrack = () => { const list = available().filter(kind => wanted.has(kind)); return list.length ? list : ["real"]; };
  function sources() {
    const list = available(), on = onTrack(), { NAMES, COLORS } = window.pitwallCompare;
    $("replay-source").innerHTML = list.map(kind => `<button type="button" data-kind="${kind}" aria-pressed="${on.includes(kind)}"><i style="background:${escapeHTML(COLORS[kind] || teamColor($("driver").value))}"></i>${NAMES[kind]}</button>`).join("");
    $("replay-source").hidden = list.length < 2;
  }
  function load(kind, field, hindsight) {
    showing = kind;
    state.blindReplay = kind !== "real" && !hindsight;  // 還沒對答案時，名次欄不顯示後來真正的天氣
    if (kind === "real") installPlayback();
    else {
      stopPlayback(); state.towerKey = "";
      window.raceScene.loadPlayback({ ...raceContext(), field, onFrame: playbackFrame });
      window.raceScene.setSpeed(Number($("playback-speed").value));
    }
  }
  // 照現在的選擇重畫。比賽停在同一個時間、播放中就繼續播，才好比較。restart：從決定的那一刻開始播。
  async function draw(restart = false) {
    const token = sequence, hindsight = !!review, runs = {};
    for (const kind of onTrack()) if (kind !== "real") {
      try { runs[kind] = (await simulate(kind === "own" ? own.stops : review.system.stops, hindsight)).timeline; }
      catch (e) { wanted.delete(kind); if (token === sequence) notify(failText(e, `${window.pitwallCompare.NAMES[kind]}沒辦法在 3D 播放`), true); }
      if (token !== sequence) return;
    }
    const [main, ...others] = onTrack(), scene = window.raceScene, before = scene.getPlaybackState();
    const reload = main !== "real" || showing !== "real";
    if (reload) load(main, runs[main], hindsight);
    const cars = window.pitwallCompare.build({ main, others, runs, strategy: review });
    scene.setGhosts(cars, window.pitwallCompare.SHORT[main]);
    const now = scene.getPlaybackState();
    if (restart) { scene.seek(main === "real" ? state.decisionAt : 0); scene.play(); }
    else if (reload) {
      if (Number.isFinite(before.race_time_s) && Number.isFinite(now.race_time_s)) scene.seek(Math.max(0, before.race_time_s - now.race_time_s + now.time_s));
      if (before.playing) scene.play();
    }
    if (main === "real") renderRealPitMarks(historyTimeline($("driver").value), cars);
    else renderPitMarks(runs[main].cars.find(c => c.driver === runs[main].selected_driver)?.segments, cars);
    sources();
  }
  // 點一下顯示、再點一下收起來，至少留一台。
  function toggle(kind) {
    if (sent) return;
    const on = onTrack();
    if (!on.includes(kind)) wanted.add(kind);
    else if (on.length > 1) wanted.delete(kind);
    else return;
    return draw();
  }

  // ---------------------------------------------------------------- 模擬自己的換法
  // 輪胎用太多圈時，直接說哪種胎、上限幾圈，才知道怎麼改。
  function refused(e) {
    const [, tyre, laps, limit] = /unsupported_tyre_age: (\w+) total age (\d+) exceeds model limit (\d+)/.exec(e.raw || "") || [];
    if (!TYRE_NAMES[tyre]) return failText(e, "這樣換沒辦法模擬，請改一下圈數或輪胎");
    return `${TYRE_NAMES[tyre]}要跑 ${laps} 圈，系統最多只能算 ${limit} 圈。請改圈數，或再加一次換胎。`;
  }
  async function run() {
    if ($("own-run").disabled) return;
    const stops = form(), last = Number($("own-lap-1").max), first = Number($("lap").value);
    if (stops.some(s => !Number.isInteger(s.lap) || s.lap < first || s.lap > last)) { notify(`換胎圈數請填 ${first} 到 ${last}`, true); return; }
    const token = ++sequence, clock = window.pitwallRecords?.clock("own-run", "模擬中…");
    busy = true; own = null; review = null; answer(null, []);
    $("real-strategy").hidden = true; $("reveal").hidden = false; updateControls();
    try {
      const data = await simulate(stops, false);
      if (token !== sequence) return;
      own = { stops, position: data.selected.position };
      answer(own.position, [["完賽時間", `從這一圈起 ${timeText(data.selected.race_time_from_cutoff_s)}`], ["卡在車後", `多花 ${fmt(data.selected.traffic_loss_s, 1)} 秒`]]);
      wanted.add("own");
      await draw(true);
    } catch (e) {
      if (token !== sequence) return;
      // 有車落後太多圈時不能事前模擬，但換法本身沒問題，對答案時仍然可以比。
      if (/落後太多圈/.test(e.message)) { own = { stops }; text("own-brief", "有車落後太多圈，現在不能先模擬。按「對答案」還是可以比較。"); }
      else notify(refused(e), true);
      await draw();
    } finally {
      clock?.stop();
      if (token === sequence) { busy = false; text("own-run", "模擬"); updateControls(); }
    }
  }
  // 改了圈數或輪胎，舊的模擬就不算了。
  function edited() {
    dimLaps();
    if (!own && !busy) return;
    ++sequence; busy = false; own = null; answer(null, []); text("own-run", "模擬");
    updateControls();
    return draw();
  }

  // ---------------------------------------------------------------- 給 app.js 用
  // 換比賽、車手或圈數：3D 已經由 installPlayback 換回當年紀錄。
  function reset() {
    ++sequence; own = review = null; showing = "real"; busy = false; wantAll(); state.blindReplay = false;
    if (keptFor !== nowChosen()) { kept.clear(); keptFor = nowChosen(); }
    window.pitwallCompare.clear();
    const lap = Number($("lap").value), last = Math.max(lap, Number(raceContext().race?.total_laps || 57) - 1);
    [1, 2].forEach(n => { $(`own-lap-${n}`).min = lap; $(`own-lap-${n}`).max = last; });
    // 剩很多圈時一套輪胎撐不完，先填兩次換胎。
    const left = last + 1 - lap, twice = left > 28;
    $("own-lap-1").value = Math.min(lap + 1, last); $("own-lap-2").value = Math.min(last, Math.round(lap + 1 + .55 * (left - 1)));
    $("own-tyre-1").value = !twice && state.rows.find(r => r.lap === lap)?.compound === "HARD" ? "MEDIUM" : "HARD"; $("own-tyre-2").value = twice ? "MEDIUM" : "";
    dimLaps(); answer(null, []); text("own-run", "模擬"); sources();
  }
  // 對答案之後：模擬改放進當年真正的賽況，和表格一致，三台一起跑。還原測試紀錄時不重算，先只放當年紀錄，要看再點。
  // 回到按過「對答案」的圈也不重算，算過的模擬車直接放回來。
  function revealed(strategy, restored = "") {
    ++sequence; review = strategy;
    if (strategy?.own) {
      const { stops, expected } = strategy.own;
      fill(stops);
      if (!own) answer(expected?.position, [["完賽時間", expected && `從這一圈起 ${timeText(expected.simulated_s)}`]]);
      own = { stops, position: expected?.position };
    }
    const done = stops => restored === "kept" && !!stops && kept.has(JSON.stringify(requestOf(stops, true)));
    if (restored) for (const [kind, stops] of [["own", own?.stops], ["system", strategy?.system?.stops]]) if (!done(stops)) wanted.delete(kind);
    sources();
    if (restored !== "kept") $("real-strategy").scrollIntoView?.({ block: "nearest" });
    return draw();
  }
  window.pitwallPlan = {
    reset, revealed, busy: () => busy || sent,
    query: () => own ? { own: own.stops.map(s => `${s.lap}-${s.compound}`).join(",") } : {},
    sync() { $("own-run").disabled = busy || sent || !state.ready || !state.outlook || !!state.outlook.blocked || state.revealing || !!state.unsupported; },
  };

  $("own-run").addEventListener("click", run);
  for (const id of ["own-lap-1", "own-tyre-1", "own-lap-2", "own-tyre-2"]) $(id).addEventListener("change", edited);
  $("replay-source").addEventListener("click", event => { const kind = event.target.closest("[data-kind]")?.dataset.kind; if (kind) return toggle(kind); });
  if (state.rows.length) reset();
})();
