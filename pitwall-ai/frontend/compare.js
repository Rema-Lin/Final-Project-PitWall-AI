"use strict";
// 即時比較：同一條賽道上的當年紀錄、你的模擬、系統模擬現在差多少，還有三個短期預測現在對了沒。
// 用 app.js 的共用函式（$、state、historyTimeline、tyreChanges…），排在 app.js 後面、own_plan.js 前面載入。
(function () {
  const NAMES = { real: "當年紀錄", own: "你的模擬", system: "系統模擬" }, SHORT = { real: "當年", own: "你的", system: "系統" };
  const COLORS = { own: "#2fe0c0", system: "#b78bff" };
  const TIE_S = 10;  // 和「對答案」同一個標準：跑到終點差不到 10 秒，分不出誰快
  let shown = null, last = null, drawn = null, drawnAt = 0, noted = null;  // drawn、noted：上次畫的內容，null 表示要重畫

  const lapOf = s => s.progress_to ?? s.lap;
  const lapEnds = segments => Object.fromEntries(segments.filter(s => s.kind === "lap").map(s => [lapOf(s), s.end_time_s]));

  // ---------------------------------------------------------------- 模擬車
  // 每一圈跑完時，這台車在它自己的模擬裡排第幾。
  function positionsByLap(field) {
    const mine = lapEnds(field.cars.find(c => c.driver === field.selected_driver).segments);
    const others = field.cars.filter(c => c.driver !== field.selected_driver).map(c => lapEnds(c.segments));
    return Object.fromEntries(Object.entries(mine).map(([lap, end]) => [lap, 1 + others.filter(ends => ends[lap] < end).length]));
  }
  // 模擬誤差：用當年的換法重跑，每一圈比真實慢幾秒（負數是快幾秒）。
  // 換胎那一圈，真實的線在維修區裡、模擬的不是，不能直接相減，取前後兩圈的平均。
  function simulatorError(byLap, stops, cutoff, real) {
    if (!(byLap?.length > 1) || real[cutoff] == null || real[cutoff + 1] == null) return null;
    const error = { [cutoff]: 0 };
    for (let k = 1; k < byLap.length && real[cutoff + k] != null; k++) error[cutoff + k] = byLap[k] - (real[cutoff + k] - real[cutoff]);
    for (const { lap } of stops) if (lap > cutoff && error[lap] != null && error[lap + 1] != null) error[lap] = (error[lap - 1] + error[lap + 1]) / 2;
    return error;
  }
  // 扣掉同一圈的模擬誤差後，和當年一樣的換法會跟真實的車跑在一起；剩下的差距才是換法造成的。
  function correct(segments, error) {
    const laps = Object.keys(error).map(Number), first = Math.min(...laps), end = Math.max(...laps);
    const at = lap => error[Math.max(first, Math.min(end, lap))];
    const moved = segments.map(s => {
      const start = s.start_time_s - at(s.kind === "pit" ? s.lap : s.progress_from ?? s.lap - 1), stop = s.end_time_s - at(s.kind === "pit" ? s.lap : lapOf(s));
      return { ...s, start_time_s: start, end_time_s: stop, duration_s: stop - start };
    });
    return moved.every(s => s.duration_s > 0) ? moved : null;
  }

  // 當年每一圈跑完的時間，和 3D 重播同一個時鐘。
  let clockOf = {};
  const zero = () => {
    if (clockOf.history !== state.history) clockOf = { history: state.history, t0: historyTimeline($("driver").value)?.t0 ?? 0 };
    return clockOf.t0;
  };
  const realEnd = (driver, lap) => { const end = historyCar(driver)?.laps?.find(r => r.lap === lap)?.lap_end_s; return Number.isFinite(end) ? end - zero() : null; };

  // main：主車；others：疊上去的模擬車；runs：各自的整場模擬；strategy：「對答案」的比較（還沒按就沒有）。
  function build({ main, others, runs, strategy }) {
    const cutoff = Number($("lap").value), me = $("driver").value, offset = main === "real" ? 0 : runs[main].race_elapsed_at_t0_s;
    const cars = others.map(kind => {
      const field = runs[kind], car = field.cars.find(c => c.driver === field.selected_driver), shift = field.race_elapsed_at_t0_s - offset;
      const segments = car.segments.map(s => ({ ...s, start_time_s: s.start_time_s + shift, end_time_s: s.end_time_s + shift }));
      return { key: kind, name: NAMES[kind], color: COLORS[kind], segments, positions: positionsByLap(field), finish_position: car.finish_position, retired_after_lap: car.retired_after_lap,
        from_s: segments.find(s => s.kind === "lap" && lapOf(s) === cutoff)?.end_time_s ?? segments[0]?.start_time_s ?? 0 };
    }).filter(c => c.segments.every(s => Number.isFinite(s.start_time_s)));
    let error = null;
    if (main === "real" && strategy?.actual) {
      const real = Object.fromEntries((historyCar(me)?.laps || []).map(r => [r.lap, realEnd(me, r.lap)]));
      error = simulatorError(strategy.actual.simulated_by_lap_s, strategy.actual.stops || [], cutoff, real);
      const fixed = error && cars.map(c => correct(c.segments, error));
      if (fixed?.every(Boolean)) cars.forEach((c, i) => {
        // 扣掉誤差後，名次也跟賽道上真實的車比，才和畫面一致。
        const ends = lapEnds(fixed[i]), rivals = state.history.drivers.filter(d => d.driver !== me);
        c.segments = fixed[i];
        c.positions = Object.fromEntries(Object.entries(ends).map(([lap, end]) => [lap, 1 + rivals.filter(d => (realEnd(d.driver, Number(lap)) ?? Infinity) < end - .0005).length]));
        c.finish_position = c.positions[Math.max(...Object.keys(ends).map(Number))];
      }); else error = null;
    }
    // 決策圈之後的進站時間，用來看現在誰多進了一次站。
    const pits = segments => segments.filter(s => s.kind === "pit" && s.lap > cutoff).map(s => s.start_time_s);
    const mainCar = main === "real" ? historyTimeline(me)?.cars.find(c => c.driver === me) : runs[main].cars.find(c => c.driver === runs[main].selected_driver);
    const stops = { before: tyreChanges(me).some(s => s.lap <= cutoff), main: pits(mainCar?.segments || []), ...Object.fromEntries(cars.map(c => [c.key, pits(c.segments)])) };
    shown = { main, error, strategy, stops, ghosts: cars.length, review: shown?.review };
    drawn = noted = null; drawnAt = 0;  // 換了車就馬上重畫
    return cars;
  }

  // ---------------------------------------------------------------- 短期預測：播放到那一刻才知道對不對
  const WAIT = { text: "還沒" };
  function rivalResult(car, now) {
    const from = car.after_lap ?? Number($("lap").value), stop = tyreChanges(car.driver).find(s => s.lap > from && s.lap <= from + 5);
    const at = realEnd(car.driver, stop ? stop.lap : from + 5), laps = historyCar(car.driver)?.laps || [];
    if (at == null) { const end = realEnd(car.driver, laps.at(-1)?.lap); return end != null && now >= end ? { text: "退賽，不算", at: end } : WAIT; }
    return now < at ? WAIT : { text: stop ? `第 ${stop.lap} 圈進站` : "沒進站", right: (car.probability >= .5) === !!stop, at };
  }
  function rejoinResult(guess, now) {
    const me = $("driver").value, lap = Number($("lap").value), asked = realEnd(me, lap), entered = realEnd(me, lap + 1), out = realEnd(me, lap + 2);
    if (entered == null || now < entered) return WAIT;
    if (!tyreChanges(me).some(s => s.lap === lap + 1)) return { text: "當年沒在這時進站" };
    if (out == null || now < out) return WAIT;
    const flags = (state.history?.race_control?.periods || []).filter(p => ["SC", "VSC", "RED"].includes(p.kind) && p.start_s - zero() < out && p.end_s - zero() > asked);
    if (flags.length) return { text: `有${EVENT_NAMES[flags[0].kind].replace(/^(?=[A-Z])/, " ")}，不算` };
    const place = 1 + state.history.drivers.filter(c => c.driver !== me && (realEnd(c.driver, lap + 2) ?? Infinity) < out).length;
    return { text: `第 ${place} 名`, right: place === guess };
  }
  function undercutResult(duel, now) {
    if (!shown?.review) return { text: "對答案後顯示" };
    // 我方沒先進站，下一圈就知道；有的話，等對手也換完胎、多跑一圈才知道。
    const found = shown.review.undercut?.attack, lap = Number($("lap").value), tried = found && found.status !== "not_tried";
    const answer = tried && tyreChanges(duel.driver).find(s => s.lap > lap), at = answer && answer.lap <= lap + 7 ? realEnd(duel.driver, answer.lap + 1) : realEnd($("driver").value, tried ? lap + 7 : lap + 1);
    if (at != null && now < at) return WAIT;
    return { text: !found || found.status === "not_tried" ? "當年沒先進站" : found.won == null ? "不算" : found.won ? "超過了" : "沒超過" };
  }
  function forecasts(now) {
    const o = state.outlook, rows = [];
    if (!o || o.blocked) return rows;
    if (o.rejoin?.available) rows.push({ name: "現在進站", guess: `第 ${o.rejoin.position} 名`, ...rejoinResult(o.rejoin.position, now) });
    for (const side of ["ahead", "behind"]) {
      const car = o.rival_stops?.[side];
      if (car?.status === "ok") rows.push({ name: `${car.driver} 5 圈內進站`, guess: percent(car.probability), driver: car.driver, ...rivalResult(car, now) });
    }
    const average = o.undercut?.attack && /\d+%/.exec(o.reliability?.undercut?.simple_label || "")?.[0];
    if (average) rows.push({ name: `先進站超過 ${o.undercut.attack.driver}`, guess: `平均 ${average}`, ...undercutResult(o.undercut.attack, now) });
    return rows;
  }
  // 被預測的對手，名牌上直接寫機率；揭曉後 90 秒內寫猜對還是猜錯。
  function noteCars(rows, now) {
    const asked = realEnd($("driver").value, Number($("lap").value)), notes = {};
    if (asked != null && now >= asked - .5) for (const r of rows) if (r.driver) {

      if (r.at == null) notes[r.driver] = `進站 ${r.guess}`;
      else if (now < r.at + 90 && r.right != null) notes[r.driver] = r.right ? "猜對 ✓" : "猜錯 ✗";
    }
    const key = JSON.stringify(notes);
    if (key !== noted) { noted = key; window.raceScene.setNotes?.(notes); }
  }

  // ---------------------------------------------------------------- 3D 畫面右上角的面板
  const gapText = s => s == null ? "—" : Math.abs(s) < .05 ? "一樣" : `${s > 0 ? "快" : "慢"} ${Math.abs(s).toFixed(1)} 秒`;
  const tyreText = c => c.phase && c.phase !== "track" ? "進站中" : TYRE_NAMES[c.compound] ? `${TYRE_NAMES[c.compound]} ${c.tyre_age ?? "—"} 圈` : "—";
  function caption(info) {
    const { main, error, strategy } = shown;
    if (main !== "real") return "其他車也是模擬的";
    if (!strategy) return "事前猜的，還沒扣掉模擬誤差";
    if (strategy.reasons?.length) return `這場不能比：${strategy.reasons.join("；")}`;
    if (!error) return "差距裡有模擬誤差";
    const laps = Object.keys(error).map(Number), now = error[Math.max(Math.min(...laps), Math.min(Math.max(...laps), Math.floor((info.selected?.progress ?? 0) + 1e-9)))];
    return `模擬誤差 ${Math.abs(now).toFixed(1)} 秒，已扣掉`;
  }
  // 途中只說誰還沒進站（差距還會變）；兩台都到終點才下結論。
  function gapNote(g, info, close) {
    if (g.finished && info.selected?.finished) return close && Math.abs(g.gap_s) < TIE_S && Math.abs(g.gap_s) >= .05 ? "分不出誰快" : "";
    const { before, main, [g.key]: own = [] } = shown.stops, done = list => list.filter(at => at <= info.time_s).length;
    const mine = done(own), theirs = done(main);
    if (mine === theirs) return "";
    if (!before && !Math.min(mine, theirs)) return `${mine ? SHORT[shown.main] : SHORT[g.key]}還沒進站`;
    return mine > theirs ? `多進站 ${mine - theirs} 次` : `少進站 ${theirs - mine} 次`;
  }
  function carsTable(info) {
    if (!shown?.ghosts || !info.ghosts) return "";
    const s = info.selected, close = shown.error && !shown.strategy.reasons?.length;
    const row = (name, color, position, car, gap) => `<tr><td><i style="background:${escapeHTML(color)}"></i>${name}</td><td>${position ? `第 ${position} 名` : "—"}</td><td>${escapeHTML(tyreText(car))}</td><td>${gap}</td></tr>`;
    const mine = info.standings?.find(r => r.selected);
    return `<table><thead><tr><th>我方車</th><th>名次</th><th>輪胎</th><th>和${SHORT[shown.main]}比</th></tr></thead><tbody>`
      + row(NAMES[shown.main], shown.main === "real" ? teamColor($("driver").value) : COLORS[shown.main], mine?.out ? null : info.position, mine?.out || !s ? {} : s, mine?.out ? "退賽" : "—")
      + info.ghosts.map(g => row(g.name, g.color, g.out ? null : g.position, g.out ? {} : g, g.out ? "退賽" : `<b class="${!(Math.abs(g.gap_s) >= .05) ? "" : g.gap_s > 0 ? "up" : "down"}">${gapText(g.gap_s)}</b>${(note => note && `<small>${note}</small>`)(gapNote(g, info, close))}`)).join("")
      + `</tbody></table><p>${escapeHTML(caption(info))}</p>`;
  }
  function frame(info) {
    last = info;
    // 播放中每秒更新 5 次，數字才看得清楚。
    const at = performance.now();
    if (info.playing && at - drawnAt < 200) return;
    drawnAt = at;
    const rows = info.historical ? forecasts(info.time_s) : [];
    noteCars(rows, info.time_s);
    const cars = info.ghosts?.length ? carsTable(info) : "";
    const html = cars + (rows.length ? `<table><thead><tr><th>第 ${escapeHTML($("lap").value)} 圈的預測</th><th>猜</th><th>當年</th></tr></thead><tbody>${rows.map(r =>
      `<tr><td>${escapeHTML(r.name)}</td><td>${escapeHTML(r.guess)}</td><td class="${r.right === true ? "up" : r.right === false ? "down" : ""}">${escapeHTML(r.text)}${r.right == null ? "" : r.right ? " ✓" : " ✗"}</td></tr>`).join("")}</tbody></table>` : "");
    if (html === drawn) return;
    drawn = html;
    $("live-compare-body").innerHTML = html; $("live-compare").hidden = !html;
  }

  window.pitwallCompare = {
    NAMES, SHORT, COLORS, build, frame,
    clear() { shown = drawn = noted = null; this.refresh(); },
    // 「對答案」的短期結果；預測或結果換了但畫面停著時，也要重畫。
    review(data) { shown = { main: "real", ghosts: 0, ...shown, review: data }; this.refresh(); },
    refresh() { drawnAt = 0; if (last) frame({ ...last, playing: false }); },
  };
})();
