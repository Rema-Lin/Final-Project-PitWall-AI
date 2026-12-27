"use strict";
// Small software 3D renderer: geographic ground plane + height, orthographic camera.
// Lap times drive a shared replay clock. Positions are a centre-line illustration, not GPS.
// Only the circuit outlines are surveyed coordinates. Pit buildings, grandstands, trees and
// landmarks are decorative and placed by distance along the outline (Bahrain: hand-placed).
(() => {
  const el = id => document.getElementById(id), canvas = el('circuit');
  const screenCtx = canvas.getContext('2d');
  let ctx = screenCtx;
  let points = [], lengths = [], total = 0, yaw = -.55, tilt = .72, zoom = 1.25;
  let width = 800, height = 420, drag = null, progress = 0, last = 0, raf = 0;
  const mini = el('minimap'), miniCtx = mini.getContext('2d');
  let miniVisible = false, miniWidth = 0, miniHeight = 0;
  let moving = false, visible = true, supported = true, driver = '—', compound = 'HARD';
  let surfaceOffset = 0, elevationRange = 0;
  const elevationData = fetch('/static/track_elevations.json').then(r => { if (!r.ok) throw Error('賽道高程資料載入失敗'); return r.json(); });
  let playback = null, playbackTime = 0, playbackSpeed = 10, onFrame = null;
  const UNKNOWN = {name: '沒有車隊資料', color: '#aab6c2', accent: '#5d6770', ui: '#aab6c2', number: '—'};
  let team = UNKNOWN, gridTeams = [];
  let follow = false, pan = [0, 0];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const TYRES = {SOFT: '#ff5348', MEDIUM: '#ffd34d', HARD: '#f1f3ef', INTERMEDIATE: '#4cc95c', WET: '#3b92ff'};
  const TYRE_NAMES = {SOFT: '軟胎', MEDIUM: '中性胎', HARD: '硬胎', INTERMEDIATE: '半雨胎', WET: '全雨胎'};
  const RAIN_TYRES = new Set(['INTERMEDIATE', 'WET']);
  // Track-only style: no sky/background art and no venue decoration (stands, buildings, trees, landmarks,
  // ground board). Set to true to bring the full venue scenery back.
  const SCENERY = false;
  const PLAIN_BG = '#13202a';
  const LIGHT = (() => { const v = [-.42, -.5, .76], n = Math.hypot(...v); return v.map(x => x / n); })();

  // ---------------------------------------------------------------- camera and colour helpers
  let cy = Math.cos(yaw), sy = Math.sin(yaw), ct = Math.cos(tilt), st = Math.sin(tilt), S = 1;
  function camera() { cy = Math.cos(yaw); sy = Math.sin(yaw); ct = Math.cos(tilt); st = Math.sin(tilt); S = Math.min(width / 1800, height / 1550) * zoom; }
  function project([x, z, h = 0]) {
    const X = x - pan[0], Z = z - pan[1], a = X * cy - Z * sy, b = X * sy + Z * cy;
    return [width / 2 + a * S, height * .51 + (b * st - (h + surfaceOffset) * ct) * S];
  }
  const depthOf = (x, z, h = 0) => (x * sy + z * cy) * ct + h * st;
  // Overview zoom: long circuits (Suzuka, Paul Ricard, Baku...) would run under the timing tower at the
  // usual zoom, so it shrinks (never grows) until the whole outline fits beside the tower.
  const BASE_ZOOM = 1.25;
  function fitZoom(y = yaw, t = tilt, cap = BASE_ZOOM) {
    if (!points.length || !(width > 0) || !(height > 0)) return cap;
    const c = Math.cos(y), s = Math.sin(y), sn = Math.sin(t);
    let a0 = Infinity, a1 = -Infinity, b0 = Infinity, b1 = -Infinity;
    for (const [x, z, h = 0] of points) { const a = x * c - z * s, b = (x * s + z * c) * sn - h * Math.cos(t); a0 = Math.min(a0, a); a1 = Math.max(a1, a); b0 = Math.min(b0, b); b1 = Math.max(b1, b); }
    const unit = Math.min(width / 1800, height / 1550), left = 28, pad = 28;
    const room = [(width / 2 - left) / -a0, (width / 2 - pad) / a1, (height * .51 - pad) / -b0, (height * .49 - pad) / b1].filter(v => v > 0 && Number.isFinite(v));
    return Math.max(.65, Math.min(cap, ...room.map(v => v / unit)));
  }
  const px = w => Math.max(1, w * S / .3);
  const rgbCache = new Map(), shadeCache = new Map();
  function rgb(hex) {
    let v = rgbCache.get(hex);
    if (!v) { let h = String(hex).replace('#', ''); if (h.length === 3) h = h.split('').map(c => c + c).join(''); const n = parseInt(h.slice(0, 6), 16) || 0; v = [n >> 16 & 255, n >> 8 & 255, n & 255]; rgbCache.set(hex, v); }
    return v;
  }
  function shade(hex, f) {
    const k = Math.round(f * 40), key = hex + '|' + k;
    let v = shadeCache.get(key);
    if (!v) { const [r, g, b] = rgb(hex), q = k / 40; v = `rgb(${Math.min(255, r * q) | 0},${Math.min(255, g * q) | 0},${Math.min(255, b * q) | 0})`; shadeCache.set(key, v); }
    return v;
  }
  function luminance(hex) { const [r, g, b] = rgb(hex).map(v => { v /= 255; return v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4; }); return .2126 * r + .7152 * g + .0722 * b; }
  const inkOn = hex => luminance(hex) > .3 ? '#0d1216' : '#ffffff';
  function teamByName(name) {
    const key = window.TEAM_ALIASES?.[String(name || '').trim().toLowerCase()], l = key && window.TEAM_LIVERIES?.[key];
    return l ? {name, color: l.color, accent: l.accent, ui: l.ui, number: '—'} : {...UNKNOWN, name: name || UNKNOWN.name};
  }
  const look = t => t ? {...UNKNOWN, ...t, accent: t.accent || '#20262c', ui: t.ui || t.color || UNKNOWN.ui} : UNKNOWN;

  function path(vertices, color, line = 0, closed = false) {
    ctx.beginPath(); vertices.forEach((p, i) => { const [x, y] = project(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    if (closed) ctx.closePath();
    if (line) { ctx.strokeStyle = color; ctx.lineWidth = line; ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.stroke(); }
    else { ctx.fillStyle = color; ctx.fill(); }
  }
  function dashed(vertices, color, line, dash) { ctx.setLineDash(dash); path(vertices, color, line); ctx.setLineDash([]); }

  // ---------------------------------------------------------------- shaded convex solids
  // Faces get outward normals once (from the solid's centroid); each frame only culls back faces.
  function makeSolid(verts, faces, colors, opts = {}) {
    const c = [0, 0, 0];
    for (const v of verts) { c[0] += v[0]; c[1] += v[1]; c[2] += v[2] || 0; }
    c[0] /= verts.length; c[1] /= verts.length; c[2] /= verts.length;
    const list = faces.map((f, i) => {
      const a = verts[f[0]], b = verts[f[1]], d = verts[f[2]];
      const u = [b[0] - a[0], b[1] - a[1], (b[2] || 0) - (a[2] || 0)], w = [d[0] - a[0], d[1] - a[1], (d[2] || 0) - (a[2] || 0)];
      let n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
      const m = [0, 0, 0]; for (const k of f) { m[0] += verts[k][0] / f.length; m[1] += verts[k][1] / f.length; m[2] += (verts[k][2] || 0) / f.length; }
      if (n[0] * (m[0] - c[0]) + n[1] * (m[1] - c[1]) + n[2] * (m[2] - c[2]) < 0) n = n.map(v => -v);
      const len = Math.hypot(n[0], n[1], n[2]) || 1; n = n.map(v => v / len);
      const base = Array.isArray(colors) ? colors[i] : colors;
      const lit = opts.flat ? base : shade(base, .6 + .4 * Math.max(0, n[0] * LIGHT[0] + n[1] * LIGHT[1] + n[2] * LIGHT[2]));
      return {f, n, color: lit, decals: opts.decals?.[i]};
    });
    return {verts, faces: list, c};
  }
  function drawSolid(s) {
    const v0 = sy * ct, v1 = cy * ct, v2 = st, P = s.verts.map(project);
    for (const face of s.faces) {
      if (face.n[0] * v0 + face.n[1] * v1 + face.n[2] * v2 <= 1e-4) continue;
      ctx.beginPath(); face.f.forEach((k, i) => i ? ctx.lineTo(P[k][0], P[k][1]) : ctx.moveTo(P[k][0], P[k][1])); ctx.closePath();
      ctx.fillStyle = face.color; ctx.fill();
      if (face.decals) for (const d of face.decals) {
        const color = typeof d.color === 'function' ? d.color() : d.color;
        if (d.dash) ctx.setLineDash(d.dash.map(x => Math.max(1, x * S)));
        path(d.pts, color, d.line ? Math.max(.8, d.line * S) : 0, !d.line);
        if (d.dash) ctx.setLineDash([]);
      }
    }
  }
  function prismSolid(base, h0, h1, color, opts = {}) {
    const n = base.length, verts = [...base.map(p => [p[0], p[1], h0]), ...base.map(p => [p[0], p[1], h1])];
    const faces = [Array.from({length: n}, (_, i) => n + i), Array.from({length: n}, (_, i) => n - 1 - i)];
    for (let i = 0; i < n; i++) { const j = (i + 1) % n; faces.push([i, j, n + j, n + i]); }
    return makeSolid(verts, faces, opts.colors || [opts.top || color, color, ...Array(n).fill(opts.side || color)], opts);
  }
  // Frustum between two 4-point sections (each ordered bottom-left, bottom-right, top-right, top-left).
  function loftSolid(A, B, color, opts = {}) {
    const faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
    return makeSolid([...A, ...B], faces, opts.colors || color, opts);
  }

  // ---------------------------------------------------------------- legacy Bahrain primitives (hand-placed scene)
  function box(x, z, w, d, h, color) {
    const v = [[x, z, 0], [x + w, z, 0], [x + w, z + d, 0], [x, z + d, 0]];
    const faces = [0, 1, 2, 3].map(i => ({i, depth: (v[i][0] + v[(i + 1) % 4][0]) * sy + (v[i][1] + v[(i + 1) % 4][1]) * cy})).sort((a, b) => a.depth - b.depth);
    faces.forEach(({i}) => { const a = v[i], b = v[(i + 1) % 4]; path([a, b, [b[0], b[1], h], [a[0], a[1], h]], i % 2 ? '#4a514c' : '#657066', 0, true); });
    path(v.map(p => [p[0], p[1], h]), color, 0, true);
  }
  function prism(base, h, color, side = '#67717a') {
    const faces = base.map((a, i) => { const b = base[(i + 1) % base.length]; return {a, b, depth: (a[0] + b[0]) * sy + (a[1] + b[1]) * cy}; }).sort((a, b) => a.depth - b.depth);
    for (const {a, b} of faces) path([a, b, [b[0], b[1], h], [a[0], a[1], h]], side, 0, true);
    path(base.map(p => [p[0], p[1], h]), color, 0, true);
  }
  function ring(x, z, r, h) { return Array.from({length: 16}, (_, i) => [x + Math.cos(i * Math.PI / 8) * r, z + Math.sin(i * Math.PI / 8) * r, h]); }
  function palm(x, z, h = 42, base = 0) {
    path([[x, z, base], [x + 5, z, base + h]], '#75604b', px(3));
    for (let i = 0; i < 7; i++) { const a = i * Math.PI * 2 / 7; path([[x + 5, z, base + h + 1], [x + 5 + Math.cos(a) * h * .52, z + Math.sin(a) * h * .52, base + h + 6], [x + 5 + Math.cos(a) * h * .8, z + Math.sin(a) * h * .8, base + h - 9]], i % 2 ? '#586c46' : '#718052', px(2)); }
  }
  function floodlight(x, z) {
    path([[x, z], [x, z, 145]], '#acb8ba', px(2)); path([[x - 18, z, 145], [x + 18, z, 145]], '#c9d3ce', px(4));
    const p = project([x, z, 146]); ctx.save(); ctx.shadowBlur = 16; ctx.shadowColor = '#ffe2a3'; ctx.fillStyle = '#fff2c9'; ctx.fillRect(p[0] - 5, p[1] - 2, 10, 3); ctx.restore();
  }
  function grandstand(x, z, w, d) {
    for (let i = 0; i < 5; i++) {
      box(x + i * 12, z, 12, d, 12 + i * 10, i % 2 ? '#d0b6a2' : '#b7a490');
      for (let j = 0; j < d; j += 12) path([[x + i * 12 + 2, z + j, 14 + i * 10], [x + i * 12 + 9, z + j, 14 + i * 10]], ['#e8ded1', '#a74b42', '#293a47'][(j / 12 + i) % 3], px(2));
    }
    for (const dz of [0, d]) path([[x + 60, z + dz], [x + 60, z + dz, 90]], '#b6c6c9', px(2));
    path([[x - 8, z - 10, 88], [x + 68, z - 10, 94], [x + 68, z + d + 10, 94], [x - 8, z + d + 10, 88]], '#e1d9c9', 0, true);
    for (let j = 0; j <= d; j += 40) path([[x - 8, z + j, 88], [x + 68, z + j, 94]], '#b5aca0', px(1));
  }

  // ---------------------------------------------------------------- the car (proportions of a 2022+ F1 car, enlarged for legibility)
  // A true-to-road car (26 / 14 units per metre) is only a few pixels long, so cars are drawn larger;
  // 5 lets two cars stand side by side on the grid, and the next row fit behind them, without touching.
  const K = 5; // scene units per metre for cars, crews and the safety car
  function car(p, next, carTeam = team, tyre = compound, spray = false) {
    surfaceOffset = p[2] || 0;
    const ang = Math.atan2(next[1] - p[1], next[0] - p[0]), ca = Math.cos(ang), sa = Math.sin(ang);
    const L = (x, z, h = 0) => [p[0] + K * (x * ca - z * sa), p[1] + K * (x * sa + z * ca), K * h];
    const centre = project([p[0], p[1], 0]);
    if (centre[0] < -90 || centre[0] > width + 90 || centre[1] < -90 || centre[1] > height + 90) { surfaceOffset = 0; return; }
    const pxLen = 5.7 * K * S, detail = pxLen > 52 ? 2 : pxLen > 22 ? 1 : 0;
    const t = look(carTeam), body = t.color, accent = t.accent, carbon = '#1c1f23';
    const tyreColor = TYRES[tyre] || TYRES.HARD;
    const sec = (x, z0, z1, h0, h1) => [L(x, z0, h0), L(x, z1, h0), L(x, z1, h1), L(x, z0, h1)];
    const parts = [];
    const add = (s, extra) => parts.push({s, d: depthOf(s.c[0], s.c[1], s.c[2]), extra});
    const loft = (A, B, color, opts) => add(loftSolid(A, B, color, opts));
    ctx.save();
    // Ground shadow and, on a wet track, spray behind the car.
    path([[-2.85, -.55], [-2.2, -1.0], [2.1, -1.0], [2.9, -.96], [2.9, .96], [2.1, 1.0], [-2.2, 1.0], [-2.85, .55]].map(([x, z]) => { const q = L(x, z); return [q[0] + .25 * K, q[1] + .3 * K, 0]; }), 'rgba(6,12,18,.24)', 0, true);
    if (spray) for (let i = 1; i <= 3; i++) { const q = project(L(-2.6 - i * 1.25, 0, .5)); ctx.fillStyle = `rgba(220,230,238,${.24 / i})`; ctx.beginPath(); ctx.arc(q[0], q[1], Math.max(2, (.7 + i * .45) * K * S), 0, Math.PI * 2); ctx.fill(); }
    const floor = [[-2.05, -.55], [-1.25, -.82], [.55, -.82], [1.1, -.42], [1.1, .42], [.55, .82], [-1.25, .82], [-2.05, .55]].map(([x, z]) => L(x, z).slice(0, 2));
    add(prismSolid(floor, .03 * K, .08 * K, carbon));
    const wheel = (x, zc, r, w) => {
      if (!detail) {
        const b = [L(x - r, zc - w / 2), L(x + r, zc - w / 2), L(x + r, zc + w / 2), L(x - r, zc + w / 2)].map(q => q.slice(0, 2));
        return add(prismSolid(b, 0, 2 * r * K, '#15171a', {top: tyreColor}));
      }
      const N = 10, z0 = zc - w / 2, z1 = zc + w / 2, verts = [];
      for (const z of [z0, z1]) for (let k = 0; k < N; k++) { const th = k * 2 * Math.PI / N; verts.push(L(x + r * Math.cos(th), z, r + r * Math.sin(th))); }
      const faces = [Array.from({length: N}, (_, k) => k), Array.from({length: N}, (_, k) => N + k)];
      for (let k = 0; k < N; k++) faces.push([k, (k + 1) % N, N + (k + 1) % N, N + k]);
      const outer = Math.abs(z1) > Math.abs(z0) ? 1 : 0, zz = outer ? z1 + .006 : z0 - .006, ringPts = [], rim = [];
      for (let k = 0; k < N; k++) { const th = k * 2 * Math.PI / N; ringPts.push(L(x + r * .8 * Math.cos(th), zz, r + r * .8 * Math.sin(th))); rim.push(L(x + r * .5 * Math.cos(th), zz, r + r * .5 * Math.sin(th))); }
      ringPts.push(ringPts[0]);
      const decals = {[outer]: [{pts: ringPts, color: tyreColor, line: .1 * K}, {pts: rim, color: '#3a4047'}]};
      add(makeSolid(verts, faces, ['#1b1d21', '#1b1d21', ...Array(N).fill('#131518')], {decals}));
    };
    wheel(1.76, -.8, .36, .3); wheel(1.76, .8, .36, .3); wheel(-1.86, -.79, .36, .4); wheel(-1.86, .79, .36, .4);
    if (detail) for (const s of [-1, 1]) {
      // Wishbones: thin carbon arms from the tub to each hub.
      const arms = [[[1.15, s * .27, .52], [1.76, s * .62, .42]], [[1.45, s * .25, .22], [1.76, s * .62, .26]], [[-1.35, s * .42, .45], [-1.86, s * .58, .42]], [[-1.6, s * .3, .22], [-1.86, s * .58, .26]]];
      for (const [a, b] of arms) { const A = L(...a), B = L(...b); parts.push({d: depthOf((A[0] + B[0]) / 2, (A[1] + B[1]) / 2, (A[2] + B[2]) / 2), paint: () => path([A, B], '#2a2e33', Math.max(.8, .05 * K * S))}); }
    }
    // Survival cell, nose and nose tip.
    loft(sec(-.55, -.42, .42, .12, .72), sec(1.0, -.3, .3, .14, .62), body);
    loft(sec(1.0, -.28, .28, .18, .6), sec(2.62, -.1, .1, .15, .3), body);
    loft(sec(2.45, -.105, .105, .155, .31), sec(2.76, -.07, .07, .17, .25), accent);
    // Front wing: main plane, flaps, end plates.
    loft(sec(2.42, -1, 1, .06, .1), sec(2.88, -1, 1, .06, .1), carbon);
    if (detail === 2) for (const s of [-1, 1]) {
      loft(sec(2.3, s * .22, s * 1, .12, .17), sec(2.55, s * .22, s * 1, .12, .17), body);
      loft(sec(2.22, s * .38, s * 1, .19, .25), sec(2.42, s * .38, s * 1, .19, .25), body);
    } else loft(sec(2.28, -1, 1, .12, .2), sec(2.52, -1, 1, .12, .2), body);
    if (detail) for (const s of [-1, 1]) loft(sec(2.2, s * .97, s * 1.02, .04, .31), sec(2.9, s * .97, s * 1.02, .04, .22), accent);
    // Sidepods (dark inlets), engine cover with livery stripe, airbox and fin.
    for (const s of [-1, 1]) loft(sec(.42, s * .36, s * .82, .22, .58), sec(-1.2, s * .36, s * .52, .14, .34), body, {colors: ['#0b0d10', body, body, body, body, body]});
    loft(sec(-.5, -.34, .34, .45, .95), sec(-2.05, -.12, .12, .3, .48), body);
    if (detail) {
      loft(sec(-.52, -.07, .07, .935, .962), sec(-2.02, -.045, .045, .475, .5), accent);
      loft(sec(-.28, -.14, .14, .8, 1.04), sec(-.64, -.16, .16, .8, 1.0), body, {colors: ['#0b0d10', body, body, body, body, body]});
      loft(sec(-2.0, -.13, .13, .18, .38), sec(-2.5, -.07, .07, .24, .34), carbon);
      loft(sec(-2.56, -.03, .03, .38, .82), sec(-2.36, -.03, .03, .38, .82), carbon);
    }
    if (detail === 2) {
      loft(sec(-.66, -.013, .013, .88, 1.0), sec(-1.95, -.013, .013, .5, .62), accent);
      loft(sec(-2.62, -.42, .42, .36, .42), sec(-2.4, -.42, .42, .36, .42), carbon);
      add(loftSolid(sec(-2.67, -.05, .05, .4, .47), sec(-2.63, -.05, .05, .4, .47), '#ff2b2b', {flat: true}));
    }
    // Rear wing: main plane, DRS flap, end plates.
    if (detail) {
      loft(sec(-2.78, -.5, .5, .8, .86), sec(-2.42, -.5, .5, .8, .86), body);
      loft(sec(-2.74, -.5, .5, .88, .96), sec(-2.52, -.5, .5, .88, .96), accent);
      for (const s of [-1, 1]) loft(sec(-2.86, s * .49, s * .535, .3, .98), sec(-2.36, s * .49, s * .535, .4, .98), body);
    } else loft(sec(-2.78, -.52, .52, .78, .95), sec(-2.42, -.52, .52, .78, .95), body);
    // Cockpit, halo and helmet are painted after the bodywork they sit on.
    const top = L(0, 0, .95);
    parts.push({d: depthOf(top[0], top[1], top[2]) + 1e3, paint: () => {
      path([L(-.45, -.24, .735), L(.45, -.2, .64), L(.45, .2, .64), L(-.45, .24, .735)], '#0b0d10', 0, true);
      const helmet = project(L(.02, 0, .86)), r = Math.max(1, .14 * K * S);
      ctx.fillStyle = '#f2efe6'; ctx.beginPath(); ctx.arc(helmet[0], helmet[1], r, 0, Math.PI * 2); ctx.fill();
      const visor = project(L(.11, 0, .87)); ctx.fillStyle = '#20262c'; ctx.beginPath(); ctx.arc(visor[0], visor[1], r * .55, 0, Math.PI * 2); ctx.fill();
      if (detail) {
        const halo = [[-.42, -.36, .7], [-.3, -.36, .86], [.05, -.34, .94], [.4, -.2, .96], [.55, 0, .95], [.4, .2, .96], [.05, .34, .94], [-.3, .36, .86], [-.42, .36, .7]].map(q => L(...q));
        path(halo, '#2b3036', Math.max(1, .07 * K * S)); path([L(.55, 0, .95), L(.68, 0, .62)], '#2b3036', Math.max(1, .07 * K * S));
      }
    }});
    parts.sort((a, b) => a.d - b.d).forEach(q => q.paint ? q.paint() : drawSolid(q.s));
    ctx.restore();
    surfaceOffset = 0;
  }
  // ---------------------------------------------------------------- the safety car (a ~4.6 m GT road car, same scale as the F1 cars)
  const SC_BODY = '#d40000', SC_ACCENT = '#f2f4f7', SC_GLASS = '#1d252c';
  function safetyCar(p, next) {
    surfaceOffset = p[2] || 0;
    const ang = Math.atan2(next[1] - p[1], next[0] - p[0]), ca = Math.cos(ang), sa = Math.sin(ang);
    const L = (x, z, h = 0) => [p[0] + K * (x * ca - z * sa), p[1] + K * (x * sa + z * ca), K * h];
    const centre = project([p[0], p[1], 0]);
    if (centre[0] < -90 || centre[0] > width + 90 || centre[1] < -90 || centre[1] > height + 90) { surfaceOffset = 0; return; }
    const sec = (x, z0, z1, h0, h1) => [L(x, z0, h0), L(x, z1, h0), L(x, z1, h1), L(x, z0, h1)];
    const parts = [];
    const add = s => parts.push({s, d: depthOf(s.c[0], s.c[1], s.c[2])});
    const loft = (A, B, color, opts) => add(loftSolid(A, B, color, opts));
    // Roof lights alternate amber/yellow in real time, independent of the playback speed.
    const flash = Math.floor(Date.now() / 260) % 2 === 0;
    path([[-2.4, -1.05], [2.4, -1.05], [2.4, 1.05], [-2.4, 1.05]].map(([x, z]) => { const q = L(x, z); return [q[0] + .25 * K, q[1] + .3 * K, 0]; }), 'rgba(6,12,18,.26)', 0, true);
    for (const [x, z] of [[1.45, -.86], [1.45, .86], [-1.42, -.86], [-1.42, .86]]) {
      const b = [L(x - .34, z - .14), L(x + .34, z - .14), L(x + .34, z + .14), L(x - .34, z + .14)].map(q => q.slice(0, 2));
      add(prismSolid(b, 0, .66 * K, '#15171a'));
    }
    // Body, sloping nose, cabin with glass sides and a slanted windscreen, bonnet stripe, light bar.
    loft(sec(-2.3, -.96, .96, .2, .8), sec(1.55, -.96, .96, .2, .74), SC_BODY);
    loft(sec(1.55, -.96, .96, .2, .74), sec(2.35, -.84, .84, .24, .48), SC_BODY);
    loft(sec(-1.4, -.74, .74, .8, 1.22), sec(.5, -.78, .78, .76, .96), SC_BODY,
         {colors: [SC_GLASS, SC_GLASS, SC_BODY, SC_GLASS, SC_BODY, SC_GLASS]});
    loft(sec(.5, -.12, .12, .745, .765), sec(2.3, -.1, .1, .47, .49), SC_ACCENT, {flat: true});
    loft(sec(-2.3, -.97, .97, .44, .52), sec(1.55, -.97, .97, .44, .52), SC_ACCENT, {flat: true});
    loft(sec(-.8, -.6, .6, 1.2, 1.32), sec(-.56, -.6, .6, 1.19, 1.31), flash ? '#ffb000' : '#ffe27a', {flat: true});
    const top = L(-.68, 0, 1.34);
    parts.push({d: depthOf(top[0], top[1], top[2]) + 1e3, paint: () => {
      ctx.save(); ctx.shadowBlur = 16; ctx.shadowColor = '#ffb000';
      for (const [z, on] of [[-.36, flash], [.36, !flash]]) {
        const q = project(L(-.68, z, 1.34)); ctx.fillStyle = on ? '#ffd23f' : '#ff8a00';
        ctx.beginPath(); ctx.arc(q[0], q[1], Math.max(1.5, .13 * K * S), 0, Math.PI * 2); ctx.fill();
      }
      ctx.restore();
    }});
    parts.sort((a, b) => a.d - b.d).forEach(q => q.paint ? q.paint() : drawSolid(q.s));
    surfaceOffset = 0;
  }
  // Rounded pill behind on-track text (falls back to a plain rectangle on browsers without roundRect).
  function pill(x, y, w, h) { ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, w, h, h / 2); else ctx.rect(x, y, w, h); }
  function label(p, title, color = '#e8ecdf', small = false) {
    const [x, y] = project(p); ctx.font = small ? '10px "Segoe UI",sans-serif' : '11px "Segoe UI",sans-serif';
    const w = ctx.measureText(title).width + (small ? 12 : 16), h = small ? 16 : 19;
    ctx.fillStyle = small ? '#101b20c4' : '#101b20e8'; pill(x - w / 2, y - h / 2 - 1, w, h); ctx.fill();
    ctx.fillStyle = color; ctx.textAlign = 'center'; ctx.fillText(title, x, y + 3);
  }
  // Team-coloured chip with readable ink (navy/black teams get white text and a light outline).
  // `placed` holds the tags already drawn this frame: a tag that would cover one of them moves up above it.
  function tag(p, title, t, big = false, placed = []) {
    let [x, y] = project(p); const c = look(t); ctx.font = big ? '600 10px "Segoe UI",sans-serif' : '600 9px "Segoe UI",sans-serif';
    const w = ctx.measureText(title).width + (big ? 12 : 8), h = big ? 15 : 12;
    for (let hit; (hit = placed.find(o => Math.abs(o.x - x) < (o.w + w) / 2 + 2 && Math.abs(o.y - y) < (o.h + h) / 2 + 1));) y = hit.y - (hit.h + h) / 2 - 2;
    placed.push({x, y, w, h});
    ctx.fillStyle = c.color; pill(x - w / 2, y - h / 2, w, h); ctx.fill();
    ctx.strokeStyle = luminance(c.color) < .08 ? 'rgba(255,255,255,.7)' : 'rgba(10,16,20,.55)'; ctx.lineWidth = 1; pill(x - w / 2 + .5, y - h / 2 + .5, w - 1, h - 1); ctx.stroke();
    ctx.fillStyle = inkOn(c.color); ctx.textAlign = 'center'; ctx.fillText(title, x, y + (big ? 3.5 : 3));
  }

  // ---------------------------------------------------------------- track geometry
  function sample(t) {
    if (!points.length) return [0, 0, 10];
    t = ((t % 1) + 1) % 1;
    const distance = t * total; let i = 1; while (i < lengths.length - 1 && lengths[i] < distance) i++;
    const a = points[i - 1], b = points[i], f = (distance - lengths[i - 1]) / (lengths[i] - lengths[i - 1] || 1);
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, (a[2] || 0) + ((b[2] || 0) - (a[2] || 0)) * f];
  }
  function frameAt(t) {
    const p = sample(t), q = sample(t + .0015), r = sample(t - .0015);
    let tx = q[0] - r[0], tz = q[1] - r[1]; const n = Math.hypot(tx, tz) || 1; tx /= n; tz /= n;
    return {x: p[0], z: p[1], h: p[2] || 0, tx, tz, rx: -tz, rz: tx};
  }
  const angleDiff = (a, b) => { let d = a - b; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI; return d; };
  const headingAt = t => { const f = frameAt(t); return Math.atan2(f.tz, f.tx); };
  const turnAt = (t, w = .006) => angleDiff(headingAt(t + w), headingAt(t - w)); // > 0: right-hand bend
  // Starting grid: staggered boxes behind the line, pole on the left. Spacing is stretched to the enlarged cars.
  // Where a short straight makes the grid reach back into a corner (Spa), a box moves back until its car touches no other.
  const GRID_FIRST = 6, GRID_GAP = 17, GRID_SIDE = 6.5, GRID_NOSE = 3.2 * K; // GRID_NOSE: box line to car centre
  const gridSide = place => place % 2 ? -GRID_SIDE : GRID_SIDE;
  let gridOutline = null, gridPlaces = [];
  function gridT(place) { // front edge of the box
    if (gridOutline !== points) { gridOutline = points; gridPlaces = []; }
    while (gridPlaces.length < place) {
      const n = gridPlaces.length + 1; let back = n === 1 ? GRID_FIRST : gridPlaces.at(-1).back + GRID_GAP, shape = null;
      for (let i = 0; i < 100; i++, back += 2) { shape = footprint(-(back + GRID_NOSE) / (total || 1), gridSide(n)); if (!gridPlaces.some(o => touches(o.shape, shape))) break; }
      gridPlaces.push({back, shape});
    }
    return -gridPlaces[place - 1].back / (total || 1);
  }
  // Ground rectangle of a car at t, d off the centre line (a little larger than drawn), and whether two of them meet.
  function footprint(t, d) {
    const p = off(t, d), q = off(t + .002, d), n = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1, c = (q[0] - p[0]) / n, s = (q[1] - p[1]) / n;
    return {axes: [[c, s], [-s, c]], corners: [[-3, -1.05], [3, -1.05], [3, 1.05], [-3, 1.05]].map(([x, z]) => [p[0] + K * (x * c - z * s), p[1] + K * (x * s + z * c)])};
  }
  const touches = (a, b) => [...a.axes, ...b.axes].every(([x, z]) => {
    const [p, q] = [a, b].map(o => o.corners.map(k => k[0] * x + k[1] * z));
    return Math.max(...p) > Math.min(...q) && Math.max(...q) > Math.min(...p);
  });
  function off(t, d, h = 0) { const f = frameAt(t); return [f.x + f.rx * d, f.z + f.rz * d, h + f.h]; } // d > 0: right of the race direction
  const offLine = (t0, t1, d, h = 0, step = .003) => { const out = []; for (let t = t0; t <= t1 + 1e-9; t += step) out.push(off(t, d, h)); return out; };
  function findCorners() {
    const N = Math.max(240, Math.round(total / 10)), turns = [];
    for (let i = 0; i < N; i++) turns.push(angleDiff(headingAt((i + 1) / N), headingAt(i / N)));
    const out = []; let cur = null;
    for (let i = 0; i < N; i++) {
      const d = turns[i];
      if (Math.abs(d) > .02) { if (!cur || Math.sign(d) !== cur.sign) { if (cur) out.push(cur); cur = {a: i, b: i, sum: 0, sign: Math.sign(d)}; } cur.b = i; cur.sum += d; }
      else if (cur && i - cur.b > 2) { out.push(cur); cur = null; }
    }
    if (cur) out.push(cur);
    return out.filter(c => Math.abs(c.sum) > .3).map(c => ({t0: c.a / N, t1: (c.b + 1) / N, sign: c.sign, angle: Math.abs(c.sum)}));
  }
  function mulberry(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function distToPolyline(x, z, line) {
    let best = Infinity;
    for (let i = 1; i < line.length; i++) {
      const a = line[i - 1], b = line[i], dx = b[0] - a[0], dz = b[1] - a[1], l2 = dx * dx + dz * dz || 1;
      const u = Math.max(0, Math.min(1, ((x - a[0]) * dx + (z - a[1]) * dz) / l2)), ex = a[0] + dx * u - x, ez = a[1] + dz * u - z;
      best = Math.min(best, ex * ex + ez * ez);
    }
    return Math.sqrt(best);
  }

  // ---------------------------------------------------------------- venues
  // Bahrain keeps its hand-placed pit straight and buildings. Other outlines are scaled to the
  // same scene size; their pit lane is the start/finish straight offset toward the infield.
  const TRACKS = {
    bahrain: {file: 'bahrain.geojson', name: '巴林站 · 薩基爾賽道', theme: 'desert', ground: '#b29c79', handmade: true},
    saopaulo: {file: 'saopaulo.geojson', name: '巴西站 · 英特拉格斯賽道', theme: 'city', ground: '#6f8650',
      stands: [{t0: .955, t1: .045, side: 'far', off: 62, tiers: 7, roof: true}, {t0: .055, t1: .11, side: 'outside', off: 72, tiers: 6, roof: true},
        {t0: .735, t1: .768, side: 'outside', off: 70, tiers: 5}, {t0: .31, t1: .335, side: 'outside', off: 70, tiers: 4}],
      corners: [{t: .083, name: 'S do Senna'}, {t: .139, name: 'Curva do Sol'}, {t: .322, name: 'Descida do Lago'}, {t: .62, name: 'Bico de Pato'}, {t: .749, name: 'Junção'}],
      crowd: ['#f4d23c', '#2c9a4b', '#2a63c8', '#f4f1ea', '#d8473b'], landmarks: ['skyline', 'lake']},
    kualalumpur: {file: 'kualalumpur.geojson', name: '巴林站（移至吉隆坡）· 雪邦賽道', theme: 'tropical', ground: '#4f8040', start: 102.515,
      stands: [{t0: .925, t1: .995, side: 'far', off: 64, tiers: 7, leaves: true}, {t0: .76, t1: .84, side: 'far', off: 64, tiers: 6}, {t0: .048, t1: .078, side: 'outside', off: 72, tiers: 5}],
      corners: [{t: .064, name: 'T1'}, {t: .233, name: 'T4'}, {t: .52, name: 'T9'}, {t: .692, name: 'T14'}, {t: .879, name: 'T15'}],
      crowd: ['#d8473b', '#f4d23c', '#2a63c8', '#f4f1ea', '#1f2a44'], landmarks: ['tower']},
    italy: {file: 'italy.geojson', name: '義大利站 · 蒙扎賽道', theme: 'park', ground: '#5c8a3c',
      stands: [{t0: .952, t1: .048, side: 'far', off: 62, tiers: 7, roof: true}, {t0: .085, t1: .125, side: 'far', off: 72, tiers: 5},
        {t0: .838, t1: .895, side: 'outside', off: 76, tiers: 6, roof: true}, {t0: .635, t1: .668, side: 'far', off: 70, tiers: 4}, {t0: .4, t1: .43, side: 'far', off: 70, tiers: 4}],
      corners: [{t: .107, name: 'Rettifilo'}, {t: .207, name: 'Curva Grande'}, {t: .4, name: 'Lesmo'}, {t: .645, name: 'Ascari'}, {t: .863, name: 'Parabolica'}],
      crowd: ['#d8231f', '#e8392f', '#f4d23c', '#f4f1ea', '#b81d1d', '#2f8a3e'], landmarks: ['podium', 'banking']},
    belgium: {file: 'belgium.geojson', name: '比利時站 · 斯帕－法蘭柯香賽道', theme: 'forest', ground: '#3f5f36',
      stands: [{t0: .962, t1: .02, side: 'far', off: 62, tiers: 6, roof: true}, {t0: .022, t1: .052, side: 'outside', off: 70, tiers: 5},
        {t0: .112, t1: .152, side: 'far', off: 76, tiers: 8}, {t0: .53, t1: .56, side: 'outside', off: 76, tiers: 4}, {t0: .83, t1: .858, side: 'outside', off: 70, tiers: 4}, {t0: .932, t1: .952, side: 'far', off: 66, tiers: 5}],
      corners: [{t: .034, name: 'La Source'}, {t: .135, name: 'Eau Rouge · Raidillon'}, {t: .33, name: 'Les Combes'}, {t: .543, name: 'Pouhon'}, {t: .84, name: 'Blanchimont'}, {t: .946, name: 'Bus Stop'}],
      crowd: ['#f4d23c', '#d8473b', '#1d1d1f', '#f4f1ea', '#ff7a1a'], landmarks: []},
    // Full 2022-2026 calendar: outline + name only (track-only 3D; no stands/landmarks are placed).
    // start/reverse: measured against a real telemetry lap (scripts/align_outlines.py); omitted when vertex 0 is already at the line.
    saudiarabia: {file: 'saudiarabia.geojson', name: '沙烏地阿拉伯站 · 吉達濱海賽道', theme: 'desert', ground: '#b29c79'},
    australia: {file: 'australia.geojson', name: '澳洲站 · 墨爾本亞伯特公園賽道', theme: 'park', ground: '#5c8a3c'},
    emiliaromagna: {file: 'emiliaromagna.geojson', name: '艾米利亞－羅馬涅站 · 伊莫拉賽道', theme: 'park', ground: '#5c8a3c'},
    miami: {file: 'miami.geojson', name: '邁阿密站 · 邁阿密國際賽車場', theme: 'tropical', ground: '#4f8040'},
    spain: {file: 'spain.geojson', name: '西班牙站 · 巴塞隆納－加泰隆尼亞賽道', theme: 'park', ground: '#5c8a3c'},
    monaco: {file: 'monaco.geojson', name: '摩納哥站 · 蒙地卡羅街道賽道', theme: 'city', ground: '#6f8650', start: 119},
    azerbaijan: {file: 'azerbaijan.geojson', name: '亞塞拜然站 · 巴庫街道賽道', theme: 'city', ground: '#6f8650'},
    canada: {file: 'canada.geojson', name: '加拿大站 · 蒙特婁吉爾．維倫紐夫賽道', theme: 'park', ground: '#5c8a3c'},
    greatbritain: {file: 'greatbritain.geojson', name: '英國站 · 銀石賽道', theme: 'park', ground: '#5c8a3c', start: 70},
    austria: {file: 'austria.geojson', name: '奧地利站 · 紅牛環賽道', theme: 'forest', ground: '#3f5f36'},
    france: {file: 'france.geojson', name: '法國站 · 保羅．里卡德賽道', theme: 'park', ground: '#5c8a3c', reverse: true},
    hungary: {file: 'hungary.geojson', name: '匈牙利站 · 亨格羅寧賽道', theme: 'park', ground: '#5c8a3c', start: 139.48},
    netherlands: {file: 'netherlands.geojson', name: '荷蘭站 · 贊德沃特賽道', theme: 'park', ground: '#5c8a3c', start: .469},
    singapore: {file: 'singapore.geojson', name: '新加坡站 · 濱海灣街道賽道', theme: 'city', ground: '#6f8650', reverse: true},
    japan: {file: 'japan.geojson', name: '日本站 · 鈴鹿賽道', theme: 'forest', ground: '#3f5f36'},
    qatar: {file: 'qatar.geojson', name: '卡達站 · 盧賽爾賽道', theme: 'desert', ground: '#b29c79'},
    unitedstates: {file: 'unitedstates.geojson', name: '美國站 · 奧斯汀美洲賽道', theme: 'park', ground: '#5c8a3c'},
    mexicocity: {file: 'mexicocity.geojson', name: '墨西哥城站 · 羅德里格斯兄弟賽道', theme: 'city', ground: '#6f8650'},
    lasvegas: {file: 'lasvegas.geojson', name: '拉斯維加斯站 · 拉斯維加斯大道賽道', theme: 'desert', ground: '#b29c79'},
    abudhabi: {file: 'abudhabi.geojson', name: '阿布達比站 · 亞斯碼頭賽道', theme: 'desert', ground: '#b29c79'},
    china: {file: 'china.geojson', name: '中國站 · 上海國際賽車場', theme: 'park', ground: '#5c8a3c'},
    barcelona: {file: 'spain.geojson', name: '巴塞隆納站 · 巴塞隆納－加泰隆尼亞賽道', theme: 'park', ground: '#5c8a3c'},
    madrid: {file: 'madrid.geojson', name: '西班牙站（移至馬德里）· Madring 賽道', theme: 'city', ground: '#6f8650'},
  };
  const THEMES = {
    desert: {verge: null, runoff: '#b8ac8e', gravel: '#d9c7a0', asphalt: '#343c3e', trees: 0},
    city: {verge: '#86a35f', runoff: '#a2a6a1', gravel: '#d5c69e', asphalt: '#3a4043', trees: .3, spacing: 64, kinds: ['broad', 'broad', 'broad', 'palm'], greens: [['#4f7a3a', '#6f9a4c'], ['#5c843f', '#7da756'], ['#3f6a35', '#5f8a45']]},
    tropical: {verge: '#6aa04f', runoff: '#a5aaa6', gravel: '#d8c9a2', asphalt: '#3a3f42', trees: .5, spacing: 54, kinds: ['palm', 'palm', 'broad'], greens: [['#2f6a34', '#4f8e45'], ['#3d7a3a', '#5f9e4c']]},
    park: {verge: '#7aa755', runoff: '#a3a8a4', gravel: '#d8c9a2', asphalt: '#393e41', trees: .6, spacing: 50, kinds: ['broad', 'broad', 'broad', 'broad', 'pine'], greens: [['#3f6e33', '#5f9147'], ['#4d7d38', '#6f9e4f'], ['#36612f', '#527f41'], ['#5a7f35', '#7ea24d']]},
    forest: {verge: '#5c8448', runoff: '#9da29e', gravel: '#d2c39b', asphalt: '#383d40', trees: .8, spacing: 46, kinds: ['pine', 'pine', 'pine', 'broad'], greens: [['#1f4027', '#325a37'], ['#24492b', '#3a6540'], ['#2c5230', '#467049']]},
  };
  let trackKey = 'bahrain', loadingKey = null, lane = [[-456, 150], [-456, -380]], laneLengths = [0, 530], inSign = 1;
  let pitInT = .955, pitOutT = .095, laneT = null, venue = {statics: [], flat: [], labels: [], corners: [], clear: []};
  let venueVersion = 0;
  function along(f) {
    const target = Math.max(0, Math.min(1, f)) * laneLengths.at(-1); let i = 1;
    while (i < lane.length - 1 && laneLengths[i] < target) i++;
    const a = lane[i - 1], b = lane[i], u = (target - laneLengths[i - 1]) / ((laneLengths[i] - laneLengths[i - 1]) || 1);
    return [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, (a[2] || 0) + ((b[2] || 0) - (a[2] || 0)) * u];
  }
  const laneTrackT = f => laneT[0] + f * (laneT[1] - laneT[0]);
  const LANE = 40;
  function setupPitLane() {
    const h0 = headingAt(0); let a = .02, b = .02;
    for (let t = .004; t <= .06; t += .002) { if (Math.abs(angleDiff(headingAt(-t), h0)) > .22) break; a = t; }
    for (let t = .004; t <= .06; t += .002) { if (Math.abs(angleDiff(headingAt(t), h0)) > .22) break; b = t; }
    laneT = [1 - a, 1 + b];
    lane = offLine(laneT[0], laneT[1], LANE * inSign, 0, .003);
    pitInT = laneT[0] - .012; pitOutT = laneT[1] + .012 - 1;
  }
  // Each team uses its own garage slot (a fraction along the pit lane).
  function stationFor(teamName) {
    const i = gridTeams.findIndex(t => t.name === teamName);
    if (i < 0) return .434;
    // Bahrain's hand-placed garage i is centred at z = -316 + 58i on the lane running z 150 -> -380.
    if (!laneT) return Math.max(.02, Math.min(.98, (150 - (-316 + 58 * i)) / 530));
    return .057 + .0906 * i;
  }
  function pitRoutes(f) {
    const station = along(f), cut = f * laneLengths.at(-1);
    const before = lane.filter((_, i) => laneLengths[i] < cut).map(q => [...q]);
    const after = lane.filter((_, i) => laneLengths[i] > cut).map(q => [...q]);
    return {station, entry: [sample(pitInT), ...before, station], exit: [station, ...after, sample(pitOutT)], facing: along(Math.min(1, f + .02))};
  }

  // Static decoration objects are depth-sorted with the cars every frame.
  function addStatic(x, z, h, paint) { venue.statics.push({x, z, h, paint, d: 0}); }
  function addSolid(s) { addStatic(s.c[0], s.c[1], s.c[2], () => drawSolid(s)); }
  const strip = (ta, tb, d0, d1, s) => [off(ta, s * d0), off(tb, s * d0), off(tb, s * d1), off(ta, s * d1)];
  function sideOf(spec, t) {
    if (spec === 'in' || spec === 'pit') return inSign;
    if (spec === 'far') return -inSign;
    return turnAt(t, .012) > 0 ? -1 : 1; // outside of the bend
  }
  function stand(o, crowd) {
    const t0 = o.t0, t1 = o.t1 < o.t0 ? o.t1 + 1 : o.t1, s = sideOf(o.side || 'far', (t0 + t1) / 2);
    const tiers = o.tiers || 5, dk = 9, rise = 6.5, base = o.off || 62, n = Math.max(1, Math.round((t1 - t0) * total / 46));
    const seats = o.seats || ['#b9473f', '#d6d1c4', '#2f4a66', '#c9a23a'];
    for (let i = 0; i < n; i++) {
      const ta = t0 + (t1 - t0) * i / n, tb = t0 + (t1 - t0) * (i + 1) / n, gap = (tb - ta) * .05;
      for (let k = 0; k < tiers; k++) {
        const f = base + k * dk, hk = 5 + (k + 1) * rise;
        const people = [off(ta + gap * 2, s * (f + dk * .45), hk + .4), off(tb - gap * 2, s * (f + dk * .45), hk + .4)];
        addSolid(prismSolid(strip(ta + gap, tb - gap, f, f + dk, s), 0, hk, '#c9c3b6', {top: seats[(i + k) % seats.length],
          decals: {0: [{pts: people, color: crowd[(i * 3 + k) % crowd.length], line: 2.4, dash: [2.2, 2.4]}]}}));
      }
      const H = 5 + tiers * rise;
      if (o.roof) {
        const f0 = base + tiers * dk * .4, f1 = base + tiers * dk + 3, roof = prismSolid(strip(ta, tb, f0, f1, s), H + 20, H + 22.5, '#e4e1da');
        const post = off((ta + tb) / 2, s * (f1 - 1.5));
        addStatic(roof.c[0], roof.c[1], H + 21, () => { path([post, [post[0], post[1], H + 20]], '#98a1a4', Math.max(1, 1.8 * S)); drawSolid(roof); });
      }
      if (o.leaves) {
        // Sepang's main grandstand: a row of leaf-shaped canopies over the back of the stand.
        const tm = (ta + tb) / 2, f = frameAt(tm), c = off(tm, s * (base + tiers * dk * .75)), len = 62, wid = 24;
        const pts = Array.from({length: 12}, (_, k) => { const a = k / 12 * Math.PI * 2, u = Math.cos(a) * len / 2, v = Math.sin(a) * wid / 2 * Math.abs(Math.cos(a / 2) + .25);
          return [c[0] + f.rx * s * u + f.tx * v, c[1] + f.rz * s * u + f.tz * v]; });
        const leaf = prismSolid(pts, H + 26, H + 28, '#f1f2ee', {decals: {0: [{pts: [[c[0] - f.rx * s * len / 2, c[1] - f.rz * s * len / 2, H + 28.3], [c[0] + f.rx * s * len / 2, c[1] + f.rz * s * len / 2, H + 28.3]], color: '#a9b0b3', line: 1.2}]}});
        addStatic(c[0], c[1], H + 27, () => { path([[c[0], c[1], H], [c[0], c[1], H + 26]], '#a9b0b3', Math.max(1, 2 * S)); drawSolid(leaf); });
      }
      const mid = off((ta + tb) / 2, s * (base + tiers * dk / 2)); venue.clear.push([mid[0], mid[1], tiers * dk / 2 + 40]);
    }
  }
  function pitComplex() {
    const s = inSign, T = laneTrackT, span = (laneT[1] - laneT[0]) * total;
    const wallN = Math.max(2, Math.round(span / 60)), segN = Math.max(2, Math.round(span / 70));
    for (let i = 0; i < wallN; i++) addSolid(prismSolid(strip(T(i / wallN), T((i + 1) / wallN), 21, 24, s), 0, 4.5, '#cfd4d1', {top: '#e9ece8'}));
    for (let i = 0; i < 11; i++) {
      const f = .057 + .0906 * i, ta = T(f - .043), tb = T(f + .043), g = T(f), teamColor = () => gridTeams[i]?.color || '#8d969e';
      const face = (t0, t1, d, h0, h1) => [off(t0, s * d, h0), off(t1, s * d, h0), off(t1, s * d, h1), off(t0, s * d, h1)];
      addSolid(prismSolid(strip(ta, tb, 52, 82, s), 0, 20.5, '#d9d7cc', {top: '#c7c9c3', decals: {2: [{pts: face(ta + .002, tb - .002, 51.6, 2, 15), color: '#1d2730'}, {pts: face(ta, tb, 51.5, 16.5, 19.5), color: teamColor}]}}));
      addSolid(prismSolid(strip(g - .006, g + .006, 24.5, 29.5, s), 0, 8, '#59616a', {decals: {0: [{pts: strip(g - .006, g + .006, 24.5, 29.5, s).map(q => [q[0], q[1], 8.2]), color: teamColor}]}}));
      addSolid(prismSolid(strip(g - .03, g + .03, 116, 136, s), 0, 12, '#e8e8e4', {top: '#cfd2d3', decals: {2: [{pts: face(g - .03, g + .03, 115.6, 8, 11), color: teamColor}]}}));
    }
    for (let i = 0; i < segN; i++) {
      const ta = T(i / segN), tb = T((i + 1) / segN);
      const glass = [off(ta, s * 49.6, 24), off(tb, s * 49.6, 24), off(tb, s * 49.6, 32), off(ta, s * 49.6, 32)];
      addSolid(prismSolid(strip(ta, tb, 50, 98, s), 20.5, 38, '#ecebe4', {top: '#d5d8d8', decals: {2: [{pts: glass, color: '#5f8fae'}]}}));
    }
    const pitLine = offLine(T(0), T(1), s * 95, 0, .006).map(q => [q[0], q[1]]);
    venue.pitLine = pitLine;
  }
  function startGantry() {
    const beam = prismSolid(strip(-.0012, .0012, -19, 19, 1), 30, 34, '#22262b');
    const posts = [off(0, -19), off(0, 19)], lights = [-8, -4, 0, 4, 8].map(d => off(0.0013, d, 32));
    addStatic(posts[0][0] / 2 + posts[1][0] / 2, posts[0][1] / 2 + posts[1][1] / 2, 32, () => {
      for (const q of posts) path([q, [q[0], q[1], 31]], '#5b636a', Math.max(1, 2.2 * S));
      drawSolid(beam);
      for (const q of lights) { const p = project(q); ctx.fillStyle = '#5a1414'; ctx.beginPath(); ctx.arc(p[0], p[1], Math.max(1, 1.5 * S), 0, Math.PI * 2); ctx.fill(); }
    });
  }
  function landmark(name, cfg) {
    if (name === 'podium') {
      // Monza's podium reaches from the pit building over the pit lane and the track.
      const t = .012, s = inSign, deck = prismSolid(strip(t - .006, t + .006, -34, 56, s), 40, 44, '#e9e7e1', {top: '#c8372f',
        decals: {0: [-30, -26, -22].map((d, k) => ({pts: [off(t - .0055, s * d, 44.3), off(t + .0055, s * d, 44.3)], color: ['#1f8a3e', '#f4f4ef', '#d8231f'][k], line: 3.6}))}});
      const canopy = prismSolid(strip(t - .0065, t + .0065, 30, 60, s), 62, 64, '#f2f1ec');
      addStatic(deck.c[0], deck.c[1], 42, () => drawSolid(deck));
      addStatic(canopy.c[0], canopy.c[1], 63, () => { for (const d of [32, 58]) { const q = off(t, s * d); path([[q[0], q[1], 44], [q[0], q[1], 62]], '#a7afb2', Math.max(1, 2 * S)); } drawSolid(canopy); });
      venue.labels.push({p: off(t, s * -26, 66), text: 'PODIO 頒獎台', small: true});
    }
    if (name === 'banking') {
      // The old high-speed oval (Sopraelevata) crosses the Serraglio straight on a bridge.
      const t = .535, deck = prismSolid(strip(t - .004, t + .004, -70, 70, 1), 26, 30, '#b9b4aa', {top: '#8f918d'});
      const pillars = [-22, 22, -60, 60].map(d => off(t, d));
      addStatic(deck.c[0], deck.c[1], 28, () => { for (const q of pillars) path([[q[0], q[1], 0], [q[0], q[1], 26]], '#a39e94', Math.max(1, 4 * S)); drawSolid(deck); });
      const f = frameAt(t), start = off(t, inSign * 70), arc = [];
      for (let k = 0; k <= 10; k++) { const a = k / 10 * 1.1, r = 260; arc.push([start[0] + inSign * f.rx * Math.sin(a) * r + f.tx * (1 - Math.cos(a)) * r, start[1] + inSign * f.rz * Math.sin(a) * r + f.tz * (1 - Math.cos(a)) * r]); }
      venue.flat.push(() => { path(arc, '#a9a69d', Math.max(4, 30 * S)); path(arc, '#8f8c84', Math.max(2, 22 * S)); dashed(arc, '#d9d6cc', Math.max(1, 1.2 * S), [6, 8]); });
      for (let k = 2; k < arc.length; k += 2) venue.clear.push([arc[k][0], arc[k][1], 40]);
      const lab = arc[6]; venue.labels.push({p: [lab[0], lab[1], 40], text: '舊高速環道（示意）', small: true});
    }
    if (name === 'tower') {
      const c = off(laneT[1] + .018, inSign * 118);
      const shaft = prismSolid(Array.from({length: 8}, (_, k) => [c[0] + Math.cos(k * Math.PI / 4) * 9, c[1] + Math.sin(k * Math.PI / 4) * 9]), 0, 118, '#d9dcdc');
      const cab = prismSolid(Array.from({length: 10}, (_, k) => [c[0] + Math.cos(k * Math.PI / 5) * 18, c[1] + Math.sin(k * Math.PI / 5) * 18]), 118, 134, '#7fa7c0', {top: '#e6e8e8'});
      addStatic(c[0], c[1], 60, () => { drawSolid(shaft); drawSolid(cab); });
      venue.clear.push([c[0], c[1], 40]);
    }
    if (name === 'lake') {
      const t = .332, s = sideOf('outside', .322), f = frameAt(t), c = off(t, s * 250);
      const pts = Array.from({length: 24}, (_, k) => { const a = k / 24 * Math.PI * 2; return [c[0] + f.tx * Math.cos(a) * 125 + f.rx * Math.sin(a) * 70, c[1] + f.tz * Math.cos(a) * 125 + f.rz * Math.sin(a) * 70]; });
      venue.flat.push(() => { path(pts, '#c7b98f', Math.max(3, 14 * S), true); path(pts, '#3f7898', 0, true); path(pts.map(q => [c[0] + (q[0] - c[0]) * .72, c[1] + (q[1] - c[1]) * .72]), '#4f8cab', 0, true); });
      venue.clear.push([c[0], c[1], 170]);
    }
    if (name === 'skyline') {
      // São Paulo high-rises around the edge of the ground plane (decorative).
      const rand = mulberry(77), spots = [];
      for (let i = 0; i < 70 && spots.length < 26; i++) {
        const side = i % 3, x = side === 0 ? -730 + rand() * 120 : side === 1 ? -700 + rand() * 1350 : 560 + rand() * 140, z = side === 1 ? -800 + rand() * 90 : -760 + rand() * 1500;
        if (distToPolyline(x, z, points) < 150 || spots.some(q => Math.hypot(q[0] - x, q[1] - z) < 60)) continue;
        spots.push([x, z]);
      }
      const tones = ['#c9c4b8', '#aeb3b6', '#d8d2c4', '#9aa2a8', '#e0dccf'];
      for (const [x, z] of spots) {
        const w = 26 + rand() * 26, d = 24 + rand() * 24, h = 70 + rand() * 190, col = tones[Math.floor(rand() * tones.length)];
        const base = [[x - w / 2, z - d / 2], [x + w / 2, z - d / 2], [x + w / 2, z + d / 2], [x - w / 2, z + d / 2]];
        const bands = []; for (let y = 14; y < h - 6; y += 13) bands.push(y);
        const decals = {}; for (const fi of [2, 3, 4, 5]) decals[fi] = bands.map(y => { const a = base[fi - 2], b = base[(fi - 1) % 4]; return {pts: [[a[0], a[1], y], [b[0], b[1], y]], color: '#5b6f80', line: 2.2}; });
        addSolid(prismSolid(base, 0, h, col, {top: '#8d9296', decals}));
        venue.clear.push([x, z, Math.max(w, d) + 20]);
      }
    }
  }
  function scatterTrees(theme, key) {
    const th = THEMES[theme]; if (!th?.trees) return;
    const rand = mulberry([...key].reduce((a, c) => a * 31 + c.charCodeAt(0), 7)), sp = th.spacing; let count = 0;
    for (let x = -740; x <= 700; x += sp) for (let z = -800; z <= 800; z += sp) {
      if (rand() > th.trees || count >= 560) continue;
      const tx = x + (rand() - .5) * sp * .9, tz = z + (rand() - .5) * sp * .9;
      if (distToPolyline(tx, tz, points) < 92) continue;
      if (venue.pitLine && distToPolyline(tx, tz, venue.pitLine) < 82) continue;
      if (venue.clear.some(([cx, cz, r]) => Math.hypot(tx - cx, tz - cz) < r)) continue;
      const kind = th.kinds[Math.floor(rand() * th.kinds.length)], [c1, c2] = th.greens[Math.floor(rand() * th.greens.length)];
      const h = 26 + rand() * 20, r = 8 + rand() * 6; count++;
      addStatic(tx, tz, h * .5, kind === 'pine' ? () => pine(tx, tz, h * 1.15, r * .9, c1, c2) : kind === 'palm' ? () => palm(tx, tz, h * .9) : () => broadleaf(tx, tz, h, r, c1, c2));
    }
  }
  function broadleaf(x, z, h, r, c1, c2) {
    const b = project([x, z, 0]), m = project([x, z, h * .55]), top = project([x, z, h * .78]), R = Math.max(1.3, r * S);
    ctx.strokeStyle = '#6b5440'; ctx.lineWidth = Math.max(1, 2.2 * S); ctx.beginPath(); ctx.moveTo(b[0], b[1]); ctx.lineTo(m[0], m[1]); ctx.stroke();
    ctx.fillStyle = c1; ctx.beginPath(); ctx.arc(top[0], top[1], R, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = c2; ctx.beginPath(); ctx.arc(top[0] - R * .3, top[1] - R * .32, R * .6, 0, Math.PI * 2); ctx.fill();
  }
  function pine(x, z, h, r, c1, c2) {
    const b = project([x, z, 0]), trunk = project([x, z, h * .22]), R = Math.max(1.3, r * S);
    ctx.strokeStyle = '#5a4433'; ctx.lineWidth = Math.max(1, 2 * S); ctx.beginPath(); ctx.moveTo(b[0], b[1]); ctx.lineTo(trunk[0], trunk[1]); ctx.stroke();
    const p0 = project([x, z, h * .2]); ctx.fillStyle = c1; ctx.beginPath(); ctx.ellipse(p0[0], p0[1], R, Math.max(1, R * st), 0, 0, Math.PI * 2); ctx.fill();
    for (let k = 0; k < 3; k++) {
      const lo = project([x, z, h * (.18 + k * .24)]), hi = project([x, z, h * (.55 + k * .15)]), w = R * (1 - k * .24);
      ctx.fillStyle = k % 2 ? c2 : c1; ctx.beginPath(); ctx.moveTo(lo[0] - w, lo[1]); ctx.lineTo(lo[0] + w, lo[1]); ctx.lineTo(hi[0], hi[1] - w * .25 * st); ctx.closePath(); ctx.fill();
    }
  }
  function buildVenue(key) {
    const cfg = TRACKS[key];
    venue = {statics: [], flat: [], labels: [], corners: findCorners(), clear: [], pitLine: null};
    venueVersion++;
    if (!SCENERY) return; // track, kerbs, pit lane and grid are drawn in the flat layer
    if (cfg.handmade) { bahrainScene(); startGantry(); return; }
    pitComplex(); startGantry();
    for (const o of cfg.stands || []) stand(o, cfg.crowd || ['#d8473b', '#f4d23c', '#f4f1ea', '#2a63c8']);
    for (const name of cfg.landmarks || []) landmark(name, cfg);
    for (const c of cfg.corners || []) venue.labels.push({p: off(c.t, sideOf('outside', c.t) * 92, 22), text: c.name, small: true});
    venue.labels.push({p: off(laneTrackT(.74), inSign * 86, 50), text: 'PIT / 維修區'});
    scatterTrees(cfg.theme, key);
  }
  function bahrainScene() {
    const add = (x, z, h, paint) => addStatic(x, z, h, paint);
    for (let i = 0; i < 10; i++) {
      const z = -340 + i * 58;
      add(-530, z, 18, () => { const c = gridTeams[i]?.color || '#aab6c2'; box(-550, z, 62, 48, 35, '#d7d6c9'); path([[-487, z + 4, 5], [-487, z + 44, 5], [-487, z + 44, 24], [-487, z + 4, 24]], '#273441', 0, true); path([[-487, z, 27], [-487, z + 48, 27]], c, px(4)); path([[-548, z + 24, 36], [-490, z + 24, 36]], c, px(4)); });
    }
    add(-600, -100, 16, () => { box(-620, -350, 43, 640, 32, '#d3c5ae'); for (let i = 0; i < 15; i++) path([[-576, -336 + i * 40, 18], [-576, -311 + i * 40, 18]], '#425969', px(3)); });
    add(-315, -70, 30, () => grandstand(-350, -240, 60, 340));
    add(450, -550, 30, () => grandstand(420, -670, 60, 210));
    // Layered cylindrical hospitality tower, inspired by the Sakhir skyline.
    add(-555, 450, 60, () => { for (let i = 0; i < 6; i++) { prism(ring(-555, 450, 53 - i * 3, i * 19), i * 19 + 15, '#d6c6ae', '#6f858d'); path(ring(-555, 450, 57 - i * 3, i * 19 + 16), '#e7dac1', px(2), true); } prism(ring(-555, 450, 45, 114), 126, '#ded0b7', '#9b8b77'); });
    for (let i = 0; i < 9; i++) add(-704, -550 + i * 137, 20, () => palm(-704, -550 + i * 137));
    for (const [x, z] of [[-425, -610], [-430, 330], [510, -360], [440, 320], [-190, 650]]) add(x, z, 70, () => floodlight(x, z));
    for (let i = 0; i < 5; i++) add(400 + i * 42, 610, 8, () => box(400 + i * 42, 610, 28, 65, 16, ['#ddd2bb', '#637786', '#9a4340'][i % 3]));
    add(-421, -95, 10, () => { path([[-430, -540, 7], [-412, 350, 7]], '#bdc1b6', px(2)); for (let z = -530; z < 350; z += 55) path([[-430 + (z + 540) / 50, z, 0], [-430 + (z + 540) / 50, z, 22]], '#d1d6ce', px(1)); });
    venue.labels.push({p: [-540, -430, 55], text: 'PIT / 維修區'}, {p: [460, -690, 105], text: 'SAKHIR / 看台'});
    venue.flat.push(() => {
      for (let i = 0; i < 65; i++) { const x = -740 + (i * 173 % 1420), z = -790 + (i * 283 % 1570); path([[x, z], [x + 22, z + 3], [x + 42, z - 1]], i % 2 ? '#c6ad863d' : '#8d7a6038', px(1)); }
      const road = [[-690, -680], [-665, -400], [-665, 530], [-490, 680], [400, 720]];
      path(road, '#8c8675', Math.max(4, 40 * S)); dashed(road, '#cec5a7', px(1), [5, 8]);
      path([[-610, -450], [-470, -450], [-470, 320], [-610, 320]], '#99958a', 0, true);
      path([[-350, -300], [-260, -300], [-260, 220], [-350, 220]], '#7b8a6c', 0, true);
    });
  }

  // ---------------------------------------------------------------- flat layer (cached while the camera is still)
  function drawSky() {
    if (!SCENERY) { ctx.fillStyle = PLAIN_BG; ctx.fillRect(0, 0, width, height); return; }
    const theme = TRACKS[trackKey]?.theme || 'desert', g = ctx.createLinearGradient(0, 0, 0, height);
    const stops = {desert: ['#132638', '#665c60', '#c99570', '#81725f'], city: ['#2f5d93', '#7fa4c6', '#e3d3b4', '#9c9a83'], tropical: ['#2a6fb5', '#8fc0e2', '#e3eee6', '#7f9a7a'],
      park: ['#2c5d98', '#86b3dc', '#dfe9ea', '#8aa07a'], forest: ['#4b5864', '#8f9ba3', '#c2c8c8', '#6f7f72']}[theme];
    stops.forEach((c, i) => g.addColorStop([0, .42, .73, 1][i], c)); ctx.fillStyle = g; ctx.fillRect(0, 0, width, height);
    const wave = (base, amp, f1, f2, color, ph = 0) => { ctx.beginPath(); ctx.moveTo(0, height); for (let x = 0; x <= width + 24; x += 24) ctx.lineTo(x, height * base + Math.sin(x / f1 + ph) * amp + Math.cos(x / f2) * amp * .3); ctx.lineTo(width, height); ctx.closePath(); ctx.fillStyle = color; ctx.fill(); };
    if (theme === 'desert') {
      ctx.save(); ctx.fillStyle = '#f7cf94'; ctx.shadowColor = '#efb786'; ctx.shadowBlur = 40; ctx.beginPath(); ctx.arc(width * .81, height * .24, 22, 0, Math.PI * 2); ctx.fill(); ctx.restore();
      // Stable layered desert silhouette; decorative, not a geographic elevation model.
      for (let layer = 0; layer < 3; layer++) wave(.42 + layer * .08, 16, 105, 63, ['#625e64', '#877266', '#a88b70'][layer], layer * 2);
      return;
    }
    if (theme === 'park') {
      // Distant Alps north of Monza (decorative).
      ctx.beginPath(); ctx.moveTo(0, height * .5); for (let x = 0; x <= width + 30; x += 30) ctx.lineTo(x, height * (.36 + .05 * Math.abs(Math.sin(x / 90)) + .03 * Math.sin(x / 37))); ctx.lineTo(width, height * .5); ctx.closePath(); ctx.fillStyle = '#7f93a8'; ctx.fill();
      for (let x = 15; x < width; x += 60) { const y = height * (.36 + .05 * Math.abs(Math.sin(x / 90)) + .03 * Math.sin(x / 37)); ctx.fillStyle = '#eef3f6'; ctx.beginPath(); ctx.moveTo(x - 12, y + 9); ctx.lineTo(x, y - 2); ctx.lineTo(x + 12, y + 9); ctx.closePath(); ctx.fill(); }
      wave(.47, 6, 40, 23, '#4f6f45'); wave(.52, 5, 31, 17, '#5f7f4c'); return;
    }
    if (theme === 'forest') {
      // Ardennes: overcast sky, low cloud, forested hills.
      ctx.fillStyle = '#ffffff1f'; for (let i = 0; i < 7; i++) { ctx.beginPath(); ctx.ellipse(width * (i / 6), height * (.16 + (i % 3) * .05), width * .16, height * .035, 0, 0, Math.PI * 2); ctx.fill(); }
      wave(.4, 18, 140, 70, '#56685a'); wave(.45, 14, 95, 41, '#3f5844', 1); wave(.5, 10, 33, 14, '#2f4a35', 2);
      ctx.fillStyle = '#dfe5e41c'; ctx.fillRect(0, height * .38, width, height * .14); return;
    }
    if (theme === 'tropical') {
      ctx.fillStyle = '#ffffffd0'; for (let i = 0; i < 6; i++) { const cx = width * (.08 + i * .18), cyy = height * (.17 + (i % 2) * .06); for (let k = 0; k < 4; k++) { ctx.beginPath(); ctx.arc(cx + k * 16 - 24, cyy - (k % 2) * 8, 15 + (k % 3) * 4, 0, Math.PI * 2); ctx.fill(); } }
      wave(.45, 12, 120, 60, '#5c8a68'); wave(.5, 8, 46, 21, '#3d6b47', 1); return;
    }
    // City: São Paulo skyline over green hills.
    for (let x = 0; x < width; x += 18) { const h = (Math.sin(x * 1.7) * .5 + .5) * height * .1 + height * .03; ctx.fillStyle = (x / 18) % 3 ? '#7d8a99' : '#6d7a89'; ctx.fillRect(x, height * .47 - h, 15, h + 4); }
    wave(.49, 8, 70, 29, '#64824f'); wave(.53, 6, 40, 19, '#567745', 1);
  }
  function drawGround(wet) {
    const cfg = TRACKS[trackKey], theme = SCENERY ? THEMES[cfg?.theme] || THEMES.desert : {runoff: '#24343d', asphalt: '#3b4448'};
    if (SCENERY) {
    path([[-760, -820, -24], [720, -820, -24], [720, 820, -24], [-760, 820, -24]], '#61574c', 0, true);
    path([[-760, -820, 0], [720, -820, 0], [720, 820, 0], [-760, 820, 0]], cfg?.ground || '#b29c79', 0, true);
    if (cfg?.theme === 'park') for (let i = 0; i < 18; i++) { const x = -760 + i * 82; if (i % 2) path([[x, -820], [x + 41, -820], [x + 41, 820], [x, 820]], '#66954623', 0, true); }
    if (cfg?.theme === 'tropical') for (let z = -800; z < 820; z += 34) path([[-760, z], [720, z]], '#3f6d3333', px(1));
    if (cfg?.theme === 'forest') for (let i = 0; i < 40; i++) { const x = -740 + (i * 211 % 1440), z = -800 + (i * 337 % 1600); path(Array.from({length: 8}, (_, k) => [x + Math.cos(k * .785) * 60, z + Math.sin(k * .785) * 40]), '#34532f66', 0, true); }
    for (const f of venue.flat) f();
    if (!cfg?.handmade) {
      // Paddock tarmac behind the pit building.
      const s = inSign, T = laneTrackT;
      path([...offLine(T(-.02), T(1.02), s * 98, 0, .006), ...offLine(T(-.02), T(1.02), s * 152, 0, .006).reverse()], '#8f9391', 0, true);
      for (let i = 0; i < 11; i++) { const g = T(.057 + .0906 * i); path([off(g, s * 140), off(g, s * 150)], '#d8dcda', px(1)); }
    }
    if (theme.verge) path(points, theme.verge, Math.max(14, 150 * S));
    }
    path(points, theme.runoff, Math.max(10, 80 * S));
    if (SCENERY) for (const c of venue.corners) if (c.angle > 1.05) {
      const so = c.sign > 0 ? -1 : 1, line = offLine(c.t0, c.t1 + .008, so * 44, 0, .002);
      path(line, theme.gravel, Math.max(3, 34 * S));
    }
    path(points, '#e9ebe6', Math.max(6, 29.5 * S));
    path(points, wet ? '#1f2427' : theme.asphalt, Math.max(5, 26 * S));
    path(points, wet ? '#9fb3c41c' : '#ffffff08', Math.max(2, 8 * S));
    for (const c of venue.corners) for (const so of [-1, 1]) {
      const line = offLine(c.t0 - .002, c.t1 + .002, so * 14.6, 0, .0015);
      path(line, '#f1efe8', Math.max(1.5, 4.5 * S)); dashed(line, '#d8312a', Math.max(1.5, 4.5 * S), [Math.max(2, 6 * S), Math.max(2, 6 * S)]);
    }
    // Pit lane, then start/finish chequers and the grid.
    if (cfg?.handmade) {
      path([sample(pitInT), ...lane.map(q => [...q]), sample(pitOutT)], '#494c46', Math.max(3, 14 * S));
      for (let i = 0; i < 10; i++) path([[-473, -335 + i * 58], [-441, -335 + i * 58], [-441, -300 + i * 58], [-473, -300 + i * 58]], '#d8ceb4', px(1), true);
      drawFinishLine(); drawGrid(); return;
    }
    const s = inSign, T = laneTrackT, laneLine = lane;
    path([sample(pitInT), ...laneLine, sample(pitOutT)], '#3d4246', Math.max(3, 18 * S));
    dashed(offLine(T(0), T(1), s * 43), '#e8eae4', Math.max(1, 1 * S), [Math.max(2, 5 * S), Math.max(2, 4 * S)]);
    for (let i = 0; i < 11; i++) for (const d of [-.02, .02]) { const g = T(.057 + .0906 * i + d), w = .009; path(strip(g - w, g + w, 44, 49.5, s), '#e9e6dc', Math.max(1, .9 * S), true); }
    const across = (t, d0, d1) => [off(t, d0), off(t, d1)];
    path(across(pitInT, s * 13, s * 31), '#f2f0ea', Math.max(1, 1.2 * S)); path(across(pitOutT, s * 13, s * 31), '#f2f0ea', Math.max(1, 1.2 * S));
    drawFinishLine(); drawGrid();
  }
  function drawFinishLine() {
    const sq = 26 / 8, tStep = sq / total;
    for (let row = 0; row < 2; row++) for (let i = 0; i < 8; i++) path(strip(row * tStep, (row + 1) * tStep, -13 + i * sq, -13 + (i + 1) * sq, 1), (i + row) % 2 ? '#1c252a' : '#f1e9d9', 0, true);
  }
  const gridBoxes = () => gridTeams.length * 2 || 20; // two cars a team: 20 boxes, 22 from 2026
  function drawGrid() {
    for (let place = 1; place <= gridBoxes(); place++) {
      const tg = gridT(place), f = frameAt(tg), c = off(tg, gridSide(place)), w = 5.6;
      const a = [c[0] - f.rx * w, c[1] - f.rz * w, f.h], b = [c[0] + f.rx * w, c[1] + f.rz * w, f.h];
      path([[a[0] - f.tx * 6, a[1] - f.tz * 6, f.h], a, b, [b[0] - f.tx * 6, b[1] - f.tz * 6, f.h]], '#e6e8e2', Math.max(1, .9 * S));
    }
  }
  let groundCanvas = null, groundCtx = null, groundKey = '';
  function groundLayer(wet) {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const key = [trackKey, venueVersion, yaw.toFixed(5), tilt.toFixed(5), zoom.toFixed(4), pan[0].toFixed(2), pan[1].toFixed(2), width, height, dpr, wet ? 1 : 0, gridBoxes()].join('|');
    if (!groundCanvas) { groundCanvas = document.createElement?.('canvas') || null; groundCtx = groundCanvas?.getContext?.('2d') || null; }
    if (!groundCtx) return drawGround(wet);
    if (key !== groundKey) {
      groundCanvas.width = Math.max(1, Math.round(width * dpr)); groundCanvas.height = Math.max(1, Math.round(height * dpr));
      ctx = groundCtx; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, width, height);
      try { drawGround(wet); } finally { ctx = screenCtx; }
      groundKey = key;
    }
    ctx.drawImage(groundCanvas, 0, 0, width, height);
  }

  // ---------------------------------------------------------------- replay clock
  const tyreName = c => TYRE_NAMES[c] || c || '—';
  const flagOf = status => { const s = String(status ?? ''); return s.includes('5') ? 'RED' : s.includes('4') ? 'SC' : /[67]/.test(s) ? 'VSC' : s.includes('2') ? 'YELLOW' : 'GREEN'; };
  const interpolate = (a, b, f) => a.map((v, i) => v + (b[i] - v) * f);
  function followRoute(route, t) {
    const distance = [0]; for (let i = 1; i < route.length; i++) distance.push(distance.at(-1) + Math.hypot(route[i][0] - route[i - 1][0], route[i][1] - route[i - 1][1]));
    const target = Math.max(0, Math.min(1, t)) * distance.at(-1); let i = 1;
    while (i < route.length - 1 && distance[i] < target) i++;
    return interpolate(route[i - 1], route[i], (target - distance[i - 1]) / (distance[i] - distance[i - 1] || 1));
  }
  // aside: scene units beside the centre line on track (simulated cars run next to the real one, never inside it)
  function vehicleAt(segments, time, slot = .434, aside = 0) {
    if (!segments?.length) return null;
    let i = segments.findIndex(s => time <= s.end_time_s);
    const finished = time >= segments.at(-1).end_time_s; if (i < 0) i = segments.length - 1;
    const segment = segments[i], fraction = finished ? 1 : Math.max(0, Math.min(1, (time - segment.start_time_s) / (segment.duration_s || 1)));
    const previous = segments[i - 1], next = segments[i + 1], pit = segment.kind === 'pit';
    const grid = !pit && !previous && segment.grid_position; // lap 1 of the real race starts from the grid box
    const gridStart = grid ? gridT(grid) - GRID_NOSE / (total || 1) : 0; // car centre, nose just behind the box line
    let phase = 'track', p, direction, tyre = segment.compound, road = null, lane_road = null; // road: laps done + where the car is on the outline; lane_road: the same beside the pit lane
    if (pit) {
      const {station, entry, exit, facing} = pitRoutes(slot);
      lane_road = segment.lap - 1 + pitInT + (1 + pitOutT - pitInT) * fraction;
      if (fraction < .27) { phase = 'pit_entry'; p = followRoute(entry, fraction / .27); direction = followRoute(entry, Math.min(1, fraction / .27 + .01)); tyre = segment.from_compound || tyre; }
      else if (fraction < .7) { phase = 'pit_stop'; p = station; direction = facing; if (fraction < .48) tyre = segment.from_compound || tyre; }
      else { phase = 'pit_exit'; p = followRoute(exit, (fraction - .7) / .3); direction = followRoute(exit, Math.min(1, (fraction - .7) / .3 + .01)); }
    } else {
      // Join the approximate pit lane without adding extra time to the backend's timeline.
      const start = previous?.kind === 'pit' ? pitOutT : gridStart, end = next?.kind === 'pit' ? pitInT : 1;
      const trackProgress = start + (end - start) * fraction;
      road = (segment.progress_from ?? (segment.lap - 1)) + trackProgress;
      // Cars keep their side of the road for half a lap, then merge onto the centre line by the end of it.
      const side = grid ? gridSide(grid) * Math.min(1, 2 - 2 * fraction) : aside, at = t => side ? off(t, side) : sample(t);
      p = at(trackProgress); direction = at(trackProgress + .002);
    }
    const from = (segment.progress_from ?? (segment.lap - 1)) + gridStart, to = segment.progress_to ?? segment.lap;
    let j = i - 1, k = i + 1; while (j >= 0 && segments[j].kind === 'pit') j--; while (k < segments.length && segments[k].kind === 'pit') k++;
    const flagAt = s => s ? (s.scenario || s.track_status || 'GREEN') : null;
    return {prev_scenario: flagAt(segments[j]), next_scenario: flagAt(segments[k]), lap: segment.lap, compound: tyre, tyre_age: pit ? ((fraction < .48) ? segment.from_tyre_age ?? '—' : 0) : segment.tyre_age,
      phase, road, lane_road, progress: from + (to - from) * fraction, position: segment.position ?? null, scenario: segment.scenario || segment.track_status || 'GREEN',
      pit_loss_s: segment.pit_loss_s, finished, point: p, next: direction, segment};
  }
  function historicalTimeline(rows) {
    let time = 0; const segments = [];
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i], duration = Number(row.lap_time_s);
      if (!Number.isFinite(duration) || duration <= 0) continue;
      // Historic pit animation occupies a short part of the recorded lap; no pit loss is invented.
      const pitDuration = row.pit_in ? Math.min(22, duration * .25) : 0;
      const common = {lap: row.lap, compound: row.compound, tyre_age: row.tyre_age, position: row.position, track_status: row.track_status, scenario: flagOf(row.track_status), lap_time_s: duration};
      const add = (kind, seconds, fields = {}) => { segments.push({...common, kind, start_time_s: time, end_time_s: time + seconds, duration_s: seconds, ...fields}); time += seconds; };
      add('lap', duration - pitDuration, {progress_from: row.lap - 1, progress_to: row.lap});
      if (pitDuration) add('pit', pitDuration, {progress_from: row.lap, progress_to: row.lap, pit_loss_s: null, from_compound: row.compound, from_tyre_age: row.tyre_age, compound: rows[i + 1]?.compound || row.compound});
    }
    return segments;
  }
  const lapEndCache = new WeakMap();
  function lapEnds(segments) {
    if (!lapEndCache.has(segments)) { const ends = {}; for (const s of segments) if (s.kind === 'lap') ends[s.progress_to ?? s.lap] = s.end_time_s; lapEndCache.set(segments, ends); }
    return lapEndCache.get(segments);
  }
  function towerInterval(ahead, behind) {
    if (behind.out) return {text: 'OUT'};
    if (behind.pit) return {text: 'PIT'};
    const gapLaps = Math.floor(ahead.progress + 1e-9) - Math.floor(behind.progress + 1e-9);
    if (ahead.progress - behind.progress >= 1 && gapLaps >= 1) return {text: `+${gapLaps} LAP${gapLaps > 1 ? 'S' : ''}`, laps: gapLaps};
    const a = lapEnds(ahead.segments), b = lapEnds(behind.segments);
    for (let k = Math.floor(Math.min(ahead.progress, behind.progress) + 1e-9); k >= 1; k--) {
      if (Number.isFinite(a[k]) && Number.isFinite(b[k]) && a[k] <= playbackTime + 1e-6 && b[k] <= playbackTime + 1e-6) {
        let gap = b[k] - a[k];
        if (gap <= 0) {
          // The order changed after that line (a pit stop or a pass): time since the car ahead was where this car is now.
          const t = timeAtProgress(ahead.segments, behind.progress);
          gap = t != null && t <= playbackTime ? playbackTime - t : 0;
        }
        return {text: `+${gap.toFixed(3)}`, seconds: gap, lap: k};
      }
    }
    return {text: ''};
  }
  function timeAtProgress(segments, p) {
    for (const s of segments) {
      if (s.kind !== 'lap') continue;
      const from = s.progress_from ?? s.lap - 1, to = s.progress_to ?? s.lap;
      if (p >= from - 1e-9 && p <= to + 1e-9) return s.start_time_s + (s.end_time_s - s.start_time_s) * ((p - from) / ((to - from) || 1));
    }
    return null;
  }
  function fieldState() {
    // Simulation: live order from progress (finished cars by finish time, then running cars, then retirements).
    // Historical replay: the recorded position of each car's last completed lap, then the real classification.
    const entries = [{driver, team, segments: playback.selected, retired_after_lap: playback.selectedRetired, finish_position: playback.finish_position, selected: true}, ...playback.cars];
    const rows = entries.map(c => {
      const v = vehicleAt(c.segments, playbackTime, stationFor(c.team.name));
      const out = c.retired_after_lap != null && v?.finished;
      return {driver: c.driver, team: c.team, segments: c.segments, state: v, selected: !!c.selected, mate: !c.selected && c.team.name === team.name, out,
        finished: !!v?.finished && !out, finish_s: c.segments.at(-1)?.end_time_s, progress: v?.progress ?? 0, pit: v?.segment?.kind === 'pit', compound: v?.compound,
        recorded: v?.finished ? c.finish_position : v?.segment?.recorded_position, final: c.finish_position};
    });
    if (playback.historical) rows.sort((a, b) => (a.out - b.out) || (a.out && b.out ? a.final - b.final : ((a.recorded ?? 99) - (b.recorded ?? 99)) || (b.progress - a.progress)));
    else rows.sort((a, b) => (a.out - b.out) || (b.finished - a.finished) || (a.finished && b.finished ? a.finish_s - b.finish_s : b.progress - a.progress));
    rows.forEach((r, i) => { r.interval = i ? towerInterval(rows[i - 1], r) : {text: r.out ? 'OUT' : r.pit ? 'PIT' : 'Interval'}; });
    // The segment arrays stay internal to the scene.
    return rows.map(({segments, ...r}) => r);
  }
  // ---------------------------------------------------------------- simulated versions of our car (setGhosts)
  // Same clock and same track as the main car. Each knows how many seconds it is in front of the main car (gap_s, minus = behind).
  const GHOST_SIDE = [-9.5, 9.5];
  const playbackEnd = () => Math.max(playback.duration_s, ...playback.ghosts.map(g => g.segments.at(-1).end_time_s));
  // When a car was at this place of the track as drawn (laps done + part of the outline, also in the pit lane).
  function timeAtPlace(segments, place) {
    for (let i = 0; i < segments.length; i++) {
      const s = segments[i], done = s.kind === 'pit' ? s.lap - 1 : s.progress_from ?? s.lap - 1;
      const from = done + (s.kind === 'pit' ? pitInT : segments[i - 1]?.kind === 'pit' ? pitOutT : 0), to = done + (s.kind === 'pit' ? 1 + pitOutT : segments[i + 1]?.kind === 'pit' ? pitInT : 1);
      if (place >= from - 1e-9 && place <= to + 1e-9) return s.start_time_s + (s.end_time_s - s.start_time_s) * ((place - from) / ((to - from) || 1));
    }
    return null;
  }
  function gapToMain(segments, state, main) {
    // A car that has stopped for good (finish or retirement) is compared where it stopped.
    const place = v => v.road ?? v.lane_road, both = Math.min(place(state), place(main));
    const mine = main.finished ? both : place(state), theirs = state.finished ? both : place(main);
    const a = mine > theirs ? playbackTime : timeAtPlace(playback.selected, both), b = mine < theirs ? playbackTime : timeAtPlace(segments, both);
    return a == null || b == null ? null : a - b;
  }
  function ghostStates(main) {
    if (!main) return [];
    return playback.ghosts.flatMap((g, i) => {
      if (playbackTime < g.from_s - .001) return []; // before the decision there is only one car
      const v = vehicleAt(g.segments, playbackTime, stationFor(team.name), GHOST_SIDE[i % 2]), out = v.finished && g.retired_after_lap != null;
      return [{key: g.key, name: g.name, color: g.color, state: v, out, finished: v.finished && !out, compound: v.compound, tyre_age: v.tyre_age, phase: v.phase, lap: v.lap,
        position: v.finished ? g.finish_position : g.positions?.[Math.floor(v.progress + 1e-9)] ?? null, gap_s: gapToMain(g.segments, v, main)}];
    });
  }
  const gapWords = s => (s == null ? '' : Math.abs(s) < .05 ? ' · 一樣' : ` · ${s > 0 ? '快' : '慢'} ${Math.abs(s).toFixed(1)} 秒`);
  const SC_GAP = 110; // scene units ahead of the leader (about two car lengths)
  const SC_GARAGE = .97; // fraction along the pit lane, near the exit end
  function trackLeader(standings, selected) {
    const onTrack = (standings ? standings.filter(r => r.state && !r.out && !r.finished).map(r => r.state) : [selected])
      .filter(v => v && !v.finished && v.phase === 'track');
    return onTrack.length ? onTrack.reduce((a, b) => (b.road > a.road ? b : a)) : null;
  }
  // A simulation has flags per lap, not messages: the safety car is called when the leader starts the first SC lap
  // and comes in during the last one (VSC and red flag have no car on track).
  function simulatedPeriods() {
    const laps = new Map(), periods = [];
    for (const segments of [playback.selected, ...(playback.cars || []).map(c => c.segments)]) for (const g of segments || []) {
      if (g.kind !== 'lap' || g.scenario !== 'SC') continue;
      const l = laps.get(g.lap) || {start: Infinity, end: Infinity};
      laps.set(g.lap, {start: Math.min(l.start, g.start_time_s), end: Math.min(l.end, g.end_time_s)});
    }
    for (const lap of [...laps.keys()].sort((a, b) => a - b)) {
      const {start, end} = laps.get(lap), last = periods.at(-1);
      if (last?.lap === lap - 1) Object.assign(last, {lap, end_s: end, in_lap_s: start});
      else periods.push({kind: 'SC', lap, start_s: start, end_s: end, in_lap_s: (start + end) / 2});
    }
    return periods;
  }
  // ---------------------------------------------------------------- real race control (historical replay)
  // Flags switch at the real message times. Once deployed, the safety car waits at the pit exit, joins right
  // ahead of the leader, leads the field, and returns down the pit lane after "SAFETY CAR IN THIS LAP".
  const FLAG_ORDER = ['RED', 'SC', 'VSC', 'YELLOW'];
  function realFlag(t) {
    const rc = playback.raceControl;
    if (Number.isFinite(rc.chequered_s) && t >= rc.chequered_s) return 'CHEQUERED';
    const active = rc.periods.filter(p => p.start_s <= t && t < p.end_s);
    for (const kind of FLAG_ORDER) {
      const hit = active.find(p => p.kind === kind);
      if (hit) return kind === 'VSC' && Number.isFinite(hit.ending_s) && t >= hit.ending_s ? 'VSC_ENDING' : kind;
    }
    return 'GREEN';
  }
  const mod1 = x => ((x % 1) + 1) % 1, wrap = x => x - Math.floor(x + .5);
  function buildSafetyCarTracks(periods) {
    if (!total) return [];
    const gap = SC_GAP / total, dt = .5, EXIT_S = 5;
    const exitRoute = pitRoutes(SC_GARAGE).exit, entryRoute = pitRoutes(SC_GARAGE).entry;
    const laneRoute = [...entryRoute, ...exitRoute.slice(1)];
    const into = pitInT < .5 ? 1 : pitInT, out = pitOutT > .5 ? 0 : pitOutT;
    // Where every running car is on the road at time t (null in the pit lane), and the race leader (also while it is in the pit lane).
    const seen = new Map(), all = [playback.selected, ...(playback.cars || []).map(c => c.segments)];
    const roadAt = t => {
      if (!seen.has(t)) {
        const cars = all.map(segments => (segments?.length && t <= segments.at(-1).end_time_s ? vehicleAt(segments, t, .5) : null));
        const leader = cars.reduce((a, v) => (v && (!a || (v.road ?? v.lane_road) > (a.road ?? a.lane_road)) ? v : a), null);
        seen.set(t, {roads: cars.map(v => v?.road ?? null), leader: leader && {road: leader.road ?? leader.lane_road, progress: leader.progress, lapDur: Math.max(30, (leader.phase === 'track' && leader.segment.duration_s) || 100)}});
      }
      return seen.get(t);
    };
    // Deployed again before the restart: it never went in, so it is one run.
    const runs = [];
    for (const p of periods.filter(p => p.kind === 'SC')) {
      const last = runs.at(-1);
      if (last && p.start_s < last.end_s) Object.assign(last, {end_s: p.end_s, in_lap_s: p.in_lap_s, through_pit_lane_s: [...(last.through_pit_lane_s || []), ...(p.through_pit_lane_s || [])]});
      else runs.push({...p});
    }
    // One run of the safety car that joins the track at time `join`: its mode and place at every time step (`visit` can stop it).
    function drive(p, join, until, visit) {
      const lanes = [...(p.through_pit_lane_s || [])];
      let mode = p.deployed_before_start ? 'track' : 'exit'; // safety-car starts lead the field from the grid
      let s = null, u = 0, since = 0, inLap = null; // inLap: distance driven / to drive to the pit entry after "IN THIS LAP"
      for (let n = 0, t = p.start_s; t <= until; t = p.start_s + ++n * dt) {
        const {roads, leader} = roadAt(t), lapDur = leader?.lapDur || 100, pace = dt / lapDur;
        let leading = false;
        if ((mode === 'exit' || mode === 'track') && t >= p.end_s) mode = 'gone'; // ended by a red flag or the finish
        if (mode === 'exit') {
          u = Math.max(0, Math.min(1, 1 - (join - t) / EXIT_S));
          if (u >= 1) { mode = 'track'; s = out; }
        } else if (mode === 'track') {
          const from = s;
          let step = 0;
          if (leader) {
            // Stay ahead of the leader, and of a car that slips past the leader but does not drive away (it is about to pit).
            let front = 0;
            if (s !== null) {
              const later = roadAt(t + 60 * dt), room = mod1(s - leader.road);
              let clear = 1; // to the next car in front of the safety car: it never drives past one to make room
              for (let i = 0; i < roads.length; i++) {
                if (roads[i] === null) continue;
                const d = wrap(roads[i] - leader.road);
                if (d >= room) clear = Math.min(clear, d - room);
                else if (d > front && d < 2 * gap && !(later.roads[i] !== null && later.leader && wrap(later.roads[i] - later.leader.road) > 3 * gap)) front = d;
              }
              if (front) front = Math.max(0, Math.min(front, room + clear - 1.4 * gap));
            }
            const target = mod1(leader.road + front + gap);
            if (s === null) s = target;
            const ahead = wrap(target - s), infront = wrap(s - leader.road) >= -pace;
            // Too far ahead: slow down until the leader closes up. It never overtakes a leader that is in front of it.
            step = ahead < 0 || !infront ? .35 * pace : Math.min(ahead, 2.5 * pace);
            leading = infront && ahead > -.5 * gap && ahead - step < .5 * gap;
          }
          if (s !== null && Number.isFinite(p.in_lap_s) && t >= p.in_lap_s) {
            // Lights off: it pulls away from the leader and reaches the pit entry ~6 s before the restart.
            if (!inLap) {
              const enter = Math.max(p.in_lap_s + dt, p.end_s - 6); let distance = mod1(into - s);
              if (distance + .5 < (enter - t) / lapDur) distance += 1;
              inLap = {from: t, enter, distance, driven: 0};
            }
            const planned = inLap.distance * Math.min(1, (t - inLap.from) / (inLap.enter - inLap.from));
            step = Math.min(inLap.distance - inLap.driven, Math.max(planned - inLap.driven, leading ? step : 0));
            inLap.driven += step;
          }
          if (s !== null) s = mod1(s + step);
          if (inLap && inLap.distance - inLap.driven < 1e-6) { mode = 'entry'; since = t; }
          else if (lanes.length && lanes[0] <= t && from !== null && into < 1 && from < into && from + step >= into) { lanes.shift(); mode = 'lane'; u = 0; }
        }
        if (mode === 'entry') { u = Math.min(1, (t - since) / 15); if (u >= 1) mode = 'gone'; }
        if (mode === 'lane') { // beside the leader's place on the road, so it is still ahead at the pit exit
          const done = leader ? mod1(leader.road + gap - into) / (1 - into + out) : 1;
          if (done >= 1 && u > .5) { mode = 'track'; s = mod1(out + (done - 1) * (1 - into + out)); } else if (done < 1) u = Math.max(u, done);
        }
        if (visit({t, mode, s, u, progress: leading ? leader.progress + gap : null}) || mode === 'gone') break;
      }
    }
    // Seconds without leading the field, plus a penalty for every car that drives past it or that it drives past.
    function cost(p, join, until, limit = Infinity) {
      let lost = 0, before = null;
      drive(p, join, until, f => {
        if (f.progress === null) lost += dt;
        const places = f.mode === 'track' && f.s !== null ? roadAt(f.t).roads.map(road => (road === null ? null : wrap(road - f.s))) : null;
        if (before && places) places.forEach((d, i) => { if (d !== null && before[i] !== null && (d >= 0) !== (before[i] >= 0) && Math.abs(d - before[i]) < .2) lost += 60; });
        before = places;
        return lost >= limit;
      });
      return lost;
    }
    // The replay knows where every car will be: wait at the pit exit for the moment that puts it ahead of the leader soonest, with nobody driving past.
    function bestJoin(p) {
      if (p.deployed_before_start) return p.start_s;
      const until = Math.min(p.end_s, p.in_lap_s ?? Infinity, p.start_s + 300);
      let best = Infinity, least = cost(p, Infinity, until);
      for (let join = p.start_s + 1; join < Math.min(until, p.start_s + 240); join += 2) {
        if (join - p.start_s >= least) break; // waiting alone already costs more
        const c = cost(p, join, until, least); if (c < least) { least = c; best = join; }
      }
      return best;
    }
    const PHASE = {track: 'track', lane: 'pit_lane', exit: 'pit_exit', entry: 'pit_entry'};
    return runs.map(p => {
      const frames = [];
      drive(p, bestJoin(p), Math.min(p.end_s + 45, playback.duration_s), f => { frames.push(f); });
      const samples = frames.map(({t, mode, s, u, progress}) => {
        if (mode === 'gone' || (mode === 'track' && s === null)) return {t, point: null};
        if (mode === 'track') return {t, point: sample(s), next: sample(s + .002), phase: 'track', progress};
        const route = {exit: exitRoute, entry: entryRoute, lane: laneRoute}[mode];
        const next = u < .98 ? followRoute(route, u + .02) : mode === 'entry' ? along(Math.min(1, SC_GARAGE + .02)) : sample(out + .002);
        return {t, point: followRoute(route, u), next, phase: PHASE[mode], progress};
      });
      return {start_s: p.start_s, dt, samples};
    });
  }
  // The path depends on the outline, which loads after the race data on a new circuit: build it once that is in place.
  let scRuns = 0, scPath = {}; // kept while the same race is replayed, whichever driver or lap is chosen
  function safetyCarTracks() {
    if (trackKey !== loadingKey) return [];
    if (scPath.outline !== points || scPath.key !== playback.scKey) scPath = {outline: points, key: playback.scKey, tracks: buildSafetyCarTracks(playback.scPeriods)};
    return scPath.tracks;
  }
  function safetyCarAt(t) {
    for (const track of safetyCarTracks()) {
      const i = Math.floor((t - track.start_s) / track.dt);
      if (i < 0 || i >= track.samples.length) continue;
      const a = track.samples[i], b = track.samples[Math.min(i + 1, track.samples.length - 1)];
      if (!a.point) return null;
      const f = b.point ? (t - a.t) / track.dt : 0;
      return {phase: a.phase, progress: a.progress, point: interpolate(a.point, b.point || a.point, f), next: interpolate(a.next, b.next || a.next, f)};
    }
    return null;
  }
  function playbackInfo() {
    if (!playback) return {time_s: 0, duration_s: 0, mode: 'historical', playing: false, lap: 0, next_pit_s: null};
    const station = stationFor(team.name);
    const selected = vehicleAt(playback.selected, playbackTime, station);
    const standings = playback.cars ? fieldState() : null;
    const leader = trackLeader(standings, selected);
    const livePosition = standings ? standings.findIndex(r => r.selected) + 1 : null;
    let event = '賽道行駛';
    if (selected?.finished) event = '抵達終點';
    else if (selected?.phase === 'pit_entry') event = '進入維修區';
    else if (selected?.phase === 'pit_stop') event = `停車換胎 → ${tyreName(selected.segment.compound)}`;
    else if (selected?.phase === 'pit_exit') event = '換胎完成，駛回賽道';
    const flag = selected?.scenario; if (flag === 'SC' || flag === 'VSC') event = `${flag === 'SC' ? 'Safety Car' : 'Virtual Safety Car'} 期間 · ${event}`;
    const nextPit = [playback.selected, ...playback.ghosts.map(g => g.segments)].flatMap(segments => segments.find(s => s.kind === 'pit' && s.end_time_s > playbackTime + .001) || []).sort((a, b) => a.start_time_s - b.start_time_s)[0];
    if (standings && selected?.finished && playback.selectedRetired != null) event = '退賽';
    const running = standings ? standings.filter(r => r.state && !r.out && !r.finished) : selected && !selected.finished ? [{compound: selected.compound}] : [];
    const rainShare = running.length ? running.filter(r => RAIN_TYRES.has(r.compound)).length / running.length : 0;
    return {time_s: playbackTime, duration_s: playbackEnd(), mode: playback.mode, playing: moving, speed: playbackSpeed,
      lap: selected?.lap ?? playback.cutoff, compound: selected?.compound, tyre_age: selected?.tyre_age, event,
      next_pit_s: nextPit ? Math.max(playbackTime, nextPit.start_time_s) : null, selected,
      standings, position: livePosition, finish_position: playback.finish_position ?? null, historical: !!playback.historical, rain_share: rainShare,
      safety_car: safetyCarAt(playbackTime), ghosts: ghostStates(selected),
      flag: playback.raceControl ? realFlag(playbackTime) : leader ? (leader.scenario || 'GREEN') : 'GREEN',
      leader_lap: leader ? Math.min(leader.lap, playback.total_laps || leader.lap) : selected?.lap ?? null,
      race_time_s: Number.isFinite(playback.race_offset) ? playbackTime + playback.race_offset : null};
  }
  function publishFrame() {
    if (!playback) return;
    const info = playbackInfo(), s = info.selected;
    if (s) {
      compound = s.compound;
      el('scene-lap').textContent = `第 ${s.lap} 圈 / 共 ${playback.total_laps || '—'} 圈`;
      el('scene-tyre').textContent = `${tyreName(s.compound)} · ${s.tyre_age ?? '—'} 圈`;
      el('scene-position').textContent = info.standings ? (playback.historical ? `第 ${info.position} 名` : `模擬第 ${info.position} 名`) : info.mode === 'historical' && s.position ? `第 ${s.position} 名` : '電腦試算';
      el('scene-event').textContent = info.event;
    }
    const flag = ({RED: '紅旗', SC: 'Safety Car', VSC: 'Virtual Safety Car', VSC_ENDING: 'VSC 快結束', YELLOW: '黃旗'})[info.flag];
    el('minimap-info').textContent = `第 ${info.leader_lap ?? info.lap ?? '—'} / ${playback.total_laps || '—'} 圈 · ${driver}${info.position ? ` 第 ${info.position} 名` : ''}${flag ? ` · ${flag}` : ''}`;
    if (onFrame) onFrame(info);
  }
  // 2D 俯視小圖：和 3D 賽道用同一份賽道座標與車輛位置。
  function drawMini() {
    const c = miniCtx, w = miniWidth, h = miniHeight;
    if (!(w > 0) || !(h > 0)) return;
    c.clearRect(0, 0, w, h);
    if (!points.length || !supported) return;
    // 直的賽道轉成橫的，小圖才放得大。
    const span = i => Math.max(...points.map(p => p[i])) - Math.min(...points.map(p => p[i]));
    const turn = span(1) > span(0) ? p => [p[1], -p[0]] : p => p;
    const flat = points.map(turn), xs = flat.map(p => p[0]), zs = flat.map(p => p[1]), pad = 12;
    const x0 = Math.min(...xs), x1 = Math.max(...xs), z0 = Math.min(...zs), z1 = Math.max(...zs);
    const k = Math.min((w - 2 * pad) / (x1 - x0), (h - 2 * pad) / (z1 - z0));
    const at = point => { const p = turn(point); return [w / 2 + (p[0] - (x0 + x1) / 2) * k, h / 2 + (p[1] - (z0 + z1) / 2) * k]; };
    c.lineJoin = 'round';
    for (const [lineWidth, color] of [[6, '#33459e'], [3, '#dbe6ff']]) {
      c.beginPath(); points.forEach((p, i) => { const q = at(p); if (i) c.lineTo(q[0], q[1]); else c.moveTo(q[0], q[1]); });
      c.closePath(); c.lineWidth = lineWidth; c.strokeStyle = color; c.stroke();
    }
    const dot = (p, r, fill, ring) => { const q = at(p); c.beginPath(); c.arc(q[0], q[1], r, 0, Math.PI * 2); c.fillStyle = fill; c.fill(); c.lineWidth = r > 4 ? 2 : 1; c.strokeStyle = ring; c.stroke(); };
    const info = playback ? playbackInfo() : null, selected = info?.selected;
    for (const r of info?.standings || []) if (!r.selected && r.state && !r.out && !(r.finished && playbackTime > r.finish_s + 8)) dot(r.state.point, 3.5, look(r.team).color, '#0a1130');
    if (info?.safety_car) dot(info.safety_car.point, 4, '#ffd23f', '#0a1130');
    for (const g of info?.ghosts || []) if (!g.out) dot(g.state.point, 5, g.color, '#ffffff');
    if (!(info?.standings && playback.selectedRetired != null && selected?.finished)) dot(selected?.point || sample(progress), 6, team.ui, '#0a1130');
  }

  // ---------------------------------------------------------------- frame
  function draw() {
    camera();
    ctx.clearRect(0, 0, width, height);
    drawSky();
    if (!points.length || !supported) return;
    const info = playback ? playbackInfo() : null, selected = info?.selected;
    const p = selected?.point || sample(progress), next = selected?.next || sample((progress + .002) % 1);
    if (follow) { pan = moving ? [pan[0] + (p[0] - pan[0]) * .2, pan[1] + (p[1] - pan[1]) * .2] : [p[0], p[1]]; }
    const wet = false; // no wet-track visuals: rain is shown only in the timing tower, from the real weather record
    groundLayer(wet);
    const objects = [];
    for (const o of venue.statics) {
      const q = project([o.x, o.z, o.h]);
      if (q[0] < -260 || q[0] > width + 260 || q[1] < -260 || q[1] > height + 260) continue;
      objects.push({d: depthOf(o.x, o.z, o.h), paint: o.paint});
    }
    const add = (x, z, paint, h = 0) => objects.push({d: depthOf(x, z, h), paint});
    const others = (info?.standings || []).filter(r => !r.selected && r.state && !r.out && !(r.finished && playbackTime > r.finish_s + 8));
    for (const r of others) {
      const v = r.state; add(v.point[0], v.point[1], () => car(v.point, v.next, r.team, v.compound, wet), 5);
      if (v.phase === 'pit_stop') for (const [dx, dz] of [[-2.2, -2.2], [2.2, 2.2]].map(([a, b]) => [a * K, b * K])) add(v.point[0] + dx, v.point[1] + dz, () => box(v.point[0] + dx, v.point[1] + dz, .8 * K, .8 * K, 1.8 * K, look(r.team).color));
    }
    const sc = info?.safety_car;
    if (sc) add(sc.point[0], sc.point[1], () => safetyCar(sc.point, sc.next), 5);
    const selectedOut = info?.standings && playback.selectedRetired != null && selected?.finished;
    if (!selectedOut) add(p[0], p[1], () => car(p, next, team, selected?.compound || compound, wet), 5);
    // See-through and in their own colour, so they are never taken for a car that was really there.
    const ghosts = (info?.ghosts || []).filter(g => !g.out);
    for (const g of ghosts) add(g.state.point[0], g.state.point[1], () => { ctx.save(); ctx.globalAlpha = .6; car(g.state.point, g.state.next, {...team, color: g.color, accent: '#ffffff'}, g.compound, wet); ctx.restore(); }, 5);
    if (selected?.phase === 'pit_stop') {
      // Simple crew silhouettes make the stationary tyre change legible at laptop resolution.
      for (const [dx, dz] of [[-2.2, -2.2], [2.2, -2.2], [-2.2, 2.2], [2.2, 2.2]].map(([a, b]) => [a * K, b * K])) add(p[0] + dx, p[1] + dz, () => box(p[0] + dx, p[1] + dz, .8 * K, .8 * K, 1.8 * K, look(team).color));
    }
    objects.sort((a, b) => a.d - b.d).forEach(o => o.paint());
    const lift = h => h / Math.max(1, zoom * .45); // keep tags near their car when zoomed in
    for (const l of venue.labels) label(l.p, l.text, l.small ? '#dfe6dc' : '#e8ecdf', !!l.small);
    // Driver tags: only our car and the cars one place ahead and behind (tower order); a teammate there gets a full label.
    const order = info?.standings || [], me = order.findIndex(r => r.selected);
    const ahead = others.filter(r => order.indexOf(r) < me).at(-1), behind = others.find(r => order.indexOf(r) > me), placed = [];
    // A car with a note (a forecast about it) keeps its tag wherever it is.
    const tagged = new Set([...(selectedOut ? [] : [ahead, behind].filter(Boolean)), ...others.filter(r => playback.notes[r.driver])]);
    for (const r of tagged) {
      const q = r.state.point, note = playback.notes[r.driver] ? ` · ${playback.notes[r.driver]}` : '';
      if (r.mate) tag([q[0], q[1], (q[2] || 0) + lift(53)], `隊友 ${r.driver}${note}`, r.team, true, placed); else tag([q[0], q[1], (q[2] || 0) + lift(41)], r.driver + note, r.team, !!note, placed);
    }
    if (sc) label([sc.point[0], sc.point[1], (sc.point[2] || 0) + lift(47)], 'Safety Car', '#ffd23f');
    const doing = {track: '行駛', pit_entry: '進站', pit_stop: '換胎中', pit_exit: '出站'};
    if (!selectedOut) tag([p[0], p[1], (p[2] || 0) + lift(63)], `${driver} #${team.number} · ${ghosts.length ? `${playback.main_name} · ` : ''}${selected ? doing[selected.phase] : '這圈結束時'}`, team, true, placed);
    for (const g of ghosts) { const q = g.state.point; tag([q[0], q[1], (q[2] || 0) + lift(63)], g.name + (g.phase === 'track' ? gapWords(g.gap_s) : ` · ${doing[g.phase]}`), {color: g.color}, true, placed); }
    // No rain streaks on the track: rain is marked in the timing tower from the real weather record.
  }
  function tick(now) {
    raf = 0;
    if (last && moving && playback) {
      playbackTime = Math.min(playbackEnd(), playbackTime + Math.min(now - last, 200) / 1000 * playbackSpeed);
      if (playbackTime >= playbackEnd()) moving = false;
      publishFrame();
    }
    last = now;
    if (visible) draw();
    if (miniVisible) drawMini();
    if (moving && (visible || miniVisible) && !document.hidden && !reduced.matches) raf = requestAnimationFrame(tick);
  }
  function refresh() { if (!raf) { last = 0; raf = requestAnimationFrame(tick); } }
  new ResizeObserver(() => { const r = canvas.getBoundingClientRect(); width = r.width; height = r.height; const d = Math.min(devicePixelRatio || 1, 2); canvas.width = Math.round(width * d); canvas.height = Math.round(height * d); screenCtx.setTransform(d, 0, 0, d, 0, 0); groundKey = ''; refresh(); }).observe(canvas);
  new IntersectionObserver(entries => { visible = entries[0].isIntersecting; if (visible) refresh(); }).observe(canvas);
  new ResizeObserver(() => { const r = mini.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2); miniWidth = r.width; miniHeight = r.height; mini.width = Math.round(r.width * d); mini.height = Math.round(r.height * d); miniCtx.setTransform(d, 0, 0, d, 0, 0); refresh(); }).observe(mini);
  new IntersectionObserver(entries => { miniVisible = entries[0].isIntersecting; if (miniVisible) refresh(); }).observe(mini);
  document.addEventListener('visibilitychange', () => { last = 0; refresh(); });
  reduced.addEventListener('change', () => { if (reduced.matches) { moving = false; publishFrame(); } refresh(); });
  canvas.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', e => { if (!drag) return; yaw += (e.clientX - drag[0]) * .006; tilt = Math.max(.25, Math.min(1.55, tilt + (e.clientY - drag[1]) * .004)); drag = [e.clientX, e.clientY]; refresh(); });
  canvas.addEventListener('pointerup', () => drag = null); canvas.addEventListener('pointercancel', () => drag = null);
  canvas.addEventListener('keydown', e => { if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) return; e.preventDefault(); if (e.key === 'ArrowLeft') yaw -= .15; if (e.key === 'ArrowRight') yaw += .15; if (e.key === 'ArrowUp') tilt = Math.min(1.55, tilt + .1); if (e.key === 'ArrowDown') tilt = Math.max(.25, tilt - .1); refresh(); });
  const setFollow = on => { follow = on; if (!on) pan = [0, 0]; zoom = on ? Math.max(zoom, 3.2) : Math.min(zoom, 1.8); const b = el('scene-follow'); if (b) { b.setAttribute('aria-pressed', String(on)); b.textContent = on ? '看整條賽道' : '跟著我方車'; } refresh(); };
  el('scene-reset').onclick = () => { yaw = -.55; tilt = .72; zoom = fitZoom(yaw, tilt); setFollow(false); };
  el('scene-top').onclick = () => { yaw = 0; tilt = Math.PI / 2; zoom = fitZoom(yaw, tilt, 1.1); setFollow(false); };
  el('scene-in').onclick = () => { zoom = Math.min(follow ? 7 : 2.4, zoom + (follow ? .5 : .15)); refresh(); };
  el('scene-out').onclick = () => { zoom = Math.max(.65, zoom - (follow ? .5 : .15)); refresh(); };
  // Mouse wheel / trackpad zoom, same limits as the + / − buttons.
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    const factor = Math.exp(-Math.max(-120, Math.min(120, e.deltaY)) * .0015);
    zoom = Math.max(.65, Math.min(follow ? 7 : 3, zoom * factor)); refresh();
  }, {passive: false});
  if (el('scene-follow')) el('scene-follow').onclick = () => setFollow(!follow);

  // Play controls belong to app.js, which uses this clock for every replay control.
  window.raceScene = {
    update({race, rows = [], lap, selectedDriver}) {
      moving = false; playback = null; onFrame = null; last = 0; progress = 0;
      const key = String(race?.session_id || '').split('_')[1];
      supported = !!TRACKS[key]; driver = selectedDriver || '—';
      if (supported) setTrack(key);
      const identities = window.RACE_TEAMS?.[race?.session_id] || {};
      team = identities[driver] ? look(identities[driver]) : UNKNOWN;
      gridTeams = [...new Map(Object.values(identities).map(t => [t.name, look(t)])).values()];
      el('scene-team').textContent = `${team.name} · #${team.number}`;
      el('scene-team').style.setProperty('--team-color', team.color);
      el('scene-driver').style.color = team.ui;
      const row = rows.find(r => r.lap === lap); compound = row?.compound || 'HARD';
      el('scene-name').textContent = supported ? `${race.season} ${TRACKS[key].name}` : '沒有這條賽道的畫面';
      el('scene-lap').textContent = `第 ${lap} 圈 / 共 ${race?.total_laps || '—'} 圈`;
      el('scene-driver').textContent = driver;
      el('scene-tyre').textContent = row ? `${tyreName(compound)} · ${row.tyre_age ?? '—'} 圈` : '—';
      el('scene-position').textContent = row?.position ? `第 ${row.position} 名` : '—';
      el('scene-event').textContent = !row ? '沒有紀錄' : row.pit_in ? '進站' : row.pit_out ? '出站' : '行駛中';
      const line = el('pit-timeline'); line.replaceChildren();
      rows.filter(r => r.pit_in && r.lap <= lap).forEach(r => { const b = document.createElement('button'); b.className = 'pit-stop secondary'; b.textContent = `第 ${r.lap} 圈`; b.onclick = () => { el('lap').value = r.lap; el('lap').dispatchEvent(new Event('input')); }; line.append(b); });
      if (!line.children.length) line.textContent = '還沒進站';
      refresh();
    },
    loadPlayback({race, rows = [], selectedDriver, field = null, onFrame: callback}) {
      moving = false; last = 0; playbackTime = 0; driver = selectedDriver || driver; onFrame = typeof callback === 'function' ? callback : null;
      if (field?.cars?.length) {
        // Whole field: every car shares the same clock.
        const identities = window.RACE_TEAMS?.[race?.session_id] || {};
        const identity = c => identities[c.driver] ? look(identities[c.driver]) : teamByName(c.team);
        const mine = field.cars.find(c => c.driver === (field.selected_driver || driver)) || field.cars[0];
        playback = {ghosts: [], notes: {}, main_name: '', mode: field.historical ? 'historical' : 'field', historical: !!field.historical, selected: mine.segments,
          cars: field.cars.filter(c => c !== mine).map(c => ({driver: c.driver, team: identity(c), segments: c.segments, retired_after_lap: c.retired_after_lap, finish_position: c.finish_position})),
          selectedRetired: mine.retired_after_lap, finish_position: mine.finish_position,
          duration_s: field.duration_s || 0, total_laps: race?.total_laps,
          cutoff: field.cutoff_lap, race_offset: field.historical ? 0 : field.race_elapsed_at_t0_s ?? null,
          raceControl: field.historical && field.race_control?.periods ? field.race_control : null};
        playback.scPeriods = playback.raceControl ? playback.raceControl.periods : simulatedPeriods();
        playback.scKey = playback.raceControl ? JSON.stringify([race?.session_id, field.cars.length, playback.duration_s, playback.scPeriods]) : ++scRuns;
        publishFrame(); refresh(); return playbackInfo();
      }
      const selected = historicalTimeline(rows);
      playback = {ghosts: [], notes: {}, main_name: '', mode: 'historical', selected, duration_s: selected.at(-1)?.end_time_s || 0, total_laps: race?.total_laps, cutoff: 0, race_offset: 0};
      playback.scPeriods = simulatedPeriods(); playback.scKey = ++scRuns;
      publishFrame(); refresh(); return playbackInfo();
    },
    // Other versions of our car on the same clock, drawn see-through next to the main one. They replace the previous
    // ones; the race goes on where it is. Each: {key, name, color, segments, from_s, positions, finish_position, retired_after_lap}.
    setGhosts(ghosts, mainName = '') {
      if (!playback) return playbackInfo();
      playback.ghosts = (ghosts || []).filter(g => g.segments?.length); playback.main_name = mainName;
      playbackTime = Math.min(playbackTime, playbackEnd());
      publishFrame(); refresh(); return playbackInfo();
    },
    // Short texts behind the name tags of other cars, by driver code.
    setNotes(notes) { if (playback) { playback.notes = notes || {}; refresh(); } },
    play() {
      if (!playback || !playback.duration_s || reduced.matches) return playbackInfo();
      if (playbackTime >= playbackEnd()) playbackTime = 0;
      moving = true; last = 0; publishFrame(); refresh(); return playbackInfo();
    },
    pause() { moving = false; last = 0; publishFrame(); refresh(); return playbackInfo(); },
    seek(time_s) {
      moving = false; last = 0; playbackTime = Math.max(0, Math.min(playback ? playbackEnd() : 0, Number(time_s) || 0));
      publishFrame(); refresh(); return playbackInfo();
    },
    setSpeed(speed) { if (Number.isFinite(Number(speed))) playbackSpeed = Math.max(.25, Math.min(120, Number(speed))); publishFrame(); return playbackInfo(); },
    getPlaybackState() { return playbackInfo(); },
    getCamera() { return {follow, zoom, pan: [...pan], track: trackKey, elevationRange, objects: venue.statics.length, corners: venue.corners.length}; }
  };
  // Upstream outlines do not say where the timing line is or which way they run. `start` (outline
  // vertex at the start line; 139.48 = 48% of the way to the next one) and `reverse` come from a real lap and
  // the real starting grid (scripts/align_outlines.py, reports/outline_alignment.json); t = 0 is then the start line.
  function orient(coords, cfg) {
    const closed = coords.length > 1 && coords[0][0] === coords.at(-1)[0] && coords[0][1] === coords.at(-1)[1];
    let open = closed ? coords.slice(0, -1) : coords.slice();
    const at = ((cfg?.start || 0) % open.length + open.length) % open.length, whole = Math.floor(at), part = at - whole;
    const s = part ? whole + 1 : whole;
    if (part) { const a = open[whole], b = open[s % open.length]; open.splice(s, 0, [a[0] + (b[0] - a[0]) * part, a[1] + (b[1] - a[1]) * part]); }
    open = [...open.slice(s), ...open.slice(0, s)];
    if (cfg?.reverse) open = [open[0], ...open.slice(1).reverse()];
    return [...open, open[0]];
  }
  function setTrack(key) {
    if (!TRACKS[key] || key === loadingKey) return;
    loadingKey = key;
    Promise.all([fetch('/static/' + TRACKS[key].file).then(r => { if (!r.ok) throw Error('賽道資料載入失敗'); return r.json(); }), elevationData]).then(([data, elevations]) => {
      if (loadingKey !== key) return;
      const coords = orient(data.features[0].geometry.coordinates, TRACKS[key]);
      if (key === 'bahrain') {
        points = coords.map(([lon, lat]) => [(lon - 50.5143) * 111320 * Math.cos(26.0315 * Math.PI / 180), -(lat - 26.0315) * 111320]);
      } else {
        // Local metres around the outline centre, scaled to the same scene size as Bahrain.
        const lons = coords.map(c => c[0]), lats = coords.map(c => c[1]);
        const lon0 = (Math.min(...lons) + Math.max(...lons)) / 2, lat0 = (Math.min(...lats) + Math.max(...lats)) / 2;
        const local = coords.map(([lon, lat]) => [(lon - lon0) * 111320 * Math.cos(lat0 * Math.PI / 180), -(lat - lat0) * 111320]);
        const xs = local.map(q => q[0]), zs = local.map(q => q[1]);
        const k = 1300 / Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...zs) - Math.min(...zs));
        points = local.map(([x, z]) => [x * k - 20, z * k]);
      }
      lengths = [0]; for (let i = 1; i < points.length; i++) lengths.push(lengths[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1])); total = lengths.at(-1);
      const profile = elevations.tracks[key];
      if (!profile?.heights_m?.length) throw Error('此賽道缺少高程資料');
      elevationRange = profile.height_range_m;
      const heights = profile.heights_m, heightScale = total / profile.distance_m;
      points = points.map((p, i) => { const t = lengths[i] / total * (heights.length - 1), a = Math.min(Math.floor(t), heights.length - 2), f = t - a; return [p[0], p[1], (heights[a] * (1 - f) + heights[a + 1] * f) * heightScale]; });
      trackKey = key;
      // Screen-space shoelace: positive = clockwise, so the infield is on the right of the race direction.
      let area = 0; for (let i = 0; i < points.length; i++) { const a = points[i], b = points[(i + 1) % points.length]; area += a[0] * b[1] - b[0] * a[1]; }
      inSign = area >= 0 ? 1 : -1;
      if (key === 'bahrain') { lane = [[-456, 150, sample(.955)[2]], [-456, -380, sample(.095)[2]]]; laneT = null; pitInT = .955; pitOutT = .095; }
      else setupPitLane();
      laneLengths = [0]; for (let i = 1; i < lane.length; i++) laneLengths.push(laneLengths[i - 1] + Math.hypot(lane[i][0] - lane[i - 1][0], lane[i][1] - lane[i - 1][1]));
      buildVenue(key); groundKey = '';
      if (!follow) zoom = fitZoom();
      refresh();
    }).catch(e => { if (loadingKey === key) { loadingKey = null; el('scene-name').textContent = e.message; } });
  }
  setTrack('bahrain');
})();
