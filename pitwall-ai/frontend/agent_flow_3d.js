// Agent 運作 3D 場景（three.js r160，本機檔案，不需 CDN）。
// 狀態由 agent_flow.js 提供（window.pitwallFlow.snapshot()）；這裡只負責畫面與互動：
// 拖曳旋轉、滾輪縮放、右鍵（或 Shift）拖曳平移、點角色聚焦、雙擊空白處或「重設視角」回到預設。
import * as THREE from "/static/vendor/three.module.min.js";
import { catFigure, animateCat } from "/static/cat_3d.js?v=app20261225j";

const $ = id => document.getElementById(id);
const canvas = $("flow-canvas"), stage = $("flow-stage");

function webglAvailable() {
  try {
    const probe = document.createElement("canvas");
    const gl = probe.getContext("webgl2") || probe.getContext("webgl");
    if (!gl) return false;
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return true;
  } catch (error) {
    return false;
  }
}

if (canvas && stage && webglAvailable()) {
  try {
    init();
  } catch (error) {
    window.pitwallFlow3d = { ready: false };
    console.warn("Agent 3D 場景無法啟動，改用文字狀態。", error);
  }
}

function init() {
  const ADD = THREE.AdditiveBlending;
  const FAR = 54;  // 鏡頭最遠距離；對話拉寬、場景變窄時才會用到
  const UX = 3.9, UZ = 4.7;  // world units per board grid step (rows further apart so figures do not hide each other)
  const DESC = {
    user: "你的問題從這裡送出，回答也回到這裡",
    agent: "查資料、跑模擬、寫回答",
    supervisor: "看懂問題、分派工作、把數字寫成回答",
    data: "查目前狀況與換胎紀錄",
    strategy: "用模擬器算各種進站辦法",
    review: "檢查回答有沒有說錯或說過頭",
    check: "核對回答裡的每個數字",
    db: "比賽計時、輪胎與進站資料",
    sim: "全場多車比賽模擬器",
  };
  const STATE_ZH = { idle: "等待中", active: "正在做", done: "完成", failed: "被擋下", skipped: "這次沒用到" };

  // ---- renderer, camera, lights ---------------------------------------------
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "low-power" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.setClearColor(0x000000, 0);

  const scene = new THREE.Scene();
  scene.fog = new THREE.Fog(0x080c26, 24, 50);
  const camera = new THREE.PerspectiveCamera(32, 2, 0.1, 200);

  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(environmentScene(), 0.04).texture;
  pmrem.dispose();

  scene.add(new THREE.HemisphereLight(0xb8c6ff, 0x0b1030, 0.75));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(7, 15, 10);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  Object.assign(sun.shadow.camera, { left: -15, right: 15, top: 15, bottom: -15, near: 1, far: 45 });
  sun.shadow.bias = -0.0006;
  scene.add(sun);
  const rim = new THREE.DirectionalLight(0x5fd4ff, 1.2);
  rim.position.set(-10, 7, -9);
  scene.add(rim);
  const focusLight = new THREE.PointLight(0x7fe8ff, 0, 9, 1.6);
  scene.add(focusLight);

  // ---- textures -----------------------------------------------------------------
  function canvasTexture(draw, w = 128, h = 128, color = true) {
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    draw(c.getContext("2d"), w, h);
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = color ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    return t;
  }
  const GLOW = canvasTexture((g, w, h) => {
    const r = g.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
    r.addColorStop(0, "rgba(255,255,255,1)"); r.addColorStop(0.22, "rgba(255,255,255,.55)"); r.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = r; g.fillRect(0, 0, w, h);
  });
  const FADE = canvasTexture((g, w, h) => {
    const l = g.createLinearGradient(0, 0, 0, h);
    l.addColorStop(0, "#000"); l.addColorStop(1, "#fff");
    g.fillStyle = l; g.fillRect(0, 0, w, h);
  }, 4, 64, false);

  function environmentScene() {
    const env = new THREE.Scene();
    env.add(new THREE.Mesh(new THREE.BoxGeometry(24, 14, 24), new THREE.MeshBasicMaterial({ color: 0x1a2357, side: THREE.BackSide })));
    const panel = (w, h, color, pos, rot) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide }));
      m.position.set(...pos); m.rotation.set(...rot); env.add(m);
    };
    panel(10, 4, 0xffffff, [0, 6.9, 0], [Math.PI / 2, 0, 0]);
    panel(5, 7, 0x8fd8ff, [-11.9, 2, 0], [0, Math.PI / 2, 0]);
    panel(6, 4, 0xffd9b8, [11.9, 3, -4], [0, -Math.PI / 2, 0]);
    return env;
  }

  // Materials remember their base colour so a node can be dimmed (waiting / unused) and restored.
  function mat(type, params) {
    const m = type === "phys" ? new THREE.MeshPhysicalMaterial(params) : type === "std" ? new THREE.MeshStandardMaterial(params)
      : type === "line" ? new THREE.LineBasicMaterial(params) : new THREE.MeshBasicMaterial(params);
    m.userData.base = m.color.clone();
    m.userData.opacity = m.opacity;
    return m;
  }
  const holo = color => ({
    fill: mat("basic", { color, transparent: true, opacity: 0.2, blending: ADD, depthWrite: false, side: THREE.DoubleSide }),
    wire: mat("basic", { color, wireframe: true, transparent: true, opacity: 0.4, blending: ADD, depthWrite: false }),
    line: mat("line", { color, transparent: true, opacity: 0.95, blending: ADD, depthWrite: false }),
  });

  // ---- static backdrop ------------------------------------------------------------
  const floor = new THREE.Mesh(new THREE.CircleGeometry(48, 96), new THREE.MeshStandardMaterial({ color: 0x0c1440, roughness: 0.85, metalness: 0.2 }));
  floor.rotation.x = -Math.PI / 2; floor.position.y = -0.62; floor.receiveShadow = true;
  scene.add(floor);
  const grid = new THREE.GridHelper(80, 80, 0x3a52c4, 0x1c2a7a);
  grid.position.y = -0.6; grid.material.transparent = true; grid.material.opacity = 0.4;
  scene.add(grid);
  const halo = new THREE.Mesh(new THREE.PlaneGeometry(18, 18), new THREE.MeshBasicMaterial({ map: GLOW, color: 0x3653ff, transparent: true, opacity: 0.4, blending: ADD, depthWrite: false }));
  halo.rotation.x = -Math.PI / 2; halo.position.y = -0.59;
  scene.add(halo);
  const DUST = 160, dustPos = new Float32Array(DUST * 3);
  for (let i = 0; i < DUST; i++) dustPos.set([(Math.random() - 0.5) * 30, Math.random() * 8, (Math.random() - 0.5) * 20], i * 3);
  const dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute("position", new THREE.BufferAttribute(dustPos, 3));
  const dust = new THREE.Points(dustGeo, new THREE.PointsMaterial({ color: 0x7fe8ff, size: 0.06, transparent: true, opacity: 0.55, blending: ADD, depthWrite: false }));
  scene.add(dust);

  // ---- figures ------------------------------------------------------------------------
  function robotFigure(chest) {
    const g = new THREE.Group();
    const white = mat("phys", { color: 0xf2f4ff, roughness: 0.2, metalness: 0, clearcoat: 1, clearcoatRoughness: 0.1 });
    const grey = mat("std", { color: 0xaab4e0, roughness: 0.35, metalness: 0.4 });
    const visor = mat("phys", { color: 0x0b1030, roughness: 0.06, metalness: 0.6, clearcoat: 1 });
    const eye = mat("basic", { color: 0x8ff6ff });
    const chestMat = mat("basic", { color: new THREE.Color(chest) });
    const add = (geo, m, x, y, z, sx = 1, sy = 1, sz = 1) => {
      const o = new THREE.Mesh(geo, m); o.position.set(x, y, z); o.scale.set(sx, sy, sz); o.castShadow = true; g.add(o); return o;
    };
    add(new THREE.CylinderGeometry(0.4, 0.5, 0.62, 40), white, 0, 0.31, 0);
    add(new THREE.SphereGeometry(0.4, 40, 16, 0, Math.PI * 2, 0, Math.PI / 2), white, 0, 0.62, 0, 1, 0.4, 1);
    add(new THREE.CylinderGeometry(0.15, 0.19, 0.2, 24), grey, 0, 0.74, 0);
    add(new THREE.SphereGeometry(0.62, 48, 32), white, 0, 1.3, 0);
    add(new THREE.SphereGeometry(0.5, 48, 32), visor, 0, 1.29, 0.34, 1.06, 0.64, 0.62);
    const eyes = [-0.17, 0.17].map(x => add(new THREE.CapsuleGeometry(0.05, 0.1, 4, 12), eye, x, 1.3, 0.66));
    [-0.63, 0.63].forEach(x => { add(new THREE.CylinderGeometry(0.14, 0.14, 0.09, 24), grey, x, 1.3, 0).rotation.z = Math.PI / 2; });
    add(new THREE.CylinderGeometry(0.025, 0.025, 0.34, 8), grey, 0, 2.05, 0);
    const tip = add(new THREE.SphereGeometry(0.07, 16, 12), eye, 0, 2.24, 0);
    add(new THREE.SphereGeometry(0.075, 16, 12), chestMat, -0.16, 0.42, 0.45, 1, 0.7, 0.5);
    [[-0.17, 0x5fe8ff], [0.17, 0x5fe8ff]].forEach(([x, c]) => {
      const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: c, transparent: true, blending: ADD, depthWrite: false }));
      sp.material.userData.base = sp.material.color.clone(); sp.position.set(x, 1.3, 0.72); sp.scale.set(0.32, 0.32, 1); g.add(sp);
    });
    const chestGlow = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: new THREE.Color(chest), transparent: true, blending: ADD, depthWrite: false }));
    chestGlow.material.userData.base = chestGlow.material.color.clone(); chestGlow.position.set(-0.16, 0.42, 0.5); chestGlow.scale.set(0.4, 0.4, 1); g.add(chestGlow);
    const beam = new THREE.Group();
    const dotMat = mat("basic", { color: 0x7fe8ff, transparent: true, opacity: 0.9, blending: ADD, depthWrite: false });
    for (let i = 0; i < 6; i++) { const d = new THREE.Mesh(new THREE.SphereGeometry(0.035, 8, 6), dotMat); d.position.y = 2.42 + i * 0.17; beam.add(d); }
    beam.visible = false; g.add(beam);
    g.userData = { eyes, tip, beam, top: 2.45 };
    return g;
  }

  function hologram(key) {
    const g = new THREE.Group();
    const color = key === "check" ? 0x7ff0b8 : 0x7fe8ff;
    const m = holo(color);
    const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 0.35, 1.7, 32, 1, true),
      mat("basic", { color, alphaMap: FADE, transparent: true, opacity: 0.45, blending: ADD, depthWrite: false, side: THREE.DoubleSide }));
    beam.position.y = 0.85; g.add(beam);
    const spin = new THREE.Group(); g.add(spin);
    const solid = (geo, y, sx = 1, sy = 1, sz = 1, wire = true) => {
      const a = new THREE.Mesh(geo, m.fill); a.position.y = y; a.scale.set(sx, sy, sz); spin.add(a);
      if (wire) { const b = new THREE.Mesh(geo, m.wire); b.position.y = y; b.scale.set(sx, sy, sz); spin.add(b); }
      return a;
    };
    const edges = (geo, y, x = 0, z = 0) => { const l = new THREE.LineSegments(new THREE.EdgesGeometry(geo, 20), m.line); l.position.set(x, y, z); spin.add(l); return l; };
    if (key === "db") {
      [0.85, 1.22, 1.59].forEach(y => { const geo = new THREE.CylinderGeometry(0.58, 0.58, 0.26, 32); solid(geo, y, 1, 1, 1, false); edges(geo, y); });
    } else if (key === "sim") {
      const screen = new THREE.PlaneGeometry(1.7, 1.05);
      solid(screen, 1.45, 1, 1, 1, false); edges(screen, 1.45);
      const chart = [[-0.65, -0.3], [-0.3, 0.02], [0.0, -0.1], [0.3, 0.32], [0.65, 0.18]].map(([x, y]) => new THREE.Vector3(x, 1.45 + y, 0.01));
      spin.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(chart), m.line));
      const stand = new THREE.CylinderGeometry(0.04, 0.04, 0.5, 8); solid(stand, 0.7, 1, 1, 1, false);
    } else if (key === "check") {
      const s = new THREE.Shape();
      s.moveTo(0, 0.62); s.lineTo(0.5, 0.45); s.lineTo(0.5, 0.05); s.quadraticCurveTo(0.48, -0.38, 0, -0.62);
      s.quadraticCurveTo(-0.48, -0.38, -0.5, 0.05); s.lineTo(-0.5, 0.45); s.closePath();
      const shield = new THREE.ExtrudeGeometry(s, { depth: 0.1, bevelEnabled: false }); shield.translate(0, 0, -0.05);
      solid(shield, 1.4, 1, 1, 1, false); edges(shield, 1.4);
      const tick = [[-0.22, 0.0], [-0.05, -0.18], [0.25, 0.2]].map(([x, y]) => new THREE.Vector3(x, 1.4 + y, 0.07));
      spin.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(tick), m.line));
    }
    g.userData = { spin, top: 2.35, holo: true };
    return g;
  }

  function bookFigure() {
    const g = new THREE.Group();
    const m = holo(0xffcf7a);
    [-1, 1].forEach(side => {
      const page = new THREE.PlaneGeometry(0.34, 0.44);
      const p = new THREE.Mesh(page, m.fill); p.position.x = side * 0.15; p.rotation.y = side * 0.45; g.add(p);
      const l = new THREE.LineSegments(new THREE.EdgesGeometry(page), m.line); l.position.copy(p.position); l.rotation.copy(p.rotation); g.add(l);
    });
    g.visible = false;
    return g;
  }

  function buildNode(key, hub, chest) {
    const group = new THREE.Group();
    const w = hub ? 2.9 : 2.1, h = 0.6;
    const ped = new THREE.Mesh(new THREE.BoxGeometry(w, h, w), mat("std", { color: 0x1b245f, roughness: 0.45, metalness: 0.5 }));
    ped.position.y = -h / 2; ped.castShadow = true; ped.receiveShadow = true; group.add(ped);
    const top = new THREE.Mesh(new THREE.BoxGeometry(w * 0.74, 0.04, w * 0.74),
      mat("std", { color: 0x2d3b92, roughness: 0.3, metalness: 0.5, emissive: 0x101a55, emissiveIntensity: 0.6 }));
    top.position.y = 0.01; top.receiveShadow = true; group.add(top);
    const edgeMat = new THREE.LineBasicMaterial({ color: 0x5d6fe0, transparent: true, opacity: 0.95 });
    const rimLines = new THREE.LineSegments(new THREE.EdgesGeometry(ped.geometry), edgeMat); rimLines.position.copy(ped.position); group.add(rimLines);
    const inset = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(w * 0.74, w * 0.74)), edgeMat);
    inset.rotation.x = -Math.PI / 2; inset.position.y = 0.04; group.add(inset);
    const ring = new THREE.Mesh(new THREE.RingGeometry(w * 0.52, w * 0.57, 64),
      new THREE.MeshBasicMaterial({ color: 0x7fe8ff, transparent: true, opacity: 0, blending: ADD, depthWrite: false, side: THREE.DoubleSide }));
    ring.rotation.x = -Math.PI / 2; ring.position.y = 0.06; group.add(ring);
    if (hub) {
      [1.12, 1.4].forEach(r => {
        const hr = new THREE.Mesh(new THREE.RingGeometry(r, r + 0.035, 72), mat("basic", { color: 0x6fd8ff, transparent: true, opacity: 0.55, blending: ADD, depthWrite: false, side: THREE.DoubleSide }));
        hr.rotation.x = -Math.PI / 2; hr.position.y = 0.05; group.add(hr);
      });
      const glass = new THREE.Mesh(new THREE.CylinderGeometry(1.08, 1.08, 3.1, 56, 1, true),
        mat("basic", { color: 0x7fb4ff, alphaMap: FADE, transparent: true, opacity: 0.22, blending: ADD, depthWrite: false, side: THREE.DoubleSide }));
      glass.position.y = 1.55; group.add(glass);
      const lid = new THREE.Mesh(new THREE.TorusGeometry(1.08, 0.012, 6, 72), mat("basic", { color: 0x8ff0ff, transparent: true, opacity: 0.6, blending: ADD, depthWrite: false }));
      lid.rotation.x = Math.PI / 2; lid.position.y = 3.1; group.add(lid);
    }
    const figure = chest ? robotFigure(chest) : key === "user" ? catFigure(mat) : hologram(key);
    const scale = hub ? 1.25 : 1;
    figure.scale.setScalar(scale);
    group.add(figure);
    const book = bookFigure(); book.position.set(-1.0, 2.1, 0.2); figure.add(book);
    const hit = new THREE.Mesh(new THREE.BoxGeometry(w, 3.6, w), new THREE.MeshBasicMaterial());
    hit.position.y = 1.2; hit.visible = false; hit.userData.key = key; group.add(hit);
    return { key, group, figure, ring, edgeMat, hit, book, hub, w, scale, top: figure.userData.top * scale, state: "idle", yaw: 0 };
  }

  function buildEdge(spec, toWorld) {
    const pts = spec.pts.map(p => toWorld(p, 0.03));
    const path = new THREE.CurvePath();
    for (let i = 0; i < pts.length - 1; i++) path.add(new THREE.LineCurve3(pts[i], pts[i + 1]));
    const segments = Math.max(12, (pts.length - 1) * 28);
    const group = new THREE.Group();
    const core = new THREE.Mesh(new THREE.TubeGeometry(path, segments, 0.05, 8, false), new THREE.MeshBasicMaterial({ color: 0x2c3c8c }));
    const glow = new THREE.Mesh(new THREE.TubeGeometry(path, segments, 0.15, 8, false),
      new THREE.MeshBasicMaterial({ color: 0x5fd4ff, transparent: true, opacity: 0, blending: ADD, depthWrite: false }));
    group.add(core, glow);
    const viaMat = new THREE.MeshBasicMaterial({ color: 0x2c3c8c });
    pts.slice(1, -1).forEach(p => { const v = new THREE.Mesh(new THREE.SphereGeometry(0.1, 12, 8), viaMat); v.position.copy(p); group.add(v); });
    group.visible = !spec.hidden;
    return { group, path, core, glow, viaMat, hidden: Boolean(spec.hidden) };
  }

  // ---- board (rebuilt when switching between one Agent and four) ------------------------
  let board = null;
  const labelsBox = $("flow-labels");

  function dispose(obj) {
    obj.traverse(o => {
      o.geometry?.dispose?.();
      (Array.isArray(o.material) ? o.material : [o.material]).forEach(m => m?.dispose?.());
    });
  }

  function build(snap) {
    if (board) { scene.remove(board.root); dispose(board.root); }
    const root = new THREE.Group();
    const cells = Object.values(snap.layout.grid);
    const ci = (Math.min(...cells.map(c => c[0])) + Math.max(...cells.map(c => c[0]))) / 2;
    const cj = (Math.min(...cells.map(c => c[1])) + Math.max(...cells.map(c => c[1]))) / 2;
    const toWorld = ([i, j], y = 0) => new THREE.Vector3((i - ci) * UX, y, (j - cj) * UZ);
    const nodes = {}, edges = {};
    Object.entries(snap.layout.edges).forEach(([key, spec]) => { edges[key] = buildEdge(spec, toWorld); root.add(edges[key].group); });
    Object.entries(snap.layout.grid).forEach(([key, cell]) => {
      const n = buildNode(key, key === snap.layout.hub, snap.robots[key]);
      n.group.position.copy(toWorld(cell));
      nodes[key] = n; root.add(n.group);
    });
    scene.add(root);
    labelsBox.innerHTML = Object.keys(nodes).map(key => `<div class="n3-label" data-key="${key}"><i></i><span>${snap.labels[key]}</span></div>`).join("");
    Object.values(nodes).forEach(n => { n.label = labelsBox.querySelector(`[data-key="${n.key}"]`); });
    board = { root, nodes, edges, multi: snap.multi, labels: snap.labels };
    resetView(true);
  }

  const EDGE_COLOR = { idle: 0x4d5fb8, active: 0x9ff4ff, done: 0x6f8cff, failed: 0xff6b5b, skipped: 0x2a336e };
  function applyState(n, state) {
    n.state = state;
    n.edgeMat.color.setHex(EDGE_COLOR[state] || EDGE_COLOR.idle);
    const rest = n.key === "user" ? 1 : 0.5;  // 使用者的貓維持照片原本的亮度
    const dim = state === "idle" ? rest : state === "skipped" ? 0.22 : 1;
    n.figure.traverse(o => {
      const m = o.material;
      if (!m || !m.userData?.base) return;
      m.color.copy(m.userData.base).multiplyScalar(dim);
      if ("envMapIntensity" in m) m.envMapIntensity = state === "idle" ? rest * 0.6 : state === "skipped" ? 0.1 : 1;
    });
    n.ring.material.color.setHex(state === "failed" ? 0xff6b5b : 0x7fe8ff);
    n.ring.material.opacity = state === "failed" ? 0.75 : 0;
    if (n.figure.userData.beam) n.figure.userData.beam.visible = state === "active";
    if (n.label) n.label.className = `n3-label ${state}`;
  }

  let snapshotNow = null;
  function update(snap) {
    if (!snap) return;
    snapshotNow = snap;
    if (!board || board.multi !== snap.multi) build(snap);
    Object.entries(board.nodes).forEach(([key, n]) => {
      const st = snap.nodes[key] || { state: "idle" };
      if (n.state !== st.state || n.firstApply !== true) { applyState(n, st.state); n.firstApply = true; }
      n.book.visible = Boolean(st.book);
    });
    const used = new Set(snap.used);
    Object.entries(board.edges).forEach(([key, e]) => {
      const on = used.has(key);
      e.core.material.color.setHex(on ? 0x7fe0ff : 0x2c3c8c);
      e.viaMat.color.setHex(on ? 0x9ff4ff : 0x2c3c8c);
      e.glow.material.opacity = on ? 0.22 : 0;
      e.group.visible = on || !e.hidden;
    });
  }

  // ---- data lights travelling along traces ------------------------------------------
  const packets = [];
  const packetGeo = new THREE.SphereGeometry(0.13, 16, 12);
  function packet(key, reverse, tone) {
    const e = board?.edges[key];
    if (!e) return;
    const bad = tone === "bad";
    const mesh = new THREE.Mesh(packetGeo, new THREE.MeshBasicMaterial({ color: bad ? 0xff6b5b : 0xeafcff }));
    const halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: bad ? 0xff6b5b : 0x5fd4ff, transparent: true, blending: ADD, depthWrite: false }));
    halo.scale.set(1.1, 1.1, 1); mesh.add(halo);
    scene.add(mesh);
    packets.push({ mesh, halo, path: e.path, reverse, t: 0, offset: board.root.position });
  }

  // ---- camera control -------------------------------------------------------------------
  const view = { az: 0.5, pol: 0.92, r: 22, target: new THREE.Vector3() };
  const goal = { az: 0.5, pol: 0.92, r: 22, target: new THREE.Vector3() };
  function fit() { return Math.max(1, 1.9 / camera.aspect); }
  function resetView(instant = false) {
    goal.az = 0.42; goal.pol = 0.88; goal.r = Math.min(FAR, (board?.multi ? 21 : 17) * fit());  // 視窗較窄時拉遠，角色才不會被切掉
    goal.target.set(0, board?.multi ? 0.9 : 1.4, 0.2);
    if (instant) { view.az = goal.az; view.pol = goal.pol; view.r = goal.r; view.target.copy(goal.target); }
  }
  function focusOn(key) {
    const n = board?.nodes[key];
    if (!n) return;
    goal.target.copy(n.group.position).add(new THREE.Vector3(0, 1.2, 0));
    goal.r = 12;
  }
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  let drag = null, moved = 0, lastInput = 0;
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("pointerdown", e => {
    drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey };
    moved = 0; lastInput = performance.now();
    canvas.setPointerCapture(e.pointerId);
    stage.classList.add("dragging");
  });
  canvas.addEventListener("pointermove", e => {
    if (!drag) { hover(e); return; }
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    moved += Math.abs(dx) + Math.abs(dy);
    drag.x = e.clientX; drag.y = e.clientY; lastInput = performance.now();
    if (drag.pan) {
      const k = goal.r * 0.0016;
      const right = new THREE.Vector3(Math.cos(goal.az), 0, -Math.sin(goal.az));
      const fwd = new THREE.Vector3(Math.sin(goal.az), 0, Math.cos(goal.az));
      goal.target.addScaledVector(right, -dx * k).addScaledVector(fwd, -dy * k);
    } else {
      goal.az -= dx * 0.008;
      goal.pol = clamp(goal.pol - dy * 0.006, 0.32, 1.36);
    }
  });
  const endDrag = e => {
    if (!drag) return;
    const clickPan = drag.pan;
    drag = null; stage.classList.remove("dragging");
    if (moved < 4 && !clickPan) { const key = pick(e); if (key) focusOn(key); }
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", () => { drag = null; stage.classList.remove("dragging"); });
  canvas.addEventListener("pointerleave", () => { if (!drag) hideTip(); });
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    goal.r = clamp(goal.r * Math.exp(e.deltaY * 0.0012), 8, FAR);
    lastInput = performance.now();
  }, { passive: false });
  canvas.addEventListener("dblclick", e => { if (!pick(e)) resetView(); });
  canvas.addEventListener("keydown", e => {
    const keys = { ArrowLeft: () => { goal.az += 0.15; }, ArrowRight: () => { goal.az -= 0.15; }, ArrowUp: () => { goal.pol = clamp(goal.pol - 0.1, 0.32, 1.36); },
      ArrowDown: () => { goal.pol = clamp(goal.pol + 0.1, 0.32, 1.36); }, "+": () => { goal.r = clamp(goal.r * 0.88, 8, FAR); }, "=": () => { goal.r = clamp(goal.r * 0.88, 8, FAR); },
      "-": () => { goal.r = clamp(goal.r * 1.14, 8, FAR); }, "0": () => resetView(), Home: () => resetView() };
    if (keys[e.key]) { e.preventDefault(); keys[e.key](); }
  });
  $("flow-reset")?.addEventListener("click", () => resetView());

  // ---- picking and tooltip --------------------------------------------------------------
  const raycaster = new THREE.Raycaster(), ndc = new THREE.Vector2();
  const tip = $("flow-tip");
  function pick(e) {
    if (!board) return null;
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
    const hits = raycaster.intersectObjects(Object.values(board.nodes).map(n => n.hit), false);
    return hits[0]?.object.userData.key || null;
  }
  let hovered = null;
  function hover(e) {
    const key = pick(e);
    if (key !== hovered) {
      if (hovered && board.nodes[hovered]) board.nodes[hovered].group.userData.hover = false;
      hovered = key;
      if (key) board.nodes[key].group.userData.hover = true;
      stage.classList.toggle("pointing", Boolean(key));
    }
    if (!key || !tip) { hideTip(); return; }
    const n = board.nodes[key], r = stage.getBoundingClientRect();
    tip.innerHTML = `<strong>${board.labels[key]}</strong><span>${DESC[key] || ""}</span><em>${STATE_ZH[n.state] || ""}</em>`;
    tip.hidden = false;
    tip.style.left = `${e.clientX - r.left + 14}px`;
    tip.style.top = `${e.clientY - r.top + 14}px`;
  }
  function hideTip() { if (tip) tip.hidden = true; }

  // ---- overlays that follow 3D positions ------------------------------------------------
  const tmp = new THREE.Vector3();
  function toScreen(v) {
    tmp.copy(v).project(camera);
    return { x: (tmp.x + 1) / 2 * stage.clientWidth, y: (1 - tmp.y) / 2 * stage.clientHeight, behind: tmp.z > 1 };
  }
  function placeOverlays() {
    if (!board) return;
    Object.values(board.nodes).forEach(n => {
      if (!n.label) return;
      // Name tag floats above the head: figures further back sit higher on screen, so tags do not cover other figures.
      const p = toScreen(tmp.set(n.group.position.x, n.top + 0.28 + n.figure.position.y, n.group.position.z));
      n.label.style.transform = `translate(${p.x.toFixed(1)}px, ${p.y.toFixed(1)}px) translate(-50%, -100%)`;
      n.anchor = p;
      n.label.style.visibility = p.behind ? "hidden" : "visible";
    });
    const bubble = $("flow-bubble"), key = bubble?.dataset.node;
    const n = key && board.nodes[key];
    if (bubble && n && n.anchor) {
      // The speech box sits on top of the speaker's name tag.
      bubble.style.left = `${n.anchor.x.toFixed(1)}px`;
      bubble.style.top = `${(n.anchor.y - (n.label?.offsetHeight || 22) - 10).toFixed(1)}px`;
    }
  }

  // ---- animation loop ----------------------------------------------------------------------
  let visible = true, lastFrame = 0, clockTime = 0;
  new IntersectionObserver(entries => { visible = entries[0].isIntersecting; }).observe(stage);
  new ResizeObserver(() => {
    const w = stage.clientWidth, h = stage.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    const before = fit();
    camera.aspect = w / h;
    camera.setViewOffset(w, h, 0, -h * 0.1, w, h);  // 整個場景往下移一成，上方留給 2D 賽道小圖（會一併更新投影）
    if (!lastInput) resetView(true);
    else goal.r = clamp(goal.r * fit() / before, 8, FAR);  // 使用者轉過視角：角度不動，只跟著寬窄調整遠近
  }).observe(stage);
  const lerpAngle = (a, b, k) => a + (((b - a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI) * k;

  function frame(now) {
    requestAnimationFrame(frame);
    if (!visible || document.hidden || now - lastFrame < 30) return;
    const dt = Math.min(0.06, (now - lastFrame) / 1000);
    lastFrame = now; clockTime += dt;
    const k = 1 - Math.pow(0.0015, dt);
    view.az += (goal.az - view.az) * k; view.pol += (goal.pol - view.pol) * k; view.r += (goal.r - view.r) * k;
    view.target.lerp(goal.target, k);
    camera.position.set(view.target.x + view.r * Math.sin(view.pol) * Math.sin(view.az), view.target.y + view.r * Math.cos(view.pol),
      view.target.z + view.r * Math.sin(view.pol) * Math.cos(view.az));
    camera.lookAt(view.target);
    scene.fog.near = Math.max(24, view.r); scene.fog.far = scene.fog.near + 26;  // 鏡頭拉遠時角色不被霧蓋住

    let active = null;
    if (board) {
      Object.values(board.nodes).forEach(n => {
        const f = n.figure, on = n.state === "active";
        // Everyone turns to face you.
        const want = Math.atan2(camera.position.x - n.group.position.x, camera.position.z - n.group.position.z);
        n.yaw = lerpAngle(n.yaw, want, 1 - Math.pow(0.02, dt));
        if (f.userData.holo) f.userData.spin.rotation.y = n.yaw + Math.sin(clockTime * 0.8 + n.group.position.x) * 0.35;
        else f.rotation.y = n.yaw;
        if (f.userData.cat) animateCat(f, clockTime, on);
        const lift = on ? 0.12 + Math.sin(clockTime * 4.2) * 0.1 : (f.userData.holo ? Math.sin(clockTime * 1.6 + n.group.position.z) * 0.05 : 0);
        f.position.y += (lift - f.position.y) * 0.25;
        if (n.group.userData.hover) n.edgeMat.color.setHex(0xffffff);
        else n.edgeMat.color.setHex(EDGE_COLOR[n.state] || EDGE_COLOR.idle);
        if (on) {
          const phase = (clockTime * 0.9) % 1;
          n.ring.scale.setScalar(1 + phase * 0.55);
          n.ring.material.opacity = 0.85 * (1 - phase);
          f.userData.beam?.children.forEach((d, i) => { d.visible = ((Math.floor(clockTime * 10) - i) % 6 + 6) % 6 < 3; });
          if (!active || n.figure.userData.beam) active = n;
        } else if (n.state !== "failed") {
          n.ring.scale.setScalar(1);
        }
        if (f.userData.tip) f.userData.tip.scale.setScalar(on ? 1 + Math.abs(Math.sin(clockTime * 6)) * 0.6 : 1);
      });
    }
    if (active) {
      focusLight.position.copy(active.group.position).add(new THREE.Vector3(0, 2.4, 0.6));
      focusLight.intensity = 5 + Math.sin(clockTime * 5) * 1.2;
    } else {
      focusLight.intensity *= 0.9;
    }
    for (let i = packets.length - 1; i >= 0; i--) {
      const p = packets[i];
      p.t += dt / 0.85;
      if (p.t >= 1) { scene.remove(p.mesh); p.mesh.material.dispose(); p.halo.material.dispose(); packets.splice(i, 1); continue; }
      p.mesh.position.copy(p.path.getPointAt(p.reverse ? 1 - p.t : p.t)).add(p.offset);
      p.mesh.position.y += 0.12;
    }
    const pos = dust.geometry.attributes.position;
    for (let i = 0; i < DUST; i++) { let y = pos.getY(i) + dt * 0.22; if (y > 8) y = 0; pos.setY(i, y); }
    pos.needsUpdate = true;
    renderer.render(scene, camera);
    placeOverlays();
  }

  window.pitwallFlow3d = { ready: true, update, packet, resetView };
  const initial = window.pitwallFlow?.snapshot?.();
  if (initial) update(initial);
  $("agent-flow")?.classList.remove("no3d");
  requestAnimationFrame(frame);
}
