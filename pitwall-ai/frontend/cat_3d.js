// 使用者的角色：照片裡的虎斑貓。cat/cat.webp 是去背後的毛色貼圖，cat/cat.bin 是立體身形；
// 毛是載入後依貼圖顏色長出來的。帽子是素色棒球帽，沒有車隊或贊助商標誌。
import * as THREE from "/static/vendor/three.module.min.js";

const VERSION = new URL(import.meta.url).search;
const HAIRS = { body: 34000, head: 18000, tail: 2600 };
let assets = null;

function load() {
  return assets ||= Promise.all([
    fetch(`/static/cat/cat.bin${VERSION}`).then(r => { if (!r.ok) throw new Error(`cat.bin ${r.status}`); return r.arrayBuffer(); }),
    new THREE.TextureLoader().loadAsync(`/static/cat/cat.webp${VERSION}`),
  ]).then(async ([buffer, map]) => {
    map.flipY = false; map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 4;
    const size = new Uint32Array(buffer, 0, 1)[0], info = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, size)));
    const parts = Object.fromEntries(Object.entries(info.parts).map(([key, p]) => [key, {
      pos: new Int16Array(buffer, 4 + size + p.pos, p.n * 4), nor: new Int8Array(buffer, 4 + size + p.nor, p.n * 4),
      flow: new Int8Array(buffer, 4 + size + p.flow, p.n * 4), uv: new Uint16Array(buffer, 4 + size + p.uv, p.n * 2),
      idx: new Uint16Array(buffer, 4 + size + p.idx, p.i), n: p.n,
    }]));
    const geo = { whiskers: surface(parts.whiskers), cap: surface(parts.cap), lids: surface(parts.lids, 0.98) };
    for (const key of ["body", "head", "tail"]) {
      await new Promise(done => setTimeout(done));  // 分段做，畫面才不會停住
      geo[key] = surface(parts[key], 0.95);
      await new Promise(done => setTimeout(done));
      geo[`${key}Hair`] = hair(parts[key], HAIRS[key], info.px);
    }
    return { map, geo, pivot: info.pivot };
  });
}

function surface(p, shade = 1) {
  const pos = new Float32Array(p.n * 3), nor = new Float32Array(p.n * 3), col = new Float32Array(p.n * 3), uv = new Float32Array(p.n * 2);
  for (let i = 0; i < p.n; i++) {
    for (let k = 0; k < 3; k++) { pos[i * 3 + k] = p.pos[i * 4 + k] / 8000; nor[i * 3 + k] = p.nor[i * 4 + k] / 127; col[i * 3 + k] = p.nor[i * 4 + 3] / 100 * shade; }
    uv[i * 2] = p.uv[i * 2] / 65535; uv[i * 2 + 1] = p.uv[i * 2 + 1] / 65535;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("normal", new THREE.BufferAttribute(nor, 3));
  g.setAttribute("color", new THREE.BufferAttribute(col, 3)); g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  g.setIndex(new THREE.BufferAttribute(p.idx, 1));
  return g;
}

// 每根毛是一片細三角形：從表面長出、順著毛流倒，顏色取自根部的照片顏色。
function hair({ pos: P, nor: N, flow: F, uv: T, idx: I }, count, px) {
  let seed = 7, total = 0, a = 0, b = 0, c = 0, wa = 0, wb = 0, wc = 0;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
  const mix = (v, k) => v[a + k] * wa + v[b + k] * wb + v[c + k] * wc;
  const tris = I.length / 3, sum = new Float64Array(tris);
  for (let t = 0; t < tris; t++) {  // 依三角形面積分配毛量；長度為 0 的地方（眼、鼻、帽子下）不長毛
    a = I[t * 3] * 4; b = I[t * 3 + 1] * 4; c = I[t * 3 + 2] * 4;
    if (F[a + 3] + F[b + 3] + F[c + 3] > 0) {
      const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
      total += Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
    }
    sum[t] = total;
  }
  const pos = new Float32Array(count * 9), col = new Float32Array(count * 9), uv = new Float32Array(count * 6);
  for (let h = 0; h < count; h++) {
    const want = rnd() * total; let lo = 0, hi = tris - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (sum[mid] < want) lo = mid + 1; else hi = mid; }
    a = I[lo * 3] * 4; b = I[lo * 3 + 1] * 4; c = I[lo * 3 + 2] * 4;
    wb = rnd(); wc = rnd(); if (wb + wc > 1) { wb = 1 - wb; wc = 1 - wc; } wa = 1 - wb - wc;
    const x = mix(P, 0) / 8000, y = mix(P, 1) / 8000, z = mix(P, 2) / 8000, lift = (0.26 + rnd() * 0.24) / 127;
    let dx = mix(F, 0) / 127 + mix(N, 0) * lift + (rnd() - 0.5) * 0.36, dy = mix(F, 1) / 127 + mix(N, 1) * lift + (rnd() - 0.5) * 0.36, dz = mix(F, 2) / 127 + mix(N, 2) * lift + (rnd() - 0.5) * 0.36;
    const long = mix(F, 3) / 6, len = long * px * (0.65 + rnd() * 0.7), n = len / (Math.hypot(dx, dy, dz) || 1);
    let sx = dy * 0.84 - dz * 0.55, sy = -dx * 0.84, sz = dx * 0.55;  // 毛片永遠大致正對鏡頭
    const half = Math.min(0.85, 0.35 + long * 0.06) * px * (0.7 + rnd() * 0.6) / (Math.hypot(sx, sy, sz) || 1);
    sx *= half; sy *= half; sz *= half; dx *= n; dy *= n; dz *= n;
    const tone = 0.9 + rnd() * 0.24, U = (T[a / 2] * wa + T[b / 2] * wb + T[c / 2] * wc) / 65535, V = (T[a / 2 + 1] * wa + T[b / 2 + 1] * wb + T[c / 2 + 1] * wc) / 65535, o = h * 9;
    pos[o] = x - sx; pos[o + 1] = y - sy; pos[o + 2] = z - sz; pos[o + 3] = x + sx; pos[o + 4] = y + sy; pos[o + 5] = z + sz; pos[o + 6] = x + dx; pos[o + 7] = y + dy; pos[o + 8] = z + dz;
    for (let k = 0; k < 9; k++) col[o + k] = tone * (k < 6 ? 0.84 : 1.12);
    for (let k = 0; k < 6; k += 2) { uv[h * 6 + k] = U; uv[h * 6 + k + 1] = V; }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.BufferAttribute(col, 3)); g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  return g;
}

export function catFigure(mat, scale = 1.26) {
  const g = new THREE.Group(), body = new THREE.Group(), tail = new THREE.Group(), head = new THREE.Group();
  g.add(body, tail, head);
  const parts = g.userData.cat = { body, tail, head, lids: null, waiting: [] }; g.userData.top = 3;
  load().then(({ map, geo, pivot }) => {
    const photo = more => mat("basic", { map, color: new THREE.Color(1.34, 1.32, 1.3), vertexColors: true, toneMapped: false, side: THREE.DoubleSide, ...more });
    const fur = photo(), whisker = photo({ color: 0xb89a80 });
    const cloth = mat("std", { map, vertexColors: true, roughness: 0.82, metalness: 0 });
    const put = (group, geometry, m, shadow) => { const o = new THREE.Mesh(geometry, m); o.castShadow = Boolean(shadow); o.visible = false; parts.waiting.push(o); group.add(o); return o; };
    put(body, geo.body, fur, true); put(body, geo.bodyHair, fur);
    put(tail, geo.tail, fur, true); put(tail, geo.tailHair, fur);
    put(head, geo.head, fur, true); put(head, geo.headHair, fur); put(head, geo.whiskers, whisker);
    put(head, geo.cap, cloth, true).receiveShadow = true;
    parts.lids = put(head, geo.lids, fur); parts.waiting.pop();  // 眼皮只在眨眼時出現
    [[body, [0, 0, 0]], [head, pivot], [tail, [-0.62, 0.14, -0.7]]].forEach(([o, c]) => {  // 頭繞脖子、尾巴繞尾根轉
      o.children.forEach(m => m.position.set(-c[0], -c[1], -c[2]));
      o.position.set(...c).multiplyScalar(scale); o.scale.setScalar(scale);
    });
  }).catch(error => { assets = null; console.warn("貓的模型載入失敗", error); });
  return g;
}

export function animateCat(figure, t, on) {
  const { head, tail, body, lids, waiting } = figure.userData.cat;
  if (!lids) return;  // 還在載入
  if (waiting.length) waiting.shift().visible = true;  // 每格畫面放進一個部位，第一次打開才不會卡住
  figure.rotation.y += Math.sin(t * 0.6) * 0.16;
  head.rotation.set(-0.1 + Math.sin(t * (on ? 3.2 : 1.1)) * (on ? 0.05 : 0.018), Math.sin(t * 0.5) * 0.06, Math.sin(t * 0.8) * 0.03);
  tail.rotation.y = Math.sin(t * (on ? 4 : 1.2)) * (on ? 0.2 : 0.09);
  const breath = Math.sin(t * 1.9), size = head.scale.x;
  body.scale.set(size, size * (1 + breath * 0.006), size * (1 + breath * 0.01));
  lids.visible = t % 4.8 < 0.16;
}
