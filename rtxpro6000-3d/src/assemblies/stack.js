// DeepSeek-V4.1-Flash's 40-layer attention stack as an object: CSA2 modes, the caches each Full
// layer owns and every later layer shares, the layer-20 candidate pool, and the CED hand-off.
//
// Sourced: layer plan and modes (tech report §4.2.1; config kv_source_layers / index_source_layers /
// compress_ratios / candidate_*), record sizes (FlashMLA README; vLLM 371745e for the sm_120 records).
// Derived: bytes per cached token per cache (record / ratio). Illustrative: the layout, colours,
// plate sizes; cache slab depth is proportional to bytes per cached token.
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { box, mesh, labelTexture } from '../lib/geom.js';
import { tagPart, explode, shadowAll } from '../lib/util.js';
import { optimize } from '../lib/optimize.js';
import { LAYERS, V41, REC, decodeToken, fmtB } from '../model/v41.js';

export const STK = { pitch: 5.2, gap: 14, w: 120, d: 64, h: 2.6, cacheX: 104, idxX: 128, swaX: -82 };
export const layerY = (l) => l * STK.pitch + (l >= 20 ? STK.gap : 0);
const COL = { full: '#d95926', reindex: '#e8925f', reuse: '#3987e5', swa: '#6c7680' };
const mat = (color, o = {}) => new THREE.MeshPhysicalMaterial({ color, roughness: 0.45, metalness: 0.15, clearcoat: 0.35, ...o });
const MODE_TXT = {
  full: 'Full: computes its own compressed main KV, projects index keys from it, runs the indexer → fresh top-512.',
  reindex: 'Reindex: reuses the latest main KV + index keys, computes its own index query, re-scores → fresh top-512 (decoder: only inside the layer-20 candidate pool).',
  reuse: 'Reuse: reuses the latest main KV and the latest top-512 indices. No indexer at all.',
  swa: 'SWA only: attends to its own 128-token sliding window, nothing else.',
};

export function buildStack() {
  const root = new THREE.Group();
  root.userData.scopeRoot = true;
  const N = 131072;
  const dD = decodeToken({ N, fmt: 'design' }), dS = decodeToken({ N, fmt: 'shipped' });
  const add = (o, key, id, label, info, wired, meta, lift) => {
    if (key) o.userData.key = key;
    if (wired) o.userData.wired = wired;
    tagPart(o, id, label, info, meta || { prov: 'sourced', src: ['v41tr', 'v41cfg'] });
    if (lift) explode(o, ...lift);
    root.add(o);
    return o;
  };

  // ---- layer plates ----
  LAYERS.forEach((L) => {
    const y = layerY(L.l), g = new THREE.Group();
    const plate = mesh(new RoundedBoxGeometry(STK.w, STK.h, STK.d, 2, 0.8).translate(0, STK.h / 2, 0), mat(COL[L.mode], { emissive: COL[L.mode], emissiveIntensity: 0.08 }), 0, 0, 0);
    g.add(plate);
    const t = labelTexture([`L${L.l}  ${L.mode.toUpperCase()}${L.ratio ? `  m=${L.ratio}` : ''}`], { w: 512, h: 72, bg: 'rgba(0,0,0,0)', ink: '#f2f4f1', size: 40 });
    const lab = new THREE.Mesh(new THREE.PlaneGeometry(26, 3.65), new THREE.MeshBasicMaterial({ map: t, transparent: true, depthWrite: false }));
    lab.position.set(-STK.w / 2 + 15, STK.h / 2, STK.d / 2 + 0.12);
    g.add(lab);
    // own SWA ring (every layer)
    // own 128-token sliding window: a small grey tile at the plate's left edge
    const ring = mesh(new RoundedBoxGeometry(9, 2.2, 22, 2, 0.6).translate(0, 1.1, 0), mat('#8a929a', { metalness: 0.3 }), -STK.w / 2 - 7, 0.2, 0);
    g.add(ring);
    g.position.y = y;
    const rd = dD.rows[L.l], rs = dS.rows[L.l];
    const reads = L.mode === 'swa' ? 'its 128-token window' : `its window + 512 entries of cache L${L.src}`;
    add(g, `layer-${L.l}`, 'layer', `Layer ${L.l} · ${L.part} · ${L.mode}${L.ratio ? ` · compress m=${L.ratio}` : ''}`,
      `${MODE_TXT[L.mode]} Reads ${reads}${L.mode === 'full' || L.mode === 'reindex' ? `; scores ${rd.scanned.toLocaleString()} positions (design) vs ${rs.scanned.toLocaleString()} on sm_120 today` : ''}. At N = 131,072 one decode token moves ${fmtB(rd.bytes)} here as designed, ${fmtB(rs.bytes)} as served on sm_120.`,
      [...(L.src != null ? [`cache-${L.src}`] : []), ...(L.mode === 'full' ? [`idxk-${L.src}`] : []), ...(L.mode === 'reindex' ? [`idxk-20`, 'pool'] : []), ...(L.l === 20 ? ['pool', 'ced'] : [])],
      { prov: 'sourced', src: ['v41tr', 'v41cfg', 'v41ref'] }, [0, (L.l - 20) * 1.6, 0]);
  });

  // ---- shared caches (one per Full layer) ----
  const caches = new THREE.Group(); caches.name = 'caches'; caches.userData.keep = true;
  for (const s of [2, 8, 14, 20]) {
    const L = LAYERS[s], members = LAYERS.filter((x) => x.src === s);
    const y0 = layerY(members[0].l), y1 = layerY(members[members.length - 1].l) + STK.h, h = y1 - y0;
    const perTokMain = REC.design.main / L.ratio, perTokIdx = REC.design.idx / L.ratio;
    const c = mesh(box(14, h, 1), mat('#3987e5', { emissive: '#0b1d3a', emissiveIntensity: 0.4 }), STK.cacheX, y0, 0);
    c.scale.z = (perTokMain / 288) * 60; c.name = `cache-mesh-${s}`; c.userData.keep = true; c.userData.base = c.scale.z; c.userData.bytes = { design: perTokMain, shipped: REC.shipped.main / L.ratio };
    c.userData.key = `cache-${s}`; c.userData.wired = members.map((m) => `layer-${m.l}`);
    tagPart(c, 'cache', `Main KV cache of L${s} (shared by L${members[0].l}–L${members[members.length - 1].l})`,
      `Compressed latent KV: one 512-d entry per ${L.ratio} token${L.ratio > 1 ? 's' : ''}, pooled by a learned softmax gate. Design record: 288 B FP4 (E2M1 + one E4M3 scale per 16) → ${perTokMain} B per cached token. Served on sm_120 today as the 584-B V4 record → ${REC.shipped.main / L.ratio} B. ${members.length} layers attend to it; only L${s} writes it. Slab depth ∝ bytes per cached token.`,
      { prov: 'derived', src: ['v41tr', 'fmla', 'vllm41'] });
    caches.add(c);
    const ik = mesh(box(8, h, 1), mat('#d95926', { emissive: '#3a1406', emissiveIntensity: 0.4 }), STK.idxX, y0, 0);
    ik.scale.z = (perTokIdx / 288) * 60; ik.name = `idxk-mesh-${s}`; ik.userData.keep = true; ik.userData.base = ik.scale.z; ik.userData.bytes = { design: perTokIdx, shipped: REC.shipped.idx / L.ratio };
    ik.userData.key = `idxk-${s}`; ik.userData.wired = members.filter((m) => m.mode === 'full' || m.mode === 'reindex').map((m) => `layer-${m.l}`);
    tagPart(ik, 'idxk', `Index-key cache of L${s}`,
      `128-d index keys projected from L${s}'s main KV (CSA2 replaces V4's separate compression path). Trained as MXFP4: 68 B per entry → ${perTokIdx} B per cached token. Served on sm_120 as FP8 (132 B) → ${REC.shipped.idx / L.ratio} B. Read in full by the Full layer${s === 20 ? ' and — on sm_120 today — by every Reindex layer too' : ''}.`,
      { prov: 'derived', src: ['v41tr', 'v41ref', 'vllm41'] });
    caches.add(ik);
  }
  root.add(caches);

  // ---- candidate pool (layer 20 → Reindex layers) ----
  const pool = new THREE.Group();
  const py = layerY(20) + STK.h + 1.2;
  for (let i = 0; i < 32; i++) pool.add(mesh(box(3.4, 1.6, 3.4), mat('#199e70', { emissive: '#0b4a35', emissiveIntensity: 0.6 }), -40 + (i % 16) * 4.4, py - 1.6, STK.d / 2 + 6 + Math.floor(i / 16) * 4.4));
  const spine = mesh(box(1.8, layerY(36) - layerY(20), 1.8), mat('#199e70', { emissive: '#0b4a35', emissiveIntensity: 0.6 }), -44, layerY(20) + STK.h, STK.d / 2 + 8);
  pool.add(spine);
  for (const n of [24, 28, 32, 36]) pool.add(mesh(box(10, 1.2, 1.8), mat('#199e70', { emissive: '#0b4a35', emissiveIntensity: 0.6 }), -44 + 4, layerY(n) + STK.h / 2, STK.d / 2 + 8));
  add(pool, 'pool', 'pool', 'Candidate pool: 2,048 blocks × 8 = 16,384 positions',
    'Layer 20 scores every cached position, keeps its own top-512, and also keeps the 2,048 blocks of 8 with the highest block-max score. Layers 24, 28, 32 and 36 search only this pool, so their indexer cost is independent of context length — as designed. On sm_120 today (vLLM 371745e) they score every position and mask, because candidate-only scoring is gated to SM100.',
    ['layer-20', 'layer-24', 'layer-28', 'layer-32', 'layer-36'], { prov: 'sourced', src: ['v41tr', 'v41ref', 'vllm41'] });

  // ---- CED hand-off: encoder output → decoder KV ----
  const ced = new THREE.Group();
  const yA = layerY(19) + STK.h, yB = layerY(20);
  ced.add(mesh(new THREE.CylinderGeometry(3, 3, yB - yA - 4, 20).translate(0, (yB - yA - 4) / 2, 0), mat('#c9a227', { emissive: '#3a2a00', emissiveIntensity: 0.6 }), 76, yA, 0));
  ced.add(mesh(new THREE.ConeGeometry(5.5, 5, 20).translate(0, 2.5, 0), mat('#c9a227', { emissive: '#3a2a00', emissiveIntensity: 0.6 }), 76, yB - 5, 0));
  ced.add(mesh(box(28, 1.6, 4), mat('#c9a227', { emissive: '#3a2a00', emissiveIntensity: 0.6 }), 76 + 14, yB - 0.6, 0));
  add(ced, 'ced', 'ced', 'Causal encoder → decoder (CED)',
    'The decoder\'s only main-KV source (layer 20) builds its cache from the final encoder hidden state. So prefill can stop after the encoder: decoder global KV costs one projection per token, and only the last 128 tokens are replayed through the decoder to rebuild each decoder layer\'s sliding window ("SWA bounded replay"). The report: prefill compute nearly halves.',
    ['layer-20'], { prov: 'sourced', src: ['v41tr'] });

  // ---- part labels: encoder / decoder brackets ----
  const br = (y0, y1, txt) => {
    const g = new THREE.Group();
    g.add(mesh(box(1.2, y1 - y0, 1.2), mat('#9aa5ad'), STK.swaX - 8, y0, 0));
    const t = labelTexture([txt], { w: 512, h: 80, bg: 'rgba(0,0,0,0)', ink: '#cfd6cf', size: 44 });
    const p = new THREE.Mesh(new THREE.PlaneGeometry(48, 7.5), new THREE.MeshBasicMaterial({ map: t, transparent: true, depthWrite: false, side: THREE.DoubleSide }));
    p.position.set(STK.swaX - 8, (y0 + y1) / 2, 34); p.rotation.y = 0;
    g.add(p);
    return g;
  };
  root.add(br(0, layerY(19) + STK.h, 'causal encoder · L0–19'));
  root.add(br(layerY(20), layerY(39) + STK.h, 'decoder · L20–39'));

  shadowAll(root);
  return optimize(root);
}

/** Toggle: size the cache slabs for the design records or for what sm_120 serves today. */
export function setShippedRecords(root, shipped) {
  root.traverse((o) => {
    if (!o.userData.bytes) return;
    const b = o.userData.bytes[shipped ? 'shipped' : 'design'], d = o.userData.bytes.design;
    o.scale.z = o.userData.base * (b / d);
  });
}
