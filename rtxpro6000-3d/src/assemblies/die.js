// GB202 functional diagram — a placement schematic, not a die photo.
//
// Sourced (PRO whitepaper): 12 GPCs, 8 TPCs per GPC, 2 SMs per TPC (192 SMs on the full chip),
// 94 TPCs / 188 SMs enabled on RTX PRO 6000, 128 MB L2 (131,072 KB), sixteen 32-bit memory
// controllers (512-bit), PCIe 5.0 host interface, ~750 mm² die.
// Illustrative: every position and size, the die aspect ratio, and which 2 TPCs are disabled
// (NVIDIA does not publish which ones; it can differ chip to chip).
//
// Frame (mm, drawn): die w = 24.4 along x, d = 30.8 along z, top surface at y = DIE_H.
import * as THREE from 'three';
import { materials } from '../parts/materials.js';
import { box, mesh } from '../lib/geom.js';
import { tagPart, explode, shadowAll } from '../lib/util.js';
import { optimize } from '../lib/optimize.js';
import { dieMaterials } from '../parts/chips.js';

export const DIE = { w: 24.4, d: 30.8, h: 0.8 };
export const GPC = { w: 8.0, d: 4.4, x0: 2.8, z0: -13.5 };      // right-half GPC column starts at x0
export const SM_TILE = { w: 1.75, d: 0.95, h: 0.35 };
const DISABLED_TPCS = new Set(['3:7', '9:2']);                   // illustrative: which TPCs are fused off is unpublished

/** All 192 SM slots: { gpc, tpc, sm, x, z, enabled } (die-local mm). */
export function smSlots() {
  const out = [];
  for (let g = 0; g < 12; g++) {
    const side = g < 6 ? -1 : 1, row = g % 6;
    const gx = side < 0 ? -(GPC.x0 + GPC.w) : GPC.x0;
    const gz = GPC.z0 + row * (GPC.d + 0.1);
    for (let t = 0; t < 8; t++) for (let s = 0; s < 2; s++) {
      // 4 x 4 grid of SM tiles: TPC t occupies column (t % 4), rows 2*floor(t/4) + s
      const col = t % 4, r = 2 * Math.floor(t / 4) + s;
      const x = gx + 0.25 + col * (SM_TILE.w + 0.2) + SM_TILE.w / 2;
      const z = gz + 0.3 + r * (SM_TILE.d + 0.08) + SM_TILE.d / 2;
      out.push({ gpc: g, tpc: t, sm: s, x, z, enabled: !DISABLED_TPCS.has(`${g}:${t}`) });
    }
  }
  return out;
}

/** 16 memory-controller sites; index i pairs with GDDR7 site i on the card (5 left, 5 right, 3 top, 3 bottom). */
export function mcSites() {
  const s = [];
  for (let i = 0; i < 5; i++) s.push({ x: -11.6, z: -12 + i * 6, w: 1.1, d: 5.4, edge: 'left' });
  for (let i = 0; i < 5; i++) s.push({ x: 11.6, z: -12 + i * 6, w: 1.1, d: 5.4, edge: 'right' });
  for (let i = 0; i < 3; i++) s.push({ x: -7 + i * 7, z: -14.8, w: 6.4, d: 1.0, edge: 'bottom' });
  for (let i = 0; i < 3; i++) s.push({ x: -7 + i * 7, z: 14.8, w: 6.4, d: 1.0, edge: 'top' });
  return s;
}

// normalised regions for the card's package floorplan texture (u along w/x, v along d/z)
const U = (x, w) => (x - w / 2 + DIE.w / 2) / DIE.w, V = (z, d) => (z - d / 2 + DIE.d / 2) / DIE.d;
export const GB202_REGIONS = [
  ...Array.from({ length: 12 }, (_, g) => {
    const side = g < 6 ? -1 : 1, row = g % 6;
    const cx = side * (GPC.x0 + GPC.w / 2), cz = GPC.z0 + row * (GPC.d + 0.1) + GPC.d / 2;
    return { id: 'gpc', label: `GPC ${g}`, style: 'array', u: U(cx, GPC.w), v: V(cz, GPC.d), w: GPC.w / DIE.w, h: GPC.d / DIE.d, prov: 'illustrative',
      info: '8 TPCs × 2 SMs + raster/ROP. Placement schematic.' };
  }),
  { id: 'l2', label: 'L2 cache (128 MiB total)', style: 'sram', u: U(0, 4.4), v: V(0, 22), w: 4.4 / DIE.w, h: 22 / DIE.d, prov: 'sourced', src: ['wp'], info: 'Shared L2 + crossbar. Placement schematic.' },
  ...mcSites().map((m, i) => ({ id: 'mc', label: `Memory controller ${i}`, style: m.edge === 'left' || m.edge === 'right' ? 'phy-v' : 'phy-h', u: U(m.x, m.w), v: V(m.z, m.d), w: m.w / DIE.w, h: m.d / DIE.d, prov: 'sourced', src: ['wp'], info: '32-bit GDDR7 controller + PHY.' })),
  { id: 'pcie-phy', label: 'PCIe 5.0 x16 host interface', style: 'phy-h', u: U(0, 4.4), v: V(-12.6, 2.4), w: 4.4 / DIE.w, h: 2.4 / DIE.d, prov: 'sourced', src: ['ds'] },
  { id: 'frontend', label: 'Front end: host interface, GigaThread engine, AMP', style: 'logic', u: U(0, 4.4), v: V(12.6, 2.4), w: 4.4 / DIE.w, h: 2.4 / DIE.d, prov: 'illustrative' },
];

const tex = (() => {
  let cache = null;
  return () => {
    if (cache) return cache;
    const c = document.createElement('canvas'); c.width = c.height = 256;
    const x = c.getContext('2d');
    x.fillStyle = '#20262b'; x.fillRect(0, 0, 256, 256);
    for (let i = 0; i < 40; i++) { x.fillStyle = `rgba(150,180,210,${0.04 + Math.random() * 0.05})`; x.fillRect(Math.random() * 256, Math.random() * 256, 6 + Math.random() * 40, 1 + Math.random() * 2); }
    cache = new THREE.CanvasTexture(c); cache.colorSpace = THREE.SRGBColorSpace;
    return cache;
  };
})();

export function buildDie() {
  const M = materials();
  const root = new THREE.Group();
  root.userData.scopeRoot = true;
  const add = (o, key, id, label, info, wired, meta, lift) => {
    if (key) o.userData.key = key;
    if (wired) o.userData.wired = wired;
    tagPart(o, id, label, info, meta || { prov: 'illustrative' });
    if (lift) explode(o, ...lift);
    root.add(o);
    return o;
  };

  // silicon base (uses the same floorplan texture as the card's package)
  const base = new THREE.Mesh(box(DIE.w, DIE.h, DIE.d), dieMaterials('gb202', GB202_REGIONS).floorplan);
  base.userData.keep = true;
  add(base, 'die', 'die', 'GB202 die (functional diagram)',
    'GB202: 92.2 billion transistors, ~750 mm², TSMC 4N (whitepaper). This view is a functional diagram — block existence and counts are sourced; positions and sizes are a placement schematic.',
    null, { prov: 'sourced', src: ['wp'] });

  const Y = DIE.h;
  const smMat = new THREE.MeshPhysicalMaterial({ color: '#4fc3a1', roughness: 0.35, metalness: 0.25, clearcoat: 0.4, emissive: '#0d3b30', emissiveIntensity: 0.35 });
  const smOff = new THREE.MeshPhysicalMaterial({ color: '#3a3f44', roughness: 0.6, metalness: 0.2 });
  const slots = smSlots();
  const on = slots.filter((s) => s.enabled), off = slots.filter((s) => !s.enabled);
  const inst = (list, mat) => {
    const m = new THREE.InstancedMesh(box(1, 1, 1), mat, list.length);
    const mm = new THREE.Matrix4();
    list.forEach((s, i) => m.setMatrixAt(i, mm.compose(new THREE.Vector3(s.x, Y, s.z), new THREE.Quaternion(), new THREE.Vector3(SM_TILE.w, SM_TILE.h, SM_TILE.d))));
    m.instanceMatrix.needsUpdate = true; m.computeBoundingSphere(); m.computeBoundingBox();
    m.userData.labels = list.map((s) => `SM · GPC ${s.gpc} · TPC ${s.tpc} · SM ${s.sm}`);
    m.userData.keep = true;
    return m;
  };
  const smOn = inst(on, smMat);
  smOn.name = 'sm-tiles';
  add(smOn, 'sm', 'sm', 'Streaming multiprocessor (SM)',
    '188 enabled on this SKU (whitepaper Table 4). Each SM: 128 FP32/INT32 lanes, 4 fifth-gen Tensor Cores (one per sub-partition), 256 KB register file, 128 KB L1/shared, max 48 resident warps and 99 KB shared memory per block. A DSA decode kernel is a grid of CTAs that land on these 188 tiles — 188 is not a power of two, so grid sizes that are (128, 256, 512 …) leave SMs idle in the last wave.',
    on.map(() => ['l2']), { prov: 'sourced', src: ['wp', 'tg'] });
  const smX = inst(off, smOff);
  smX.name = 'sm-off';
  add(smX, 'sm-off', 'sm-off', 'Disabled SM (TPC fused off)',
    'The full GB202 has 192 SMs; this SKU enables 94 of 96 TPCs = 188 SMs. Which two TPCs are disabled is not published and can vary per chip — the ones shown are illustrative. Code must never assume an SM count: query cudaDevAttrMultiProcessorCount.',
    null, { prov: 'sourced', src: ['wp'] });

  // GPC outlines (thin frames, hoverable)
  const frameMat = new THREE.MeshStandardMaterial({ color: '#7d8c96', roughness: 0.5, metalness: 0.5 });
  const gpcs = new THREE.Group();
  for (let g = 0; g < 12; g++) {
    const side = g < 6 ? -1 : 1, row = g % 6;
    const cx = side * (GPC.x0 + GPC.w / 2), cz = GPC.z0 + row * (GPC.d + 0.1) + GPC.d / 2;
    const f = new THREE.Group();
    for (const [w, d, x, z] of [[GPC.w, 0.12, 0, -GPC.d / 2], [GPC.w, 0.12, 0, GPC.d / 2], [0.12, GPC.d, -GPC.w / 2, 0], [0.12, GPC.d, GPC.w / 2, 0]]) f.add(mesh(box(w, 0.18, d), frameMat, cx + x, Y, cz + z));
    // raster / ROP strip (graphics only)
    f.add(mesh(box(0.5, 0.2, GPC.d - 0.5), new THREE.MeshStandardMaterial({ color: '#5b4d7a', roughness: 0.6 }), cx + side * (GPC.w / 2 - 0.4), Y, cz));
    gpcs.add(f);
  }
  add(gpcs, 'gpc', 'gpc', 'Graphics processing clusters (12)',
    'Each GPC: 8 TPCs (2 SMs each) plus a raster engine and 16 ROPs (graphics). For compute, a GPC matters mostly as the unit a thread-block cluster must fit inside.',
    null, { prov: 'sourced', src: ['wp'] });

  // L2 + crossbar spine
  const l2Mat = new THREE.MeshPhysicalMaterial({ color: '#d8a24a', roughness: 0.4, metalness: 0.4, clearcoat: 0.3 });
  const l2 = new THREE.Group();
  for (let i = 0; i < 16; i++) l2.add(mesh(box(1.9, 0.5, 1.25), l2Mat, (i % 2 ? 1 : -1) * 1.05, Y, -10 + Math.floor(i / 2) * 2.85));
  l2.add(mesh(box(0.3, 0.6, 22.5), M.copper, 0, Y, 0));
  add(l2, 'l2', 'l2', 'L2 cache — 128 MiB total, shared by all SMs',
    '131,072 KB in the whitepaper table. Every global-memory access from an SM goes through it. For DeepSeek-V4.1 decode: one layer\'s selected rows per token are 128 window + 512 compressed rows (215 kB in the native records), and V4.1\'s 64 heads run as 4 sixteen-head CTAs that read the same rows — L2 is where they can share them. Its bandwidth is not published. Blocks drawn = placement schematic; the 128 MiB total is labelled once here.',
    ['sm', 'pcie-phy', ...mcSites().map((_, i) => `mc-${i}`)], { prov: 'sourced', src: ['wp'] });

  // memory controllers
  const mcMat = new THREE.MeshPhysicalMaterial({ color: '#c96a5b', roughness: 0.45, metalness: 0.3 });
  const mcs = new THREE.Group();
  mcSites().forEach((m, i) => {
    const b = mesh(box(m.w, 0.45, m.d), mcMat, m.x, Y, m.z);
    b.userData.key = `mc-${i}`;
    b.userData.wired = ['l2'];
    tagPart(b, 'mc', `Memory controller ${i} (32-bit GDDR7)`,
      `One of sixteen 32-bit controllers (512-bit total). At 28 Gb/s per pin: 32 × 28 / 8 = 112 GB/s each, 1,792 GB/s together. On the card it drives the clamshell pair F${i}/B${i}. Position schematic.`,
      { prov: 'derived', src: ['wp', 'ds'] });
    mcs.add(b);
  });
  root.add(mcs);

  const blk = (x, z, w, d, color) => mesh(box(w, 0.45, d), new THREE.MeshPhysicalMaterial({ color, roughness: 0.45, metalness: 0.3 }), x, Y, z);
  add(blk(0, -12.6, 4.4, 2.4, '#5b8fd1'), 'pcie-phy', 'pcie-phy', 'PCIe 5.0 x16 host interface',
    'Link to the CPU (datasheet: PCIe 5.0 x16). Kernel launches, CUDA-graph replays and host↔device copies enter here; with multiple cards, NCCL traffic also goes through it (no NVLink).',
    ['frontend', 'l2'], { prov: 'sourced', src: ['ds'] });
  add(blk(0, 12.6, 4.4, 2.4, '#9b8bd6'), 'frontend', 'frontend', 'Front end: GigaThread engine (CTA scheduler) + AMP',
    'Distributes CTAs of each launched grid to SMs that have room (registers, shared memory, warps, block slots). A sparse-MLA decode CTA uses 98 KB of shared memory, so each SM holds one. The AI Management Processor (RISC-V context scheduler) is described for Windows HAGS, not as a Linux serving scheduler.',
    ['sm', 'pcie-phy'], { prov: 'sourced', src: ['wp'] });

  shadowAll(root);
  return optimize(root);
}

/** Positions (die-local) of the enabled SM tiles, in instance order — the launch simulation uses them. */
export const ENABLED_SMS = () => smSlots().filter((s) => s.enabled);
