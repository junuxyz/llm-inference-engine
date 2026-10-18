// One SM120 streaming multiprocessor as an architectural model (schematic units, not a floorplan),
// with the shared-memory carve of FlashInfer's DeepSeek-V4.1 sparse-MLA decode CTAs (native mixed-cache and shipped V4-record).
//
// Sourced per SM (whitepaper + tuning guide CC 12.0): 4 sub-partitions (SMSPs), 128 unified
// FP32/INT32 lanes (32 per SMSP), 4 fifth-gen Tensor Cores (1 per SMSP), 256 KB registers
// (64 KB per SMSP = 16,384 x 32-bit), 128 KB combined L1/shared, 48 warps max (12 per SMSP),
// 4 texture units, 1 RT core, 2 FP64 units.
// Sourced kernel layouts: flashinfer sparse_mla_sm120/kernels/{dsv41_fp8,fp8_decode}/resources.cuh (5b0f0ca).
// Illustrative: geometry, block sizes, LD/ST and SFU depiction (counts unpublished), and the
// warp→SMSP assignment (warp_id % 4 is the commonly observed mapping, not a documented contract).
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { box, mesh } from '../lib/geom.js';
import { tagPart, explode, shadowAll } from '../lib/util.js';
import { optimize } from '../lib/optimize.js';
import { smemPlans } from '../model/v41.js';

export const SMV = {
  smsp: [[-25, -32], [25, -32], [-25, 4], [25, 4]],   // centres of the 4 sub-partitions
  sp: { w: 46, d: 32 },
  smem: { x: 0, z: 31, w: 96, d: 10 },               // L1/shared slab
};
const lerp = (a, b, t) => a + (b - a) * t;
const mat = (color, o = {}) => new THREE.MeshPhysicalMaterial({ color, roughness: 0.42, metalness: 0.25, clearcoat: 0.35, ...o });

const SEG_COLORS = { 'Q': '#8fd0ff', 'KV fp8': '#3987e5', 'KV NoPE': '#3987e5', 'KV scales': '#6ea8ef', 'KV RoPE': '#2a5fa8', 'raw FP4': '#199e70', 'W': '#d55181', 'P': '#7ce0c3' };
const segColor = (label) => { for (const k of Object.keys(SEG_COLORS)) if (label.startsWith(k)) return SEG_COLORS[k]; return '#7a8590'; };
export const SMEM_PLANS = (() => { const p = smemPlans(); return { native: p.mixed, shipped: p.dsv4 }; })();
export const SMEM_SEGMENTS = SMEM_PLANS.native.rows.map(([label, bytes]) => ({ label, bytes, color: segColor(label) }));

export function buildSM() {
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

  // base plate
  const base = mesh(new RoundedBoxGeometry(110, 2, 98, 2, 0.8).translate(0, -1, 0), mat('#1d2328', { metalness: 0.4 }), 0, 0, -3);
  add(base, null, 'sm-base', 'One SM (schematic)', 'Architectural model of one SM120 SM. Counts are sourced; geometry is a schematic.', null, { prov: 'illustrative' });

  const C = {
    sched: mat('#9b8bd6'), rf: mat('#e0b94a', { metalness: 0.4 }), lane: mat('#4fc3a1'), tc: mat('#ff6f61', { emissive: '#3a0d08', emissiveIntensity: 0.3 }),
    ldst: mat('#5b8fd1'), sfu: mat('#7a8b99'), warp: mat('#2a3138'), l0: mat('#6f7f8c'),
  };
  SMV.smsp.forEach(([cx, cz], q) => {
    const g = new THREE.Group();
    g.position.set(cx, 0, cz);
    // plate
    g.add(mesh(box(SMV.sp.w, 0.6, SMV.sp.d), mat('#262e35'), 0, 0, 0));
    // warp scheduler + dispatch (front edge)
    const sch = mesh(box(SMV.sp.w - 4, 3, 4), C.sched, 0, 0.6, -SMV.sp.d / 2 + 3);
    sch.userData.key = `sched-${q}`; sch.userData.wired = [`rf-${q}`, `tc-${q}`, `lanes-${q}`];
    tagPart(sch, 'sched', `Warp scheduler + dispatch (SMSP ${q})`,
      'Each cycle picks one eligible warp of the (up to) 12 resident on this sub-partition and issues one instruction. Latency hiding = having another eligible warp when one stalls (memory, barrier, MMA dependency).',
      { prov: 'sourced', src: ['wp', 'tg'] });
    g.add(sch);
    // 12 warp slots (pegs) on top of the scheduler
    const pegs = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.9, 0.9, 1.6, 12).translate(0, 0.8, 0), C.warp.clone(), 12);
    for (let i = 0; i < 12; i++) pegs.setMatrixAt(i, new THREE.Matrix4().makeTranslation(-17.6 + i * 3.2, 3.6, -SMV.sp.d / 2 + 3));
    pegs.instanceMatrix.needsUpdate = true; pegs.computeBoundingSphere();
    pegs.setColorAt(0, new THREE.Color('#2a3138'));
    for (let i = 0; i < 12; i++) pegs.setColorAt(i, new THREE.Color('#2a3138'));
    pegs.name = `warps-${q}`; pegs.userData.keep = true;
    pegs.userData.labels = Array.from({ length: 12 }, (_, i) => `Warp slot ${q * 12 + i} (SMSP ${q})`);
    tagPart(pegs, 'warp-slot', 'Resident warp slots', '12 per sub-partition, 48 per SM (CC 12.0). A CTA\'s warps are spread over the 4 SMSPs. The native V4.1 decode CTA has 12 warps in three roles (gather, convert, math); the shipped one has 9 (1 IO + 8 math). Either way shared memory, not warps, limits it to one CTA per SM.', { prov: 'sourced', src: ['tg'] });
    g.add(pegs);
    // register file: 64 KB = 16,384 x 32-bit, drawn as 4 banks
    const rf = new THREE.Group();
    for (let b = 0; b < 4; b++) rf.add(mesh(box(9.6, 5, 7), C.rf, -15 + b * 10.2, 0.6, -6));
    rf.userData.key = `rf-${q}`; rf.userData.wired = [`tc-${q}`, `lanes-${q}`, `sched-${q}`, `ldst-${q}`];
    tagPart(rf, 'rf', `Register file (SMSP ${q}): 64 KB`,
      '16,384 × 32-bit registers per sub-partition (256 KB / 65,536 per SM). MMA fragments and accumulators live here, not in shared memory. Budget: warps × 32 × regs/thread ≤ 65,536 per SM. Example: DeepGEMM\'s SM120 indexer runs 8 math warps at 232 regs + 4 TMA warps at 40 = 64,512. Bank split drawn is illustrative.',
      { prov: 'sourced', src: ['wp', 'tg'] });
    g.add(rf);
    // 32 FP32/INT32 lanes
    const lanes = new THREE.InstancedMesh(box(1, 1, 1), C.lane, 32);
    for (let i = 0; i < 32; i++) lanes.setMatrixAt(i, new THREE.Matrix4().compose(new THREE.Vector3(-19 + (i % 16) * 1.9, 0.6, 3 + Math.floor(i / 16) * 2.4), new THREE.Quaternion(), new THREE.Vector3(1.4, 2.2, 1.8)));
    lanes.instanceMatrix.needsUpdate = true; lanes.computeBoundingSphere();
    lanes.userData.key = `lanes-${q}`; lanes.userData.wired = Array.from({ length: 32 }, () => [`rf-${q}`]);
    tagPart(lanes, 'lanes', `FP32/INT32 lanes (SMSP ${q}): 32`,
      'Unified lanes: each does FP32 or INT32 in a given clock, not both (whitepaper). Softmax max/sum and rescaling, scale multiplies, index arithmetic and the indexer\'s weighted ReLU run here (exp2 goes to the SFU). 128 per SM × 188 × 2 FLOP × 2.617 GHz ≈ 126 TFLOPS FP32.',
      { prov: 'sourced', src: ['wp'] });
    g.add(lanes);
    // tensor core
    const tc = mesh(new RoundedBoxGeometry(14, 6, 10, 2, 0.8).translate(0, 3, 0), C.tc, 13, 0.6, 7);
    tc.name = `tc-${q}`; tc.userData.keep = true;
    tc.userData.key = `tc-${q}`; tc.userData.wired = [`rf-${q}`, `sched-${q}`];
    tagPart(tc, 'tc', `Tensor Core (SMSP ${q}), 5th gen`,
      'Fed by warp-level mma.sync from registers (no TMEM, no wgmma on SM120). At boost clock one SMSP finishes a dense m16n8k16 BF16, m16n8k32 FP8 or m16n8k64 FP4 MMA every 16 cycles (derived from the whitepaper peaks: 256 / 512 / 1,024 FLOP per clock per Tensor Core). So each warp scheduler must issue an MMA at least every 16 cycles to keep it busy.',
      { prov: 'derived', src: ['wp', 'ptx'] });
    g.add(tc);
    // LD/ST and SFU strips (counts unpublished)
    const ld = mesh(box(4, 3, 20), C.ldst, -21, 0.6, 3);
    ld.userData.key = `ldst-${q}`; ld.userData.wired = ['smem', `rf-${q}`];
    tagPart(ld, 'ldst', `Load/store units (SMSP ${q})`, 'Issue ld/st/ldmatrix to the L1/shared slab. ldmatrix.x4 moves four 8×8 16-bit (or 8×16 8-bit) tiles into MMA fragment registers in one instruction. Count per SMSP unpublished.', { prov: 'illustrative', src: ['ptx'] });
    g.add(ld);
    const sfu = mesh(box(4, 2.4, 8), C.sfu, 21, 0.6, -6);
    tagPart(sfu, 'sfu', `Special-function unit (SMSP ${q})`, 'exp2, rcp, rsqrt — the softmax\'s exp2f lands here. Count unpublished.', { prov: 'illustrative' });
    g.add(sfu);
    root.add(g);
  });

  // ---- L1 / shared memory slab, carved for the DSA decode CTA ----
  const S = SMV.smem;
  const shell = mesh(box(S.w, 1.2, S.d), mat('#30383f'), S.x, 0, S.z);
  shell.userData.key = 'smem'; shell.userData.wired = ['tma', 'ldst-0', 'ldst-1', 'ldst-2', 'ldst-3'];
  tagPart(shell, 'smem', 'L1 / shared memory: 128 KB per SM',
    'Unified L1 data cache + shared memory (whitepaper: 128 KB). A single CTA may reserve at most 99 KB (tuning guide; CUTLASS uses (100−1)·1024 B for sm_120). The coloured bars are FlashInfer\'s V4.1 decode CTA to the byte — the native mixed-cache kernel (65,872 B) or, with "As served on sm_120 today", the V4-record kernel vLLM runs (92,832 B).',
    { prov: 'sourced', src: ['wp', 'tg', 'cutlass'] });
  root.add(shell);
  const totalCap = 128 * 1024;
  for (const which of ['native', 'shipped']) {
    const plan = SMEM_PLANS[which];
    const segs = new THREE.Group(); segs.name = `smem-carve-${which}`; segs.userData.keep = true;
    let x0 = S.x - S.w / 2;
    plan.rows.forEach(([label, bytes], i) => {
      const w = (bytes / totalCap) * S.w;
      const col = segColor(label);
      const m = mesh(box(Math.max(0.05, w - 0.08), 2.2, S.d - 1.6), mat(col, { emissive: col, emissiveIntensity: 0.12 }), x0 + w / 2, 1.2, S.z);
      m.name = `smem-seg-${which}-${i}`; m.userData.keep = true;
      tagPart(m, 'smem-seg', `${label}: ${bytes.toLocaleString()} B`, segInfo(label, which), { prov: 'derived', src: [which === 'native' ? 'fi41' : 'fidec'] });
      segs.add(m);
      x0 += w;
    });
    const rest = totalCap - plan.total, rw = (rest / totalCap) * S.w;
    const rm = mesh(box(rw - 0.08, 0.6, S.d - 1.6), mat('#56616b'), x0 + rw / 2, 1.2, S.z);
    tagPart(rm, 'smem-seg', `Left for L1 cache: ${rest.toLocaleString()} B`, `This CTA reserves ${plan.total.toLocaleString()} B of the SM's 128 KB L1/shared; the rest stays L1 data cache. A second CTA would need another ${plan.total.toLocaleString()} B — more than the 100 KB shared carve — so one CTA per SM.`, { prov: 'derived', src: ['tg', 'fi41'] });
    segs.add(rm);
    segs.visible = which === 'native';
    root.add(segs);
  }

  // ---- TMA / async copy engine, texture, RT core, instruction cache ----
  const tma = mesh(new RoundedBoxGeometry(18, 5, 7, 2, 0.8).translate(0, 2.5, 0), mat('#3fb7d6', { emissive: '#08303a', emissiveIntensity: 0.35 }), -38, 0, 42);
  tma.name = 'tma'; tma.userData.keep = true;
  tma.userData.key = 'tma'; tma.userData.wired = ['smem'];
  tagPart(tma, 'tma', 'Async copy engine (TMA / bulk copies)',
    'Moves global → shared memory without threads touching the data, signalling completion on an mbarrier (expect_tx / complete_tx). Two flavours matter for DeepSeek-V4.1: cp.async.bulk.tensor (tiled, swizzled — DeepGEMM\'s indexer loads contiguous index-key pages this way) and plain cp.async.bulk of N bytes, which can fetch any single row — how a sparse-attention CTA lands its 640 selected rows (128 window + 512 compressed) without a tensor map. On SM120 TMA multicast is not advised (CUTLASS fixes GeForce clusters at 1×1×1), so each CTA issues its own loads. Existence: PTX requires sm_90+; position illustrative.',
    { prov: 'sourced', src: ['ptx', 'cutlass'] });
  root.add(tma);
  const tex = new THREE.Group();
  for (let i = 0; i < 4; i++) tex.add(mesh(box(5, 2.5, 5), mat('#59636b'), -12 + i * 6, 0, 42));
  tagPart(tex, 'tex', 'Texture units (4)', 'Graphics. Unused by DSA kernels.', { prov: 'sourced', src: ['wp'] });
  root.add(tex);
  const rt = mesh(box(10, 3, 6), mat('#59636b'), 18, 0, 42);
  tagPart(rt, 'rt', 'RT core', 'Ray-tracing core (graphics). Unused by DSA kernels.', { prov: 'sourced', src: ['wp'] });
  root.add(rt);
  const ic = mesh(box(14, 2.5, 6), mat('#6f7f8c'), 38, 0, 42);
  tagPart(ic, 'icache', 'Instruction cache', 'Feeds the four schedulers. A fully unrolled kernel with many template instantiations can thrash it — one reason DeepGEMM JIT-compiles exactly the shape it needs.', { prov: 'illustrative' });
  root.add(ic);

  shadowAll(root);
  return optimize(root);
}

function segInfo(label, which) {
  if (label.startsWith('raw FP4')) return 'The native V4.1 kernel\'s landing zone: the gather warpgroup bulk-copies raw rows here (288-B FP4 compressed rows, 528-B FP8 window rows) for the convert warpgroup to expand. Two 32-row slots, so one lands while the other is converted.';
  if (label.startsWith('KV fp8')) return 'Two 32-row buffers of FP8 rows (512 values + 16 UE8M0 scales = 528 B): what the convert warpgroup produces and the math warpgroup consumes. FP8 because the block-scaled MMA wants UE8M0-per-32 scales, which the FP4 cache\'s E4M3-per-16 scales are not.';
  if (label.startsWith('KV NoPE')) return 'Shipped (V4 record): two 64-row buffers of 448 FP8 NoPE bytes (+16 pad). The 64 RoPE dims travel separately as BF16.';
  if (label.startsWith('KV RoPE')) return 'Shipped (V4 record): 64 BF16 RoPE values per row, two buffers. V4.1\'s own record quantises RoPE dims too, so the native kernel has no such buffer.';
  if (label.startsWith('KV scales')) return 'Per-row UE8M0 scales gathered next to the data.';
  if (label.startsWith('Q')) return 'This CTA\'s 16 query heads, quantised to FP8 once (plus scales / RoPE part).';
  if (label.startsWith('W')) return 'Softmax probabilities re-quantised to FP8 (and their per-head scales) so P·V also runs as an FP8 MMA.';
  if (label.startsWith('P')) return 'Static probability tile.';
  if (label.startsWith('softmax')) return 'Cross-warp max/sum exchange for the online softmax.';
  return 'mbarrier objects: full/empty pairs for each ring slot (expect_tx / complete_tx).';
}

export { lerp };
