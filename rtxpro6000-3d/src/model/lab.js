// Models behind the story's figures. Pure functions; checked by scripts/verify-model.mjs.
//
// Every assumption that is not a published figure is a named parameter with a default and a
// comment saying so. The UI shows it next to the result.
import { HW } from './hw.js';
import { decodeLayer, FORMATS, MODELS } from './dsa.js';

const BW = HW.dramGBps * 1e9;

// ---------------------------------------------------------------------------------------------
// 1. Little's law for memory: sustained bandwidth = bytes in flight / latency.
//    To reach bandwidth X with latency L you must keep X·L bytes outstanding.
//    `latencyNs` is an ASSUMPTION: GB202's DRAM load latency is not published.
// ---------------------------------------------------------------------------------------------
export function littles({ inflightPerSM, latencyNs, sms = HW.sms }) {
  const demand = (inflightPerSM * sms) / (latencyNs * 1e-9);          // bytes/s the SMs could pull
  const achieved = Math.min(BW, demand);
  return {
    achieved, frac: achieved / BW,
    neededPerSM: (BW * latencyNs * 1e-9) / sms,                        // bytes each SM must keep in flight
    neededChip: BW * latencyNs * 1e-9,
    bound: demand >= BW ? 'bandwidth' : 'latency',
  };
}
// in-flight bytes that real kernels on this path can keep per SM (from their structure)
export const INFLIGHT = {
  oneRow: 288,                                   // a naive gather: one 288-B FP4 row outstanding per SM
  oneWarpLoads: 32 * 16,                         // one warp of 16-B loads
  nativeSlot: 32 * 288,                          // V4.1 native kernel: one 32-row raw FP4 slot in flight
  shippedChunk: 64 * 584,                        // shipped V4-record kernel: one 64-row chunk in flight
};

// ---------------------------------------------------------------------------------------------
// 2. Reuse of gathered rows across head blocks, through L2.
//    Each query token gathers k rows; `heads/hpb` CTAs gather the same rows. If the step's
//    working set (B·k·656 B) fits in the share of L2 available to it, DRAM sees the rows once;
//    if not, the overflow fraction is re-fetched by every later head block (simplified:
//    no LRU dynamics, uniform reuse distance). `l2Share` is an ASSUMPTION (weights and the
//    indexer scan stream through L2 too).
// ---------------------------------------------------------------------------------------------
export function reuse({ B, heads = 64, hpb = 16, k = 640, rowBytes = (128 * 528 + 512 * 288) / 640, l2Share = 0.5 }) {
  // defaults: DeepSeek-V4.1 — 64 heads, 640 rows per token-layer (128 window + 512 compressed), native records
  const hb = Math.ceil(heads / hpb);
  const unique = B * k * rowBytes;
  const l2 = HW.l2MiB * 1024 * 1024 * l2Share;
  const fit = Math.min(1, l2 / unique);
  const l2ToSM = unique * hb;                                         // always: every CTA reads its rows
  const dram = unique * (1 + (hb - 1) * (1 - fit));                   // first block misses; others miss if evicted
  return { hb, unique, l2ToSM, dram, fit, amplification: dram / unique };
}

// ---------------------------------------------------------------------------------------------
// 3. Radix select of the top-k: the algorithm persistent_topk uses, on any score array.
//    Pass 1: 256-bin histogram of the top 8 bits of an order-preserving key; find the bin that
//    holds the k-th largest; everything in higher bins is selected. Refinement passes repeat on
//    the next bits for the boundary bin only. Returns the trace for drawing.
// ---------------------------------------------------------------------------------------------
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
export function orderKey(x) {                                          // larger float -> larger uint
  f32[0] = x;
  const b = u32[0];
  return (b & 0x80000000 ? ~b : b | 0x80000000) >>> 0;
}
export function radixTopK(scores, k) {
  const keys = Array.from(scores, orderKey);
  let cand = keys.map((_, i) => i), need = k, shift = 24, prefix = 0, mask = 0;
  const selected = [], passes = [];
  while (cand.length && need > 0 && shift >= 0) {
    const hist = new Array(256).fill(0);
    for (const i of cand) hist[(keys[i] >>> shift) & 255]++;
    let acc = 0, bin = 255;
    for (; bin >= 0; bin--) { if (acc + hist[bin] >= need) break; acc += hist[bin]; }
    passes.push({ shift, hist, bin, above: acc, cand: cand.length });
    for (const i of cand) if (((keys[i] >>> shift) & 255) > bin) selected.push(i);
    need -= acc;
    cand = cand.filter((i) => ((keys[i] >>> shift) & 255) === bin);
    prefix = (prefix << 8) | bin; mask = (mask << 8) | 255;
    if (cand.length <= need) { selected.push(...cand); need -= cand.length; cand = []; break; }
    shift -= 8;
  }
  if (need > 0) selected.push(...cand.slice(0, need));               // exact ties: any order
  return { selected, passes };
}
/** Illustrative index-score row: recency ramp + a few far-back spikes + noise. Synthetic. */
export function syntheticScores(N, seed = 7) {
  let s = seed >>> 0;
  const r = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const spikes = Array.from({ length: 6 }, () => Math.floor(r() * N * 0.8));
  return Float32Array.from({ length: N }, (_, i) => {
    const recency = Math.exp(-(N - 1 - i) / (N * 0.05)) * 2.2;
    const spike = spikes.reduce((a, c) => a + 2.6 * Math.exp(-((i - c) ** 2) / (2 * (N * 0.004) ** 2)), 0);
    const noise = -Math.log(1 - r() * 0.999) * 0.35;                   // exponential noise >= 0 (ReLU-like)
    return recency + spike + noise;
  });
}

// ---------------------------------------------------------------------------------------------
// 4. Design lab: one decode layer under a set of interventions. Bytes-only floors, like dsa.js.
//    kind: 'kernel' = changes kernels only; 'format' = changes cached numerics (quality risk);
//    'model' = needs a model trained for it (V4.1-style). Each returns modified stage bytes.
// ---------------------------------------------------------------------------------------------
export const MOVES = [
  { id: 'fuseTopk', kind: 'kernel', label: 'Fuse top-k into the indexer', tier: 'H',
    why: 'No FP32 logits row written and read back; one launch fewer.' },
  { id: 'mg64', kind: 'kernel', label: '64 heads per attention CTA', tier: 'H',
    why: 'Each gathered row read once into shared memory for 64 heads instead of once per 16.' },
  { id: 'fp4keys', kind: 'format', label: 'MXFP4 index keys (68 B)', tier: 'H',
    why: 'Half the scan bytes; V3.2 was not trained for it — top-k recall must be proven.' },
  { id: 'fp8w', kind: 'format', label: 'FP8 W_UK / W_UV', tier: 'H',
    why: 'Half the absorption weight bytes; changes numerics of the up-projections.' },
  { id: 'prefilter', kind: 'model', label: 'Block pre-filter (V4.1-style)', tier: 'H',
    why: 'Score 8-token block summaries, rescore 2,048 candidate blocks. Needs a model trained for it.' },
];

export function lab({ model = 'dsv32', N, B, tp = 1, nextN = 1, moves = {} }) {
  const d = decodeLayer({ model, N, B, tp, nextN, idxFmt: moves.fp4keys ? 'idxFp4' : 'idx' });
  const m = MODELS[model];
  const T = B * nextN;
  const S = Object.fromEntries(d.stages.map((s) => [s.id, { ...s }]));
  const keyRow = moves.fp4keys ? FORMATS.idxFp4.bytes : FORMATS.idx.bytes;
  if (moves.prefilter) {
    // scan N/8 block summaries (one key-sized row each) + rescore 2048 blocks × 8 tokens
    const keys = Math.ceil(N / 8) + Math.min(N, 2048 * 8);
    S.indexer.bytes = B * keys * keyRow + T * keys * 4;
    S.indexer.flops = T * keys * m.idxHeads * m.idxDim * 2;
    S.topk.bytes = T * keys * 4 + T * m.topk * 4;
  }
  if (moves.fuseTopk) {
    S.indexer.bytes -= T * (moves.prefilter ? Math.ceil(N / 8) + Math.min(N, 16384) : N) * 4;
    S.topk.bytes = T * m.topk * 4;
  }
  if (moves.fp8w) { S.absorb.bytes /= 2; S.unabsorb.bytes /= 2; }
  const heads = m.heads / tp;
  const hb = moves.mg64 ? Math.ceil(heads / 64) : Math.ceil(heads / 16);
  const l2Gather = S.smla.detail.uniqueGather * hb;
  const fl = (s, peak) => Math.max(s.bytes / BW, s.flops / peak);
  const peaks = { indexer: (moves.fp4keys ? HW.tc.fp4 : HW.tc.fp8) * 1e12, topk: 1, absorb: HW.tc.bf16 * 1e12, smla: HW.tc.fp8 * 1e12, unabsorb: HW.tc.bf16 * 1e12 };
  const stages = Object.values(S).map((s) => ({ ...s, t: fl(s, peaks[s.id]) }));
  const total = stages.reduce((a, s) => a + s.t, 0);
  return { stages, total, perToken: total / nextN, l2Gather, hb, layers: m.layers, perStep: total * m.layers };
}

// ---------------------------------------------------------------------------------------------
// 5. FP4 → FP8 re-quantisation, exactly as FlashInfer's DSV4_1 convert stage does it
//    (requantize_e2m1_e4m3_g16_to_e4m3_ue8m0_g32): v = e2m1 × e4m3 scale (per 16), one UE8M0 per 32
//    with e = ceil(log2(max(amax/448, 1e-4))), then every v·2^-e rounded to E4M3 (RNE, saturating).
// ---------------------------------------------------------------------------------------------
export const E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
export function e4m3(x) {                         // round-to-nearest-even to FP8 E4M3 (finite, ±448)
  const sgn = x < 0 ? -1 : 1, a = Math.min(Math.abs(x), 448);
  if (a === 0) return 0;
  let e = Math.floor(Math.log2(a));
  e = Math.max(e, -6);                            // below 2^-6: subnormal spacing 2^-9
  const q = 2 ** (e - 3);                         // 3 mantissa bits
  let m = a / q, r = Math.round(m);
  if (Math.abs(m - Math.trunc(m) - 0.5) < 1e-12) r = Math.trunc(m) % 2 === 0 ? Math.trunc(m) : Math.trunc(m) + 1;
  return sgn * Math.min(r * q, 448);
}
export function requant32(codes, s0, s1) {
  const v = codes.map((c, i) => (c < 0 ? -E2M1[-c] : E2M1[c]) * (i < 16 ? s0 : s1));
  const amax = Math.max(...v.map(Math.abs));
  const e = Math.ceil(Math.log2(Math.max(amax / 448, 1e-4)));
  const out = v.map((x) => e4m3(x * 2 ** -e) * 2 ** e);
  const errs = v.map((x, i) => (x === 0 ? 0 : Math.abs(out[i] - x) / Math.abs(x)));
  return { v, e, ue8m0: e + 127, out, changed: errs.filter((x) => x > 0).length, maxErr: Math.max(...errs) };
}
