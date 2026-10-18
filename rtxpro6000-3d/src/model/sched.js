// Schedules for the simulations, as data (no three.js). Checked by scripts/verify-model.mjs.
//
// 1) chunkPipeline — one FlashInfer DSv3.2 sparse-MLA decode CTA on one SM.
//    Conventions: a CTA owns HPB = 16 heads of one query token and a contiguous range of
//    64-candidate chunks. The IO warp gathers chunk c into buffer c % bufs; it may start only when
//    (a) it finished issuing chunk c-1 (one IO warp, serial), and (b) the math warps released
//    buffer c % bufs, i.e. finished chunk c - bufs. Math on chunk c starts after gather c landed
//    (mbar_full) and math c-1 finished. Gather time = bytes / source rate (bytes per SM clock).
//    Math time = MMA cycles at the per-SM dense peak + an explicit, user-set "other" term
//    (softmax, barriers, P re-quantisation — NOT modelled from first principles; measure it).
// 2) gridWaves — CTAs of one launch mapped onto the 188 SMs in arrival order, 1 CTA per SM.
import { HW, DERIVED } from './hw.js';

export const CHUNK = { HPB: 16, BI: 64, rowBytes: 656, dNope: 512, dRope: 64, dV: 512 };

/** Tensor-core cycles for one 64-candidate chunk at peak (all 4 SMSP tensor cores busy). */
export function chunkMmaCycles({ HPB = 16, BI = 64 } = {}) {
  const f = DERIVED.flopPerClkSM;
  const qkNope = (HPB * BI * CHUNK.dNope * 2) / f.fp8;     // block-scaled FP8
  const qkRope = (HPB * BI * CHUNK.dRope * 2) / f.bf16;    // BF16 RoPE part
  const pv = (HPB * BI * CHUNK.dV * 2) / f.fp8;            // FP8 P·V
  return { qkNope, qkRope, pv, total: qkNope + qkRope + pv };
}

/** DRAM fair share per SM in bytes per SM clock when `activeSMs` stream at once. */
export const dramBytesPerClk = (activeSMs = HW.sms) => (HW.dramGBps * 1e9) / (HW.boostGHz * 1e9) / activeSMs;

export function chunkPipeline({ chunks = 8, bufs = 2, srcBytesPerClk = dramBytesPerClk(), otherCycles = 0, HPB = 16, BI = 64 } = {}) {
  const gatherC = (BI * CHUNK.rowBytes) / srcBytesPerClk;
  const mma = chunkMmaCycles({ HPB, BI });
  const mathC = mma.total + otherCycles;
  const items = [];
  const gEnd = [], mEnd = [];
  for (let c = 0; c < chunks; c++) {
    const g0 = Math.max(c ? gEnd[c - 1] : 0, c >= bufs ? mEnd[c - bufs] : 0);
    gEnd[c] = g0 + gatherC;
    items.push({ row: 'io', chunk: c, buf: c % bufs, t0: g0, t1: gEnd[c], kind: 'gather' });
    const m0 = Math.max(gEnd[c], c ? mEnd[c - 1] : 0);
    mEnd[c] = m0 + mathC;
    // split the math block into its phases for display (same total)
    let t = m0;
    for (const [kind, dur] of [['qk', mma.qkNope + mma.qkRope], ['other', otherCycles], ['pv', mma.pv]]) {
      if (dur > 0) items.push({ row: 'math', chunk: c, buf: c % bufs, t0: t, t1: t + dur, kind });
      t += dur;
    }
  }
  const total = mEnd[chunks - 1];
  return {
    items, total, gatherC, mathC, mma,
    tcUtil: (mma.total * chunks) / total,           // fraction of time the tensor cores are busy at peak rate
    bytes: chunks * BI * CHUNK.rowBytes,
    bound: gatherC > mathC ? 'gather' : 'math',
    assumptions: `Ideal schedule, not measured. Gather at ${srcBytesPerClk.toFixed(2)} B/clk/SM; MMA at the dense per-SM peak (FP8 ${DERIVED.flopPerClkSM.fp8}, BF16 ${DERIVED.flopPerClkSM.bf16} FLOP/clk); "other" = ${otherCycles} cycles/chunk (softmax, barriers, re-quantisation) is your input.`,
  };
}

/** CTAs of one grid in issue order → (sm index, wave). */
export function gridWaves(ctas, sms = HW.sms) {
  const out = [];
  for (let i = 0; i < ctas; i++) out.push({ cta: i, sm: i % sms, wave: Math.floor(i / sms) });
  const waves = Math.ceil(ctas / sms);
  return { list: out, waves, lastWaveSMs: ctas - (waves - 1) * sms, util: ctas / (waves * sms) };
}

/**
 * Exact greedy list-scheduling makespan: CTAs start in grid order on the first free SM
 * (1 CTA/SM). `work[i]` is CTA i's duration in any unit. Returns placements for animation.
 */
export function listMakespan(work, sms = HW.sms) {
  const free = new Array(sms).fill(0);
  const placed = [];
  work.forEach((w, i) => {
    let best = 0;
    for (let s = 1; s < sms; s++) if (free[s] < free[best]) best = s;
    placed.push({ cta: i, sm: best, t0: free[best], t1: free[best] + w });
    free[best] += w;
  });
  return { placed, makespan: Math.max(...free), busy: work.reduce((a, b) => a + b, 0) / (sms * Math.max(...free)) };
}

/**
 * FlashInfer sparse-MLA decode grid (tokens fastest, then head blocks, then splits — blockIdx
 * x, y, z) with `cpb` chunks per split → per-CTA work in chunks, in launch order.
 */
export function decodeGridWork(tokens, headBlocks, chunks, cpb) {
  const splits = Math.ceil(chunks / cpb), work = [];
  for (let z = 0; z < splits; z++) {
    const w = Math.min(cpb, chunks - z * cpb);
    for (let y = 0; y < headBlocks; y++) for (let x = 0; x < tokens; x++) work.push(w);
  }
  return { work, splits };
}

/**
 * V4.1 decode CTA pipelines on sm_120 (16 heads, one query token, the layer's 640 candidates:
 * 128 SWA rows + 512 compressed rows). Two kernels from FlashInfer 5b0f0ca:
 *  - 'shipped': fp8_decode with the 584-B V4 record — IO warp gathers 64-row chunks into 2 KV
 *    buffers; 8 math warps do QK / softmax / P·V.
 *  - 'native': DSV4_1 mixed cache — a gather warpgroup lands raw rows (288-B FP4 for compressed,
 *    528-B FP8 for SWA) in a 2-slot raw ring; a convert warpgroup turns FP4 into FP8 + UE8M0 into
 *    2 KV buffers; one math warpgroup computes. 32-row chunks.
 * Rates: gather = bytes / srcBytesPerClk; math = MMA cycles at the per-SM dense peak (only one
 * warpgroup computes in 'native', i.e. one SMSP's worth of issue per warp — the model keeps the
 * SM peak and says so); convert = `convertCyclesPerRow` × rows (an input — not published).
 */
export function v41Pipeline({ kind = 'native', srcBytesPerClk = dramBytesPerClk(), convertCyclesPerRow = 0, otherCycles = 0 } = {}) {
  const BI = kind === 'native' ? 32 : 64;
  const rows = [...Array(128).fill('swa'), ...Array(512).fill('main')];
  const rowBytes = (t) => (kind === 'native' ? (t === 'swa' ? 528 : 288) : 584);
  const f = DERIVED.flopPerClkSM;
  const mathPerRow = (16 * 512 * 2 + 16 * 512 * 2) / f.fp8;            // QK (d 512) + P·V (d 512), FP8
  const chunks = [];
  for (let i = 0; i < rows.length; i += BI) {
    const r = rows.slice(i, i + BI);
    chunks.push({ bytes: r.reduce((a, t) => a + rowBytes(t), 0), fp4: r.filter((t) => t === 'main').length * (kind === 'native' ? 1 : 0), n: r.length });
  }
  const bufs = 2, items = [];
  const gE = [], cE = [], mE = [];
  chunks.forEach((c, i) => {
    const g0 = Math.max(i ? gE[i - 1] : 0, i >= bufs ? (kind === 'native' ? cE[i - bufs] : mE[i - bufs]) : 0);
    gE[i] = g0 + c.bytes / srcBytesPerClk;
    items.push({ row: 'gather', chunk: i, t0: g0, t1: gE[i], kind: 'gather' });
    let ready = gE[i];
    if (kind === 'native') {
      const c0 = Math.max(gE[i], i ? cE[i - 1] : 0, i >= bufs ? mE[i - bufs] : 0);
      cE[i] = c0 + c.fp4 * convertCyclesPerRow;
      if (cE[i] > c0) items.push({ row: 'convert', chunk: i, t0: c0, t1: cE[i], kind: 'convert' });
      ready = cE[i];
    }
    const m0 = Math.max(ready, i ? mE[i - 1] : 0);
    mE[i] = m0 + c.n * mathPerRow + otherCycles;
    items.push({ row: 'math', chunk: i, t0: m0, t1: mE[i], kind: 'math' });
  });
  const total = mE[mE.length - 1];
  const mma = chunks.reduce((a, c) => a + c.n * mathPerRow, 0);
  return { kind, BI, chunks, items, total, bytes: chunks.reduce((a, c) => a + c.bytes, 0), tcUtil: mma / total, mma };
}
