// DeepSeek-V4.1-Flash attention (CSA2 + CED + hierarchical indexer) on one RTX PRO 6000.
// Pure data + functions; checked by scripts/verify-model.mjs.
//
// SOURCES (exact): HF config.json / inference/config.json; inference/model.py (Attention,
// Compressor, Indexer, select_candidate_blocks); the V4.1 tech report §2.2–2.4, §3.2, §4.2.1;
// FlashMLA README (528-B / 288-B records); vLLM 371745e (deepseek_v41/*, config/attention.py);
// FlashInfer 5b0f0ca (sparse_mla_sm120 kv_cache_traits, dsv41_fp8, fp8_decode resources).
//
// CONVENTIONS: "per token" = one decode query token, all 40 backbone layers, one sequence with N
// cached tokens. Bytes decimal. Floors = bytes / 1,792 GB/s or FLOPs / dense peak. Not measured.
import { HW } from './hw.js';

export const V41 = {
  name: 'DeepSeek-V4.1-Flash', layers: 40, encoder: 20, decoder: 20, heads: 64, headDim: 512, ropeDim: 64,
  qLora: 1280, oGroups: 8, oLora: 1024, window: 128, idxHeads: 32, idxDim: 128, topk: 512,
  candBlocks: 2048, candBlockSize: 8, dim: 5120, backboneParams: '552B', active: '8B prefill / 16B decode',
};

// Layer plan from the tech report §4.2.1 + config (compress_ratios, kv_source_layers, index_source_layers).
// mode: 'swa' (sliding window only), 'full', 'reindex', 'reuse'. ratio m: compressed KV is N/m entries.
export const LAYERS = Array.from({ length: 40 }, (_, l) => {
  if (l < 2) return { l, part: 'encoder', mode: 'swa', ratio: 0, src: null };
  if (l < 20) { const g = Math.floor((l - 2) / 6), s = 2 + g * 6; return { l, part: 'encoder', mode: l === s ? 'full' : 'reuse', ratio: 2, src: s, idxSrc: s }; }
  const g = Math.floor((l - 20) / 4), s = 20 + g * 4;
  return { l, part: 'decoder', mode: l === 20 ? 'full' : l === s ? 'reindex' : 'reuse', ratio: 1, src: 20, idxSrc: s, candidateSource: l === 20, usesCandidates: l > 20 && l === s };
});

// Record formats (bytes per cached entry).
export const REC = {
  // design = the format V4.1 was trained / QAT'd for (FlashMLA records)
  design: { swa: 528, main: 288, idx: 68, logit: 4 },   // FP32 logits for dense scans; candidate-only scoring writes BF16 (below)
  // shipped = vLLM 371745e on sm_120: fp8_ds_mla V4 record (584 B) for SWA and compressed KV
  // (nvfp4_ds_mla gated to SM100), FP8 index cache (MXFP4 gated to SM10x), FP32 logits
  shipped: { swa: 584, main: 584, idx: 132, logit: 4 },
};
export const REC_PARTS = {
  swaDesign: [['512 × FP8 e4m3 (RoPE dims included)', 512], ['16 × UE8M0 scale (one per 32)', 16]],
  mainDesign: [['512 × FP4 e2m1 (2 per byte)', 256], ['32 × E4M3 scale (one per 16)', 32]],
  idxDesign: [['128 × FP4 e2m1', 64], ['4 × UE8M0 scale (one per 32)', 4]],
  v4Record: [['448 × FP8 e4m3 NoPE', 448], ['64 × BF16 RoPE', 128], ['7 UE8M0 scales + pad', 8]],
  idxFp8: [['128 × FP8 e4m3', 128], ['FP32 scale', 4]],
};

/** Global KV (main + index K) per cached token over the whole model. Design must be 890 B (tech report). */
export function globalKV(fmt = 'design') {
  const r = REC[fmt];
  let main = 0, idx = 0;
  for (const L of LAYERS) if (L.mode === 'full') { main += r.main / L.ratio; idx += r.idx / L.ratio; }
  return { main, idx, total: main + idx, swaPerSeq: 40 * V41.window * r.swa };
}

/**
 * Bytes and FLOPs one decode query token moves, per layer and in total.
 * opts: { N, fmt: 'design'|'shipped', sparseReindex (bool; default design=true, shipped=false), nextN, fusedTopk }
 */
export function decodeToken({ N, fmt = 'design', sparseReindex, fusedTopk = false } = {}) {
  const r = typeof fmt === 'string' ? REC[fmt] : fmt;
  const sparse = sparseReindex ?? fmt === 'design';
  const pool = V41.candBlocks * V41.candBlockSize;               // 16,384 candidate positions
  const rows = [];
  for (const L of LAYERS) {
    const pos = L.ratio ? Math.floor(N / L.ratio) : 0;           // compressed positions visible
    const swaRows = Math.min(V41.window, N);
    const gathered = L.ratio ? Math.min(V41.topk, pos) : 0;
    let scanned = 0;
    if (L.mode === 'full') scanned = pos;
    if (L.mode === 'reindex') scanned = sparse ? Math.min(pool, pos) : pos;
    const idxBytes = scanned * r.idx;
    const logitBytes = fusedTopk ? 0 : scanned * (sparse && L.mode === 'reindex' ? 2 : r.logit) * 2;
    const attnBytes = swaRows * r.swa + gathered * r.main;
    const idxFlops = scanned * V41.idxHeads * V41.idxDim * 2;
    const attnFlops = (swaRows + gathered) * V41.heads * (V41.headDim + V41.headDim) * 2;
    rows.push({ ...L, scanned, gathered, swaRows, idxBytes, logitBytes, attnBytes, idxFlops, attnFlops, bytes: idxBytes + logitBytes + attnBytes });
  }
  const sum = (k) => rows.reduce((a, x) => a + x[k], 0);
  const bytes = sum('bytes');
  return {
    rows, bytes, idxBytes: sum('idxBytes'), logitBytes: sum('logitBytes'), attnBytes: sum('attnBytes'),
    idxFlops: sum('idxFlops'), attnFlops: sum('attnFlops'), floor: bytes / (HW.dramGBps * 1e9),
    scanPerCachedToken: rows.reduce((a, x) => a + (x.mode === 'full' ? r.idx / x.ratio : x.mode === 'reindex' && !sparse ? r.idx : 0), 0),
  };
}

/** Prefill FLOPs with and without CED (one sequence of S tokens). Indexer FP-agnostic count. */
export function prefill({ S, ced = true }) {
  const idxPer = V41.idxHeads * V41.idxDim * 2;            // FLOP per (query, scored position)
  const attnPer = V41.heads * V41.headDim * 2 * 2;        // FLOP per (query, attended position)
  let idx = 0, attn = 0;
  for (const L of LAYERS) {
    const decoderSkipped = ced && L.part === 'decoder';
    const Q = decoderSkipped ? Math.min(S, V41.window) : S;   // CED: decoder runs only the replayed last n_win tokens
    // attention: each query sees min(window, i) raw + min(topk, i/ratio) compressed; approximate with the full-length values
    const att = Q * (Math.min(V41.window, S) + (L.ratio ? Math.min(V41.topk, S / L.ratio) : 0));
    attn += att * attnPer;
    if (L.mode === 'full') idx += (L.part === 'decoder' && ced ? Q * (S / L.ratio) : (S * S) / (2 * L.ratio)) * idxPer;
    if (L.mode === 'reindex') idx += Q * Math.min(V41.candBlocks * V41.candBlockSize, S) * idxPer;
  }
  return { idx, attn, total: idx + attn };
}

/** SM120 decode CTAs, from FlashInfer's layout formulas (dynamic + static shared memory). */
export function smemPlans() {
  // shipped: DSV4 record through fp8_decode (8 math warps + 1 IO, BI 64, 2 buffers)
  const dsv4 = [
    ['Q RoPE (bf16)', 16 * 64 * 2], ['Q NoPE fp8', 16 * 464], ['Q scales', 16 * 7 * 4],
    ['KV NoPE × 2', 2 * 64 * 464], ['KV scales × 2', 2 * 64 * 8], ['KV RoPE × 2', 2 * 64 * 64 * 2],
    ['mbarriers', 32], ['softmax reduce', 2 * 8 * 16 * 4], ['W head scales', 7 * 16 * 4], ['W fp8 × 2', 2 * 16 * 80], ['P (static)', 16 * 64 * 2],
  ];
  // native V4.1 mixed cache: 1 math WG (4 warps) + convert WG + gather WG, BI 32, raw FP4 ring
  const mixed = [
    ['Q fp8 (512 + pad)', 16 * 528], ['Q scales', 16 * 16 * 4], ['KV fp8 × 2 (converted)', 2 * 32 * 528], ['KV scales × 2', 2 * 32 * 16],
    ['mbarriers', 32], ['softmax reduce', 2 * 4 * 16 * 4], ['W head scales', 16 * 16 * 4], ['W fp8 × 2', 2 * 16 * 48],
    ['raw FP4 ring × 2', 2 * 32 * 288], ['ring barriers', 16], ['P (static)', 16 * 1 * 2],
  ];
  const tot = (rows) => rows.reduce((a, x) => a + x[1], 0);
  return {
    dsv4: { rows: dsv4, total: tot(dsv4), threads: 288, warps: 9, regs: null, label: 'shipped: V4 record (DSV4)' },
    mixed: { rows: mixed, total: tot(mixed), threads: 384, warps: 12, regs: 128 * (240 + 112 + 32), label: 'native: V4.1 mixed FP8 + FP4 (DSV4_1)' },
    limit: 101376,
  };
}

export const fmtB = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : b >= 1e3 ? `${(b / 1e3).toFixed(1)} kB` : `${Math.round(b)} B`);

// ---------------------------------------------------------------------------------------------
// Design lab for V4.1 on sm_120: start from what ships (vLLM 371745e) and close the gaps.
// kind: 'integration' = SM120 kernels exist (FlashInfer / DeepGEMM fork) but the serving engine
// does not wire them on sm_120; 'kernel' = new kernel work. Every move is a hypothesis until measured.
// ---------------------------------------------------------------------------------------------
export const MOVES41 = [
  { id: 'native', kind: 'integration', label: 'Native V4.1 KV records', short: '288-B FP4 main, 528-B SWA',
    why: 'FlashInfer SM120 already has the DSV4_1 mixed-cache decode (gather → convert FP4→FP8 → math). vLLM uses the 584-B V4 record on sm_120 instead.' },
  { id: 'mxfp4', kind: 'integration', label: 'MXFP4 index cache', short: '68-B index keys (the trained format)',
    why: 'V4.1 was QAT-trained with FP4 index Q/K. vLLM\'s FP8 default stores 132 B; MXFP4 is gated to SM10x although the DeepGEMM fork has sm120_fp4_paged_mqa_logits.' },
  { id: 'sparse', kind: 'integration', label: 'Candidate-only Reindex', short: 'score 16,384 candidates, not N',
    why: 'Reindex layers should score only the 2,048 × 8 candidate pool. On sm_120 vLLM scores every position and masks; the fork\'s sm120_fp8_fp4_sparse_mqa_logits is gated to SM100.' },
  { id: 'fuse', kind: 'kernel', label: 'Fuse top-k into the scan', short: 'no logits round trip',
    why: 'Select while scoring: no N-long logits row written and read back per index layer.' },
  { id: 'mg64', kind: 'kernel', label: '64 heads per attention CTA', short: 'one gather per token',
    why: 'All 64 heads read each gathered row from shared memory once, instead of 4 CTAs × 16 heads each pulling it from L2.' },
];
export function lab41({ N, B = 1, moves = {} }) {
  const r = { ...REC.shipped };
  if (moves.native) { r.main = REC.design.main; r.swa = REC.design.swa; }
  if (moves.mxfp4) r.idx = REC.design.idx;
  const t = decodeToken({ N, fmt: r, sparseReindex: !!moves.sparse, fusedTopk: !!moves.fuse });
  const per = (k) => t[k] * B;
  const stages = [
    { id: 'idx', label: 'index scans', bytes: per('idxBytes') },
    { id: 'logits', label: 'logits round trip', bytes: per('logitBytes') },
    { id: 'attn', label: 'attention gathers', bytes: per('attnBytes') },
  ].map((s) => ({ ...s, t: s.bytes / (HW.dramGBps * 1e9) }));
  const total = stages.reduce((a, s) => a + s.t, 0);
  const hb = moves.mg64 ? 1 : V41.heads / 16;
  const l2 = t.rows.reduce((a, x) => a + x.gathered * r.main + x.swaRows * r.swa, 0) * hb * B;
  return { stages, total, l2, hb, kv: (() => { let m = 0, i = 0; for (const L of LAYERS) if (L.mode === 'full') { m += r.main / L.ratio; i += r.idx / L.ratio; } return m + i; })() };
}
