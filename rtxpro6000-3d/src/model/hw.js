// RTX PRO 6000 Blackwell (Workstation Edition) — the numbers every lesson and calculator uses.
// Pure data + derivations, no three.js, so `node scripts/verify-model.mjs` can check them.
//
// Provenance: S = sourced (exact figure from the cited document), D = derived from sourced figures
// (formula given), Q = must be queried on the actual device (sources disagree or are silent).

export const HW = {
  name: 'RTX PRO 6000 Blackwell Workstation Edition',
  chip: 'GB202',
  cc: '12.0 (sm_120)',
  // ---- S: PRO architecture whitepaper (Appendix A, Table 4) + Workstation datasheet (Jun26) ----
  sms: 188,                 // S: enabled SMs (full GB202 has 192)
  tpcs: 94,                 // S
  gpcs: 12,                 // S
  boostGHz: 2.617,          // S: GPU Boost clock, Workstation Edition
  cudaCores: 24064,         // S
  tensorCores: 752,         // S: 4 per SM, 5th generation
  l2MiB: 128,               // S: 131,072 KB in Table 4
  dramGB: 96,               // S: GDDR7 with ECC
  busBits: 512,             // S: sixteen 32-bit memory controllers
  pinGbps: 28,              // S: GDDR7 data rate
  dramGBps: 1792,           // S: peak memory bandwidth (decimal GB/s)
  pcie: 'PCIe 5.0 x16',     // S
  boardW: 600,              // S: total board power
  // dense / sparse Tensor peaks at boost clock, FP32 accumulate (TFLOPS) — S
  tc: { bf16: 503.8, fp8: 1007.6, fp4: 2015.2, tf32: 251.9 },
  tcSparse: { bf16: 1007.6, fp8: 2015.2, fp4: 4030.4 },
  fp32: 126.0,              // S: non-tensor FP32 TFLOPS (shares lanes with INT32)
  // ---- per-SM resources: whitepaper + Blackwell tuning guide (CC 12.0 clauses) ----
  perSM: {
    fp32Lanes: 128,         // S: unified FP32/INT32 (only one type per lane per clock)
    tensorCores: 4,         // S: one per SM sub-partition
    regFileKiB: 256,        // S: 65,536 x 32-bit registers
    regs: 65536,            // S
    l1SmemKiB: 128,         // S: combined L1 / shared storage (whitepaper); tuning guide also says 128 KB
    maxSmemPerBlockKiB: 99, // S: tuning guide "99 KB"; CUTLASS CuTe DSL uses (100-1)*1024 bytes for sm_120
    maxWarps: 48,           // S: 1,536 threads
    maxBlocks: 32,          // S
    maxRegsPerThread: 255,  // S
    fp64Units: 2,           // S: FP64 at 1/64 of FP32 rate
  },
};

// ---- D: derived figures (each formula checked in scripts/verify-model.mjs) ----
const clk = HW.boostGHz * 1e9;
export const DERIVED = {
  // 2 FLOP per FMA lane per clock: 24064 x 2 x 2.617e9 = 125.95e12 (whitepaper rounds to 126.0)
  fp32TF: (HW.cudaCores * 2 * clk) / 1e12,
  // dense FLOP per clock per SM by dtype: TFLOPS / (SMs x clk)
  flopPerClkSM: Object.fromEntries(Object.entries(HW.tc).map(([k, v]) => [k, Math.round((v * 1e12) / (HW.sms * clk))])),
  // per tensor core (one per SMSP): quarter of the SM figure
  flopPerClkTC: Object.fromEntries(Object.entries(HW.tc).map(([k, v]) => [k, Math.round((v * 1e12) / (HW.tensorCores * clk))])),
  // DRAM bandwidth: 512 pins x 28 Gb/s / 8 = 1792 GB/s (matches the datasheet exactly)
  dramFromPins: (HW.busBits * HW.pinGbps) / 8,
  // fair share of DRAM bandwidth per SM if all SMs stream concurrently
  dramPerSM_GBps: HW.dramGBps / HW.sms,
  dramBytesPerClk: (HW.dramGBps * 1e9) / clk,                 // whole chip
  dramBytesPerClkPerSM: (HW.dramGBps * 1e9) / clk / HW.sms,   // ~3.6 B/clk/SM
  // roofline ridge points (FLOP per DRAM byte) = peak / bandwidth
  ridge: Object.fromEntries(Object.entries(HW.tc).map(([k, v]) => [k, (v * 1e12) / (HW.dramGBps * 1e9)])),
  // cycles one SMSP needs per warp-level MMA at peak rate (FLOPs per instruction / FLOP per clk per TC)
  mmaCycles: {
    'bf16 m16n8k16': (2 * 16 * 8 * 16) / ((HW.tc.bf16 * 1e12) / (HW.tensorCores * clk)),
    'fp8 m16n8k32': (2 * 16 * 8 * 32) / ((HW.tc.fp8 * 1e12) / (HW.tensorCores * clk)),
    'fp4 m16n8k64': (2 * 16 * 8 * 64) / ((HW.tc.fp4 * 1e12) / (HW.tensorCores * clk)),
  },
  smemPerBlockBytes: (100 - 1) * 1024, // CUTLASS SMEM_CAPACITY_MAP['sm_120']
};

/** Instruction contract for SM120 vs the data-center Blackwell parts. (S: PTX ISA 9.4 target notes) */
export const ISA = [
  { feature: 'mma.sync (warp MMA) BF16/FP16 m16n8k16', sm120: 'yes', sm100: 'yes', sm90: 'yes', note: 'HMMA.16816; the SM120 tensor-core workhorse' },
  { feature: 'mma.sync FP8 e4m3/e5m2 m16n8k32', sm120: 'yes (sm_120)', sm100: 'yes', sm90: 'yes (sm_89+)', note: 'QMMA.16832 in SASS' },
  { feature: 'mma.sync .kind::mxf8f6f4 .block_scale (UE8M0, scale per 32)', sm120: 'sm_120a / sm_120f', sm100: '—', sm90: '—', note: 'QMMA.SF.16832; scale applied inside the MMA' },
  { feature: 'mma.sync .kind::mxf4nvf4 .block_scale m16n8k64', sm120: 'sm_120a only', sm100: '—', sm90: '—', note: 'OMMA.SF.16864; NVFP4 (UE4M3/16) or MXFP4 (UE8M0/32)' },
  { feature: 'wgmma.mma_async (warpgroup MMA)', sm120: 'no', sm100: 'no', sm90: 'sm_90a only', note: 'Hopper-only — not a Blackwell feature' },
  { feature: 'tcgen05.mma + Tensor Memory (TMEM)', sm120: 'no', sm100: 'sm_100a/f', sm90: 'no', note: 'why FlashMLA / DeepGEMM SM100 kernels do not port' },
  { feature: 'cp.async.bulk.tensor (TMA)', sm120: 'yes', sm100: 'yes', sm90: 'yes', note: 'requires sm_90+; sub-byte types restricted on sm_120a cluster dst' },
  { feature: 'TMA .multicast::cluster', sm120: 'not advised', sm100: 'yes', sm90: 'sm_90a', note: 'CUTLASS: "no multicast" → SM120 GEMMs fix cluster 1×1×1' },
  { feature: 'cp.async.bulk (non-tensor, any byte count %16)', sm120: 'yes', sm100: 'yes', sm90: 'yes', note: 'what FlashInfer uses to gather 656-B KV rows' },
  { feature: 'mbarrier expect_tx / complete_tx', sm120: 'yes', sm100: 'yes', sm90: 'yes', note: 'producer/consumer pipelines' },
  { feature: 'setmaxnreg (warpgroup register rebalance)', sm120: 'sm_120a / sm_120f', sm100: 'yes', sm90: 'sm_90a', note: '24–256 regs, multiple of 8, whole warpgroup' },
  { feature: 'ldmatrix / stmatrix incl. 8-bit and b4x16_p64 forms', sm120: 'yes', sm100: 'yes', sm90: 'partial', note: 'feeds mma.sync fragments from SMEM' },
  { feature: 'Thread-block clusters / DSMEM', sm120: 'query device', sm100: 'yes (16 non-portable)', sm90: 'yes', note: 'portable size 8 in the guide; vLLM gates its cluster top-k off on SM120' },
];
