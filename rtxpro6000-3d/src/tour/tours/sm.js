const k = (id) => ({ id, key: id });
export const SM_STEPS = [
  {
    title: 'Four sub-partitions',
    text: 'An SM120 SM is four sub-partitions, each with a warp scheduler (12 warp slots), a 64 KB register file, 32 FP32/INT32 lanes and one fifth-generation Tensor Core. A CTA\'s warps are spread across the four, and each scheduler issues one instruction per clock.',
    sources: ['wp', 'tg'],
    display: { carve: true, shipped: false, sim: false }, dir: [-0.4, 0.8, 0.6], zoom: 1, frame: 'all',
    tags: [{ sel: { id: 'sched' }, label: 'scheduler' }, { sel: { id: 'rf' }, label: 'registers' }, { sel: { id: 'tc' }, label: 'Tensor Core' }],
    flows: [],
  },
  {
    title: 'Tensor Cores eat from registers',
    text: 'SM120 has no TMEM and no wgmma: every MMA is a warp-level mma.sync whose operands and accumulators sit in registers. At peak one Tensor Core finishes an FP8 m16n8k32 every 16 cycles, so each scheduler must keep issuing MMAs, with operands already loaded from shared memory.',
    sources: ['ptx', 'wp'],
    display: { carve: true, shipped: false, sim: false }, dir: [0.2, 0.7, 0.7], zoom: 0.65,
    flows: [0, 1, 2, 3].map((q) => ({ from: { id: 'rf', key: `rf-${q}` }, to: { id: 'tc', key: `tc-${q}` }, bus: 'onchip' })),
  },
  {
    title: 'The native V4.1 decode CTA',
    text: 'FlashInfer\'s DeepSeek-V4.1 mixed-cache kernel, to the byte: 65,872 B of shared memory, 12 warps in three warpgroups — gather (32 registers), convert (112), math (240). Raw FP4 rows land in a two-slot ring (green), get converted to FP8 with UE8M0 scales (blue buffers), and are consumed by block-scaled FP8 MMAs.',
    sources: ['fi41', 'tg'],
    display: { carve: true, shipped: false, sim: false }, dir: [0, 0.75, 0.66], zoom: 0.7,
    tags: [{ sel: { id: 'smem' }, label: '128 KB L1/shared' }],
    flows: [],
  },
  {
    title: 'Why convert at all?',
    text: 'The query is FP8, so a pure FP4×FP4 MMA is off the table, and the mixed FP4×FP8 MMA takes one UE8M0 (power-of-two) scale per 32 values — but the cache stores an E4M3 scale per 16. So a warpgroup re-expresses each 32-value group as FP8 plus one exact UE8M0 scale, and the math runs on the format the tensor core wants.',
    sources: ['fi41', 'ptx', 'v41tr'],
    display: { carve: true, shipped: false, sim: false }, dir: [-0.6, 0.7, 0.4], zoom: 0.7,
    flows: [{ from: k('tma'), to: k('smem'), bus: 'async', label: 'raw rows (bulk copies)' }, ...[0, 1, 2, 3].map((q) => ({ from: k('smem'), to: { id: 'ldst', key: `ldst-${q}` }, bus: 'onchip' }))],
  },
  {
    title: 'What runs today instead',
    text: 'vLLM 371745e runs V4.1 on sm_120 through FlashInfer\'s V4-record kernel: 92,832 B, 9 warps (1 IO + 8 math), 584-byte rows that carry RoPE in BF16. No conversion stage — but 1.74× the bytes per CTA-layer to gather.',
    sources: ['vllm41', 'fidec'],
    display: { carve: true, shipped: true, sim: false }, dir: [0, 0.75, 0.66], zoom: 0.7,
    tags: [{ sel: { id: 'smem' }, label: 'shipped carve' }],
    flows: [],
  },
  {
    title: 'Who waits for whom',
    text: 'Watch the warps. Rows arriving from GDDR7 at a fair per-SM share take far longer than the tensor-core work they feed, so math warps mostly wait: this kernel is a bandwidth kernel. Fewer bytes per row — the native FP4 records — is the lever, not faster math. (Free mode → Simulation shows the timeline and lets you change the source.)',
    sources: ['fi41', 'wp', 'ds'],
    display: { carve: true, shipped: false, sim: true }, dir: [-0.4, 0.8, 0.6], zoom: 1, frame: 'all',
    flows: [],
  },
];
