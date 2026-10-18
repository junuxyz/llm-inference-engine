// V4.1 layer-stack tour. Numbers: src/model/v41.js (verified against the tech report's 890 B/token).
const L = (n) => ({ id: 'layer', key: `layer-${n}` });
const K = (id, n) => ({ id, key: `${id}-${n}` });
const OFF = { shipped: false, sim: false };
export const STACK_STEPS = [
  {
    title: 'Forty layers, four caches',
    text: 'DeepSeek-V4.1-Flash has 40 layers: a 20-layer causal encoder below and a 20-layer decoder above. Every layer keeps its own 128-token sliding window. But only four layers — 2, 8, 14 and 20 — build the long-range compressed KV cache; the other 34 borrow one of those four. That is how the whole model stores just 890 bytes per cached token.',
    sources: ['v41tr', 'v41cfg'],
    display: OFF, dir: [-0.6, 0.45, 0.65], zoom: 1.05, frame: 'all',
    tags: [L(2), L(8), L(14), L(20)].map((s, i) => ({ sel: s, label: ['Full · L2', 'Full · L8', 'Full · L14', 'Full · L20'][i] })),
    flows: [],
  },
  {
    title: 'Full, Reindex, Reuse',
    text: 'CSA2 gives each layer one of three modes. Full layers compute their own compressed KV, project index keys from it and run the indexer. Reindex layers reuse those caches but pick their own top-512. Reuse layers do no indexing at all: they attend to the same 512 entries their source picked. In the encoder each group is 1 Full + 5 Reuse; in the decoder 1 Full or Reindex + 3 Reuse.',
    sources: ['v41tr', 'v41ref'],
    display: OFF, dir: [-0.7, 0.35, 0.6], zoom: 0.8,
    tags: [{ sel: L(20), label: 'Full' }, { sel: L(24), label: 'Reindex' }, { sel: L(25), label: 'Reuse' }],
    flows: [{ from: K('cache', 20), to: L(21), bus: 'memory', label: 'shared main KV' }, { from: K('cache', 20), to: L(25), bus: 'memory' }, { from: K('idxk', 20), to: L(24), bus: 'select', label: 'shared index keys' }],
  },
  {
    title: 'Compression, then FP4',
    text: 'Encoder caches pool 2 tokens into one 512-d entry with a learned softmax gate; the decoder cache keeps every token. Each entry is stored in FP4 — 512 E2M1 values plus one E4M3 scale per 16 — 288 bytes. Index keys are 128-d MXFP4: 68 bytes. Add them up over the four caches: 720 + 170 = 890 bytes per token, exactly the report\'s figure.',
    sources: ['v41tr', 'v41ref', 'fmla'],
    display: OFF, dir: [0.6, 0.35, 0.7], zoom: 0.85,
    tags: [{ sel: K('cache', 2), label: '144 B/token (m=2)' }, { sel: K('cache', 20), label: '288 B/token (m=1)' }, { sel: K('idxk', 20), label: '68 B/token' }],
    flows: [],
  },
  {
    title: 'The candidate pool',
    text: 'Layer 20 scores every cached token. Besides its own top-512 it keeps the 2,048 blocks of 8 with the best block-max score: a 16,384-position pool. Layers 24, 28, 32 and 36 search only that pool, so their cost no longer grows with the context. This is the hierarchical sparse indexer.',
    sources: ['v41tr', 'v41ref'],
    display: OFF, dir: [-0.4, 0.5, 0.75], zoom: 0.8,
    tags: [{ sel: { id: 'pool' }, label: '2,048 × 8 candidates' }],
    flows: [24, 28, 32, 36].map((n) => ({ from: { id: 'pool' }, to: L(n), bus: 'select' })),
  },
  {
    title: 'Encoder feeds decoder',
    text: 'The decoder\'s one KV source, layer 20, builds its cache from the final encoder hidden state. So a long prompt only has to run through the encoder; the decoder needs just its last 128 tokens replayed to rebuild its sliding windows. The report calls this CED with SWA bounded replay: prefill compute nearly halves.',
    sources: ['v41tr'],
    display: OFF, dir: [0.7, 0.2, 0.7], zoom: 0.7,
    tags: [{ sel: { id: 'ced' }, label: 'encoder → decoder KV' }],
    flows: [{ from: L(19), to: L(20), bus: 'memory', label: 'H(L/2)' }],
  },
  {
    title: 'What sm_120 serves today',
    text: 'Now the switch is on. As of vLLM 371745e, this card stores the compressed caches as 584-byte FP8 V4 records (not 288-byte FP4), index keys as 132-byte FP8 (not 68-byte MXFP4), and the four Reindex layers score every position instead of the pool. Per cached token that is 1,790 bytes instead of 890; at 1M context a decode token moves ~4.6× more bytes than designed.',
    sources: ['vllm41', 'vllmcfg', 'v41tr'],
    display: { shipped: true, sim: false }, dir: [0.6, 0.35, 0.7], zoom: 0.9, frame: 'all',
    tags: [{ sel: K('cache', 20), label: '584 B (was 288)' }, { sel: K('idxk', 20), label: '132 B (was 68)' }],
    flows: [],
  },
  {
    title: 'Watch a token climb',
    text: 'The pulse climbs the stack, lingering on each layer in proportion to the bytes it moves at 1M context. The Full layer at 20 and the Reindex layers dominate; the 30 Reuse layers are cheap. Toggle "As served on sm_120 today" in Free mode to see how the four Reindex layers balloon.',
    sources: ['v41tr', 'vllm41'],
    display: { shipped: false, sim: true }, dir: [-0.6, 0.45, 0.65], zoom: 1.05, frame: 'all',
    flows: [],
  },
];
