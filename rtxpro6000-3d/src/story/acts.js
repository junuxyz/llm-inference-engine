// The narrative: DeepSeek-V4.1-Flash decode on one RTX PRO 6000 (sm_120), told as a chain of lenses.
// Every number here comes from src/model/{hw,v41,sched,lab}.js (checked by scripts/verify-model.mjs).
// Each `.step` names a STAGE: the 3-D view, camera, toggles and parts it puts in focus.
const L = (n) => ({ id: 'layer', key: `layer-${n}` });
const K = (id, n) => ({ id, key: `${id}-${n}` });

export const STAGES = {
  hero: { view: 'card', dir: [0.7, 0.6, 0.75], zoom: 1.1, chip: '<b>RTX PRO 6000 Blackwell Workstation Edition</b> · GB202 · 96 GB GDDR7 · 600 W' },
  cardDie: { view: 'card', dir: [0.7, 0.6, 0.75], zoom: 1.1, display: { cooling: false }, focus: [{ id: 'die' }], chip: 'The <b>GB202 die</b> sits under the cooler, ringed by 32 GDDR7 packages (16 per side, clamshell).' },
  die: { view: 'die', dir: [0.75, 0.55, 0.8], chip: '<b>GB202 functional diagram</b> · 188 of 192 SMs enabled · 128 MiB L2 · 16 × 32-bit GDDR7 controllers' },
  dieMem: { view: 'die', dir: [0, 1, 0.02], focus: [{ id: 'mc' }, { id: 'l2' }], chip: 'Every byte a kernel reads arrives through these <b>16 memory controllers</b> (1,792 GB/s) and the <b>L2</b>.' },
  stack: { view: 'stack', dir: [-0.6, 0.45, 0.65], chip: '<b>DeepSeek-V4.1-Flash</b> · 40 layers · 20 causal encoder + 20 decoder · four KV source layers' },
  stackFull: { view: 'stack', dir: [0, 0.18, 1], focus: [L(2), L(8), L(14), L(20), K('cache', 2), K('cache', 8), K('cache', 14), K('cache', 20)], chip: '<b>Full</b> layers 2, 8, 14, 20 build the compressed caches; layers 0–1 keep only a window; the other 34 read them.' },
  stackCaches: { view: 'stack', dir: [0.6, 0.35, 0.7], focus: [K('cache', 20), K('idxk', 20)], chip: 'Layer 20\'s caches: <b>main KV</b> (288 B/token, FP4) and <b>index keys</b> (68 B/token, MXFP4).' },
  stackPool: { view: 'stack', dir: [0, 0.18, 1], focus: [{ id: 'pool' }, L(20), L(24), L(28), L(32), L(36)], chip: 'The <b>candidate pool</b>: layer 20\'s 2,048 best blocks of 8, searched by the Reindex layers.' },
  stackCed: { view: 'stack', dir: [-0.6, 0.45, 0.65], focus: [{ id: 'ced' }, L(19), L(20)], chip: '<b>CED</b>: the decoder\'s KV comes from the encoder\'s last hidden state.' },
  stackShipped: { view: 'stack', dir: [-0.6, 0.45, 0.65], display: { shipped: true }, focus: [K('cache', 2), K('cache', 8), K('cache', 14), K('cache', 20), K('idxk', 20)], chip: '<b>As served on sm_120 today</b>: caches swell to 584-B FP8 records, index keys to 132 B.' },
  stackSim: { view: 'stack', dir: [-0.6, 0.45, 0.65], display: { sim: true }, chip: 'One decode token climbing the stack; dwell time ∝ bytes moved at 1M context.' },
  sm: { view: 'sm', dir: [0.75, 0.55, 0.8], chip: '<b>One SM</b> of 188: 4 sub-partitions, 64K registers, 128 KB L1/shared, 4 tensor cores.' },
  smMem: { view: 'sm', dir: [-0.55, 0.5, 0.65], focus: [{ id: 'ldst' }, { id: 'tma' }, { id: 'smem' }], chip: 'Load/store units and <b>TMA</b> keep bytes in flight; shared memory is where they land.' },
  smCarve: { view: 'sm', dir: [0, 1, 0.02], focus: [{ id: 'smem' }, { id: 'smem-seg' }], chip: 'Shared-memory carve of the native <b>DSV4_1 mixed-cache</b> decode kernel (65,872 B).' },
  smCarveShipped: { view: 'sm', dir: [0, 1, 0.02], display: { shipped: true }, focus: [{ id: 'smem' }, { id: 'smem-seg' }], chip: 'Carve of the <b>shipped DSV4 FP8 decode</b> kernel (92,832 B of 101,376).' },
  smSim: { view: 'sm', dir: [0.75, 0.55, 0.8], display: { sim: true }, chip: 'Gather → convert → math, overlapped across ring slots.' },
  smTc: { view: 'sm', dir: [-0.55, 0.5, 0.65], focus: [{ id: 'tc' }, { id: 'rf' }], chip: '<b>Tensor cores</b> read operands from the register file: mma.sync, not wgmma.' },
  mma: { view: 'mma', dir: [0.75, 0.55, 0.8], chip: '<b>mma.sync m16n8k32</b>: 32 lanes each hold a sliver of A, B and C.' },
  mmaFrag: { view: 'mma', dir: [0, 1, 0.02], focus: [{ id: 'frag-a' }, { id: 'frag-b' }], chip: 'Lane <b>g = lane ≫ 2, t = lane & 3</b> decides which 4-byte pieces each thread owns.' },
  dieWaves: { view: 'die', dir: [0, 1, 0.02], display: { sim: true }, chip: 'A decode grid landing on 188 SMs, wave by wave.' },
  finale: { view: 'stack', dir: [-0.6, 0.45, 0.65], chip: 'Explore freely: switch to <b>Explore 3-D</b> above.' },
};

export const LENSES = ['bytes', 'choosing', 'structure', 'hierarchy', 'ced', 'flight', 'reuse', 'roles', 'layout', 'waves', 'topk', 'lab'];

const act = (id, title, inner) => ({ id, html: `<section class="act" id="${id}" data-title="${title}">${inner}</section>` });
const step = (stage, inner) => `<div class="step" data-stage="${stage}">${inner}</div>`;
const fig = (name) => `<div data-fig="${name}" style="min-height:300px"></div>`;
const lens = (n, t) => `<div class="lens"><i>${n}</i>${t}</div>`;
const cw = (k, t) => `<span class="cw ${k}">${t}</span>`;
const IDX = cw('idx', 'indexer'), ATT = cw('att', 'attention'), SEL = cw('sel', 'top-k selection');

export const ACTS = [
  act('intro', 'Overview', `
    ${step('hero', `
      <div class="kicker">A field guide for runtime engineers</div>
      <h1>DeepSeek-V4.1 on one RTX PRO 6000</h1>
      <p class="lede">A trillion-scale sparse model asks one question of every token: <em>which few thousand bytes of the past matter?</em> This is a guide to answering it at the speed of the card.</p>
      <p>DeepSeek-V4.1-Flash remembers a million-token context in <b>890 bytes per token</b>. Served on this card today, the same context costs <b>1,790</b>. At a 1M-token context, one decode token moves</p>
      <div class="hero-stats">
        <div class="att"><b>212 <small>MB</small></b>as V4.1 was designed: 118 µs at 1,792 GB/s</div>
        <div class="idx"><b>969 <small>MB</small></b>as served on sm_120 today (vLLM 371745e): 540 µs</div>
      </div>
      <p>That 4.6× is not a model limit or a hardware limit. It is a set of integration choices you can see, measure and undo. By the end you will know which ones, why each costs what it costs, and how the instructions underneath decide it.</p>
      <p>You need no GPU background. Each section adds one lens and one interactive figure; the 3-D model on the right follows along.</p>
      <div class="scroll-hint">Scroll to begin ↓</div>`)}
  `),

  act('bytes', 'Lens 1 · Bytes, not FLOPs', `
    ${lens(1, 'The card is a byte budget')}
    <h2>Every token is a shopping list of bytes</h2>
    ${step('cardDie', `
      <p>The card has one big chip, GB202, and 96 GB of GDDR7 memory around it. The chip can do about <b>1,008 trillion</b> FP8 multiply-adds per second (dense). The memory can deliver <b>1,792 GB/s</b>. Divide one by the other: the chip can do <b>562 FP8 operations for every byte</b> it reads.</p>
      <p>That ratio is called the <em>ridge point</em>. A kernel that does fewer operations per byte than 562 is waiting on memory, and its runtime is set by how many bytes it moves. Generating one token at a time (decode) does a handful of operations per byte. So for decode, the honest stopwatch is:</p>
      <div class="insight">time ≈ bytes moved ÷ 1,792 GB/s</div>`)}
    ${step('dieMem', `
      <p>Every byte comes through the sixteen memory controllers and the 128 MiB L2 cache. The figure places one V4.1 decode token on the roofline. Toggle between the design and what ships today: the dot moves left along the same slope, because the extra bytes add no useful work.</p>
      ${fig('figRoofline')}
      <p>Notice what the dot does <em>not</em> do: it never approaches the flat compute roof. Faster arithmetic would change nothing here. Fewer bytes would change everything. Keep that sentence; every later lens is a way of spending fewer bytes or hiding the ones you must spend.</p>`)}
  `),

  act('choosing', 'Lens 2 · The cost of choosing', `
    ${lens(2, 'Sparse attention moves the cost into choosing')}
    <h2>Reading 512 rows is cheap. Picking them is not.</h2>
    ${step('stack', `
      <p>Dense attention reads the whole past for every new token: the cost grows with the context length <i>N</i>. Sparse attention reads a fixed number of past rows, here 512 selected plus a 128-token sliding window, so the ${ATT} cost stops growing.</p>
      <p>But to pick those 512 rows, an ${IDX} has to score every cached position. That scan still grows with <i>N</i>; it is just made of much smaller rows. The bill moves from attending to choosing.</p>
      ${fig('figLedger')}
      <p>At 1M context, the design spends <b>183 MB</b> of its 212 MB per token on index scans and only <b>8.3 MB</b> on attention gathers. Long-context V4.1 decode is an indexer problem first. That flips the usual intuition: the kernel everyone optimizes, attention, is the small one.</p>`)}
  `),

  act('structure', 'Lens 3 · The CSA2 stack', `
    ${lens(3, 'Structure: share caches across layers')}
    <h2>Forty layers, four caches</h2>
    ${step('stackFull', `
      <p>V4.1's first answer to the choosing problem is to choose less often. Of 40 layers, only four, <b>2, 8, 14 and 20</b>, are <em>Full</em>: they build a compressed KV cache, project index keys from it, and run the ${IDX}. Layers 0 and 1 keep only their sliding window.</p>
      <p>The rest borrow. <em>Reindex</em> layers (24, 28, 32, 36) reuse a source's caches but score them with their own queries. <em>Reuse</em> layers do no indexing at all: they attend to the 512 rows their source already chose.</p>`)}
    ${step('stackCaches', `
      <p>Each cache is small by construction. Encoder caches (layers 2–19) pool two tokens into one 512-wide entry; the decoder cache (layer 20 onward) keeps one entry per token. Entries are stored in FP4: 512 four-bit values plus one 8-bit scale per 16 values, <b>288 bytes</b>. Index keys are 128-wide MXFP4: <b>68 bytes</b>.</p>
      <p>Add the four caches: 3 × 144 + 288 = 720 bytes of main KV and 3 × 34 + 68 = 170 bytes of index keys. <b>890 bytes per token</b>, exactly the technical report's figure. The figure below shows each layer's share of one decode token's bytes.</p>
      ${fig('figStackLedger')}`)}
  `),

  act('hierarchy', 'Lens 4 · Hierarchical indexing', `
    ${lens(4, 'Search a pool, not the context')}
    <h2>Score the context once, then search a shortlist</h2>
    ${step('stackPool', `
      <p>Layer 20 is the last place the full context is scored. Besides its own top 512, it keeps the <b>2,048 blocks of 8</b> positions whose best score is highest: a 16,384-position candidate pool. Reindex layers 24, 28, 32 and 36 score only that pool.</p>
      <p>So their cost is fixed at 16,384 positions whether the context is 32K or 1M. The bet is that what a later layer wants is mostly inside what layer 20 found promising. Drag the correlation to see when the bet holds.</p>
      ${fig('figHier')}
      <div class="callout-box"><b>A runtime fact worth knowing:</b> on sm_120 today, vLLM's sparse-logit path (<code>indexer_sparse_logits</code>) is off by default and requires MXFP4 index keys on SM100. Reindex layers therefore score the <em>whole</em> context and mask afterwards: 4 × N positions instead of 4 × 16,384.</div>`)}
  `),

  act('ced', 'Lens 5 · Encoder feeds decoder', `
    ${lens(5, 'Prefill half the model')}
    <h2>The decoder never sees the prompt</h2>
    ${step('stackCed', `
      <p>The decoder's single KV source, layer 20, builds its cache from the encoder's last hidden state. So the long prompt only needs to run through the 20 encoder layers; the decoder replays just the final 128 tokens to fill its sliding windows. The report calls this a causal encoder–decoder with bounded SWA replay.</p>
      ${fig('figCED')}
      <p>For a runtime engineer this changes scheduling, not just FLOPs: prefill of a long prompt is mostly encoder work, so chunked prefill and decode batching see a different, lighter decoder than a uniform 40-layer stack would suggest.</p>`)}
  `),

  act('shipped', 'Lens 6 · What ships on sm_120', `
    ${lens(6, 'The deployment, not the model')}
    <h2>Where the 4.6× comes from</h2>
    ${step('stackShipped', `
      <p>Flip on the shipped records and watch the caches swell. On sm_120, vLLM 371745e stores three things differently from the design:</p>
      <p><b>1. Main KV as 584-byte FP8 records</b> (448 FP8 + 64 BF16 RoPE + 8 scale bytes) instead of 288-byte FP4. The FP4 format is gated to SM100.<br>
      <b>2. Index keys as 132-byte FP8</b> instead of 68-byte MXFP4: the FP4 indexer is rejected on sm_120.<br>
      <b>3. Dense Reindex</b>: layers 24–36 scan all <i>N</i> positions instead of the 16,384-position pool.</p>
      <p>Together: <b>1,790 bytes per cached token</b> instead of 890, and <b>858 bytes scanned per cached token per decode step</b> instead of 170. None of it is forced by the hardware. The SM120 instructions that would read FP4 records exist, and so do kernels: FlashInfer has a native DSV4_1 mixed-cache decode for SM120, and the DeepGEMM fork has SM120 FP4 index-logit kernels. They are not wired up.</p>`)}
    ${step('stackSim', `
      <p>The pulse climbing the stack lingers on each layer in proportion to its bytes. Even at the design point, layer 20 and the Reindex layers dominate. The 30 Reuse layers are nearly free: they move only the rows they gather.</p>`)}
  `),

  act('flight', 'Lens 7 · Bytes in flight', `
    ${lens(7, "Bandwidth is Little's law")}
    <h2>You only get the bandwidth you ask for</h2>
    ${step('smMem', `
      <p>1,792 GB/s is not something memory pushes at you. It is what you get when enough requests are outstanding at once. Little's law: bytes in flight = bandwidth × latency. Spread over 188 SMs and assuming ~800 ns of memory latency, each SM must keep about <b>7.6 KB</b> requested and not yet arrived, all the time.</p>
      ${fig('figLittle')}
      <p>One 288-byte FP4 row is nowhere near enough; a single warp's loads are not either. The native mixed-cache kernel keeps a 9 KB ring slot in flight per stage; the shipped FP8 kernel keeps a 36.5 KB chunk. This is why decode kernels are built around asynchronous copies (TMA, <code>cp.async.bulk</code>) into multi-slot rings: the ring is the queue Little's law asks for.</p>
      <p class="callout-box">The latency figure is an assumption; NVIDIA does not publish GB202's loaded DRAM latency. Move the slider: the lesson, that in-flight bytes per SM must be kilobytes, holds across any plausible value.</p>`)}
  `),

  act('reuse', 'Lens 8 · Reuse through L2', `
    ${lens(8, 'One row, read four times')}
    <h2>The same row, fetched by four CTAs</h2>
    ${step('die', `
      <p>V4.1 has 64 query heads. A decode kernel usually splits them over several CTAs (thread blocks), say four blocks of 16. All four need the same 640 rows. DRAM sends each row once, if the second, third and fourth reader find it in L2; the L2→SM crossbar still carries it four times.</p>
      ${fig('figReuse')}
      <p>Two consequences. First, the DRAM floor is set by unique bytes, so head-splitting is cheap there. Second, at large batch the 128 MiB L2 is shared by every sequence's working set; once it stops holding the rows, every head block pays DRAM again. Putting all 64 heads in one CTA trades that risk for register pressure, which is the next lens.</p>`)}
  `),

  act('roles', 'Lens 9 · Three roles in one CTA', `
    ${lens(9, 'Specialize warps, overlap stages')}
    <h2>Gather, convert, multiply, all at once</h2>
    ${step('smCarve', `
      <p>Inside one SM the native DSV4_1 kernel splits its 384 threads into three roles. A <b>gather</b> warp issues asynchronous copies of the 512 selected rows into a two-slot ring. A <b>convert</b> warpgroup turns FP4 records into FP8 with per-32 scales, the format the tensor cores accept. A <b>math</b> warpgroup runs the multiplies and softmax. Each role gets its own register budget (<code>setmaxnreg</code>): 240, 112 and 32 per thread.</p>
      ${fig('figPipeline')}`)}
    ${step('smCarveShipped', `
      <p>The shipped kernel has no convert stage, because its rows are already FP8, but each row is 2× larger, so its ring needs 92,832 bytes of the 101,376 available per CTA. One CTA per SM. The native kernel uses 65,872 bytes: smaller rows, smaller ring, and room for the convert step.</p>`)}
    ${step('smSim', `
      <p>When the three roles overlap, the step time is the slowest stage, not the sum. On a byte-bound kernel the goal is that the gather stage is the slowest, and that it is never idle.</p>`)}
  `),

  act('layout', 'Lens 10 · Layout decides the instruction', `
    ${lens(10, 'Bytes have to land where lanes expect them')}
    <h2>One instruction, 32 threads</h2>
    ${step('smTc', `
      <p>sm_120 is Blackwell, but not the datacenter kind. It has no <code>wgmma</code>, no <code>tcgen05</code> and no tensor memory. Its tensor cores are driven by <code>mma.sync</code>: one warp, 32 threads, each holding a slice of the inputs in its own registers. The datacenter kernels for B200 do not run here; sm_120 kernels are their own lineage.</p>`)}
    ${step('mma', `
      <p>For <code>mma.sync.m16n8k32</code> with FP8 inputs, lane number decides everything: <code>g = lane ≫ 2</code> picks the row, <code>t = lane &amp; 3</code> picks which 4 bytes of K. Hover a thread to see the exact pieces it owns.</p>
      ${fig('figLanes')}`)}
    ${step('mmaFrag', `
      <p>The block-scaled form (<code>kind::mxf8f6f4</code>, <code>scale_vec::1X</code>) multiplies FP8 values with one 8-bit power-of-two scale per 32. V4.1's FP4 records use one E4M3 scale per 16. So the convert stage must re-express each pair of 16-groups under one shared power of two, and that re-rounding is not free:</p>
      ${fig('figScale')}
      <p>Then the rows have to be transposed for the B operand. On <code>sm_120a</code>, <code>ldmatrix .m16n16.trans.b8</code> does it in the load; without it you spend shuffles.</p>
      ${fig('figTranspose')}`)}
  `),

  act('waves', 'Lens 11 · Waves', `
    ${lens(11, '188 is not a power of two')}
    <h2>The last wave decides the step</h2>
    ${step('dieWaves', `
      <p>A decode step launches a grid of CTAs: per sequence, per head block, per chunk of context. 188 SMs take them in waves. If 1,280 CTAs land on 188 SMs, six full waves run and a seventh runs with 152 SMs busy and 36 idle. The step ends when the slowest SM does.</p>
      ${fig('figWaves')}
      <p>FlashInfer chooses how many chunks each CTA processes with a calibrated list-scheduling model where constants exist; its C++ fallback can pick a split that finishes in 9 chunk-times when 7 were possible. On a byte-bound kernel, idle SMs are idle memory requests, so a bad tail costs bandwidth, not just compute.</p>`)}
  `),

  act('topk', 'Lens 12 · Choosing without sorting', `
    ${lens(12, 'Top-k is a histogram, not a sort')}
    <h2>Finding the best 512 of 32,768</h2>
    ${step('stackFull', `
      <p>After scoring, the ${IDX} hands its scores to ${SEL}. Sorting 1M scores would be slow; a radix select needs only a few passes, each a histogram of 8 bits. Bins above the boundary are taken whole; only the boundary bin is refined.</p>
      ${fig('figTopk')}
      <p>Each pass is a full read of the candidates. If logits go to memory between the scan and the select, that round trip is the third stage in the design lab below. Fuse the select into the scan and it disappears.</p>`)}
  `),

  act('lab', 'Lens 13 · Design lab', `
    ${lens(13, 'Put it together')}
    <h2>Claim V4.1 back on sm_120</h2>
    ${step('stack', `
      <p>You now have every lens you need. Start from what ships and toggle moves. Moves with an aqua dot connect SM120 kernels that exist today. Moves with an amber dot are new kernels. Try to reach the design floor, then beat it.</p>
      ${fig('figLab')}
      <p>The order matters for a real project. The three integration moves (native FP4 records, MXFP4 index keys, candidate-only Reindex) recover the 4.6× and need numerics validation, not new kernels. Only after that does a fused scan-plus-select kernel pay off, because before it the scan bytes it saves are not the largest term.</p>`)}
  `),

  act('finale', 'The mental model', `
    <h2>The mental model, in one page</h2>
    ${step('finale', `
      <div class="lenses">
        <div><b>Bytes, not FLOPs</b>Decode time ≈ bytes ÷ 1,792 GB/s.<i>Ask: what is the byte floor?</i></div>
        <div><b>The cost of choosing</b>Sparse attention moves cost into the indexer.<i>Ask: what grows with N?</i></div>
        <div><b>Structure</b>Share caches across layers; score less often.<i>Ask: which layers really index?</i></div>
        <div><b>Hierarchy</b>Score once, search a shortlist.<i>Ask: is the pool actually used?</i></div>
        <div><b>Deployment ≠ model</b>Formats and gates on sm_120 cost 4.6×.<i>Ask: what record is really stored?</i></div>
        <div><b>Bytes in flight</b>Bandwidth = in-flight bytes ÷ latency.<i>Ask: how many kB per SM are outstanding?</i></div>
        <div><b>Reuse</b>DRAM counts unique bytes; L2 counts every reader.<i>Ask: how many CTAs read this row?</i></div>
        <div><b>Roles</b>Gather, convert, math overlap; slowest wins.<i>Ask: which stage is the bottleneck?</i></div>
        <div><b>Layout → instruction</b>Lanes own fixed fragments; formats must match.<i>Ask: does the data land where mma.sync wants it?</i></div>
        <div><b>Waves</b>The last wave sets the step.<i>Ask: how full is the tail?</i></div>
      </div>
      <p>Each is a question you can ask of any kernel, on any GPU, and answer with arithmetic before you run a profiler. The profiler then tells you which answer was wrong.</p>
      <p class="stage-cue">Keep exploring <button data-explore="stack">Layer stack</button> <button data-explore="sm">One SM</button> <button data-explore="mma">mma.sync</button> <button data-explore="card">The card</button></p>
      <p class="assume" style="font:12px/1.5 var(--sans);color:var(--s-muted)">Sources: DeepSeek-V4.1 technical report and HF config (2026-09-10); vLLM 371745e; FlashInfer 5b0f0ca; vllm-project/DeepGEMM a7a9277; NVIDIA RTX Blackwell whitepaper, PTX ISA, CUTLASS. Byte floors are ideal cache traffic only (weights, MoE and launch gaps excluded). Full list under Reference.</p>`)}
  `),
];
