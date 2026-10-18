const k = (id) => ({ id, key: id });
// instanced fragments: pick representative cells (lane 0's first element of each)
const A0 = { id: 'frag-a', instances: [0] }, B0 = { id: 'frag-b', instances: [0] }, C0 = { id: 'frag-c', instances: [0] };
export const MMA_STEPS = [
  {
    title: 'One instruction, 32 threads',
    text: 'mma.sync.aligned.m16n8k32 multiplies a 16×32 FP8 tile by a 32×8 tile into 16×8 FP32. No thread holds a whole operand: each of the 32 lanes holds 16 bytes of A, 8 of B and 4 floats of C. Colour = owning lane. The instruction is warp-synchronous: all 32 lanes must execute it together.',
    sources: ['ptx'],
    display: { sim: false }, dir: [-0.6, 0.55, 0.6], zoom: 1, frame: 'all',
    tags: [{ sel: A0, label: 'A 16×32' }, { sel: B0, label: 'B 32×8' }, { sel: C0, label: 'C 16×8' }],
    flows: [{ from: A0, to: C0, bus: 'onchip', label: 'row 0 of A → row 0 of C' }, { from: B0, to: C0, bus: 'onchip', label: 'column 0 of B → column 0 of C' }],
  },
  {
    title: 'Heads are rows, candidates are columns',
    text: 'In FlashInfer\'s V4.1 attention kernels the 16 rows are 16 query heads and the 8 columns are 8 gathered KV rows; K runs along the 512 latent dims — 16 instructions per row tile, RoPE dims included (V4.1 quantises them too). That M = 16 is why a CTA owns 16 heads, and why V4.1\'s 64 heads need 4 CTAs per token.',
    sources: ['fi', 'ptx'],
    display: { sim: false }, dir: [0.1, 0.9, 0.4], zoom: 0.9,
    flows: [],
  },
  {
    title: 'Follow one lane',
    text: 'The white outlines are everything lane 5 holds (Free mode → Simulation lets you pick any lane). Lane L holds rows g = L>>2 and g+8 of A and C, and column g of B. A C row lives in the 4 lanes of one quad, so a row max or sum over 8 candidates is two shfl.xor steps — exactly what the kernel\'s softmax does.',
    sources: ['ptx', 'fi'],
    display: { sim: true }, dir: [-0.6, 0.55, 0.6], zoom: 1, frame: 'all',
    flows: [],
  },
  {
    title: 'Scales for free',
    text: 'The block-scaled form (.kind::mxf8f6f4.block_scale.scale_vec::1X) multiplies each A row and B column by 2^(e−127) from an 8-bit exponent — one scale per 32 values of K, exactly one instruction\'s K. V4.1\'s FP8 records store precisely that: one UE8M0 per 32 values. Its FP4 main-KV records store an E4M3 scale per 16 instead, which this instruction cannot take — hence the convert stage.',
    sources: ['ptx', 'fi'],
    display: { sim: false }, dir: [-0.5, 0.7, 0.3], zoom: 0.8,
    tags: [{ sel: k('scale-a'), label: 'SF_A ×16' }, { sel: k('scale-b'), label: 'SF_B ×8' }],
    flows: [{ from: k('scale-a'), to: A0, bus: 'onchip' }, { from: k('scale-b'), to: B0, bus: 'onchip' }],
  },
];
