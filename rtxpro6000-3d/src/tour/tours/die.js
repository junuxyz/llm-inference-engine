const k = (id) => ({ id, key: id });
export const DIE_STEPS = [
  {
    title: '188 SMs, not 192',
    text: 'GB202 has 12 GPCs × 8 TPCs × 2 SMs = 192; RTX PRO 6000 enables 94 TPCs = 188 SMs. Which two TPCs are off is not published (the dark tiles are illustrative). Every grid-size decision — splits, persistent grids, waves — should use the runtime SM count, and 188 is not a power of two.',
    sources: ['wp'],
    display: { sim: false }, dir: [-0.5, 0.8, 0.5], zoom: 1, frame: 'all',
    tags: [{ sel: { id: 'sm-off', instances: [0, 2] }, label: 'fused-off TPCs (illustrative)' }],
    flows: [],
  },
  {
    title: 'Everything meets in L2',
    text: 'All SM traffic goes through the 128 MiB L2 before reaching sixteen 32-bit GDDR7 controllers (112 GB/s each, 1,792 GB/s total). For DSA decode, L2 is where the 8 head-block CTAs of one token can share their gathered rows — a B × 1.34 MB working set.',
    sources: ['wp', 'ds'],
    display: { sim: false }, dir: [0.1, 0.9, 0.4], zoom: 0.8,
    flows: [{ from: k('l2'), to: { id: 'mc' }, bus: 'memory', label: '16 × 32-bit' }],
  },
  {
    title: 'A grid lands on the SMs',
    text: 'The bars show a V4.1 attention grid (tokens × 4 head blocks × splits of the 640 candidates) filling the SMs in launch order — B = 32; colour = split. Without device calibration FlashInfer\'s fallback picks 3 + 3 + 3 + 1 chunk splits: the run takes 9 chunk-times instead of 7 with single-chunk splits. Calibrate on your card. (Free mode → Simulation to change B.)',
    sources: ['fi'],
    display: { sim: true }, dir: [-0.5, 0.8, 0.5], zoom: 1, frame: 'all',
    flows: [],
  },
];
