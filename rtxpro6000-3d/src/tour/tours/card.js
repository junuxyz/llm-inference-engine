const k = (id) => ({ id, key: id });
export const CARD_STEPS = [
  {
    title: 'The card',
    text: 'RTX PRO 6000 Blackwell Workstation Edition: one GB202 GPU, 96 GB of GDDR7, PCIe 5.0 x16, 600 W, 12" long, dual slot. For DSA serving the card is three numbers: 96 GB of capacity, 1,792 GB/s to that memory, and ~64 GB/s each way to everything else.',
    sources: ['ds', 'wp'],
    display: { cooling: true, floorplan: false }, dir: [0.6, 0.6, 0.7], zoom: 1, frame: 'all',
    tags: [{ sel: k('gpu'), label: 'GB202' }, { sel: k('pcie'), label: 'PCIe 5.0 x16' }, { sel: k('power'), label: '16-pin, 600 W' }],
    flows: [],
  },
  {
    title: '32 memory devices, 16 channels',
    text: '96 GB on a 512-bit bus: with 3 GB GDDR7 devices that is 32 devices, two per 32-bit channel (clamshell, 16 on each side) — derived, not published as a layout. 16 channels × 32 pins × 28 Gb/s ÷ 8 = 1,792 GB/s, exactly the datasheet figure.',
    sources: ['ds', 'wp'],
    display: { cooling: false, floorplan: false }, dir: [0.2, 0.9, 0.4], zoom: 0.8,
    flows: [{ from: k('gpu'), to: { id: 'gddr7', key: ['mem-F0', 'mem-F4', 'mem-F5', 'mem-F9', 'mem-F10', 'mem-F13'] }, bus: 'memory', label: 'representative channels' }],
  },
  {
    title: 'Only PCIe to the outside',
    text: 'There is no NVLink on this card. Weights that do not fit, KV pages spilled to host memory, and every tensor-parallel all-reduce cross PCIe 5.0 x16. That is why this course keeps DSA on one card: the indexer and attention never need to leave it.',
    sources: ['ds', 'tg'],
    display: { cooling: false, floorplan: false }, dir: [-0.3, 0.6, -0.8], zoom: 0.8,
    flows: [{ from: { virtual: [-90, 0, -180], label: 'host CPU' }, to: k('pcie'), bus: 'data' }, { from: k('pcie'), to: k('gpu'), via: [{ id: 'flex', key: 'flex-pcie' }], bus: 'data', label: 'x16' }],
  },
  {
    title: 'Air straight through',
    text: 'Double flow-through cooling: the main board is short, so the two end fin stacks have nothing under them and the fans push air straight through the card. Sustained clocks under a 600 W load decide whether the boost-clock peaks used everywhere in this model are reachable — check nvidia-smi clocks while profiling.',
    sources: ['ds'],
    display: { cooling: true, floorplan: false }, dir: [0.7, 0.5, 0.6], zoom: 1,
    flows: [{ from: k('vapor'), to: k('heatpipe'), bus: 'heat' }, { from: k('heatpipe'), to: k('fins'), bus: 'heat' }, { from: { id: 'fan' }, to: k('fins'), bus: 'airflow' }],
  },
];
