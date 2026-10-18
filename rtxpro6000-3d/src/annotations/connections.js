// Connection graph for every view. One bus per mechanism; links whose targets are absent from the
// current view are skipped, so one graph serves card, die, SM, DSA-path and MMA views.
export const BUSES = {
  data: { name: 'Host link (PCIe 5.0)', color: '#38d5ff' },
  memory: { name: 'DRAM ↔ L2 ↔ SM traffic', color: '#ffb547' },
  async: { name: 'Async bulk copy (TMA → shared)', color: '#3fb7d6' },
  onchip: { name: 'Shared → registers → Tensor Core', color: '#7ce0c3' },
  select: { name: 'DSA scores / selected indices', color: '#b18cff' },
  dispatch: { name: 'CTA / warp dispatch', color: '#d6d6d6' },
  power: { name: 'Power', color: '#ff5a5a' },
  heat: { name: 'Heat (conduction)', color: '#ff7b39' },
  airflow: { name: 'Airflow', color: '#4aa8ff' },
};
const W = (to, bus, label, group = label) => ({ to, scope: 'any', pick: 'wired', bus, label, group });
const NEAR = (to, bus, label, group = label) => ({ to, scope: 'unit', pick: 'nearest', bus, label, group });
const ALL = (to, bus, label, group = label) => ({ to, scope: 'any', pick: 'all', bus, label, group });

export const CONNECTIONS = {
  // ---------------- card ----------------
  gpu: { role: 'GB202 (sm_120): runs every DSA kernel; all its data arrives over GDDR7 or PCIe.', links: [W('gddr7', 'memory', 'GDDR7: 16 × 32-bit channels, 1,792 GB/s', 'GDDR7 ×32'), W('pcie', 'data', 'PCIe 5.0 x16 to the host'), W('io', 'data', 'Display outputs'), W('vrm', 'power', 'Core + memory rails'), W('vapor', 'heat', 'Heat into the vapor chamber')] },
  die: { role: 'The silicon: 188 enabled SMs, 128 MiB L2, 16 memory controllers.', links: [ALL('sm', 'dispatch', 'Hosts 188 SMs', 'SMs'), ALL('l2', 'memory', 'Shared L2', 'L2')] },
  gddr7: { role: 'One GDDR7 device; 32 of them hold the 96 GB (weights, MLA cache, indexer cache).', links: [W('gpu', 'memory', 'Its 32-bit channel to the GPU'), W('gddr7', 'memory', 'Clamshell partner on the same channel', 'Partner')] },
  vrm: { role: 'Turns 12 V into the GPU core and memory rails.', links: [W('gpu', 'power', 'Core + memory rails'), W('power', 'power', '12 V input')] },
  power: { role: 'The CEM5 16-pin input: up to 600 W.', links: [W('vrm', 'power', 'Feeds the regulators')] },
  pwm: { role: 'Sequences the regulator phases.', links: [W('vrm', 'power', 'Drives the power stages')] },
  flash: { role: 'Holds firmware.', links: [W('gpu', 'data', 'Boot image')] },
  pcie: { role: 'PCIe 5.0 x16: the card\'s only link to the CPU and other GPUs.', links: [W('flex', 'data', 'Lanes over the flex cable'), W('gpu', 'data', 'To the GPU\'s host interface')] },
  flex: { role: 'Flex cable joining the split boards.', links: [W('gpu', 'data', 'Main board'), W('pcie', 'data', 'Edge-finger board'), W('io', 'data', 'I/O board')] },
  io: { role: '4 × DisplayPort 2.1b.', links: [W('gpu', 'data', 'Display engine'), W('flex', 'data', 'Over the flex cable')] },
  bracket: { role: 'Mounts the card; carries the display ports.', links: [W('io', 'data', 'Display connectors')] },
  vapor: { role: 'Spreads heat from the die and memory.', links: [W('gpu', 'heat', 'From the die'), W('heatpipe', 'heat', 'Into the heat pipes')] },
  heatpipe: { role: 'Moves heat to the flow-through fin stacks.', links: [W('vapor', 'heat', 'From the vapor chamber'), W('fins', 'heat', 'Into the fins')] },
  fins: { role: 'Hand heat to the air passing straight through the card.', links: [W('heatpipe', 'heat', 'From the heat pipes'), W('fan', 'airflow', 'Air driven by the fans', 'Fans')] },
  fan: { role: 'Pushes air through a fin stack and out of the far side.', links: [W('fins', 'airflow', 'Air through the fins')] },
  shroud: { role: 'Housing; open over the flow-through zones.', links: [] },
  pcb: { role: 'Main board.', links: [] }, 'pcb-pcie': { alias: 'pcb' }, 'pcb-io': { alias: 'pcb' },
  'power-stage': { role: 'Switches one regulator phase.', links: [NEAR('vrm', 'power', 'Part of a regulator')] },
  mlcc: { role: 'Decoupling capacitor.', links: [] },
  'polymer-cap': { role: 'Bulk capacitor.', links: [NEAR('vrm', 'power', 'Regulator filter')] },
  resistor: { role: 'Passive.', links: [] }, drmos: { alias: 'power-stage' }, 'inductor-s': { role: 'Small inductor.', links: [] },

  // ---------------- die ----------------
  sm: { role: 'An SM: where every DSA CTA runs. 188 of them.', links: [W('l2', 'memory', 'Loads/stores and bulk copies via L2'), ALL('frontend', 'dispatch', 'Receives CTAs from the GigaThread engine', 'Front end')] },
  'sm-off': { role: 'A fused-off SM (not schedulable).', links: [] },
  gpc: { role: '12 GPCs × 16 SMs (192 slots, 188 enabled).', links: [ALL('sm', 'dispatch', 'Contains 16 SM slots', 'SMs')] },
  l2: { role: '128 MiB shared L2: the meeting point of all SM traffic and GDDR7.', links: [ALL('mc', 'memory', 'Misses and write-backs go to 16 controllers', 'Controllers'), ALL('sm', 'memory', 'Serves all SMs', 'SMs')] },
  mc: { role: 'A 32-bit GDDR7 controller (112 GB/s).', links: [W('l2', 'memory', 'L2 slices')] },
  'pcie-phy': { role: 'PCIe 5.0 x16 host interface on the die.', links: [W('frontend', 'dispatch', 'Launches and graph replays'), W('l2', 'memory', 'DMA into device memory')] },
  frontend: { role: 'GigaThread engine: assigns CTAs to SMs with room.', links: [ALL('sm', 'dispatch', 'Dispatches CTAs to SMs', 'SMs'), W('pcie-phy', 'dispatch', 'Commands from the host')] },

  // ---------------- SM ----------------
  'sm-base': { role: 'One SM (schematic).', links: [] },
  sched: { role: 'Warp scheduler: one instruction per clock from one eligible warp.', links: [W('rf', 'onchip', 'Operands from registers'), W('tc', 'onchip', 'Issues mma.sync'), W('lanes', 'onchip', 'Issues FP32/INT32 work')] },
  'warp-slot': { role: 'A resident warp slot (12 per SMSP).', links: [] },
  rf: { role: '64 KB register file per SMSP: MMA fragments + accumulators.', links: [W('tc', 'onchip', 'A/B fragments in, C/D out'), W('lanes', 'onchip', 'Scalar operands'), W('ldst', 'onchip', 'ldmatrix / LDS results land here')] },
  lanes: { role: '32 FP32/INT32 lanes per SMSP.', links: [W('rf', 'onchip', 'Registers')] },
  tc: { role: 'Fifth-gen Tensor Core, one per SMSP, fed by mma.sync.', links: [W('rf', 'onchip', 'Fragments from registers'), W('sched', 'dispatch', 'MMA issue')] },
  ldst: { role: 'Load/store path between shared memory and registers.', links: [W('smem', 'onchip', 'Reads/writes shared memory'), W('rf', 'onchip', 'Into registers')] },
  sfu: { role: 'Transcendentals (exp2 for softmax).', links: [] },
  smem: { role: '128 KB L1/shared (≤ 99 KB per CTA).', links: [W('tma', 'async', 'Bulk copies land here'), W('ldst', 'onchip', 'ldmatrix / LDS to registers', 'LD/ST ×4')] },
  'smem-seg': { role: 'One buffer of the DSA decode CTA\'s shared-memory layout.', links: [] },
  tma: { role: 'Async copy engine (TMA / cp.async.bulk).', links: [W('smem', 'async', 'Writes shared memory, completes an mbarrier')] },
  tex: { role: 'Texture units (graphics).', links: [] }, rt: { role: 'RT core (graphics).', links: [] }, icache: { role: 'Instruction cache.', links: [] },

  // ---------------- V4.1 stack ----------------
  layer: { role: 'One of V4.1-Flash\'s 40 attention layers (CSA2 mode in the title).', links: [W('cache', 'memory', 'Attends to 512 entries of this shared main-KV cache'), W('idxk', 'select', 'Scores these index keys'), W('pool', 'select', 'Candidate pool (layer 20 → Reindex layers)'), W('ced', 'memory', 'Built from the final encoder state')] },
  cache: { role: 'A shared compressed main-KV cache, written by one Full layer.', links: [W('layer', 'memory', 'Layers that attend to it', 'Readers')] },
  idxk: { role: 'Index keys projected from a Full layer\'s main KV.', links: [W('layer', 'select', 'Layers that score them', 'Scorers')] },
  pool: { role: 'Layer 20\'s 2,048-block candidate pool for the decoder\'s Reindex layers.', links: [W('layer', 'select', 'Built by L20, searched by L24/28/32/36', 'Layers')] },
  ced: { role: 'CED: decoder KV comes from the encoder output.', links: [W('layer', 'memory', 'Feeds layer 20\'s KV source')] },

  // ---------------- MMA ----------------
  'frag-a': { role: 'A operand fragment (16×32 FP8) spread over 32 lanes.', links: [W('frag-c', 'onchip', 'Feeds all 8 C cells of the same row', 'C row'), W('scale-a', 'onchip', 'Its row is scaled by SF_A')] },
  'frag-b': { role: 'B operand fragment (32×8 FP8) spread over 32 lanes.', links: [W('frag-c', 'onchip', 'Feeds all 16 C cells of the same column', 'C column'), W('scale-b', 'onchip', 'Its column is scaled by SF_B')] },
  'frag-c': { role: 'C/D accumulator (16×8 FP32).', links: [] },
  'scale-a': { role: 'Per-row UE8M0 block scales for A.', links: [] },
  'scale-b': { role: 'Per-column UE8M0 block scales for B.', links: [] },
};
export function lookup(id) { let e = CONNECTIONS[id]; let g = 0; while (e && e.alias && g++ < 4) e = CONNECTIONS[e.alias]; return e || null; }
