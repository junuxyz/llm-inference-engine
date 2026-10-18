// Views, toggles and overlays for "DeepSeek-V4.1 on RTX PRO 6000".
import { buildCard, setCardFloorplan } from './assemblies/card.js';
import { buildDie } from './assemblies/die.js';
import { buildSM } from './assemblies/sm.js';
import { buildStack, setShippedRecords } from './assemblies/stack.js';
import { buildMma } from './assemblies/mma.js';
import { createSmSim } from './sim/smSim.js';
import { createLaunchSim } from './sim/launchSim.js';
import { createStackSim } from './sim/stackSim.js';
import { createLaneSim } from './sim/laneSim.js';

const a = (href, t) => `<a href="${href}" target="_blank" rel="noopener">${t}</a>`;
const HF = 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash';
export const APP = {
  title: 'DeepSeek-V4.1 on RTX PRO 6000', // app-title
  loading: 'Compressing 890 bytes per token…',
  unit: 0.1,
  defaultView: 'stack',
  note: {
    summary: 'Published specs, the V4.1 report and pinned kernel source · illustrative geometry',
    html: `<p>A study model of <b>DeepSeek-V4.1-Flash</b> attention (CSA2, CED, hierarchical indexer, FP4 KV) running on one
      <b>RTX PRO 6000 Blackwell</b> (GB202, sm_120). Model facts: the ${a(`${HF}/blob/main/DeepSeek_V41_Tech_Report.pdf`, 'V4.1 tech report')},
      config and reference ${a(`${HF}/blob/main/inference/model.py`, 'model.py')}. Hardware: NVIDIA's PRO whitepaper, datasheet and tuning guide.
      Kernels: vLLM 371745e, FlashInfer 5b0f0ca, vLLM's DeepGEMM fork a7a9277. Times are ideal floors (not measurements);
      geometry is illustrative.</p>`,
  },
};

const STACK_NOTE = { summary: 'Layer plan and record sizes sourced · layout schematic', html: '<p>Modes, compression ratios, the 4 shared caches and the layer-20 candidate pool follow the V4.1 tech report (§4.2.1) and config. Cache slab depth ∝ bytes per cached token (design records; toggle <b>As served on sm_120 today</b> for vLLM 371745e\'s records). Layout and colours are illustrative.</p>' };
const SM_NOTE = { summary: 'Counts sourced · geometry schematic · SMEM carves from FlashInfer', html: '<p>Per-SM resources from the whitepaper and tuning guide. The coloured shared-memory carve is FlashInfer\'s V4.1 decode CTA to the byte (native mixed-cache kernel, or the V4-record kernel vLLM runs on sm_120 today). LD/ST and SFU counts and the warp-to-sub-partition mapping are illustrative.</p>' };
const DIE_NOTE = { summary: 'Functional diagram — counts sourced, placement schematic', html: '<p>12 GPCs × 8 TPCs × 2 SMs, 188 enabled, 128 MiB L2, 16 × 32-bit memory controllers: whitepaper. Positions, sizes, aspect ratio and which TPCs are disabled are illustrative.</p>' };
const MMA_NOTE = { summary: 'Fragment layout from the PTX ISA (exact)', html: '<p>Every cube is one element of an FP8 <code>mma.sync.aligned.m16n8k32</code>; its colour is the lane that holds it, per PTX ISA 9.4 §9.7.16.5.10. Checked numerically in <code>scripts/verify-model.mjs</code>.</p>' };

export const VIEWS = {
  stack: {
    label: 'V4.1 layers', title: 'DeepSeek-V4.1: 40 layers, 4 caches, 890 bytes per token', build: buildStack, unit: 0.1, note: STACK_NOTE,
    cams: { hero: { pos: [-30, 28, 40], target: [2, 11, 0] }, top: { pos: [0, 60, 0.01], target: [0, 10, 0] }, front: { pos: [0, 12, 46], target: [0, 11, 0] }, close: { pos: [-14, 16, 16], target: [4, 12, 0] } },
    near: 0.05, far: 900, floor: -0.6, shadow: 26, toggles: ['shipped', 'sim'],
  },
  sm: {
    label: 'SM', title: 'One SM120 SM running a V4.1 decode CTA', build: buildSM, unit: 0.25, note: SM_NOTE,
    cams: { hero: { pos: [-18, 28, 33], target: [0, 0, 1] }, top: { pos: [0, 42, 0.01], target: [0, 0, 0] }, front: { pos: [0, 12, 38], target: [0, 1, 0] }, close: { pos: [-8, 8, 12], target: [-6, 0, 4] } },
    near: 0.05, far: 600, floor: -0.6, shadow: 16, toggles: ['carve', 'shipped', 'sim'],
  },
  mma: {
    label: 'MMA', title: 'One FP8 mma.sync m16n8k32, lane by lane', build: buildMma, unit: 0.6, note: MMA_NOTE,
    cams: { hero: { pos: [30, 34, 54], target: [1, 9, -5] }, top: { pos: [3, 60, 0.01], target: [3, 0, -3] }, front: { pos: [3, 14, 58], target: [3, 10, -3] }, close: { pos: [-16, 16, 18], target: [0, 8, -2] } },
    near: 0.05, far: 600, floor: -0.5, shadow: 18, toggles: ['sim'],
  },
  die: {
    label: 'GB202 die', title: 'GB202: 188 SMs around 128 MiB of L2', build: buildDie, unit: 1, note: DIE_NOTE,
    cams: { hero: { pos: [-24, 33, 31], target: [0, 0, 0] }, top: { pos: [0, 44, 0.01], target: [0, 0, 0] }, front: { pos: [0, 12, 40], target: [0, 0, 0] }, close: { pos: [-10, 9, 6], target: [-6, 0, -4] } },
    near: 0.05, far: 600, floor: -0.2, shadow: 22, toggles: ['sim'],
  },
  card: {
    label: 'Card', title: 'RTX PRO 6000 Blackwell Workstation Edition', build: buildCard,
    cams: { hero: { pos: [33, 31, 39], target: [0, 1, 0] }, top: { pos: [0, 46, 0.01], target: [0, 0, 0] }, front: { pos: [0, 6, 40], target: [0, 1, 0] }, close: { pos: [4, 9, 11], target: [-1, 0.4, 0.2] } },
    near: 0.05, far: 800, floor: -6, shadow: 22, toggles: ['cooling', 'floorplan'],
  },
};

export const TOGGLES = {
  shipped: {
    label: 'As served on sm_120 today', default: false,
    apply: (root, on, d) => {
      setShippedRecords(root, on);
      root.traverse((o) => { if (o.name === 'smem-carve-native') o.visible = !on && d.carve; if (o.name === 'smem-carve-shipped') o.visible = on && d.carve; });
    },
  },
  cooling: { label: 'Cooler (fans, fins, vapor chamber)', default: true, apply: (root, on) => root.traverse((o) => { if (o.name === 'cooling') o.visible = on; }) },
  floorplan: {
    label: 'Die functional diagram', default: false, apply: (root, on) => setCardFloorplan(root, on),
    onChange: (d) => { if (d.floorplan) d.cooling = false; },
  },
  carve: {
    label: 'Shared-memory carve of the CTA', default: true,
    apply: (root, on, d) => root.traverse((o) => { if (o.name === 'smem-carve-native') o.visible = on && !d.shipped; if (o.name === 'smem-carve-shipped') o.visible = on && !!d.shipped; }),
  },
  sim: { label: 'Simulation', default: false, apply: () => {} },
};

export function createOverlays(ctx) {
  return [createStackSim(ctx), createSmSim(ctx), createLaunchSim(ctx), createLaneSim(ctx)];
}
