// RTX PRO 6000 Blackwell Workstation Edition — the physical card, at real outline scale.
//
// Sourced (datasheet, Jun26): 5.4" H x 12" L dual slot extended height, PCIe 5.0 x16, 4x DisplayPort
// 2.1b, one PCIe CEM5 16-pin power connector, 600 W, double-flow-through cooling, 96 GB GDDR7 on a
// 512-bit interface (sixteen 32-bit controllers).
// Derived: 96 GB / 512-bit with 3 GB (24 Gb) GDDR7 devices -> 32 devices, two per 32-bit channel
//   (clamshell, 16 on each side). The device density is the assumption; it is stated in the callout.
// Illustrative: board split (main board + PCIe board + I/O board joined by flex cables), every
//   position, the VRM population, fin geometry and fan size.
//
// Frame (mm): x along the card (bracket at x = -152.4), z across its height (PCIe edge at z = -68.6),
// y through the thickness (main-board top at y = 0, cooler side up).
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { chipletPackage, dieMaterials } from '../parts/chips.js';
import { fan, inductor, ic } from '../parts/boardParts.js';
import { createPopulator } from './populate.js';
import { materials } from '../parts/materials.js';
import { box, mesh, pipe } from '../lib/geom.js';
import { tagPart, explode, shadowAll } from '../lib/util.js';
import { optimize } from '../lib/optimize.js';
import { markedTop } from '../textures/surfaces.js';
import { GB202_REGIONS } from './die.js';

export const CARD = { L: 304.8, H: 137.16, T: 1.6 };
const SEAT = 0.3;
const ILL = { prov: 'illustrative' };
const SRC = (prov, ...src) => ({ prov, src });

// main board placement on the card, and the GPU on the main board (board-local coordinates)
const MB = { x: -4, z: 2, W: 122, L: 118 };
const GPU = { x: -8, z: 0, sub: 58, die: { w: 24.4, d: 30.8 } };   // 24.4 x 30.8 = 751.5 mm² ≈ 750 mm² (aspect illustrative)
const MEM = { w: 14, d: 12 };

/** Positions of the 16 front-side GDDR7 devices around the GPU (board-local). Back side mirrors them. */
export function memSites() {
  const s = [];
  for (let i = 0; i < 5; i++) s.push([-38 + i * 15, 39]);      // top row
  for (let i = 0; i < 5; i++) s.push([-38 + i * 15, -39]);     // bottom row
  for (const z of [-15, 0, 15]) s.push([-49, z]);              // left column
  for (const z of [-15, 0, 15]) s.push([33, z]);               // right column
  return s;
}

function gddrMaterial() {
  return new THREE.MeshStandardMaterial({ map: markedTop({ w: 256, h: 220, lines: ['GDDR7', '24Gb'], size: 34, ink: 'rgba(175,175,175,0.5)', seed: 3 }), roughness: 0.58, metalness: 0.05 });
}

function mainBoard() {
  const M = materials();
  const root = new THREE.Group();
  root.userData.scopeRoot = true;
  const B = createPopulator({ W: MB.W, L: MB.L, seed: 202 });
  const { F, sets } = B;
  const put = (obj, key, id, label, info, wired, meta = ILL, lift) => {
    obj.userData.key = key; obj.userData.wired = wired;
    tagPart(obj, id, label, info, meta);
    if (lift) explode(obj, ...lift);
    root.add(obj);
    return obj;
  };

  // ---- GB202 package: bare die in a stiffener frame (no lid on this card class; illustrative) ----
  B.keep(GPU.x, GPU.z, GPU.sub + 2, GPU.sub + 2);
  const pkg = chipletPackage({
    key: 'gb202', sub: { w: GPU.sub, d: GPU.sub, t: 1.3 },
    die: { w: GPU.die.w, d: GPU.die.d, id: 'die', label: 'GB202 die', prov: 'sourced', src: ['wp'],
      info: 'GB202: 92.2 billion transistors, ~750 mm², TSMC 4N. On this SKU 188 of 192 SMs are enabled (94 TPCs in 12 GPCs). Open the "GB202 die" view for the functional diagram.' },
    stacks: [], regions: GB202_REGIONS, lid: null,
  });
  pkg.group.position.set(GPU.x, SEAT, GPU.z);
  put(pkg.group, 'gpu', 'gpu', 'GB202 GPU package',
    'The GPU: compute capability 12.0 (sm_120). Bare die on an organic substrate. Every byte a DSA kernel touches crosses the 512-bit GDDR7 interface around it or the PCIe 5.0 x16 link to the host.',
    ['vrm', 'pcie', 'io', 'vapor', 'flex-pcie', 'flex-io', 'flash', ...memSites().flatMap((_, i) => [`mem-F${i}`, `mem-B${i}`])], SRC('sourced', 'wp', 'ds'), [0, 22, 0]);
  F.silk.push({ type: 'corners', x: GPU.x, z: GPU.z, w: GPU.sub + 4, d: GPU.sub + 4, k: 5, lw: 0.35 });
  B.ring(GPU.x, GPU.z, GPU.sub, GPU.sub, 1.7, 1.5, 0);

  // ---- 16 GDDR7 devices on this side (16 more mirrored on the back: clamshell) ----
  const gm = gddrMaterial();
  memSites().forEach(([x, z], i) => {
    B.keep(x, z, MEM.w + 1, MEM.d + 1);
    const m = new THREE.Mesh(box(MEM.w, 1.1, MEM.d), [M.moldBlack, M.moldBlack, gm, M.moldBlack, M.moldBlack, M.moldBlack]);
    m.position.set(x, SEAT, z);
    put(m, `mem-F${i}`, 'gddr7', `GDDR7 device F${i} (front)`,
      `One of 32 GDDR7 devices. Derived: 96 GB on a 512-bit bus with 3 GB (24 Gb) devices means 32 devices, two per 32-bit channel (clamshell). Each channel runs at 28 Gb/s per pin → 32 × 28 / 8 = 112 GB/s; 16 channels = 1,792 GB/s. Its partner on the back (B${i}) shares the channel. Which controller drives which site is illustrative.`,
      ['gpu', `mem-B${i}`], SRC('derived', 'ds', 'wp'), [0, 10, 0]);
    B.ring(x, z, MEM.w, MEM.d, 2.2, 0.9, 0);
  });

  // ---- VRM: GPU-core inductor column on the right, memory rail row along the top edge ----
  const vrm = new THREE.Group();
  for (let i = 0; i < 9; i++) {
    const z = -48 + i * 10.5, x = 52;
    B.keep(x, z, 8.5, 8.5);
    const l = inductor(7.5, 5.5, 7.5, `R${22 + i}`);
    l.position.set(x, 0, z); vrm.add(l);
  }
  for (let i = 0; i < 6; i++) {
    const x = -50 + i * 11, z = 52;
    B.keep(x, z, 8.5, 8.5);
    const l = inductor(7.5, 5.5, 7.5, `R${47 + i}`);
    l.position.set(x, 0, z); vrm.add(l);
  }
  put(vrm, 'vrm', 'vrm', 'Voltage regulators (core + memory rails)',
    'Multiphase buck regulators turning 12 V into the GPU core and GDDR7 rails. The 600 W board power is sourced; phase count and placement are illustrative (unpublished).',
    ['gpu', 'power', 'pwm'], ILL, [0, 12, 0]);
  B.colOfBlocks(44, -48, 36, 6.2, 5.2, 4.2, 1.6, 1);
  B.rowOfBlocks(46, -50, 6, 6.4, 5.2, 4.2, 1.6, 0);

  // ---- power connector (CEM5 16-pin), top-right corner ----
  B.keep(46, 53, 22, 11);
  const pc = new THREE.Group();
  pc.add(mesh(new RoundedBoxGeometry(20, 9, 9, 2, 0.8).translate(0, 4.5, 0), M.lcpBlack, 0, 0, 0));
  for (let i = 0; i < 6; i++) for (let j = 0; j < 2; j++) pc.add(mesh(box(2.6, 0.4, 2.6), M.portDark, -7.5 + i * 3, 9, -1.6 + j * 3.2));
  pc.position.set(46, 0, 53);
  put(pc, 'power', 'power', 'Power connector (PCIe CEM5 16-pin)',
    'Datasheet: one PCIe CEM5 16-pin connector; total board power 600 W (the Max-Q edition is 300 W). Exact position illustrative.',
    ['vrm'], SRC('sourced', 'ds'), [0, 10, 8]);

  // ---- controllers and odds ----
  const ctl = B.addIC(root, ic(5, 0.9, 5, ['PWM']), 30, -50, 5, 5, null);
  if (ctl) { ctl.userData.key = 'pwm'; ctl.userData.wired = ['vrm']; tagPart(ctl, 'pwm', 'Regulator controller', 'Illustrative multiphase PWM controller (part unpublished).', ILL); }
  const fl = B.addIC(root, ic(4, 0.9, 5, ['SPI']), -30, -52, 4, 5, null);
  if (fl) { fl.userData.key = 'flash'; fl.userData.wired = ['gpu']; tagPart(fl, 'flash', 'Firmware flash', 'Illustrative SPI flash holding the VBIOS image.', ILL); }

  B.sprinkle(-MB.W / 2 + 2, MB.W / 2 - 2, -MB.L / 2 + 2, MB.L / 2 - 2, 900);
  B.scatterSilk(-MB.W / 2 + 3, MB.W / 2 - 3, -MB.L / 2 + 3, MB.L / 2 - 3, 40, 20);
  F.silk.push({ type: 'text', x: 10, z: -55, text: 'ILLUSTRATIVE LAYOUT', size: 2.2, weight: 700 });
  const tb = (pts, n = 16) => F.bundles.push({ pts, n, pitch: 0.4, width: 0.13 });
  memSites().forEach(([x, z]) => tb([[GPU.x + Math.sign(x - GPU.x) * 22, GPU.z + Math.sign(z) * Math.min(18, Math.abs(z))], [x, z]], 24));
  tb([[GPU.x, GPU.z - 29], [GPU.x - 20, -56], [-58, -58]], 32);   // PCIe lanes toward the flex
  tb([[GPU.x - 29, GPU.z + 6], [-58, 20]], 20);                     // display toward the I/O flex
  F.pours.push({ x: 50, z: 0, w: 16, d: 100 });
  B.finish(root, { T: CARD.T, ppm: 11, mask: '#141516', maskCopper: '#1c1d1f', viaCount: 2600, id: 'pcb', label: 'Main board',
    info: 'Multilayer main board carrying the GPU, 16 of the 32 GDDR7 devices and the regulators. Layer count and layout unpublished; the compact centre board follows the double-flow-through idea (air passes straight through the card on both sides of it) and is illustrative.' });

  // back-side 16 GDDR7 (clamshell partners)
  memSites().forEach(([x, z], i) => {
    const m = new THREE.Mesh(box(MEM.w, 1.1, MEM.d), [M.moldBlack, M.moldBlack, M.moldBlack, gm, M.moldBlack, M.moldBlack]);
    m.position.set(x, -CARD.T - 1.1 - SEAT, z);
    put(m, `mem-B${i}`, 'gddr7', `GDDR7 device B${i} (back)`,
      `Clamshell partner of F${i}: both sit on the same 32-bit channel, each driving 16 of its bits (x16 mode). Derived from 96 GB / 512-bit with 3 GB devices.`,
      ['gpu', `mem-F${i}`], SRC('derived', 'ds', 'wp'), [0, -10, 0]);
  });
  return { root, pkg };
}

function smallBoard(W, L, seed, { id, label, info, silk }) {
  const root = new THREE.Group();
  const B = createPopulator({ W, L, seed });
  return { root, B, finish: () => { B.sprinkle(-W / 2 + 2, W / 2 - 2, -L / 2 + 2, L / 2 - 2, Math.round(W * L / 30)); if (silk) B.F.silk.push({ type: 'text', x: 0, z: L / 2 - 4, text: silk, size: 1.8, weight: 700 }); B.finish(root, { T: CARD.T, ppm: 10, mask: '#141516', maskCopper: '#1c1d1f', viaCount: Math.round(W * L / 5), id, label, info }); } };
}

export function buildCard() {
  const M = materials();
  const root = new THREE.Group();
  root.userData.scopeRoot = true;
  const add = (o, key, id, label, info, wired, meta = ILL, lift) => {
    o.userData.key = key; o.userData.wired = wired;
    tagPart(o, id, label, info, meta);
    if (lift) explode(o, ...lift);
    root.add(o);
    return o;
  };

  // ---- main board ----
  const { root: mb, pkg } = mainBoard();
  mb.position.set(MB.x, 0, MB.z);
  root.add(mb);

  // ---- PCIe board with x16 edge fingers (bottom edge, near the bracket) ----
  const PB = { x: -86, z: -59, W: 96, L: 20 };
  const pb = smallBoard(PB.W, PB.L, 11, { id: 'pcb-pcie', label: 'PCIe board', info: 'Small board carrying the x16 edge connector; joined to the main board by a flex cable. Split-board layout illustrative.' });
  pb.B.keep(0, -PB.L / 2 + 4, PB.W, 8);
  pb.finish();
  pb.root.position.set(PB.x, 0, PB.z);
  root.add(pb.root);
  const fingers = new THREE.Group();
  // PCIe CEM x16: 82 contacts per side over ~89 mm with the key notch after contact 11
  for (let i = 0; i < 82; i++) fingers.add(mesh(box(0.7, 0.05, 7.5), M.goldPad, -43 + i * 1.0 + (i > 10 ? 1.6 : 0), 0, -PB.L / 2 + 3.9));
  for (let i = 0; i < 82; i++) fingers.add(mesh(box(0.7, 0.05, 7.5), M.goldPad, -43 + i * 1.0 + (i > 10 ? 1.6 : 0), -CARD.T - 0.05, -PB.L / 2 + 3.9));
  fingers.position.set(PB.x, 0, PB.z);
  add(fingers, 'pcie', 'pcie', 'PCIe 5.0 x16 edge fingers',
    'Host link: PCIe 5.0 x16 (datasheet) — 32 GT/s per lane, 16 lanes each way. This is the only path to the CPU and to other GPUs (no NVLink on this card). Weights and KV pages that do not fit in 96 GB, and every multi-GPU collective, cross here.',
    ['gpu', 'flex-pcie'], SRC('sourced', 'ds'), [0, 0, -18]);

  // ---- I/O board at the bracket with 4 x DisplayPort 2.1b ----
  const IO = { x: -141, z: 4, W: 18, L: 112 };
  const io = smallBoard(IO.W, IO.L, 12, { id: 'pcb-io', label: 'I/O board', info: 'Display output board at the bracket, joined to the main board by a flex cable. Illustrative.' });
  for (let i = 0; i < 4; i++) io.B.keep(-4, -36 + i * 24, 12, 18);
  io.finish();
  io.root.position.set(IO.x, 0, IO.z);
  root.add(io.root);
  const dps = new THREE.Group();
  for (let i = 0; i < 4; i++) {
    const c = new THREE.Group();
    c.add(mesh(box(14, 6, 17), M.steel, 0, 0, 0));
    c.add(mesh(box(1.2, 4.6, 14), M.portDark, -7.2, 0.7, 0));
    c.position.set(IO.x - 4, 0, IO.z - 36 + i * 24);
    dps.add(c);
  }
  add(dps, 'io', 'io', '4 × DisplayPort 2.1b',
    'Datasheet: four DisplayPort 2.1b outputs. Irrelevant to DSA serving, but a "display active" card may need a different MIG / driver mode — check before partitioning.',
    ['gpu', 'flex-io', 'bracket'], SRC('sourced', 'ds'), [-14, 0, 0]);

  // ---- flex cables ----
  const flexMat = new THREE.MeshStandardMaterial({ color: '#c48a2c', roughness: 0.55, metalness: 0.2 });
  const flexP = pipe([[-50, 0.8, -54], [-55, 4, -56], [-62, 4, -57], [-70, 0.8, -58]], 1.4, flexMat, 3);
  add(flexP, 'flex-pcie', 'flex', 'PCIe flex cable', 'Carries the 16 PCIe lanes from the edge-finger board to the main board. Illustrative.', ['pcie', 'gpu'], ILL, [0, 8, 0]);
  const flexI = pipe([[-63, 0.8, 20], [-80, 6, 20], [-120, 6, 14], [-133, 0.8, 10]], 1.4, flexMat, 4);
  add(flexI, 'flex-io', 'flex', 'Display flex cable', 'Carries display signals to the I/O board. Illustrative.', ['io', 'gpu'], ILL, [0, 8, 0]);

  // ---- bracket (dual slot) ----
  const bracket = new THREE.Group();
  bracket.add(mesh(box(1.2, 40, 122), M.steel, 0, -CARD.T - 4, 0));
  bracket.add(mesh(box(12, 1.2, 122), M.steel, 5, 36 - CARD.T - 4 + 4, 0));
  for (let i = 0; i < 4; i++) bracket.add(mesh(box(1.4, 7, 15), M.portDark, 0.2, 1.5, IO.z - 36 + i * 24));
  for (let i = 0; i < 9; i++) bracket.add(mesh(box(1.4, 3, 9), M.portDark, 0.2, 16 + (i % 3) * 5, -50 + Math.floor(i / 3) * 12));
  bracket.position.set(-CARD.L / 2, 0, 2);
  add(bracket, 'bracket', 'bracket', 'Dual-slot bracket', 'Steel I/O bracket. The card is dual slot, extended height (datasheet).', ['io'], SRC('sourced', 'ds'), [-30, 0, 0]);

  // ---- cooling: vapor chamber, heat pipes, two flow-through fin stacks, two fans, shroud ----
  const cooling = new THREE.Group();
  cooling.name = 'cooling';
  cooling.userData.keep = true;
  const vcY = SEAT + pkg.DIE_TOP;
  const vc = mesh(new RoundedBoxGeometry(112, 3.2, 100, 2, 1).translate(0, 1.6, 0), M.copper, MB.x - 2, vcY, MB.z);
  vc.userData.key = 'vapor'; vc.userData.wired = ['gpu', 'heatpipe'];
  tagPart(vc, 'vapor', 'Vapor chamber', 'Copper vapor chamber on the die and the GDDR7 devices (via pads). Conducts heat sideways into the heat pipes. Construction illustrative.', ILL);
  cooling.add(vc);
  const fins = new THREE.Group();
  const finStack = (x0, x1, y0, y1, n) => {
    const g = new THREE.Group();
    for (let i = 0; i < n; i++) {
      const z = -62 + (124 * (i + 0.5)) / n;
      g.add(mesh(box(x1 - x0, y1 - y0, 0.35), M.fin, (x0 + x1) / 2, y0, z));
    }
    return g;
  };
  const left = finStack(-148, -70, -14, 30, 70), right = finStack(60, 150, -14, 30, 70), mid = finStack(-62, 54, vcY + 3.2, 26, 56);
  fins.add(left, right, mid);
  fins.userData.key = 'fins'; fins.userData.wired = ['heatpipe', 'fan-0', 'fan-1'];
  tagPart(fins, 'fins', 'Fin stacks (flow-through)', 'Thin aluminium fins. Double flow-through (datasheet): air passes straight through the card at both ends — there is no PCB under the end fin stacks, so nothing blocks it. Plate count and pitch illustrative.', SRC('sourced', 'ds'));
  cooling.add(fins);
  const hpMat = M.copper;
  const hp = new THREE.Group();
  for (let k = 0; k < 4; k++) {
    const z = -30 + k * 20;
    hp.add(pipe([[-40, vcY + 1.6, z], [-66, vcY + 10, z], [-110, 14, z + 4], [-140, 14, z + 4]], 2.5, hpMat, 8));
    hp.add(pipe([[30, vcY + 1.6, z], [56, vcY + 10, z], [100, 14, z - 4], [144, 14, z - 4]], 2.5, hpMat, 8));
  }
  hp.userData.key = 'heatpipe'; hp.userData.wired = ['vapor', 'fins'];
  tagPart(hp, 'heatpipe', 'Heat pipes', 'Sealed copper pipes moving heat from the vapor chamber to the end fin stacks. Count and routing illustrative.', ILL);
  cooling.add(hp);
  [[-109, 0], [105, 1]].forEach(([x, i]) => {
    const f = fan(108, 14, { frame: false, blades: 9, axis: 'y' });
    f.position.set(x, 30.5, 2);
    f.userData.key = `fan-${i}`; f.userData.wired = ['fins'];
    tagPart(f, 'fan', `Fan ${i + 1}`, 'Axial fan pushing air straight through its fin stack and out of the far side of the card. Size illustrative.', ILL);
    explode(f, 0, 30, 0);
    cooling.add(f);
  });
  // shroud: two long rails + centre cover; ends open (flow-through)
  const shroud = new THREE.Group();
  for (const z of [-66, 68]) shroud.add(mesh(new RoundedBoxGeometry(CARD.L - 6, 46, 4, 2, 1.2).translate(0, 23, 0), M.blackAnodized, 0, -15, z));
  shroud.add(mesh(new RoundedBoxGeometry(122, 3, 132, 2, 1).translate(0, 1.5, 0), M.blackAnodized, MB.x - 2, 28, 1));
  for (const x of [-109, 105]) {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(56, 2.2, 10, 64), M.blackAnodized);
    ring.rotation.x = Math.PI / 2; ring.position.set(x, 30.5, 2); shroud.add(ring);
  }
  tagPart(shroud, 'shroud', 'Shroud', 'Black outer housing. Open over both fan zones so air can pass through. Styling illustrative; no vendor markings.', ILL);
  cooling.add(shroud);
  explode(cooling, 0, 55, 0);
  root.add(cooling);

  shadowAll(root);
  root.traverse((o) => { if (o.isInstancedMesh) o.castShadow = false; });
  return optimize(root);
}

/** Toggle helper: swap the bare die to its functional diagram. */
export function setCardFloorplan(root, on) {
  const m = dieMaterials('gb202', GB202_REGIONS);
  root.traverse((o) => {
    if (o.name === 'gb202-die') o.material = on ? m.floorplan : m.marked;
    else if (o.name === 'gb202-regions') o.visible = on;
  });
}
