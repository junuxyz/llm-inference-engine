// Shared PCB population: an occupancy grid that keeps procedurally placed parts from colliding,
// instanced passives (MLCCs, resistors, power stages...), and the PCB itself, whose texture is
// generated from the same placement lists so every part sits on its own pads.
//
// Board coordinates: x across (-W/2 .. W/2), z along (-L/2 .. L/2), y up; board top at y = 0.
import * as THREE from 'three';
import { materials } from '../parts/materials.js';
import { InstancedSet, unitBox, unitRounded } from '../parts/boardParts.js';
import { buildPcbTextures } from '../textures/pcb.js';
import { rng, tagPart } from '../lib/util.js';

/** Occupancy grid to keep procedurally placed parts from colliding. */
export class Placer {
  constructor(W, L, cell = 0.25) {
    this.W = W; this.L = L; this.cell = cell;
    this.nx = Math.ceil(W / cell); this.nz = Math.ceil(L / cell);
    this.grid = new Uint8Array(this.nx * this.nz);
  }
  _range(x, z, w, d) {
    const c = this.cell;
    return [
      Math.max(0, Math.floor((x - w / 2 + this.W / 2) / c)),
      Math.min(this.nx - 1, Math.ceil((x + w / 2 + this.W / 2) / c)),
      Math.max(0, Math.floor((z - d / 2 + this.L / 2) / c)),
      Math.min(this.nz - 1, Math.ceil((z + d / 2 + this.L / 2) / c)),
    ];
  }
  free(x, z, w, d) {
    if (Math.abs(x) + w / 2 > this.W / 2 - 1 || Math.abs(z) + d / 2 > this.L / 2 - 1) return false;
    const [x0, x1, z0, z1] = this._range(x, z, w, d);
    for (let j = z0; j <= z1; j++) for (let i = x0; i <= x1; i++) if (this.grid[j * this.nx + i]) return false;
    return true;
  }
  mark(x, z, w, d) {
    const [x0, x1, z0, z1] = this._range(x, z, w, d);
    for (let j = z0; j <= z1; j++) for (let i = x0; i <= x1; i++) this.grid[j * this.nx + i] = 1;
  }
  tryPlace(x, z, w, d, margin = 0.3) {
    if (!this.free(x, z, w + margin * 2, d + margin * 2)) return false;
    this.mark(x, z, w + margin, d + margin);
    return true;
  }
}

/**
 * @param {object} o
 * @param {number} o.W, o.L  board size (mm)
 * @param {number} o.seed
 */
export function createPopulator({ W, L, seed = 1 }) {
  const M = materials();
  const r = rng(seed);
  const P = new Placer(W, L);
  const F = { pads: [], silk: [], holes: [], bundles: [], pours: [], viaKeepouts: [] };

  const sets = {
    mlcc: new InstancedSet(unitBox(), M.mlcc, { id: 'mlcc', label: 'MLCC capacitor', info: 'Illustrative decoupling capacitor. Board population is unpublished.' }),
    mlccG: new InstancedSet(unitBox(), M.mlccGrey, { id: 'mlcc', label: 'MLCC capacitor', info: 'Illustrative decoupling capacitor. Board population is unpublished.' }),
    res: new InstancedSet(unitBox(), M.moldBlack, { id: 'resistor', label: 'Resistor', info: 'Illustrative passive component. Board population is unpublished.' }),
    pstage: new InstancedSet(unitRounded(0.1), M.powerStage, { id: 'power-stage', label: 'Power stage', info: 'Illustrative processor power delivery. Rail voltage and current are unpublished.' }),
    tant: new InstancedSet(unitRounded(0.08), M.tantalum, { id: 'polymer-cap', label: 'Bulk capacitor', info: 'Illustrative regulator component. Board population is unpublished.' }),
    qfn: new InstancedSet(unitBox(), M.moldBlack, { id: 'drmos', label: 'Power stage', info: 'Illustrative switching stage. Regulator details are unpublished.' }),
    smallL: new InstancedSet(unitRounded(0.12), M.ferrite, { id: 'inductor-s', label: 'Inductor', info: 'Illustrative auxiliary power component. Board population is unpublished.' }),
  };

  const keep = (x, z, w, d) => { P.mark(x, z, w, d); F.viaKeepouts.push({ x, z, w, d }); };

  const addMLCC = (x, z, size, rot, grey = false) => {
    // size: 0 = 0402, 1 = 0603, 2 = 0805
    const [l, w, h] = [[1.0, 0.5, 0.5], [1.6, 0.8, 0.8], [2.0, 1.25, 1.1]][size];
    const fw = rot ? w : l, fd = rot ? l : w;
    if (!P.tryPlace(x, z, fw, fd, 0.18)) return false;
    (grey ? sets.mlccG : sets.mlcc).add(x, 0.04, z, l, h, w, rot ? Math.PI / 2 : 0);
    const pl = l * 0.28;
    if (rot) F.pads.push({ x, z: z - l / 2 + pl / 2, w: w * 1.15, d: pl * 1.3 }, { x, z: z + l / 2 - pl / 2, w: w * 1.15, d: pl * 1.3 });
    else F.pads.push({ x: x - l / 2 + pl / 2, z, w: pl * 1.3, d: w * 1.15 }, { x: x + l / 2 - pl / 2, z, w: pl * 1.3, d: w * 1.15 });
    return true;
  };
  const addBlock = (set, x, z, w, d, h, rot = 0, padOut = 0.6) => {
    const fw = rot ? d : w, fd = rot ? w : d;
    if (!P.tryPlace(x, z, fw, fd, 0.25)) return false;
    set.add(x, 0.05, z, w, h, d, rot ? Math.PI / 2 : 0);
    if (rot) F.pads.push({ x, z, w: fw + 0.4, d: fd + padOut * 2 });
    else F.pads.push({ x, z, w: fw + padOut * 2, d: fd + 0.4 });
    return true;
  };
  const rowOfBlocks = (z, x0, x1, pitch, w, d, h, rot = 0, set = sets.pstage) => {
    for (let x = x0; x <= x1 + 1e-6; x += pitch) addBlock(set, x, z, w, d, h, rot);
  };
  const colOfBlocks = (x, z0, z1, pitch, w, d, h, rot = 1, set = sets.pstage) => {
    for (let z = z0; z <= z1 + 1e-6; z += pitch) addBlock(set, x, z, w, d, h, rot);
  };
  /** MLCC rows hugging a big part (decoupling). */
  const ring = (cx, cz, w, d, step, off, size = 0) => {
    for (let x = cx - w / 2; x <= cx + w / 2; x += step) {
      addMLCC(x, cz - d / 2 - off, size, 0);
      addMLCC(x, cz + d / 2 + off, size, 0);
    }
    for (let z = cz - d / 2; z <= cz + d / 2; z += step) {
      addMLCC(cx - w / 2 - off, z, size, 1);
      addMLCC(cx + w / 2 + off, z, size, 1);
    }
  };
  /** Random sprinkle of 0402/0603/0805 + resistors into the remaining space. */
  const sprinkle = (x0, x1, z0, z1, n, mix = [0.55, 0.3, 0.15]) => {
    for (let i = 0; i < n; i++) {
      const x = r.range(x0, x1), z = r.range(z0, z1);
      const k = r.int(1, 6), rot = r.chance(0.5) ? 1 : 0;
      const u = r();
      const size = u < mix[0] ? 0 : u < mix[0] + mix[1] ? 1 : 2;
      const isRes = r.chance(0.18);
      for (let j = 0; j < k; j++) {
        const step = [1.0, 1.4, 1.9][size];
        const xx = rot ? x + j * step : x, zz = rot ? z : z + j * step;
        if (isRes && size < 2) {
          const [l, w] = size ? [1.6, 0.8] : [1.0, 0.5];
          const fw = rot ? w : l, fd = rot ? l : w;
          if (P.tryPlace(xx, zz, fw, fd, 0.18)) {
            sets.res.add(xx, 0.04, zz, l, 0.35, w, rot ? Math.PI / 2 : 0);
            const pl = l * 0.25;
            if (rot) F.pads.push({ x: xx, z: zz - l / 2 + pl / 2, w: w * 1.1, d: pl * 1.3 }, { x: xx, z: zz + l / 2 - pl / 2, w: w * 1.1, d: pl * 1.3 });
            else F.pads.push({ x: xx - l / 2 + pl / 2, z: zz, w: pl * 1.3, d: w * 1.1 }, { x: xx + l / 2 - pl / 2, z: zz, w: pl * 1.3, d: w * 1.1 });
          }
        } else addMLCC(xx, zz, size, rot, r.chance(0.3));
      }
    }
  };
  /** Silkscreen reference designators and test points scattered into free space. */
  const scatterSilk = (x0, x1, z0, z1, nText, nTp) => {
    for (let i = 0; i < nText; i++) {
      const x = r.range(x0, x1), z = r.range(z0, z1);
      if (!P.free(x, z, 3.6, 1.3)) continue;
      P.mark(x, z, 3.6, 1.3);
      const pre = r.pick(['C', 'C', 'C', 'R', 'R', 'L', 'TP', 'Q', 'D']);
      F.silk.push({ type: 'text', x, z, text: `${pre}${r.int(1, 2999)}`, size: 0.85, weight: 500, rot: r.chance(0.3) ? -Math.PI / 2 : 0 });
    }
    for (let i = 0; i < nTp; i++) {
      const x = r.range(x0, x1), z = r.range(z0, z1);
      if (!P.free(x, z, 1.4, 1.4)) continue;
      P.mark(x, z, 1.4, 1.4);
      F.holes.push({ x, z, r: 0.01, ring: 0.55 });
    }
  };
  /** Place a tagged IC (or any object) if there is room; adds pads + a silk outline. */
  const addIC = (root, obj, x, z, w, d, id, label, info) => {
    if (!P.tryPlace(x, z, w, d, 0.6)) return null;
    obj.position.set(x, 0.05, z);
    if (id) tagPart(obj, id, label, info, { prov: 'illustrative' });
    root.add(obj);
    F.pads.push({ x, z, w: w + 0.8, d: d + 0.8 });
    F.silk.push({ type: 'rect', x, z, w: w + 1.6, d: d + 1.6, pin1: true, lw: 0.15 });
    return obj;
  };

  /** Build the PCB mesh and the instanced passives into `root`. */
  const finish = (root, { T = 2.4, ppm = 9, mask, maskCopper, viaCount = 5000, id = 'pcb', label = 'PCB', info = '', name = 'pcb' } = {}) => {
    const tex = buildPcbTextures({ W, L, ppm, seed: seed + 5, mask, maskCopper, viaCount, ...F });
    const top = new THREE.MeshPhysicalMaterial({
      map: tex.map, normalMap: tex.normal, normalScale: new THREE.Vector2(0.32, 0.32),
      roughnessMap: tex.rm, metalnessMap: tex.rm, roughness: 1, metalness: 1, clearcoat: 0.12, clearcoatRoughness: 0.5,
    });
    const bottom = new THREE.MeshStandardMaterial({ color: '#22261f', roughness: 0.6 });
    const pcb = new THREE.Mesh(new THREE.BoxGeometry(W, T, L), [M.pcbEdge, M.pcbEdge, top, bottom, M.pcbEdge, M.pcbEdge]);
    pcb.position.y = -T / 2;
    pcb.name = name;
    tagPart(pcb, id, label, info, { prov: 'illustrative' });
    root.add(pcb);
    for (const s of Object.values(sets)) if (s.items.length) root.add(s.build());
    return pcb;
  };

  return { M, r, P, F, sets, keep, addMLCC, addBlock, rowOfBlocks, colOfBlocks, ring, sprinkle, scatterSilk, addIC, finish };
}
