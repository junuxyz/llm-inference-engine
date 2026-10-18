// One warp-level FP8 MMA, mma.sync.aligned.m16n8k32.row.col (SASS QMMA.16832), element by element.
// Ownership follows PTX ISA 9.4 §9.7.16.5.10 "Matrix fragments for mma.m16n8k32" (8-bit types):
//   g = lane >> 2, t = lane & 3
//   A (16x32, 4 x .b32 regs, a0..a15):  row = g for i in [0,4) U [8,12), else g + 8
//                                       col = 4t + (i & 3) for i < 8, else 4t + (i & 3) + 16
//   B (32x8, 2 x .b32 regs, b0..b7):    row(k) = 4t + (i & 3) for i < 4, else 4t + (i & 3) + 16; col = g
//   C/D (16x8 f32, c0..c3):             row = g for i < 2, else g + 8; col = 2t + (i & 1)
// The 3-D frame is the GEMM iteration space: m along z, n along x, k along y (A stands on the
// m-k wall, B on the k-n wall, C on the m-n floor), so a C cell sits under the row of A and the
// column of B it accumulates.
import * as THREE from 'three';
import { box, mesh } from '../lib/geom.js';
import { tagPart, shadowAll } from '../lib/util.js';
import { optimize } from '../lib/optimize.js';

export const CELL = 2.2, GAP = 0.25, P = CELL + GAP;
export const laneColor = (lane) => new THREE.Color().setHSL(((lane >> 2) / 8) * 0.9, 0.8, 0.34 + (lane & 3) * 0.07);

export { fragA, fragB, fragC } from './mma-frag.js';
import { fragA, fragB, fragC } from './mma-frag.js';

// placement: m -> z, n -> x, k -> y
const zOf = (m) => (m - 7.5) * P, xOf = (n) => (n + 1.5) * P, yOf = (k) => 3 + k * P * 0.5;
const A_X = -2 * P;               // A wall sits left of n = 0
const B_Z = -9.5 * P;             // B wall sits behind m = 0

function cells(list, pos, scale, labels, mats) {
  const m = new THREE.InstancedMesh(box(1, 1, 1), mats, list.length);
  const M = new THREE.Matrix4();
  list.forEach((e, i) => {
    m.setMatrixAt(i, M.compose(new THREE.Vector3(...pos(e)), new THREE.Quaternion(), new THREE.Vector3(...scale)));
    m.setColorAt(i, laneColor(e.lane));
  });
  m.instanceMatrix.needsUpdate = true; m.instanceColor.needsUpdate = true;
  m.computeBoundingSphere(); m.computeBoundingBox();
  m.userData.labels = list.map(labels);
  m.userData.keep = true;
  return m;
}

export function buildMma() {
  const root = new THREE.Group();
  root.userData.scopeRoot = true;
  const cellMat = new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 0.55, metalness: 0.0 });

  const A = cells(fragA(), (e) => [A_X, yOf(e.col), zOf(e.row)], [CELL * 0.5, P * 0.5 - GAP * 0.5, CELL], (e) => `A[${e.row}][${e.col}] → lane ${e.lane}, a${e.i} (reg ${e.reg}, byte ${e.byte})`, cellMat.clone());
  A.name = 'frag-a'; A.userData.key = 'frag-a'; const CL = fragC(); A.userData.wired = fragA().map((e) => [...CL.flatMap((c, j) => (c.row === e.row ? [j] : [])), 'scale-a']);
  tagPart(A, 'frag-a', 'A fragment: 16 × 32 FP8 (512 B per warp)',
    'Each of the 32 lanes holds 16 FP8 values in four 32-bit registers. Colour = owning lane (hue = group g = lane>>2, shade = t = lane&3). In FlashInfer\'s V4.1 attention QK step, A is the QUERY: 16 heads (rows) × 32 of the 512 latent dims (k). In DeepGEMM\'s indexer kernel the roles flip: A is 16 cached KEYS × 32 index dims and the 8 columns of B are heads. Hover a cell for its lane and register.',
    { prov: 'sourced', src: ['ptx'] });
  root.add(A);

  const B = cells(fragB(), (e) => [xOf(e.col), yOf(e.row), B_Z], [CELL, P * 0.5 - GAP * 0.5, CELL * 0.5], (e) => `B[${e.row}][${e.col}] → lane ${e.lane}, b${e.i} (reg ${e.reg}, byte ${e.byte})`, cellMat.clone());
  B.name = 'frag-b'; B.userData.key = 'frag-b'; B.userData.wired = fragB().map((e) => [...fragC().flatMap((c, j) => (c.col === e.col ? [j] : [])), 'scale-b']);
  tagPart(B, 'frag-b', 'B fragment: 32 × 8 FP8 ("col" = K-major, 256 B)',
    'Each lane holds 8 FP8 values in two registers: a column n = g and k rows 4t..4t+3 and 4t+16..4t+19. In sparse-MLA QK, B is 8 gathered KV rows (candidates) × 32 latent dims — the same 528-B rows the IO warp just landed in shared memory, loaded by lanes directly from the row-major [candidate][dim] layout (FP8 "row.col" means K is contiguous for both operands: the "TN" layout CUTLASS requires on SM120).',
    { prov: 'sourced', src: ['ptx', 'cutlass'] });
  root.add(B);

  const C = cells(fragC(), (e) => [xOf(e.col), 0, zOf(e.row)], [CELL, 1.2, CELL], (e) => `C[${e.row}][${e.col}] → lane ${e.lane}, c${e.i} (FP32)`, cellMat.clone());
  C.name = 'frag-c'; C.userData.key = 'frag-c'; C.userData.wired = fragC().map(() => []);
  tagPart(C, 'frag-c', 'C/D accumulator: 16 × 8 FP32',
    'Four FP32 registers per lane: rows g and g+8, columns 2t and 2t+1. In sparse MLA these are 16 heads × 8 candidates of QK logits — still in registers when the softmax starts, which is why each lane only ever needs a 4-lane shuffle (xor 1, 2) to reduce across the 8 candidates of its row.',
    { prov: 'sourced', src: ['ptx'] });
  root.add(C);

  // block scales: one UE8M0 per A row and one per B column per instruction (scale_vec::1X)
  const sMat = new THREE.MeshPhysicalMaterial({ color: '#ffd166', roughness: 0.35, metalness: 0.4, emissive: '#3a2a00', emissiveIntensity: 0.4 });
  const sa = new THREE.Group();
  for (let m = 0; m < 16; m++) sa.add(mesh(box(CELL * 0.5, CELL * 0.6, CELL * 0.8), sMat, A_X - P, yOf(31) + P, zOf(m)));
  sa.name = 'scales'; sa.userData.keep = true; sa.userData.key = 'scale-a'; sa.userData.wired = [];
  tagPart(sa, 'scale-a', 'scale_A: one UE8M0 per row (16)',
    'With .kind::mxf8f6f4.block_scale.scale_vec::1X the tensor core multiplies each A row by 2^(e−127) from an 8-bit exponent. scale-a-data is a 32-bit register; byte-id-a picks the byte and thread-id-a picks which lane pair of each quad supplies it (PTX §9.7.16.3). V4.1\'s FP8 records store exactly this: one UE8M0 byte per 32 values, so dequantisation costs zero extra instructions.',
    { prov: 'sourced', src: ['ptx', 'fi'] });
  root.add(sa);
  const sb = new THREE.Group();
  for (let n = 0; n < 8; n++) sb.add(mesh(box(CELL * 0.8, CELL * 0.6, CELL * 0.5), sMat, xOf(n), yOf(31) + P, B_Z - P));
  sb.userData.key = 'scale-b'; sb.userData.wired = [];
  tagPart(sb, 'scale-b', 'scale_B: one UE8M0 per column (8)',
    'One exponent per B column (= per candidate KV row in sparse MLA). For V4.1\'s FP8 records each k = 32 instruction gets its own scale byte. The FP4 main-KV records carry E4M3 scales per 16 values, which this form cannot apply — FlashInfer converts those rows to FP8 + UE8M0 first.',
    { prov: 'sourced', src: ['ptx', 'fi'] });
  root.add(sb);

  // axis frame
  const axMat = new THREE.MeshStandardMaterial({ color: '#8a96a0', roughness: 0.6 });
  root.add(mesh(box(8 * P + 2, 0.2, 0.2), axMat, xOf(3.5), -0.6, zOf(-1.2)));
  root.add(mesh(box(0.2, 0.2, 16 * P + 2), axMat, xOf(-0.8), -0.6, zOf(7.5)));

  shadowAll(root);
  return optimize(root);
}
