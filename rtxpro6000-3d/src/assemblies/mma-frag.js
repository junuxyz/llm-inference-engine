// PTX ISA 9.4 §9.7.16.5.10 fragment ownership for mma.m16n8k32 with 8-bit A/B (pure; see mma.js).
// g = lane >> 2, t = lane & 3.
export function fragA() {
  const out = [];
  for (let lane = 0; lane < 32; lane++) {
    const g = lane >> 2, t = lane & 3;
    for (let i = 0; i < 16; i++) {
      const row = (i < 4 || (i >= 8 && i < 12)) ? g : g + 8;
      const col = i < 8 ? 4 * t + (i & 3) : 4 * t + (i & 3) + 16;
      out.push({ lane, i, row, col, reg: i >> 2, byte: i & 3 });
    }
  }
  return out;
}
export function fragB() {
  const out = [];
  for (let lane = 0; lane < 32; lane++) {
    const g = lane >> 2, t = lane & 3;
    for (let i = 0; i < 8; i++) out.push({ lane, i, row: i < 4 ? 4 * t + (i & 3) : 4 * t + (i & 3) + 16, col: g, reg: i >> 2, byte: i & 3 });
  }
  return out;
}
export function fragC() {
  const out = [];
  for (let lane = 0; lane < 32; lane++) {
    const g = lane >> 2, t = lane & 3;
    for (let i = 0; i < 4; i++) out.push({ lane, i, row: i < 2 ? g : g + 8, col: 2 * t + (i & 1) });
  }
  return out;
}

