// Procedural silicon floorplans and package-top textures.
// A floorplan here is a *functional diagram* unless you have a die shot: which blocks exist, not where
// they are or how big. Say so in the region info and the source note. The same regions table drives
// the texture and the invisible hover targets in parts/chips.js (chipletPackage).
import { makeCanvas, canvasTexture, rng, noiseCanvas, heightToNormal } from '../lib/util.js';

const cache = new Map();
const memo = (k, f) => (cache.has(k) ? cache.get(k) : (cache.set(k, f()), cache.get(k)));

function sealRing(ctx, w, h, inset = 6) {
  ctx.strokeStyle = 'rgba(220,210,180,0.55)';
  ctx.lineWidth = 2;
  ctx.strokeRect(inset, inset, w - inset * 2, h - inset * 2);
  ctx.strokeStyle = 'rgba(90,90,90,0.8)';
  ctx.lineWidth = 1;
  ctx.strokeRect(inset + 4, inset + 4, w - inset * 2 - 8, h - inset * 2 - 8);
}

function serdes(ctx, x, y, w, h, r, vertical) {
  ctx.fillStyle = '#2e2b25';
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = 'rgba(200,190,150,0.45)';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x + 2, y + 2, w - 4, h - 4);
  if (vertical) for (let k = y + 6; k < y + h - 6; k += 6) {
    ctx.fillStyle = `rgba(210,190,130,${0.22 + r() * 0.22})`;
    ctx.fillRect(x + 6, k, w - 12, 3);
  } else for (let k = x + 6; k < x + w - 6; k += 6) {
    ctx.fillStyle = `rgba(210,190,130,${0.22 + r() * 0.22})`;
    ctx.fillRect(k, y + 6, 3, h - 12);
  }
}
function sram(ctx, x, y, w, h, r, hue = 205) {
  // banks of SRAM macros: dense horizontal bit-line texture
  const bw = w / Math.max(1, Math.round(w / 52)), bh = h / Math.max(1, Math.round(h / 60));
  for (let by = y; by < y + h - 1; by += bh)
    for (let bx = x; bx < x + w - 1; bx += bw) {
      ctx.fillStyle = `hsl(${hue + r() * 10}, 12%, ${30 + r() * 7}%)`;
      ctx.fillRect(bx + 2, by + 2, bw - 4, bh - 4);
      ctx.fillStyle = 'rgba(255,255,255,0.08)';
      for (let k = by + 4; k < by + bh - 4; k += 2) ctx.fillRect(bx + 4, k, bw - 8, 0.7);
    }
}
function systolic(ctx, x, y, w, h, r, hue) {
  // a 128 x 128 grid of MACs, drawn as a 32 x 32 lattice of cells
  ctx.fillStyle = `hsl(${hue}, 22%, 16%)`;
  ctx.fillRect(x, y, w, h);
  const n = 32, cw = (w - 8) / n, ch = (h - 8) / n;
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      ctx.fillStyle = `hsl(${hue + r() * 14}, 28%, ${30 + r() * 12}%)`;
      ctx.fillRect(x + 4 + i * cw + 0.5, y + 4 + j * ch + 0.5, cw - 1, ch - 1);
    }
  // weight-load and accumulator edges
  ctx.fillStyle = `hsla(${hue + 30}, 40%, 55%, 0.35)`;
  ctx.fillRect(x + 2, y + 2, w - 4, 3);
  ctx.fillRect(x + w - 5, y + 2, 3, h - 4);
}

/**
 * Floorplan diagram from a regions table. Each region: { u, v, w, h } in normalised die coordinates
 * (u across x, v across z, from the die's top-left seen from above) and a drawing `style`:
 *   'array'   regular grid of cells (matrix units, PE arrays, core clusters)
 *   'sram'    banks of SRAM macros (caches, scratchpads)
 *   'lanes'   rows x columns of small cells (vector units, SIMD lanes)
 *   'logic'   recursive blocks of standard-cell logic (control, schedulers, misc)
 *   'phy-h' / 'phy-v'  striped I/O PHY or SerDes (horizontal / vertical stripes)
 * plus an optional `hue`. Blocks you do not have evidence for should still be drawn plainly.
 */
export function floorplanTexture(key, regions, { bg = '#13171a', seed = 55 } = {}) {
  return memo(`fp-${key}`, () => {
    const W = 1024, H = 1024;
    const c = makeCanvas(W, H);
    const ctx = c.getContext('2d');
    const r = rng(seed);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);
    regions.forEach((g, i) => {
      const x = g.u * W, y = g.v * H, w = g.w * W, h = g.h * H;
      const hue = g.hue ?? 170 + i * 9;
      const st = g.style || 'logic';
      if (st === 'array') systolic(ctx, x + 3, y + 3, w - 6, h - 6, r, hue);
      else if (st === 'sram') sram(ctx, x + 3, y + 3, w - 6, h - 6, r, hue);
      else if (st === 'lanes') {
        ctx.fillStyle = `hsl(${hue}, 16%, 18%)`;
        ctx.fillRect(x + 3, y + 3, w - 6, h - 6);
        const rows = g.rows || 8, cols = g.cols || 48;
        for (let j = 0; j < rows; j++) for (let k = 0; k < cols; k++) {
          ctx.fillStyle = `hsl(${hue + r() * 18}, 26%, ${32 + r() * 12}%)`;
          ctx.fillRect(x + 8 + k * ((w - 16) / cols), y + 8 + j * ((h - 16) / rows), (w - 16) / cols - 1.5, (h - 16) / rows - 2);
        }
      } else if (st === 'phy-h' || st === 'phy-v') serdes(ctx, x + 2, y + 2, w - 4, h - 4, r, st === 'phy-v');
      else {
        const split = (bx, by, bw, bh, dpt) => {
          if (dpt === 0 || bw < 30 || bh < 30) {
            ctx.fillStyle = `hsl(${hue + r() * 25}, ${15 + r() * 12}%, ${22 + r() * 14}%)`;
            ctx.fillRect(bx + 2, by + 2, bw - 4, bh - 4);
            return;
          }
          if (bw > bh) { const k = bw * (0.35 + r() * 0.3); split(bx, by, k, bh, dpt - 1); split(bx + k, by, bw - k, bh, dpt - 1); }
          else { const k = bh * (0.35 + r() * 0.3); split(bx, by, bw, k, dpt - 1); split(bx, by + k, bw, bh - k, dpt - 1); }
        };
        split(x + 2, y + 2, w - 4, h - 4, 4);
      }
    });
    sealRing(ctx, W, H, 4);
    ctx.globalAlpha = 0.06;
    ctx.drawImage(noiseCanvas(W, H, { amp: 50, seed: 9 }), 0, 0);
    ctx.globalAlpha = 1;
    return canvasTexture(c);
  });
}

/** Generic small die (NIC / DPU / switch): blocks + a SerDes ring. */
export function smallDie(seed = 5, hueA = 200, hueB = 280) {
  return memo(`small-${seed}-${hueA}-${hueB}`, () => {
    const W = 512, H = 512;
    const c = makeCanvas(W, H);
    const ctx = c.getContext('2d');
    const r = rng(seed);
    ctx.fillStyle = '#14181b';
    ctx.fillRect(0, 0, W, H);
    // SerDes ring
    ctx.fillStyle = '#2e2b25';
    ctx.fillRect(10, 10, W - 20, 50); ctx.fillRect(10, H - 60, W - 20, 50);
    ctx.fillRect(10, 10, 50, H - 20); ctx.fillRect(W - 60, 10, 50, H - 20);
    for (let k = 14; k < W - 14; k += 6) {
      ctx.fillStyle = `rgba(210,190,130,${0.2 + r() * 0.25})`;
      ctx.fillRect(k, 16, 3, 38); ctx.fillRect(k, H - 54, 3, 38);
      ctx.fillRect(16, k, 38, 3); ctx.fillRect(W - 54, k, 38, 3);
    }
    // core blocks via recursive split
    const split = (x, y, w, h, d) => {
      if (d === 0 || w < 50 || h < 50) {
        const hue = hueA + r() * (hueB - hueA);
        ctx.fillStyle = `hsl(${hue}, ${15 + r() * 15}%, ${22 + r() * 18}%)`;
        ctx.fillRect(x + 2, y + 2, w - 4, h - 4);
        if (r() < 0.5) {
          ctx.fillStyle = 'rgba(255,255,255,0.08)';
          for (let k = y + 4; k < y + h - 4; k += 2) ctx.fillRect(x + 4, k, w - 8, 0.7);
        }
        return;
      }
      if (w > h) { const s = w * (0.35 + r() * 0.3); split(x, y, s, h, d - 1); split(x + s, y, w - s, h, d - 1); }
      else { const s = h * (0.35 + r() * 0.3); split(x, y, w, s, d - 1); split(x, y + s, w, h - s, d - 1); }
    };
    split(66, 66, W - 132, H - 132, 5);
    sealRing(ctx, W, H, 3);
    return canvasTexture(c);
  });
}

/** Nickel-plated lid (IHS): mottled plating, a pin-1 mark and a 2D matrix code. No real marking. */
export function lidTexture(seed = 1, text = '') {
  return memo(`lid-${seed}-${text}`, () => {
    const W = 840, H = 840;
    const c = makeCanvas(W, H);
    const ctx = c.getContext('2d');
    const r = rng(seed);
    ctx.fillStyle = '#b9b5ad';
    ctx.fillRect(0, 0, W, H);
    for (let i = 0; i < 240; i++) {
      const x = r() * W, y = r() * H, s = 20 + r() * 120;
      const g = ctx.createRadialGradient(x, y, 0, x, y, s);
      const v = r() < 0.5 ? 'rgba(255,250,240,0.10)' : 'rgba(120,115,105,0.07)';
      g.addColorStop(0, v); g.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = g;
      ctx.fillRect(x - s, y - s, s * 2, s * 2);
    }
    ctx.globalAlpha = 0.18;
    ctx.drawImage(noiseCanvas(W, H, { amp: 40, seed: seed + 3 }), 0, 0);
    ctx.globalAlpha = 1;
    ctx.fillStyle = 'rgba(95,90,82,0.85)';
    ctx.textBaseline = 'middle';
    ctx.font = '700 64px Helvetica, Arial, sans-serif';
    if (text) ctx.fillText(text, 90, 300);
    // laser-etched 2D matrix code
    const cell = 9, n = 16, x0 = 90, y0 = 420;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++)
      if (i === 0 || j === n - 1 || (j === 0 && i % 2 === 0) || (i === n - 1 && j % 2 === 1) || r() < 0.45)
        ctx.fillRect(x0 + i * cell, y0 + j * cell, cell, cell);
    ctx.fillStyle = 'rgba(80,75,70,0.6)';
    ctx.beginPath(); ctx.moveTo(20, 20); ctx.lineTo(60, 20); ctx.lineTo(20, 60); ctx.fill();
    return canvasTexture(c);
  });
}

/** Package substrate top around the silicon: dark laminate with land-side capacitor arrays. */
export function substrateTexture({ w = 920, h = 1060, color = '#1b1d1c', capColor = '#b9a77a', ring = 0.13, seed = 4 } = {}) {
  return memo(`sub-${w}-${h}-${color}-${seed}`, () => {
    const c = makeCanvas(w, h);
    const ctx = c.getContext('2d');
    const r = rng(seed);
    ctx.fillStyle = color;
    ctx.fillRect(0, 0, w, h);
    ctx.globalAlpha = 0.1;
    ctx.drawImage(noiseCanvas(w, h, { amp: 40, seed }), 0, 0);
    ctx.globalAlpha = 1;
    // rows of tiny capacitor pads near the outer edge
    const mx = w * ring, my = h * ring;
    ctx.fillStyle = capColor;
    for (let x = mx; x < w - mx; x += 9) {
      if (r() < 0.85) { ctx.fillRect(x, my * 0.55, 5, 3); ctx.fillRect(x, h - my * 0.55, 5, 3); }
    }
    for (let y = my; y < h - my; y += 9) {
      if (r() < 0.85) { ctx.fillRect(mx * 0.55, y, 3, 5); ctx.fillRect(w - mx * 0.55, y, 3, 5); }
    }
    ctx.fillStyle = 'rgba(255,255,255,0.5)';
    ctx.font = '14px Helvetica';
    ctx.fillText('◤', 10, 22);
    return canvasTexture(c);
  });
}

/** HBM stack top: polished base-die silicon (beige) with a faint grid. */
export function hbmTexture() {
  return memo('hbm', () => {
    const w = 256, h = 256;
    const c = makeCanvas(w, h);
    const ctx = c.getContext('2d');
    const g = ctx.createLinearGradient(0, 0, w, h);
    g.addColorStop(0, '#d2cbbb'); g.addColorStop(1, '#bdb5a4');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
    // molded edge around the top base die
    ctx.strokeStyle = 'rgba(60,55,48,0.55)';
    ctx.lineWidth = 7;
    ctx.strokeRect(3.5, 3.5, w - 7, h - 7);
    ctx.globalAlpha = 0.12;
    ctx.drawImage(noiseCanvas(w, h, { amp: 60, seed: 77 }), 0, 0);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = 'rgba(0,0,0,0.12)';
    ctx.strokeRect(3, 3, w - 6, h - 6);
    return canvasTexture(c);
  });
}

/** Polished bare-die backside: near-black mirror with the floorplan faintly ghosting through. */
export function markedDie(key, planTex) {
  return memo(`mark-${key}`, () => {
    const W = 1024, H = 1024;
    const c = makeCanvas(W, H);
    const ctx = c.getContext('2d');
    ctx.drawImage(planTex.image, 0, 0, W, H);
    ctx.fillStyle = 'rgba(8,10,12,0.9)';
    ctx.fillRect(0, 0, W, H);
    sealRing(ctx, W, H, 4);
    return canvasTexture(c);
  });
}

export function dieNormalFromTexture(tex, strength = 1.2) {
  return canvasTexture(heightToNormal(tex.image, strength), { srgb: false });
}
