// Click-to-focus: the clicked part keeps its look and every other mesh in the view is darkened, so
// it is obvious which shape a name or tag refers to. Dimming swaps in darkened clones of the
// materials (cached per material) and swaps the originals back on release.
import { isDescendant } from './annotator.js';

const DIM = 0.22;

export function createFocus({ invalidate }) {
  const clones = new Map(); // original material -> darkened clone
  let swapped = []; // [{ mesh, orig, dim, color, emissive }]
  let targets = []; // [{ obj, instanceId? }]
  let root = null;

  function dimmed(m) {
    let d = clones.get(m);
    if (!d) {
      d = m.clone(); // colours are re-derived from the original on every apply()
      // highlights too, or glossy/sheened surfaces keep glowing at the rim
      if ('envMapIntensity' in d) d.envMapIntensity *= DIM;
      if ('emissiveIntensity' in d) d.emissiveIntensity *= DIM; // glowing cells would stay lit otherwise
      if (d.sheenColor) d.sheenColor.multiplyScalar(DIM);
      if ('specularIntensity' in d) d.specularIntensity *= DIM;
      if ('clearcoat' in d) d.clearcoat *= DIM;
      clones.set(m, d);
    }
    return d;
  }

  function restore() {
    for (const s of swapped) {
      if (s.mesh.material !== s.dim) continue; // someone else replaced it meanwhile
      // keep colour changes made while dimmed (e.g. a simulator recolouring a part)
      if (s.color && !s.dim.color.equals(s.color)) s.orig.color.copy(s.dim.color);
      if (s.emissive && !s.dim.emissive.equals(s.emissive)) s.orig.emissive.copy(s.dim.emissive);
      s.mesh.material = s.orig;
    }
    swapped = [];
  }

  function apply() {
    restore();
    if (!targets.length || !root) return;
    root.traverse((o) => {
      if (!o.isMesh || !o.material || Array.isArray(o.material) || o.material.isShaderMaterial) return;
      if (targets.some((t) => isDescendant(o, t.obj))) return;
      const dim = dimmed(o.material);
      dim.color?.copy(o.material.color).multiplyScalar(DIM);
      dim.emissive?.copy(o.material.emissive).multiplyScalar(DIM);
      swapped.push({ mesh: o, orig: o.material, dim, color: dim.color?.clone(), emissive: dim.emissive?.clone() });
      o.material = dim;
    });
  }

  return {
    get active() { return targets.length > 0; },
    /** Focus one target ({obj, instanceId?}) or a list of them inside `r`; null releases. */
    set(t, r) {
      const next = [].concat(t || []).filter((x) => x?.obj);
      if (!next.length && !targets.length) return false;
      targets = next;
      root = r || root;
      apply();
      invalidate();
      return true;
    },
    /** Re-apply after toggles/view changes alter what is in the scene. */
    refresh() { if (targets.length) { apply(); invalidate(); } },
  };
}
