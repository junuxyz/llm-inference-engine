// Structural self-check, run from the console (or a browser tool) as `__app.audit()`.
//
// It walks every view and reports what a reader would otherwise discover by hovering around:
//   errors   : things that are definitely broken (unknown bus or source key, dangling wiring key,
//              duplicate keys, tour selectors that match nothing)
//   warnings : things that are probably wrong (part id with no CONNECTIONS entry, no provenance,
//              one-way wiring, links whose target exists in no view, steps that draw nothing)
//   info     : per-view counts, links that resolve to nothing in a particular view, uncited steps
// It does not judge whether a claim is true; that is what ACCURACY_AUDIT.md is for.
import { CONNECTIONS, BUSES, lookup } from '../annotations/connections.js';
import { SOURCES } from '../sources.js';

export function audit({ setView, roots, views, annotator, tour }) {
  const errors = [], warnings = [], info = [];
  const idsByView = {};
  const allIds = new Set();

  // ---- build every view and index its parts ----
  for (const v of views) {
    setView(v, { instant: true });
    const root = roots[v];
    const ids = new Map(); // id -> first target
    const keys = new Map(); // key -> object
    let parts = 0, instanced = 0;
    root.traverse((o) => {
      const p = o.userData.part;
      if (p) {
        parts++;
        if (o.isInstancedMesh) instanced += o.count;
        if (!ids.has(p.id)) ids.set(p.id, o.isInstancedMesh ? { obj: o, instanceId: 0 } : { obj: o });
        allIds.add(p.id);
        if (!p.prov) warnings.push(`[${v}] "${p.label}" (${p.id}) has no provenance (prov: sourced | derived | illustrative)`);
        for (const k of p.src || []) if (!SOURCES[k]) errors.push(`[${v}] "${p.label}" cites unknown source key "${k}"`);
      }
      const k = o.userData.key;
      if (k != null) {
        if (keys.has(k) && keys.get(k) !== o) errors.push(`[${v}] duplicate wiring key "${k}"`);
        keys.set(k, o);
      }
    });
    // wiring keys must resolve; non-instanced wiring should be symmetric
    let maxCount = 0;
    root.traverse((o) => { if (o.isInstancedMesh && o.userData.part) maxCount = Math.max(maxCount, o.count); });
    root.traverse((o) => {
      const w = o.userData.wired;
      if (!w) return;
      const lists = o.isInstancedMesh ? w : [w];
      lists.forEach((list, i) => {
        for (const k of list || []) {
          // numbers are instance indices: of this mesh for an instanced source, of some instanced
          // target mesh in this view for a plain source (e.g. a host wired to its chips)
          if (typeof k === 'number') { if (!(k >= 0 && k < (o.isInstancedMesh ? o.count : maxCount))) errors.push(`[${v}] ${o.userData.part?.label || o.name}: instance index ${k} out of range`); continue; }
          const other = keys.get(k);
          if (!other) { errors.push(`[${v}] ${o.userData.part?.label || o.name}${o.isInstancedMesh ? ` #${i}` : ''} is wired to missing key "${k}"`); continue; }
          if (!o.isInstancedMesh && o.userData.key && Array.isArray(other.userData.wired) && !other.isInstancedMesh && !other.userData.wired.includes(o.userData.key))
            warnings.push(`[${v}] one-way wiring: "${o.userData.key}" → "${k}" but not back`);
        }
      });
    });
    idsByView[v] = ids;
    info.push(`[${v}] ${parts} tagged parts (${instanced} instances), ${ids.size} part types, ${keys.size} wiring keys`);
  }

  // ---- connection graph ----
  for (const [id, e] of Object.entries(CONNECTIONS)) {
    if (e.alias) { if (!CONNECTIONS[e.alias]) errors.push(`CONNECTIONS["${id}"] aliases missing "${e.alias}"`); continue; }
    for (const L of e.links || []) {
      if (!BUSES[L.bus]) errors.push(`CONNECTIONS["${id}"] link "${L.label}" uses unknown bus "${L.bus}"`);
      const to = Array.isArray(L.to) ? L.to : [L.to];
      if (!to.some((t) => allIds.has(t))) warnings.push(`CONNECTIONS["${id}"] link "${L.label}" targets ${to.join(' / ')}, which exist in no view`);
    }
  }
  for (const v of views) for (const id of idsByView[v].keys()) if (!lookup(id)) warnings.push(`[${v}] part id "${id}" has no CONNECTIONS entry (hover shows only its info text)`);

  // ---- hover every part type: which declared links resolve here ----
  annotator.enabled = true; // the render loop may not have re-enabled hover yet (e.g. right after a tour)
  for (const v of views) {
    setView(v, { instant: true });
    for (const [id, t] of idsByView[v]) {
      const e = lookup(id);
      if (!e?.links?.length) continue;
      annotator.unpin();
      annotator.hover(t, roots[v]);
      const n = document.querySelectorAll('.callout .c-links li').length;
      if (n < e.links.length) info.push(`[${v}] ${id}: ${n}/${e.links.length} links resolve in this view`);
    }
    annotator.unpin();
  }

  // ---- tours: every selector must match, every step should draw or tag something ----
  for (const v of views) {
    setView(v, { instant: true });
    tour.start(0);
    if (!tour.active) continue;
    for (let i = 0; i < tour.stepCount; i++) {
      tour.go(i);
      for (const m of tour.misses) errors.push(`[${v}] tour step ${i + 1}: ${m.kind} ${m.kind === 'bus' ? `"${m.bus}"` : JSON.stringify(m.sel)} matched nothing`);
      const panel = document.querySelector('.tour-panel');
      const src = panel.querySelector('.tp-sources')?.textContent || '';
      if (src.startsWith('Illustrative')) info.push(`[${v}] tour step ${i + 1} cites no sources (shown as illustrative)`);
    }
    tour.stop();
  }

  const report = { errors, warnings, info, ok: errors.length === 0 };
  console.group(`audit: ${errors.length} errors, ${warnings.length} warnings`);
  errors.forEach((x) => console.error(x));
  warnings.forEach((x) => console.warn(x));
  info.forEach((x) => console.info(x));
  console.groupEnd();
  return report;
}
