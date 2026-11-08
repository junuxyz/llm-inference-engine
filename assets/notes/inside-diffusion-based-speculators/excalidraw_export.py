"""Export an Excalidraw skeleton scene to <name>.excalidraw, <name>.svg and a
tightly cropped 2x <name>.png with Excalidraw's own exporter (0.18, Excalifont)
running in headless Chrome.

usage: python3 excalidraw_export.py <name>   (reads <name>.scene.py -> SCENE list)

Text elements default to Excalifont (fontFamily 5). A text element with
customData.cx is centered on that x using its measured width; cx='auto'
centers it on the horizontal extent of all other elements (use for titles).
"""
import html, json, os, re, runpy, subprocess, sys, tempfile

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
VER = "0.18.0"
EXC = f"https://esm.sh/@excalidraw/excalidraw@{VER}?deps=react@18.3.1,react-dom@18.3.1"
ASSETS = f"https://unpkg.com/@excalidraw/excalidraw@{VER}/dist/prod/"
PAD = 28
FONT = 5  # Excalifont

name = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
mod = runpy.run_path(os.path.join(here, f"{name}.scene.py"))
scene = mod["SCENE"]
ANIM_CSS = mod.get("ANIM_CSS")  # optional CSS animating elements tagged customData.anim
for e in scene:
    if e.get("type") == "text":
        e.setdefault("fontFamily", FONT)
    if isinstance(e.get("label"), dict):
        e["label"].setdefault("fontFamily", FONT)

ASCII = "".join(chr(c) for c in range(32, 127))
page = f"""<html><head></head><body><textarea id="svg"></textarea><textarea id="json"></textarea><pre id="err"></pre><pre id="stage"></pre>
<script>window.EXCALIDRAW_ASSET_PATH = "{ASSETS}";</script>
<script type="module">
try {{
  document.getElementById('stage').textContent='s0';
  const m = await import('{EXC}');
  const X = m.convertToExcalidrawElements ? m : m.default;
  const appState = {{ exportBackground: false, viewBackgroundColor: '#ffffff', exportWithDarkMode: false }};
  // 1) get Excalifont from Excalidraw itself and install it so text measures correctly
  document.getElementById('stage').textContent='s1';
  const probe = X.convertToExcalidrawElements([{{ type: 'text', id: 'p', x: 0, y: 0, text: {json.dumps(ASCII)}, fontSize: 20, fontFamily: {FONT} }}]);
  const psvg = await X.exportToSvg({{ elements: probe, appState, files: null }});
  document.getElementById('stage').textContent='s2';
  const css = [...psvg.querySelectorAll('style')].map(s => s.textContent).join('\\n');
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);
  document.getElementById('stage').textContent='s3';
  await Promise.race([document.fonts.load('20px Excalifont', {json.dumps(ASCII)}).then(() => document.fonts.ready), new Promise(r => setTimeout(r, 5000))]);
  if (!document.fonts.check('20px Excalifont')) throw new Error('Excalifont did not load');
  // 2) real scene
  document.getElementById('stage').textContent='s4';
  const els = X.convertToExcalidrawElements({json.dumps(scene)}, {{ regenerateIds: false }});
  for (const e of els) if (e.type === 'text' && e.customData && e.customData.cx !== undefined) e.x = e.customData.cx - e.width / 2;
  // customData.mm: mini-map elements drawn at a local origin; move them to the right of the
  // drawing, top-aligned with the first row under the title
  const mm = els.filter(e => e.customData && e.customData.mm);
  if (mm.length) {{
    let hi = -Infinity, top = Infinity;
    for (const e of els) {{
      if (mm.includes(e) || (e.customData && e.customData.cx === 'auto')) continue;
      if (e.type === 'text' && e.containerId) continue;
      const xs = e.points ? e.points.map(p => e.x + p[0]) : [e.x, e.x + e.width];
      const ys = e.points ? e.points.map(p => e.y + p[1]) : [e.y];
      hi = Math.max(hi, ...xs); top = Math.min(top, ...ys);
    }}
    let mlo = Infinity, mtop = Infinity;
    for (const e of mm) {{
      const xs = e.points ? e.points.map(p => e.x + p[0]) : [e.x];
      const ys = e.points ? e.points.map(p => e.y + p[1]) : [e.y];
      mlo = Math.min(mlo, ...xs); mtop = Math.min(mtop, ...ys);
    }}
    const dx = hi + 70 - mlo, dy = top - mtop;
    const ids = new Set(mm.map(e => e.id));
    for (const e of els) if (ids.has(e.id) || (e.containerId && ids.has(e.containerId))) {{ e.x += dx; e.y += dy; }}
  }}
  // customData.cx === 'auto': center on the horizontal extent of everything else
  const auto = els.filter(e => e.type === 'text' && e.customData && e.customData.cx === 'auto');
  if (auto.length) {{
    let lo = Infinity, hi = -Infinity;
    for (const e of els) {{
      if (auto.includes(e)) continue;
      if (e.points) for (const [px] of e.points) {{ lo = Math.min(lo, e.x + px); hi = Math.max(hi, e.x + px); }}
      else {{ lo = Math.min(lo, e.x); hi = Math.max(hi, e.x + e.width); }}
    }}
    for (const e of auto) e.x = (lo + hi) / 2 - e.width / 2;
  }}
  // customData.anim -> wrap the element (and its label) in <a href="#a-NAME"> so it can be found in the SVG
  const animOf = new Map(els.filter(e => e.customData && e.customData.anim).map(e => [e.id, e.customData.anim]));
  for (const e of els) {{ const a = animOf.get(e.id) || (e.containerId && animOf.get(e.containerId)); if (a) e.link = '#a-' + a; }}
  document.getElementById('stage').textContent='s5';
  const svg = await X.exportToSvg({{ elements: els, appState, files: null, exportPadding: {PAD} }});
  for (const e of els) if (e.link && e.link.startsWith('#a-')) e.link = null;
  document.getElementById('svg').textContent = svg.outerHTML;
  document.getElementById('json').textContent = X.serializeAsJSON(els, {{ viewBackgroundColor: '#ffffff' }}, {{}}, 'local');
}} catch (e) {{ document.getElementById('err').textContent = String(e && e.stack || e); }}
</script></body></html>"""

tmp = tempfile.mkdtemp()
p = os.path.join(tmp, "x.html")
open(p, "w").write(page)
dom = subprocess.run([CHROME, "--headless=new", "--virtual-time-budget=60000", "--dump-dom", "file://" + p],
                     capture_output=True, text=True).stdout
err = re.search(r'<pre id="err">(.*?)</pre>', dom, re.S).group(1)
if err.strip():
    sys.exit("export failed: " + html.unescape(err))
svg = html.unescape(re.search(r'<textarea id="svg">(.*?)</textarea>', dom, re.S).group(1))
js = html.unescape(re.search(r'<textarea id="json">(.*?)</textarea>', dom, re.S).group(1))
if not svg.strip():
    sys.exit("export produced no SVG, stalled at " + re.search(r'<pre id="stage">(.*?)</pre>', dom, re.S).group(1))
svg_out = svg
if ANIM_CSS:
    svg_out = re.sub(r'<a [^>]*href="#a-([\w-]+)"[^>]*>(.*?)</a>', r'<g class="a-\1">\2</g>', svg_out, flags=re.S)
    css = ANIM_CSS + "\n@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }"
    svg_out = svg_out.replace("<metadata></metadata>", f"<metadata></metadata><style>{css}</style>", 1)
open(os.path.join(here, f"{name}.svg"), "w").write(svg_out)
open(os.path.join(here, f"{name}.excalidraw"), "w").write(js)

W = int(round(float(re.search(r'width="([\d.]+)"', svg).group(1))))
H = int(round(float(re.search(r'height="([\d.]+)"', svg).group(1))))
wrap = os.path.join(tmp, "s.html")
PNG_AT = mod.get("PNG_AT")  # with ANIM_CSS: the PNG is this frame (seconds) of the animation
still = svg
if ANIM_CSS and PNG_AT is not None:
    still = svg_out.replace("</style>", f"\n* {{ animation-play-state: paused !important; animation-delay: -{PNG_AT}s !important; }}</style>", 1)
open(wrap, "w").write(f'<html><body style="margin:0;background:transparent">{still}</body></html>')
png = os.path.join(here, f"{name}.png")
subprocess.run([CHROME, "--headless=new", "--hide-scrollbars", "--default-background-color=00000000", "--force-device-scale-factor=2",
                "--virtual-time-budget=15000", f"--window-size={W},{H}", f"--screenshot={png}", "file://" + wrap],
               capture_output=True)
for f in (png, os.path.join(here, f"{name}.svg"), os.path.join(here, f"{name}.excalidraw")):
    subprocess.run(["xattr", "-d", "com.apple.quarantine", f], capture_output=True)
print(f"{name}: {W}x{H} (png {2*W}x{2*H})")
