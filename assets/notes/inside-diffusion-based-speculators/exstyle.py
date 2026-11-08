"""Shared palette and skeleton helpers for the Excalidraw figures."""
INK = "#1e1e1e"
G_S, G_F = "#1971c2", "#d0ebff"                       # target side (blue)
K_S, K_F, K_T = "#e8590c", "#ffe8cc", "#d9480f"        # KV caches (orange)
O_S, O_F, O_T = "#6741d9", "#e5dbff", "#5f3dc4"        # operations: fc, attention, LM head (violet)
G_KV = K_F
A_S, A_T, A_F = "#2f9e44", "#2b8a3e", "#d3f9d8"        # draft side
MUTE = "#757575"
DARK = "#343a40"


class Scene:
    def __init__(self):
        self.S = []

    def rect(self, id, x, y, w, h, stroke, fill=None, label=None, size=20, color=None, dashed=False, sw=None):
        e = {"type": "rectangle", "id": id, "x": x, "y": y, "width": w, "height": h,
             "strokeColor": stroke, "roundness": {"type": 3}}
        if fill: e.update(backgroundColor=fill, fillStyle="solid")
        if dashed: e.update(strokeStyle="dashed", roughness=0)  # clean, even dashes
        if sw: e["strokeWidth"] = sw
        if label:
            e["label"] = {"text": label, "fontSize": size, **({"strokeColor": color} if color else {})}
        self.S.append(e)

    def line(self, id, x, y, pts, color, head=False, dashed=False, w=1.5):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        e = {"type": "arrow", "id": id, "x": x, "y": y, "width": max(xs) - min(xs), "height": max(ys) - min(ys),
             "points": pts, "strokeColor": color, "strokeWidth": w, "roundness": None,
             "endArrowhead": "arrow" if head else None, "startArrowhead": None}
        if dashed: e.update(strokeStyle="dashed", roughness=0)  # clean, even dashes
        self.S.append(e)

    def arrow(self, id, x, y, dx, dy, color, **kw):
        self.line(id, x, y, [[0, 0], [dx, dy]], color, head=kw.pop("head", True), **kw)

    def text(self, id, y, s, size, color, cx=None, x=None):
        e = {"type": "text", "id": id, "x": x if x is not None else cx, "y": y, "text": s,
             "fontSize": size, "strokeColor": color}
        if cx is not None and x is None:
            e["customData"] = {"cx": cx}
        self.S.append(e)

    def bracket(self, id, x0, x1, y, color, h=10):
        """Under-bracket: |___| opening upward, with a centre tick down."""
        self.line(id, x0, y, [[0, 0], [0, h], [x1 - x0, h], [x1 - x0, 0]], color)
        self.line(id + "t", (x0 + x1) / 2, y + h, [[0, 0], [0, 8]], color)

RED = "#e03131"


def check(s, id, x, y, color=A_S):
    """Hand-drawn check mark, 18x14, top-left at (x, y)."""
    s.line(id, x, y + 7, [[0, 0], [6, 7], [18, -7]], color, w=2.5)


def cross(s, id, x, y, color=RED):
    """Hand-drawn cross, 14x14, top-left at (x, y)."""
    s.line(id + "a", x, y, [[0, 0], [14, 14]], color, w=2.5)
    s.line(id + "b", x + 14, y, [[0, 0], [-14, 14]], color, w=2.5)


# ---- animation (SVG only; the PNG stays a static, fully drawn frame)
def tag(s, name, *ids):
    """Tag elements for animation; an id ending in '*' matches by prefix."""
    pre = [i[:-1] for i in ids if i.endswith("*")]
    exact = {i for i in ids if not i.endswith("*")}
    hit = 0
    for e in s.S:
        if e["id"] in exact or any(e["id"].startswith(p) for p in pre):
            e["customData"] = {**e.get("customData", {}), "anim": name}
            hit += 1
    assert hit, f"tag {name}: no element matched {ids}"


def reveal_css(stages, period=8.0, hold_until=None, lo=0.1, fade=0.35):
    """Build-up animation: each (name, t) fades in at t seconds, everything holds,
    then all fade back together and the loop restarts."""
    hold_until = hold_until or period - 1.0
    pc = lambda t: f"{100 * t / period:.2f}%"
    css = []
    for name, t in stages:
        css.append(
            f"@keyframes k-{name} {{ 0%, {pc(t)} {{ opacity: {lo}; }} {pc(t + fade)}, {pc(hold_until)} {{ opacity: 1; }} "
            f"{pc(hold_until + 0.6)}, 100% {{ opacity: {lo}; }} }}\n"
            f".a-{name} {{ animation: k-{name} {period}s ease-in-out infinite; }}")
    return "\n".join(css)


def show_css(groups, period, fade=0.3):
    """State animation: groups maps name -> (intervals, off, on). Each element group sits at
    opacity `off` and is at `on` during each (t0, t1) interval (seconds); t0 <= 0 means it
    starts the loop already on. Overlapping groups at different times make cells change state."""
    pc = lambda t: f"{100 * min(max(t, 0), period) / period:.2f}%"
    css = []
    for name, (iv, off, on) in groups.items():
        fr = []
        if iv[0][0] > 0: fr.append(("0%", off))
        for a, b in iv:
            if a <= 0: fr.append(("0%", on))
            else: fr += [(pc(a), off), (pc(a + fade), on)]
            if b >= period: fr.append(("100%", on))
            else: fr += [(pc(b), on), (pc(b + fade), off)]
        if fr[-1][0] != "100%": fr.append(("100%", off))
        body = " ".join(f"{p} {{ opacity: {o}; }}" for p, o in fr)
        css.append(f"@keyframes k-{name} {{ {body} }}\n.a-{name} {{ animation: k-{name} {period}s linear infinite; }}")
    return "\n".join(css)
