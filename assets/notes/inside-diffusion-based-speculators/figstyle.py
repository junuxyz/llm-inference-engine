"""Shared tokens and SVG helpers for the diffusion-speculators figures.

Approved style: monochrome base, one green accent for the draft side,
Inter labels, STIX Two italics for math, JetBrains Mono for code and shapes.
"""

SANS = "Inter, 'Helvetica Neue', Arial, sans-serif"
MONO = "'JetBrainsMonoNL Nerd Font', 'JetBrains Mono', Menlo, monospace"
MATH = "'STIX Two Text', 'Times New Roman', serif"

INK = "#15171c"
INK2 = "#454b56"
GREY = "#8b919c"
HAIR = "#b9bec6"
CTX = "#e4e6ea"      # target-side / processed
CTX_D = "#cdd1d8"
CTX_T = "#6d7380"
ACC = "#45a172"      # draft-side accent
ACC_TINT = "#eef8f2"
ACC_INK = "#2a7550"


class Fig:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.o = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
            '<defs>'
            f'<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0,1.2 L9,5 L0,8.8 z" fill="{INK}"/></marker>'
            f'<marker id="ahg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0,1.2 L9,5 L0,8.8 z" fill="{ACC}"/></marker>'
            f'<marker id="ahh" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0,1.2 L9,5 L0,8.8 z" fill="{GREY}"/></marker>'
            '</defs>',
            f'<rect width="{w}" height="{h}" fill="#fff"/>',
        ]

    def add(self, s):
        self.o.append(s)

    def text(self, x, y, s, size=13, fill=INK, weight=400, anchor="start", family=SANS, extra=""):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
                 f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" {extra}>{s}</text>')

    def rect(self, x, y, w, h, fill="none", stroke=None, sw=1, rx=0, extra=""):
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"{st} {extra}/>')

    def line(self, x1, y1, x2, y2, color=INK, w=1, extra=""):
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{w}" {extra}/>')

    def arrow(self, x1, y1, x2, y2, color=INK, w=1.1):
        m = {INK: "ah", ACC: "ahg", GREY: "ahh"}.get(color, "ah")
        self.line(x1, y1, x2, y2, color, w, f'marker-end="url(#{m})"')

    def path(self, d, color=INK, w=1.1, arrow=False, extra=""):
        m = {INK: "ah", ACC: "ahg", GREY: "ahh"}.get(color, "ah")
        me = f' marker-end="url(#{m})"' if arrow else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{w}"{me} {extra}/>')

    def save(self, path):
        open(path, "w").write("\n".join(self.o + ["</svg>"]))


def var(s, sub=None):
    r = f'<tspan font-family="{MATH}" font-style="italic" font-size="1.18em">{s}</tspan>'
    if sub is not None:
        r += (f'<tspan font-family="{MATH}" font-style="italic" font-size="0.8em" dy="3">{sub}</tspan>'
              f'<tspan dy="-3"> </tspan>')
    return r


def xsub(i, size, base="x"):
    return (f'<tspan font-family="{MATH}" font-style="italic" font-size="{size}">{base}</tspan>'
            f'<tspan font-family="{MATH}" font-size="{size*0.66:.1f}" dy="{size*0.28:.1f}">{i}</tspan>'
            f'<tspan dy="{-size*0.28:.1f}"></tspan>')
