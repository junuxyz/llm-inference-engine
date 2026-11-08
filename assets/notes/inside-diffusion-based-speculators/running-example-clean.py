"""Running example figure: L = 100 context, T = 8 draft block.

Overview + detail: a to-scale strip of all 108 positions, with the tail
(97..107) magnified below. Render with:
  python3 running-example-clean.py running-example-clean.svg (superseded by running-example.scene.py)
then screenshot the SVG at 2x (headless Chrome).
"""
import sys

W, H = 1600, 452
SANS = "Inter, 'Helvetica Neue', Arial, sans-serif"
MONO = "'JetBrainsMonoNL Nerd Font', 'JetBrains Mono', Menlo, monospace"
MATH = "'STIX Two Text', 'Times New Roman', serif"

INK = "#15171c"
INK2 = "#454b56"
GREY = "#8b919c"
HAIR = "#b9bec6"
CTX = "#e4e6ea"      # processed context
CTX_T = "#6d7380"
ACC = "#45a172"      # drafted / unknown (green)
ACC_TINT = "#eef8f2"
ACC_INK = "#2a7550"   # text on green

o = []
add = o.append


def t(x, y, s, size=13, fill=INK, weight=400, anchor="start", family=SANS, extra=""):
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" {extra}>{s}</text>')


def var(s):
    return f'<tspan font-family="{MATH}" font-style="italic" font-size="1.18em">{s}</tspan>'


def xsub(i, size):
    return (f'<tspan font-family="{MATH}" font-style="italic" font-size="{size}">x</tspan>'
            f'<tspan font-family="{MATH}" font-size="{size*0.66:.1f}" dy="{size*0.28:.1f}">{i}</tspan>')


add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">')
add('<defs>'
    '<linearGradient id="fadeL" x1="0" x2="1" y1="0" y2="0">'
    '<stop offset="0" stop-color="#fff" stop-opacity="1"/><stop offset="1" stop-color="#fff" stop-opacity="0"/>'
    '</linearGradient>'
    '<linearGradient id="proj" x1="0" x2="0" y1="0" y2="1">'
    '<stop offset="0" stop-color="#15171c" stop-opacity="0.07"/><stop offset="1" stop-color="#15171c" stop-opacity="0.015"/>'
    '</linearGradient>'
    '</defs>')
add(f'<rect width="{W}" height="{H}" fill="#fff"/>')

# ---------------------------------------------------------------- overview strip
X0, SY, SH = 96, 92, 26
STEP, SW = 13, 10
N = 108
sx = lambda i: X0 + i * STEP

for i in range(N):
    x = sx(i)
    if i < 100:
        add(f'<rect x="{x}" y="{SY}" width="{SW}" height="{SH}" rx="1.5" fill="{CTX}"/>')
    elif i == 100:
        add(f'<rect x="{x}" y="{SY}" width="{SW}" height="{SH}" rx="1.5" fill="{INK}"/>')
    else:
        add(f'<rect x="{x+0.5}" y="{SY+0.5}" width="{SW-1}" height="{SH-1}" rx="1.5" fill="{ACC_TINT}" stroke="{ACC}" stroke-width="1"/>')


# brackets above the strip
def over(x0, x1, y, label, color=INK, tick=6):
    add(f'<path d="M{x0},{y+tick} V{y} H{x1} V{y+tick}" fill="none" stroke="{color}" stroke-width="1"/>')
    t((x0 + x1) / 2, y - 10, label, 15, color, 500, "middle")

over(sx(0), sx(99) + SW - 1.5, SY - 14, f'{var("L")} = 100  context tokens'.replace("  ", " "))
over(sx(100) + 1.5, sx(107) + SW, SY - 14, f'{var("T")} = 8', ACC)

# ---------------------------------------------------------------- detail row
DY, DH = 248, 66
DW, DG = 104, 10
first = 97
DX_END = sx(107) + SW
DX0 = DX_END - (N - first) * DW - (N - first - 1) * DG
dx = lambda i: DX0 + (i - first) * (DW + DG)

# zoom: outline the magnified span on the strip, hairlines down to the detail row
hx0, hx1 = sx(first) - 3, sx(107) + SW + 3
add(f'<rect x="{hx0}" y="{SY-4}" width="{hx1-hx0}" height="{SH+8}" rx="3" fill="none" stroke="{INK2}" stroke-width="1"/>')
p = f'M{hx0},{SY+SH+4} L{hx1},{SY+SH+4} L{dx(107)+DW},{DY-30} L{dx(first)},{DY-30} Z'
add(f'<path d="{p}" fill="{INK}" fill-opacity="0.02"/>')
add(f'<line x1="{hx0}" y1="{SY+SH+4}" x2="{dx(first)}" y2="{DY-30}" stroke="{HAIR}" stroke-width="1"/>')
add(f'<line x1="{hx1}" y1="{SY+SH+4}" x2="{dx(107)+DW}" y2="{DY-30}" stroke="{HAIR}" stroke-width="1"/>')

for i in range(first, N):
    x = dx(i)
    t(x + DW / 2, DY - 12, str(i), 11.5, INK if i >= 100 else GREY, 500 if i == 100 else 400, "middle", MONO)
    cy = DY + DH / 2
    if i < 100:
        add(f'<rect x="{x}" y="{DY}" width="{DW}" height="{DH}" rx="5" fill="{CTX}"/>')
        t(x + DW / 2, cy + 6, xsub(i, 22), 22, CTX_T, 400, "middle")
    elif i == 100:
        add(f'<rect x="{x}" y="{DY}" width="{DW}" height="{DH}" rx="5" fill="{INK}"/>')
        t(x + DW / 2, cy + 6, xsub(i, 22), 22, "#fff", 400, "middle")
    else:
        add(f'<rect x="{x+0.75}" y="{DY+0.75}" width="{DW-1.5}" height="{DH-1.5}" rx="5" fill="{ACC_TINT}" stroke="{ACC}" stroke-width="1.5"/>')
        t(x + DW / 2, cy + 4.5, "MASK", 12, ACC_INK, 600, "middle", SANS, 'letter-spacing="1.8"')

# fade the ghosted context into the page on the left
add(f'<rect x="{dx(first)-2}" y="{DY-30}" width="{DW*1.6}" height="{DH+32}" fill="url(#fadeL)"/>')

# context / draft boundary
bx = dx(100) - DG / 2
add(f'<line x1="{bx}" y1="{DY-34}" x2="{bx}" y2="{DY+DH+18}" stroke="{INK}" stroke-width="1" stroke-dasharray="2 3"/>')

# ---------------------------------------------------------------- annotations
AY = DY + DH + 30

# anchor: leader + text
ax = dx(100) + DW / 2
add(f'<line x1="{ax}" y1="{DY+DH+6}" x2="{ax}" y2="{AY+34}" stroke="{INK}" stroke-width="1"/>')
add(f'<circle cx="{ax}" cy="{DY+DH+6}" r="2.2" fill="{INK}"/>')
tx = ax - 12
t(tx, AY + 30, "Anchor", 14, INK, 600, "end")
t(tx, AY + 50, "already sampled by the target,", 13, INK2, 400, "end")
t(tx, AY + 68, "but not yet run through it", 13, INK2, 400, "end")

# masked span: bracket underneath, label centered
m0, m1 = dx(101), dx(107) + DW
mc = (m0 + m1) / 2
add(f'<path d="M{m0},{DY+DH+10} V{DY+DH+18} H{m1} V{DY+DH+10}" fill="none" stroke="{ACC}" stroke-width="1"/>')
add(f'<line x1="{mc}" y1="{DY+DH+18}" x2="{mc}" y2="{DY+DH+28}" stroke="{ACC}" stroke-width="1"/>')
t(mc, AY + 30, f'{var("D")} = {var("T")} − 1 = 7 masked positions', 14, INK, 600, "middle")
t(mc, AY + 50, "all predicted together in a single draft forward pass", 13, INK2, 400, "middle")

add('</svg>')
open(sys.argv[1], "w").write("\n".join(o))
