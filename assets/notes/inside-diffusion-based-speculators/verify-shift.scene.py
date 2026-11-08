"""Excalidraw: target verification in two stages, read bottom-up.
1 compute: one target pass over x100 d1..d7 gives 8 distributions (predicting 101..108).
2 compare: for each proposal, target p(d) against draft q(d); d1 d2 pass, d3 fails, checking stops,
  and the target's own x103 replaces d3. The bonus distribution is unused in this example.
SVG animates the comparison left to right; the PNG is the final frame.
Export: python3 excalidraw_export.py verify-shift
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
BX0, BW, STEP = 260, 70, 84
col = lambda k: BX0 + k * STEP
mid = lambda k: col(k) + BW / 2
END = col(7) + BW
RX = END + 22                          # right-hand row labels
XY = 96                                # replacement token
MY = 160                               # check marks
CY, CH = 200, 84                       # compare panels
DIV = 312                              # divider between the two stages
DY, DH = 352, 60                       # distributions
TY, TH = 470, 60                       # target
IY, IH = 580, 50                       # input
FADE = 30


def faded(n0):
    for e in s.S[n0:]:
        e["opacity"] = FADE


def badge(id, x, y, n, word):
    s.S.append({"type": "ellipse", "id": id, "x": x, "y": y, "width": 32, "height": 32, "strokeColor": INK,
                "backgroundColor": "#ffffff", "fillStyle": "solid", "strokeWidth": 1.5,
                "label": {"text": str(n), "fontSize": 16}})
    s.text(id + "w", y + 3, word, 20, INK, x=x + 42)


s.text("T", 20, "Verification: compute, then compare", 30, INK, cx="auto")

# ---- 1. compute
badge("b1", 40, DY + 14, 1, "compute")
for k in range(8):
    if k == 0:
        s.rect("in0", col(k), IY, BW, IH, DARK, DARK, "x100", 16, "#ffffff")
    else:
        s.rect(f"in{k}", col(k), IY, BW, IH, A_S, A_S, f"d{k}", 18, "#ffffff")
    s.text(f"pi{k}", IY + IH + 8, str(100 + k), 14, MUTE, cx=mid(k))
    s.arrow(f"ia{k}", mid(k), IY, 0, -(IY - TY - TH), G_S)
s.text("li", IY + 13, "input", 18, MUTE, x=RX)
s.rect("tgt", col(0), TY, END - col(0), TH, G_S, G_F, "target model, one pass", 20, G_S, sw=2)
s.rect("kv", 40, TY + 6, 170, TH - 12, K_S, K_F, "KV cache 0 to 99", 16, K_T)
s.arrow("kva", 212, TY + TH / 2, col(0) - 216, 0, K_S)

BARS = [[10, 16, 36, 12], [30, 14, 10, 20], [12, 36, 18, 8], [22, 10, 30, 16],
        [8, 20, 14, 34], [34, 16, 10, 14], [14, 28, 20, 10], [18, 34, 12, 8]]
for k in range(8):
    s.arrow(f"da{k}", mid(k), TY, 0, -(TY - DY - DH), G_S)
    s.rect(f"dist{k}", col(k), DY, BW, DH, G_S, G_F)
    for b, h in enumerate(BARS[k]):
        s.line(f"db{k}_{b}", col(k) + 17 + b * 12, DY + DH - 10, [[0, 0], [0, -h]], G_S, w=5)
    s.text(f"pp{k}", DY - 24, str(101 + k), 14, MUTE, cx=mid(k))
s.text("ld", DY + 6, "8 target distributions,", 18, MUTE, x=RX)
s.text("ld2", DY + 30, "predicting 101 to 108", 18, MUTE, x=RX)

s.line("div", 40, DIV, [[0, 0], [RX + 200 - 40, 0]], "#ced4da", dashed=True, w=1)

# ---- 2. compare: p(d_i) (blue) against q(d_i) (green) for each proposal
badge("b2", 40, CY + 26, 2, "compare")
PQ = [(0.72, 0.50), (0.60, 0.58), (0.14, 0.62), (0.40, 0.55), (0.66, 0.30), (0.25, 0.48), (0.50, 0.45)]
for i, (p, q) in enumerate(PQ):
    n0 = len(s.S)
    x = col(i)
    s.rect(f"cp{i}", x, CY, BW, CH, MUTE, None)
    base = CY + CH - 26
    s.line(f"cbp{i}", x + 22, base, [[0, 0], [0, -48 * p]], G_S, w=10)
    s.line(f"cbq{i}", x + 48, base, [[0, 0], [0, -48 * q]], A_S, w=10)
    s.text(f"cl{i}", CY + CH - 22, f"d{i + 1}", 15, INK, cx=x + BW / 2)
    if i >= 3:
        faded(n0)                      # never checked: verification stopped at d3
n0 = len(s.S)
s.rect("cpb", col(7), CY, BW, CH, MUTE, None, "bonus", 15, MUTE, dashed=True)
faded(n0)
s.text("lp", CY + 14, "target p(d)", 18, G_S, x=RX)
s.text("lq", CY + 40, "draft q(d)", 18, A_T, x=RX)

check(s, "ck0", mid(0) - 9, MY)
check(s, "ck1", mid(1) - 9, MY)
cross(s, "cx2", mid(2) - 7, MY)
s.rect("x103", col(2), XY, BW, 40, DARK, DARK, "x103", 16, "#ffffff")
s.text("lx", XY + 9, "sampled from [p - q]+", 16, MUTE, x=col(3) + 4)

# ---- animation: compute, then check the proposals left to right and stop at the first rejection
P = 11.0
END_T = P - 0.8
on = lambda t: ([(t, END_T)], 0.0, 1)
seq = {"dists": on(0.6),
       "c0": on(1.8), "m0": on(2.4),
       "c1": on(3.2), "m1": on(3.8),
       "c2": on(4.6), "m2": on(5.2),
       "x103": on(6.0),
       "rest": on(6.8)}
tag(s, "dists", "da*", "dist*", "db*", "pp*", "ld", "ld2")
tag(s, "c0", "cp0", "cbp0", "cbq0", "cl0"); tag(s, "m0", "ck0")
tag(s, "c1", "cp1", "cbp1", "cbq1", "cl1"); tag(s, "m1", "ck1")
tag(s, "c2", "cp2", "cbp2", "cbq2", "cl2"); tag(s, "m2", "cx2*")
tag(s, "x103", "x103", "lx")
tag(s, "rest", *[f"{p}{i}" for i in range(3, 7) for p in ("cp", "cbp", "cbq", "cl")], "cpb")
ANIM_CSS = show_css(seq, P)
PNG_AT = END_T - 0.5                   # everything shown

SCENE = s.S
