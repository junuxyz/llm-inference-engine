"""Excalidraw: EAGLE-style sequential drafting vs DFlash parallel drafting, read bottom-up.
Export: python3 excalidraw_export.py seq-vs-parallel
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
BASE, TOP, TH = 640, 264, 44          # input row y, output row y, token box height

s.text("T", 100, "Sequential vs parallel drafting", 30, INK, cx="auto")

# ---- left: EAGLE-style, one draft step per token
L = 230
s.text("lt", 175, "EAGLE-style", 24, INK, cx=L)
s.text("ls", 211, "seven sequential draft steps", 16, MUTE, cx=L)
s.rect("lh", L - 100, BASE, 200, 52, G_S, G_F, "target hidden states", 16, G_S)
steps = [("x1", 556), ("x2", 480), ("x3", 404), ("x7", TOP)]
for name, y in steps:
    s.rect("l" + name, L - 70, y, 140, TH, A_S, A_F, "draft " + name, 18, A_T)
s.arrow("la0", L, BASE, 0, -(BASE - 556 - TH), A_S)
s.arrow("la1", L, 556, 0, -(556 - 480 - TH), A_S)
s.arrow("la2", L, 480, 0, -(480 - 404 - TH), A_S)
s.line("la3", L, 404, [[0, 0], [0, -22]], A_S)
s.text("ldots", 354, "...", 20, A_T, cx=L)
s.arrow("la4", L, TOP + TH + 30, 0, -30, A_S)

# ---- right: DFlash, one pass for the whole block
R = 705
s.text("rt", 175, "DFlash", 24, INK, cx=R)
s.text("rs", 211, "one draft forward pass", 16, MUTE, cx=R)
s.rect("rh", 500, BASE, 200, 52, G_S, G_F, "target hidden states", 16, G_S)
s.rect("anc", 730, BASE + 6, 40, 40, DARK, DARK)
for k in range(7):
    s.rect(f"m{k}", 774 + k * 20, BASE + 6, 16, 40, A_S, A_F)
s.text("al", BASE + 58, "anchor + 7 masks", 14, MUTE, cx=820)

DY, DH = 470, 70
s.rect("drf", R - 130, DY, 260, DH, A_S, A_F, "draft transformer", 20, A_T, sw=2)
s.arrow("h2d", 600, BASE, 0, -(BASE - DY - DH), G_S)
s.arrow("b2d", 820, BASE, 0, -(BASE - DY - DH), A_S)

CW, CG = 40, 10
C0 = R - (7 * CW + 6 * CG) / 2
for k in range(7):
    cx = C0 + k * (CW + CG) + CW / 2
    s.rect(f"x{k}", cx - CW / 2, TOP, CW, TH, A_S, A_F, f"x{k + 1}", 16, A_T)
    sx = R + (cx - R) * 0.55
    s.arrow(f"f{k}", sx, DY, cx - sx, -(DY - TOP - TH), A_S)

# animation: the left column drafts one token per step, the right block lands in one step
for i, ids in enumerate([("lx1", "la0"), ("lx2", "la1"), ("lx3", "la2"), ("la3", "ldots", "la4"), ("lx7",)]):
    tag(s, f"seq{i}", *ids)
tag(s, "par", "x*", "f*")
ANIM_CSS = reveal_css([(f"seq{i}", 1.0 + 0.9 * i) for i in range(5)] + [("par", 1.0)], period=8.5)

SCENE = s.S
