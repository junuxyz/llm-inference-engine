"""Excalidraw: final block representations -> drop anchor -> LM head -> 7 proposals, read bottom-up.
Export: python3 excalidraw_export.py lm-head
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
X0, W, G = 100, 44, 8
bx = lambda k: X0 + k * (W + G)
END = bx(7) + W
LX = END + 24                          # shape labels
H = 40
PY, VY, VH, LY, SY, FY = 100, 190, 110, 360, 470, 590

s.text("T", 20, "From hidden states to proposals", 30, INK, cx="auto")

# final block representations [B, 8, H] (bottom)
for k in range(8):
    if k == 0:
        s.rect("f0", bx(0), FY, W, H, MUTE, None, dashed=True)
    else:
        s.rect(f"f{k}", bx(k), FY, W, H, A_S, A_F)
s.text("fl", FY + 8, "[B, 8, H]", 20, INK, x=LX)
s.text("drop", FY - 34, "anchor", 16, MUTE, cx=bx(0) + W / 2)
s.text("drop2", FY + H + 8, "dropped", 16, MUTE, cx=bx(0) + W / 2)

# [B, 7, H]
for k in range(1, 8):
    s.arrow(f"fa{k}", bx(k) + W / 2, FY, 0, -(FY - SY - H), A_S)
    s.rect(f"s{k}", bx(k), SY, W, H, A_S, A_F)
s.text("sl", SY + 8, "[B, 7, H]", 20, INK, x=LX)

# LM head
s.arrow("s2l", (bx(1) + END) / 2, SY, 0, -(SY - LY - 56), A_S)
s.rect("lm", bx(1), LY, END - bx(1), 56, O_S, O_F, "LM head", 20, O_T, sw=2)

# [B, 7, vocab]: one small distribution per position
bars = [[0.3, 0.9, 0.2, 0.4], [0.8, 0.3, 0.2, 0.1], [0.2, 0.3, 0.7, 0.3], [0.4, 0.2, 0.3, 0.9],
        [0.9, 0.5, 0.2, 0.2], [0.3, 0.8, 0.4, 0.2], [0.2, 0.2, 0.9, 0.4]]
for k in range(1, 8):
    s.arrow(f"la{k}", bx(k) + W / 2, LY, 0, -(LY - VY - VH), A_S)
    s.rect(f"v{k}", bx(k), VY, W, VH, A_S, A_F)
    for j, hgt in enumerate(bars[k - 1]):
        x = bx(k) + 9 + j * 9
        s.line(f"vb{k}_{j}", x, VY + VH - 10, [[0, 0], [0, -hgt * (VH - 24)]], A_S, w=4)
s.text("vl", VY + VH / 2 - 12, "[B, 7, vocab]", 20, INK, x=LX)

# proposals (top)
for k in range(1, 8):
    s.arrow(f"va{k}", bx(k) + W / 2, VY, 0, -(VY - PY - H), A_S)
    s.rect(f"p{k}", bx(k), PY, W, H, A_S, A_S, f"x{k}", 15, "#ffffff")
s.text("pl", PY + 8, "7 proposals", 20, A_T, x=LX)


SCENE = s.S
