"""Excalidraw: the running example, L = 100 context tokens and a T = 8 block.
Export: python3 excalidraw_export.py running-example
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
Y, H = 120, 58
CX0, CW = 40, 420                      # context bar
BX0, BW, BG = 500, 66, 10              # block cells
bx = lambda k: BX0 + k * (BW + BG)
END = bx(7) + BW
MID = (CX0 + END) / 2

s.text("T", 30, "Example: 100 tokens so far, drafting the next 8", 28, INK, cx="auto")

# context
s.text("i0", Y - 28, "0", 16, MUTE, cx=CX0 + 16)
s.text("i99", Y - 28, "99", 16, MUTE, cx=CX0 + CW - 18)
s.rect("ctx", CX0, Y, CW, H, G_S, G_F, "x0  ...  x99", 20, G_S)

# block
for k in range(8):
    s.text(f"i{100+k}", Y - 28, str(100 + k), 16, INK if k == 0 else MUTE, cx=bx(k) + BW / 2)
    if k == 0:
        s.rect("anc", bx(k), Y, BW, H, DARK, DARK, "x100", 18, "#ffffff")
    else:
        s.rect(f"m{k}", bx(k), Y, BW, H, A_S, A_F, "MASK", 15, A_T)

# brackets, level 1
y1 = Y + H + 12
s.bracket("b_a", bx(0) + 2, bx(0) + BW - 2, y1, DARK)
s.text("l_a", y1 + 26, "anchor", 18, INK, cx=bx(0) + BW / 2)
s.bracket("b_m", bx(1) + 2, END - 2, y1, A_S)
s.text("l_m", y1 + 26, "D = 7 masked positions", 18, A_T, cx=(bx(1) + END) / 2)

# brackets, level 2
y2 = y1 + 70
s.bracket("b_L", CX0 + 2, CX0 + CW - 2, y2, G_S)
s.text("l_L", y2 + 26, "L = 100", 24, INK, cx=CX0 + CW / 2)
s.bracket("b_T", bx(0) + 2, END - 2, y2, INK)
s.text("l_T", y2 + 26, "T = 8", 24, INK, cx=(bx(0) + END) / 2)

SCENE = s.S
