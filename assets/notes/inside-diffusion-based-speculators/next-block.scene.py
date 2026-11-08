"""Excalidraw: the next draft block, anchor at 103 and masks at 104 to 110.
Export: python3 excalidraw_export.py next-block
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
Y, H = 120, 58
CX0, CW = 40, 420
BX0, BW, BG = 500, 66, 10
bx = lambda k: BX0 + k * (BW + BG)
END = bx(7) + BW

s.text("T", 20, "The next iteration", 30, INK, cx="auto")

s.text("i0", Y - 28, "0", 16, MUTE, cx=CX0 + 16)
s.text("i102", Y - 28, "102", 16, MUTE, cx=CX0 + CW - 22)
s.rect("ctx", CX0, Y, CW, H, G_S, G_F, "x0  ...  x102", 20, G_S)

for k in range(8):
    s.text(f"i{103+k}", Y - 28, str(103 + k), 16, INK if k == 0 else MUTE, cx=bx(k) + BW / 2)
    if k == 0:
        s.rect("anc", bx(k), Y, BW, H, DARK, DARK, "x103", 18, "#ffffff")
    else:
        s.rect(f"m{k}", bx(k), Y, BW, H, A_S, A_F, "MASK", 15, A_T)

y1 = Y + H + 12
s.bracket("b_c", CX0 + 2, CX0 + CW - 2, y1, G_S)
s.text("l_c", y1 + 26, "processed context", 18, INK, cx=CX0 + CW / 2)
s.bracket("b_b", bx(0) + 2, END - 2, y1, A_S)
s.text("l_b", y1 + 26, "next draft block", 18, A_T, cx=(bx(0) + END) / 2)


SCENE = s.S
