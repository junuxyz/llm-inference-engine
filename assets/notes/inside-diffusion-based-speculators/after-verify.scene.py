"""Excalidraw: the retained sequence after verification (2 accepted, continuation at 103).
Export: python3 excalidraw_export.py after-verify
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
Y, H = 120, 58
CX0, CW = 40, 320
BX0, BW, BG = 380, 84, 10
bx = lambda k: BX0 + k * (BW + BG)
END = bx(3) + BW

s.text("T", 20, "After verification", 30, INK, cx="auto")

s.text("i0", Y - 28, "0", 16, MUTE, cx=CX0 + 16)
s.text("i99", Y - 28, "99", 16, MUTE, cx=CX0 + CW - 18)
s.rect("ctx", CX0, Y, CW, H, G_S, G_F, "x0  ...  x99", 20, G_S)

cells = [("x100", DARK, DARK, "#ffffff", "anchor"),
         ("x101", A_S, A_S, "#ffffff", "accepted"),
         ("x102", A_S, A_S, "#ffffff", "accepted"),
         ("x103", DARK, DARK, "#ffffff", "continuation")]
for k, (lab, st, fi, tc, note) in enumerate(cells):
    s.text(f"i{100+k}", Y - 28, str(100 + k), 16, MUTE, cx=bx(k) + BW / 2)
    s.rect(f"c{k}", bx(k), Y, BW, H, st, fi, lab, 17, tc)
    s.text(f"n{k}", Y + H + 10, note, 16, A_T if note == "accepted" else MUTE, cx=bx(k) + BW / 2)

y2 = Y + H + 50
s.bracket("b_t", CX0 + 2, bx(2) + BW - 2, y2, G_S)
s.text("l_t", y2 + 24, "processed by the target, 0 to 102", 18, INK, cx=(CX0 + bx(2) + BW) / 2)
s.bracket("b_n", bx(3) + 2, END - 2, y2, DARK)
s.text("l_n", y2 + 24, "next anchor", 18, INK, cx=bx(3) + BW / 2)


SCENE = s.S
