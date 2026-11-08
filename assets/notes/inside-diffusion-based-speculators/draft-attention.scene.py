"""Excalidraw: Q, K, V projection in a draft layer, read bottom-up.
Queries come only from the 8 block positions; keys and values come from the 100 target-context
positions (target_hidden) plus the 8 block positions, 108 in total.
Export: python3 excalidraw_export.py draft-attention
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
CX0, CW = 130, 300                     # target context
BX0, BW, BG = 470, 52, 8               # block positions 100..107
bx = lambda k: BX0 + k * (BW + BG)
END = bx(7) + BW
RX = END + 24
QY, KY, VY, RH = 100, 172, 244, 50     # projected rows
IY, IH = 420, 56                       # inputs

s.text("T", 20, "Draft Q, K, V projection", 30, INK, cx="auto")


def row(tag, y, letter, ctx, right):
    s.text(tag + "L", y + 10, letter, 26, O_T, cx=80)
    if ctx:
        s.rect(tag + "c", CX0, y, CW, RH, G_S, G_F, "0 ... 99", 18, G_S)
    else:
        s.rect(tag + "c", CX0, y, CW, RH, MUTE, None, "no queries", 16, MUTE, dashed=True)
    for k in range(8):
        s.rect(f"{tag}{k}", bx(k), y, BW, RH, A_S, A_F)
    s.text(tag + "R", y + 13, right, 18, INK, x=RX)


row("q", QY, "Q", False, "8 queries")
row("k", KY, "K", True, "108 keys")
row("v", VY, "V", True, "108 values")

# inputs and projections
s.rect("ctx", CX0, IY, CW, IH, G_S, G_F, "target_hidden  0 ... 99", 18, G_S, sw=2)
for k in range(8):
    if k == 0:
        s.rect("anc", bx(k), IY, BW, IH, DARK, DARK, "100", 15, "#ffffff")
    else:
        s.rect(f"m{k}", bx(k), IY, BW, IH, A_S, A_F, "MASK", 12, A_T)
s.text("lc", IY + IH + 10, "target context", 18, G_S, cx=CX0 + CW / 2)
s.text("lb", IY + IH + 10, "draft block", 18, A_T, cx=(BX0 + END) / 2)

GAP = IY - VY - RH
s.arrow("pc", CX0 + CW / 2, IY, 0, -GAP, G_S, w=2)
s.text("wc", VY + RH + GAP / 2 - 13, "W_k, W_v", 20, O_T, x=CX0 + CW / 2 + 14)
s.arrow("pb", (BX0 + END) / 2, IY, 0, -GAP, A_S, w=2)
s.text("wb", VY + RH + GAP / 2 - 13, "W_q, W_k, W_v", 20, O_T, x=(BX0 + END) / 2 + 14)

SCENE = s.S
