"""Excalidraw: building the draft block input (noise_embedding) and denoising it, read bottom-up.
The anchor's token ID goes through the embedding table; positions 101..107 take the <MASK>
embedding from a buffer built once and reused. One draft forward pass predicts x1..x7.
Export: python3 excalidraw_export.py draft-block
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
BX0, BW, BG = 330, 66, 10
bx = lambda k: BX0 + k * (BW + BG)
mid = lambda k: bx(k) + BW / 2
END = bx(7) + BW
RX = END + 22
OY, OH = 116, 54                       # predictions
DY, DH = 226, 56                       # draft model
NY, NH = 340, 56                       # noise_embedding
MY, MH = 456, 50                       # <MASK> buffer
TY, TH = 452, 56                       # embedding lookup
AY, AH = 572, 46                       # anchor token ID

s.text("T", 20, "One draft block", 30, INK, cx="auto")

# predictions
for k in range(8):
    s.text(f"p{k}", OY - 26, str(100 + k), 14, MUTE, cx=mid(k))
    if k == 0:
        s.rect("known", bx(k), OY, BW, OH, MUTE, None, "known", 15, MUTE, dashed=True)
    else:
        s.rect(f"x{k}", bx(k), OY, BW, OH, A_S, A_S, f"x{k}", 18, "#ffffff")
    s.arrow(f"oa{k}", mid(k), DY, 0, -(DY - OY - OH), MUTE if k == 0 else A_S, dashed=k == 0)
s.text("lo", OY + 14, "predicted tokens", 18, MUTE, x=RX)

# draft model
s.rect("drf", BX0, DY, END - BX0, DH, A_S, A_F, "draft model, one forward pass", 20, A_T, sw=2)
s.arrow("nd", (BX0 + END) / 2, NY, 0, -(NY - DY - DH), A_S, w=2)

# noise_embedding [B, 8, H]
s.rect("n0", bx(0), NY, BW, NH, DARK, "#e9ecef", "e(x100)", 14, INK)
for k in range(1, 8):
    s.rect(f"n{k}", bx(k), NY, BW, NH, A_S, A_F, "e(MASK)", 12, A_T)
s.text("ln", NY + 4, "noise_embedding", 18, INK, x=RX)
s.text("ln2", NY + 28, "[B, 8, H]", 18, MUTE, x=RX)

# positions 101..107: the <MASK> embedding, from a buffer built once
s.rect("buf", bx(1), MY, END - bx(1), MH, MUTE, None, "<MASK> embedding, built once and reused", 16, MUTE, dashed=True)
for k in range(1, 8):
    s.arrow(f"ma{k}", mid(k), MY, 0, -(MY - NY - NH), A_S)

# position 100: the anchor's token ID through the embedding table
TX, TW = 60, 210
s.rect("emb", TX, TY, TW, TH, O_S, O_F, "embedding table", 18, O_T)
s.rect("tok", TX + TW / 2 - 40, AY, 80, AH, DARK, DARK, "x100", 16, "#ffffff")
s.text("lt", AY + AH + 8, "anchor token ID", 16, MUTE, cx=TX + TW / 2)
s.arrow("ta", TX + TW / 2, AY, 0, -(AY - TY - TH), DARK)
s.line("ea", TX + TW / 2, TY, [[0, 0], [0, NY + NH / 2 - TY], [bx(0) - TX - TW / 2 - 4, NY + NH / 2 - TY]], O_S, head=True)

SCENE = s.S
