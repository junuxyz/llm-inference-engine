"""Excalidraw: the bidirectional block-attention pattern (every query sees every key).
Export: python3 excalidraw_export.py block-attention
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
CTX_X, CTX_W = 160, 120
B0, CW, CG = 296, 48, 6
col = lambda k: B0 + k * (CW + CG)
END = col(7) + CW
R0, RH, RG = 190, 40, 6
row = lambda r: R0 + r * (RH + RG)

s.text("T", 10, "Bidirectional block attention", 30, INK, cx="auto")
s.text("kv", 66, "keys / values", 18, MUTE, cx=(CTX_X + END) / 2)
s.text("gc", 112, "target context", 16, G_S, cx=CTX_X + CTX_W / 2)
s.text("gb", 112, "draft block", 16, A_T, cx=(col(0) + END) / 2)
s.text("hc", 150, "0 ... 99", 16, MUTE, cx=CTX_X + CTX_W / 2)
for k in range(8):
    s.text(f"h{k}", 150, str(100 + k), 16, MUTE, cx=col(k) + CW / 2)

s.text("q", row(3) + 30, "queries", 18, MUTE, cx=58)
for r in range(8):
    y = row(r)
    s.text(f"r{r}", y + 10, str(100 + r), 16, MUTE, cx=132)
    s.rect(f"c{r}", CTX_X, y, CTX_W, RH, G_S, G_F)
    for k in range(8):
        s.rect(f"b{r}_{k}", col(k), y, CW, RH, A_S, A_F)

s.text("cap", row(7) + RH + 22, "no causal mask inside the block", 18, INK, cx=(CTX_X + END) / 2)


SCENE = s.S
