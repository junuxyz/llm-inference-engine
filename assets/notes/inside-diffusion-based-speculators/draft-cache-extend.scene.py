"""Excalidraw: extending the draft KV cache with the target hidden states from verification, read bottom-up.
Export: python3 excalidraw_export.py draft-cache-extend
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
CX0, CW = 40, 240
BX0, BW, BG = 300, 88, 10
bx = lambda k: BX0 + k * (BW + BG)
END = bx(7) + BW
H = 50
TY, HY = 130, 310                      # draft KV cache (top), target hidden (bottom)

s.text("T", 20, "Extending the draft KV cache", 30, INK, cx="auto")

# target hidden states from verification (bottom)
s.text("hl", HY + 2, "target hidden\nfrom verification", 16, MUTE, cx=CX0 + CW / 2)
notes = ["old anchor", "accepted", "accepted"]
for k in range(8):
    if k < 3:
        s.rect(f"h{k}", bx(k), HY, BW, H, G_S, G_F, str(100 + k), 16, G_S)
        s.text(f"n{k}", HY + H + 10, notes[k], 16, INK, cx=bx(k) + BW / 2)
    else:
        s.rect(f"h{k}", bx(k), HY, BW, H, MUTE, None, str(100 + k), 16, MUTE, dashed=True)
s.bracket("b_d", bx(3) + 2, END - 2, HY + H + 12, MUTE)
s.text("l_d", HY + H + 36, "rejected, not used", 16, MUTE, cx=(bx(3) + END) / 2)

# project + append
for k in range(3):
    s.arrow(f"a{k}", bx(k) + BW / 2, HY, 0, -(HY - TY - H), A_S)
s.text("pl", (TY + H + HY) / 2 - 12, "each draft layer projects K, V and appends", 18, A_T, x=bx(3) + 8)

# draft KV cache (top)
s.rect("dctx", CX0, TY, CW, H, K_S, K_F, "0  ...  99", 20, K_T)
for k in range(3):
    s.rect(f"d{k}", bx(k), TY, BW, H, K_S, K_S, str(100 + k), 16, "#ffffff")
s.text("dl", TY - 34, "draft KV cache, now 0 to 102", 18, K_T, cx=(CX0 + bx(2) + BW) / 2)


SCENE = s.S
