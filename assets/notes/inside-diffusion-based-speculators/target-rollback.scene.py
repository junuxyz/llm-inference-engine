"""Excalidraw: target KV cache before and after rollback, read bottom-up.
Export: python3 excalidraw_export.py target-rollback
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
CX0, CW = 40, 240
BX0, BW, BG = 300, 52, 8
bx = lambda k: BX0 + k * (BW + BG)
END = bx(7) + BW
H = 50
AY, BY = 120, 280                      # after row (top), before row (bottom)

s.text("T", 20, "Target KV cache rollback", 30, INK, cx="auto")


def row(tag, y, keep):
    s.rect(tag + "ctx", CX0, y, CW, H, K_S, K_F, "0  ...  99", 20, K_T)
    for k in range(8):
        if k >= keep:
            s.rect(f"{tag}{k}", bx(k), y, BW, H, MUTE, None, dashed=True)
        elif k == 0:
            s.rect(f"{tag}{k}", bx(k), y, BW, H, K_S, K_F, "100", 15, K_T)
        else:
            s.rect(f"{tag}{k}", bx(k), y, BW, H, K_S, K_F, f"d{k}", 16, K_T)


# before (bottom)
row("b", BY, 8)
check(s, "ck1", bx(1) + BW / 2 - 9, BY + H + 12)
check(s, "ck2", bx(2) + BW / 2 - 9, BY + H + 12)
for k in range(3, 8):
    cross(s, f"x{k}", bx(k) + BW / 2 - 7, BY + H + 12, RED if k == 3 else MUTE)
s.text("lb", BY + 14, "before", 18, MUTE, x=END + 16)

# crop
s.arrow("crop", (bx(3) + END) / 2, BY, 0, -(BY - AY - H), INK)
s.text("cl", (AY + H + BY) / 2 - 12, "crop to length 103", 18, INK, x=(bx(3) + END) / 2 + 14)

# after (top)
row("a", AY, 3)
s.text("la", AY + 14, "after", 18, MUTE, x=END + 16)


SCENE = s.S
