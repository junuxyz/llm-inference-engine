"""Excalidraw: target prefill. One forward pass samples the anchor token and collects
hidden states from N_s = 5 layers (layers 1, 9, 17, 25, 33 of 36), concatenated to [B, L, 5H].
Export: python3 excalidraw_export.py prefill
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
TX, TY, TW, TH = 120, 250, 220, 300      # target body
CXC = TX + TW / 2
TAPS = [1, 9, 17, 25, 33]
ty = lambda l: TY + TH - 26 - l / 35 * (TH - 52)

KX0, KW, KY, KH = 420, 72, TY + TH + 44, 66       # concat block
kc = lambda j: KX0 + j * KW + KW / 2
RIGHT = KX0 + 5 * KW
MID = (60 + RIGHT + 150) / 2

s.text("T", 6, "Target prefill", 30, INK, cx="auto")
s.text("E", 48, "one forward pass samples the anchor token and collects hidden states from 5 layers", 18, MUTE, cx="auto")

# anchor <- LM head <- target
s.rect("anc", CXC - 42, 100, 84, 52, DARK, DARK, "x100", 20, "#ffffff")
s.text("anl", 112, "anchor", 18, INK, x=CXC + 56)
s.arrow("a1", CXC, 178, 0, -24, G_S)
s.rect("lm", CXC - 70, 180, 140, 42, O_S, O_F, "LM head", 18, O_T)
s.arrow("a2", CXC, TY - 2, 0, -26, G_S)

# target body with tapped layers
s.rect("tgt", TX, TY, TW, TH, G_S, G_F)
s.text("tgl", TY + TH / 2 - 12, "target\n36 layers", 18, G_S, x=TX + 14)
for l in TAPS:
    y = ty(l)
    s.line(f"tap{l}", TX + 96, y, [[0, 0], [TW - 106, 0]], DARK, w=3)
    s.text(f"n{l}", y - 24, str(l), 16, DARK, cx=TX + TW - 22)

# depth cue
s.arrow("dep", TX - 26, TY + TH - 4, 0, -(TH - 8), MUTE, w=1)
s.text("deep", TY - 30, "deep", 16, MUTE, cx=TX - 26)
s.text("shal", TY + TH + 6, "shallow", 16, MUTE, cx=TX - 26)

# staircase taps -> concat columns (no crossings: lowest layer -> leftmost column)
for j, l in enumerate(TAPS):
    y = ty(l)
    s.line(f"st{l}", TX + TW, y, [[0, 0], [kc(j) - (TX + TW), 0], [kc(j) - (TX + TW), KY - 4 - y]], DARK, head=True)

for j, l in enumerate(TAPS):
    s.rect(f"h{l}", KX0 + j * KW, KY, KW, KH, G_S, G_F, f"h{l}", 18, G_S)
s.text("shape", KY + KH + 14, "[B, L, 5H]", 20, INK, cx=(KX0 + RIGHT) / 2)
s.text("cat", KY + KH + 42, "concat on the last dim", 16, MUTE, cx=(KX0 + RIGHT) / 2)

# tap annotation
s.text("tapA", ty(33) - 12, "5 selected layers", 20, INK, x=RIGHT + 24)
s.text("tapB", ty(33) + 16, "EAGLE-3 uses 3 layers", 16, MUTE, x=RIGHT + 24)

# prompt in
s.arrow("pin", CXC, TY + TH + 76, 0, -72, G_S)
s.text("pr", TY + TH + 82, "prompt, L = 100", 18, G_S, cx=CXC)


SCENE = s.S
