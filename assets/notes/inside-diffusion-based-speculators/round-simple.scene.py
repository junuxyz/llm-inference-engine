"""Excalidraw: simple DFlash round, read bottom-up.
Export: python3 excalidraw_export.py round-simple
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
CX, BW = 300, 220
LOOPX = 580

s.text("T", 20, "DFlash at a glance", 30, INK, cx="auto")

# accepted prefix (top)
AY, AH = 100, 40
A0 = CX - (7 * 28 - 6) / 2
for k in range(7):
    if k < 4:
        s.rect(f"ac{k}", A0 + k * 28, AY, 22, AH, G_S, G_F)
    else:
        s.rect(f"ac{k}", A0 + k * 28, AY, 22, AH, MUTE, None, dashed=True)
AEND = A0 + 7 * 28 - 6
s.text("al", AY + 9, "accepted prefix", 18, INK, x=A0 - 160)

# target verification
VY = 200
s.arrow("v2a", CX, VY, 0, -(VY - AY - AH), G_S)
s.rect("ver", CX - BW / 2, VY, BW, 60, G_S, G_F, "target verifies", 20, G_S, sw=2)

# proposals
PY = 320
s.arrow("p2v", CX, PY, 0, -(PY - VY - 60), A_S)
for k in range(7):
    s.rect(f"p{k}", A0 + k * 28, PY, 22, AH, A_S, A_S)
s.text("pl", PY + 9, "7 proposals", 18, A_T, x=A0 - 120)

# drafter
DY = 430
s.arrow("d2p", CX, DY, 0, -(DY - PY - AH), A_S)
s.rect("drf", CX - BW / 2, DY, BW, 64, A_S, A_F, "DFlash drafter", 20, A_T, sw=2)
s.text("bl", DY + 20, "anchor + masks", 18, A_T, x=CX - BW / 2 - 220)
s.arrow("b2d", CX - BW / 2 - 70, DY + 32, 60, 0, A_S)

# target model (bottom)
TY = 580
s.arrow("t2d", CX, TY, 0, -(TY - DY - 64), G_S)
s.text("hf", TY - 52, "hidden features", 18, MUTE, x=CX + 12)
s.rect("tgt", CX - BW / 2, TY, BW, 60, G_S, G_F, "target model", 20, G_S, sw=2)

# loop back
s.line("loop", AEND + 8, AY + AH / 2,
       [[0, 0], [LOOPX - AEND - 8, 0], [LOOPX - AEND - 8, TY + 30 - AY - AH / 2], [CX + BW / 2 - AEND - 8, TY + 30 - AY - AH / 2]],
       INK, head=True)
s.text("nr", 340, "next\nround", 18, INK, x=LOOPX + 12)

SCENE = s.S
