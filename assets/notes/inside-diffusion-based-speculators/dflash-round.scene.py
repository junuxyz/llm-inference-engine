"""Excalidraw: one complete DFlash round (prefill, draft, verify, loop), read bottom-up.
Export: python3 excalidraw_export.py dflash-round
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
CX, LX, RX = 450, 190, 680          # centre, left column, right column
LOOPX = 930

s.text("T", 40, "Inside one DFlash round", 30, INK, cx="auto")

# 1. target prefill
s.rect("tgt", CX - 140, 110, 280, 70, G_S, G_F, "target\nx0 ... x99", 20, G_S, sw=2)

# split: target KV cache (left) and tapped hidden states (right)
s.line("toL", CX - 90, 180, [[0, 0], [0, 35], [LX - (CX - 90), 35], [LX - (CX - 90), 70]], G_S, head=True)
s.line("toR", CX + 90, 180, [[0, 0], [0, 35], [RX - (CX + 90), 35], [RX - (CX + 90), 70]], A_S, head=True)
s.text("taps", 222, "5 hidden states", 16, A_T, x=RX + 12)

s.rect("tkv", LX - 100, 250, 200, 56, K_S, K_F, "target KV cache", 18, K_T)
s.rect("fuse", RX - 100, 250, 200, 56, O_S, O_F, "fc + norm", 18, O_T)

# 2. draft preparation
s.arrow("f2k", RX, 306, 0, 44, A_S)
s.rect("dkv", RX - 100, 350, 200, 56, K_S, K_F, "draft KV cache", 18, K_T)
s.arrow("inj", RX, 406, 0, 54, A_S)
s.text("injl", 420, "KV injection", 16, A_T, x=RX + 12)

# 3. parallel drafting
s.rect("drf", RX - 120, 460, 240, 80, A_S, A_F, "DFlash drafter\none forward pass", 20, A_T, sw=2)

BY, BH = 476, 48
s.rect("blk", 330, BY, 192, BH, A_S, A_F, "anchor + 7 masks", 16, A_T)
s.arrow("b2d", 522, BY + BH / 2, 36, 0, A_S)

# proposals
PY = 580
s.arrow("d2p", RX, 540, 0, 40, A_S)
s.rect("prop", RX - 96, PY, 192, BH, A_S, A_S, "7 proposals", 16, "#ffffff")

# 4. target verification
VY = 680
s.rect("ver", CX - 140, VY, 280, 70, G_S, G_F, "target verifies\n8 positions", 20, G_S, sw=2)
s.line("p2v", RX, PY + BH, [[0, 0], [0, VY + 35 - PY - BH], [CX + 140 - RX, VY + 35 - PY - BH]], A_S, head=True)
s.line("k2v", LX, 306, [[0, 0], [0, VY + 35 - 306], [CX - 140 - LX, VY + 35 - 306]], G_S, head=True)

# 5. update and repeat
RY, UH = 790, 64
s.arrow("v2r", CX, VY + 70, 0, RY - VY - 70, G_S)
s.rect("upd", CX - 140, RY, 280, UH, INK, None, "crop caches,\nnext anchor", 18, INK)
BH = UH
# loop back
REND = CX + 140 - 8
s.line("loop", REND + 8, RY + BH / 2,
       [[0, 0], [LOOPX - REND - 8, 0], [LOOPX - REND - 8, 145 - RY - BH / 2], [CX + 140 - REND - 8, 145 - RY - BH / 2]],
       INK, head=True)
s.text("nr", 470, "next\nround", 18, INK, x=LOOPX + 12)

# flip vertically so the round reads bottom-up (title stays on top)
C = 110 + 888
for e in s.S:
    if e["id"] == "T":
        continue
    if e["type"] == "rectangle":
        e["y"] = C - e["y"] - e["height"]
    elif e["type"] == "arrow":
        e["y"] = C - e["y"]
        e["points"] = [[px, -py] for px, py in e["points"]]
    elif e["type"] == "text":
        e["y"] = C - e["y"] - e["fontSize"] * 1.25 * (e["text"].count("\n") + 1)

# step badges, numbered as in the text (Step 1 to 5), on each box's top-left corner
box = {e["id"]: e for e in s.S if e["type"] == "rectangle"}
for n, bid in enumerate(["tgt", "blk", "drf", "ver", "upd"], 1):
    b = box[bid]
    s.S.append({"type": "ellipse", "id": f"st{n}", "x": b["x"] - 16, "y": b["y"] - 16, "width": 32, "height": 32,
                "strokeColor": INK, "backgroundColor": "#ffffff", "fillStyle": "solid", "strokeWidth": 1.5,
                "label": {"text": str(n), "fontSize": 16}})

SCENE = s.S
