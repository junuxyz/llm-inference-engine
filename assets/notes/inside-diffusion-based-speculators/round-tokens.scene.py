"""Excalidraw: one DFlash draft-verify iteration played out on the running example, read bottom-up.
The drafter (bottom) fills all 7 masks at once, the target (top) keeps d1 d2, rejects d3,
adds x103, and x103 anchors the next block. Cells change state in place (SVG animation);
the PNG is the verify frame.
Export: python3 excalidraw_export.py round-tokens
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exstyle import *

s = Scene()
CX0, CW = 40, 190                      # target context cell
BX0, BW, BG = CX0 + CW + 16, 54, 8     # block cells, positions 100..110
bx = lambda k: BX0 + k * (BW + BG)
NB = 11
END = bx(NB - 1) + BW
BEND = bx(7) + BW                      # end of the first block (107)
TY, TH = 90, 56                        # target
RY, RH = 228, 56                       # token row
DY, DH = 380, 56                       # drafter
KY = RY - 40                           # check marks

s.text("T", 20, "One iteration, token by token", 30, INK, cx="auto")

# models
s.rect("tgt", CX0, TY, BEND - CX0, TH, G_S, G_F, "target model", 20, G_S, sw=2)
s.rect("drf", BX0, DY, BEND - BX0, DH, A_S, A_F, "DFlash drafter", 20, A_T, sw=2)
s.arrow("c2t", CX0 + CW / 2, RY, 0, -(RY - TY - TH), G_S)
s.line("hid", CX0 + CW / 2, RY + RH, [[0, 0], [0, DY + DH / 2 - RY - RH], [BX0 - CX0 - CW / 2, DY + DH / 2 - RY - RH]],
       G_S, head=True)
for k in range(1, 8):
    s.arrow(f"up{k}", bx(k) + BW / 2, DY, 0, -(DY - RY - RH - 30), A_S)

# token row: context, then each position stacks the states it goes through
s.rect("ctx", CX0, RY, CW, RH, G_S, G_F, "x0 ... x99", 18, G_S)
for k in range(NB):
    s.text(f"pos{k}", RY + RH + 6, str(100 + k), 14, MUTE, cx=bx(k) + BW / 2)
cell = lambda id, k, st, fi, lab, sz, tc, **kw: s.rect(id, bx(k), RY, BW, RH, st, fi, lab, sz, tc, **kw)
cell("anc", 0, DARK, DARK, "x100", 15, "#ffffff")              # anchor, not yet through the target
cell("kept0", 0, G_S, G_F, "x100", 15, G_S)                    # now processed by the target
for k in range(1, 8):
    cell(f"m{k}", k, A_S, A_F, "MASK", 12, A_T)
    cell(f"d{k}", k, A_S, A_S, f"d{k}", 16, "#ffffff")
    if k <= 2:
        cell(f"kept{k}", k, G_S, G_F, f"d{k}", 16, G_S)
    elif k == 3:
        cell("rej3", k, RED, None, "d3", 16, RED)
    else:
        cell(f"rej{k}", k, MUTE, None, f"d{k}", 16, MUTE, dashed=True)
cell("nxt", 3, DARK, DARK, "x103", 15, "#ffffff")              # target's own token, next anchor
for k in range(4, NB):
    cell(f"nm{k}", k, A_S, A_F, "MASK", 12, A_T)
check(s, "ck1", bx(1) + BW / 2 - 9, KY)
check(s, "ck2", bx(2) + BW / 2 - 9, KY)
cross(s, "cx3", bx(3) + BW / 2 - 7, KY)

# step captions, swapped in place under the drafter
CY = DY + DH + 26
caps = ["Target prefill: x0 ... x99 in, anchor x100 out",
        "Draft preparation: anchor + 7 masks",
        "Parallel drafting: 7 proposals in one pass",
        "Target verification: d1 d2 pass, d3 fails",
        "Update and repeat: keep d1 d2, x103 is the next anchor"]
for i, c in enumerate(caps):
    s.text(f"cap{i}", CY, f"{i + 1}.  {c}", 20, INK, cx=(CX0 + END) / 2)

# timeline (seconds): the five steps of the text, Step 1 to Step 5
P = 16.0
T1, T2, T3, T4, T5 = 2.4, 4.6, 7.0, 10.6, 15.0     # starts of steps 2..5, end of step 5
LOOP = (T5 + 0.2, P)                   # fade back to the first frame before the loop restarts
groups = {
    "tgt":   ([(0, T1), (T3, T4 + 1.2), LOOP], 0.3, 1),
    "drf":   ([(T1, T3), (T4 + 2.2, T5)], 0.3, 1),
    "anc":   ([(0.8, T4)], 0.0, 1),
    "mask":  ([(T1, T2 + 0.6)], 0.0, 1),
    "up":    ([(T2, T3)], 0.0, 1),
    "d12":   ([(T2 + 0.6, T4)], 0.0, 1),
    "d3":    ([(T2 + 0.6, T3 + 2.2)], 0.0, 1),
    "rej3":  ([(T3 + 2.2, T4)], 0.0, 1),
    "drest": ([(T2 + 0.6, T3 + 2.8)], 0.0, 1),
    "rest":  ([(T3 + 2.8, T4)], 0.0, 1),
    "ck1":   ([(T3 + 0.8, T4)], 0.0, 1),
    "ck2":   ([(T3 + 1.5, T4)], 0.0, 1),
    "cx3":   ([(T3 + 2.2, T4)], 0.0, 1),
    "kept":  ([(T4, T5)], 0.0, 1),
    "nxt":   ([(T4 + 0.6, T5)], 0.0, 1),
    "nmask": ([(T4 + 2.2, T5)], 0.0, 1),
    "pnew":  ([(T4 + 2.2, T5)], 0.0, 1),
}
for i, (a, b) in enumerate([(0, T1), (T1, T2), (T2, T3), (T3, T4), (T4, T5)]):
    groups[f"cap{i}"] = ([(a, b)] + ([LOOP] if i == 0 else []), 0.0, 1)
tag(s, "drf", "drf"); tag(s, "tgt", "tgt"); tag(s, "up", "up*"); tag(s, "anc", "anc")
tag(s, "kept", "kept*"); tag(s, "mask", "m*"); tag(s, "d12", "d1", "d2"); tag(s, "d3", "d3")
tag(s, "rej3", "rej3"); tag(s, "drest", "d4", "d5", "d6", "d7"); tag(s, "rest", "rej4", "rej5", "rej6", "rej7")
tag(s, "ck1", "ck1"); tag(s, "ck2", "ck2"); tag(s, "cx3", "cx3*"); tag(s, "nxt", "nxt")
tag(s, "nmask", "nm*"); tag(s, "pnew", "pos8", "pos9", "pos10")
for i in range(5):
    tag(s, f"cap{i}", f"cap{i}")
ANIM_CSS = show_css(groups, P)
PNG_AT = T3 + 3.4                      # verification frame: checks, cross, rejected suffix

SCENE = s.S
