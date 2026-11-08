"""Figure: target prefill. One forward pass over the L = 100 prompt
samples the anchor x100 and taps N_s = 5 hidden states, concatenated
on the last dim into [B, L, 5H].
Layer ids follow build_target_layer_ids(36, 5) = [1, 9, 17, 25, 33].
Render: ./render.sh prefill-clean 1300 700 (superseded by prefill.scene.py)
"""
import sys
from figstyle import *

f = Fig(1300, 700)
T = f.text

NL, TAPS = 36, [1, 9, 17, 25, 33]
SX0, SXW = 330, 230
TOP, PITCH, SLH = 196, 8, 5
sy = lambda i: TOP + (NL - 1 - i) * PITCH
scy = lambda i: sy(i) + SLH / 2
BOT = sy(0) + SLH
cx = SX0 + SXW / 2

# target stack
for i in range(NL):
    f.rect(SX0, sy(i), SXW, SLH, INK if i in TAPS else CTX, rx=1.5)
T(cx + 12, TOP - 12, 'Target model<tspan fill="#8b919c" font-weight="400" font-size="12.5">  36 layers</tspan>', 14, INK, 600)

# depth cue on the left
dx = SX0 - 22
f.arrow(dx, BOT, dx, TOP + 2, GREY, 1)
T(dx - 12, TOP + 10, "Deeper", 13.5, INK, 600, "end")
T(dx - 12, TOP + 29, "more contextual, polished", 12.5, INK2, 400, "end")
T(dx - 12, BOT - 22, "Shallower", 13.5, INK, 600, "end")
T(dx - 12, BOT - 3, "more local, lower level", 12.5, INK2, 400, "end")

# prompt in
PY = 528
n, cw, cg = 16, 11, 3
row_w = n * cw + (n - 1) * cg + 20
x = SX0 + (SXW - row_w) / 2
for k in range(n):
    if k == 8:
        for d in (-5, 0, 5):
            f.add(f'<circle cx="{x + 7 + d}" cy="{PY + 11}" r="1.4" fill="{GREY}"/>')
        x += 17
    f.rect(x, PY, cw, 22, CTX, rx=1.5)
    x += cw + cg
f.arrow(cx, PY - 6, cx, BOT + 8)
T(cx, PY + 46, f'Prompt {xsub(0, 15)} … {xsub(99, 15)}', 13.5, INK, 500, "middle")
T(cx, PY + 66, f'{var("L")} = 100 tokens, one forward pass', 13, INK2, 400, "middle")

# up: LM head -> anchor
f.arrow(cx, TOP - 4, cx, 164)
f.rect(cx - 58, 128, 116, 28, "#fff", INK, 1, rx=14)
T(cx, 146.5, "LM head, sample", 12, INK, 500, "middle")
f.arrow(cx, 126, cx, 104)
AW, AH = 76, 52
f.rect(cx - AW / 2, 50, AW, AH, INK, rx=5)
T(cx, 50 + AH / 2 + 6, xsub(100, 21), 21, "#fff", 400, "middle")
T(cx + AW / 2 + 16, 70, "Anchor", 14, INK, 600)
T(cx + AW / 2 + 16, 90, "sampled from the last position's logits", 13, INK2)

# taps -> concat block (staircase, no crossings)
CB_X, CB_Y, COL, CB_H = 640, 512, 64, 84
colx = lambda j: CB_X + j * COL
for j, li in enumerate(TAPS):
    vx = colx(j) + COL / 2
    y = scy(li)
    f.add(f'<circle cx="{SX0+SXW}" cy="{y}" r="2.3" fill="{INK}"/>')
    f.path(f"M{SX0+SXW},{y} H{vx-6} Q{vx},{y} {vx},{y+6} V{CB_Y-3}", INK, 1.1, arrow=True)
    T(SX0 + SXW + 8, y - 5, str(li), 10.5, INK, 500, "start", MONO)

for j, li in enumerate(TAPS):
    x0 = colx(j)
    f.rect(x0 + 0.5, CB_Y, COL - 1, CB_H, CTX)
    T(x0 + COL / 2, CB_Y + CB_H / 2 + 5, xsub(li, 17, "h"), 17, CTX_T, 400, "middle")
f.rect(CB_X, CB_Y, COL * 5, CB_H, "none", INK, 1, rx=4)

# dimension lines: L on the right, H and 5H below
rx_ = CB_X + COL * 5 + 12
f.path(f"M{rx_-4},{CB_Y} H{rx_} V{CB_Y+CB_H} H{rx_-4}", GREY, 1)
T(rx_ + 8, CB_Y + CB_H / 2 + 5, var("L"), 14, INK2)
by = CB_Y + CB_H + 12
f.path(f"M{colx(0)},{by-4} V{by} H{colx(5)} V{by-4}", GREY, 1)
T(CB_X + COL * 2.5, by + 20, f'5{var("H")}', 13, INK2, 400, "middle")
T(CB_X + COL * 2.5, by + 46, "[B, L, 5H]", 13, INK, 500, "middle", MONO)
T(CB_X + COL * 2.5, by + 66, "torch.cat(selected_states, dim=-1)", 12, GREY, 400, "middle", MONO)

# staircase annotation
ax = colx(4) + COL / 2 + 28
ay = scy(33)
T(ax, ay - 4, f'{var("N", "s")}= 5 tapped hidden states', 14, INK, 600)
T(ax, ay + 16, "outputs of layers 1, 9, 17, 25, 33,", 13, INK2)
T(ax, ay + 34, "spread evenly from shallow to deep", 13, INK2)
T(ax, ay + 58, f'EAGLE-3 taps {var("N", "s")}= 3', 12.5, GREY)

f.save(sys.argv[1])
