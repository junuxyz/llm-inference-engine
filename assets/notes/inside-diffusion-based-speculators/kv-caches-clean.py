"""Figure: the two KV caches after prefill.
Left: target KV cache, K/V from each target layer's own hidden state.
Right: draft KV cache, every draft layer's k_proj/v_proj applied to the
same fused target features (fc + RMSNorm of [B, L, 5H]).
Render: ./render.sh kv-caches-clean 1560 610 (superseded by the Excalidraw version, kv-caches.scene.py)
"""
import sys
from figstyle import *

f = Fig(1560, 610)
T = f.text

TOP, BOTY = 116, 401
YM = (TOP + BOTY) / 2

# ------------------------------------------------------------ target side
NL, PITCH, SLH = 36, 8, 5
SX0, SXW = 120, 220
sy = lambda i: TOP + (NL - 1 - i) * PITCH
for i in range(NL):
    f.rect(SX0, sy(i), SXW, SLH, CTX, rx=1.5)
    f.rect(SX0 + SXW + 16, sy(i), 34, SLH, CTX_D, rx=1.2)
    f.rect(SX0 + SXW + 54, sy(i), 34, SLH, CTX_D, rx=1.2)
T(SX0, TOP - 14, 'Target model<tspan fill="#8b919c" font-weight="400" font-size="12.5">  36 layers</tspan>', 14, INK, 600)
T(SX0 + SXW + 33, TOP - 12, var("K"), 13, INK2, 400, "middle")
T(SX0 + SXW + 71, TOP - 12, var("V"), 13, INK2, 400, "middle")
# one layer called out: own hidden state -> own W_K, W_V
ly = sy(20) + SLH / 2
f.rect(SX0 - 3, sy(20) - 3, SXW + 94, SLH + 6, "none", INK, 1, rx=3)
f.line(SX0 + SXW + 94, ly, SX0 + SXW + 120, ly, INK, 1)
T(SX0 + SXW + 128, ly - 4, f'layer {var("ℓ")}', 13, INK, 600)
T(SX0 + SXW + 128, ly + 15, "projects its own", 12.5, INK2)
T(SX0 + SXW + 128, ly + 32, "hidden state", 12.5, INK2)

cx = SX0 + SXW / 2
f.arrow(cx, BOTY + 40, cx, BOTY + 8)
T(cx, BOTY + 60, f'Prompt {xsub(0, 14)} … {xsub(99, 14)}', 12.5, INK2, 400, "middle")

AY = 506
T(SX0, AY, "Target KV cache", 15, INK, 600)
T(SX0, AY + 22, "the usual autoregressive cache: every target layer", 13, INK2)
T(SX0, AY + 40, "projects its own hidden state, positions 0 to 99", 13, INK2)
T(SX0, AY + 64, "used throughout the target's decoding and verification", 12.5, GREY)

# divider
f.line(612, 70, 612, 590, "#e6e8ec", 1)

# ------------------------------------------------------------ draft side
# concat block from prefill
CX0, CCOL, CH = 670, 24, 64
for j in range(5):
    f.rect(CX0 + j * CCOL + 0.5, YM - CH / 2, CCOL - 1, CH, CTX)
f.rect(CX0, YM - CH / 2, CCOL * 5, CH, "none", INK, 1, rx=3)
ccx = CX0 + CCOL * 2.5
T(ccx, YM + CH / 2 + 24, "[B, L, 5H]", 12.5, INK, 500, "middle", MONO)
T(ccx, YM + CH / 2 + 43, "from prefill", 12, GREY, 400, "middle")

# fc + RMSNorm
f.arrow(CX0 + CCOL * 5 + 6, YM, 832, YM)
FX, FW, FH = 836, 118, 50
f.rect(FX, YM - FH / 2, FW, FH, "#fff", ACC, 1.4, rx=6)
T(FX + FW / 2, YM - 4, "fc + RMSNorm", 13, ACC_INK, 600, "middle")
T(FX + FW / 2, YM + 14, "5H → H", 11.5, INK2, 400, "middle", MONO)
f.arrow(FX + FW, YM, 1000, YM, ACC)

# fused features
UX, UW = 1004, 40
f.rect(UX, YM - CH / 2, UW, CH, ACC_TINT, ACC, 1.4, rx=4)
T(UX + UW / 2, YM + CH / 2 + 24, "[B, L, H]", 12.5, INK, 500, "middle", MONO)
T(UX + UW / 2, YM + CH / 2 + 43, "target_hidden", 12, GREY, 400, "middle", MONO)

# bus to every draft layer
NR, RH = 5, 44
rpitch = (BOTY - TOP - RH) / (NR - 1)
ry = lambda r: TOP + r * rpitch          # row top, r = 0 is top (deepest)
BX = 1080
f.line(UX + UW, YM, BX, YM, ACC, 1.2)
f.line(BX, ry(0) + RH / 2, BX, ry(NR - 1) + RH / 2, ACC, 1.2)
f.add(f'<circle cx="{BX}" cy="{YM}" r="2.6" fill="{ACC}"/>')

DX, DW = 1108, 214
for r in range(NR):
    li = NR - 1 - r
    y0 = ry(r)
    yc = y0 + RH / 2
    f.arrow(BX, yc, DX - 4, yc, ACC)
    f.rect(DX, y0, DW, RH, "#fff", ACC, 1.2, rx=6)
    T(DX + 14, yc + 4.5, f"layer {li}", 13, ACC_INK, 600)
    T(DX + DW - 14, yc + 4, "k_proj, v_proj", 11.5, GREY, 400, "end", MONO)
    f.arrow(DX + DW, yc, DX + DW + 26, yc, ACC)
    kx = DX + DW + 30
    f.rect(kx, y0, 54, RH, ACC_TINT, ACC, 1, rx=4)
    f.rect(kx + 60, y0, 54, RH, ACC_TINT, ACC, 1, rx=4)
    T(kx + 27, yc + 6, xsub(li, 16, "K"), 16, ACC_INK, 400, "middle")
    T(kx + 87, yc + 6, xsub(li, 16, "V"), 16, ACC_INK, 400, "middle")
T(DX, TOP - 14, 'Draft model<tspan fill="#8b919c" font-weight="400" font-size="12.5">  5 layers</tspan>', 14, ACC_INK, 600)

T(670, AY, "Draft KV cache", 15, INK, 600)
T(670, AY + 22, "context K, V for each of the 5 draft layers, all projected", 13, INK2)
T(670, AY + 40, "from the same fused target features, not from draft tokens", 13, INK2)
T(670, AY + 64, "a pseudo KV cache, kept for the rest of decoding", 12.5, GREY)

f.save(sys.argv[1])
