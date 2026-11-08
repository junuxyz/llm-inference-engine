"""Excalidraw skeleton for the two-KV-caches figure (hand-drawn version).
Export: python3 excalidraw_export.py kv-caches
"""
G_S, G_F = "#1971c2", "#d0ebff"                           # target side (blue)
K_S, K_F, K_T = "#e8590c", "#ffe8cc", "#d9480f"            # KV caches (orange)
O_S, O_F, O_T = "#6741d9", "#e5dbff", "#5f3dc4"            # operations (violet)
A_S, A_T, A_F = "#2f9e44", "#2b8a3e", "#d3f9d8"            # draft side
MUTE = "#757575"
INK = "#1e1e1e"

S = []
def rect(id, x, y, w, h, stroke, fill=None, label=None, size=20, color=None, dashed=False):
    e = {"type": "rectangle", "id": id, "x": x, "y": y, "width": w, "height": h,
         "strokeColor": stroke, "roundness": {"type": 3}}
    if fill: e.update(backgroundColor=fill, fillStyle="solid")
    if dashed: e.update(strokeStyle="dashed", roughness=0)  # clean, even dashes
    if label:
        e["label"] = {"text": label, "fontSize": size, **({"strokeColor": color} if color else {})}
    S.append(e)
def arrow(id, x, y, dx, dy, color, head=True, dashed=False, w=1.5):
    e = {"type": "arrow", "id": id, "x": x, "y": y, "width": abs(dx), "height": abs(dy),
         "points": [[0, 0], [dx, dy]], "strokeColor": color, "strokeWidth": w,
         "endArrowhead": "arrow" if head else None}
    if dashed: e.update(strokeStyle="dashed", roughness=0)  # clean, even dashes
    S.append(e)
def text(id, x, y, s, size, color, cx=None):
    e = {"type": "text", "id": id, "x": x if cx is None else cx, "y": y, "text": s, "fontSize": size, "strokeColor": color}
    if cx is not None: e["customData"] = {"cx": cx}
    S.append(e)

ROWS = [130, 216, 302, 388, 474]
H = 52

# target
text("T1", 0, 18, "Target KV cache", 30, G_S, cx=210)
text("E1", 0, 58, "each layer caches its own K, V", 18, MUTE, cx=210)
text("HK1", 0, 98, "K", 22, K_T, cx=280); text("HV1", 0, 98, "V", 22, K_T, cx=350)
for k, (y, name) in enumerate(zip(ROWS, ["layer 35", "layer 34", None, "layer 1", "layer 0"])):
    if name is None:
        text("DA", 111, y - 2, "...", 30, G_S); text("DB", 301, y - 2, "...", 30, G_S)
        continue
    rect(f"A{k}", 40, y, 170, H, G_S, G_F, name)
    arrow(f"B{k}", 212, y + H / 2, 36, 0, G_S)
    rect(f"C{k}", 250, y, 60, H, K_S, K_F)
    rect(f"D{k}", 320, y, 60, H, K_S, K_F)
arrow("U1", 125, ROWS[1] - 2, 0, -30, G_S)
arrow("U2", 125, ROWS[2] - 4, 0, -28, G_S)
arrow("U3", 125, ROWS[3] - 2, 0, -42, G_S)
arrow("U4", 125, ROWS[4] - 2, 0, -30, G_S)
arrow("UP", 125, ROWS[4] + H + 50, 0, -48, G_S)
text("PR", 0, ROWS[4] + H + 56, "prompt", 20, G_S, cx=125)

arrow("DV", 490, 20, 0, 600, "#dee2e6", head=False, dashed=True, w=1)

# draft
text("T2", 0, 18, "Draft KV cache", 30, A_T, cx=840)
text("E2", 0, 58, "all layers project one shared input", 18, MUTE, cx=840)
rect("F1", 560, 230, 160, H, G_S, G_F, "5 hidden states", 18)
arrow("G1", 640, 284, 0, 18, G_S)
rect("F2", 560, 304, 160, H, O_S, O_F, "fc", 20, O_T)
arrow("G2", 640, 358, 0, 18, A_S)
rect("F3", 560, 378, 160, 56, A_S, None, "target_hidden", 18, A_T, dashed=True)
text("TM", 0, 442, "temporary", 18, A_T, cx=640)
arrow("H0", 722, 406, 28, 0, A_S, head=False)
arrow("HB", 750, ROWS[0] + H / 2, 0, ROWS[4] - ROWS[0], A_S, head=False)
# each draft K and V: persistent context part (solid) + temporary block part (dashed)
KC, KB, VC, VB, CW, BW = 990, 1046, 1104, 1160, 54, 40
text("HK2", 0, 98, "K", 22, K_T, cx=(KC + KB + BW) / 2); text("HV2", 0, 98, "V", 22, K_T, cx=(VC + VB + BW) / 2)
for k, y in enumerate(ROWS):
    li = 4 - k
    arrow(f"I{k}", 750, y + H / 2, 28, 0, A_S)
    rect(f"W{k}", 780, y, 170, H, A_S, A_F, f"layer {li}", 20, A_T)
    arrow(f"J{k}", 952, y + H / 2, 36, 0, A_S)
    rect(f"X{k}", KC, y, CW, H, K_S, K_F)
    rect(f"Xb{k}", KB, y, BW, H, K_S, None, dashed=True)
    rect(f"Y{k}", VC, y, CW, H, K_S, K_F)
    rect(f"Yb{k}", VB, y, BW, H, K_S, None, dashed=True)

# legend
LY = ROWS[4] + H + 32
rect("LS", 780, LY, 30, 22, K_S, K_F)
text("LSt", 822, LY - 1, "context 0 to 99: kept, extended only after verification", 16, INK)
rect("LD", 780, LY + 34, 30, 22, K_S, None, dashed=True)
text("LDt", 822, LY + 33, "draft block 100 to 107: dropped after the forward pass", 16, INK)

SCENE = S
