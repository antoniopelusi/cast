import math
from pathlib import Path
from xml.sax.saxutils import escape

from gguf import GGUFReader

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "model" / "cast-F16.gguf"
OUT = HERE / "cast_weights.svg"

HEAD_DIM = 64
FF_MULT = 4

NAMES = {
    "token_embd": "tok_emb",
    "output_norm": "ln_f",
    "blk.": "blocks.",
    "attn_norm": "ln1",
    "attn_qkv": "attn.qkv",
    "attn_output": "attn.proj",
    "ffn_norm": "ln2",
    "ffn_up": "ff_in",
    "ffn_down": "ff_out",
}


def native(name):
    for gguf_name, ours in NAMES.items():
        name = name.replace(gguf_name, ours)
    return name


reader = GGUFReader(SRC)
shape = {
    native(t.name): tuple(int(x) for x in reversed(t.shape))
    for t in reader.tensors
    if t.name != "output.weight"
    and not (
        t.name.startswith("blk.")
        and t.name.endswith(
            ("attn_qkv.bias", "attn_output.bias", "ffn_up.bias", "ffn_down.bias")
        )
    )
}


def meta(key):
    field = reader.fields[f"gptneox.{key}"]
    return int(field.parts[field.data[0]][0])


D = meta("embedding_length")
L = meta("block_count")
CTX = meta("context_length")
V = shape["tok_emb.weight"][0]
H = D // HEAD_DIM
FF = FF_MULT * D

expected = {"tok_emb.weight": (V, D), "ln_f.weight": (D,), "ln_f.bias": (D,)}
for i in range(L):
    p = f"blocks.{i}."
    expected.update(
        {
            p + "ln1.weight": (D,),
            p + "ln1.bias": (D,),
            p + "attn.qkv.weight": (3 * D, D),
            p + "attn.proj.weight": (D, D),
            p + "ln2.weight": (D,),
            p + "ln2.bias": (D,),
            p + "ff_in.weight": (FF, D),
            p + "ff_out.weight": (D, FF),
        }
    )
assert D % HEAD_DIM == 0, "d_model must be a multiple of HEAD_DIM"
assert shape == expected, (
    "tensors in the file differ from the expected architecture: "
    f"missing={sorted(set(expected) - set(shape))} "
    f"extra={sorted(set(shape) - set(expected))} "
    f"wrong={[k for k in expected if k in shape and shape[k] != expected[k]]}"
)


def fmt(n):
    return f"{n:,}"


def shp(*dims):
    return "[" + ", ".join(str(d) for d in dims) + "]"


P_LN = 2 * D
P_QKV = 3 * D * D
P_PROJ = D * D
P_ATT = P_QKV + P_PROJ
P_FFIN = FF * D
P_FFOUT = D * FF
P_MLP = P_FFIN + P_FFOUT
P_BLOCK = 2 * P_LN + P_ATT + P_MLP
P_EMB = V * D
P_TOTAL = P_EMB + L * P_BLOCK + P_LN
assert P_TOTAL == sum(math.prod(s) for s in shape.values())
P_HEAD = HEAD_DIM * D

INK, MUTED, LINE = "#1f2328", "#57606a", "#8a929b"
SANS = '-apple-system, "Segoe UI", system-ui, sans-serif'
MONO = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace'

CAT = {
    "emb": ("#e8f0fb", "#3b82d4"),
    "norm": ("#f1ecfb", "#7c5cd8"),
    "q": ("#fde8e8", "#d14343"),
    "k": ("#fff3dc", "#c98a12"),
    "v": ("#e3f5e8", "#2e9d54"),
    "proj": ("#fde8f3", "#c2418a"),
    "ff": ("#e0f4f4", "#1c9a9a"),
    "op": ("#ffffff", LINE),
    "io": ("#f7f8fa", LINE),
}
KIND = {
    "t": (15, "600", INK, SANS),
    "k": (11, "400", MUTED, MONO),
    "s": (13, "400", INK, MONO),
    "p": (12, "400", MUTED, SANS),
}

out = []
COL_W, COL_GAP = 150, 10
ROW_W = H * COL_W + (H - 1) * COL_GAP
W = ROW_W + 310
CX = W // 2
X_COL0 = CX - ROW_W / 2
SKIP_X = 90
TIE_X = W - 18


def add(s):
    out.append(s)


def text(x, y, s, size=12, weight="400", fill=INK, anchor="middle", family=SANS, extra=""):
    add(
        f'<text x="{x:.1f}" y="{y:.1f}" font-family=\'{family}\' font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" {extra}>{escape(s)}</text>'
    )


def box(x, y, w, h, cat, lines, small=False, dashed=False):
    fill, stroke = CAT[cat]
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    add(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.6"{dash}/>'
    )
    spec = []
    for s, kind in lines:
        size, weight, fill_c, fam = KIND[kind]
        size = size - 2 if small else size
        spec.append((s, size, weight, fill_c, fam))
    total = sum(sz * 1.4 for _, sz, *_ in spec)
    cy = y + (h - total) / 2
    for s, sz, weight, fill_c, fam in spec:
        cy += sz * 1.4
        text(x + w / 2, cy - sz * 0.3, s, sz, weight, fill_c, "middle", fam)


def arrow(x1, y1, x2, y2):
    add(
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{LINE}" '
        f'stroke-width="1.5" marker-end="url(#ah)"/>'
    )


def plus(cx, cy):
    add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="16" fill="#fff" stroke="{INK}" stroke-width="1.6"/>')
    add(f'<path d="M{cx - 8:.1f},{cy:.1f}H{cx + 8:.1f}M{cx:.1f},{cy - 8:.1f}V{cy + 8:.1f}" stroke="{INK}" stroke-width="1.8"/>')


y = 0.0


def vbox(cat, lines, w=440, h=80, dashed=False):
    global y
    top = y
    box(CX - w / 2, y, w, h, cat, lines, dashed=dashed)
    y += h
    return top


def varrow(gap=38, label=None):
    global y
    arrow(CX, y, CX, y + gap)
    if label:
        text(CX + 12, y + gap / 2 + 4, label, 12, "400", MUTED, "start", MONO)
    y += gap


text(60, 56, "CAST: weight structure", 30, "700", INK, "start")
text(
    60,
    88,
    f"d_model={D}  ·  layers={L}  ·  heads={H} × head_dim {HEAD_DIM}  ·  ffn={FF}  ·  "
    f"vocab={V}  ·  context={CTX}  ·  {fmt(P_TOTAL)} parameters",
    15,
    "400",
    MUTED,
    "start",
)
text(60, 114, "Pre-LayerNorm decoder, RoPE (no learned positions), GELU feed-forward, no biases in Linear layers, tied input/output embedding.", 13, "400", MUTED, "start")

lx = 60
for cat, name in [
    ("emb", "embedding / lm_head"),
    ("norm", "LayerNorm"),
    ("q", "Q"),
    ("k", "K"),
    ("v", "V"),
    ("proj", "attn.qkv / attn.proj"),
    ("ff", "feed-forward"),
    ("op", "no parameters"),
]:
    fill, stroke = CAT[cat]
    dash = ' stroke-dasharray="4 3"' if cat == "op" else ""
    add(f'<rect x="{lx}" y="136" width="22" height="16" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.4"{dash}/>')
    text(lx + 30, 149, name, 13, "400", INK, "start")
    lx += 30 + 8 * len(name) + 30

y = 190
vbox("io", [("input token ids", "t"), (f"[B, T]   T ≤ {CTX}", "s")], 300, 56)
varrow(36)
emb_top = vbox(
    "emb",
    [
        ("tok_emb  (nn.Embedding)", "t"),
        ("tok_emb.weight", "k"),
        (f"{shp(V, D)}  = padded vocab × d_model", "s"),
        (f"{fmt(P_EMB)} params", "p"),
    ],
    440,
    92,
)
emb_mid = emb_top + 46
varrow(42, f"[B, T, {D}]")

cont_top = y
y += 46
text(
    80,
    cont_top + 32,
    f"blocks.i   for i = 0 … {L - 1}   (×{L}: identical shapes, independent weights, {fmt(P_BLOCK)} params each)",
    20,
    "700",
    INK,
    "start",
)

arrow(CX, y, CX, y + 28)
text(CX + 12, y + 22, f"x_i  [B, T, {D}]", 12, "400", MUTED, "start", MONO)
skip1_y = y + 8
add(f'<circle cx="{CX}" cy="{skip1_y}" r="3.5" fill="{LINE}"/>')
y += 28
vbox(
    "norm",
    [
        ("ln1  (LayerNorm)", "t"),
        ("blocks.i.ln1.weight, blocks.i.ln1.bias", "k"),
        (f"2 × {shp(D)}", "s"),
        (f"{fmt(P_LN)} params", "p"),
    ],
)
varrow(36, f"[B, T, {D}]")

row_w = H * COL_W + (H - 1) * COL_GAP
box(
    X_COL0,
    y,
    row_w,
    96,
    "proj",
    [
        ("attn.qkv  (Linear, no bias): one fused matrix, split into Q | K | V and then into heads", "t"),
        ("blocks.i.attn.qkv.weight", "k"),
        (f"{shp(3 * D, D)}  = 3·d_model × d_model", "s"),
        (
            f"rows 0:{D} → Q    ·    rows {D}:{2 * D} → K    ·    rows {2 * D}:{3 * D} → V    ·    "
            f"head h = rows h·{HEAD_DIM} : (h+1)·{HEAD_DIM} within each of the Q, K, V thirds    ·    {fmt(P_QKV)} params",
            "p",
        ),
    ],
)
y += 96

FAN = 34
col_top = y + FAN
COL_H = 454
for h in range(H):
    cx = X_COL0 + h * (COL_W + COL_GAP)
    mid = cx + COL_W / 2
    arrow(mid, y, mid, col_top)
    add(
        f'<rect x="{cx}" y="{col_top}" width="{COL_W}" height="{COL_H}" rx="10" '
        f'fill="#f7f8fa" stroke="#e5e7eb" stroke-width="1.2"/>'
    )
    text(mid, col_top + 22, f"head {h}", 15, "700", INK)
    by = col_top + 34
    for cat, name, base in (("q", "Q", 0), ("k", "K", D), ("v", "V", 2 * D)):
        r0 = base + h * HEAD_DIM
        box(
            cx + 8,
            by,
            COL_W - 16,
            82,
            cat,
            [
                (f"{name} · head {h}", "t"),
                (f"rows {r0}:{r0 + HEAD_DIM}", "s"),
                (shp(HEAD_DIM, D), "s"),
                (f"{fmt(P_HEAD)} params", "p"),
            ],
            small=True,
        )
        by += 90
    box(cx + 8, by, COL_W - 16, 34, "op", [("RoPE(q, k)", "s")], small=True, dashed=True)
    by += 42
    box(
        cx + 8,
        by,
        COL_W - 16,
        58,
        "op",
        [("SDPA, causal", "s"), (f"softmax(qkᵀ/√{HEAD_DIM})·v", "k")],
        small=True,
        dashed=True,
    )
    by += 66
    box(cx + 8, by, COL_W - 16, 48, "op", [(f"out_{h}", "s"), (shp("B", "T", HEAD_DIM), "k")], small=True, dashed=True)
    arrow(mid, col_top + COL_H, mid, col_top + COL_H + FAN)
y = col_top + COL_H + FAN

box(
    X_COL0,
    y,
    row_w,
    52,
    "op",
    [(f"concat heads  →  [B, T, {H} × {HEAD_DIM} = {D}]", "s")],
    dashed=True,
)
y += 52
varrow(36)
vbox(
    "proj",
    [
        ("attn.proj  (Linear, no bias)", "t"),
        ("blocks.i.attn.proj.weight", "k"),
        (f"{shp(D, D)}", "s"),
        (f"{fmt(P_PROJ)} params", "p"),
    ],
    440,
    80,
)
varrow(38)
plus_y1 = y + 16
plus(CX, plus_y1)
add(f'<path d="M{CX},{skip1_y} H{SKIP_X} V{plus_y1} H{CX - 16}" fill="none" stroke="{LINE}" stroke-width="1.5" marker-end="url(#ah)"/>')
text(SKIP_X - 8, (skip1_y + plus_y1) / 2, "residual (identity skip)", 12, "400", MUTED, "middle", SANS, f'transform="rotate(-90 {SKIP_X - 8} {(skip1_y + plus_y1) / 2})"')
y = plus_y1 + 16

arrow(CX, y, CX, y + 36)
text(CX + 12, y + 26, f"x'_i  [B, T, {D}]", 12, "400", MUTED, "start", MONO)
skip2_y = y + 14
add(f'<circle cx="{CX}" cy="{skip2_y}" r="3.5" fill="{LINE}"/>')
y += 36
vbox(
    "norm",
    [
        ("ln2  (LayerNorm)", "t"),
        ("blocks.i.ln2.weight, blocks.i.ln2.bias", "k"),
        (f"2 × {shp(D)}", "s"),
        (f"{fmt(P_LN)} params", "p"),
    ],
)
varrow(36, f"[B, T, {D}]")
vbox(
    "ff",
    [
        ("ff_in  (Linear, no bias)", "t"),
        ("blocks.i.ff_in.weight", "k"),
        (f"{shp(FF, D)}  = {FF_MULT}·d_model × d_model", "s"),
        (f"{fmt(P_FFIN)} params", "p"),
    ],
    440,
    80,
)
varrow(34, f"[B, T, {FF}]")
vbox("op", [("GELU", "s")], 200, 34, dashed=True)
varrow(34, f"[B, T, {FF}]")
vbox(
    "ff",
    [
        ("ff_out  (Linear, no bias)", "t"),
        ("blocks.i.ff_out.weight", "k"),
        (f"{shp(D, FF)}  = d_model × {FF_MULT}·d_model", "s"),
        (f"{fmt(P_FFOUT)} params", "p"),
    ],
    440,
    80,
)
varrow(38)
plus_y2 = y + 16
plus(CX, plus_y2)
add(f'<path d="M{CX},{skip2_y} H{SKIP_X} V{plus_y2} H{CX - 16}" fill="none" stroke="{LINE}" stroke-width="1.5" marker-end="url(#ah)"/>')
text(SKIP_X - 8, (skip2_y + plus_y2) / 2, "residual (identity skip)", 12, "400", MUTED, "middle", SANS, f'transform="rotate(-90 {SKIP_X - 8} {(skip2_y + plus_y2) / 2})"')
y = plus_y2 + 16

cont_bot = y + 30
add(
    f'<rect x="40" y="{cont_top}" width="{W - 80 - 40}" height="{cont_bot - cont_top}" rx="16" '
    f'fill="none" stroke="#9aa3ad" stroke-width="2" stroke-dasharray="10 6"/>'
)
y = cont_bot

arrow(CX, y, CX, y + 44)
text(CX + 12, y + 30, f"x_{L}  [B, T, {D}]   (output of block {L - 1})", 12, "400", MUTED, "start", MONO)
y += 44
vbox(
    "norm",
    [
        ("ln_f  (final LayerNorm)", "t"),
        ("ln_f.weight, ln_f.bias", "k"),
        (f"2 × {shp(D)}", "s"),
        (f"{fmt(P_LN)} params", "p"),
    ],
)
varrow(38, f"[B, T, {D}]")
head_top = vbox(
    "emb",
    [
        ("lm_head  (tied with tok_emb)", "t"),
        ("F.linear(h, tok_emb.weight)", "k"),
        (f"{shp(V, D)}  (same tensor as tok_emb.weight)", "s"),
        ("0 extra params (shared)", "p"),
    ],
    440,
    92,
    dashed=True,
)
head_mid = head_top + 46
add(
    f'<path d="M{CX + 220},{head_mid} H{TIE_X} V{emb_mid} H{CX + 220}" fill="none" stroke="{CAT["emb"][1]}" '
    f'stroke-width="1.8" stroke-dasharray="7 5" marker-end="url(#ah)"/>'
)
text(TIE_X - 8, (head_mid + emb_mid) / 2, "weight tying: one shared tensor", 13, "400", CAT["emb"][1], "middle", SANS, f'transform="rotate(-90 {TIE_X - 8} {(head_mid + emb_mid) / 2})"')
varrow(38)
vbox("io", [("logits", "t"), (f"[B, T, {V}]", "s")], 300, 56)


def pct(n):
    if n == 0:
        return "0%"
    return f"{100 * n / P_TOTAL:.3f}%"


y += 60
text(60, y, "Where the parameters are", 22, "700", INK, "start")
y += 16
X_PART, X_COUNT, X_EACH, X_SUM, X_PCT, X_END = 60, 470, 740, 930, 1120, 1120
rows = [
    (0, "1. Token embedding tok_emb", "1", fmt(P_EMB), fmt(P_EMB), pct(P_EMB), False),
    (0, "2. Block", str(L), fmt(P_BLOCK), fmt(L * P_BLOCK), pct(L * P_BLOCK), False),
    (1, "2.1 LayerNorm ln1", str(L), fmt(P_LN), fmt(L * P_LN), pct(L * P_LN), False),
    (1, "2.2 Attention", str(L), fmt(P_ATT), fmt(L * P_ATT), pct(L * P_ATT), False),
    (1, "2.3 LayerNorm ln2", str(L), fmt(P_LN), fmt(L * P_LN), pct(L * P_LN), False),
    (1, "2.4 Feed-forward", str(L), fmt(P_MLP), fmt(L * P_MLP), pct(L * P_MLP), False),
    (0, "3. Final LayerNorm ln_f", "1", fmt(P_LN), fmt(P_LN), pct(P_LN), False),
    (0, "4. Output head", "1", "0 (shares tok_emb)", "0", "0%", False),
    (0, "Total", "", "", fmt(P_TOTAL), "100%", True),
]
assert L * P_BLOCK + P_EMB + P_LN == P_TOTAL
row_h = 28
add(f'<line x1="{X_PART}" y1="{y}" x2="{X_END}" y2="{y}" stroke="{INK}" stroke-width="1.5"/>')
text(X_PART, y + 19, "Part", 13, "600", MUTED, "start")
text(X_COUNT, y + 19, "How many", 13, "600", MUTED, "end")
text(X_EACH, y + 19, "Parameters (each)", 13, "600", MUTED, "end")
text(X_SUM, y + 19, "Parameters (total)", 13, "600", MUTED, "end")
text(X_PCT, y + 19, "% of the model", 13, "600", MUTED, "end")
y += row_h
for indent, name, count, each, total, share, bold in rows:
    add(f'<line x1="{X_PART}" y1="{y}" x2="{X_END}" y2="{y}" stroke="#e5e7eb" stroke-width="1"/>')
    wgt = "700" if bold else "400"
    text(X_PART + 24 * indent, y + 19, name, 13, wgt, INK, "start")
    text(X_COUNT, y + 19, count, 13, wgt, INK, "end", MONO)
    text(X_EACH, y + 19, each, 13, wgt, INK, "end", MONO)
    text(X_SUM, y + 19, total, 13, wgt, INK, "end", MONO)
    text(X_PCT, y + 19, share, 13, wgt, INK, "end", MONO)
    y += row_h
add(f'<line x1="{X_PART}" y1="{y}" x2="{X_END}" y2="{y}" stroke="{INK}" stroke-width="1.5"/>')
y += 40

HGT = y
svg = (
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{HGT:.0f}" viewBox="0 0 {W} {HGT:.0f}">\n'
    f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" '
    f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{LINE}"/></marker></defs>\n'
    f'<rect width="100%" height="100%" fill="#ffffff"/>\n' + "\n".join(out) + "\n</svg>\n"
)
OUT.write_text(svg, encoding="utf-8")
print(f"saved {OUT}")
