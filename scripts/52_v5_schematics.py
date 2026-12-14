#!/usr/bin/env python3
"""QUELL v5 step 52 (CPU) — Figs. 1 and 2 of the second revision as vector schematics.
Fig. 1: evaluation pipeline (datasets -> dataset-specific split -> classical and transformer detectors -> ONNX / GGUF
export on the Jetson Orin Nano Super -> six evaluation axes). Fig. 2: feature-to-text encoding of one Edge-IIoTset
record of the strict 41-feature set (field names and values from results/v5/compact_serialization.json).
Output: figures/v5/fig1_pipeline.{svg,png} (7.16 in wide), figures/v5/fig2_feature_to_text.{svg,png} (3.5 in wide);
PNG at 600 dpi, rendered with Playwright/Chromium; the same layout as native draw.io files
(figures/v5/fig1_pipeline.drawio, fig2_feature_to_text.drawio) for editing.
Usage: python scripts/52_v5_schematics.py"""
import json, re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "v5"; OUT.mkdir(parents=True, exist_ok=True)
FONT = "Liberation Sans, Arial, Helvetica, sans-serif"
MONO = "Liberation Mono, Courier New, monospace"
INK, MUT, LINE = "#1d1d1f", "#4a4a4a", "#3a3a3a"
NAVY, CLS, TRF, DEV, EVA = "#26466d", "#e6eef7", "#f8e9e1", "#ececec", "#eef5ec"

# draw.io (mxGraph) cells recorded alongside the SVG; 1 pt of the SVG = 96/72 draw.io px, so a 100% export has the
# printed size
DIO, SC = [], 96 / 72
def _q(v):
    return escape(v, quote=True)
def _cell(style, x, y, w, h, value=""):
    DIO.append(f'<mxCell id="c{len(DIO) + 2}" value="{_q(value)}" style="{style}" vertex="1" parent="1">'
               f'<mxGeometry x="{x * SC:.1f}" y="{y * SC:.1f}" width="{w * SC:.1f}" height="{h * SC:.1f}" as="geometry"/></mxCell>')
def _dio_text(x, y, s, size, weight, anchor, fill, family, style):
    w = len(s) * size * (0.62 if family == MONO else 0.54) + 4
    x0 = x - w / 2 if anchor == "middle" else x - 2
    fs = (1 if weight == "bold" else 0) + (2 if style == "italic" else 0)
    fam = "Courier New" if family == MONO else "Helvetica"
    al = "center" if anchor == "middle" else "left"
    _cell(f"text;html=1;align={al};verticalAlign=middle;spacing=0;fontSize={size * SC:.1f};fontStyle={fs};"
          f"fontFamily={fam};fontColor={fill};", x0, y - size * 0.95, w, size * 1.3, s)
def _dio_edge(pts):
    (x0, y0), (x1, y1), mid = pts[0], pts[-1], pts[1:-1]
    arr = "".join(f'<mxPoint x="{x * SC:.1f}" y="{y * SC:.1f}"/>' for x, y in mid)
    DIO.append(f'<mxCell id="c{len(DIO) + 2}" style="endArrow=block;endFill=1;endSize=4;html=1;rounded=0;'
               f'strokeColor={LINE};strokeWidth={0.7 * SC:.2f};" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
               f'<mxPoint x="{x0 * SC:.1f}" y="{y0 * SC:.1f}" as="sourcePoint"/><mxPoint x="{x1 * SC:.1f}" y="{y1 * SC:.1f}" '
               f'as="targetPoint"/>' + (f'<Array as="points">{arr}</Array>' if arr else "") + '</mxGeometry></mxCell>')
def drawio(w, h, name):
    cells = "".join(DIO); DIO.clear()
    return (f'<mxfile host="app.diagrams.net"><diagram name="{name}" id="{name}"><mxGraphModel dx="0" dy="0" grid="0" '
            f'gridSize="5" guides="1" page="1" pageScale="1" pageWidth="{w * SC:.0f}" pageHeight="{h * SC:.0f}" '
            f'background="#ffffff" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>{cells}'
            '</root></mxGraphModel></diagram></mxfile>')

def text(x, y, s, size=7.5, weight="normal", anchor="middle", fill=INK, family=FONT, style="normal"):
    size = max(size, 7.0)                                # nothing below 7 pt at the printed width
    _dio_text(x, y, s, size, weight, anchor, fill, family, style)
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
            f'font-style="{style}" text-anchor="{anchor}" fill="{fill}">{escape(s)}</text>')

def lines(x, y, rows, size=7.5, lh=None, **kw):
    lh = lh or size * 1.25
    return "".join(text(x, y + i * lh, r, size=size, **kw) for i, r in enumerate(rows))

def box(x, y, w, h, fill, r=5, stroke=LINE, sw=0.6):
    _cell(f"rounded=1;absoluteArcSize=1;arcSize={2 * r * SC:.0f};whiteSpace=wrap;html=1;fillColor={fill};"
          f"strokeColor={stroke};strokeWidth={sw * SC:.2f};", x, y, w, h)
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'

def arrow(pts, label=None, lx=None, ly=None, size=6.8, rot=0):
    d = "M" + " L".join(f"{x},{y}" for x, y in pts)
    _dio_edge(pts)
    s = f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="0.7" marker-end="url(#ah)"/>'
    if label:
        s += (f'<g transform="translate({lx},{ly}) rotate({rot})">'
              f'<rect x="{-len(label) * size * 0.27}" y="{-size * 0.85}" width="{len(label) * size * 0.54}" '
              f'height="{size * 1.15}" fill="white"/>' + text(0, 0, label, size=size, style="italic", fill=MUT) + "</g>")
    return s

def cylinder(cx, cy, w=20, h=22, fill=NAVY):
    rx, ry = w / 2, 3.2
    _cell(f"shape=cylinder3;whiteSpace=wrap;html=1;boundedLbl=1;size={ry * SC:.1f};fillColor={fill};strokeColor={fill};",
          cx - rx, cy - ry, w, h + 2 * ry)
    s = (f'<path d="M{cx - rx},{cy} v{h} a{rx},{ry} 0 0 0 {w},0 v{-h}" fill="{fill}" stroke="{fill}"/>'
         f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="#5b7fa8" stroke="{fill}" stroke-width="0.6"/>')
    for k in (1, 2):
        s += f'<path d="M{cx - rx},{cy + k * h / 3} a{rx},{ry} 0 0 0 {w},0" fill="none" stroke="#9db4cf" stroke-width="0.6"/>'
    return s

def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}pt" height="{h}pt" viewBox="0 0 {w} {h}">'
            '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{LINE}"/></marker></defs>'
            f'<rect width="{w}" height="{h}" fill="white"/>{body}</svg>')

# ------------------------------------------------------------------------------------------------ Fig. 1
def fig1():
    W, H = 516, 180
    b = ""
    # datasets
    b += text(42, 12, "Three IoT datasets", 8, "bold")
    for i, (name, ncls) in enumerate([("Edge-IIoTset", 15), ("CICIoT2023", 34), ("N-BaIoT", 11)]):
        y = 26 + i * 52
        b += cylinder(16, y)
        b += text(31, y + 9, name, 7.8, "bold", "start") + text(31, y + 19, f"{ncls} classes", 7.2, anchor="start", fill=MUT)
    # dataset-specific split
    sx, sy, sw, sh = 150, 60, 90, 64
    b += box(sx, sy, sw, sh, "#f4f4f4")
    b += lines(sx + sw / 2, sy + 14, ["Leakage-controlled,", "dataset-specific", "split"], 7.8, weight="bold", lh=9.4)
    b += lines(sx + sw / 2, sy + 46, ["identifiers removed", "5 seeds, fixed test sets"], 6.8, fill=MUT, lh=8.4)
    for i, lab in enumerate(["per-class temporal", "stratified + dedup", "file-grouped"]):
        y0 = 40 + i * 52
        b += arrow([(88, y0), (sx - 2, sy + 16 + i * 16)])
        b += text(90, y0 + (10 if i == 2 else -4), lab, 6.6, anchor="start", fill=MUT, style="italic")
    # detectors
    dx, dw = 254, 102
    b += box(dx, 14, dw, 50, CLS)
    b += text(dx + dw / 2, 27, "Classical detectors", 8, "bold")
    b += lines(dx + dw / 2, 39, ["Random forest, XGBoost,", "MLP on the numeric vector"], 7.0, lh=9.4)
    b += box(dx, 78, dw, 92, TRF)
    b += text(dx + dw / 2, 91, "Transformer detectors", 8, "bold")
    b += lines(dx + dw / 2, 103, ["on the serialized text", "decoders, 4-bit QLoRA:", "Qwen2.5-0.5B / 1.5B,",
                                   "Llama-3.2-1B", "encoder, full fine-tune:", "ModernBERT-base"], 7.0, lh=10.2)
    b += arrow([(sx + sw, sy + 20), (dx - 2, 39)])
    b += arrow([(sx + sw, sy + 44), (dx - 2, 124)])
    # device
    jx, jw = 368, 64
    b += box(jx, 22, jw, 136, DEV)
    b += text(jx + jw / 2, 35, "Edge device", 8, "bold")
    _cell("rounded=1;absoluteArcSize=1;arcSize=4;html=1;fillColor=#2f3b47;strokeColor=none;", jx + 10, 43, 44, 26)
    for cx_ in (jx + 22, jx + 42):
        _cell("ellipse;html=1;fillColor=#56636f;strokeColor=#c9d1d9;strokeWidth=1;", cx_ - 8, 48, 16, 16)
    b += (f'<rect x="{jx + 10}" y="43" width="44" height="26" rx="2" fill="#2f3b47"/>'
          f'<circle cx="{jx + 22}" cy="56" r="8" fill="#56636f" stroke="#c9d1d9" stroke-width="0.8"/>'
          f'<circle cx="{jx + 42}" cy="56" r="8" fill="#56636f" stroke="#c9d1d9" stroke-width="0.8"/>'
          f'<path d="M{jx + 10},69 h44" stroke="#9aa7b4" stroke-width="2"/>')
    b += lines(jx + jw / 2, 81, ["NVIDIA Jetson", "Orin Nano Super", "MAXN_SUPER,", "pinned clocks"], 7.0, lh=9.0)
    b += lines(jx + jw / 2, 121, ["ONNX Runtime;", "GGUF, llama.cpp:", "F16 / Q8_0 /", "Q4_K_M"], 6.8, lh=8.6, fill=MUT)
    b += arrow([(dx + dw, 39), (jx - 2, 66)])
    b += arrow([(dx + dw, 124), (jx - 2, 112)])
    # evaluation axes
    ex, ew = 440, 76
    b += text(ex + ew / 2, 12, "Six evaluation axes", 8, "bold")
    b += arrow([(jx + jw, 90), (ex - 2, 90)])
    rows = [["Detection quality", "(macro-F1, per class)"], ["Latency, throughput"], ["Energy per record"],
            ["Peak memory"], ["Unknown-attack", "generalization"], ["Robustness: noise,", "constrained evasion"]]
    y = 20
    for r in rows:
        hh = 6 + 8.6 * len(r)
        b += box(ex, y, ew, hh, EVA, r=3, sw=0.5)
        b += lines(ex + ew / 2, y + 9.6, r, 6.9, lh=8.6)
        y += hh + 4
    return svg(W, H, b), W

# ------------------------------------------------------------------------------------------------ Fig. 2
def fig2(example):
    W, H = 252, 246
    b = ""
    fields = dict(re.findall(r"([a-z0-9_.]+)=([0-9.]+)", example))
    show = ["tcp.flags", "tcp.flags.ack", "tcp.connection.synack", "tcp.len", "mqtt.len"]
    vals = [f"{k} = {fields[k]}" for k in show]
    # record
    b += box(6, 4, 240, 58, "#f4f4f4")
    b += text(126, 16, "One Edge-IIoTset record (41 features)", 8, "bold")
    b += lines(126, 28, [", ".join(vals[:2]) + ",", ", ".join(vals[2:4]) + ",", vals[4] + ", …"], 6.8, family=MONO, lh=8.6)
    b += text(126, 56.5, "the same 41 features feed both paths", 6.8, fill=MUT, style="italic")
    # left path
    L, R = 60, 184
    b += arrow([(L, 62), (L, 80)]); b += arrow([(R, 62), (R, 80)])
    b += box(6, 80, 108, 34, CLS)
    b += text(L, 93, "Numeric feature vector", 7.6, "bold")
    b += text(L, 105, "x ∈ ℝ⁴¹ (scaled for the MLP)", 7)
    b += arrow([(L, 114), (L, 156)])
    b += box(6, 156, 108, 34, CLS)
    b += text(L, 169, "Classical detector", 7.6, "bold")
    b += text(L, 181, "Random forest · XGBoost · MLP", 7)
    # right path
    b += box(120, 80, 126, 50, TRF)
    b += text(R, 92, "Text serialization", 7.6, "bold")
    b += lines(R, 102, ["“Network traffic flow.", "arp.opcode=0.0, …,", "tcp.flags=18.0, … .", "Attack type:”"],
               7.0, family=MONO, lh=7.6)
    b += arrow([(R, 130), (R, 140)])
    b += box(120, 140, 126, 34, TRF)
    b += text(R, 151, "Transformer backbone", 7.6, "bold")
    b += lines(R, 161.5, ["Qwen2.5, Llama-3.2", "or ModernBERT"], 7, lh=8.4)
    b += arrow([(R, 174), (R, 184)])
    b += box(120, 184, 126, 20, TRF)
    b += text(R, 197, "Sequence-classification head", 7.2, "bold")
    # output
    b += arrow([(L, 190), (L, 222), (78, 222)])
    b += arrow([(R, 204), (R, 222), (174, 222)])
    b += box(78, 210, 96, 30, "#fff3c4")
    b += text(126, 222, "Predicted class", 7.6, "bold")
    b += text(126, 233, "benign or attack type", 7, fill=MUT)
    return svg(W, H, b), W

def render(svg_text, width_in, stem):
    (OUT / f"{stem}.svg").write_text(svg_text, encoding="utf-8")
    from playwright.sync_api import sync_playwright
    w_pt = float(re.search(r'width="([0-9.]+)pt"', svg_text).group(1))
    h_pt = float(re.search(r'height="([0-9.]+)pt"', svg_text).group(1))
    css_w, css_h = w_pt * 96 / 72, h_pt * 96 / 72
    scale = 600 * width_in / (css_w)                    # 600 dpi at the printed width
    with sync_playwright() as p:
        br = p.chromium.launch()
        pg = br.new_page(viewport={"width": int(css_w) + 1, "height": int(css_h) + 1}, device_scale_factor=scale)
        pg.set_content(f'<html><body style="margin:0;background:white">{svg_text}</body></html>')
        pg.locator("svg").screenshot(path=str(OUT / f"{stem}.png"))
        br.close()

if __name__ == "__main__":
    ex = json.load(open(ROOT / "results" / "v5" / "compact_serialization.json"))["datasets"]["edge_iiotset"]["full"]["example"]
    s1, _ = fig1(); (OUT / "fig1_pipeline.drawio").write_text(drawio(516, 180, "Fig1_pipeline"), encoding="utf-8")
    render(s1, 7.16, "fig1_pipeline")
    s2, _ = fig2(ex); (OUT / "fig2_feature_to_text.drawio").write_text(drawio(252, 246, "Fig2_feature_to_text"), encoding="utf-8")
    render(s2, 3.5, "fig2_feature_to_text")
    print("wrote", OUT / "fig1_pipeline.png", OUT / "fig2_feature_to_text.png")
