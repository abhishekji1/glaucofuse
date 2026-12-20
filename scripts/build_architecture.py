"""Draw the project's architecture diagram (PNG) from a small JSON spec, in lanes of boxes and arrows.

Copy to <project>/scripts/build_architecture.py. Needs matplotlib (dev dependency only).

    python scripts/build_architecture.py                                  # .description/architecture.json
    python scripts/build_architecture.py --spec x.json --out docs/images/architecture.png

Spec (start from templates/description/architecture.template.json):
    {"title": "...", "subtitle": "...",
     "lanes": [{"title": "1  Offline training  (Kaggle, 1 x T4)", "color": "blue",
                "rows": [[{"id": "data", "title": "Dataset", "text": "4,000 images"}, null, {"id": "train", ...}]]}],
     "edges": [{"from": "data", "to": "train"},
               {"from": "repo", "to": "model", "style": "dashed", "color": "purple", "label": "loads weights", "bend": 0.2}]}

Each lane is a band; each row a line of boxes spread over the lane's columns (null leaves a gap). A box may set
"color" (blue, green, orange, purple, red, grey or #hex) and "span" (columns). Arrows run between box edges; an end
written "@2" is the edge of lane 2 straight above or below the box at the other end (for "new build" or "pulls
weights" arrows that should not cross other boxes). Every box and number in
the diagram must describe what was built and measured: never draw a component that does not exist.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
except ImportError:
    sys.exit("matplotlib is missing: pip install matplotlib (dev dependency)")

PALETTE = {"blue": "#3A6FD8", "green": "#2E8B57", "orange": "#E07B24", "purple": "#7B52C7",
           "red": "#C8406A", "grey": "#5F6B7A", "teal": "#1F8A8A"}
INK, MUTED = "#1F2937", "#5B6472"
W = 22.0                     # figure width in inches; all layout is in inches
MARGIN, LANE_GAP, HEAD_H = 0.35, 0.18, 0.85
BOX_H, ROW_GAP = 1.55, 0.65


def colour(name, default="blue"):
    name = name or default
    return PALETTE.get(name, name if str(name).startswith("#") else PALETTE[default])


def tint(hex_colour, amount=0.93):
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    mix = lambda c: int(c + (255 - c) * amount)
    return f"#{mix(r):02x}{mix(g):02x}{mix(b):02x}"


def layout(spec):
    lanes, boxes, y = [], {}, 0.0
    title_h = 1.35 if spec.get("subtitle") else 0.95
    y += title_h
    for lane in spec["lanes"]:
        rows = lane.get("rows", [])
        cols = max((len(r) for r in rows), default=1)
        h = HEAD_H + len(rows) * BOX_H + max(0, len(rows) - 1) * ROW_GAP + 0.45
        top = y
        lanes.append({"lane": lane, "top": top, "h": h, "color": colour(lane.get("color"))})
        inner_w = W - 2 * MARGIN - 0.5
        col_w = inner_w / cols
        for ri, row in enumerate(rows):
            cy = top + HEAD_H + ri * (BOX_H + ROW_GAP) + BOX_H / 2
            for ci, b in enumerate(row):
                if not b:
                    continue
                span = int(b.get("span", 1))
                cx = MARGIN + 0.25 + col_w * (ci + span / 2)
                bw = col_w * span - 0.45
                boxes[b["id"]] = {"b": b, "cx": cx, "cy": cy, "w": bw, "h": BOX_H,
                                  "color": colour(b.get("color"), lane.get("color") or "blue")}
        y += h + LANE_GAP
    return lanes, boxes, title_h, y + MARGIN


def wrap(text, width_in, size):
    chars = max(8, int(width_in * 72 / (size * 0.56)))
    return "\n".join(textwrap.fill(part, chars) for part in str(text).split("\n"))


def draw(spec, out: Path, dpi: int):
    lanes, boxes, title_h, H = layout(spec)
    fig = plt.figure(figsize=(W, H), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.text(W / 2, 0.55, spec.get("title", ""), ha="center", va="center", fontsize=26, fontweight="bold", color=INK)
    if spec.get("subtitle"):
        ax.text(W / 2, 1.05, spec["subtitle"], ha="center", va="center", fontsize=15, color=MUTED)
    for ln in lanes:
        c = ln["color"]
        ax.add_patch(FancyBboxPatch((MARGIN, ln["top"]), W - 2 * MARGIN, ln["h"], boxstyle="round,pad=0,rounding_size=0.18",
                                    fc=tint(c, 0.95), ec=tint(c, 0.45), lw=2))
        ax.text(MARGIN + 0.3, ln["top"] + 0.45, ln["lane"].get("title", ""), ha="left", va="center",
                fontsize=19, fontweight="bold", color=c)
    patches = {}
    for bid, bx in boxes.items():
        x0, y0 = bx["cx"] - bx["w"] / 2, bx["cy"] - bx["h"] / 2
        p = FancyBboxPatch((x0, y0), bx["w"], bx["h"], boxstyle="round,pad=0,rounding_size=0.12",
                           fc="white", ec=bx["color"], lw=2.6, zorder=3)
        ax.add_patch(p)
        patches[bid] = p
        title = wrap(bx["b"].get("title", bid), bx["w"], 15)
        text = wrap(bx["b"].get("text", ""), bx["w"], 11.5) if bx["b"].get("text") else ""
        th, xh = (title.count("\n") + 1) * 0.27, ((text.count("\n") + 1) * 0.215 + 0.1) if text else 0
        top = bx["cy"] - (th + xh) / 2                       # centre the title and text block in the box
        ax.text(bx["cx"], top, title, ha="center", va="top", fontsize=15, fontweight="bold", color=INK, zorder=4)
        if text:
            ax.text(bx["cx"], top + th + 0.1, text, ha="center", va="top", fontsize=11.5, color=MUTED, zorder=4,
                    linespacing=1.25)
    def end(ref, other):
        """(point, patch) for a box id, or for "@N": lane N's edge facing the box at the other end."""
        if not str(ref).startswith("@"):
            if ref not in boxes:
                sys.exit(f"edge end {ref}: unknown box id")
            return (boxes[ref]["cx"], boxes[ref]["cy"]), patches[ref]
        n = int(str(ref)[1:]) - 1
        if not 0 <= n < len(lanes) or str(other).startswith("@") or other not in boxes:
            sys.exit(f"edge end {ref}: needs a lane number and a box at the other end")
        ln, ob = lanes[n], boxes[other]
        y = ln["top"] + ln["h"] if ob["cy"] > ln["top"] + ln["h"] else ln["top"]
        return (ob["cx"], y), None

    for e in spec.get("edges", []):
        (pa, ka), (pb, kb) = end(e["from"], e["to"]), end(e["to"], e["from"])
        c = colour(e.get("color"), "grey") if e.get("color") else INK
        arrow = FancyArrowPatch(pa, pb, patchA=ka, patchB=kb, arrowstyle="-|>", mutation_scale=22,
                                lw=2.2, color=c, linestyle="--" if e.get("style") == "dashed" else "-",
                                connectionstyle=f"arc3,rad={float(e.get('bend', 0))}", zorder=2, shrinkA=2, shrinkB=2)
        ax.add_patch(arrow)
        if e.get("label"):
            mx, my = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
            ax.text(mx + (0.15 if pa[0] == pb[0] else 0), my - (0 if pa[0] == pb[0] else 0.18), e["label"],
                    ha="left" if pa[0] == pb[0] else "center", va="center", fontsize=11.5, color=c, zorder=5,
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.9})
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", default=".description/architecture.json")
    ap.add_argument("--out", default="docs/images/architecture.png")
    ap.add_argument("--dpi", type=int, default=110)
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    print(f"Wrote {draw(spec, Path(a.out), a.dpi)}")


if __name__ == "__main__":
    main()
