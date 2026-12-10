"""Add panel letters (a), (b), (c), ... to the multi-panel figures of the paper.

The letters go in a thin white strip added above the figure (or to the left, for figures whose panels
are stacked as rows), so they never cover a title, axis or data. Letter positions are the left edges of
the panels, found from the axis spines. Originals are copied to paper/generated_unlettered/ first and
the script always starts from those copies, so running it twice does not add letters twice.

Run:  python tools/add_panel_letters.py --dir paper/generated
"""
import argparse
import shutil
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"

# figure -> (printed width in inches, layout, panel left edges in pixels)
# layout "cols": panels side by side, letters above each panel's left spine
# layout "rows": panels stacked, letters left of each row's top
FIGS = {
    "split_maps.png": (7.16, "cols", [113, 1303, 2493]),
    # accuracy_vs_cost.png is redrawn with its own letters by make_cost_figure.py
    "spectral_robustness.png": (7.16, "cols", [131, 2395]),
    "calibration.png": (7.16, "cols", [122, 1119, 2116, 3113]),
    "ablation.png": (6.09, "cols", [336, 1667]),
    "gradcam_proposed.png": (2.98, "rows", None),
    # used only in the course report (printed at 0.8 / 0.9 of its 6.3 in text width)
    "band_importance.png": (5.04, "cols", [145, 1779]),
    "training_curves_proposed.png": (5.67, "cols", [83, 1377]),
}


def row_tops(im):
    """Top y of each row block in a figure whose panels are stacked vertically."""
    g = im.convert("L")
    w, h = g.size
    px = g.load()
    ink = [any(px[x, y] < 200 for x in range(0, w, 3)) for y in range(h)]
    tops, prev = [], False
    for y, v in enumerate(ink):
        if v and not prev and (not tops or y - tops[-1] > h // 4):
            tops.append(y)
        prev = v
    return tops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="paper/generated")
    a = ap.parse_args()
    d = Path(a.dir)
    backup = d.parent / "generated_unlettered"
    backup.mkdir(exist_ok=True)
    for name, (inches, layout, edges) in FIGS.items():
        src = d / name
        orig = backup / name
        if not orig.exists():
            shutil.copy2(src, orig)
        im = Image.open(orig).convert("RGB")
        w, h = im.size
        size = int(round(w / inches * 9 / 72))          # about 9 pt when printed
        font = ImageFont.truetype(str(FONT), size)
        pad = int(size * 1.5)
        letters = "abcdefgh"
        if layout == "cols":
            out = Image.new("RGB", (w, h + pad), "white")
            out.paste(im, (0, pad))
            dr = ImageDraw.Draw(out)
            for i, x in enumerate(edges):
                dr.text((max(4, x - size), int(pad * 0.15)), f"({letters[i]})", fill="black", font=font)
        else:
            out = Image.new("RGB", (w + pad * 2, h), "white")
            out.paste(im, (pad * 2, 0))
            dr = ImageDraw.Draw(out)
            for i, y in enumerate(row_tops(im)):
                dr.text((4, max(0, y - 4)), f"({letters[i]})", fill="black", font=font)
        out.save(src, dpi=(300, 300))
        print(f"{name}: {layout}, {len(edges) if edges else len(row_tops(im))} letters, font {size}px")


if __name__ == "__main__":
    main()
