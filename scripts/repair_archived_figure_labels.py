"""Correct Fig. 5 labels without regenerating or modifying its scientific panels.

The source is the archived PNG from commit fb1f46f. Only its first-row case
label is replaced; an exact turbo [0.5, 6.0] m legend is added below the
original canvas. No depth values are inferred from the PNG or synthesized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
import numpy as np
from PIL import Image

SOURCE_SHA256 = "f0e6617a37197024d7dd1ef128dbd94e82e46068c1fa0520897f23611089a581"
SOURCE_COMMIT = "fb1f46fa448cef87e4442e7366fb186c77596b80"
SOURCE_PATH = "results/figures/part3_geocalib/fig5_qualitative_and_failure_cases.png"
SOURCE_WH = (3831, 3157)
TITLE_RECT = (28, 65, 622, 102)  # x0,y0,x1,y1; only the old case-label line
ADDED_HEIGHT = 210
DPI = 300


def _compose(source: np.ndarray) -> np.ndarray:
    """Keep the archived RGBA raster intact except for its known title line."""
    width, height = SOURCE_WH
    if source.shape != (height, width, 4):
        raise ValueError("Unexpected archived figure dimensions or color channels")
    x0, y0, x1, y1 = TITLE_RECT
    label = Figure(figsize=((x1 - x0) / DPI, (y1 - y0) / DPI), dpi=DPI,
                   facecolor="white")
    label_canvas = FigureCanvasAgg(label)
    artist = label.text(.5, .5, "False Alarm #1 Mitigated", ha="center", va="center",
                        fontfamily="DejaVu Sans", fontsize=8, fontweight="bold", color="#1A1A1A")
    label_canvas.draw()
    box = artist.get_window_extent(label_canvas.get_renderer())
    if box.x0 < 0 or box.y0 < 0 or box.x1 > x1-x0 or box.y1 > y1-y0:
        raise ValueError("Replacement title would clip its annotation-only rectangle")
    label_pixels = np.asarray(label_canvas.buffer_rgba()).copy()
    if label_pixels.shape != (y1-y0, x1-x0, 4):
        raise ValueError("Replacement title canvas has unexpected pixel dimensions")

    legend = Figure(figsize=(width / DPI, ADDED_HEIGHT / DPI), dpi=DPI,
                    facecolor="white")
    legend_canvas = FigureCanvasAgg(legend)
    axis = legend.add_axes([754 / width, .58, 594 / width, .15])
    colorbar = ColorbarBase(axis, cmap=matplotlib.colormaps["turbo"],
                           norm=Normalize(vmin=.5, vmax=6.0), orientation="horizontal",
                           ticks=[.5, 2, 4, 6])
    colorbar.ax.tick_params(labelsize=8, length=3)
    colorbar.set_label("GT Depth (m), shared across the second column", fontsize=8, labelpad=5)
    legend_canvas.draw()
    legend_pixels = np.asarray(legend_canvas.buffer_rgba()).copy()
    if legend_pixels.shape != (ADDED_HEIGHT, width, 4):
        raise ValueError("Legend canvas has unexpected pixel dimensions")

    output = np.concatenate([source.copy(), legend_pixels], axis=0)
    output[y0:y1, x0:x1] = label_pixels
    unchanged = np.ones((height, width), dtype=bool)
    unchanged[y0:y1, x0:x1] = False
    if not np.array_equal(output[:height][unchanged], source[unchanged]):
        raise AssertionError("An archived pixel outside the title rectangle changed")
    return output


def repair(source_path: Path, output_path: Path, receipt_path: Path | None = None) -> dict:
    raw = source_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Source SHA-256 does not match the archived fb1f46f figure")
    source = np.array(Image.open(source_path).convert("RGBA"))
    output = _compose(source)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output, "RGBA").save(output_path, dpi=(DPI, DPI))
    saved = np.array(Image.open(output_path))
    if not np.array_equal(saved, output):
        raise AssertionError("PNG roundtrip altered figure pixels")
    x0, y0, x1, y1 = TITLE_RECT
    result = {
        "source_commit": SOURCE_COMMIT, "source_path": SOURCE_PATH,
        "source_sha256": SOURCE_SHA256,
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "original_dimensions_wh": list(SOURCE_WH),
        "output_dimensions_wh": [saved.shape[1], saved.shape[0]],
        "replaced_title_rectangle_xyxy": list(TITLE_RECT),
        "original_pixels_preserved_outside_title": SOURCE_WH[0]*SOURCE_WH[1]-(x1-x0)*(y1-y0),
        "outside_title_pixel_equality": True,
        "added_legend": {"colormap": "turbo", "vmin_m": .5, "vmax_m": 6.0,
                         "source": "archived plot_fig5_qualitative_and_failure_cases GT imshow constants"},
        "scope": "Display-only label and legend correction; original scientific panel pixels unchanged; no inference or evaluation.",
    }
    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(repair(args.source, args.output, args.receipt), indent=2))
