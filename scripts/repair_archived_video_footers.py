"""Correct archived application-panel footers without changing image or blur pixels.

Inputs are the original fb1f46f PNGs. The 28-pixel footer band is replaced
with the corrected application description from depthlab.render_video;
every pixel in the RGB/blur panels and header is preserved exactly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SOURCE_COMMIT = "fb1f46fa448cef87e4442e7366fb186c77596b80"
SOURCE_SHA256 = {
    0: "22f05d95d2c9a259d2690f30c017f407ac429d7291c6e085c25876b5cb5ec025",
    35: "a48c12e07588976a862f2ad6040fe405c7db950e54a9ffe7df38a3155021fee8",
    69: "e983e1c2e65160aebd9407b90c08aeaa86ab96f651bd8cf4fd6ad322c6c9aa2f",
}
SOURCE_WH = (1920, 424)
FOOTER_RECT = (0, 396, 1920, 424)
SCOPE = "Background blur: normalized focus 0.55; independent ranges, not a common metric plane."


def _compose(source: np.ndarray, frame: int) -> np.ndarray:
    if frame not in SOURCE_SHA256:
        raise ValueError("Only archived application frames 0, 35 and 69 are supported")
    width, height = SOURCE_WH
    if source.shape != (height, width, 3) or source.dtype != np.uint8:
        raise ValueError("Unexpected archived frame dimensions or RGB dtype")
    text = f"{SCOPE} Frame {frame+1}/70, 24 FPS"
    (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .52, 1)
    x, y = 12, height-8
    if x+text_width >= width or y-text_height < FOOTER_RECT[1] or y+baseline >= height:
        raise ValueError("Replacement footer would clip the annotation-only band")
    output = source.copy()
    output[FOOTER_RECT[1]:] = 245
    cv2.putText(output, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .52,
                (30, 30, 30), 1, cv2.LINE_AA)
    if not np.array_equal(output[:FOOTER_RECT[1]], source[:FOOTER_RECT[1]]):
        raise AssertionError("An archived header or scientific panel pixel changed")
    return output


def repair(source_path: Path, output_path: Path, frame: int,
           receipt_path: Path | None = None) -> dict:
    if frame not in SOURCE_SHA256:
        raise ValueError("Unknown archived frame")
    raw = source_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SOURCE_SHA256[frame]:
        raise ValueError("Source SHA-256 does not match the archived fb1f46f application frame")
    source = np.array(Image.open(source_path).convert("RGB"))
    output = _compose(source, frame)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output).save(output_path)
    if not np.array_equal(np.array(Image.open(output_path)), output):
        raise AssertionError("PNG roundtrip altered frame pixels")
    result = {
        "source_commit": SOURCE_COMMIT,
        "source_path": f"results/figures/part2_video/application_frame_{frame:02d}.png",
        "source_sha256": digest,
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "dimensions_wh_unchanged": list(SOURCE_WH),
        "replaced_footer_rectangle_xyxy": list(FOOTER_RECT),
        "original_pixels_preserved_outside_footer": SOURCE_WH[0]*FOOTER_RECT[1],
        "outside_footer_pixel_equality": True,
        "footer": f"{SCOPE} Frame {frame+1}/70, 24 FPS",
        "scope": "Display-only footer correction; RGB/blur/header pixels unchanged; no inference, evaluation or blur modification.",
    }
    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frame", required=True, type=int, choices=[0, 35, 69])
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(repair(args.source, args.output, args.frame, args.receipt), indent=2))
