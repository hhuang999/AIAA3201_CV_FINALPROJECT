"""Summarize current baseline runtime records without substituting archived timings."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cache import sha256


RUNTIMES = (
    ("nyu_rgb", "UniDepthV2 RGB-only"),
    ("nyu_known", "UniDepthV2 known camera, training"),
    ("video_image", "Depth Anything V2 Small"),
    ("video_temporal", "Video Depth Anything Small"),
)


def summarize(outputs, output):
    outputs, output = Path(outputs), Path(output)
    rows, provenance = [], {}
    for folder, label in RUNTIMES:
        path = outputs / folder / "runtime.json"
        runtime = json.loads(path.read_text(encoding="utf-8"))
        seconds = float(runtime["mean_seconds"])
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid mean_seconds in {path}")
        hw = runtime.get("network_hw")
        rows.append({"model": label, "gpu": runtime.get("gpu", runtime.get("device", "not recorded")),
                     "precision": runtime.get("precision", "not recorded"),
                     "network_hw": "x".join(map(str, hw)) if hw else "not recorded",
                     "seconds_per_image_or_frame": seconds,
                     "peak_allocated_mib": runtime.get("peak_allocated_mib"),
                     "peak_reserved_mib": runtime.get("peak_reserved_mib")})
        provenance[folder] = {"source": path.as_posix(), "sha256": sha256(path),
                              "torch": runtime.get("torch"), "cuda": runtime.get("cuda"),
                              "warmup_images": runtime.get("warmup_images"),
                              "warmup_frames": runtime.get("warmup_frames"),
                              "timing_scope": runtime.get("scope")}
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "efficiency_summary.csv", index=False)
    (output / "efficiency_provenance.json").write_text(json.dumps({
        "scope": "Current runtime logs only; device, environment and warmup may differ from the archived A40 experiment.",
        "runtimes": provenance}, indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, default=Path("outputs/reproduction/part2_depth_video"))
    args = parser.parse_args()
    summarize(args.outputs, args.output)
