"""Cloud CPU replay on hash-matched Middlebury trainingQ inputs, with new plots."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from depthlab.stereo import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    archives = []
    for filename in ("MiddEval3-data-Q.zip", "MiddEval3-GT0-Q.zip"):
        url = f"https://vision.middlebury.edu/stereo/submit3/zip/{filename}"
        path = root / filename
        if not path.exists():
            request = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://vision.middlebury.edu/stereo/submit3/",
            })
            with urllib.request.urlopen(request, timeout=90) as response, path.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
        archives.append({"url": url, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                target = (root / member.filename).resolve()
                if not target.is_relative_to(root):
                    raise ValueError("Dataset archive path escapes the data root")
                # The official quarter-resolution input ZIP includes test pairs;
                # this replay only extracts training inputs with available GT.
                if member.filename.startswith("MiddEval3/trainingQ/"):
                    archive.extract(member, root)
    baseline = json.loads((ROOT / "results/part1_stereo/stereo_runtime.json").read_text())
    hashes = baseline["input_sha256"]
    for name, expected in hashes.items():
        path = root / "MiddEval3/trainingQ" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input differs from the historical experiment: {name}")
    destination = args.output / "stereo_replay"
    if destination.exists():
        raise FileExistsError("Use a fresh replay output directory")
    actual = run(root, destination, threads=4,
                 figures_dir=args.output / "figures/part1_stereo")
    keys = ["scene", "configuration"]
    expected = pd.read_csv(ROOT / "results/part1_stereo/stereo_per_scene.csv").set_index(keys).sort_index()
    current = actual.set_index(keys).sort_index()
    if not current.index.equals(expected.index):
        raise AssertionError("Replay did not cover the same 15 scenes and 3 configurations")
    metrics = ["mae_px", "valid_fraction", "valid_pixels", "gt_pixels", "good1_yield"]
    max_differences = {}
    for metric in metrics:
        a, b = current[metric].to_numpy(), expected[metric].to_numpy()
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-6, err_msg=metric)
        max_differences[metric] = float(np.max(np.abs(a-b)))
    runtime = json.loads((destination / "stereo_runtime.json").read_text())
    receipt = {
        "scope": "Fresh cloud CPU replay of unchanged stereo matching; no neural inference or model training.",
        "archived_input_hashes_verified": len(hashes), "archives": archives,
        "scenes": 15, "configurations": 3, "opencv": runtime["opencv"],
        "source_sha256": runtime["source_sha256"], "max_abs_difference_from_archived_disparity_metrics": max_differences,
        "metric_depth_policy": runtime["metric_depth_policy"],
        "timing_policy": "Cloud timing is not a replacement for historical hardware measurements.",
        "plot_policy": "Fresh depth plots use valid-pixel P2/P98, reversed viridis (near bright), and gray invalid pixels.",
    }
    (destination / "audit_stereo_replay.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
