# End-to-End Reproduction Guide

The delivered modules and evidence verify against [`results/manifest.json`](../results/manifest.json). Reproduction writes to `outputs/reproduction/` by default so archived `results/` remains intact. Large datasets (`data/`), pinned upstream repositories (`third_party/`), and cached array outputs (`outputs/`) stay outside Git with explicit SHA-256 checksums.

---

## 1. Environment & Pinned Inputs

Use Linux + Python 3.10 with [`requirements-reproduction.txt`](../requirements-reproduction.txt) (referencing the pinned PyTorch 2.8 / CUDA 12.8 environment [`requirements-linux-cu128.lock.txt`](../requirements-linux-cu128.lock.txt)) for full backbone GPU reproduction, or an activated Windows Python 3.10+ environment for manifest verification and the platform-compatible unit tests. Cache writers use POSIX `fcntl`, so Linux is the reference platform for full inference, replay, and cache-backed figure regeneration.

Upstream Git checkouts and local checkpoints are verified by commit revision and SHA-256 digest:

| Upstream Repository | Pinned Commit | Local Directory |
| :--- | :--- | :--- |
| [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) | `8d8cfe4c7ee15297099983607febf0d4f32eb3d6` | `third_party/UniDepth` |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) | `a561b849ebae10a6f5ef49e26c83cbbcd36c71bf` | `third_party/Depth-Anything-V2` |
| [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) | `4f5ae23172ba60fd7bc11ef671cca678842c7072` | `third_party/Video-Depth-Anything` |

| Dataset / Weight Input | Expected Local Path |
| :--- | :--- |
| [NYU Depth V2 labeled `.mat`](https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat) | `data/nyu_depth_v2_labeled.mat` |
| [Official NYU `splits.mat`](https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat) | `data/splits.mat` |
| [Middlebury TrainingQ data](https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-data-Q.zip) & [GT](https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-GT0-Q.zip) | `data/MiddEval3-data-Q.zip`, `data/MiddEval3-GT0-Q.zip` |
| DAVIS clip (`davis_rollercoaster.mp4`, `70` total frames @ `24 FPS`; `--limit 100` decodes all `70` available frames) | `data/davis_rollercoaster.mp4` |
| [UniDepthV2 ViT-S config + safetensors](https://huggingface.co/lpiccinelli/unidepth-v2-vits14/tree/main) | `data/weights/unidepth_v2_vits14/` |
| [Depth Anything V2 Small checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/tree/main) | `data/weights/depth_anything_v2_small/depth_anything_v2_vits.pth` |
| [Video Depth Anything Small checkpoint](https://huggingface.co/depth-anything/Video-Depth-Anything-Small/tree/main) | `data/weights/video_depth_anything_small/video_depth_anything_vits.pth` |

Evaluation protocol invariants ([`depthlab/metrics.py`](../depthlab/metrics.py)): official `795 / 654` train/test split (`249` train / `215` test disjoint scenes), NYU Eigen crop `[45:471, 41:601]`, ground-truth validity `(0.001, 10.0) m`, output depth clipping `[0.001, 10.0] m`, and equal per-image metric averaging (`AbsRel`, `RMSE`, `delta1`).

---

## 2. Running Parts 1 & 2 Pipelines

```bash
export METRIC_PYTHON=/path/to/reproduction/python
export VIDEO_PYTHON="$METRIC_PYTHON"

# Extract datasets & verify official NYU splits
"$METRIC_PYTHON" -m depthlab.prepare --data-root data --output outputs/reproduction/part2_depth_video/data_summary.json

# Part 1: Stereo ablations, disparity/metric-depth diagnostics, and timing (arrays are opt-in with --save-arrays)
"$METRIC_PYTHON" -m depthlab.stereo --data-root data --output outputs/reproduction/part1_stereo --figures-dir outputs/reproduction/figures/part1_stereo

# Part 2: RGB-only UniDepthV2 cache, known-K training cache & diagnostic, and DAVIS video models + bokeh render
"$METRIC_PYTHON" -m depthlab.infer_nyu --data-root data --source third_party/UniDepth --weights data/weights/unidepth_v2_vits14 --output outputs/nyu_rgb
"$METRIC_PYTHON" -m depthlab.infer_nyu --data-root data --source third_party/UniDepth --weights data/weights/unidepth_v2_vits14 --output outputs/nyu_known --split train --known-intrinsics
"$METRIC_PYTHON" -m depthlab.diagnose --data-root data --predictions outputs/nyu_rgb --known-predictions outputs/nyu_known --output outputs/reproduction/part2_depth_video
"$VIDEO_PYTHON" -m depthlab.infer_video --method decode --video data/davis_rollercoaster.mp4 --output outputs/frames
"$VIDEO_PYTHON" -m depthlab.infer_video --method image --source third_party/Depth-Anything-V2 --weights data/weights/depth_anything_v2_small/depth_anything_v2_vits.pth --frames outputs/frames --output outputs/video_image
"$VIDEO_PYTHON" -m depthlab.infer_video --method video --source third_party/Video-Depth-Anything --weights data/weights/video_depth_anything_small/video_depth_anything_vits.pth --frames outputs/frames --output outputs/video_temporal
"$VIDEO_PYTHON" -m depthlab.render_video --frames outputs/frames --image-predictions outputs/video_image --video-predictions outputs/video_temporal --results outputs/reproduction/figures/part2_video --metrics-dir outputs/reproduction/part2_depth_video --output outputs/reproduction/delivery
"$METRIC_PYTHON" -m depthlab.summarize_baselines --outputs outputs --output outputs/reproduction/part2_depth_video
```

> **Canvas Deliverable (`depth_results.zip`)**: `depthlab.render_video` automatically writes the git-ignored Canvas archive `outputs/reproduction/delivery/depth_results.zip`, containing `relative_depth_comparison.mp4` and `depth_aware_blur.mp4` across all `70` frames of `davis_rollercoaster.mp4`.

Or run the bundled shell pipeline directly:

```bash
bash scripts/run_baselines.sh data third_party outputs outputs/reproduction
```

---

## 3. Running & Replaying Part 3 (`GeoCalib-3D`)

The frozen parameter artifact is [`results/part3_geocalib/frozen_geocalib_model.json`](../results/part3_geocalib/frozen_geocalib_model.json) (`SHA-256 = 816f799a82784d86d8985ee255607fa6a7d2806c09c3df423be038654fc14ebd`). It binds dataset/split/cache digests, all `795` training IDs (`test_read: false`), and parameters for `11` archived evaluation methods. Its `source_sha256` values were updated after code cleanup and are a compatibility-era source snapshot, **not proof of the exact source used for the original fit**. Legacy `GeoOnlySpec` keys (`ridge_lam`, `ridge_features`) remain in the frozen JSON; current fitting need not reproduce that historical serialization. The artifact stays byte-identical rather than rewriting its history.

### 3.1 Replay Held-Out 654-Image Evaluation (Zero Retraining)

```bash
# Frozen-parameter replay into a fresh directory, using verified caches under outputs/
# Build semantic/flip caches first if they are not already present (Section 3.2).
bash scripts/run_evaluation.sh data outputs outputs/reproduction/part3_geocalib
```

Equivalent direct Python CLI:

```bash
"$METRIC_PYTHON" -m depthlab.geocalib_evaluate \
  --data-root data \
  --orig-preds outputs/nyu_rgb \
  --aux-dir outputs/nyu_rgb_aux \
  --flip-dir outputs/nyu_rgb_flip \
  --frozen-model results/part3_geocalib/frozen_geocalib_model.json \
  --expected-model-sha256 816f799a82784d86d8985ee255607fa6a7d2806c09c3df423be038654fc14ebd \
  --oof-summary results/part3_geocalib/oof_ablation_summary.csv \
  --output outputs/reproduction/part3_geocalib
```

The primary `geocalib_3d` and `geocalib_3d_flip` parameters and formulas are unchanged. The historical `flip_geo_only` wrapper had a second principal-point flip; current code corrects it, so that ablation's fresh metrics should not be expected to reproduce its archived row. The saved benchmark was reused during development; replaying locked parameters is not a new one-shot evaluation. The historical `git_head_at_eval` remains the execution commit, not the latest repository commit.

Runtime outputs are new measurements, not replacements for the separately recorded RTX 4060 full-pipeline peak-memory fields. Use a new output directory for each replay; the script no longer passes `--force`. The archived source provenance and independent profiling fields are preserved in `results/`.

### 3.2 Auxiliary Cache, Training-Only Diagnosis & Refitting CLIs

Inspect `--help` on any module for all flags:

```bash
# 1. Extract internal ViT-S semantic features (outputs/nyu_rgb_aux/) & 2-pass horizontal-flip cache (outputs/nyu_rgb_flip/)
"$METRIC_PYTHON" -m depthlab.geocalib_cache build \
  --data-root data --source third_party/UniDepth --weights data/weights/unidepth_v2_vits14 \
  --orig-preds outputs/nyu_rgb --aux-out outputs/nyu_rgb_aux --flip-out outputs/nyu_rgb_flip

# 2. Run training-only (795 images) oracle ceiling, CV R^2 & left-tail diagnosis
"$METRIC_PYTHON" -m depthlab.geocalib_diagnose --help

# 3. Four-seed 5-fold scene-disjoint CV or full-train parameter fit (795 train only)
"$METRIC_PYTHON" -m depthlab.geocalib_model --help

# 4. Inspect data-backed figure regeneration; table-only mode below needs no predictions
"$METRIC_PYTHON" -m depthlab.geocalib_figures --help
```

### Historical Tables and Current Reproduction Scope

- The delivered four-seed OOF summaries, per-image/fold tables, learning curves, and paired bootstrap records were collected by the original research workflow. The repaired `run_cv_study` entrypoint runs all four seeds by default and 10/25/50/100% training-scene learning curves, emitting all six CSVs with the archived column contracts. `--seeds 20261031 --skip-learning-curves` explicitly requests a smaller run: it records only that seed and leaves the learning table empty, never substituting archived measurements. The new selection JSON separates freshly computed choices from historical frozen choices. Full CV was not rerun during this audit; schema compatibility and synthetic orchestration tests do not establish byte-identical reproduction of the historical study.
- The archived Part 2 A40 runtime JSON files record PyTorch 2.4.1 or 2.1.1+cu121 and their original warmup counts. The lockfile targets the later PyTorch 2.8/CUDA 12.8 reproduction environment; current warmups and dependency versions differ. `depthlab.summarize_baselines` now derives a new efficiency table and provenance from the current runtime logs rather than copying historical timings.
- The RTX 4060 full-pipeline memory peaks were recorded separately from the cached-postprocessing timer, without a standalone profiling log in this repository. A fresh CPU-only run cannot reproduce those GPU fields; preserving the archived measurement and reporting its scope is preferable to filling missing measurements.
- Training diagnosis exports now use schema version 2 and compute raw depth-bin errors before reporting `gain_geo_vs_raw`; the old generator erroneously inserted spline-vs-geometry gain there. The current CLI also emits `diag_worst20_geo.csv` and matches the archived `oof_*` oracle labels. Additional current diagnostics are not evidence that an archived CSV was generated by the current source byte for byte.
- The frozen JSON and historical numeric CSVs are preserved. The independent audit's additional semantic-vs-spatial bootstrap is derived only from stored per-image results, with source hashes and seed in its accompanying provenance; it does not rerun predictions.

Table-derived figures can be regenerated without data downloads or backbone inference:

```bash
python -m depthlab.geocalib_figures --tables-only \
  --output-dir outputs/reproduction/figures/part3_geocalib \
  --figures-root outputs/reproduction/figures
```

This generates the overview, camera diagnostic, and Part 3 figures 1–4 from saved CSV/JSON. NYU RGB/GT/error panel regeneration and the video application require their original datasets and prediction caches. For archived Fig. 5, `scripts/repair_archived_figure_labels.py` instead performs a SHA-256-gated display-only correction: the first case label changes from “Fixed” to “Mitigated” and a GT legend is appended using the original `turbo` limits `[0.5, 6.0] m`. Every original panel pixel is preserved; the JSON receipt verifies equality outside the title rectangle. `scripts/repair_archived_video_footers.py` similarly corrects only the three application-image footers. This is not new neural inference or a regeneration of scientific data.

Stereo figures and the supplemental metric-depth tables were regenerated in the cloud using `scripts/audit_stereo_reproduction.py`: it obtains the official quarter-resolution training inputs, verifies their 75 stored hashes, and compares all 45 scene/configuration rows against the archived disparity scores. Current diagrams/plots and original submission media are separate artifacts: the report PDF, Overleaf project, videos and Canvas packages are not modified by this repository audit.

### 3.3 Direct Programmatic Inference Without Ground Truth

```python
from depthlab.geocalib_model import (
    assemble_semantic_vector,
    apply_geocalib_model,
    load_frozen_geocalib,
)

frozen = load_frozen_geocalib(
    "results/part3_geocalib/frozen_geocalib_model.json",
    expected_sha256="816f799a82784d86d8985ee255607fa6a7d2806c09c3df423be038654fc14ebd",
)
model = frozen["models"][frozen["primary_single_pass_method"]]  # "geocalib_3d"
x_sem = assemble_semantic_vector("all_sp", cls_orig, patch_mean, patch_std, depth_feat_stats)
calibrated_480x640 = apply_geocalib_model(
    raw_depth_480x640,
    pred_k_3x3,
    model,
    conf_summary=conf_summary_17,
    cached_sem=x_sem,
    use_torch_fast=True,
)
```

---

## 4. Integrity Verification & Test Suite

[`depthlab/verify.py`](../depthlab/verify.py) checks every code file, test, script, doc, CSV/JSON table, and PNG figure listed in [`results/manifest.json`](../results/manifest.json) using Python's standard library only:

```bash
# Linux
python -m depthlab.verify --manifest results/manifest.json
python -m pytest -q
```

```powershell
# Windows (PowerShell, inside an activated Python environment; skips POSIX fcntl/bash & optional video-recovery tests)
python -m depthlab.verify --manifest results/manifest.json
python -m pytest -q --ignore=tests/test_video_recovery.py -k "not shell_defaults and not writer_crash_resume"
```
