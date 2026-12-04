# Stereo Geometry, Monocular Metric Depth & GeoCalib-3D

Self-contained codebase, numerical evaluations, and 300-DPI figures for the **AIAA 3201 Computer Vision** depth estimation project spanning three coupled modules:

1. **Part 1 — Classical Stereo Reconstruction (Middlebury TrainingQ, 15 Pairs)**: Bidirectional Semi-Global Block Matching (`StereoSGBM`), reflection border padding vs unpadded ablations, left-right consistency filtering, region-wise (`nonoccluded` / `occluded`) diagnostics, and pinhole disparity-to-metric depth sensitivity.
2. **Part 2 — Monocular Metric Depth & Video Consistency (NYU Depth V2 + DAVIS)**: Zero-GT-intrinsics evaluation of frozen **UniDepthV2 ViT-S**, training-split camera-intrinsics sensitivity diagnosis (`N=795`), **Depth Anything V2 Small** vs **Video Depth Anything Small** 70-frame temporal consistency comparison, and depth-aware background blur rendering.
3. **Part 3 — `GeoCalib-3D` (Zero-GT-Intrinsics Post-Hoc Metric Calibration)**: Single-pass joint **inverse-depth monotone spline + predicted-focal / 3D geometry + Ridge-regularized internal ViT-S semantic prior + semantic-conditioned 2D spatial field**, trained strictly on the `795` official NYU training images (`249` scenes) with zero ground-truth intrinsics $K_{\text{true}}$ and evaluated with frozen parameters on the `654` official test images (`215` scenes).

Quick navigation: [Dependencies](requirements-reproduction.txt) | [Data and checkpoints](docs/REPRODUCTION.md#1-environment--pinned-inputs) | [Run and verify](#verification--running) | [Part 3 details](docs/PART3_GEOCALIB.md) | [AI assistance record](AI_USE_AND_PROMPTS.txt) | [Unified manifest](results/manifest.json)

The [4 December collaborator-audit resolution](docs/COLLABORATOR_AUDIT_RESOLUTION.md) lists the verified repairs, preserved numerical evidence, new post-hoc analysis, and limits of the cloud verification.

![AIAA 3201 Full Project Pipeline](results/figures/pipeline.png)

---

## Headline Results Across Parts 1–3

### Part 1: Middlebury Stereo Geometry (`results/part1_stereo/`)

Evaluated across all `15` rectified **Middlebury TrainingQ** pairs (`OpenCV 5.0.0`, 4 CPU threads, `1 px` explicit forward/backward left-right consistency check):

| Configuration | All-Pixel MAE (px) $\downarrow$ | Nonoccluded MAE (px) $\downarrow$ | Occluded MAE (px) | Valid Coverage $\uparrow$ | `≤ 1 px` Good Yield $\uparrow$ | Mean CPU Time / Pair |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `reflect_3way` (Primary) | **1.3608** | 1.0508 | 9.1413 | 74.33% | 64.98% | **54.3 ms** (`0.0543 s`) |
| `reflect_hh4` (Four-path HH4 Ablation) | **1.2984** | **0.9716** | 9.5002 | **74.64%** | **66.04%** | 168.3 ms (`0.1683 s`) |
| `unpad_3way` (Unpadded Left Border) | 1.4188 | 1.0977 | 8.7557 | 62.20% | 54.35% | 47.3 ms (`0.0473 s`) |

- Reflection border padding (`reflect101` left-margin pad) recovers `+12.13 pp` valid pixel coverage (`62.20% -> 74.33%`) while simultaneously reducing all-pixel MAE (`1.4188 -> 1.3608 px`) and improving `≤ 1 px` accuracy (`54.35% -> 64.98%`).
- `reflect_hh4` improves nonoccluded accuracy further (`0.9716 px`, `+1.05 pp` `≤ 1 px` yield) at `3.1x` the CPU runtime of `reflect_3way`.
- Full tables & sensitivity numbers: [stereo_summary.csv](results/part1_stereo/stereo_summary.csv), [stereo_regions_summary.csv](results/part1_stereo/stereo_regions_summary.csv), [disparity_sensitivity.csv](results/part1_stereo/disparity_sensitivity.csv), and all 15 visual panels under [`results/figures/part1_stereo/`](results/figures/part1_stereo/Motorcycle.png).

![Part 1 Stereo Reconstruction Example (Motorcycle)](results/figures/part1_stereo/Motorcycle.png)

The 4 December cloud replay verified all 75 original input hashes and reproduced the 45 scene/configuration disparity rows (maximum MAE difference `2.22e-16 px`). It additionally measures metric-depth errors via the supplied calibration; the original disparity tables and hardware timings remain preserved.

| Configuration | Z-MAE (m) | Z-RMSE (m) | Z-AbsRel | Valid GT coverage |
| :--- | ---: | ---: | ---: | ---: |
| `reflect_3way` | 0.04670 | 0.16117 | 0.016262 | 74.33% |
| `reflect_hh4` | 0.04398 | 0.15693 | 0.015184 | 74.64% |
| `unpad_3way` | 0.04644 | 0.15517 | 0.015974 | 62.20% |

These are equal-scene means over each method's retained valid predictions; their different coverage prevents interpreting the errors as a common-pixel ranking. See the [new depth summary](results/part1_stereo/stereo_metric_depth_summary.csv), [per-scene values](results/part1_stereo/stereo_metric_depth_per_scene.csv), and [input/parity receipt](results/part1_stereo/audit_stereo_replay.json). Refreshed figures use valid-pixel P2–P98 depth limits, near-bright colors and gray invalid pixels.

---

### Part 2: Monocular Camera Diagnostic & Video Depth Consistency (`results/part2_depth_video/`)

- **Camera Intrinsics Sensitivity (`N=795` NYU Training Split Only)**:
  - **UniDepthV2 ViT-S** (RGB-only, unknown $K$): `AbsRel = 0.117945`, `RMSE = 0.430373 m`, `delta1 = 0.884173` (training `median(GT / raw) = 0.9561`).
  - **UniDepthV2 ViT-S** (with known ground-truth $K$): `AbsRel = 0.097094`, `RMSE = 0.396178 m`, `delta1 = 0.920460`.
  - Predicted normalized focal ratio correlates significantly with the per-image `median(raw / GT)` scale ratio (training median `1.0459`; the inverse direction of the calibration ratio above; image-level `Pearson r = 0.5231`, `p = 4.76e-57`; `Spearman r = 0.4085`, `p = 2.53e-33`; [camera_diagnostic.json](results/part2_depth_video/camera_diagnostic.json)).
- **Backbone Compute Profile (NVIDIA A40, [efficiency_summary.csv](results/part2_depth_video/efficiency_summary.csv))**:
  - **UniDepthV2 ViT-S** (`490x644`, internal FP16 autocast): `25.0 ms/img`, `498 MiB` peak allocated.
  - **Depth Anything V2 Small** (`518x924`, FP32): `58.1 ms/frame`, `375 MiB` peak allocated; `70`-frame mean adjacent disparity change `0.103695`.
  - **Video Depth Anything Small** (`518x924`, FP16 autocast): `61.8 ms/frame`, `2,689 MiB` peak allocated; `70`-frame mean adjacent disparity change `0.103065` (official `davis_rollercoaster.mp4` contains `70` frames total, so `--limit 100` processes all `70` frames; `depthlab.render_video` renders consistent foreground/background separation under [`results/figures/part2_video/`](results/figures/part2_video/video_frame_35.png) and packages `relative_depth_comparison.mp4` and `depth_aware_blur.mp4` into the git-ignored Canvas deliverable `outputs/reproduction/delivery/depth_results.zip`).

The video statistic is unaligned normalized frame difference, not an isolated flicker measure: camera/object motion contributes, and the `0.61%` mean difference is small. Each model has its own clip-wise normalization, so a shared `0.55` blur threshold does not imply matched physical focal planes. Boundary halos remain in the archived application; Part 3 metric calibration is not applied to this clip without a metric/camera evaluation protocol.

![Part 2 Camera Intrinsics Diagnostic & Raw Examples](results/figures/part2_nyu/camera_diagnostic.png)

![Part 2 Video Framewise vs Temporal Depth Comparison](results/figures/part2_video/video_frame_35.png)

---

### Part 3: `GeoCalib-3D` Official 654-Image Test Benchmark (`results/part3_geocalib/`)

Single-pass methods share the RGB-only **UniDepthV2 ViT-S** prediction arrays (`480x640` RGB input -> `490x644` network resolution, official internal FP16 autocast) with zero ground-truth intrinsics $K_{\text{true}}$, `5`-fold / `4`-seed (`20261031, 42, 100, 20261121`) training-only selection (`795` images / `249` scenes), locked parameters (`test_read: false`, `frozen_geocalib_model.json` SHA-256 `816f799a...`), and frozen-model evaluation on `654` test images (`215` scenes). Flip-TTA also uses predictions from a mirrored forward pass. Earlier development inspected aggregate test errors, so these scores describe a reused benchmark. Part 3 composite latencies (`43.04 / 46.93 / 92.78 ms/img`) and peak allocated VRAM (`raw`: `507.18 MiB`, `geocalib_3d` `float64` GPU post: `511.74 MiB`, `geocalib_3d_flip`: `521.73 MiB`) use separate backbone and cached-postprocessing timing measurements and recorded peak-memory values from an **NVIDIA GeForce RTX 4060 Laptop GPU** (distinct from Part 2's **NVIDIA A40** `25.0 ms/img` / `498 MiB` backbone profile):

| Method | Track (`Passes`) | Params (`Raw / Eff.DoF`) | Train OOF `AbsRel` | OOF `RMSE` (m) | OOF `delta1` | Test `AbsRel` $\downarrow$ | Test `RMSE` (m) $\downarrow$ | Test `delta1` $\uparrow$ | End-to-End RTX 4060 (`ms/img`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw` (UniDepthV2 ViT-S) | 1-Pass (`1x`) | `0 / 0.0` | 0.117945 | 0.430373 | 0.884173 | 0.114540 | 0.398839 | 0.892293 | `43.04` |
| `global_scale` | 1-Pass (`1x`) | `1 / 1.0` | 0.105587 | 0.416395 | 0.897421 | 0.102033 | 0.389248 | 0.899513 | `—` |
| `monotone_spline` (RMSE-only) | 1-Pass (`1x`) | `6 / 6.0` | 0.103380 | 0.404847 | 0.901091 | 0.100827 | 0.386977 | 0.903253 | `65.02` (legacy NumPy post) |
| `geo_focal_3d` (Geometry-Only) | 1-Pass (`1x`) | `25 / 25.0` | 0.092502 | 0.379230 | 0.926687 | 0.086535 | 0.349250 | 0.935017 | `47.75` (CPU post) |
| `geosem_scale` (Semantic Scale) | 1-Pass (`1x`) | `1688 / 134.3` | 0.087323 | 0.369819 | 0.931481 | **0.082977** | 0.341153 | **0.938765** | `—` |
| **`geocalib_3d` (Primary)** | **1-Pass (`1x`)** | `5018 / 146.9` | **0.086894** | **0.366619** | **0.932284** | **0.083024** | **0.340792** | **0.938413** | **`46.93`** (`43.04 + 3.89`) |
| `geocalib_3d_flip` (Flip-TTA Track B) | 2-Pass (`2x`) | `5024 / 150.9` | 0.086697 | 0.366778 | 0.932848 | 0.083189 | **0.339846** | 0.938350 | `92.78` (`87.17 + 5.61`) |

The spline control uses an RMSE-only objective and its recorded latency uses NumPy, whereas joint heads use Torch CPU/GPU paths. These are explicitly different objective/backend controls. `flip_geo_only` in the full technical table is a historical double-flip ablation; current code corrects that wrapper without changing primary-model parameters or substituting fresh scores.

- **10,000-Replicate Test Scene-Cluster Bootstrap (one-sided p-values) (`215` Scenes, [test_paired_bootstrap.csv](results/part3_geocalib/test_paired_bootstrap.csv))**:
  - **`geocalib_3d` vs `monotone_spline`**: `AbsRel +0.017803` (`95% CI [+0.013784, +0.022111]`, `p < 10^-4`), `RMSE +0.046185 m` (`95% CI [+0.034878, +0.058758]`), `delta1 +3.52 pp` (`95% CI [+0.023056, +0.049139]`).
  - **`geocalib_3d` vs `geo_focal_3d`**: `AbsRel +0.003512` (`95% CI [+0.001204, +0.005810]`, `p = 0.0008`), `RMSE +0.008458 m` (`95% CI [+0.003151, +0.013915]`, `p = 0.0011`), `delta1 +0.34 pp` (`95% CI [-0.000169, +0.007285]`, `p = 0.0299`; meanwhile `geosem_scale` achieves `+0.37 pp` with `CI [+0.000340, +0.007501]`, `p = 0.0145`).
  - **2-Pass Flip-TTA Negative Finding**: `geocalib_3d_flip` (`2x` ViT-S passes, `92.78 ms/img`) is statistically indistinguishable from single-pass `geocalib_3d` (`46.93 ms/img`) on `AbsRel` (`-0.000166`, `p = 0.7086`) and `delta1` (`-0.000063`, `p = 0.5210`). Flip-TTA has a slightly lower RMSE point estimate and no reliable gain under the paired bootstrap. We retain single-pass `geocalib_3d` for its lower latency.
- **Spatial-head boundary**: Compared with the simpler `geosem_scale`, the main model has no reliable aggregate test gain under the added [paired scene bootstrap](results/part3_geocalib/audit_semantic_bootstrap.csv). It remains selected by training OOF; the test results do not justify switching models.
- **Post-hoc Left-Tail Focal Case Analysis**:
  - Without semantic disambiguation, predicted focal calibration over-scales close-range false focal alarms (`#839` kitchen counter: `geo_focal_3d` `AbsRel 0.2683 / delta1 0.5125 -> geocalib_3d 0.1699 / 0.9034`) (raw `0.0806 / 0.9341`, still better than either calibration) while internal encoder features (`sem_shift = -0.098` on `#839` vs `+0.097` on open-room `#1151`) mitigate false alarms and correct open-room scale compression (`#1151`: `0.0929 -> 0.0576`, `delta1 99.57%`).

![GeoCalib-3D Dual-Track Ablations and Bootstrap 95% CIs](results/figures/part3_geocalib/fig2_ablation_and_ci.png)

![GeoCalib-3D Mechanism and Spatial Bias](results/figures/part3_geocalib/fig3_mechanism_and_spatial_bias.png)

---

## Repository Structure

```text
depthlab/                       Clean standalone package covering Parts 1, 2 & 3
  __init__.py, data.py, metrics.py, prepare.py, cache.py, cache_subset.py
  inference_backend.py, stereo.py, infer_nyu.py, infer_video.py, render_video.py, diagnose.py, verify.py
  geocalib_io.py, geocalib_cache.py, geocalib_diagnose.py, geocalib_model.py, geocalib_evaluate.py, geocalib_figures.py
docs/
  PART3_GEOCALIB.md             Full Part 3 technical report (oracles, 26-candidate CV, test evaluation, mechanism)
  REPRODUCTION.md               End-to-end environment, inputs, CLIs, and verification guide
results/
  manifest.json                 Unified SHA-256 integrity manifest across all delivered code, tables & figures
  part1_stereo/                 Middlebury 15-scene CSVs, region/sensitivity tables & runtime JSON
  part2_depth_video/            NYU camera diagnostic, A40 efficiency, and DAVIS video temporal CSVs/JSONs
  part3_geocalib/               Frozen GeoCalib-3D JSON, train-only OOF/diag tables, 654-test tables & CIs
  figures/                      Clean 300-DPI visual figures (pipeline, part1_stereo, part2_nyu, part2_video, part3_geocalib)
scripts/
  run_baselines.sh              End-to-end inference & stereo baseline runner
  run_evaluation.sh             Frozen SHA-256-verified held-out evaluation replay
  slurm_gpu.sh                  Optional SLURM GPU launcher
tests/                          Unit, regression & artifact integrity tests (incl. test_part3_geocalib.py)
data/, third_party/, outputs/   External datasets, upstream checkouts, and large array caches (git-ignored)
requirements-reproduction.txt   Pinned Python reproduction dependencies
requirements-linux-cu128.lock.txt
```

---

## Verification & Running

```bash
# Linux (from repository root)
python -m depthlab.verify --manifest results/manifest.json
python -m pytest -q
```

```powershell
# Windows (PowerShell, inside an activated Python environment; skips POSIX fcntl/bash & optional video-recovery tests)
python -m depthlab.verify --manifest results/manifest.json
python -m pytest -q --ignore=tests/test_video_recovery.py -k "not shell_defaults and not writer_crash_resume"
```

```bash
# Optional end-to-end baseline inference & frozen replay (requires local data/, third_party/, outputs/)
bash scripts/run_baselines.sh data third_party outputs outputs/reproduction
bash scripts/run_evaluation.sh data outputs outputs/reproduction/part3_geocalib

# Create depth_results.zip from the completed video caches.
python -m depthlab.render_video --frames outputs/frames \
  --image-predictions outputs/video_image --video-predictions outputs/video_temporal \
  --results outputs/reproduction/figures/part2_video \
  --metrics-dir outputs/reproduction/part2_depth_video --output outputs/reproduction/delivery
```

See [docs/REPRODUCTION.md](docs/REPRODUCTION.md) for dataset/weight setup, individual CLI entrypoints (`--help`), and programmatic inference usage.

---

## Sources and Licenses

- [Middlebury Stereo Evaluation](https://vision.middlebury.edu/stereo/submit3/), and Hirschmuller, *Stereo Processing by Semiglobal Matching and Mutual Information*, TPAMI 2008.
- [OpenCV StereoSGBM](https://docs.opencv.org/4.x/d2/d85/classcv_1_1StereoSGBM.html).
- [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), Silberman et al., ECCV 2012.
- [UniDepthV2](https://arxiv.org/abs/2502.20110) and [official repository](https://github.com/lpiccinelli-eth/UniDepth) (CC BY-NC 4.0).
- [Depth Anything V2](https://arxiv.org/abs/2406.09414) and [official repository](https://github.com/DepthAnything/Depth-Anything-V2) (Apache 2.0).
- [Video Depth Anything](https://arxiv.org/abs/2501.12375) and [official repository](https://github.com/DepthAnything/Video-Depth-Anything) (Apache 2.0).
