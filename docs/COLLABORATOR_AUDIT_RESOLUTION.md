# Collaborator audit resolution — 4 December 2026

The audit was checked against `fb1f46fa448cef87e4442e7366fb186c77596b80`. Confirmed defects were repaired in the existing `depthlab` architecture. GitHub Actions runs the regression suite, recomputes explicitly post-hoc statistics from stored rows, renders corrected repository figures, and replays classical stereo against hash-matched public training data. It does not train a new neural model or reevaluate NYU test predictions.

The frozen GeoCalib model remains byte-identical: `816f799a82784d86d8985ee255607fa6a7d2806c09c3df423be038654fc14ebd`. All pre-audit numerical CSVs and model/runtime/diagnostic JSONs remain unchanged. The sole historical metadata exception is `test_evaluation_receipt.json`: its misleading one-shot flag and path separators are corrected, while its actual evaluation commit is retained. New analysis files have separate names and provenance.

## Findings and actions

| Audit ID | Verified finding and repair | Evidence / remaining boundary |
| --- | --- | --- |
| P0-1 | Removed the second principal-point unmirroring in `geocalib_flip_geo`. Corrected the claim that the archived wrapper removed `cx_off`. | Regression checks inspect the consumed intrinsics. The original `flip_geo_only` row is explicitly a buggy historical ablation; no corrected score is invented. Main clean/extended models retain their formulas and parameters. |
| P0-2 | Implemented the spline Torch fast path, checked extrapolation parity, and compute the actual non-dominated latency/error frontier. Missing timings and nonfinite points are handled. | The original six-parameter model is retained and labelled **RMSE-only**; its recorded NumPy timing is not presented as a matched-backend benchmark. A balanced-loss refit is a new experiment, not silently substituted here. |
| P0-3 | Aligned README, technical documentation, and receipt on the reused-benchmark history. Removed hardcoded test-case IDs and labels from core evaluation. | `geocalib_posthoc.py` selects cases after scoring from saved diagnostics or explicit CLI IDs. Model inference does not consume these labels. The true historical evaluation commit is not changed to the latest commit. |
| P0-4 | Fixed diagnosis-directory collisions, completed baseline orchestration, separated fresh outputs from archived results, added measured post-only CUDA-memory fields, repaired oracle/depth-gain exports, added real runtime/video summary generation, and made stereo arrays opt-in. | CV now supports four seeds, learning curves, and all six CSV contracts, with fresh selection metadata distinct from frozen choices. Small synthetic orchestration/fitting checks pass in CI; full 795-image CV has not been rerun. The old frozen source-hash/spec serialization is documented as historical rather than rewritten. |
| P1-1 | Added the missing semantic-scale versus spatial-head bootstrap; limited the pipeline's positive-CI claim to AbsRel/RMSE versus geometry; corrected independent AR/delta1 highlighting. | All three semantic-versus-spatial 95% intervals cross zero. The training-OOF-selected main model is retained; there is no test-driven model replacement. |
| P1-2 | Select Ridge/PCA rows independently for scale and radial targets in plots and diagnosis exports. | Geometry's radial R² `0.0665` is shown above patch features' `0.0554`. These are exploratory non-nested maxima, not unbiased new generalization estimates. |
| P1-3 | Added the raw baseline to case comparisons and changed “Fixed” to “Mitigated”. | The false-alarm examples still regress relative to raw depth. Archived RGB/depth/error panel pixels are preserved when correcting the figure label. |
| P1-4 | Corrected p-value wording, limited zero blend weight to the canonical seed, stated ratio directions, and clarified the video metric/application limitations. Added reproducible stereo metric-depth outputs. | No claim that unaligned frame differences isolate flicker, or that shared normalized blur thresholds are a common metric plane. Flow-aligned video evaluation and Part 3 video integration are not executed. |
| P2-1 | Optional import shims preserve installed `torchvision`/`timm`, reject broken transitive imports, and clean up injected modules. Record checked upstream identity rather than asserting a constant. | Import restoration, installed-module preservation, revision mismatch and dirty-source contracts are covered. Full backbone loading/inference is not performed in this audit. |
| P2-2 | Require complete RGB-only cache manifests and data/split identity; verify cached file presence, digests, shapes and finite values for all ten auxiliary/flip arrays. | Tampering, missing arrays, nonfinite features, and known-K cache substitution are rejected in tests. Original large caches were not downloaded. |
| P2-3 | Removed duplicate clipping; made ensemble semantic inputs member-specific; completed confidence/rational/inverse-residual device paths; cache spatial device grids; derive the `+24.5%` annotation from data; handle missing GPU fields; fix stale lockfile comments and path separators. | NumPy/Torch and old/current primary-forward comparisons are tested. CPU execution of the device path is verified; actual CUDA tests are marked separately and skip on a CPU runner. |
| P2-4 | Added regression coverage for core heads, fitting, cache corruption, complete CV exports, scene isolation, figure logic, output preservation, manifest coverage and baseline/video summaries. | Workflow pins the upstream DAV2 checkout so the original upstream-dependent test executes. The JUnit artifact records all passes and hardware skips. |
| P2-5 | Corrected diagram overflow/math labels, case text, Pareto labels, GT colorbar, stereo depth color polarity/P2–P98 range, and all three application-image footers. | Figure 5 and video-footer repair scripts are source-hash gated and assert unchanged scientific-panel pixels. Stereo images are regenerated only after checking original input hashes and matching archived disparity metrics. Blur halos are acknowledged; blur itself is not changed. |

## Statistical result added by this audit

The paired comparison below uses the existing 654 image rows, resampling 215 scenes 10,000 times with seed `20261111`. Gain is reference error minus candidate error for AbsRel/RMSE and candidate minus reference for delta1. The reference is `geosem_scale`; the candidate is `geocalib_3d`.

| Metric | Mean gain | Two-sided 95% interval | One-sided empirical tail probability |
| --- | ---: | ---: | ---: |
| AbsRel | -0.00004696 | [-0.00018791, +0.00009255] | 0.7487 |
| RMSE (m) | +0.00036079 | [-0.00086915, +0.00188388] | 0.3298 |
| delta1 | -0.00035194 | [-0.00105931, +0.00018558] | 0.8773 |

Thus the added spatial field has no reliable aggregate test advantage over semantic scale alone. Its selection remains supported by the historical training OOF criterion, not a new test-set decision. Source hashes and exact unrounded outputs are in `results/part3_geocalib/audit_saved_results_receipt.json` and `audit_semantic_bootstrap.csv`.

## Reproduce the audit evidence

[Cloud verification run 47354389309](https://github.com/hhuang999/AIAA3201_CV_FINALPROJECT/actions/runs/47354389309) completed successfully on code revision `9c7fabe1050f322a3d8bad131aad1dcdacbe9ef1`: **182 tests passed; 6 actual-CUDA cases skipped** on the CPU runner. The upstream DAV2 test and old-versus-current primary forward comparison executed. The cloud archive SHA-256 is `44d3638ce88c40913a8c20dc4a6ee315bbaeefe9721c8a4870275f2f3fbc9c77`. It also verifies all 49 pre-audit numerical files byte for byte. Subsequent artifact publication updates the manifest separately.

The actual stereo replay verified **75 input hashes**, **15 training scenes × 3 configurations**, and all five archived disparity/coverage measures. Maximum MAE discrepancy was `2.22e-16 px`; valid-pixel and GT-pixel counts match exactly. The new `stereo_metric_depth_*` files and `audit_stereo_*` records preserve the newly measured depth errors and cloud provenance separately from original timings. All 15 stereo PNGs were rerendered at 300 DPI; representative Teddy, PianoL and Motorcycle panels were inspected for contrast, labels and invalid-mask separation. Repository figures 1–5 and the corrected application panel were also visually inspected.

```bash
python -m depthlab.verify --manifest results/manifest.json
python -m pytest -q -ra
python scripts/audit_saved_results.py --output outputs/audit
python scripts/audit_stereo_reproduction.py --data-root /tmp/middlebury-audit --output outputs/audit
```

The display-only repair commands read their exact pre-audit images from Git history; a source export without `.git` needs those original files supplied explicitly through the individual repair CLIs. The stereo command downloads only the two official quarter-resolution ZIPs and extracts their training pairs. It writes fresh tables/timings under `outputs/audit/stereo_replay/`; historical machine timings are not replaced. Normal full-data reproduction remains documented in [REPRODUCTION.md](REPRODUCTION.md).

## Scope that remains outside this repair

- No new balanced-loss spline or clean-camera flip ablation is trained. Both are optional new experiments from the audit; current docs accurately delimit the existing controls.
- No new 795-image neural fit, full four-seed CV, NYU test prediction, or GPU hardware profiling is claimed. Synthetic fitting and CPU numerical tests cannot establish those outcomes.
- Flow-aligned temporal metrics, a redesigned halo-suppression application, and video metric calibration would change the experimental scope. They remain explicit limitations, not completed work.
- The finalized Overleaf report, PDF, videos and Canvas packages are unchanged. The repository's current disclosure records this audit separately from those finalized submission artifacts.
