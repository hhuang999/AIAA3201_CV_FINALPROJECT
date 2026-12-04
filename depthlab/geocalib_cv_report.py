"""Write reproducible OOF tables from explicitly supplied training-score arrays.

This module performs no fitting, backbone inference, or test-set evaluation.
Recorded historical results are never used as substitute measurements.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .geocalib_io import write_csv_lf, write_json_lf

METRICS = ("abs_rel", "rmse", "delta1")
DIRECTION = np.array([-1.0, -1.0, 1.0])
SUMMARY_COLUMNS = (
    "method", "track", "backbone_passes", "direction", "raw_params", "effective_dof",
    *METRICS, *(f"gain_vs_spline_{m}" for m in METRICS),
    *(f"gain_vs_geo_{m}" for m in METRICS),
    *(f"ci95_{bound}_geo_{m}" for m in METRICS for bound in ("lo", "hi")),
    "all_5_folds_beat_geo", "means_beat_geo", "ci95_all_positive_vs_geo",
)
PER_IMAGE_COLUMNS = ("index", "scene", "fold", "method", *METRICS)
FOLD_COLUMNS = (
    "method", "fold", "images", *METRICS,
    *(f"gain_vs_geo_{m}" for m in METRICS), "gain_vs_spline_abs_rel",
)
MULTISEED_COLUMNS = (
    "seed", "method", "track", *METRICS,
    *(f"gain_vs_geo_{m}" for m in METRICS), "gain_vs_spline_abs_rel",
)
PAIRED_COLUMNS = ("reference", "candidate", "metric", "gain", "ci95_low", "ci95_high")
LEARNING_COLUMNS = (
    "fraction", "train_scenes_mean", "train_images_mean", "method", *METRICS,
    *(f"ci95_{bound}_{m}" for m in METRICS for bound in ("lo", "hi")),
    "gain_vs_geo_abs_rel",
)
TABLE_COLUMNS = {
    "oof_ablation_summary.csv": SUMMARY_COLUMNS,
    "oof_per_image.csv": PER_IMAGE_COLUMNS,
    "oof_fold_breakdown.csv": FOLD_COLUMNS,
    "oof_multiseed_stability.csv": MULTISEED_COLUMNS,
    "oof_paired_bootstrap.csv": PAIRED_COLUMNS,
    "oof_learning_curve.csv": LEARNING_COLUMNS,
}


def _scores(value, names: Sequence[str], n: int) -> np.ndarray:
    names = list(names)
    if not names or len(names) != len(set(names)) or any(not isinstance(x, str) or not x for x in names):
        raise ValueError("Method names must be unique nonempty strings")
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (n, len(names), 3) or not np.isfinite(array).all():
        raise ValueError("Scores must be finite [training images, methods, 3] arrays")
    if (array[:, :, :2] < 0).any() or (array[:, :, 2] < 0).any() or (array[:, :, 2] > 1).any():
        raise ValueError("Invalid AbsRel/RMSE/threshold-accuracy range")
    return array


def _folds(value, scenes: np.ndarray) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != scenes.shape or not np.issubdtype(array.dtype, np.integer):
        raise ValueError("Fold IDs must be one integer per training image")
    if set(array.tolist()) != set(range(5)):
        raise ValueError("The archived OOF column contract requires five nonempty folds (0..4)")
    for scene in np.unique(scenes):
        if len(np.unique(array[scenes == scene])) != 1:
            raise ValueError("A scene appears in more than one validation fold")
    return array


def _method_info(names, specs, complexity_map):
    entries = specs.values() if isinstance(specs, Mapping) else specs
    by_name = {}
    for entry in entries:
        field = entry.get if isinstance(entry, Mapping) else lambda key, default=None: getattr(entry, key, default)
        name = field("name")
        if name in by_name:
            raise ValueError(f"Duplicate candidate specification: {name}")
        by_name[name] = {"track": field("track", "single_pass"), "direction": field("direction", "baseline")}
    info = {}
    for name in names:
        if name not in complexity_map:
            raise ValueError(f"Missing measured/fitted complexity for {name}")
        raw, dof = complexity_map[name]
        if int(raw) != raw or raw < 0 or not np.isfinite(dof) or dof < 0:
            raise ValueError(f"Invalid model complexity for {name}")
        values = by_name.get(name, {"track": "single_pass", "direction": "baseline"})
        if values["track"] not in ("single_pass", "multi_pass_flip_tta"):
            raise ValueError(f"Unsupported computation track for {name}")
        info[name] = {
            **values, "raw_params": int(raw), "effective_dof": float(dof),
            "backbone_passes": 2 if values["track"] == "multi_pass_flip_tta" else 1,
        }
    return info


def write_cv_report(
    output_dir: Path | str,
    scores: np.ndarray,
    names: Sequence[str],
    fold_ids: np.ndarray,
    train_ids: np.ndarray,
    scenes: np.ndarray,
    complexity_map: Mapping[str, tuple[int, float]],
    specs: Sequence[Any] | Mapping[str, Any],
    *,
    canonical_seed: int,
    per_seed_scores: Mapping[int, Any] | None = None,
    learning_curve_runs: Sequence[Mapping[str, Any]] = (),
    bootstrap_replicates: int = 10000,
    frozen_choices: Mapping[str, str] | None = None,
    paired_references: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Generate all six OOF CSVs without filling absent runs with old results.

    Each per-seed value is either an [N,M,3] array in canonical method order,
    or a mapping with ``scores``, ``names`` and optional ``fold_ids``. Learning
    runs contain those fields plus ``fraction``, ``train_scenes_per_fold`` and
    ``train_images_per_fold`` (five actual fitted-fold counts); their optional
    ``seed`` identifies the executed learning-curve partition. All arrays use
    the exact same image-row order as ``train_ids`` and ``scenes``.

    Fresh choices are ranked by canonical OOF AbsRel after checks on all
    supplied seeds. ``frozen_choices`` is separate historical metadata and
    never determines the new ranking or overwrites the frozen model. Optional
    ``paired_references`` adds executed methods to the geometry/spline comparisons.
    """
    from .geocalib_model import BOOTSTRAP_SEED, _scene_bootstrap_vs_ref, _scene_metric_bootstrap_ci

    names = list(names)
    ids = np.asarray(train_ids)
    scene_array = np.asarray(scenes)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any() or len(np.unique(ids)) != len(ids):
        raise ValueError("Training IDs must be unique nonnegative integers")
    n = len(ids)
    if scene_array.shape != (n,) or any(not str(x) for x in scene_array):
        raise ValueError("One nonempty scene identifier is required per training image")
    if type(canonical_seed) is not int or type(bootstrap_replicates) is not int or bootstrap_replicates < 2:
        raise ValueError("Seed and bootstrap replicate count must be integers; at least two replicates required")
    scores = _scores(scores, names, n)
    folds = _folds(fold_ids, scene_array)
    info = _method_info(names, specs, complexity_map)
    geo, spline = "geo_focal_3d", "monotone_spline"
    if geo not in names or spline not in names:
        raise ValueError("Both geometry and monotone-spline references are required")
    gidx, sidx = names.index(geo), names.index(spline)
    means = scores.mean(axis=0)
    gg, lo, hi = _scene_bootstrap_vs_ref(scores, gidx, scene_array, repeats=bootstrap_replicates)
    gs, lo_spline, hi_spline = _scene_bootstrap_vs_ref(scores, sidx, scene_array, repeats=bootstrap_replicates)
    rows = {filename: [] for filename in TABLE_COLUMNS}
    fold_wins, spline_fold_wins = {}, {}
    for col, name in enumerate(names):
        gains_by_fold, spline_by_fold = [], []
        for fold in range(5):
            mask = folds == fold
            fm = scores[mask].mean(axis=0)
            gain = (fm[col] - fm[gidx]) * DIRECTION
            spline_gain = (fm[col] - fm[sidx]) * DIRECTION
            gains_by_fold.append(gain)
            spline_by_fold.append(spline_gain)
            rows["oof_fold_breakdown.csv"].append({
                "method": name, "fold": fold, "images": int(mask.sum()),
                **dict(zip(METRICS, fm[col])),
                **{f"gain_vs_geo_{m}": float(gain[j]) for j, m in enumerate(METRICS)},
                "gain_vs_spline_abs_rel": float(spline_gain[0]),
            })
        fold_wins[name] = bool(np.all(np.asarray(gains_by_fold) > 0))
        spline_fold_wins[name] = bool(np.all(np.asarray(spline_by_fold) > 0))
        rows["oof_ablation_summary.csv"].append({
            "method": name, **info[name], **dict(zip(METRICS, means[col])),
            **{f"gain_vs_spline_{m}": float(gs[col, j]) for j, m in enumerate(METRICS)},
            **{f"gain_vs_geo_{m}": float(gg[col, j]) for j, m in enumerate(METRICS)},
            **{f"ci95_{bound}_geo_{m}": float(arr[col, j]) for j, m in enumerate(METRICS)
               for bound, arr in (("lo", lo), ("hi", hi))},
            "all_5_folds_beat_geo": fold_wins[name], "means_beat_geo": bool(np.all(gg[col] > 0)),
            "ci95_all_positive_vs_geo": bool(np.all(lo[col] > 0)),
        })
        for row in range(n):
            rows["oof_per_image.csv"].append({
                "index": int(ids[row]), "scene": str(scene_array[row]), "fold": int(folds[row]),
                "method": name, **dict(zip(METRICS, scores[row, col])),
            })
        for j, metric in enumerate(METRICS):
            rows["oof_paired_bootstrap.csv"].append({
                "reference": geo, "candidate": name, "metric": metric,
                "gain": float(gg[col, j]), "ci95_low": float(lo[col, j]), "ci95_high": float(hi[col, j]),
            })

    references = list(dict.fromkeys([geo, spline, *(paired_references or ())]))
    if any(ref not in names for ref in references):
        raise ValueError("Paired-bootstrap references must have executed canonical scores")
    for reference in references:
        if reference == geo:
            continue
        gains, ci_low, ci_high = (
            (gs, lo_spline, hi_spline) if reference == spline
            else _scene_bootstrap_vs_ref(scores, names.index(reference), scene_array, repeats=bootstrap_replicates)
        )
        for col, name in enumerate(names):
            for j, metric in enumerate(METRICS):
                rows["oof_paired_bootstrap.csv"].append({
                    "reference": reference, "candidate": name, "metric": metric,
                    "gain": float(gains[col, j]), "ci95_low": float(ci_low[col, j]),
                    "ci95_high": float(ci_high[col, j]),
                })

    # The canonical run is an executed seed; reject contradictory duplicate data.
    seeds = {canonical_seed: (scores, names)}
    fold_verified_seeds = [canonical_seed]
    for seed, value in (per_seed_scores or {}).items():
        if type(seed) is not int:
            raise ValueError("Executed seed keys must be integers")
        if isinstance(value, Mapping):
            snames = list(value["names"])
            ss = _scores(value["scores"], snames, n)
            if "fold_ids" in value:
                _folds(value["fold_ids"], scene_array)
                fold_verified_seeds.append(seed)
        else:
            snames, ss = names, _scores(value, names, n)
        if not set(snames).issubset(names) or geo not in snames or spline not in snames:
            raise ValueError("Every seed must contain both references and only canonical candidates")
        if seed == canonical_seed:
            expected = scores[:, [names.index(name) for name in snames], :]
            if not np.array_equal(ss, expected):
                raise ValueError("Conflicting scores supplied for the canonical seed")
            continue
        seeds[seed] = (ss, snames)
    executed_seeds = [canonical_seed, *sorted(seed for seed in seeds if seed != canonical_seed)]
    seed_gains, seed_spline_gains = {name: [] for name in names}, {name: [] for name in names}
    for seed in executed_seeds:
        ss, snames = seeds[seed]
        sm = ss.mean(axis=0)
        for col, name in enumerate(snames):
            gain = (sm[col] - sm[snames.index(geo)]) * DIRECTION
            spline_gain = (sm[col] - sm[snames.index(spline)]) * DIRECTION
            seed_gains[name].append(gain)
            seed_spline_gains[name].append(spline_gain)
            rows["oof_multiseed_stability.csv"].append({
                "seed": seed, "method": name, "track": info[name]["track"],
                **dict(zip(METRICS, sm[col])),
                **{f"gain_vs_geo_{m}": float(gain[j]) for j, m in enumerate(METRICS)},
                "gain_vs_spline_abs_rel": float(spline_gain[0]),
            })

    learning_metadata = []
    seen_fractions = set()
    for run in learning_curve_runs:
        fraction = float(run["fraction"])
        if not 0 < fraction <= 1 or fraction in seen_fractions:
            raise ValueError("Learning fractions must be unique and in (0, 1]")
        seen_fractions.add(fraction)
        lnames = list(run["names"])
        ls = _scores(run["scores"], lnames, n)
        if geo not in lnames or not set(lnames).issubset(names):
            raise ValueError("Learning run needs geometry reference and canonical candidate names")
        lfolds = _folds(run.get("fold_ids", folds), scene_array)
        scene_counts = np.asarray(run["train_scenes_per_fold"])
        image_counts = np.asarray(run["train_images_per_fold"])
        for counts in (scene_counts, image_counts):
            if counts.shape != (5,) or not np.issubdtype(counts.dtype, np.integer) or (counts <= 0).any():
                raise ValueError("Learning runs require five positive actual training counts")
        for fold in range(5):
            if image_counts[fold] > np.sum(lfolds != fold) or scene_counts[fold] > len(np.unique(scene_array[lfolds != fold])):
                raise ValueError("Learning training counts exceed the validation-fold complement")
        lm = ls.mean(axis=0)
        llo, lhi = _scene_metric_bootstrap_ci(ls, scene_array, repeats=bootstrap_replicates)
        for col, name in enumerate(lnames):
            rows["oof_learning_curve.csv"].append({
                "fraction": fraction, "train_scenes_mean": float(scene_counts.mean()),
                "train_images_mean": float(image_counts.mean()), "method": name,
                **dict(zip(METRICS, lm[col])),
                **{f"ci95_{bound}_{m}": float(arr[col, j]) for j, m in enumerate(METRICS)
                   for bound, arr in (("lo", llo), ("hi", lhi))},
                "gain_vs_geo_abs_rel": float(lm[lnames.index(geo), 0] - lm[col, 0]),
            })
        learning_metadata.append({
            "fraction": fraction, "seed": run.get("seed"), "methods": lnames,
            "train_scenes_per_fold": scene_counts.tolist(), "train_images_per_fold": image_counts.tolist(),
        })

    eligible = {}
    for col, name in enumerate(names):
        seed_complete = len(seed_gains[name]) == len(executed_seeds)
        eligible[name] = bool(
            seed_complete and fold_wins[name] and spline_fold_wins[name]
            and np.all(lo[col] > 0) and np.all(lo_spline[col] > 0)
            and np.all(np.asarray(seed_gains[name]) > 0) and np.all(np.asarray(seed_spline_gains[name]) > 0)
        )
    fresh_choices = {}
    for track in ("single_pass", "multi_pass_flip_tta"):
        candidates = [name for name in names if info[name]["track"] == track and eligible[name]]
        candidates.sort(key=lambda name: (
            means[names.index(name), 0], means[names.index(name), 1], -means[names.index(name), 2],
            info[name]["raw_params"], name,
        ))
        fresh_choices[track] = candidates[0] if candidates else None
    report = {
        "schema": "geocalib_oof_report_v2", "scope": "caller_supplied_training_oof_arrays",
        "test_read": False, "images": n, "scenes": int(len(np.unique(scene_array))),
        "input_split_verification": "Training IDs are supplied by the caller; this reporter checks row alignment and scene-disjoint folds, not official dataset membership.",
        "canonical_seed": canonical_seed, "multi_seeds": executed_seeds,
        "seed_methods": {str(seed): list(seeds[seed][1]) for seed in executed_seeds},
        "scene_fold_assignments_verified_for_seeds": sorted(set(fold_verified_seeds)),
        "paired_references": references,
        "bootstrap": {"replicates": bootstrap_replicates, "seed": BOOTSTRAP_SEED,
                      "unit": "scene", "aggregation": "image-weighted mean", "confidence": 0.95},
        "promotion_criterion": "Positive three-metric gains vs geometry and spline in all 5 canonical folds, all supplied seeds, and scene-bootstrap lower CI bounds; canonical AbsRel then RMSE/delta1/complexity tie-break.",
        "selection_scope": "Only supplied runs; absent seeds are not inferred or claimed executed.",
        "eligible_by_executed_evidence": eligible, "fresh_training_choices": fresh_choices,
        "historical_frozen_choices": dict(frozen_choices or {}),
        "learning_curve_runs": learning_metadata,
        "learning_curve_status": "executed_scores_provided" if learning_metadata else "not_run",
        "column_contract": {name: list(columns) for name, columns in TABLE_COLUMNS.items()},
        "reproduction_note": "Column-compatible recomputation, not a byte-identical recreation or replacement of the historical study; no fitting or predictions are performed by this reporter.",
    }
    output_dir = Path(output_dir)
    targets = [output_dir / name for name in [*TABLE_COLUMNS, "cv_selection_report.json"]]
    if any(target.exists() for target in targets):
        raise FileExistsError("OOF report outputs already exist; use a fresh output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, columns in TABLE_COLUMNS.items():
        write_csv_lf(output_dir / filename, pd.DataFrame(rows[filename], columns=columns))
    write_json_lf(output_dir / "cv_selection_report.json", report)
    return report
