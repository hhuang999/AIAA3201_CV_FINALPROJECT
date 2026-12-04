"""Synthetic regression checks for complete, honest OOF report generation."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from depthlab.geocalib_cv_report import TABLE_COLUMNS, write_cv_report

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def study():
    names = ["raw", "monotone_spline", "geo_focal_3d", "new_best", "overfit", "new_flip"]
    n = 20
    scores = np.zeros((n, len(names), 3))
    baseline = np.column_stack((0.20 + np.arange(n) * .001, .60 + np.arange(n) * .002, np.full(n, .70)))
    improvements = [0, .03, .04, .07, .08, .09]
    for j, gain in enumerate(improvements):
        scores[:, j] = baseline + np.array([-gain, -2 * gain, gain])
    extra = scores.copy()
    extra[:, names.index("overfit")] = baseline + np.array([.01, .01, -.01])
    folds = np.repeat(np.arange(5), 4)
    scenes = np.repeat([f"room_{i}" for i in range(10)], 2)
    specs = [SimpleNamespace(name=name, direction="S", track="single_pass") for name in ["new_best", "overfit"]]
    specs.append(SimpleNamespace(name="new_flip", direction="M", track="multi_pass_flip_tta"))
    return dict(
        scores=scores, names=names, fold_ids=folds, train_ids=np.arange(n) + 100,
        scenes=scenes, complexity_map={name: (j * 10, float(j * 5)) for j, name in enumerate(names)},
        specs=specs, canonical_seed=7,
        per_seed_scores={42: {"scores": extra, "names": names, "fold_ids": folds}},
        bootstrap_replicates=100,
    )


def test_all_six_tables_match_archived_columns_and_reconcile_means(tmp_path, study):
    report = write_cv_report(tmp_path, **study, frozen_choices={"single_pass": "historical_other_method"})
    for filename, columns in TABLE_COLUMNS.items():
        table = pd.read_csv(tmp_path / filename)
        assert list(table.columns) == list(columns)
        historical = ROOT / "results" / "part3_geocalib" / filename
        if historical.exists():
            assert list(table.columns) == list(pd.read_csv(historical, nrows=0).columns)
    per_image = pd.read_csv(tmp_path / "oof_per_image.csv")
    summary = pd.read_csv(tmp_path / "oof_ablation_summary.csv").set_index("method")
    assert len(summary.columns) + 1 == 24
    assert len(per_image) == len(study["train_ids"]) * len(study["names"])
    for name in study["names"]:
        actual = per_image[per_image.method == name][["abs_rel", "rmse", "delta1"]].mean()
        np.testing.assert_allclose(actual, summary.loc[name, ["abs_rel", "rmse", "delta1"]].astype(float))
    folds = pd.read_csv(tmp_path / "oof_fold_breakdown.csv")
    assert (folds.groupby("method").images.sum() == 20).all()
    assert report["multi_seeds"] == [7, 42]
    assert report["fresh_training_choices"] == {"single_pass": "new_best", "multi_pass_flip_tta": "new_flip"}
    assert report["historical_frozen_choices"] == {"single_pass": "historical_other_method"}
    assert report["eligible_by_executed_evidence"]["overfit"] is False
    assert report["learning_curve_status"] == "not_run"
    assert pd.read_csv(tmp_path / "oof_learning_curve.csv").empty
    assert json.loads((tmp_path / "cv_selection_report.json").read_text())["test_read"] is False


def test_paired_bootstrap_direction_and_confidence_are_consistent(tmp_path, study):
    write_cv_report(tmp_path, **study)
    table = pd.read_csv(tmp_path / "oof_paired_bootstrap.csv")
    assert set(table.reference) == {"geo_focal_3d", "monotone_spline"}
    table = table[table.reference == "geo_focal_3d"]
    best = table[table.candidate == "new_best"].set_index("metric")
    np.testing.assert_allclose(best.loc[["abs_rel", "rmse", "delta1"], "gain"], [.03, .06, .03])
    np.testing.assert_allclose(best.ci95_low, best.gain)
    np.testing.assert_allclose(best.ci95_high, best.gain)
    baseline = table[table.candidate == "geo_focal_3d"]
    assert (baseline[["gain", "ci95_low", "ci95_high"]] == 0).all().all()


def test_learning_curve_uses_only_supplied_runs_and_actual_counts(tmp_path, study):
    names = ["geo_focal_3d", "new_best"]
    scores = study["scores"][:, [study["names"].index(name) for name in names]]
    run = {
        "fraction": .5, "scores": scores, "names": names,
        "train_scenes_per_fold": [4] * 5, "train_images_per_fold": [8] * 5,
        "seed": 9, "fold_ids": study["fold_ids"],
    }
    report = write_cv_report(tmp_path, **study, learning_curve_runs=[run])
    table = pd.read_csv(tmp_path / "oof_learning_curve.csv")
    assert len(table) == 2
    assert table.fraction.unique().tolist() == [.5]
    assert (table.train_scenes_mean == 4).all() and (table.train_images_mean == 8).all()
    assert report["learning_curve_runs"][0]["seed"] == 9
    assert report["learning_curve_status"] == "executed_scores_provided"
    np.testing.assert_allclose(table.set_index("method").loc["new_best", "gain_vs_geo_abs_rel"], .03)


def test_one_executed_seed_is_not_reported_as_four(tmp_path, study):
    study["per_seed_scores"] = None
    report = write_cv_report(tmp_path, **study)
    assert report["multi_seeds"] == [7]
    assert pd.read_csv(tmp_path / "oof_multiseed_stability.csv").seed.unique().tolist() == [7]
    assert "4" not in report["selection_scope"]


def test_subset_seed_does_not_fabricate_omitted_candidate_results(tmp_path, study):
    names = ["monotone_spline", "geo_focal_3d", "new_best"]
    study["per_seed_scores"] = {42: {"scores": study["scores"][:, [study["names"].index(n) for n in names]], "names": names}}
    report = write_cv_report(tmp_path, **study)
    table = pd.read_csv(tmp_path / "oof_multiseed_stability.csv")
    assert set(table[table.seed == 42].method) == set(names)
    assert not report["eligible_by_executed_evidence"]["new_flip"]
    assert report["scene_fold_assignments_verified_for_seeds"] == [7]


@pytest.mark.parametrize("corruption", ["nan", "duplicate_id", "leaked_scene", "bad_delta", "duplicate_name", "bad_shape", "missing_complexity", "canonical_conflict"])
def test_invalid_input_is_rejected_before_writing(tmp_path, study, corruption):
    if corruption == "nan":
        study["scores"][0, 0, 0] = np.nan
    elif corruption == "duplicate_id":
        study["train_ids"][0] = study["train_ids"][1]
    elif corruption == "leaked_scene":
        study["scenes"][4] = study["scenes"][0]
    elif corruption == "bad_delta":
        study["scores"][0, 0, 2] = 1.1
    elif corruption == "duplicate_name":
        study["names"][0] = study["names"][1]
    elif corruption == "bad_shape":
        study["scores"] = study["scores"][:-1]
    elif corruption == "missing_complexity":
        del study["complexity_map"]["new_best"]
    else:
        study["per_seed_scores"][7] = study["scores"] + .01
    with pytest.raises(ValueError):
        write_cv_report(tmp_path, **study)
    assert list(tmp_path.iterdir()) == []


def test_existing_report_is_never_overwritten(tmp_path, study):
    report = tmp_path / "oof_ablation_summary.csv"
    report.write_text("preserve frozen evidence")
    with pytest.raises(FileExistsError, match="fresh output"):
        write_cv_report(tmp_path, **study)
    assert report.read_text() == "preserve frozen evidence"
