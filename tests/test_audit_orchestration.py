"""Exercise CV/export plumbing without datasets, model downloads, or full fits."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from depthlab import geocalib_cv_report as report
from depthlab import geocalib_figures as figures
from depthlab import geocalib_model as model

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("learning", [False, True])
def test_cv_entrypoint_executes_requested_seeds_and_exports_actual_runs(tmp_path, monkeypatch, learning):
    ids = np.arange(20)
    scenes = np.repeat([f"scene{i}" for i in range(10)], 2)
    specs = [model.GeoCalibSpec(model.PRIMARY_SINGLE_PASS_METHOD, "S"),
             model.GeoCalibSpec(model.PRIMARY_MULTIPASS_METHOD, "M", track="multi_pass_flip_tta")]
    calls = []
    monkeypatch.setattr(model, "load_geocalib_cache", lambda *a, **kw: SimpleNamespace(train_ids=ids))
    monkeypatch.setattr(model, "open_nyu", lambda *a: nullcontext(object()))
    monkeypatch.setattr(model, "scene_names", lambda *a: scenes)
    monkeypatch.setattr(model, "prepare_full_bundle", lambda *a, **kw: {})
    monkeypatch.setattr(model, "build_candidate_specs", lambda: specs)

    def evaluate(handle, bundle, scene_rows, candidates, *, seed, max_iter,
                 complexity_out=None, train_fraction=1., training_counts_out=None):
        calls.append((seed, train_fraction, training_counts_out is not None))
        names = ["raw", "global_scale", "monotone_spline", model.PRIMARY_GEO_METHOD,
                 *[sp.name for sp in candidates]]
        scores = np.empty((20, len(names), 3))
        for j, name in enumerate(names):
            scores[:, j] = [.2 - j * .01, .6 - j * .02, .7 + j * .01]
        if complexity_out is not None:
            complexity_out.update({name: (j, float(j)) for j, name in enumerate(names)})
        if training_counts_out is not None:
            count = max(1, int(np.ceil(8 * train_fraction)))
            training_counts_out.extend([(count, count * 2)] * 5)
        return scores, names, np.repeat(np.arange(5), 4)

    monkeypatch.setattr(model, "evaluate_cv_for_seed", evaluate)
    write = report.write_cv_report
    monkeypatch.setattr(report, "write_cv_report", lambda *a, **kw: write(*a, **kw, bootstrap_replicates=50))
    destination = tmp_path / "cv"
    result = model.run_cv_study(tmp_path, tmp_path, tmp_path, tmp_path, destination,
                                seeds=(7, 42), learning_curves=learning)
    assert calls[:2] == [(7, 1., False), (42, 1., False)]
    assert result["multi_seeds"] == [7, 42]
    expected = [(7, fraction, True) for fraction in model.LEARNING_CURVE_FRACTIONS] if learning else []
    assert calls[2:] == expected
    for filename in report.TABLE_COLUMNS:
        assert (destination / filename).is_file()
    curves = pd.read_csv(destination / "oof_learning_curve.csv")
    assert set(curves.fraction) == (set(model.LEARNING_CURVE_FRACTIONS) if learning else set())
    assert model.PRIMARY_SINGLE_PASS_METHOD in result["paired_references"]


def test_learning_fraction_never_samples_validation_scenes(monkeypatch):
    scenes = np.repeat([f"scene{i}" for i in range(10)], 2)
    folds = [np.arange(i * 4, (i + 1) * 4) for i in range(5)]
    monkeypatch.setattr(model, "scene_folds_seeded", lambda *a, **kw: folds)
    monkeypatch.setattr(model, "nyu_depth", lambda *a: np.ones((2, 2)))
    selected = []

    class EndProbe(Exception):
        pass

    def probe(ratios):
        selected.extend(ratios.tolist())
        raise EndProbe

    monkeypatch.setattr(model, "fit_scale", probe)
    counts = []
    with pytest.raises(EndProbe):
        model.evaluate_cv_for_seed(None, {"ids": np.arange(20), "base_data": {"ratios": np.arange(20)}},
                                   scenes, [], seed=7, train_fraction=.25, training_counts_out=counts)
    assert counts == [(2, 4)]
    assert not set(selected) & set(folds[0])
    for scene in np.unique(scenes[selected]):
        assert set(np.flatnonzero(scenes == scene)) <= set(selected)


def test_existing_frozen_or_partial_cv_outputs_rejected_before_loading_data(tmp_path, monkeypatch):
    def forbid(*a, **kw):
        raise AssertionError("Existing output should be rejected before expensive cache loading")
    monkeypatch.setattr(model, "load_geocalib_cache", forbid)
    frozen = tmp_path / "frozen.json"
    frozen.write_text("original parameters")
    with pytest.raises(FileExistsError):
        model.freeze_full_training_models(tmp_path, tmp_path, tmp_path, tmp_path, frozen)
    assert frozen.read_text() == "original parameters"
    (tmp_path / "oof_per_image.csv").write_text("partial output")
    with pytest.raises(FileExistsError):
        model.run_cv_study(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)


def test_missing_backbone_timings_do_not_create_fake_frontier(tmp_path, monkeypatch):
    base = ROOT / "results/part3_geocalib"
    runtime = json.loads((base / "runtime_overhead.json").read_text())
    for key in runtime:
        if key.startswith("end_to_end_") or key == "backbone_single_pass_ms_per_image":
            runtime[key] = None
    captured = []
    monkeypatch.setattr(figures.plt.Figure, "savefig", lambda self, *a, **kw: captured.append(self))
    figures.plot_fig4_bins_lc_pareto(tmp_path / "plot.png", pd.read_csv(base / "test_depth_bins.csv"),
                                   pd.read_csv(base / "oof_learning_curve.csv"),
                                   pd.read_csv(base / "test_summary.csv"), runtime)
    axis = captured[0].axes[-1]
    assert not axis.lines and not axis.collections
    assert any("No matched backbone timing" in text.get_text() for text in axis.texts)
