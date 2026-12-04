"""Regression coverage for the independent audit's numerical failure modes."""
import copy
import json
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from depthlab import geocalib_model as gm
from depthlab.geocalib_evaluate import _apply_geocalib_gpu_exact, _device_spatial_grids, evaluate_heldout_test, paired_scene_bootstrap

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def frozen():
    return json.loads((ROOT / "results/part3_geocalib/frozen_geocalib_model.json").read_text())["models"]


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(17)
    y, x = np.mgrid[:480, :640]
    p = (0.4 + x / 170 + y / 350).astype(np.float64)
    k = np.array([[520., 0., 322.], [0., 515., 247.], [0., 0., 1.]])
    k2 = k.copy(); k2[0, 2] = 639. - k[0, 2]
    return dict(p=p, p2=p * (1.03 + .02 * x / 640), k=k, k2=k2,
                c1=np.ones_like(p), c2=np.full_like(p, .8),
                cls=rng.normal(size=384), cls2=rng.normal(size=384),
                pm=rng.normal(size=384), ps=rng.uniform(.1, 1., size=384), df=rng.normal(size=512))


def _args(s, m):
    mode = m.get("semantic_branch", {}).get("sem_mode", "none")
    return dict(flip_depth=s["p2"], flip_intrinsics=s["k2"], conf_orig=s["c1"], conf_flip=s["c2"],
                cls_orig=s["cls"], cls_flip=s["cls2"],
                cached_sem=gm.assemble_semantic_vector(mode, s["cls"], s["pm"], s["ps"], s["df"], s["cls2"]))


@pytest.mark.parametrize("name", ["monotone_spline", "geo_focal_3d", "geocalib_3d", "geocalib_3d_flip", "geo_qknots_robust", "geo_inv_residual"])
def test_frozen_numpy_torch_parity(name, frozen, sample):
    m = frozen[name]
    a = gm.apply_geocalib_model(sample["p"], sample["k"], m, **_args(sample, m), use_torch_fast=False)
    b = gm.apply_geocalib_model(sample["p"], sample["k"], m, **_args(sample, m), use_torch_fast=True)
    if name == "monotone_spline":
        # CPU log/exp vector libraries differ by a few picometres across
        # GitHub runner CPUs; require < 1e-11 m absolute agreement here.
        # Primary-head contracts below keep their tighter existing bound.
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)
    else:
        np.testing.assert_allclose(a, b, rtol=2e-13, atol=2e-13)


def test_spline_fast_dispatch_and_extrapolation(monkeypatch):
    p = np.exp(np.linspace(-7., 4., 480 * 640)).reshape(480, 640)
    m = {"kind": "monotone_spline", "x_knots": [-1., 0., 1.], "y_knots": [-1.2, .1, .7]}
    expected = gm.apply_spline(p, m)
    monkeypatch.setattr(gm, "apply_spline", lambda *_: pytest.fail("Fast flag ignored"))
    actual = gm.apply_geocalib_model(p, np.diag([500., 500., 1.]), m, use_torch_fast=True)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)


def test_flip_geo_consumes_already_unmirrored_intrinsics(frozen, sample, monkeypatch):
    received = {}
    def spy(p, k, model, **kwargs):
        received["k"] = k.copy()
        return p
    monkeypatch.setattr(gm, "_apply_geo_only_model", spy)
    gm.apply_geocalib_model(sample["p"], sample["k"], frozen["flip_geo_only"], **_args(sample, frozen["flip_geo_only"]))
    np.testing.assert_allclose(received["k"], (sample["k"] + sample["k2"]) / 2)
    assert received["k"][0, 2] == 319.5


def test_ensemble_uses_member_specific_semantics(frozen, sample):
    a, b = frozen["geocalib_3d"], frozen["geocalib_3d_flip"]
    model = {"kind": "geocalib_ensemble", "members": [a, b], "weights": [.3, .7]}
    args_a, args_b = _args(sample, a), _args(sample, b)
    expected = np.exp(.3 * np.log(gm.apply_geocalib_model(sample["p"], sample["k"], a, **args_a)) +
                      .7 * np.log(gm.apply_geocalib_model(sample["p"], sample["k"], b, **args_b)))
    with pytest.raises(ValueError, match="keyed by sem_mode"):
        gm.apply_geocalib_model(sample["p"], sample["k"], model, **args_a)
    args_a["cached_sem"] = {"all_sp": args_a["cached_sem"], "all_mp": args_b["cached_sem"]}
    actual = gm.apply_geocalib_model(sample["p"], sample["k"], model, **args_a)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware not available"))])
@pytest.mark.parametrize("variant", ["geocalib_3d", "geocalib_3d_flip", "geo_inv_residual", "geo_qknots_robust", "confidence", "rational"])
def test_device_forward_matches_numpy(variant, device, frozen, sample):
    m = copy.deepcopy(frozen.get(variant, frozen["geocalib_3d"]))
    if variant == "confidence":
        m["flip_fusion"]["mode"] = "conf"
    if variant == "rational":
        m["depth_branch"] = {"param": "rational", "a": .97, "b": .06, "c": .05}
    expected = gm.apply_geocalib_model(sample["p"], sample["k"], m, **_args(sample, m), use_torch_fast=False)
    actual = _apply_geocalib_gpu_exact(sample["p"], sample["k"], m, torch.device(device),
        flip_depth_np=sample["p2"], flip_intrinsics_np=sample["k2"], conf_orig_np=sample["c1"], conf_flip_np=sample["c2"],
        cls_orig_np=sample["cls"], cls_flip_np=sample["cls2"], pat_m_np=sample["pm"], pat_s_np=sample["ps"], df_np=sample["df"])
    np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=2e-13, atol=2e-13)


def test_device_grid_cache_reuses_storage():
    a, b = _device_spatial_grids("cpu"), _device_spatial_grids("cpu")
    assert a[0].data_ptr() == b[0].data_ptr()
    assert a[1].data_ptr() == b[1].data_ptr()


def test_small_fits_and_rmse_control_metadata(sample):
    rng = np.random.default_rng(5)
    p = rng.uniform(.4, 6., (5, 24))
    gt = p * (.91 + .02 * np.sin(p))
    rows = rng.integers(0, 426, p.shape); cols = rng.integers(0, 560, p.shape)
    ratios = np.median(gt / p, axis=1)
    features = [gm.extract_geocalib_features(sample["p"] * (1 + i*.02), sample["k"]) for i in range(5)]
    spline = gm.fit_monotone_spline(p, gt, float(np.median(ratios)))
    assert spline["loss_mode"] == "rmse_only"
    assert np.all(np.diff(spline["y_knots"]) > 0)
    geo = gm.fit_geo_only_model(gm.GEO_ONLY_PRIMARY_SPEC, p, gt, rows, cols, features,
                               np.repeat(sample["k"][None], 5, axis=0), ratios, max_iter=3)
    full = gm.fit_geocalib_model(gm.GeoCalibSpec("smoke", "combine", depth_param="inv_spline", sem_mode="cls", use_sem_spatial2d=True),
                                p, gt, rows, cols, features, ratios, rng.normal(size=(5, 6)), max_iter=3)
    for m in (geo, full):
        sem = np.zeros(6) if m["kind"] == "geocalib_3d" else None
        out = gm.apply_geocalib_model(sample["p"], sample["k"], m, cached_sem=sem)
        assert np.isfinite(out).all() and out.min() >= .001 and out.max() <= 10.


def test_archived_evaluation_cannot_be_overwritten_even_with_force():
    with pytest.raises(ValueError, match="archived evaluation"):
        evaluate_heldout_test(ROOT, ROOT, ROOT, ROOT, ROOT, ROOT, ROOT / "results/part3_geocalib", force=True)


def test_bootstrap_rejects_inconsistent_scene_labels():
    import pandas as pd
    df = pd.DataFrame([dict(index=1, scene=s, method=m, abs_rel=.1, rmse=.3, delta1=.9) for m,s in [("a","room1"),("b","room2")]])
    with pytest.raises(ValueError, match="scene labels"):
        paired_scene_bootstrap(df, [("a", "b")], replicates=10)


def test_primary_predictions_match_pre_audit_source(tmp_path, frozen, sample):
    """Replay the preserved baseline implementation, not merely two new backends."""
    result = subprocess.run(["git", "show", "fb1f46fa448cef87e4442e7366fb186c77596b80:depthlab/geocalib_model.py"],
                            cwd=ROOT, capture_output=True)
    if result.returncode:
        pytest.skip("Historical Git source absent from this exported checkout")
    path = tmp_path / "legacy_model.py"
    path.write_bytes(result.stdout)
    name = "depthlab._audit_legacy_model"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        for key in ("geo_focal_3d", "geocalib_3d", "geocalib_3d_flip", "geosem_scale"):
            m = frozen[key]
            args = _args(sample, m)
            previous = module.apply_geocalib_model(sample["p"], sample["k"], m, **args)
            current = gm.apply_geocalib_model(sample["p"], sample["k"], m, **args)
            np.testing.assert_array_equal(current, previous)
    finally:
        sys.modules.pop(name, None)
