"""Regression tests for the independent audit's cache/provenance findings."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from depthlab import geocalib_cache as gc
from depthlab import geocalib_io as gio
from depthlab.cache import write_complete_manifest


def _raw_fixture(tmp_path, known=False):
    root = tmp_path / "raw"
    root.mkdir()
    np.save(root / "indices.npy", np.arange(2, dtype=np.int64))
    np.save(root / "depth.npy", np.ones((2, 2, 2), dtype=np.float32))
    np.save(root / "intrinsics.npy", np.repeat(np.eye(3, dtype=np.float32)[None], 2, axis=0))
    signature = {
        "indices": [0, 1], "shape": [2, 2, 2], "dtype": "float32",
        "known_intrinsics": known, "data": {}, "source": {}, "weights": {},
        "backend": "test", "preprocessing": "test", "seed": 0,
    }
    write_complete_manifest(root, signature)
    return root


def _official_split_stub(monkeypatch):
    monkeypatch.setattr(gio, "splits", lambda _: {
        "train": np.arange(795), "test": np.arange(795, 1449),
    })


def test_raw_cache_requires_completion_manifest(tmp_path, monkeypatch):
    _official_split_stub(monkeypatch)
    raw = _raw_fixture(tmp_path)
    (raw / "manifest.json").unlink()
    with pytest.raises(ValueError, match="completion manifest"):
        gio.VerifiedCache(raw, tmp_path, verify_scenes=False)


def test_raw_cache_rejects_known_intrinsics_even_with_valid_hashes(tmp_path, monkeypatch):
    _official_split_stub(monkeypatch)
    raw = _raw_fixture(tmp_path, known=True)
    with pytest.raises(ValueError, match="camera mode"):
        gio.VerifiedCache(raw, tmp_path, verify_scenes=False)


def test_raw_cache_rejects_tampered_prediction(tmp_path, monkeypatch):
    _official_split_stub(monkeypatch)
    raw = _raw_fixture(tmp_path)
    depth = np.load(raw / "depth.npy")
    depth[0, 0, 0] = 1.1
    np.save(raw / "depth.npy", depth)
    with pytest.raises(ValueError, match="checksum mismatch"):
        gio.VerifiedCache(raw, tmp_path, verify_scenes=False)


@pytest.fixture
def features(tmp_path, monkeypatch):
    aux, flip = tmp_path / "aux", tmp_path / "flip"
    aux.mkdir()
    flip.mkdir()
    base = types.SimpleNamespace(
        allowed_split="train", train_ids=np.array([0]), test_ids=np.array([1]),
        allowed_ids=np.array([0]), indices=np.arange(2), hashes={},
        input_hashes={key: str(i) * 64 for i, key in enumerate((
            "nyu_mat_sha256", "splits_sha256", "depth_npy_sha256",
            "intrinsics_npy_sha256", "indices_npy_sha256",
        ))},
    )
    def guard(index):
        if int(index) != 0:
            raise PermissionError("split")
        return int(index)
    base._check_index = guard
    monkeypatch.setattr(gc, "load_nyu_rgb_cache", lambda *a, **k: base)
    for folder in (aux, flip):
        np.save(folder / "indices.npy", base.indices)
    for name in ("cls_tokens", "patch_mean", "patch_std"):
        np.save(aux / (name + ".npy"), np.ones((2, 4), dtype=np.float32))
    np.save(aux / "depth_feat_stats.npy", np.ones((2, 6), dtype=np.float32))
    np.save(aux / "confidence_summary.npy", np.ones((2, len(gc.CONF_SUMMARY_NAMES)), dtype=np.float32))
    np.save(aux / "confidence_f16.npy", np.ones((2, 480, 640), dtype=np.float16))
    np.save(flip / "depth_flip.npy", np.ones((2, 480, 640), dtype=np.float32))
    np.save(flip / "confidence_flip_f16.npy", np.ones((2, 480, 640), dtype=np.float16))
    np.save(flip / "cls_tokens_flip.npy", np.ones((2, 4), dtype=np.float32))
    np.save(flip / "intrinsics_flip.npy", np.repeat(np.eye(3, dtype=np.float32)[None], 2, axis=0))

    def update():
        for folder, filenames in ((aux, gc.AUX_FILES), (flip, gc.FLIP_FILES)):
            payload = {
                "complete": True, **gc._base_cache_identity(base),
                "weights_sha256": gc.PINNED_WEIGHTS,
                "files_sha256": {name: gio.file_sha256(folder / name) for name in filenames},
            }
            (folder / "manifest_cache.json").write_text(json.dumps(payload), encoding="utf-8")

    update()
    return types.SimpleNamespace(aux=aux, flip=flip, base=base, update=update, root=tmp_path)


def _load(features):
    return gc.VerifiedGeoCalibCache(
        features.root / "raw", features.aux, features.flip, features.root, verify_scenes=False,
    )


def test_feature_reader_accepts_hash_bound_historical_manifest(features):
    cache = _load(features)
    np.testing.assert_array_equal(cache.patch_mean_for([0]), np.ones((1, 4)))
    np.testing.assert_array_equal(cache.intrinsics_flip(0), np.eye(3))
    with pytest.raises(PermissionError):
        cache.depth_flip(1)
    assert "source" not in cache.aux_manifest  # Do not invent historical provenance.


@pytest.mark.parametrize("folder,name", [
    ("aux", "cls_tokens.npy"), ("aux", "patch_mean.npy"), ("aux", "patch_std.npy"),
    ("aux", "depth_feat_stats.npy"), ("aux", "confidence_f16.npy"),
    ("aux", "confidence_summary.npy"), ("flip", "depth_flip.npy"),
    ("flip", "intrinsics_flip.npy"), ("flip", "confidence_flip_f16.npy"),
    ("flip", "cls_tokens_flip.npy"),
])
def test_all_ten_feature_arrays_reject_nonfinite_values(features, folder, name):
    path = getattr(features, folder) / name
    array = np.load(path)
    array[0].flat[0] = np.nan
    np.save(path, array)
    features.update()  # Valid hashes must not mask invalid numeric content.
    with pytest.raises(ValueError, match="Nonfinite"):
        _load(features)


@pytest.mark.parametrize("folder", ["aux", "flip"])
def test_feature_reader_rejects_reordered_indices(features, folder):
    np.save(getattr(features, folder) / "indices.npy", np.array([1, 0]))
    features.update()
    with pytest.raises(ValueError, match="indices disagree"):
        _load(features)


def test_feature_reader_rejects_invalid_flip_camera(features):
    path = features.flip / "intrinsics_flip.npy"
    k = np.load(path)
    k[0, 0, 0] = -1.0
    np.save(path, k)
    features.update()
    with pytest.raises(ValueError, match="Invalid flip intrinsics"):
        _load(features)


def test_feature_reader_rejects_wrong_patch_shape(features):
    np.save(features.aux / "patch_mean.npy", np.ones((2, 3), dtype=np.float32))
    features.update()
    with pytest.raises(ValueError, match="patch_mean.*shape"):
        _load(features)


@pytest.mark.parametrize("mode", ["missing", "tampered", "foreign_base"])
def test_complete_cache_cannot_skip_missing_or_tampered_files(features, monkeypatch, mode):
    called = []
    monkeypatch.setattr(gc, "source_identity", lambda source, revision: called.append((source, revision)) or {
        "revision": revision, "tracked_source_clean": True,
    })
    monkeypatch.setattr(gc, "_load_local_unidepth", lambda *a, **k: pytest.fail("Must not load backbone"))
    if mode == "missing":
        (features.flip / "depth_flip.npy").unlink()
    elif mode == "tampered":
        np.save(features.aux / "patch_mean.npy", np.zeros((2, 4), dtype=np.float32))
    else:
        path = features.aux / "manifest_cache.json"
        metadata = json.loads(path.read_text())
        metadata["orig_intrinsics_sha256"] = "x" * 64
        path.write_text(json.dumps(metadata))
    with pytest.raises((ValueError, FileNotFoundError)):
        gc.build_aux_and_flip_caches(
            features.root, features.root / "source", features.root / "weights",
            features.root / "raw", features.aux, features.flip,
        )
    assert called == [(features.root / "source", gc.UPSTREAM_REVISION)]


def test_complete_cache_skip_checks_source_identity(features, monkeypatch):
    def invalid_source(source, revision):
        raise ValueError("Upstream source differs from the pinned clean revision")
    monkeypatch.setattr(gc, "source_identity", invalid_source)
    with pytest.raises(ValueError, match="pinned clean revision"):
        gc.build_aux_and_flip_caches(
            features.root, features.root / "source", features.root / "weights",
            features.root / "raw", features.aux, features.flip,
        )


def test_successful_cache_skip_does_not_load_backbone(features, monkeypatch):
    monkeypatch.setattr(gc, "source_identity", lambda *a: {"revision": gc.UPSTREAM_REVISION, "tracked_source_clean": True})
    monkeypatch.setattr(gc, "_load_local_unidepth", lambda *a, **k: pytest.fail("Must not load backbone"))
    result = gc.build_aux_and_flip_caches(
        features.root, features.root / "source", features.root / "weights",
        features.root / "raw", features.aux, features.flip,
    )
    assert result["aux_manifest"]["complete"] is True


def test_optional_imports_keep_real_modules(monkeypatch):
    actual = {name: types.ModuleType(name) for name in ("torchvision", "timm", "wandb")}
    for name, module in actual.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(gc, "import_module", lambda name: actual[name])
    with gc._install_unidepth_shims():
        assert all(sys.modules[name] is module for name, module in actual.items())
    assert all(sys.modules[name] is module for name, module in actual.items())


def test_missing_optional_shims_are_removed_after_error(monkeypatch):
    for name in list(sys.modules):
        if name.split(".")[0] in ("torchvision", "timm", "wandb"):
            monkeypatch.delitem(sys.modules, name)
    def absent(name):
        raise ModuleNotFoundError(f"No module named {name}", name=name)
    monkeypatch.setattr(gc, "import_module", absent)
    with pytest.raises(RuntimeError, match="model construction failed"):
        with gc._install_unidepth_shims():
            assert sys.modules["torchvision"]._depthlab_shim
            assert callable(sys.modules["torchvision.transforms.functional"].normalize)
            raise RuntimeError("model construction failed")
    assert not any(name.split(".")[0] in ("torchvision", "timm", "wandb") for name in sys.modules)


def test_broken_optional_installation_is_not_hidden(monkeypatch):
    def broken(name):
        raise ModuleNotFoundError("No module named dependency", name="missing_transitive_dependency")
    monkeypatch.setattr(gc, "import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="dependency"):
        with gc._install_unidepth_shims():
            pytest.fail("Broken installed packages must not be replaced with shims")
