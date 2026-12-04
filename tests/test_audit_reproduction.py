"""Regression checks for the collaborator audit's reproduction and presentation defects."""
from argparse import Namespace
import json

import numpy as np
import pandas as pd
import pytest

from depthlab import diagnose, render_video, stereo
from depthlab.summarize_baselines import RUNTIMES, summarize


def test_camera_diagnosis_allows_prepare_summary_but_protects_its_own_outputs(tmp_path, monkeypatch):
    (tmp_path / "data_summary.json").write_text("{}")

    class ReachedDataPreparation(Exception):
        pass

    def reached(_):
        raise ReachedDataPreparation

    monkeypatch.setattr(diagnose, "splits", reached)
    args = Namespace(output=tmp_path, data_root=tmp_path, force=False)
    with pytest.raises(ReachedDataPreparation):
        diagnose.diagnose(args)
    (tmp_path / "camera_diagnostic_scores.csv").write_text("existing evidence")
    with pytest.raises(FileExistsError, match="camera_diagnostic_scores"):
        diagnose.diagnose(args)
    assert (tmp_path / "camera_diagnostic_scores.csv").read_text() == "existing evidence"
    args.force = True
    with pytest.raises(ReachedDataPreparation):
        diagnose.diagnose(args)


def test_stereo_metric_depth_uses_doffs_metres_and_reports_retained_coverage():
    # f*B = 20 m*px: GT depths 1 and 0.5 m; retained prediction is 2 m.
    calib = {"focal": 100., "baseline": 200., "doffs": 10.}
    target = np.array([[10., 30., np.inf]], np.float32)
    prediction = np.array([[0.01, -1., 1.]], np.float32)
    out = stereo.metric_depth_errors(prediction, target, np.array([[True, False, True]]), calib)
    expected = float(stereo.disparity_to_depth(prediction, 100., 200., 10.)[0, 0] - 1.)
    assert out["depth_gt_pixels"] == 2
    assert out["depth_retained_pixels"] == 1
    assert out["depth_coverage"] == .5
    assert out["z_mae_m"] == pytest.approx(expected)
    assert out["z_rmse_m"] == pytest.approx(expected)
    assert out["z_abs_rel"] == pytest.approx(expected)


def test_stereo_default_leaves_no_large_arrays_and_respects_figure_directory(tmp_path, monkeypatch):
    scene = tmp_path / "data/MiddEval3/trainingQ/synthetic"
    scene.mkdir(parents=True)
    (scene / "calib.txt").write_text("test fixture")
    image = np.zeros((2, 4, 3), dtype=np.uint8)
    target = np.full((2, 4), 8., np.float32)
    calib = {"ndisp": 16, "focal": 100., "baseline": 200., "doffs": 0.}
    monkeypatch.setattr(stereo, "load_scene", lambda _: (image, image, target, None, calib))
    monkeypatch.setattr(stereo, "match_pair", lambda *a, **k: (target, np.ones_like(target, bool), .01))
    plotted = []
    monkeypatch.setattr(stereo, "plot_scene", lambda *args: plotted.append(args[-1]))
    output, figures = tmp_path / "metrics", tmp_path / "figures"
    stereo.run(tmp_path / "data", output, figures_dir=figures)
    assert not list(output.rglob("*.npy"))
    assert plotted == [figures / "synthetic.png"]
    depth = pd.read_csv(output / "stereo_metric_depth_summary.csv")
    np.testing.assert_array_equal(depth["z_abs_rel"], np.zeros(3))
    assert json.loads((output / "stereo_runtime.json").read_text())["arrays"].startswith("not saved")


def test_blur_panels_use_application_footer(monkeypatch):
    text = []
    monkeypatch.setattr(render_video.cv2, "putText", lambda image, value, *a, **k: text.append(value))
    panel = np.zeros((40, 70, 3), np.uint8)
    render_video.labeled_panels([panel] * 3, ["RGB", "Image", "Video"], 0, 70, 24, application=True)
    assert "Background blur:" in text[-1]
    assert "not a common metric plane" in text[-1]
    assert "Relative depth:" not in text[-1]


def test_video_metrics_are_saved_separately_with_reproducible_summary(tmp_path, monkeypatch):
    from contextlib import nullcontext
    frames = np.zeros((3, 100, 300, 3), np.uint8)
    image_depth = np.stack([np.full((100, 300), n, np.float32) for n in (0, 1, 2)])
    video_depth = image_depth * 2
    info = {"fps": 24., "decoded_frames_sha256": "synthetic_frames"}
    monkeypatch.setattr(render_video, "load_frames", lambda _: (frames, info))
    monkeypatch.setattr(render_video, "load_video_predictions",
                        lambda path, *args: (image_depth if path.name == "image" else video_depth,
                                             {"depth_archive_sha256": path.name}))

    class Writer:
        def append_data(self, frame):
            pass

        def write(self, *args):
            pass

    monkeypatch.setattr(render_video.imageio, "get_writer", lambda *a, **k: nullcontext(Writer()))
    monkeypatch.setattr(render_video.zipfile, "ZipFile", lambda *a, **k: nullcontext(Writer()))
    monkeypatch.setattr(render_video.imageio, "imwrite", lambda *a, **k: None)
    monkeypatch.setattr(render_video.plt.Figure, "savefig", lambda *a, **k: None)
    args = Namespace(frames=tmp_path, image_predictions=tmp_path / "image", video_predictions=tmp_path / "video",
                     output=tmp_path / "delivery", results=tmp_path / "figures", metrics_dir=tmp_path / "metrics")
    render_video.render(args)
    assert not (args.results / "video_display.json").exists()
    assert (args.metrics_dir / "video_display.json").is_file()
    adjacent = pd.read_csv(args.metrics_dir / "video_adjacent_change.csv")
    summary = pd.read_csv(args.metrics_dir / "video_change_summary.csv").set_index("method")
    assert len(adjacent) == 4
    np.testing.assert_allclose(summary["mean_adjacent_change"], [.5, .5])


def test_runtime_summary_is_from_supplied_logs_and_retains_scope_provenance(tmp_path):
    cache = tmp_path / "outputs"
    for i, (folder, _) in enumerate(RUNTIMES):
        path = cache / folder
        path.mkdir(parents=True)
        (path / "runtime.json").write_text(json.dumps({
            "mean_seconds": .01 * (i + 1), "network_hw": [12, 16], "gpu": "CPU test",
            "precision": "FP32", "torch": "test-version", "warmup_images": 2,
            "scope": "synthetic measured scope", "peak_allocated_mib": None}))
    destination = tmp_path / "summary"
    rows = summarize(cache, destination)
    assert [row["seconds_per_image_or_frame"] for row in rows] == [.01, .02, .03, .04]
    receipt = json.loads((destination / "efficiency_provenance.json").read_text())
    assert receipt["runtimes"]["nyu_rgb"]["warmup_images"] == 2
    assert receipt["runtimes"]["nyu_rgb"]["timing_scope"] == "synthetic measured scope"
    assert len(receipt["runtimes"]["nyu_rgb"]["sha256"]) == 64


def test_ridge_selection_is_per_target_not_reused_from_scale():
    from depthlab.geocalib_diagnose import best_signal_rows
    frame = pd.DataFrame([
        {"feature_block": "geometry", "ridge_lam": 1., "cv_r2_e_geo_med": -.04,
         "cv_r2_e_geo_absrel": .1, "cv_r2_e_geo_slope_v": .2, "cv_r2_e_geo_radial": .066},
        {"feature_block": "geometry", "ridge_lam": 10., "cv_r2_e_geo_med": -.009,
         "cv_r2_e_geo_absrel": .01, "cv_r2_e_geo_slope_v": .02, "cv_r2_e_geo_radial": .03},
    ])
    result = best_signal_rows(frame).set_index("selection_target")
    assert result.loc["cv_r2_e_geo_med", "ridge_lam"] == 10.
    assert result.loc["cv_r2_e_geo_radial", "ridge_lam"] == 1.
