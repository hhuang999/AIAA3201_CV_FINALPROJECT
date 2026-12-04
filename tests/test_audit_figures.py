"""Regression checks for independently audited figure and manifest contracts."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from depthlab import geocalib_figures as figures
from depthlab.verify import verify_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_frontier_excludes_dominated_and_backtracking_points():
    points = [(43.0, 0.1145), (65.0, 0.1008), (47.8, 0.0865),
              (48.8, 0.0830), (46.9, 0.0830), (92.8, 0.0832)]
    assert figures.pareto_frontier(points) == [(43.0, 0.1145), (46.9, 0.0830)]
    assert figures.pareto_frontier([(2, .4), (2, .3), (3, .3), (float("nan"), .1)]) == [(2, .3)]


def test_signal_selection_is_independent_for_each_response():
    frame = pd.DataFrame({"feature_block": ["geometry", "geometry"],
                          "scale": [-.01, -.04], "radial": [.01, .0665]})
    assert figures.best_signal_by_target(frame, ["geometry"], "scale") == [-.01]
    assert figures.best_signal_by_target(frame, ["geometry"], "radial") == [.0665]
    saved = pd.read_csv(ROOT / "results/part3_geocalib/diag_signal_r2.csv")
    geometry, patch = figures.best_signal_by_target(
        saved, ["geo_sp3d_control", "patch_mean_std"], "cv_r2_e_geo_radial")
    assert geometry > patch > .05


def test_case_annotation_uses_log_scale_not_absrel():
    row = pd.Series({"median_log_err_geo": np.log1p(.245), "shift_sp_sem": -.098,
                     "abs_rel_geo": .2683})
    assert figures.format_case_annotation(row, False) == "median scale +24.5%"
    assert figures.format_case_annotation(row, True) == "sem=-0.098"


def test_manifest_includes_ai_record_python_scripts_and_workflows(tmp_path):
    paths = ["AI_USE_AND_PROMPTS.txt", "scripts/check.py", ".github/workflows/check.yml",
             "depthlab/one.py", "tests/test_one.py", "docs/README.md", "results/part3_geocalib/table.csv"]
    for relative in paths:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test content\n", encoding="utf-8")
    target = tmp_path / "results/manifest.json"
    result = figures.build_project_manifest(tmp_path, target)
    assert {entry["path"] for entry in result["files"]} == set(paths)
    assert verify_manifest(target, tmp_path)["verified_files"] == len(paths)


def test_cpu_only_pareto_plot_has_no_gpu_key_dependency(tmp_path, monkeypatch):
    base = ROOT / "results/part3_geocalib"
    runtime = json.loads((base / "runtime_overhead.json").read_text())
    for key in list(runtime):
        if "gpu" in key:
            runtime.pop(key)
    captured = []
    monkeypatch.setattr(figures.plt.Figure, "savefig", lambda self, *a, **kw: captured.append(self))
    figures.plot_fig4_bins_lc_pareto(
        tmp_path / "figure.png", pd.read_csv(base / "test_depth_bins.csv"),
        pd.read_csv(base / "oof_learning_curve.csv"), pd.read_csv(base / "test_summary.csv"), runtime)
    assert len(captured) == 1
    frontier = captured[0].axes[-1].lines[0]
    assert np.all(np.diff(frontier.get_xdata()) > 0)
    assert np.all(np.diff(frontier.get_ydata()) < 0)


def test_tables_only_generation_never_opens_dataset_or_prediction_cache(tmp_path, monkeypatch):
    base = ROOT / "results/part3_geocalib"
    called = []
    def table_plot(path, *args, **kwargs):
        called.append(path.name)
        path.write_bytes(b"synthetic plot")
    def forbid(*args, **kwargs):
        raise AssertionError("tables-only unexpectedly invoked raw-data inference")
    for name in ["plot_project_pipeline", "plot_camera_diagnostic", "plot_fig1_architecture_and_oracles",
                 "plot_fig2_ablation_and_ci", "plot_fig3_mechanism_and_spatial_bias", "plot_fig4_bins_lc_pareto"]:
        monkeypatch.setattr(figures, name, table_plot)
    monkeypatch.setattr(figures, "plot_nyu_raw_examples", forbid)
    monkeypatch.setattr(figures, "plot_fig5_qualitative_and_failure_cases", forbid)
    paths = figures.generate_all_figures(
        tmp_path / "absent-data", tmp_path / "absent-preds", tmp_path / "absent-aux", tmp_path / "absent-flip",
        base, base / "diag_oracles.csv", base / "diag_signal_r2.csv", tmp_path / "figures/part3",
        tmp_path / "figures", part2_dir=ROOT / "results/part2_depth_video", tables_only=True)
    assert len(paths) == 6
    assert len(called) == 6
    assert all(path.is_file() for path in paths)


def test_archived_figure_repair_rejects_unverified_source(tmp_path):
    import runpy
    repair = runpy.run_path(str(ROOT / "scripts/repair_archived_figure_labels.py"))["repair"]
    source = tmp_path / "wrong.png"
    source.write_bytes(b"not the archived figure")
    with pytest.raises(ValueError, match="Source SHA-256"):
        repair(source, tmp_path / "output.png")
    assert not (tmp_path / "output.png").exists()


def test_archived_figure_repair_preserves_all_non_annotation_pixels():
    import runpy
    code = runpy.run_path(str(ROOT / "scripts/repair_archived_figure_labels.py"))
    width, height = code["SOURCE_WH"]
    source = np.full((height, width, 4), 255, dtype=np.uint8)
    source[148:3157, 28:622, :3] = [25, 70, 140]
    output = code["_compose"](source)
    x0, y0, x1, y1 = code["TITLE_RECT"]
    mask = np.ones((height, width), dtype=bool)
    mask[y0:y1, x0:x1] = False
    assert np.array_equal(source[mask], output[:height][mask])
    assert output.shape == (height+code["ADDED_HEIGHT"], width, 4)


@pytest.mark.parametrize("frame", [0, 35, 69])
def test_archived_application_footer_repair_preserves_panels(frame, tmp_path):
    import runpy
    code = runpy.run_path(str(ROOT / "scripts/repair_archived_video_footers.py"))
    source = np.full((424, 1920, 3), 245, dtype=np.uint8)
    source[36:396] = [25, 70, 140]
    output = code["_compose"](source, frame)
    assert output.shape == source.shape
    assert np.array_equal(output[:396], source[:396])
    assert not np.array_equal(output[396:], source[396:])
    invalid = tmp_path / "wrong.png"
    invalid.write_bytes(b"not the archived frame")
    with pytest.raises(ValueError, match="Source SHA-256"):
        code["repair"](invalid, tmp_path / "output.png", frame)
    assert not (tmp_path / "output.png").exists()


def test_archived_application_footer_uses_current_generator_wording():
    import ast
    import runpy
    code = runpy.run_path(str(ROOT / "scripts/repair_archived_video_footers.py"))
    tree = ast.parse((ROOT / "depthlab/render_video.py").read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "labeled_panels")
    constants = {node.value for node in ast.walk(function)
                 if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    assert code["SCOPE"] in constants
