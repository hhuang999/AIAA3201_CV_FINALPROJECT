"""Entrypoint contracts for shell pipelines without inference or figure generation."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("explicit", [False, True])
def test_shell_defaults_compose_and_explicit_paths_are_preserved(tmp_path, explicit):
    recorder = tmp_path / "python-recorder"
    recorder.write_text(
        "#!" + sys.executable + "\nimport json,os,sys\n"
        "with open(os.environ['RECORDER_LOG'], 'a') as out: out.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    recorder.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    env = dict(os.environ, METRIC_PYTHON=str(recorder), VIDEO_PYTHON=str(recorder), RECORDER_LOG=str(log))
    paths = ["data directory", "source directory", "output directory", "result directory"]
    baseline_args = paths if explicit else []
    evaluation_args = [paths[0], paths[2], paths[3]] if explicit else []
    subprocess.run(["bash", str(ROOT / "scripts/run_baselines.sh"), *baseline_args], cwd=tmp_path, env=env, check=True)
    subprocess.run(["bash", str(ROOT / "scripts/run_evaluation.sh"), *evaluation_args], cwd=tmp_path, env=env, check=True)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    nyu = next(call for call in calls if call[1] == "depthlab.infer_nyu")
    assert not any(call[1] == "depthlab.geocalib_cache" for call in calls)
    known = next(call for call in calls if call[1] == "depthlab.infer_nyu" and "--known-intrinsics" in call)
    diagnose = next(call for call in calls if call[1] == "depthlab.diagnose")
    render = next(call for call in calls if call[1] == "depthlab.render_video")
    summary = next(call for call in calls if call[1] == "depthlab.summarize_baselines")
    evaluation = next(call for call in calls if call[1] == "depthlab.geocalib_evaluate")

    def option(call, key):
        return call[call.index(key) + 1]

    expected_output = paths[2] if explicit else "outputs"
    expected_result = paths[3] if explicit else "outputs/reproduction"
    expected_eval_out = paths[3] if explicit else "outputs/reproduction/part3_geocalib"
    assert option(nyu, "--output") == expected_output + "/nyu_rgb"
    assert option(known, "--output") == expected_output + "/nyu_known"
    assert option(known, "--split") == "train"
    assert option(diagnose, "--predictions") == option(nyu, "--output")
    assert option(diagnose, "--known-predictions") == option(known, "--output")
    assert option(diagnose, "--output") == expected_result + "/part2_depth_video"
    assert option(render, "--metrics-dir") == option(diagnose, "--output")
    assert option(render, "--results") == expected_result + "/figures/part2_video"
    assert option(summary, "--output") == option(diagnose, "--output")
    assert option(evaluation, "--orig-preds") == option(nyu, "--output")
    assert option(evaluation, "--output") == expected_eval_out
    assert "--force" not in evaluation
    assert not (tmp_path / "outputs").exists()
    assert not (tmp_path / "results").exists()
