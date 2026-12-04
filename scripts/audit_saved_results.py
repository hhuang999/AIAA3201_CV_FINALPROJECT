"""Cloud-only regression evidence and figures from existing archived CSV/JSON."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from depthlab.geocalib_posthoc import audit_saved_tables
from repair_archived_figure_labels import SOURCE_COMMIT, SOURCE_PATH, repair
from repair_archived_video_footers import repair as repair_footer


def verify_preserved_numerical_evidence(output: Path) -> dict:
    """Keep original numerical results distinct from newly computed audit tables."""
    paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", SOURCE_COMMIT], cwd=ROOT).decode().splitlines()
    entries = []
    for name in paths:
        if (not name.startswith(("results/part1_stereo/", "results/part2_depth_video/", "results/part3_geocalib/"))
                or Path(name).suffix not in (".csv", ".json")
                or name == "results/part3_geocalib/test_evaluation_receipt.json"):
            continue
        original = subprocess.check_output(["git", "show", f"{SOURCE_COMMIT}:{name}"], cwd=ROOT)
        current = (ROOT / name).read_bytes()
        if current != original:
            raise AssertionError(f"Historical numerical evidence changed: {name}")
        entries.append({"path": name, "sha256": hashlib.sha256(current).hexdigest(), "bytes": len(current)})
    result = {"source_commit": SOURCE_COMMIT, "verified_files": len(entries), "files": entries,
              "receipt_exception": "Only test-evaluation provenance wording was corrected; its original execution commit remains unchanged."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_preserved_numerical_evidence(args.output / "posthoc/audit_preserved_evidence.json")
    receipt = audit_saved_tables(ROOT / "results/part3_geocalib", args.output / "posthoc")
    subprocess.run([sys.executable, "-m", "depthlab.geocalib_figures", "--tables-only",
                    "--output-dir", str(args.output / "figures/part3_geocalib"),
                    "--figures-root", str(args.output / "figures")], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory() as scratch:
        source = Path(scratch) / "archived_fig5.png"
        source.write_bytes(subprocess.check_output(["git", "show", f"{SOURCE_COMMIT}:{SOURCE_PATH}"], cwd=ROOT))
        repair(source, args.output / "figures/part3_geocalib/fig5_qualitative_and_failure_cases.png",
               args.output / "posthoc/audit_fig5_display_correction.json")
        for frame in (0, 35, 69):
            filename = f"application_frame_{frame:02d}.png"
            relative = f"results/figures/part2_video/{filename}"
            source = Path(scratch) / filename
            source.write_bytes(subprocess.check_output(["git", "show", f"{SOURCE_COMMIT}:{relative}"], cwd=ROOT))
            repair_footer(source, args.output / "figures/part2_video" / filename, frame,
                          args.output / f"posthoc/audit_application_frame_{frame:02d}_footer.json")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
