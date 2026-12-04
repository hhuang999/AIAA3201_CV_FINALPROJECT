"""Cloud-only regression evidence and figures from existing archived CSV/JSON."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from depthlab.geocalib_posthoc import audit_saved_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = audit_saved_tables(ROOT / "results/part3_geocalib", args.output / "posthoc")
    subprocess.run([sys.executable, "-m", "depthlab.geocalib_figures", "--tables-only",
                    "--output-dir", str(args.output / "figures/part3_geocalib"),
                    "--figures-root", str(args.output / "figures")], cwd=ROOT, check=True)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
