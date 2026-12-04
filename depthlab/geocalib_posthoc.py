"""Explicit post-hoc analysis of saved evaluation tables; never loads images or fits models."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .geocalib_evaluate import paired_scene_bootstrap, compute_change_counts
from .geocalib_io import file_sha256, write_csv_lf, write_json_lf


def audit_saved_tables(results_dir: Path, output_dir: Path, audit_ids: list[int] | None = None) -> dict:
    results_dir, output_dir = Path(results_dir), Path(output_dir)
    per_path = results_dir / "test_per_image.csv"
    diag_path = results_dir / "test_mechanism_diagnostics.csv"
    per = pd.read_csv(per_path)
    diag = pd.read_csv(diag_path)
    pairs = [("geosem_scale", "geocalib_3d")]
    boot = paired_scene_bootstrap(per, pairs, seed=20261111, replicates=10000)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv_lf(output_dir / "audit_semantic_bootstrap.csv", boot)
    write_csv_lf(output_dir / "audit_semantic_change_counts.csv", compute_change_counts(per, pairs))
    selected = diag[diag["index"].isin(audit_ids)] if audit_ids is not None else diag[diag["f_tilde"] < .75]
    case = per.merge(selected, on=["index", "scene"], how="inner", validate="many_to_one")
    # Labels describe observed errors here, after scoring; they never enter inference.
    raw = per[per.method == "raw"].set_index("index").abs_rel
    geo = per[per.method == "geo_focal_3d"].set_index("index").abs_rel
    case["regime_group"] = case["index"].map(lambda i: "geometry_regresses_vs_raw" if geo.loc[i] > raw.loc[i] else "geometry_improves_or_ties_raw")
    write_csv_lf(output_dir / "posthoc_low_focal_cases.csv", case)
    receipt = {
        "schema": "saved_table_posthoc_audit_v1",
        "scope": "reused benchmark; post-hoc analysis only",
        "new_predictions": False, "new_training": False,
        "bootstrap_seed": 20261111, "replicates": 10000,
        "interval": "two-sided percentile 95%", "p_value": "one-sided empirical fraction <= 0",
        "case_selection": {"explicit_ids": audit_ids, "default_rule": "f_tilde < 0.75"},
        "sources": {p.name: file_sha256(p) for p in (per_path, diag_path)},
    }
    write_json_lf(output_dir / "audit_saved_results_receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/part3_geocalib"))
    parser.add_argument("--output", type=Path, default=Path("outputs/reproduction/posthoc"))
    parser.add_argument("--audit-ids", type=int, nargs="+", default=None)
    args = parser.parse_args()
    audit_saved_tables(args.results, args.output, args.audit_ids)


if __name__ == "__main__":
    main()
