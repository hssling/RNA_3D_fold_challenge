#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rna3d.baseline import generate_models
from rna3d.data import load_sequences, read_submission_columns


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a baseline submission using a simple helix.")
    parser.add_argument("--sequences", type=Path, default=Path("data/raw/test_sequences.csv"))
    parser.add_argument("--sample", type=Path, default=Path("data/raw/sample_submission.csv"))
    parser.add_argument("--output", type=Path, default=Path("submission_baseline.csv"))
    parser.add_argument("--models", type=int, default=5)
    args = parser.parse_args()

    sequences = load_sequences(args.sequences)
    header = read_submission_columns(args.sample)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()

        for target_id, sequence in sequences.items():
            models = generate_models(sequence, num_models=args.models)
            for idx, base in enumerate(sequence, start=1):
                row = {"ID": f"{target_id}_{idx}", "resname": base, "resid": idx}
                for model_idx, coords in enumerate(models, start=1):
                    x, y, z = coords[idx - 1]
                    row[f"x_{model_idx}"] = f"{x:.3f}"
                    row[f"y_{model_idx}"] = f"{y:.3f}"
                    row[f"z_{model_idx}"] = f"{z:.3f}"
                writer.writerow(row)


if __name__ == "__main__":
    main()
