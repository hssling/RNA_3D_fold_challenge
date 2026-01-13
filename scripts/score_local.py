#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from rna3d.metrics import score_submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a submission using the Ribonanza TM-score metric.")
    parser.add_argument("--solution", type=Path, default=Path("data/raw/validation_labels.csv"))
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--usalign", type=Path, default=Path("data/usalign/USalign"))
    parser.add_argument("--max-targets", type=int, default=None)
    parser.add_argument("--max-native", type=int, default=40)
    parser.add_argument("--max-pred", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=30, help="USalign timeout per alignment (seconds)")
    args = parser.parse_args()

    solution = pd.read_csv(args.solution)
    submission = pd.read_csv(args.submission)

    score = score_submission(
        solution,
        submission,
        args.usalign,
        max_targets=args.max_targets,
        max_pred_models=args.max_pred,
        max_native_models=args.max_native,
        timeout_s=args.timeout,
    )
    print(f"TM-score: {score:.6f}")


if __name__ == "__main__":
    main()
