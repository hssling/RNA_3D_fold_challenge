#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path


def iter_targets(path: Path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            yield row["target_id"], row["sequence"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MSA files for targets using Kaggle CLI.")
    parser.add_argument("--competition", type=str, default="stanford-rna-3d-folding-2")
    parser.add_argument("--sequences", type=Path, default=Path("data/raw/train_sequences.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/MSA"))
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    for target_id, sequence in iter_targets(args.sequences):
        if args.max_length is not None and len(sequence) > args.max_length:
            continue
        msa_name = f"{target_id}.MSA.fasta"
        out_path = args.out_dir / msa_name
        if out_path.exists():
            continue
        cmd = [
            "kaggle",
            "competitions",
            "download",
            "-c",
            args.competition,
            "-f",
            f"MSA/{msa_name}",
            "-p",
            str(args.out_dir),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            continue
        downloaded += 1
        if args.limit is not None and downloaded >= args.limit:
            break

    print(f"downloaded={downloaded}")


if __name__ == "__main__":
    main()
