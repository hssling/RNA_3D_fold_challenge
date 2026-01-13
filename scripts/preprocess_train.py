#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np


def load_sequences(path: Path) -> Dict[str, str]:
    sequences = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            sequences[row["target_id"]] = row["sequence"]
    return sequences


def write_target(out_dir: Path, target_id: str, sequence: str, coords: List[List[float]]) -> None:
    out_path = out_dir / f"{target_id}.npz"
    np.savez_compressed(out_path, sequence=sequence, coords=np.asarray(coords, dtype=np.float32))


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess train labels into per-target NPZ files.")
    parser.add_argument("--sequences", type=Path, default=Path("data/raw/train_sequences.csv"))
    parser.add_argument("--labels", type=Path, default=Path("data/raw/train_labels.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/train"))
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    sequences = load_sequences(args.sequences)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    current_id = None
    coords: List[List[float]] = []
    processed = 0
    skip_current = False

    def flush() -> None:
        nonlocal processed, coords, current_id, skip_current
        if current_id is None:
            return
        if skip_current:
            coords = []
            skip_current = False
            return
        seq = sequences.get(current_id)
        if not seq:
            coords = []
            return
        if args.max_length is not None and len(seq) > args.max_length:
            coords = []
            return
        if len(coords) != len(seq):
            coords = []
            return
        out_path = args.out_dir / f"{current_id}.npz"
        if out_path.exists() and not args.overwrite:
            coords = []
            return
        write_target(args.out_dir, current_id, seq, coords)
        processed += 1
        coords = []
        skip_current = False

    with args.labels.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            target_id = row["ID"].split("_", 1)[0]
            if current_id is None:
                current_id = target_id
            if target_id != current_id:
                flush()
                if args.limit is not None and processed >= args.limit:
                    break
                current_id = target_id

            if row["x_1"] == "" or row["y_1"] == "" or row["z_1"] == "":
                skip_current = True
                continue

            coords.append([float(row["x_1"]), float(row["y_1"]), float(row["z_1"])])

    flush()


if __name__ == "__main__":
    main()
