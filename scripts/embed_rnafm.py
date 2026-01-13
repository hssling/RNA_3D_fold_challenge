#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

import fm


def iter_sequences(path: Path) -> List[Tuple[str, str]]:
    items = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            items.append((row["target_id"], row["sequence"]))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RNA-FM embeddings per target.")
    parser.add_argument("--sequences", type=Path, default=Path("data/raw/train_sequences.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/embeddings/rnafm"))
    parser.add_argument("--model", type=str, default="rna_fm_t12")
    parser.add_argument("--layer", type=int, default=12)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model, alphabet = fm.pretrained.load_fm_model_and_alphabet_hub(args.model, theme="rna")
    model = model.to(device)
    model.eval()
    batch_converter = alphabet.get_batch_converter()

    items = iter_sequences(args.sequences)
    if args.limit is not None:
        items = items[: args.limit]

    for target_id, sequence in items:
        if args.max_length is not None and len(sequence) > args.max_length:
            continue
        out_path = args.out_dir / f"{target_id}.npy"
        if out_path.exists():
            continue

        batch = [(target_id, sequence)]
        _, _, tokens = batch_converter(batch)
        tokens = tokens.to(device)
        with torch.no_grad():
            out = model(tokens, repr_layers=[args.layer], return_contacts=False)
        reps = out["representations"][args.layer][0]
        reps = reps[1 : len(sequence) + 1].contiguous().float().cpu().numpy()
        np.save(out_path, reps)


if __name__ == "__main__":
    main()
