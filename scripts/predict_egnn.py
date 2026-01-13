#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rna3d.baseline import generate_models
from rna3d.data import load_sequences_with_chains, read_submission_columns
from rna3d.edges import (
    EDGE_TYPE_LOCAL,
    EDGE_TYPE_LONG,
    EDGE_TYPE_MSA,
    EDGE_TYPE_RNAFOLD,
    EDGE_TYPE_SECONDARY,
    combine_edge_sets,
    build_local_edges,
    build_rnafold_edges,
    build_secondary_structure_edges,
    build_sequence_long_edges,
    load_edges,
    load_msa_edges,
)
from rna3d.egnn import EGNNConfig, EGNNModel
from rna3d.features import load_embeddings, sequence_to_indices


def init_coords(length: int, device: torch.device, noise: float) -> torch.Tensor:
    idx = torch.arange(length, device=device, dtype=torch.float32)
    x = torch.cos(idx * 2.0 * torch.pi / 11.0) * 10.0
    y = torch.sin(idx * 2.0 * torch.pi / 11.0) * 10.0
    z = idx * 2.8
    coords = torch.stack([x, y, z], dim=-1)
    if noise > 0:
        coords = coords + torch.randn_like(coords) * noise
    return coords


def sample_pairs(length: int, samples: int, min_sep: int) -> np.ndarray:
    if length < 2 or samples <= 0:
        return np.zeros((2, 0), dtype=np.int64)
    pairs = set()
    max_tries = samples * 10
    tries = 0
    while len(pairs) < samples and tries < max_tries:
        i = np.random.randint(0, length - 1)
        j = np.random.randint(i + 1, length)
        if j - i < min_sep:
            tries += 1
            continue
        pairs.add((i, j))
        tries += 1
    if not pairs:
        return np.zeros((2, 0), dtype=np.int64)
    src, dst = zip(*pairs)
    return np.asarray([src, dst], dtype=np.int64)


def refine_coords(coords: torch.Tensor, pair_index: torch.Tensor, target_dists: torch.Tensor, steps: int) -> torch.Tensor:
    if steps <= 0 or pair_index.numel() == 0:
        return coords
    with torch.enable_grad():
        coords = coords.clone().requires_grad_(True)
        opt = torch.optim.Adam([coords], lr=0.05)
        target_dists = target_dists.detach()
        for _ in range(steps):
            opt.zero_grad()
            dists = torch.linalg.norm(coords[pair_index[0]] - coords[pair_index[1]], dim=-1)
            loss = F.mse_loss(dists, target_dists)
            loss.backward()
            opt.step()
        return coords.detach()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate submission using an EGNN model.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequences", type=Path, default=Path("data/raw/test_sequences.csv"))
    parser.add_argument("--sample", type=Path, default=Path("data/raw/sample_submission.csv"))
    parser.add_argument("--output", type=Path, default=Path("submission_egnn.csv"))
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--edges-dir", type=Path, default=Path("data/processed/edges"))
    parser.add_argument("--min-sep", type=int, default=4)
    parser.add_argument("--max-sep", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--auto-long-edges", action="store_true")
    parser.add_argument("--secondary-edges", action="store_true")
    parser.add_argument("--secondary-max-length", type=int, default=128)
    parser.add_argument("--min-loop-length", type=int, default=3)
    parser.add_argument("--rnafold-edges", action="store_true")
    parser.add_argument("--msa-edges", action="store_true")
    parser.add_argument("--msa-dir", type=Path, default=Path("data/raw/MSA"))
    parser.add_argument("--msa-min-valid-frac", type=float, default=0.1)
    parser.add_argument("--msa-min-score", type=float, default=0.1)
    parser.add_argument("--msa-max-seqs", type=int, default=200)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--noise", type=float, default=0.2)
    parser.add_argument("--refine-steps", type=int, default=0)
    parser.add_argument("--refine-samples", type=int, default=2048)
    parser.add_argument("--refine-min-sep", type=int, default=3)
    parser.add_argument("--embeddings-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    config = EGNNConfig(**ckpt["config"])
    model = EGNNModel(config).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    sequences = load_sequences_with_chains(args.sequences)
    header = read_submission_columns(args.sample)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()

        for target_id, info in sequences.items():
            sequence = info.sequence
            chain_lengths = info.chain_lengths
            if len(sequence) > args.max_length:
                models = generate_models(sequence, num_models=5)
                for idx, base in enumerate(sequence, start=1):
                    row = {"ID": f"{target_id}_{idx}", "resname": base, "resid": idx}
                    for model_idx, coords in enumerate(models, start=1):
                        x, y, z = coords[idx - 1]
                        row[f"x_{model_idx}"] = f"{x:.3f}"
                        row[f"y_{model_idx}"] = f"{y:.3f}"
                        row[f"z_{model_idx}"] = f"{z:.3f}"
                    writer.writerow(row)
                continue

            seq_idx = torch.from_numpy(sequence_to_indices(sequence)).to(device)
            local_edges = build_local_edges(len(sequence), args.window, chain_lengths=chain_lengths)
            edge_sets = [(local_edges, EDGE_TYPE_LOCAL)]
            extra_edges = load_edges(args.edges_dir, target_id)
            if extra_edges is not None and extra_edges.size > 0:
                edge_sets.append((extra_edges, EDGE_TYPE_LONG))
            if args.auto_long_edges:
                long_edges = build_sequence_long_edges(
                    sequence, min_sep=args.min_sep, max_sep=args.max_sep, top_k=args.top_k
                )
                if long_edges.size > 0:
                    edge_sets.append((long_edges, EDGE_TYPE_LONG))
            if args.secondary_edges:
                secondary_edges = build_secondary_structure_edges(
                    sequence,
                    chain_lengths=chain_lengths,
                    min_loop_length=args.min_loop_length,
                    max_length=args.secondary_max_length,
                )
                if secondary_edges.size > 0:
                    edge_sets.append((secondary_edges, EDGE_TYPE_SECONDARY))
            if args.rnafold_edges:
                rnafold_edges = build_rnafold_edges(
                    sequence,
                    chain_lengths=chain_lengths,
                    min_loop_length=args.min_loop_length,
                )
                if rnafold_edges.size > 0:
                    edge_sets.append((rnafold_edges, EDGE_TYPE_RNAFOLD))
            if args.msa_edges:
                msa_edges = load_msa_edges(
                    args.msa_dir,
                    target_id,
                    sequence,
                    min_sep=args.min_sep,
                    max_sep=args.max_sep,
                    top_k=args.top_k,
                    min_valid_frac=args.msa_min_valid_frac,
                    min_score=args.msa_min_score,
                    max_seqs=args.msa_max_seqs,
                )
                if msa_edges is not None and msa_edges.size > 0:
                    edge_sets.append((msa_edges, EDGE_TYPE_MSA))
            edge_index, edge_types = combine_edge_sets(edge_sets)
            edge_index = torch.from_numpy(edge_index).to(device)
            edge_types = torch.from_numpy(edge_types).to(device)
            node_features = None
            if args.embeddings_dir is not None:
                emb = load_embeddings(args.embeddings_dir, target_id, len(sequence))
                if emb is not None:
                    node_features = torch.from_numpy(emb).to(device)
            models = []
            with torch.no_grad():
                for _ in range(5):
                    x_init = init_coords(len(sequence), device, noise=args.noise)
                    pred, h = model(
                        seq_idx,
                        x_init,
                        edge_index,
                        node_features=node_features,
                        edge_types=edge_types,
                        return_embeddings=True,
                    )
                    if args.refine_steps > 0 and model.distance_head is not None:
                        pair_index = sample_pairs(len(sequence), args.refine_samples, args.refine_min_sep)
                        if pair_index.size > 0:
                            pair_index_t = torch.from_numpy(pair_index).to(device)
                            target_dists = model.predict_distances(h, pair_index_t)
                            pred = refine_coords(pred, pair_index_t, target_dists, args.refine_steps)
                    models.append(pred.cpu().numpy())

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
