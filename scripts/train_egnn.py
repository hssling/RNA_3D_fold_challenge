#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
import torch.nn.functional as F

from rna3d.data import load_sequences_with_chains
from rna3d.dataset import list_npz_files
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
from rna3d.geometry import aligned_mse


def init_coords(length: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(length, device=device, dtype=torch.float32)
    x = torch.cos(idx * 2.0 * torch.pi / 11.0) * 10.0
    y = torch.sin(idx * 2.0 * torch.pi / 11.0) * 10.0
    z = idx * 2.8
    return torch.stack([x, y, z], dim=-1)


def load_target(path: Path) -> tuple[str, str, torch.Tensor, torch.Tensor]:
    data = np.load(path, allow_pickle=True)
    target_id = path.stem
    sequence = str(data["sequence"].item())
    coords = torch.from_numpy(data["coords"]).float()
    seq_idx = torch.from_numpy(sequence_to_indices(sequence))
    return target_id, sequence, seq_idx, coords


def compute_backbone_stats(files: list[Path], max_length: Optional[int]) -> tuple[float, float]:
    total = 0
    sum_dist = 0.0
    sum_sq = 0.0
    for npz_path in files:
        data = np.load(npz_path, allow_pickle=True)
        sequence = str(data["sequence"].item())
        if max_length is not None and len(sequence) > max_length:
            continue
        coords = data["coords"]
        if coords.shape[0] < 2:
            continue
        diffs = coords[1:] - coords[:-1]
        dists = np.linalg.norm(diffs, axis=-1)
        sum_dist += float(dists.sum())
        sum_sq += float((dists ** 2).sum())
        total += int(dists.size)
    if total == 0:
        raise ValueError("No backbone distances found to compute stats.")
    mean = sum_dist / total
    var = max(0.0, sum_sq / total - mean * mean)
    return mean, var ** 0.5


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a simple EGNN on C1' coordinates.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/train"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=6)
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
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--sequences", type=Path, default=Path("data/raw/train_sequences.csv"))
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--backbone-weight", type=float, default=0.1)
    parser.add_argument("--backbone-mean", type=float, default=None)
    parser.add_argument("--backbone-std", type=float, default=None)
    parser.add_argument("--distance-loss-weight", type=float, default=0.2)
    parser.add_argument("--distance-samples", type=int, default=2048)
    parser.add_argument("--distance-min-sep", type=int, default=3)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--embeddings-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("outputs/egnn.pt"))
    parser.add_argument("--save-every", type=int, default=1, help="Save checkpoint every N epochs")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    chain_map = load_sequences_with_chains(args.sequences)
    files = list_npz_files(args.data_dir)
    if args.limit is not None:
        files = files[: args.limit]
    ckpt = None
    extra_feat_dim: Optional[int] = None
    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device)
        if "config" in ckpt:
            config = EGNNConfig(**ckpt["config"])
        else:
            if args.embeddings_dir is not None:
                for npz_path in files:
                    target_id = npz_path.stem
                    data = np.load(npz_path, allow_pickle=True)
                    sequence = str(data["sequence"].item())
                    emb = load_embeddings(args.embeddings_dir, target_id, len(sequence))
                    if emb is not None:
                        extra_feat_dim = emb.shape[1]
                        break
            config = EGNNConfig(
                hidden_dim=args.hidden_dim,
                num_layers=args.layers,
                extra_feat_dim=extra_feat_dim,
                edge_type_count=5,
                distance_head=True,
            )
        model = EGNNModel(config).to(device)
        if "state_dict" in ckpt:
            model.load_state_dict(ckpt["state_dict"])
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        print(f"resuming from {args.resume}")
    else:
        if args.embeddings_dir is not None:
            for npz_path in files:
                target_id = npz_path.stem
                data = np.load(npz_path, allow_pickle=True)
                sequence = str(data["sequence"].item())
                emb = load_embeddings(args.embeddings_dir, target_id, len(sequence))
                if emb is not None:
                    extra_feat_dim = emb.shape[1]
                    break
        config = EGNNConfig(
            hidden_dim=args.hidden_dim,
            num_layers=args.layers,
            extra_feat_dim=extra_feat_dim,
            edge_type_count=5,
            distance_head=True,
        )
        model = EGNNModel(config).to(device)
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    if args.backbone_weight > 0 and (args.backbone_mean is None or args.backbone_std is None):
        if ckpt is not None:
            if args.backbone_mean is None and ckpt.get("backbone_mean") is not None:
                args.backbone_mean = float(ckpt["backbone_mean"])
            if args.backbone_std is None and ckpt.get("backbone_std") is not None:
                args.backbone_std = float(ckpt["backbone_std"])
    if args.backbone_weight > 0 and (args.backbone_mean is None or args.backbone_std is None):
        mean, std = compute_backbone_stats(files, args.max_length)
        if args.backbone_mean is None:
            args.backbone_mean = mean
        if args.backbone_std is None:
            args.backbone_std = std
        print(f"backbone_mean={args.backbone_mean:.4f} backbone_std={args.backbone_std:.4f}")

    model.train()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    edge_cache: Dict[str, tuple[np.ndarray, np.ndarray]] = {}
    local_edge_cache: Dict[str, np.ndarray] = {}

    start_epoch = 1
    if ckpt is not None and ckpt.get("epoch") is not None:
        start_epoch = int(ckpt["epoch"]) + 1
    end_epoch = start_epoch + args.epochs - 1

    for epoch in range(start_epoch, end_epoch + 1):
        total_loss = 0.0
        seen = 0
        for npz_path in files:
            target_id, sequence, seq_idx, coords = load_target(npz_path)
            if args.max_length is not None and len(sequence) > args.max_length:
                continue

            seq_idx = seq_idx.to(device)
            coords = coords.to(device)
            chain_info = chain_map.get(target_id)
            chain_lengths = chain_info.chain_lengths if chain_info is not None else None

            local_edges = local_edge_cache.get(target_id)
            if local_edges is None:
                local_edges = build_local_edges(len(sequence), args.window, chain_lengths=chain_lengths)
                local_edge_cache[target_id] = local_edges

            if target_id in edge_cache:
                edge_index, edge_types = edge_cache[target_id]
            else:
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
                edge_cache[target_id] = (edge_index, edge_types)
            edge_index = torch.from_numpy(edge_index).to(device)
            edge_types = torch.from_numpy(edge_types).to(device)
            x_init = init_coords(len(sequence), device)
            node_features = None
            if args.embeddings_dir is not None:
                emb = load_embeddings(args.embeddings_dir, target_id, len(sequence))
                if emb is not None:
                    node_features = torch.from_numpy(emb).to(device)

            pred, h = model(
                seq_idx,
                x_init,
                edge_index,
                node_features=node_features,
                edge_types=edge_types,
                return_embeddings=True,
            )
            loss = aligned_mse(pred, coords)
            if args.distance_loss_weight > 0 and model.distance_head is not None:
                pair_index = sample_pairs(len(sequence), args.distance_samples, args.distance_min_sep)
                if pair_index.size > 0:
                    pair_index_t = torch.from_numpy(pair_index).to(device)
                    target_dists = torch.linalg.norm(
                        coords[pair_index_t[0]] - coords[pair_index_t[1]], dim=-1
                    )
                    pred_dists = model.predict_distances(h, pair_index_t)
                    dist_loss = F.mse_loss(pred_dists, target_dists)
                    loss = loss + args.distance_loss_weight * dist_loss
            if args.backbone_weight > 0 and args.backbone_mean is not None:
                diffs = pred[1:] - pred[:-1]
                dists = torch.linalg.norm(diffs, dim=-1)
                backbone_loss = (dists - args.backbone_mean).pow(2).mean()
                loss = loss + args.backbone_weight * backbone_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += float(loss.item())
            seen += 1

        avg_loss = total_loss / max(1, seen)
        print(f"epoch={epoch} loss={avg_loss:.6f} targets={seen}")

        if args.save_every > 0 and (epoch - start_epoch + 1) % args.save_every == 0:
            torch.save(
                {
                    "config": config.__dict__,
                    "state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "backbone_mean": args.backbone_mean,
                    "backbone_std": args.backbone_std,
                },
                args.out,
            )


if __name__ == "__main__":
    main()
