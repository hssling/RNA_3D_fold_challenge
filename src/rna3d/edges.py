from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Dict, List, Optional, Tuple

import numpy as np


CANONICAL_PAIRS = {
    ("A", "U"),
    ("U", "A"),
    ("C", "G"),
    ("G", "C"),
    ("G", "U"),
    ("U", "G"),
}

EDGE_TYPE_LOCAL = 0
EDGE_TYPE_LONG = 1
EDGE_TYPE_SECONDARY = 2
EDGE_TYPE_RNAFOLD = 3
EDGE_TYPE_MSA = 4
EDGE_TYPE_NAMES = {
    EDGE_TYPE_LOCAL: "local",
    EDGE_TYPE_LONG: "long",
    EDGE_TYPE_SECONDARY: "secondary",
    EDGE_TYPE_RNAFOLD: "rnafold",
    EDGE_TYPE_MSA: "msa",
}


def build_local_edges(length: int, window: int, chain_lengths: Optional[List[int]] = None) -> np.ndarray:
    if chain_lengths and sum(chain_lengths) == length:
        src = []
        dst = []
        offset = 0
        for chain_len in chain_lengths:
            end_chain = offset + chain_len
            for i in range(offset, end_chain):
                start = max(offset, i - window)
                end = min(end_chain, i + window + 1)
                for j in range(start, end):
                    if i == j:
                        continue
                    src.append(i)
                    dst.append(j)
            offset = end_chain
        return np.asarray([src, dst], dtype=np.int64)

    src = []
    dst = []
    for i in range(length):
        start = max(0, i - window)
        end = min(length, i + window + 1)
        for j in range(start, end):
            if i == j:
                continue
            src.append(i)
            dst.append(j)
    return np.asarray([src, dst], dtype=np.int64)


def build_sequence_long_edges(
    sequence: str,
    min_sep: int = 4,
    max_sep: int = 256,
    top_k: int = 3,
) -> np.ndarray:
    length = len(sequence)
    src: List[int] = []
    dst: List[int] = []
    for i in range(length):
        candidates: List[Tuple[int, int]] = []
        start = i + min_sep
        end = min(length, i + max_sep + 1)
        for j in range(start, end):
            if (sequence[i], sequence[j]) in CANONICAL_PAIRS:
                candidates.append((j - i, j))
        candidates.sort(reverse=True)
        for _, j in candidates[:top_k]:
            src.extend([i, j])
            dst.extend([j, i])
    if not src:
        return np.zeros((2, 0), dtype=np.int64)
    return np.asarray([src, dst], dtype=np.int64)


def _nussinov_pairs(sequence: str, min_loop_length: int = 3) -> List[Tuple[int, int]]:
    n = len(sequence)
    if n < 2:
        return []

    def can_pair(i: int, j: int) -> bool:
        return (sequence[i], sequence[j]) in CANONICAL_PAIRS and (j - i) > min_loop_length

    dp = [[0] * n for _ in range(n)]
    for l in range(1, n):
        for i in range(n - l):
            j = i + l
            best = dp[i + 1][j]
            if dp[i][j - 1] > best:
                best = dp[i][j - 1]
            if can_pair(i, j):
                cand = dp[i + 1][j - 1] + 1
                if cand > best:
                    best = cand
            for k in range(i + 1, j):
                cand = dp[i][k] + dp[k + 1][j]
                if cand > best:
                    best = cand
            dp[i][j] = best

    pairs: List[Tuple[int, int]] = []
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if i >= j:
            continue
        if dp[i][j] == dp[i + 1][j]:
            stack.append((i + 1, j))
            continue
        if dp[i][j] == dp[i][j - 1]:
            stack.append((i, j - 1))
            continue
        if can_pair(i, j) and dp[i][j] == dp[i + 1][j - 1] + 1:
            pairs.append((i, j))
            stack.append((i + 1, j - 1))
            continue
        for k in range(i + 1, j):
            if dp[i][j] == dp[i][k] + dp[k + 1][j]:
                stack.append((k + 1, j))
                stack.append((i, k))
                break
    return pairs


def build_secondary_structure_edges(
    sequence: str,
    chain_lengths: Optional[List[int]] = None,
    min_loop_length: int = 3,
    max_length: int = 128,
) -> np.ndarray:
    if not sequence:
        return np.zeros((2, 0), dtype=np.int64)

    src: List[int] = []
    dst: List[int] = []

    if chain_lengths and sum(chain_lengths) == len(sequence):
        offset = 0
        for chain_len in chain_lengths:
            chain_seq = sequence[offset : offset + chain_len]
            if chain_len <= max_length:
                pairs = _nussinov_pairs(chain_seq, min_loop_length=min_loop_length)
                for i, j in pairs:
                    src.extend([offset + i, offset + j])
                    dst.extend([offset + j, offset + i])
            offset += chain_len
    else:
        if len(sequence) <= max_length:
            pairs = _nussinov_pairs(sequence, min_loop_length=min_loop_length)
            for i, j in pairs:
                src.extend([i, j])
                dst.extend([j, i])

    if not src:
        return np.zeros((2, 0), dtype=np.int64)
    return np.asarray([src, dst], dtype=np.int64)


def _parse_dot_bracket(structure: str) -> List[Tuple[int, int]]:
    stack: List[int] = []
    pairs: List[Tuple[int, int]] = []
    for idx, ch in enumerate(structure.strip()):
        if ch == "(":
            stack.append(idx)
        elif ch == ")":
            if stack:
                i = stack.pop()
                pairs.append((i, idx))
    return pairs


def _rnafold_structure(sequence: str) -> Optional[str]:
    try:
        import RNA  # type: ignore
    except Exception:
        RNA = None
    if RNA is not None:
        structure, _ = RNA.fold(sequence)
        return structure

    if subprocess.run(["bash", "-lc", "command -v RNAfold"], capture_output=True).returncode != 0:
        return None
    proc = subprocess.run(
        ["RNAfold", "--noPS"],
        input=f"{sequence}\n",
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        return None
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return None
    last = lines[-1].split()
    if not last:
        return None
    return last[0]


def build_rnafold_edges(
    sequence: str,
    chain_lengths: Optional[List[int]] = None,
    min_loop_length: int = 3,
) -> np.ndarray:
    if not sequence:
        return np.zeros((2, 0), dtype=np.int64)

    src: List[int] = []
    dst: List[int] = []

    if chain_lengths and sum(chain_lengths) == len(sequence):
        offset = 0
        for chain_len in chain_lengths:
            chain_seq = sequence[offset : offset + chain_len]
            structure = _rnafold_structure(chain_seq)
            if structure is None:
                offset += chain_len
                continue
            pairs = _parse_dot_bracket(structure)
            for i, j in pairs:
                if (j - i) <= min_loop_length:
                    continue
                src.extend([offset + i, offset + j])
                dst.extend([offset + j, offset + i])
            offset += chain_len
    else:
        structure = _rnafold_structure(sequence)
        if structure is None:
            return np.zeros((2, 0), dtype=np.int64)
        pairs = _parse_dot_bracket(structure)
        for i, j in pairs:
            if (j - i) <= min_loop_length:
                continue
            src.extend([i, j])
            dst.extend([j, i])

    if not src:
        return np.zeros((2, 0), dtype=np.int64)
    return np.asarray([src, dst], dtype=np.int64)


def merge_edges(local_edges: np.ndarray, extra_edges: Optional[np.ndarray]) -> np.ndarray:
    if extra_edges is None or extra_edges.size == 0:
        return local_edges
    edges = np.concatenate([local_edges, extra_edges], axis=1)
    # remove duplicates
    pairs = set()
    unique_src = []
    unique_dst = []
    for s, d in zip(edges[0].tolist(), edges[1].tolist()):
        if (s, d) in pairs:
            continue
        pairs.add((s, d))
        unique_src.append(s)
        unique_dst.append(d)
    return np.asarray([unique_src, unique_dst], dtype=np.int64)


def load_edges(edges_dir: Optional[Path], target_id: str) -> Optional[np.ndarray]:
    if edges_dir is None:
        return None
    path = edges_dir / f"{target_id}.npz"
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=True)
    edges = data.get("edges")
    if edges is None:
        return None
    return edges.astype(np.int64)


def read_fasta(path: Path, max_seqs: Optional[int] = None) -> List[str]:
    seqs: List[str] = []
    current = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    seqs.append("".join(current))
                    current = []
                    if max_seqs is not None and len(seqs) >= max_seqs:
                        break
                continue
            current.append(line.upper().replace("T", "U"))
        if current and (max_seqs is None or len(seqs) < max_seqs):
            seqs.append("".join(current))
    return seqs


def read_fasta_with_gaps(path: Path, max_seqs: Optional[int] = None) -> List[str]:
    seqs: List[str] = []
    current = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    seqs.append("".join(current))
                    current = []
                    if max_seqs is not None and len(seqs) >= max_seqs:
                        break
                continue
            current.append(line.upper().replace("T", "U"))
        if current and (max_seqs is None or len(seqs) < max_seqs):
            seqs.append("".join(current))
    return seqs


def build_msa_long_edges(
    msa_seqs: List[str],
    min_sep: int = 4,
    max_sep: int = 256,
    top_k: int = 3,
    min_valid_frac: float = 0.1,
    min_score: float = 0.1,
) -> np.ndarray:
    if not msa_seqs:
        return np.zeros((2, 0), dtype=np.int64)
    length = len(msa_seqs[0])
    for seq in msa_seqs:
        if len(seq) != length:
            return np.zeros((2, 0), dtype=np.int64)

    base_map = {"A": 0, "C": 1, "G": 2, "U": 3}
    arr = np.full((len(msa_seqs), length), -1, dtype=np.int8)
    for i, seq in enumerate(msa_seqs):
        for j, ch in enumerate(seq):
            arr[i, j] = base_map.get(ch, -1)

    comp_pairs = {(0, 3), (3, 0), (1, 2), (2, 1), (2, 3), (3, 2)}
    comp_mask = np.zeros(16, dtype=np.int8)
    for a, b in comp_pairs:
        comp_mask[a * 4 + b] = 1

    src: List[int] = []
    dst: List[int] = []
    min_valid = max(3, int(len(msa_seqs) * min_valid_frac))
    for i in range(length):
        col_i = arr[:, i]
        candidates: List[Tuple[float, int]] = []
        start = i + min_sep
        end = min(length, i + max_sep + 1)
        for j in range(start, end):
            col_j = arr[:, j]
            valid = (col_i >= 0) & (col_j >= 0)
            if valid.sum() < min_valid:
                continue
            pair_codes = col_i[valid] * 4 + col_j[valid]
            score = comp_mask[pair_codes].mean()
            if score >= min_score:
                candidates.append((score, j))
        candidates.sort(reverse=True)
        for _, j in candidates[:top_k]:
            src.extend([i, j])
            dst.extend([j, i])

    if not src:
        return np.zeros((2, 0), dtype=np.int64)
    return np.asarray([src, dst], dtype=np.int64)


def build_msa_long_edges_aligned(
    msa_seqs: List[str],
    ref_sequence: str,
    expected_length: Optional[int] = None,
    min_sep: int = 4,
    max_sep: int = 256,
    top_k: int = 3,
    min_valid_frac: float = 0.1,
    min_score: float = 0.1,
) -> np.ndarray:
    if not msa_seqs:
        return np.zeros((2, 0), dtype=np.int64)
    aln_len = len(msa_seqs[0])
    for seq in msa_seqs:
        if len(seq) != aln_len:
            return np.zeros((2, 0), dtype=np.int64)
    if len(ref_sequence) != aln_len:
        return np.zeros((2, 0), dtype=np.int64)

    gap_chars = {"-", "."}
    pos_map = [-1] * aln_len
    resid = 0
    for idx, ch in enumerate(ref_sequence):
        if ch not in gap_chars:
            pos_map[idx] = resid
            resid += 1
    if expected_length is not None and resid != expected_length:
        return np.zeros((2, 0), dtype=np.int64)

    base_map = {"A": 0, "C": 1, "G": 2, "U": 3}
    arr = np.full((len(msa_seqs), aln_len), -1, dtype=np.int8)
    for i, seq in enumerate(msa_seqs):
        for j, ch in enumerate(seq):
            arr[i, j] = base_map.get(ch, -1)

    comp_pairs = {(0, 3), (3, 0), (1, 2), (2, 1), (2, 3), (3, 2)}
    comp_mask = np.zeros(16, dtype=np.int8)
    for a, b in comp_pairs:
        comp_mask[a * 4 + b] = 1

    src: List[int] = []
    dst: List[int] = []
    min_valid = max(3, int(len(msa_seqs) * min_valid_frac))
    for i in range(aln_len):
        ri = pos_map[i]
        if ri < 0:
            continue
        col_i = arr[:, i]
        candidates: List[Tuple[float, int]] = []
        start = i + 1
        for j in range(start, aln_len):
            rj = pos_map[j]
            if rj < 0:
                continue
            sep = rj - ri
            if sep < min_sep or sep > max_sep:
                continue
            col_j = arr[:, j]
            valid = (col_i >= 0) & (col_j >= 0)
            if valid.sum() < min_valid:
                continue
            pair_codes = col_i[valid] * 4 + col_j[valid]
            score = comp_mask[pair_codes].mean()
            if score >= min_score:
                candidates.append((score, rj))
        candidates.sort(reverse=True)
        for _, rj in candidates[:top_k]:
            src.extend([ri, rj])
            dst.extend([rj, ri])

    if not src:
        return np.zeros((2, 0), dtype=np.int64)
    return np.asarray([src, dst], dtype=np.int64)


def load_msa_edges(
    msa_dir: Optional[Path],
    target_id: str,
    sequence: str,
    min_sep: int = 4,
    max_sep: int = 256,
    top_k: int = 3,
    min_valid_frac: float = 0.1,
    min_score: float = 0.1,
    max_seqs: Optional[int] = None,
) -> Optional[np.ndarray]:
    if msa_dir is None:
        return None
    candidate = msa_dir / f"{target_id}.MSA.fasta"
    if not candidate.exists():
        candidate = msa_dir / f"{target_id.upper()}.MSA.fasta"
    if not candidate.exists():
        return None
    msa_seqs = read_fasta_with_gaps(candidate, max_seqs=max_seqs)
    if not msa_seqs:
        return None
    ref_seq = msa_seqs[0]
    edges = build_msa_long_edges_aligned(
        msa_seqs,
        ref_sequence=ref_seq,
        expected_length=len(sequence),
        min_sep=min_sep,
        max_sep=max_sep,
        top_k=top_k,
        min_valid_frac=min_valid_frac,
        min_score=min_score,
    )
    if edges.size == 0:
        return None
    return edges


def combine_edge_sets(edge_sets: List[Tuple[np.ndarray, int]]) -> Tuple[np.ndarray, np.ndarray]:
    pairs: Dict[Tuple[int, int], int] = {}
    for edges, edge_type in edge_sets:
        if edges is None or edges.size == 0:
            continue
        for s, d in zip(edges[0].tolist(), edges[1].tolist()):
            key = (s, d)
            if key in pairs:
                continue
            pairs[key] = edge_type
    if not pairs:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    src = []
    dst = []
    types = []
    for (s, d), t in pairs.items():
        src.append(s)
        dst.append(d)
        types.append(t)
    return np.asarray([src, dst], dtype=np.int64), np.asarray(types, dtype=np.int64)
