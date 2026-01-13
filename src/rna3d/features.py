from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np


BASE_TO_IDX: Dict[str, int] = {"A": 0, "C": 1, "G": 2, "U": 3}


def sequence_to_indices(sequence: str) -> np.ndarray:
    return np.asarray([BASE_TO_IDX.get(base, 0) for base in sequence], dtype=np.int64)


def load_embeddings(emb_dir: Optional[Path], target_id: str, expected_len: int) -> Optional[np.ndarray]:
    if emb_dir is None:
        return None
    npy_path = emb_dir / f"{target_id}.npy"
    if not npy_path.exists():
        return None
    emb = np.load(npy_path)
    if emb.shape[0] != expected_len:
        raise ValueError(f"Embedding length mismatch for {target_id}: {emb.shape[0]} vs {expected_len}")
    return emb.astype(np.float32)
