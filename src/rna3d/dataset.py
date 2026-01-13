from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np


@dataclass
class RNATarget:
    target_id: str
    sequence: str
    coords: np.ndarray


def iter_npz_targets(data_dir: Path, max_length: Optional[int] = None) -> Iterator[RNATarget]:
    for npz_path in sorted(data_dir.glob("*.npz")):
        data = np.load(npz_path, allow_pickle=True)
        target_id = npz_path.stem
        sequence = str(data["sequence"].item())
        coords = data["coords"].astype(np.float32)
        if max_length is not None and len(sequence) > max_length:
            continue
        yield RNATarget(target_id=target_id, sequence=sequence, coords=coords)


def list_npz_files(data_dir: Path) -> List[Path]:
    return sorted(data_dir.glob("*.npz"))
