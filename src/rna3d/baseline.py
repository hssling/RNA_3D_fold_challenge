from __future__ import annotations

import math
from typing import List, Tuple


def helix_coords(
    length: int,
    radius: float = 10.0,
    rise: float = 2.8,
    residues_per_turn: float = 11.0,
    phase: float = 0.0,
) -> List[Tuple[float, float, float]]:
    coords = []
    twist = 2.0 * math.pi / residues_per_turn
    for i in range(length):
        angle = phase + i * twist
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        z = rise * i
        coords.append((x, y, z))
    return coords


def generate_models(sequence: str, num_models: int = 5) -> List[List[Tuple[float, float, float]]]:
    models = []
    for idx in range(num_models):
        phase = 0.4 * idx
        models.append(helix_coords(len(sequence), phase=phase))
    return models
