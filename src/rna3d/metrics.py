from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd


def parse_tmscore_output(output: str) -> float:
    matches = re.findall(r"TM-score=\s+([\d.]+)", output)
    if not matches:
        raise ValueError("TM-score not found in USalign output")
    if len(matches) == 1:
        return float(matches[0])
    return float(matches[1])


def run_usalign(usalign_path: Path, predicted_pdb: Path, native_pdb: Path, timeout_s: int = 30) -> Optional[float]:
    cmd = [str(usalign_path), str(predicted_pdb), str(native_pdb), "-atom", " C1'"]
    try:
        completed = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return None
    if completed.returncode != 0:
        return None
    try:
        return parse_tmscore_output(completed.stdout)
    except ValueError:
        return None

def _write_target_line(
    atom_name: str,
    atom_serial: int,
    residue_name: str,
    residue_num: int,
    x_coord: float,
    y_coord: float,
    z_coord: float,
    occupancy: float = 1.0,
    b_factor: float = 0.0,
    atom_type: str = "C",
) -> str:
    return (
        f"ATOM  {atom_serial:>5d}  {atom_name:<5s} {residue_name:<3s} {residue_num:>3d}    "
        f"{x_coord:>8.3f}{y_coord:>8.3f}{z_coord:>8.3f}{occupancy:>6.2f}{b_factor:>6.2f}           {atom_type}\n"
    )


def write_pdb(df: pd.DataFrame, xyz_id: int, target_path: Path) -> int:
    resolved_cnt = 0
    with target_path.open("w") as handle:
        for _, row in df.iterrows():
            x_coord = row[f"x_{xyz_id}"]
            y_coord = row[f"y_{xyz_id}"]
            z_coord = row[f"z_{xyz_id}"]

            if x_coord > -1e17 and y_coord > -1e17 and z_coord > -1e17:
                resolved_cnt += 1
                handle.write(
                    _write_target_line(
                        atom_name="C1'",
                        atom_serial=int(row["resid"]),
                        residue_name=row["resname"],
                        residue_num=int(row["resid"]),
                        x_coord=float(x_coord),
                        y_coord=float(y_coord),
                        z_coord=float(z_coord),
                    )
                )
    return resolved_cnt


def score_submission(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    usalign_path: Path,
    row_id_column: str = "ID",
    max_targets: Optional[int] = None,
    max_pred_models: int = 5,
    max_native_models: int = 40,
    timeout_s: int = 30,
) -> float:
    if row_id_column not in solution.columns:
        raise ValueError(f"Missing {row_id_column} column in solution")
    if row_id_column not in submission.columns:
        raise ValueError(f"Missing {row_id_column} column in submission")

    solution = solution.copy()
    submission = submission.copy()
    solution["target_id"] = solution[row_id_column].apply(lambda x: x.split("_")[0])
    submission["target_id"] = submission[row_id_column].apply(lambda x: x.split("_")[0])

    results = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        native_pdb = tmpdir_path / "native.pdb"
        predicted_pdb = tmpdir_path / "predicted.pdb"

        for idx, (target_id, group_native) in enumerate(solution.groupby("target_id"), start=1):
            if max_targets is not None and idx > max_targets:
                break
            group_predicted = submission[submission["target_id"] == target_id]
            if group_predicted.empty:
                continue

            target_scores = []
            for pred_idx in range(1, max_pred_models + 1):
                pred_scores = []
                _ = write_pdb(group_predicted, pred_idx, predicted_pdb)

                for native_idx in range(1, max_native_models + 1):
                    resolved_cnt = write_pdb(group_native, native_idx, native_pdb)
                    if resolved_cnt <= 0:
                        continue

                    score = run_usalign(usalign_path, predicted_pdb, native_pdb, timeout_s=timeout_s)
                    if score is not None:
                        pred_scores.append(score)

                if pred_scores:
                    target_scores.append(max(pred_scores))

            if target_scores:
                results.append(max(target_scores))

    if not results:
        raise ValueError("No valid targets scored")
    return float(sum(results) / len(results))
