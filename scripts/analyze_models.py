#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rna3d.data import infer_chain_lengths, iter_sequences
from rna3d.metrics import run_usalign, write_pdb


def parse_submission_name(path: Path) -> Dict[str, int]:
    name = path.stem.lower()
    tokens = name.split("_")
    flags = {
        "uses_chain": int("chain" in tokens),
        "uses_dist": int("dist" in tokens),
        "uses_long": int("long" in tokens),
        "uses_msa": int("msa" in tokens),
        "uses_rnafm": int("rnafm" in tokens),
        "uses_rnafold": int("rnafold" in tokens),
        "uses_sec": int("sec" in tokens),
        "uses_tight": int("tight" in tokens),
    }
    return flags


def compute_target_features(sequences_path: Path) -> pd.DataFrame:
    rows = []
    for record in iter_sequences(sequences_path):
        seq = record.sequence
        length = len(seq)
        counts = {base: seq.count(base) for base in "ACGU"}
        gc = counts["G"] + counts["C"]
        au = counts["A"] + counts["U"]
        chain_lengths = infer_chain_lengths(record.sequence, record.all_sequences) or [length]
        chain_count = len(chain_lengths)
        max_chain = max(chain_lengths)
        mean_chain = float(np.mean(chain_lengths))
        ligand_ids = [s for s in record.ligand_ids.split(";") if s] if record.ligand_ids else []
        rows.append(
            {
                "target_id": record.target_id,
                "length": length,
                "gc_frac": gc / max(1, length),
                "au_frac": au / max(1, length),
                "a_frac": counts["A"] / max(1, length),
                "c_frac": counts["C"] / max(1, length),
                "g_frac": counts["G"] / max(1, length),
                "u_frac": counts["U"] / max(1, length),
                "unique_bases": len([b for b in counts if counts[b] > 0]),
                "chain_count": chain_count,
                "max_chain_length": max_chain,
                "mean_chain_length": mean_chain,
                "ligand_count": len(ligand_ids),
            }
        )
    return pd.DataFrame(rows).set_index("target_id")


def score_submission_per_target(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    usalign_path: Path,
    max_targets: Optional[int],
    max_pred_models: int,
    max_native_models: int,
    timeout_s: int,
) -> Dict[str, float]:
    solution = solution.copy()
    submission = submission.copy()
    solution["target_id"] = solution["ID"].str.split("_").str[0]
    submission["target_id"] = submission["ID"].str.split("_").str[0]

    results: Dict[str, float] = {}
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

            target_scores: List[float] = []
            for pred_idx in range(1, max_pred_models + 1):
                pred_scores: List[float] = []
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
                results[target_id] = max(target_scores)

    return results


def standardize_features(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    features = df.values.astype(np.float64)
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std[std == 0] = 1.0
    return (features - mean) / std, mean, std, list(df.columns)


def pca_components(x: np.ndarray, n_components: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    components = vt[:n_components]
    explained = (s ** 2) / max(1, x.shape[0] - 1)
    explained_ratio = explained / explained.sum()
    return components, explained_ratio[:n_components]


def knn_predict(x: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    n = x.shape[0]
    preds = np.zeros(n, dtype=np.float64)
    for i in range(n):
        dists = np.linalg.norm(x - x[i], axis=1)
        order = np.argsort(dists)
        neighbors = order[1 : k + 1]
        preds[i] = y[neighbors].mean()
    return preds


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze validation submissions with PCA and KNN.")
    parser.add_argument("--solution", type=Path, default=Path("data/raw/validation_labels.csv"))
    parser.add_argument("--sequences", type=Path, default=Path("data/raw/validation_sequences.csv"))
    parser.add_argument("--submissions", type=str, default="submission_egnn_val*.csv")
    parser.add_argument("--usalign", type=Path, default=Path("data/usalign/USalign"))
    parser.add_argument("--max-targets", type=int, default=None)
    parser.add_argument("--max-native", type=int, default=40)
    parser.add_argument("--max-pred", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/model_analysis"))
    args = parser.parse_args()

    submissions = sorted(Path(".").glob(args.submissions))
    if not submissions:
        raise SystemExit(f"No submissions found for pattern: {args.submissions}")

    solution = pd.read_csv(args.solution)
    target_features = compute_target_features(args.sequences)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_rows = []
    target_scores_by_model: Dict[str, Dict[str, float]] = {}

    for submission_path in submissions:
        submission = pd.read_csv(submission_path)
        scores = score_submission_per_target(
            solution,
            submission,
            args.usalign,
            max_targets=args.max_targets,
            max_pred_models=args.max_pred,
            max_native_models=args.max_native,
            timeout_s=args.timeout,
        )
        if not scores:
            continue
        target_scores_by_model[submission_path.stem] = scores
        mean_score = float(np.mean(list(scores.values())))
        row = {"model": submission_path.stem, "mean_score": mean_score}
        row.update(parse_submission_name(submission_path))
        model_rows.append(row)

    if not model_rows:
        raise SystemExit("No scored submissions produced results.")

    model_df = pd.DataFrame(model_rows).set_index("model").sort_values("mean_score", ascending=False)
    model_df.to_csv(args.out_dir / "model_scores.csv")

    common_targets = set(target_features.index)
    for scores in target_scores_by_model.values():
        common_targets &= set(scores.keys())
    if not common_targets:
        raise SystemExit("No common targets across submissions.")
    common_targets = sorted(common_targets)

    best_model = model_df.index[0]
    best_scores = np.array([target_scores_by_model[best_model][t] for t in common_targets], dtype=np.float64)
    feature_matrix = target_features.loc[common_targets]
    x_std, _, _, feature_names = standardize_features(feature_matrix)

    components, explained_ratio = pca_components(x_std, n_components=3)
    loadings = []
    for idx, comp in enumerate(components, start=1):
        for name, value in sorted(zip(feature_names, comp), key=lambda x: abs(x[1]), reverse=True):
            loadings.append({"component": f"PC{idx}", "feature": name, "loading": value})
    pd.DataFrame(loadings).to_csv(args.out_dir / "pca_loadings.csv", index=False)

    corr_rows = []
    for name in feature_names:
        vals = feature_matrix[name].to_numpy(dtype=np.float64)
        if vals.std() == 0:
            corr = 0.0
        else:
            corr = float(np.corrcoef(vals, best_scores)[0, 1])
        corr_rows.append({"feature": name, "pearson_corr": corr})
    pd.DataFrame(corr_rows).sort_values("pearson_corr", ascending=False).to_csv(
        args.out_dir / "feature_correlations.csv", index=False
    )

    knn_preds = knn_predict(x_std, best_scores, k=args.knn_k)
    knn_r2 = r2_score(best_scores, knn_preds)
    knn_rmse = float(np.sqrt(np.mean((best_scores - knn_preds) ** 2)))

    model_feature_cols = [c for c in model_df.columns if c.startswith("uses_")]
    x_model = model_df[model_feature_cols].to_numpy(dtype=np.float64)
    y_model = model_df["mean_score"].to_numpy(dtype=np.float64)
    x_model = np.column_stack([np.ones(x_model.shape[0]), x_model])
    coef, _, _, _ = np.linalg.lstsq(x_model, y_model, rcond=None)
    model_coef_rows = [{"feature": "intercept", "coef": coef[0]}]
    for name, value in zip(model_feature_cols, coef[1:]):
        model_coef_rows.append({"feature": name, "coef": value})
    pd.DataFrame(model_coef_rows).sort_values("coef", ascending=False).to_csv(
        args.out_dir / "model_feature_regression.csv", index=False
    )

    summary = {
        "best_model": best_model,
        "best_model_mean_score": float(model_df.loc[best_model, "mean_score"]),
        "pca_explained_ratio_pc1": float(explained_ratio[0]),
        "pca_explained_ratio_pc2": float(explained_ratio[1]),
        "knn_k": args.knn_k,
        "knn_r2": float(knn_r2),
        "knn_rmse": float(knn_rmse),
    }
    pd.Series(summary).to_csv(args.out_dir / "summary.csv", header=False)

    print("Model mean scores:")
    print(model_df[["mean_score"]].to_string())
    print()
    print(f"Best model: {best_model} mean_score={summary['best_model_mean_score']:.6f}")
    print(f"PCA explained variance ratio PC1={summary['pca_explained_ratio_pc1']:.3f} PC2={summary['pca_explained_ratio_pc2']:.3f}")
    print(f"KNN (k={args.knn_k}) R2={summary['knn_r2']:.3f} RMSE={summary['knn_rmse']:.4f}")
    print(f"Outputs written to: {args.out_dir}")


if __name__ == "__main__":
    main()
