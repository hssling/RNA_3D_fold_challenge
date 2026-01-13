from __future__ import annotations

import torch


def kabsch_align(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if pred.shape != target.shape:
        raise ValueError("pred and target must have same shape")
    pred_centered = pred - pred.mean(dim=0, keepdim=True)
    target_centered = target - target.mean(dim=0, keepdim=True)

    cov = pred_centered.transpose(0, 1) @ target_centered
    u, _, vt = torch.linalg.svd(cov)
    r = vt.transpose(0, 1) @ u.transpose(0, 1)
    if torch.det(r) < 0:
        vt_fix = vt.clone()
        vt_fix[-1, :] *= -1
        r = vt_fix.transpose(0, 1) @ u.transpose(0, 1)
    pred_aligned = pred_centered @ r
    return pred_aligned, target_centered


def aligned_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_aligned, target_centered = kabsch_align(pred, target)
    return (pred_aligned - target_centered).pow(2).mean()
