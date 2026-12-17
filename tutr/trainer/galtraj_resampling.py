"""GALTraj-style epoch-wise tail mining + resampling for TUTR.

This implements the *resampling baseline* behavior described in the GALTraj paper:
 - Identify tail samples using a pretrained/current prediction model
 - Increase sampling frequency of identified tail samples for the next epoch

In this codebase, we:
 - Mine tail samples after each epoch using per-sample minADE@K (default K=6)
 - Maintain per-sample sampling weights and update them epoch-wise
 - Use torch.utils.data.WeightedRandomSampler to bias the next epoch's DataLoader

NOTE: This file focuses ONLY on resampling (no generative augmentation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class ResampleConfig:
    tail_ratio: float = 0.01
    mine_num_k: int = 6
    weight_decay: float = 0.90
    tail_boost: float = 1.0
    min_weight: float = 0.10
    max_weight: float = 10.0
    normalize_mean_to_one: bool = True
    # ★2026-09-23 — 부스트 방식. "add"(기본) = GALTraj 원식 w += boost.
    #   "ema" = w ← (1-m)·w + m·boost_target (tail) / (1-m)·w + m·1 (비tail).
    #   왜 — 실측(LIS, 40ep): 가산 부스트는 tail 집합이 매 epoch 1/3 교체되는데(겹침 0.67)
    #   감쇠 0.9 가 그 속도를 못 따라가 누적 tail 이 5.4% 로 불어나고 ESS 가 8,957→3,251 로
    #   포화 없이 계속 떨어진다. EMA 는 가중치가 목표값으로 **수렴**해 누적 증가를 막는다.
    boost_mode: str = "add"
    ema_m: float = 0.3          # EMA 혼합비 (boost_mode="ema" 일 때만)
    ema_target: float = 3.0     # tail 표본이 수렴할 목표 가중치


class TailResampler:
    """Keeps and updates per-sample weights."""

    def __init__(self, num_samples: int, cfg: ResampleConfig):
        assert num_samples > 0
        assert 0.0 < cfg.tail_ratio < 1.0
        assert cfg.mine_num_k >= 1
        assert 0.0 < cfg.weight_decay <= 1.0
        assert cfg.tail_boost > 0
        assert 0.0 < cfg.min_weight <= cfg.max_weight

        self.num_samples = int(num_samples)
        self.cfg = cfg
        self.weights = torch.ones(self.num_samples, dtype=torch.double)

    def update_from_errors(self, errors: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Update weights given a per-sample error tensor.

        Args:
            errors: shape [N] (CPU or GPU). Larger => harder.

        Returns:
            tail_indices: indices of top tail_ratio hardest samples
            tail_threshold: the min error among selected tail samples (for logging)
        """
        if errors.numel() != self.num_samples:
            raise ValueError(f"errors length {errors.numel()} != num_samples {self.num_samples}")

        errors_cpu = errors.detach().float().cpu()
        k = max(1, int(np.ceil(self.cfg.tail_ratio * self.num_samples)))
        topk = torch.topk(errors_cpu, k=k, largest=True)
        tail_indices = topk.indices
        tail_threshold = float(topk.values.min().item())

        if str(getattr(self.cfg, "boost_mode", "add")) == "ema":
            # EMA: 모든 표본을 목표값으로 끌어당긴다(tail → ema_target, 비tail → 1.0).
            #   가산과 달리 반복 부스트가 누적되지 않아 가중치가 유계로 수렴한다.
            m = float(self.cfg.ema_m)
            tgt = torch.ones_like(self.weights)
            tgt[tail_indices] = float(self.cfg.ema_target)
            self.weights = ((1.0 - m) * self.weights + m * tgt).clamp(
                min=float(self.cfg.min_weight), max=float(self.cfg.max_weight)
            )
        else:
            # Decay all weights (memory fade)
            self.weights = (self.weights * float(self.cfg.weight_decay)).clamp(
                min=float(self.cfg.min_weight), max=float(self.cfg.max_weight)
            )

            # Boost tail samples
            self.weights[tail_indices] = (self.weights[tail_indices] + float(self.cfg.tail_boost)).clamp(
                min=float(self.cfg.min_weight), max=float(self.cfg.max_weight)
            )

        if self.cfg.normalize_mean_to_one:
            mean = self.weights.mean().item()
            if mean > 0:
                self.weights = (self.weights / mean).clamp(
                    min=float(self.cfg.min_weight), max=float(self.cfg.max_weight)
                )

        return tail_indices, tail_threshold


@torch.no_grad()
def mine_minade_per_sample(
    model,
    dataloader,
    motion_modes: torch.Tensor,
    obs_len: int,
    pred_len: int,
    num_k: int = 6,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Compute per-sample minADE@K over a dataloader that returns indices.

    The dataloader must yield either:
        (ped, neis, mask, indices)
    or
        (ped, neis, mask)  -> in which case this will error.
    """
    model.eval()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Ensure motion modes are on the same device as the model inputs
    motion_modes = motion_modes.to(device)

    # Determine dataset size
    ds = getattr(dataloader, "dataset", None)
    if ds is None:
        raise ValueError("dataloader must have a dataset")
    n_total = len(ds)

    errors = torch.zeros(n_total, dtype=torch.float32)
    seen = torch.zeros(n_total, dtype=torch.bool)

    for batch in dataloader:
        if len(batch) != 4:
            raise ValueError(
                "mine_minade_per_sample requires batches of (ped, neis, mask, indices). "
                "Enable return_index=True in the dataset."
            )

        ped, neis, mask, indices = batch
        ped = ped.to(device)
        neis = neis.to(device)
        mask = mask.to(device)
        indices = indices.long().cpu()

        ped_obs = ped[:, :obs_len]
        gt = ped[:, obs_len: obs_len + pred_len]
        neis_obs = neis[:, :, :obs_len]

        pred_trajs, scores = model(ped_obs, neis_obs, motion_modes, mask, None, test=True, num_k=num_k)
        pred_trajs = pred_trajs.reshape(pred_trajs.shape[0], num_k, pred_len, 2)

        # minADE@K
        gt_ = gt.unsqueeze(1)  # [B,1,T,2]
        norm_ = torch.norm(pred_trajs - gt_, dim=-1)  # [B,K,T]
        ade_ = torch.mean(norm_, dim=-1)  # [B,K]
        min_ade, _ = torch.min(ade_, dim=-1)  # [B]
        min_ade = min_ade.detach().float().cpu()

        errors[indices] = min_ade
        seen[indices] = True

    # Safety check: if some samples were missed due to loader settings
    if not bool(seen.all().item()):
        missing = (~seen).nonzero(as_tuple=False).flatten().tolist()
        raise RuntimeError(
            f"mine_minade_per_sample did not see all samples. Missing {len(missing)} indices. "
            "Make sure the mining dataloader iterates the full dataset with shuffle=False and no sampler."
        )

    return errors
