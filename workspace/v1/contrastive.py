"""Stage 1 contrastive fusion learning: weight schemes, Scheme C tail batching, and Eq.(4) loss (Step 8)."""
from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from .config import (
    VALID_LOSS_REDUCTIONS,
    VALID_TAIL_STRATEGIES,
    ExperimentConfig,
    derive_subseed,
)
from .models.backbones import (
    FusionAugmentationModule,
    PretrainContrastiveModel,
    assert_finite_tensor,
    assert_unit_l2_norm,
)


class FusionWeightSampler:
    """Dedicated RNG fusion weight generator supporting uniform, fixed, jitter, and uniform_per_sample (D02)."""

    def __init__(
        self,
        scheme: str = "uniform",
        num_positive: int = 9,
        weight_range: Tuple[float, float] = (0.1, 0.9),
        jitter_radius: float = 0.1,
        weight_seed: int = 0,
    ) -> None:
        if scheme not in ("uniform", "fixed", "jitter", "uniform_per_sample"):
            raise ValueError(f"Unsupported Cosmo weight scheme: {scheme!r}")
        if num_positive < 2:
            raise ValueError(f"C04: num_positive must be >= 2, got {num_positive}")
        low, high = float(weight_range[0]), float(weight_range[1])
        if not (0.0 <= low <= high <= 1.0):
            raise ValueError(f"C04: Invalid weight_range {(low, high)}")
        if jitter_radius < 0.0:
            raise ValueError(f"jitter_radius must be >= 0, got {jitter_radius}")

        self.scheme = scheme
        self.num_positive = int(num_positive)
        self.low = low
        self.high = high
        self.jitter_radius = float(jitter_radius)
        self.weight_seed = int(weight_seed)

        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(self.weight_seed)
        self._grid = torch.linspace(self.low, self.high, steps=self.num_positive, dtype=torch.float32)

    def sample(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """
        Generate IMU fusion weights alpha_imu:
          - shape (P,) for batch-shared ('uniform', 'fixed', 'jitter')
          - shape (B, P) for per-sample ('uniform_per_sample')
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        if self.scheme == "fixed":
            w = self._grid.clone()
        elif self.scheme == "uniform":
            u = torch.rand((self.num_positive,), generator=self.generator, dtype=torch.float32)
            w = self.low + (self.high - self.low) * u
        elif self.scheme == "jitter":
            # PLAN §3.1: sample uniformly in [max(low, g - r), min(high, g + r)] without hard-clamping endpoints
            left = torch.clamp(self._grid - self.jitter_radius, min=self.low, max=self.high)
            right = torch.clamp(self._grid + self.jitter_radius, min=self.low, max=self.high)
            u = torch.rand((self.num_positive,), generator=self.generator, dtype=torch.float32)
            w = left + (right - left) * u
        elif self.scheme == "uniform_per_sample":
            u = torch.rand(
                (batch_size, self.num_positive), generator=self.generator, dtype=torch.float32
            )
            w = self.low + (self.high - self.low) * u
        else:
            raise RuntimeError(f"Unreachable scheme {self.scheme!r}")

        if device is not None:
            w = w.to(device=device, dtype=dtype)
        else:
            w = w.to(dtype=dtype)
        return w


def build_cmc_two_views(r_imu: torch.Tensor, r_skel: torch.Tensor, num_positive: int = 2) -> torch.Tensor:
    """Strict 2-view constructor for CMC baseline without Cosmo fusion augmentation (C05, T12)."""
    if num_positive != 2:
        raise ValueError(f"C05: CMC strictly requires num_positive == 2, got {num_positive}.")
    assert_finite_tensor(r_imu, (None, 128), "cmc_r_imu")
    bsz = r_imu.size(0)
    assert_finite_tensor(r_skel, (bsz, 128), "cmc_r_skel")
    r1 = F.normalize(r_imu, p=2, dim=1)
    r2 = F.normalize(r_skel, p=2, dim=1)
    views = torch.stack([r1, r2], dim=1)  # (B, 2, 128)
    assert_unit_l2_norm(views, dim=-1, name="cmc_views")
    return views


class TailSafeBatchSampler(Sampler[List[int]]):
    """
    Epoch-seeded batch sampler implementing R02 Scheme C ('redistribute') and V2-Tail ('drop_last').

    When training=True and tail_strategy='redistribute':
      If N % batch_size == 1 (e.g. 513 % 64 == 1 -> last batch size 1; 81 % 16 == 1 -> last batch size 1),
      merges the last two batches (size batch_size + 1) and splits them into (ceil((B+1)/2), floor((B+1)/2)),
      e.g. 64x7 + 33 + 32 = 513 (9 steps), 16x4 + 9 + 8 = 81 (6 steps), preserving 100% sample coverage
      and step count while guaranteeing every training batch has size >= 2.
    """

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        training: bool = True,
        tail_strategy: str = "redistribute",
        shuffle_seed: int = 0,
    ) -> None:
        if dataset_size <= 0:
            raise ValueError(f"dataset_size must be > 0, got {dataset_size}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if tail_strategy not in VALID_TAIL_STRATEGIES:
            raise ValueError(f"Invalid tail_strategy {tail_strategy!r}")
        if training and dataset_size < 2:
            raise ValueError(
                f"R02: Training dataset requires >= 2 samples for BatchNorm1d, got {dataset_size}."
            )
        if training and tail_strategy == "drop_last" and dataset_size < batch_size:
            raise ValueError(
                f"drop_last=True with dataset_size={dataset_size} < batch_size={batch_size} yields 0 batches."
            )

        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)
        self.training = bool(training)
        self.tail_strategy = tail_strategy
        self.shuffle_seed = int(shuffle_seed)
        self._current_epoch = 1

    def set_epoch(self, epoch: int) -> None:
        if epoch < 1:
            raise ValueError(f"Epoch must be 1-based (>= 1), got {epoch}")
        self._current_epoch = int(epoch)

    def _build_batches(self) -> List[List[int]]:
        if self.training:
            gen = torch.Generator(device="cpu")
            ep_seed = derive_subseed(self.shuffle_seed, "dataloader_epoch", self._current_epoch)
            gen.manual_seed(ep_seed)
            indices = torch.randperm(self.dataset_size, generator=gen).tolist()
        else:
            indices = list(range(self.dataset_size))

        chunks: List[List[int]] = [
            indices[i : i + self.batch_size] for i in range(0, self.dataset_size, self.batch_size)
        ]
        if not self.training:
            return chunks

        if self.tail_strategy == "drop_last":
            if chunks and len(chunks[-1]) < self.batch_size:
                chunks = chunks[:-1]
            return chunks

        # tail_strategy == 'redistribute' (Scheme C)
        if len(chunks) >= 2 and len(chunks[-1]) == 1:
            merged = chunks[-2] + chunks[-1]
            first_half = len(merged) - (len(merged) // 2)  # ceil((B+1)/2), e.g. 33 or 9
            chunks[-2] = merged[:first_half]
            chunks[-1] = merged[first_half:]
        return chunks

    def __iter__(self) -> Iterator[List[int]]:
        for batch in self._build_batches():
            yield batch

    def __len__(self) -> int:
        if not self.training:
            return (self.dataset_size + self.batch_size - 1) // self.batch_size
        if self.tail_strategy == "drop_last":
            return self.dataset_size // self.batch_size
        # redistribute keeps exact step count ceil(N / B)
        return (self.dataset_size + self.batch_size - 1) // self.batch_size


def build_paired_dataloader(
    dataset: Dataset,
    batch_size: int,
    training: bool,
    tail_strategy: str = "redistribute",
    shuffle_seed: int = 0,
    num_workers: int = 0,
) -> Tuple[DataLoader, TailSafeBatchSampler]:
    sampler = TailSafeBatchSampler(
        dataset_size=len(dataset),
        batch_size=batch_size,
        training=training,
        tail_strategy=tail_strategy,
        shuffle_seed=shuffle_seed,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=False,
    )
    return loader, sampler


class ContrastiveFusionLoss(nn.Module):
    """
    Paper Eq.(4) contrastive loss for Cosmo (P=9 views) and CMC (P=2 views) (D06, B01, R07, R08).

    L_conf = sum_{s in S} (-1 / |P(s)|) sum_{p in P(s)} log [ exp(v_s . v_p / tau) / sum_{a in S \\ {s}} exp(v_s . v_a / tau) ]

    - Temperature fixed to tau = 0.07 in V1.
    - Denominator includes all (P*N - 1) views in S \\ {s} (both positive and negative views, excluding self s).
    - V1 outer reduction over all P*N anchors is 'sum'; V2-Loss outer reduction is 'mean'.
    """

    def __init__(self, temperature: float = 0.07, reduction: str = "sum") -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if reduction not in VALID_LOSS_REDUCTIONS:
            raise ValueError(f"Invalid reduction {reduction!r}; expected {VALID_LOSS_REDUCTIONS}")
        self.temperature = float(temperature)
        self.reduction = reduction

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (N, P, D) unit L2-normalized view embeddings with N >= 2, P >= 2, D == 128.
        """
        if features.ndim != 3:
            raise ValueError(f"Expected 3D features (N, P, D), got shape {tuple(features.shape)}")
        batch_size, n_views, feat_dim = features.shape
        if batch_size < 2:
            raise ValueError(f"Contrastive loss requires batch_size >= 2, got {batch_size}")
        if n_views < 2:
            raise ValueError(f"C04: Contrastive loss requires n_views >= 2, got {n_views}")
        assert_finite_tensor(features, (batch_size, n_views, feat_dim), "contrastive_features")

        # Unbind along view axis to form [P*N, D] view-major ordering (matches V0 SupCon indexing)
        all_views = torch.cat(torch.unbind(features, dim=1), dim=0)
        all_views = F.normalize(all_views, p=2, dim=1)
        total_anchors = batch_size * n_views

        sim_matrix = torch.matmul(all_views, all_views.T) / self.temperature  # (PN, PN)

        device = features.device
        # Positive sample mask across views: same sample index, excluding self-anchor diagonal
        sample_mask = torch.eye(batch_size, dtype=features.dtype, device=device).repeat(
            n_views, n_views
        )
        diag_indices = torch.arange(total_anchors, device=device).unsqueeze(1)
        non_self_mask = torch.scatter(
            torch.ones((total_anchors, total_anchors), dtype=features.dtype, device=device),
            1,
            diag_indices,
            0.0,
        )
        pos_mask = sample_mask * non_self_mask  # |P(s)| = P - 1 ones per row

        # Numerically stable log-sum-exp over S \ {s}
        masked_for_max = sim_matrix.masked_fill(non_self_mask == 0, float("-inf"))
        logits_max, _ = torch.max(masked_for_max, dim=1, keepdim=True)
        logits_shifted = sim_matrix - logits_max.detach()

        exp_logits = torch.exp(logits_shifted) * non_self_mask
        log_denom = torch.log(exp_logits.sum(dim=1, keepdim=True))
        log_prob = logits_shifted - log_denom

        pos_counts = pos_mask.sum(dim=1)  # every anchor has P - 1 > 0 positives
        anchor_loss = -(pos_mask * log_prob).sum(dim=1) / pos_counts  # shape (P*N,)

        if self.reduction == "sum":
            loss = anchor_loss.sum()
        elif self.reduction == "mean":
            loss = anchor_loss.mean()
        else:
            raise RuntimeError(f"Unexpected reduction {self.reduction!r}")

        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss encountered in ContrastiveFusionLoss.")
        return loss


def compute_scheduled_lr(
    base_lr: float,
    epoch: int,
    schedule: str = "constant",
    decay_epochs: Sequence[int] = (100, 200, 300),
    decay_rate: float = 0.9,
) -> float:
    """Return constant LR in V1 (L09) or step-decayed LR in V2-Budget."""
    if schedule == "constant":
        return float(base_lr)
    if schedule == "step":
        steps = sum(1 for milestone in decay_epochs if epoch > milestone)
        return float(base_lr * (decay_rate ** steps))
    raise ValueError(f"Unsupported lr_schedule {schedule!r}")


def run_pretrain_epoch(
    model: PretrainContrastiveModel,
    loader: DataLoader,
    sampler: TailSafeBatchSampler,
    criterion: ContrastiveFusionLoss,
    optimizer: torch.optim.Optimizer,
    config: ExperimentConfig,
    epoch: int,
    device: torch.device,
    fuser: Optional[FusionAugmentationModule] = None,
    weight_sampler: Optional[FusionWeightSampler] = None,
) -> Dict[str, Any]:
    """Execute one Stage 1 contrastive pretraining epoch and return audit metrics."""
    model.train()
    sampler.set_epoch(epoch)

    lr_now = compute_scheduled_lr(
        base_lr=config.pretrain_lr,
        epoch=epoch,
        schedule=config.lr_schedule,
        decay_epochs=(100, 200, 300),
        decay_rate=config.lr_decay_rate,
    )
    for pg in optimizer.param_groups:
        pg["lr"] = lr_now

    batch_sizes: List[int] = []
    covered_ids: List[str] = []
    batch_losses: List[float] = []
    grad_norms: List[float] = []
    non_finite_steps = 0
    first_batch_weights: Optional[List[Any]] = None

    for step_idx, (x_imu, x_skel, _y, record_ids) in enumerate(loader):
        x_imu = x_imu.to(device=device, non_blocking=False)
        x_skel = x_skel.to(device=device, non_blocking=False)
        bsz = int(x_imu.size(0))
        batch_sizes.append(bsz)
        covered_ids.extend(str(r) for r in record_ids)

        r_imu, r_skel = model(x_imu, x_skel)
        if config.method == "cosmo":
            if fuser is None or weight_sampler is None:
                raise ValueError("Cosmo Stage 1 requires FusionAugmentationModule and FusionWeightSampler.")
            alpha_imu = weight_sampler.sample(batch_size=bsz, device=device, dtype=r_imu.dtype)
            if step_idx == 0:
                first_batch_weights = alpha_imu.detach().cpu().tolist()
            views = fuser(r_imu, r_skel, alpha_imu)
        elif config.method == "cmc":
            views = build_cmc_two_views(r_imu, r_skel, num_positive=int(config.num_positive or 2))
        else:
            raise ValueError(f"Unsupported Stage 1 method: {config.method!r}")

        loss = criterion(views)

        optimizer.zero_grad()
        loss.backward()

        total_sq = 0.0
        grad_finite = True
        for p in model.parameters():
            if p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    grad_finite = False
                else:
                    g_norm = float(p.grad.detach().data.norm(2).item())
                    total_sq += g_norm * g_norm
        grad_l2 = float(np.sqrt(total_sq)) if grad_finite else float("nan")
        if not grad_finite or not np.isfinite(float(loss.item())):
            non_finite_steps += 1
        grad_norms.append(grad_l2)

        optimizer.step()
        batch_losses.append(float(loss.detach().cpu().item()))

    total_samples = sum(batch_sizes)
    weighted_loss = (
        float(sum(l * b for l, b in zip(batch_losses, batch_sizes)) / total_samples)
        if total_samples > 0
        else float("nan")
    )
    return {
        "epoch": epoch,
        "lr": lr_now,
        "num_steps": len(batch_sizes),
        "batch_sizes": batch_sizes,
        "num_samples_seen": total_samples,
        "num_unique_records": len(set(covered_ids)),
        "mean_batch_loss": float(np.mean(batch_losses)) if batch_losses else float("nan"),
        "sample_weighted_loss": weighted_loss,
        "mean_grad_norm": float(np.nanmean(grad_norms)) if grad_norms else 0.0,
        "max_grad_norm": float(np.nanmax(grad_norms)) if grad_norms else 0.0,
        "non_finite_steps": non_finite_steps,
        "first_batch_weights": first_batch_weights,
    }
