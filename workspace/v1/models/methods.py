"""Unified model builders for all 6 Table-2 UTD methods under V1 fair backbone and V2 switches (Step 12, B07)."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..config import CANONICAL_METHODS, TWO_STAGE_METHODS, ExperimentConfig
from .backbones import (
    DualModalEncoder,
    IMUEncoder,
    PretrainContrastiveModel,
    PureMLPClassifier,
    SkeletonEncoder,
    assert_finite_tensor,
)
from .fusion import QualityGuidedFusionClassifier


class _G0UnimodalClassifier(nn.Module):
    """V2-BaseArch G0 unimodal post-CNN 16-channel GRU + 3-layer MLP classifier."""

    def __init__(self, step_dim: int, num_classes: int = 27) -> None:
        super().__init__()
        self.step_dim = int(step_dim)
        self.gru = nn.GRU(self.step_dim, 120, num_layers=2, batch_first=True)
        self.mlp = PureMLPClassifier(in_dim=16 * 120, num_classes=num_classes)

    def forward(self, z_flat: torch.Tensor) -> torch.Tensor:
        bsz = z_flat.size(0)
        seq = z_flat.view(bsz, 16, self.step_dim)
        gru_out, _ = self.gru(seq)
        return self.mlp(gru_out.contiguous().view(bsz, 16 * 120))


class _G0ConcatClassifier(nn.Module):
    """V2-BaseArch G0 DeepSense post-CNN 16-channel concat GRU + 3-layer MLP classifier."""

    def __init__(self, num_classes: int = 27) -> None:
        super().__init__()
        self.gru = nn.GRU(472 + 168, 120, num_layers=2, batch_first=True)
        self.mlp = PureMLPClassifier(in_dim=16 * 120, num_classes=num_classes)

    def forward(self, z_imu: torch.Tensor, z_skel: torch.Tensor) -> torch.Tensor:
        bsz = z_imu.size(0)
        s1 = z_imu.view(bsz, 16, 472)
        s2 = z_skel.view(bsz, 16, 168)
        gru_out, _ = self.gru(torch.cat([s1, s2], dim=2))
        return self.mlp(gru_out.contiguous().view(bsz, 16 * 120))


class _ConcatMLPClassifier(nn.Module):
    """V1 DeepSense pure concatenation + 3-layer MLP classifier."""

    def __init__(self, imu_dim: int, skeleton_dim: int, num_classes: int = 27) -> None:
        super().__init__()
        self.imu_dim = int(imu_dim)
        self.skeleton_dim = int(skeleton_dim)
        self.mlp = PureMLPClassifier(in_dim=self.imu_dim + self.skeleton_dim, num_classes=num_classes)

    def forward(self, z_imu: torch.Tensor, z_skel: torch.Tensor) -> torch.Tensor:
        assert_finite_tensor(z_imu, (None, self.imu_dim), "deepsense_z_imu")
        bsz = z_imu.size(0)
        assert_finite_tensor(z_skel, (bsz, self.skeleton_dim), "deepsense_z_skel")
        return self.mlp(torch.cat([z_imu, z_skel], dim=1))


def _constant_weight_details(
    bsz: int,
    weights: Tuple[float, float],
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    w = torch.tensor(weights, device=device, dtype=dtype).unsqueeze(0).expand(bsz, 2)
    zeros = torch.zeros((bsz, 2), device=device, dtype=dtype)
    return {
        "scores": zeros,
        "beta_attn": w,
        "beta_qom": w,
        "beta_final": w,
    }


class SingleModalitySupervisedModel(nn.Module):
    """IMU-only or Skeleton-only supervised model sharing the exact V1 unimodal backbone (B07)."""

    def __init__(
        self,
        modality: str,
        num_classes: int = 27,
        rnn_pos: str = "encoder",
        rnn_axis: str = "time",
    ) -> None:
        super().__init__()
        if modality not in ("imu", "skeleton"):
            raise ValueError(f"modality must be 'imu' or 'skeleton', got {modality!r}")
        self.modality = modality
        if modality == "imu":
            self.encoder: nn.Module = IMUEncoder(rnn_pos=rnn_pos, rnn_axis=rnn_axis)
            out_dim = self.encoder.output_dim  # type: ignore[attr-defined]
            step_dim = 472
            self._weights = (1.0, 0.0)
        else:
            self.encoder = SkeletonEncoder(rnn_pos=rnn_pos, rnn_axis=rnn_axis)
            out_dim = self.encoder.output_dim  # type: ignore[attr-defined]
            step_dim = 168
            self._weights = (0.0, 1.0)

        if rnn_pos == "classifier":
            self.classifier: nn.Module = _G0UnimodalClassifier(
                step_dim=step_dim, num_classes=num_classes
            )
        else:
            self.classifier = PureMLPClassifier(in_dim=out_dim, num_classes=num_classes)

    def forward(
        self, x_imu: torch.Tensor, x_skel: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x = x_imu if self.modality == "imu" else x_skel
        z = self.encoder(x)
        logits = self.classifier(z)
        details = _constant_weight_details(
            bsz=logits.size(0), weights=self._weights, device=logits.device, dtype=logits.dtype
        )
        return logits, details


class DeepSenseSupervisedModel(nn.Module):
    """DeepSense direct concatenation fusion baseline sharing the exact V1 dual-modal backbone (B07)."""

    def __init__(
        self,
        num_classes: int = 27,
        rnn_pos: str = "encoder",
        rnn_axis: str = "time",
    ) -> None:
        super().__init__()
        self.encoder = DualModalEncoder(rnn_pos=rnn_pos, rnn_axis=rnn_axis)
        if rnn_pos == "classifier":
            self.classifier: nn.Module = _G0ConcatClassifier(num_classes=num_classes)
        else:
            self.classifier = _ConcatMLPClassifier(
                imu_dim=self.encoder.imu_dim,
                skeleton_dim=self.encoder.skeleton_dim,
                num_classes=num_classes,
            )

    def forward(
        self, x_imu: torch.Tensor, x_skel: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        z1, z2 = self.encoder(x_imu, x_skel)
        logits = self.classifier(z1, z2)
        details = _constant_weight_details(
            bsz=logits.size(0), weights=(0.5, 0.5), device=logits.device, dtype=logits.dtype
        )
        return logits, details


class GuidedAttentionSupervisedModel(nn.Module):
    """
    Unified attention-fusion supervised model for:
      - AttnSense (random init encoder, guide_flag=0, lamda=0.0)
      - CMC Stage 2 (Stage 1 2-view pretrained encoder, guide_flag=0, lamda=0.0, no projection heads per B01)
      - Cosmo Stage 2 (Stage 1 9-view pretrained encoder, guide_flag=1/0, lamda=0.8/0.5/0.0, no projection heads per B01)
    """

    def __init__(
        self,
        num_classes: int = 27,
        rnn_pos: str = "encoder",
        rnn_axis: str = "time",
        attn_type: str = "independent",
        guide_flag: int = 1,
        lamda: float = 0.8,
        beta_qom: Optional[Tuple[float, float]] = None,
    ) -> None:
        super().__init__()
        self.encoder = DualModalEncoder(rnn_pos=rnn_pos, rnn_axis=rnn_axis)
        self.classifier = QualityGuidedFusionClassifier(
            imu_dim=self.encoder.imu_dim,
            skeleton_dim=self.encoder.skeleton_dim,
            num_classes=num_classes,
            guide_flag=guide_flag,
            lamda=lamda,
            beta_qom=beta_qom,
            attn_type=attn_type,
            rnn_pos=rnn_pos,
        )

    def forward(
        self, x_imu: torch.Tensor, x_skel: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        z1, z2 = self.encoder(x_imu, x_skel)
        logits, details = self.classifier(z1, z2)
        return logits, details


def build_stage1_model(config: ExperimentConfig) -> PretrainContrastiveModel:
    """Build Stage 1 contrastive model for 'cmc' or 'cosmo' seeded deterministically with init_seed."""
    if config.method not in TWO_STAGE_METHODS:
        raise ValueError(f"Method {config.method!r} does not have a Stage 1 contrastive model.")
    torch.manual_seed(config.init_seed)
    return PretrainContrastiveModel(
        rnn_pos=config.rnn_pos,
        rnn_axis=config.rnn_axis,
        proj_dim=128,
    )


def build_supervised_model(
    config: ExperimentConfig,
    beta_qom: Optional[Tuple[float, float]] = None,
) -> nn.Module:
    """Build any of the 6 Table-2 supervised models seeded deterministically with init_seed (B07)."""
    if config.method not in CANONICAL_METHODS:
        raise ValueError(f"Unsupported method {config.method!r}; expected {CANONICAL_METHODS}")

    torch.manual_seed(config.init_seed)
    m = config.method
    if m == "imu_only":
        return SingleModalitySupervisedModel(
            modality="imu",
            num_classes=config.num_classes,
            rnn_pos=config.rnn_pos,
            rnn_axis=config.rnn_axis,
        )
    if m == "skeleton_only":
        return SingleModalitySupervisedModel(
            modality="skeleton",
            num_classes=config.num_classes,
            rnn_pos=config.rnn_pos,
            rnn_axis=config.rnn_axis,
        )
    if m == "deepsense":
        return DeepSenseSupervisedModel(
            num_classes=config.num_classes,
            rnn_pos=config.rnn_pos,
            rnn_axis=config.rnn_axis,
        )
    if m in ("attnsense", "cmc", "cosmo"):
        return GuidedAttentionSupervisedModel(
            num_classes=config.num_classes,
            rnn_pos=config.rnn_pos,
            rnn_axis=config.rnn_axis,
            attn_type=config.attn_type,
            guide_flag=int(config.guide_flag or 0),
            lamda=float(config.lamda or 0.0),
            beta_qom=beta_qom,
        )
    raise RuntimeError(f"Unreachable method {m!r}")
