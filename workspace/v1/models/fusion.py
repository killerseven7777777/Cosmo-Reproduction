"""Stage 2 independent modality attention Eq.(5)-(6), QoM mixing Eq.(7), and weighted concat Eq.(9) (Step 9)."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import assert_finite_tensor


class IndependentModalityAttention(nn.Module):
    """
    Paper §5.2.1 Eq.(5)-(6) independent modality soft-fusion scorer (D04, R05).

      Eq.(5): mu_j = tanh(MLP_j(z_j))  independently per modality j (no cross-modal concat before Softmax)
      Eq.(6): s_j = mu_j . z_j  (unscaled inner product),  beta_Attn = Softmax([s_1, s_2])
    """

    def __init__(self, imu_dim: int, skeleton_dim: int, hidden_dim: int = 1280) -> None:
        super().__init__()
        if imu_dim <= 0 or skeleton_dim <= 0:
            raise ValueError(f"Invalid modality dims: ({imu_dim}, {skeleton_dim})")
        self.imu_dim = int(imu_dim)
        self.skeleton_dim = int(skeleton_dim)
        self.hidden_dim = int(hidden_dim)

        # Independent per-modality MLPs without BatchNorm1d (prevents cross-sample coupling & bsz=1 crash)
        self.mlp_imu = nn.Sequential(
            nn.Linear(self.imu_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.imu_dim),
            nn.Tanh(),
        )
        self.mlp_skeleton = nn.Sequential(
            nn.Linear(self.skeleton_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.skeleton_dim),
            nn.Tanh(),
        )

    def compute_energy_scores(self, z_imu: torch.Tensor, z_skel: torch.Tensor) -> torch.Tensor:
        assert_finite_tensor(z_imu, (None, self.imu_dim), "attn_z_imu")
        bsz = z_imu.size(0)
        assert_finite_tensor(z_skel, (bsz, self.skeleton_dim), "attn_z_skel")

        mu_imu = self.mlp_imu(z_imu)
        mu_skel = self.mlp_skeleton(z_skel)
        s_imu = (mu_imu * z_imu).sum(dim=1)
        s_skel = (mu_skel * z_skel).sum(dim=1)
        scores = torch.stack([s_imu, s_skel], dim=1)
        assert_finite_tensor(scores, (bsz, 2), "attn_energy_scores")
        return scores

    def forward(self, z_imu: torch.Tensor, z_skel: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.compute_energy_scores(z_imu, z_skel)
        beta_attn = F.softmax(scores, dim=1)
        assert_finite_tensor(beta_attn, (z_imu.size(0), 2), "beta_attn")
        return beta_attn, scores


class JointMLPAttentionV0(nn.Module):
    """
    V0 joint concatenated MLP attention scorer with R05 constructor bug fixed, isolated for V2-BaseArch.
    """

    def __init__(self, imu_dim: int = 7552, skeleton_dim: int = 2688) -> None:
        super().__init__()
        self.imu_dim = int(imu_dim)
        self.skeleton_dim = int(skeleton_dim)
        self.reduce_d1 = nn.Linear(self.imu_dim, 1280)
        self.reduce_d2 = nn.Linear(self.skeleton_dim, 1280)
        self.weight = nn.Sequential(
            nn.Linear(2560, 1280),
            nn.BatchNorm1d(1280),
            nn.Tanh(),
            nn.Linear(1280, 128),
            nn.BatchNorm1d(128),
            nn.Tanh(),
            nn.Linear(128, 2),
            nn.BatchNorm1d(2),
            nn.Tanh(),
        )

    def compute_energy_scores(self, z_imu: torch.Tensor, z_skel: torch.Tensor) -> torch.Tensor:
        assert_finite_tensor(z_imu, (None, self.imu_dim), "v0_attn_z_imu")
        bsz = z_imu.size(0)
        assert_finite_tensor(z_skel, (bsz, self.skeleton_dim), "v0_attn_z_skel")
        u1 = self.reduce_d1(z_imu)
        u2 = self.reduce_d2(z_skel)
        scores = self.weight(torch.cat([u1, u2], dim=1))
        assert_finite_tensor(scores, (bsz, 2), "v0_attn_scores")
        return scores

    def forward(self, z_imu: torch.Tensor, z_skel: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.compute_energy_scores(z_imu, z_skel)
        beta_attn = F.softmax(scores, dim=1)
        return beta_attn, scores


def apply_quality_guidance_eq7(
    beta_attn: torch.Tensor,
    guide_flag: int = 1,
    lamda: float = 0.8,
    beta_qom: Optional[Tuple[float, float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Paper §5.2.1 Eq.(7) quality-guided attention mixing + explicit L1 re-normalization (D01, B02, R03, V2-Lam).

      beta_j = (1 - lamda) * beta_(Attn)j + lamda * beta_(QoM)j
      beta_j <- beta_j / sum_m beta_m
    """
    assert_finite_tensor(beta_attn, (None, 2), "eq7_beta_attn")
    bsz = beta_attn.size(0)
    if guide_flag not in (0, 1):
        raise ValueError(f"R03: guide_flag must be 0 or 1, got {guide_flag}")
    if not (0.0 <= lamda <= 1.0):
        raise ValueError(f"lamda must be in [0, 1], got {lamda}")

    if beta_qom is not None:
        q0, q1 = float(beta_qom[0]), float(beta_qom[1])
        if q0 < 0.0 or q1 < 0.0 or (q0 + q1) <= 0.0:
            raise ValueError(f"Invalid beta_qom prior: {beta_qom}")
        q_sum = q0 + q1
        q_norm = (q0 / q_sum, q1 / q_sum)
        qom_tensor = torch.tensor(q_norm, dtype=beta_attn.dtype, device=beta_attn.device).unsqueeze(
            0
        ).expand(bsz, 2)
    else:
        qom_tensor = torch.full((bsz, 2), 0.5, dtype=beta_attn.dtype, device=beta_attn.device)

    if guide_flag == 0 or lamda == 0.0:
        beta_final = F.normalize(beta_attn, p=1, dim=1)
        return beta_final, qom_tensor

    if beta_qom is None:
        raise ValueError("D01: guide_flag=1 with lamda > 0 requires an explicit offline beta_qom prior.")

    combined = (1.0 - float(lamda)) * beta_attn + float(lamda) * qom_tensor
    beta_final = F.normalize(combined, p=1, dim=1)
    assert_finite_tensor(beta_final, (bsz, 2), "eq7_beta_final")
    l1_err = float((beta_final.sum(dim=1) - 1.0).abs().max().item())
    if float(beta_final.min().item()) < -1e-6 or l1_err > 1e-5:
        raise ValueError(f"Eq.(7) L1 normalization violated (l1_err={l1_err}).")
    return beta_final, qom_tensor


def weighted_concat_eq9(
    z_imu: torch.Tensor,
    z_skel: torch.Tensor,
    beta_final: torch.Tensor,
) -> torch.Tensor:
    """
    Paper §5.2.1 Eq.(9) heterogeneous weighted concatenation: v = [beta_1 * z_1, beta_2 * z_2] (B02).
    """
    if z_imu.ndim != 2 or z_skel.ndim != 2:
        raise ValueError(f"Eq.(9) expects 2D modality features, got {z_imu.shape} and {z_skel.shape}")
    bsz = z_imu.size(0)
    assert_finite_tensor(beta_final, (bsz, 2), "eq9_beta_final")
    w1 = beta_final[:, 0:1]
    w2 = beta_final[:, 1:2]
    v = torch.cat([w1 * z_imu, w2 * z_skel], dim=1)
    assert_finite_tensor(v, (bsz, z_imu.size(1) + z_skel.size(1)), "eq9_fused_vector")
    return v


class QualityGuidedFusionClassifier(nn.Module):
    """
    Stage 2 classifier combining attention (Eq. 5-6), optional QoM mixing (Eq. 7),
    weighted concatenation (Eq. 9), optional G0 post-fusion GRU, and 3-layer MLP (Step 9).
    """

    def __init__(
        self,
        imu_dim: int,
        skeleton_dim: int,
        num_classes: int = 27,
        guide_flag: int = 1,
        lamda: float = 0.8,
        beta_qom: Optional[Tuple[float, float]] = None,
        attn_type: str = "independent",
        rnn_pos: str = "encoder",
    ) -> None:
        super().__init__()
        if guide_flag not in (0, 1):
            raise ValueError(f"R03: guide_flag must be 0 or 1, got {guide_flag}")
        if not (0.0 <= lamda <= 1.0):
            raise ValueError(f"lamda must be in [0, 1], got {lamda}")

        self.imu_dim = int(imu_dim)
        self.skeleton_dim = int(skeleton_dim)
        self.num_classes = int(num_classes)
        self.guide_flag = int(guide_flag)
        self.lamda = float(lamda if guide_flag == 1 else 0.0)
        self.attn_type = attn_type
        self.rnn_pos = rnn_pos
        self._beta_qom: Optional[Tuple[float, float]] = None
        if beta_qom is not None:
            self.set_beta_qom(beta_qom)

        if attn_type == "independent":
            self.attn: nn.Module = IndependentModalityAttention(
                imu_dim=self.imu_dim, skeleton_dim=self.skeleton_dim, hidden_dim=1280
            )
        elif attn_type == "joint_mlp_v0":
            self.attn = JointMLPAttentionV0(imu_dim=self.imu_dim, skeleton_dim=self.skeleton_dim)
        else:
            raise ValueError(f"Unsupported attn_type {attn_type!r}")

        if rnn_pos == "classifier":
            # V2-RNN-Pos / V2-BaseArch G0: 16 channels x (472 + 168) = 16 x 640 -> 2-layer GRU(640, 120) -> 1920
            if self.imu_dim != 16 * 472 or self.skeleton_dim != 16 * 168:
                raise ValueError(
                    f"G0 classifier GRU requires CNN dims (7552, 2688), got ({self.imu_dim}, {self.skeleton_dim})"
                )
            self.post_gru: Optional[nn.GRU] = nn.GRU(640, 120, num_layers=2, batch_first=True)
            mlp_in_dim = 16 * 120
        else:
            self.post_gru = None
            mlp_in_dim = self.imu_dim + self.skeleton_dim

        self.mlp = nn.Sequential(
            nn.Linear(mlp_in_dim, 1280),
            nn.BatchNorm1d(1280),
            nn.ReLU(inplace=True),
            nn.Linear(1280, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.num_classes),
        )

    @property
    def beta_qom(self) -> Optional[Tuple[float, float]]:
        return self._beta_qom

    def set_beta_qom(self, beta_qom: Tuple[float, float]) -> None:
        q0, q1 = float(beta_qom[0]), float(beta_qom[1])
        if q0 < 0.0 or q1 < 0.0 or (q0 + q1) <= 0.0:
            raise ValueError(f"Invalid beta_qom: {beta_qom}")
        s = q0 + q1
        self._beta_qom = (q0 / s, q1 / s)

    def forward(
        self, z_imu: torch.Tensor, z_skel: torch.Tensor, *, available_only: Optional[int] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        bsz = z_imu.size(0)
        if self.training and bsz < 2:
            raise ValueError(
                f"R02: QualityGuidedFusionClassifier requires batch_size >= 2 in train() mode, got {bsz}."
            )

        beta_attn, scores = self.attn(z_imu, z_skel)
        beta_final, qom_tensor = apply_quality_guidance_eq7(
            beta_attn=beta_attn,
            guide_flag=self.guide_flag,
            lamda=self.lamda,
            beta_qom=self._beta_qom,
        )
        if available_only is not None:
            if available_only not in (0, 1):
                raise ValueError("可用模态必须为IMU（0）或骨架（1）。")
            # 可用侧归一后恒为1；保留原权重的零梯度路径。
            mask = beta_final.new_tensor((1, 0) if available_only == 0 else (0, 1))
            beta_final = beta_final * 0 + mask

        if self.post_gru is not None:
            # G0 channel-wise weighted concat (B, 16, 472) || (B, 16, 168) -> (B, 16, 640)
            c1 = z_imu.view(bsz, 16, 472) * beta_final[:, 0].view(bsz, 1, 1)
            c2 = z_skel.view(bsz, 16, 168) * beta_final[:, 1].view(bsz, 1, 1)
            seq = torch.cat([c1, c2], dim=2)
            gru_out, _ = self.post_gru(seq)
            fused_vec = gru_out.contiguous().view(bsz, 16 * 120)
        else:
            fused_vec = weighted_concat_eq9(z_imu, z_skel, beta_final)

        logits = self.mlp(fused_vec)
        assert_finite_tensor(logits, (bsz, self.num_classes), "guided_classifier_logits")
        details = {
            "scores": scores,
            "beta_attn": beta_attn,
            "beta_qom": qom_tensor,
            "beta_final": beta_final,
            "fused_feature": fused_vec,
        }
        return logits, details
