"""Unimodal CNN+RNN encoders (G2/G1/G0), 128-D projection heads, fusion augmentation, and shape checks (Step 7)."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import VALID_RNN_AXIS, VALID_RNN_POS


def assert_finite_tensor(
    tensor: torch.Tensor,
    expected_shape: Sequence[Optional[int]],
    name: str,
) -> None:
    """Validate tensor rank, concrete dimensions, and finite values."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor)}")
    if tensor.ndim != len(expected_shape):
        raise ValueError(
            f"{name} rank mismatch: expected {len(expected_shape)}D {tuple(expected_shape)}, "
            f"got {tuple(tensor.shape)}"
        )
    for axis, (actual_dim, exp_dim) in enumerate(zip(tensor.shape, expected_shape)):
        if exp_dim is not None and actual_dim != exp_dim:
            raise ValueError(
                f"{name} shape mismatch at dim {axis}: expected {tuple(expected_shape)}, "
                f"got {tuple(tensor.shape)}"
            )
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains non-finite (NaN/Inf) values.")


def assert_unit_l2_norm(tensor: torch.Tensor, dim: int, name: str, atol: float = 1e-5) -> None:
    norms = torch.norm(tensor, p=2, dim=dim)
    max_err = float((norms - 1.0).abs().max().item())
    if not torch.isfinite(norms).all() or max_err > atol:
        raise ValueError(f"{name} is not unit L2-normalized along dim={dim} (max_err={max_err:.3e}).")


class IMUConv2DBackbone(nn.Module):
    """4-layer 2D-CNN for IMU (1, 120, 6) -> (16, 118, 4), locked across all 6 methods (B05)."""

    def __init__(self, in_channels: int = 1) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Conv2d(64, 64, kernel_size=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Conv2d(64, 32, kernel_size=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Conv2d(32, 16, kernel_size=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert_finite_tensor(x, (None, 1, 120, 6), "imu_input")
        bsz = x.size(0)
        out = self.features(x)
        assert_finite_tensor(out, (bsz, 16, 118, 4), "imu_conv_out")
        return out


class SkeletonConv3DBackbone(nn.Module):
    """4-layer 3D-CNN for Skeleton (1, 40, 20, 3) -> (16, 24, 7, 1), locked across all 6 methods (B05)."""

    def __init__(self, in_channels: int = 1) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 64, kernel_size=(5, 5, 2)),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Conv3d(64, 64, kernel_size=(5, 5, 2)),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Conv3d(64, 32, kernel_size=(5, 5, 1)),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Conv3d(32, 16, kernel_size=(5, 2, 1)),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert_finite_tensor(x, (None, 1, 40, 20, 3), "skeleton_input")
        bsz = x.size(0)
        out = self.features(x)
        assert_finite_tensor(out, (bsz, 16, 24, 7, 1), "skeleton_conv_out")
        return out


class IMUEncoder(nn.Module):
    """Single-modality IMU encoder supporting G2 (time GRU, V1), G1 (channel GRU), and G0 (CNN only)."""

    def __init__(
        self,
        rnn_pos: str = "encoder",
        rnn_axis: str = "time",
        gru_hidden: int = 120,
        gru_layers: int = 2,
    ) -> None:
        super().__init__()
        if rnn_pos not in VALID_RNN_POS or rnn_axis not in VALID_RNN_AXIS:
            raise ValueError(f"Invalid (rnn_pos, rnn_axis)=({rnn_pos!r}, {rnn_axis!r})")
        if rnn_pos == "classifier" and rnn_axis == "time":
            raise ValueError("D03/D05: classifier GRU cannot use physical time axis (118 != 24).")

        self.rnn_pos = rnn_pos
        self.rnn_axis = rnn_axis
        self.gru_hidden = gru_hidden
        self.gru_layers = gru_layers
        self.cnn = IMUConv2DBackbone(in_channels=1)

        if self.rnn_pos == "encoder":
            if self.rnn_axis == "time":
                # (B, 16, 118, 4) -> permute(0, 2, 1, 3) -> (B, 118, 64)
                self.seq_len = 118
                self.step_dim = 16 * 4
            else:
                # (B, 16, 118, 4) -> (B, 16, 472)
                self.seq_len = 16
                self.step_dim = 118 * 4
            self.gru: Optional[nn.GRU] = nn.GRU(
                input_size=self.step_dim,
                hidden_size=gru_hidden,
                num_layers=gru_layers,
                batch_first=True,
            )
            self.output_dim = self.seq_len * gru_hidden
        else:
            self.seq_len = 16
            self.step_dim = 118 * 4
            self.gru = None
            self.output_dim = 16 * 118 * 4  # 7552

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.cnn(x)  # (B, 16, 118, 4)
        bsz = conv.size(0)
        if self.rnn_pos == "encoder":
            assert self.gru is not None
            if self.rnn_axis == "time":
                seq_in = conv.permute(0, 2, 1, 3).contiguous().view(bsz, 118, 64)
            else:
                seq_in = conv.contiguous().view(bsz, 16, 472)
            seq_out, _ = self.gru(seq_in)
            assert_finite_tensor(seq_out, (bsz, self.seq_len, self.gru_hidden), "imu_gru_seq")
            return seq_out
        return conv.contiguous().view(bsz, 16, 472)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.size(0)
        seq_out = self.forward_sequence(x)
        z = seq_out.contiguous().view(bsz, self.output_dim)
        assert_finite_tensor(z, (bsz, self.output_dim), "imu_z")
        return z


class SkeletonEncoder(nn.Module):
    """Single-modality Skeleton encoder supporting G2 (time GRU, V1), G1 (channel GRU), and G0 (CNN only)."""

    def __init__(
        self,
        rnn_pos: str = "encoder",
        rnn_axis: str = "time",
        gru_hidden: int = 120,
        gru_layers: int = 2,
    ) -> None:
        super().__init__()
        if rnn_pos not in VALID_RNN_POS or rnn_axis not in VALID_RNN_AXIS:
            raise ValueError(f"Invalid (rnn_pos, rnn_axis)=({rnn_pos!r}, {rnn_axis!r})")
        if rnn_pos == "classifier" and rnn_axis == "time":
            raise ValueError("D03/D05: classifier GRU cannot use physical time axis (118 != 24).")

        self.rnn_pos = rnn_pos
        self.rnn_axis = rnn_axis
        self.gru_hidden = gru_hidden
        self.gru_layers = gru_layers
        self.cnn = SkeletonConv3DBackbone(in_channels=1)

        if self.rnn_pos == "encoder":
            if self.rnn_axis == "time":
                # (B, 16, 24, 7, 1) -> permute(0, 2, 1, 3, 4) -> (B, 24, 112)
                self.seq_len = 24
                self.step_dim = 16 * 7 * 1
            else:
                # (B, 16, 24, 7, 1) -> (B, 16, 168)
                self.seq_len = 16
                self.step_dim = 24 * 7 * 1
            self.gru: Optional[nn.GRU] = nn.GRU(
                input_size=self.step_dim,
                hidden_size=gru_hidden,
                num_layers=gru_layers,
                batch_first=True,
            )
            self.output_dim = self.seq_len * gru_hidden
        else:
            self.seq_len = 16
            self.step_dim = 24 * 7 * 1
            self.gru = None
            self.output_dim = 16 * 24 * 7 * 1  # 2688

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.cnn(x)  # (B, 16, 24, 7, 1)
        bsz = conv.size(0)
        if self.rnn_pos == "encoder":
            assert self.gru is not None
            if self.rnn_axis == "time":
                seq_in = conv.permute(0, 2, 1, 3, 4).contiguous().view(bsz, 24, 112)
            else:
                seq_in = conv.contiguous().view(bsz, 16, 168)
            seq_out, _ = self.gru(seq_in)
            assert_finite_tensor(seq_out, (bsz, self.seq_len, self.gru_hidden), "skeleton_gru_seq")
            return seq_out
        return conv.contiguous().view(bsz, 16, 168)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.size(0)
        seq_out = self.forward_sequence(x)
        z = seq_out.contiguous().view(bsz, self.output_dim)
        assert_finite_tensor(z, (bsz, self.output_dim), "skeleton_z")
        return z


class DualModalEncoder(nn.Module):
    """Paired IMU + Skeleton feature encoder shared across multimodal methods (B05, B07, D03, D05)."""

    def __init__(
        self,
        rnn_pos: str = "encoder",
        rnn_axis: str = "time",
        gru_hidden: int = 120,
        gru_layers: int = 2,
    ) -> None:
        super().__init__()
        self.rnn_pos = rnn_pos
        self.rnn_axis = rnn_axis
        self.imu_encoder = IMUEncoder(
            rnn_pos=rnn_pos, rnn_axis=rnn_axis, gru_hidden=gru_hidden, gru_layers=gru_layers
        )
        self.skeleton_encoder = SkeletonEncoder(
            rnn_pos=rnn_pos, rnn_axis=rnn_axis, gru_hidden=gru_hidden, gru_layers=gru_layers
        )
        self.imu_dim = self.imu_encoder.output_dim
        self.skeleton_dim = self.skeleton_encoder.output_dim

    def forward(self, x_imu: torch.Tensor, x_skel: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z1 = self.imu_encoder(x_imu)
        z2 = self.skeleton_encoder(x_skel)
        return z1, z2


class ProjectionHead(nn.Module):
    """2-layer MLP projection head outputting L2-normalized 128-D embeddings (B01 Eq. 2)."""

    def __init__(self, in_dim: int, hidden_dim: int = 1280, proj_dim: int = 128) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.proj_dim = proj_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        assert_finite_tensor(z, (None, self.in_dim), "proj_input")
        bsz = z.size(0)
        if self.training and bsz < 2:
            raise ValueError(
                f"R02: ProjectionHead BatchNorm1d requires batch_size >= 2 in train() mode, got {bsz}."
            )
        raw = self.net(z)
        r = F.normalize(raw, p=2, dim=1)
        assert_finite_tensor(r, (bsz, self.proj_dim), "proj_output")
        assert_unit_l2_norm(r, dim=1, name="proj_output")
        return r


class DualProjectionHead(nn.Module):
    """Independent projection heads for IMU and Skeleton (discarded in Stage 2 per B01)."""

    def __init__(self, imu_dim: int, skeleton_dim: int, proj_dim: int = 128) -> None:
        super().__init__()
        self.head_imu = ProjectionHead(imu_dim, hidden_dim=1280, proj_dim=proj_dim)
        self.head_skeleton = ProjectionHead(skeleton_dim, hidden_dim=1280, proj_dim=proj_dim)
        self.proj_dim = proj_dim

    def forward(self, z_imu: torch.Tensor, z_skel: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.head_imu(z_imu), self.head_skeleton(z_skel)


class PretrainContrastiveModel(nn.Module):
    """Stage 1 contrastive pretraining model (DualModalEncoder + DualProjectionHead)."""

    def __init__(
        self,
        rnn_pos: str = "encoder",
        rnn_axis: str = "time",
        proj_dim: int = 128,
    ) -> None:
        super().__init__()
        self.encoder = DualModalEncoder(rnn_pos=rnn_pos, rnn_axis=rnn_axis)
        self.projection_heads = DualProjectionHead(
            imu_dim=self.encoder.imu_dim,
            skeleton_dim=self.encoder.skeleton_dim,
            proj_dim=proj_dim,
        )

    def forward(self, x_imu: torch.Tensor, x_skel: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z1, z2 = self.encoder(x_imu, x_skel)
        r1, r2 = self.projection_heads(z1, z2)
        return r1, r2


class FusionAugmentationModule(nn.Module):
    """Cosmo Stage 1 Eq.(3) weighted fusion + unit-hypersphere L2 normalization (B01, C04, D02)."""

    def __init__(self, num_positive: int = 9, weight_range: Tuple[float, float] = (0.1, 0.9)) -> None:
        super().__init__()
        if num_positive < 2:
            raise ValueError(f"C04: num_positive must be >= 2, got {num_positive}")
        low, high = float(weight_range[0]), float(weight_range[1])
        if not (0.0 <= low <= high <= 1.0):
            raise ValueError(f"C04: weight_range must be within [0, 1], got {(low, high)}")
        self.num_positive = int(num_positive)
        self.weight_range = (low, high)

    def forward(
        self,
        r_imu: torch.Tensor,
        r_skel: torch.Tensor,
        alpha_imu: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            r_imu: (B, 128) L2-normalized IMU projection.
            r_skel: (B, 128) L2-normalized Skeleton projection.
            alpha_imu: (P,) batch-shared or (B, P) per-sample IMU weights in [low, high].
        Returns:
            views: (B, P, 128) row-wise L2-normalized fusion views.
        """
        assert_finite_tensor(r_imu, (None, 128), "r_imu")
        bsz = r_imu.size(0)
        assert_finite_tensor(r_skel, (bsz, 128), "r_skel")
        assert_unit_l2_norm(r_imu, dim=1, name="r_imu")
        assert_unit_l2_norm(r_skel, dim=1, name="r_skel")

        if not torch.isfinite(alpha_imu).all():
            raise ValueError("C04: alpha_imu contains non-finite values.")
        if alpha_imu.ndim == 1:
            if alpha_imu.size(0) != self.num_positive:
                raise ValueError(
                    f"Expected alpha_imu shape ({self.num_positive},), got {tuple(alpha_imu.shape)}"
                )
            w_imu = alpha_imu.view(1, self.num_positive, 1).to(device=r_imu.device, dtype=r_imu.dtype)
        elif alpha_imu.ndim == 2:
            if alpha_imu.shape != (bsz, self.num_positive):
                raise ValueError(
                    f"Expected per-sample alpha_imu shape {(bsz, self.num_positive)}, got {tuple(alpha_imu.shape)}"
                )
            w_imu = alpha_imu.unsqueeze(-1).to(device=r_imu.device, dtype=r_imu.dtype)
        else:
            raise ValueError(f"alpha_imu must be 1D (P,) or 2D (B, P), got {tuple(alpha_imu.shape)}")

        w_skel = 1.0 - w_imu
        if float(w_imu.min().item()) < -1e-7 or float(w_imu.max().item()) > 1.0 + 1e-7:
            raise ValueError("C04: Fusion weights outside [0, 1].")
        if float(w_skel.min().item()) < -1e-7 or float(w_skel.max().item()) > 1.0 + 1e-7:
            raise ValueError("C04: Complement fusion weights outside [0, 1].")
        sum_err = float(((w_imu + w_skel) - 1.0).abs().max().item())
        if sum_err >= 1e-6:
            raise ValueError(f"C04: Fusion weights do not sum to 1 (max_err={sum_err}).")

        # Enforce range [low, high] up to float32 tolerance
        low, high = self.weight_range
        if float(w_imu.min().item()) < low - 1e-6 or float(w_imu.max().item()) > high + 1e-6:
            raise ValueError(
                f"C04/D02: alpha_imu outside configured range [{low}, {high}]: "
                f"[{float(w_imu.min().item()):.6f}, {float(w_imu.max().item()):.6f}]"
            )

        mixed = w_imu * r_imu.unsqueeze(1) + w_skel * r_skel.unsqueeze(1)  # (B, P, 128)
        views = F.normalize(mixed, p=2, dim=-1)
        assert_finite_tensor(views, (bsz, self.num_positive, 128), "fused_views")
        assert_unit_l2_norm(views, dim=-1, name="fused_views")
        return views


class PureMLPClassifier(nn.Module):
    """3-layer pure MLP classifier (zero RNN layers inside when rnn_pos='encoder', D05)."""

    def __init__(self, in_dim: int, num_classes: int = 27) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1280),
            nn.BatchNorm1d(1280),
            nn.ReLU(inplace=True),
            nn.Linear(1280, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert_finite_tensor(x, (None, self.in_dim), "classifier_input")
        bsz = x.size(0)
        if self.training and bsz < 2:
            raise ValueError(
                f"R02: PureMLPClassifier BatchNorm1d requires batch_size >= 2 in train() mode, got {bsz}."
            )
        logits = self.net(x)
        assert_finite_tensor(logits, (bsz, self.num_classes), "classifier_logits")
        return logits
