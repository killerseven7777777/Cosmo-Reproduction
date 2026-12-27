"""Traceable sensor normalization supporting 'train_only' (V1) and 'published' (V2) (Step 5)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .config import VALID_NORM_MODES, ExperimentConfig
from .data import (
    ClassLabelMapper,
    DataIsolationError,
    RecordEntry,
    SplitManifest,
    UTDPairedDataset,
    load_raw_arrays_by_ids,
    sha256_id_list,
    validate_split_manifest,
)
from .provenance import UTD_DATA_ROOT


# Exact V0 published constants (verified equal to ddof=0 stats over all 861 records)
PUBLISHED_IMU_MEAN: Tuple[float, float] = (-0.32627436907665514, -0.8661114601303396)
PUBLISHED_IMU_STD: Tuple[float, float] = (0.6761486428324216, 113.55369543559192)
PUBLISHED_SKELETON_MEAN: Tuple[float, float, float] = (
    -0.08385579666058844,
    -0.2913725901521685,
    2.8711066708996738,
)
PUBLISHED_SKELETON_STD: Tuple[float, float, float] = (
    0.14206656362043646,
    0.4722835954035046,
    0.16206781976658088,
)


@dataclass(frozen=True)
class NormalizationStats:
    """Immutable normalization statistics traceable to exact fitting record_ids (T06)."""

    norm_mode: str
    scope: str
    contains_val_or_test_features: bool
    split_id: str
    imu_mean: Tuple[float, float]
    imu_std: Tuple[float, float]
    skeleton_mean: Tuple[float, float, float]
    skeleton_std: Tuple[float, float, float]
    fit_record_ids: Tuple[str, ...]

    def __post_init__(self) -> None:
        if self.norm_mode not in VALID_NORM_MODES:
            raise ValueError(f"Invalid norm_mode {self.norm_mode!r}")
        if len(self.imu_mean) != 2 or len(self.imu_std) != 2:
            raise ValueError("IMU stats must have length 2 (acc, gyro).")
        if len(self.skeleton_mean) != 3 or len(self.skeleton_std) != 3:
            raise ValueError("Skeleton stats must have length 3 (x, y, z).")
        if any(s <= 0.0 or not np.isfinite(s) for s in (*self.imu_std, *self.skeleton_std)):
            raise ValueError(f"Non-positive or non-finite std in normalization stats: {self}")
        if any(not np.isfinite(m) for m in (*self.imu_mean, *self.skeleton_mean)):
            raise ValueError(f"Non-finite mean in normalization stats: {self}")
        if not self.fit_record_ids or len(self.fit_record_ids) != len(set(self.fit_record_ids)):
            raise ValueError("fit_record_ids must be non-empty and duplicate-free.")

    @property
    def fit_record_ids_sha256(self) -> str:
        return sha256_id_list(self.fit_record_ids)

    def stats_sha256(self) -> str:
        payload = {
            "norm_mode": self.norm_mode,
            "scope": self.scope,
            "split_id": self.split_id,
            "imu_mean": [round(float(x), 15) for x in self.imu_mean],
            "imu_std": [round(float(x), 15) for x in self.imu_std],
            "skeleton_mean": [round(float(x), 15) for x in self.skeleton_mean],
            "skeleton_std": [round(float(x), 15) for x in self.skeleton_std],
            "fit_record_ids_sha256": self.fit_record_ids_sha256,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def transform(
        self,
        imu: np.ndarray,
        skeleton: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Normalize raw IMU (N, 120, 6) and Skeleton (N, 40, 20, 3) without in-place mutation."""
        if imu.ndim != 3 or imu.shape[1:] != (120, 6):
            raise ValueError(f"Expected imu shape (N, 120, 6), got {imu.shape}")
        if skeleton.ndim != 4 or skeleton.shape[1:] != (40, 20, 3):
            raise ValueError(f"Expected skeleton shape (N, 40, 20, 3), got {skeleton.shape}")
        if imu.shape[0] != skeleton.shape[0]:
            raise ValueError("Batch size mismatch between imu and skeleton.")

        imu_out = np.array(imu, dtype=np.float64, copy=True)
        skel_out = np.array(skeleton, dtype=np.float64, copy=True)

        imu_out[:, :, 0:3] = (imu_out[:, :, 0:3] - self.imu_mean[0]) / self.imu_std[0]
        imu_out[:, :, 3:6] = (imu_out[:, :, 3:6] - self.imu_mean[1]) / self.imu_std[1]
        for axis_id in range(3):
            skel_out[:, :, :, axis_id] = (
                skel_out[:, :, :, axis_id] - self.skeleton_mean[axis_id]
            ) / self.skeleton_std[axis_id]

        if not (np.isfinite(imu_out).all() and np.isfinite(skel_out).all()):
            raise ValueError("Non-finite values produced during sensor normalization.")
        return imu_out, skel_out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "norm_mode": self.norm_mode,
            "scope": self.scope,
            "contains_val_or_test_features": self.contains_val_or_test_features,
            "split_id": self.split_id,
            "num_fit_records": len(self.fit_record_ids),
            "fit_record_ids_sha256": self.fit_record_ids_sha256,
            "stats_sha256": self.stats_sha256(),
            "channels": {
                "imu_acc": {"mean": self.imu_mean[0], "std": self.imu_std[0]},
                "imu_gyro": {"mean": self.imu_mean[1], "std": self.imu_std[1]},
                "skeleton_x": {"mean": self.skeleton_mean[0], "std": self.skeleton_std[0]},
                "skeleton_y": {"mean": self.skeleton_mean[1], "std": self.skeleton_std[1]},
                "skeleton_z": {"mean": self.skeleton_mean[2], "std": self.skeleton_std[2]},
            },
            "imu_mean": list(self.imu_mean),
            "imu_std": list(self.imu_std),
            "skeleton_mean": list(self.skeleton_mean),
            "skeleton_std": list(self.skeleton_std),
            "fit_record_ids": list(self.fit_record_ids),
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NormalizationStats":
        return cls(
            norm_mode=str(data["norm_mode"]),
            scope=str(data["scope"]),
            contains_val_or_test_features=bool(data["contains_val_or_test_features"]),
            split_id=str(data["split_id"]),
            imu_mean=(float(data["imu_mean"][0]), float(data["imu_mean"][1])),
            imu_std=(float(data["imu_std"][0]), float(data["imu_std"][1])),
            skeleton_mean=(
                float(data["skeleton_mean"][0]),
                float(data["skeleton_mean"][1]),
                float(data["skeleton_mean"][2]),
            ),
            skeleton_std=(
                float(data["skeleton_std"][0]),
                float(data["skeleton_std"][1]),
                float(data["skeleton_std"][2]),
            ),
            fit_record_ids=tuple(str(x) for x in data["fit_record_ids"]),
        )

    @classmethod
    def load_json(cls, path: Path) -> "NormalizationStats":
        with path.open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def compute_channel_stats_ddof0(
    imu: np.ndarray,
    skeleton: np.ndarray,
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Compute population mean and std (ddof=0) matching V0 channel grouping (T06)."""
    if imu.ndim != 3 or imu.shape[1:] != (120, 6):
        raise ValueError(f"Expected imu shape (N, 120, 6), got {imu.shape}")
    if skeleton.ndim != 4 or skeleton.shape[1:] != (40, 20, 3):
        raise ValueError(f"Expected skeleton shape (N, 40, 20, 3), got {skeleton.shape}")

    acc = imu[:, :, 0:3]
    gyro = imu[:, :, 3:6]
    imu_mean = (float(acc.mean(dtype=np.float64)), float(gyro.mean(dtype=np.float64)))
    imu_std = (
        float(acc.std(ddof=0, dtype=np.float64)),
        float(gyro.std(ddof=0, dtype=np.float64)),
    )
    skel_mean = tuple(
        float(skeleton[:, :, :, i].mean(dtype=np.float64)) for i in range(3)
    )
    skel_std = tuple(
        float(skeleton[:, :, :, i].std(ddof=0, dtype=np.float64)) for i in range(3)
    )
    return (
        imu_mean,
        imu_std,
        (skel_mean[0], skel_mean[1], skel_mean[2]),
        (skel_std[0], skel_std[1], skel_std[2]),
    )


def fit_normalization_from_arrays(
    imu: np.ndarray,
    skeleton: np.ndarray,
    fit_record_ids: Sequence[str],
    split_id: str,
    forbidden_ids: Sequence[str] = (),
) -> NormalizationStats:
    """Fit train_only normalization from explicit arrays while enforcing forbidden-ID exclusion."""
    fit_set = set(fit_record_ids)
    forbid_set = set(forbidden_ids)
    overlap = fit_set & forbid_set
    if overlap:
        raise DataIsolationError(
            f"T06: Normalization fitting IDs overlap with validation/test IDs: {sorted(overlap)[:5]}"
        )
    if len(fit_record_ids) != imu.shape[0] or len(fit_record_ids) != skeleton.shape[0]:
        raise ValueError("fit_record_ids length must equal array batch dimension.")
    imu_mean, imu_std, skel_mean, skel_std = compute_channel_stats_ddof0(imu, skeleton)
    return NormalizationStats(
        norm_mode="train_only",
        scope="train_subjects_excluding_val_and_test",
        contains_val_or_test_features=False,
        split_id=split_id,
        imu_mean=imu_mean,
        imu_std=imu_std,
        skeleton_mean=skel_mean,
        skeleton_std=skel_std,
        fit_record_ids=tuple(str(x) for x in fit_record_ids),
    )


def fit_normalization_stats(
    manifest: SplitManifest,
    catalog: Mapping[str, RecordEntry],
    norm_mode: str = "train_only",
    data_root: Path = UTD_DATA_ROOT,
) -> NormalizationStats:
    """Build 'train_only' (V1) or 'published' (V2) normalization stats for a SplitManifest."""
    if norm_mode not in VALID_NORM_MODES:
        raise ValueError(f"Invalid norm_mode {norm_mode!r}; expected {VALID_NORM_MODES}.")
    validate_split_manifest(manifest, catalog, check_quotas=False)

    if norm_mode == "train_only":
        fit_ids = manifest.train_only_norm_fit_ids
        forbidden = tuple(manifest.val_ids) + tuple(manifest.test_ids)
        imu_raw, skel_raw, _ = load_raw_arrays_by_ids(fit_ids, catalog, data_root=data_root)
        return fit_normalization_from_arrays(
            imu=imu_raw,
            skeleton=skel_raw,
            fit_record_ids=fit_ids,
            split_id=manifest.split_id,
            forbidden_ids=forbidden,
        )

    # norm_mode == 'published' (V2-Norm control: explicitly marked as containing all 861 records)
    all_861_ids = tuple(sorted(catalog.keys()))
    return NormalizationStats(
        norm_mode="published",
        scope="published_all_861_constants_v2_control",
        contains_val_or_test_features=True,
        split_id=manifest.split_id,
        imu_mean=PUBLISHED_IMU_MEAN,
        imu_std=PUBLISHED_IMU_STD,
        skeleton_mean=PUBLISHED_SKELETON_MEAN,
        skeleton_std=PUBLISHED_SKELETON_STD,
        fit_record_ids=all_861_ids,
    )


def build_normalized_datasets(
    config: ExperimentConfig,
    manifest: SplitManifest,
    catalog: Mapping[str, RecordEntry],
    norm_stats: Optional[NormalizationStats] = None,
    include_pretrain: bool = True,
    include_supervised: bool = True,
    data_root: Path = UTD_DATA_ROOT,
) -> Tuple[NormalizationStats, Dict[str, UTDPairedDataset], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Load, normalize, and wrap partition datasets consistently using one NormalizationStats."""
    stats = (
        fit_normalization_stats(
            manifest=manifest,
            catalog=catalog,
            norm_mode=config.norm_mode,
            data_root=data_root,
        )
        if norm_stats is None
        else norm_stats
    )
    if stats.norm_mode != config.norm_mode:
        raise ValueError(
            f"Normalization mode mismatch: stats={stats.norm_mode!r} vs config={config.norm_mode!r}"
        )
    if stats.norm_mode == "train_only":
        forbid = set(manifest.val_ids) | set(manifest.test_ids)
        if set(stats.fit_record_ids) & forbid:
            raise DataIsolationError("T06: train_only stats contain val or test record_ids.")

    mapper = ClassLabelMapper(manifest.selected_actions)
    datasets: Dict[str, UTDPairedDataset] = {}
    norm_arrays: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def _make_part(part_name: str, ids: Sequence[str]) -> None:
        raw_imu, raw_skel, actions = load_raw_arrays_by_ids(ids, catalog, data_root=data_root)
        n_imu, n_skel = stats.transform(raw_imu, raw_skel)
        mapped_y = [mapper.action_to_index(int(a)) for a in actions]
        datasets[part_name] = UTDPairedDataset(n_imu, n_skel, mapped_y, ids)
        norm_arrays[part_name] = (n_imu, n_skel)

    if include_pretrain:
        _make_part("unlabel_pretrain", manifest.unlabel_pretrain_ids)
    if include_supervised:
        _make_part("sup_train", manifest.sup_train_ids)
        _make_part("val", manifest.val_ids)
        _make_part("test", manifest.test_ids)

    return stats, datasets, norm_arrays
