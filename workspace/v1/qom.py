"""Offline cloud Quality-of-Modality (QoM) estimator via Hopkins statistic and K-means Silhouette (Step 9, D01)."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances, silhouette_score
import torch
import torch.nn as nn

from .config import VALID_QOM_SPACES, derive_subseed
from .data import DataIsolationError, UTDPairedDataset, sha256_id_list


V0_FIXED_PRIOR: Tuple[float, float] = (0.3, 0.7)


def compute_hopkins_statistic(
    X: np.ndarray,
    num_repeats: int = 20,
    probe_ratio: float = 0.1,
    min_probes: int = 10,
    seed: int = 0,
) -> Tuple[float, List[float]]:
    """
    Compute standard Hopkins statistic H(X) = sum(u_i^d) / (sum(u_i^d) + sum(w_i^d)) in [0, 1].

    Uses exact log-sum-exp rescaling exp(d * ln(u_i) - M) so high-dimensional inputs
    (e.g. d=720, 2400, 14160) never suffer float64 power overflow/underflow while remaining
    mathematically identical to u_i^d / (u_i^d + w_i^d).
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Hopkins input X must be 2D (N, d), got shape {arr.shape}")
    n_samples, dim = arr.shape
    if n_samples < 4:
        raise ValueError(f"Hopkins statistic requires N >= 4 samples, got {n_samples}")
    if not np.isfinite(arr).all():
        raise ValueError("Hopkins input X contains non-finite values.")

    if n_samples > min_probes:
        m = max(min_probes, int(np.floor(probe_ratio * n_samples)))
        m = min(m, n_samples - 1)
    else:
        m = max(2, n_samples // 2)

    mins = arr.min(axis=0)
    maxs = arr.max(axis=0)
    spans = maxs - mins

    # Precompute pairwise Euclidean distances between real points once: (N, N)
    real_dists = pairwise_distances(arr, metric="euclidean")
    np.fill_diagonal(real_dists, np.inf)

    # Degenerate constant input guard
    if float(np.max( np.abs(spans) )) <= 1e-15:
        return 0.5, [0.5] * int(num_repeats)

    trial_values: List[float] = []
    for rep in range(int(num_repeats)):
        rep_seed = derive_subseed(seed, "hopkins_rep", rep)
        rng = np.random.RandomState(rep_seed)

        # Sample m real points without replacement -> nearest-neighbor distance w_i in X \ {x_i}
        chosen_idx = rng.choice(n_samples, size=m, replace=False)
        w = real_dists[chosen_idx].min(axis=1)  # shape (m,)

        # Sample m uniform probe points inside bounding hyper-rectangle -> nearest-neighbor distance u_i in X
        uniform_pts = mins + rng.uniform(0.0, 1.0, size=(m, dim)) * spans
        u_dists = pairwise_distances(uniform_pts, arr, metric="euclidean")
        u = u_dists.min(axis=1)  # shape (m,)

        u_safe = np.maximum(u, 1e-12)
        w_safe = np.maximum(w, 1e-12)

        log_u = float(dim) * np.log(u_safe)
        log_w = float(dim) * np.log(w_safe)
        max_log = max(float(np.max(log_u)), float(np.max(log_w)))

        sum_u = float(np.sum(np.exp(log_u - max_log)))
        sum_w = float(np.sum(np.exp(log_w - max_log)))
        h_val = sum_u / (sum_u + sum_w)
        trial_values.append(float(h_val))

    return float(np.mean(trial_values)), trial_values


def compute_optimal_kmeans_clusters(
    X: np.ndarray,
    num_classes: int = 27,
    k_max: Optional[int] = None,
    kmeans_n_init: int = 5,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Search K in {2, ..., min(2*C, N_u - 1)} via Euclidean K-means and pick K* maximizing Silhouette score (D01).
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"K-means input X must be 2D (N, d), got {arr.shape}")
    n_samples = arr.shape[0]
    if n_samples < 3:
        raise ValueError(f"K-means Silhouette requires N >= 3 samples, got {n_samples}")

    upper_k = (2 * int(num_classes)) if k_max is None else int(k_max)
    upper_k = min(upper_k, n_samples - 1)
    if upper_k < 2:
        raise ValueError(f"Invalid K search upper bound {upper_k} for N={n_samples}")

    # Precompute pairwise Euclidean distance matrix once for exact, fast Silhouette evaluation
    dist_matrix = pairwise_distances(arr, metric="euclidean")

    silhouette_by_k: Dict[int, float] = {}
    best_k = 2
    best_sil = float("-inf")

    for k in range(2, upper_k + 1):
        km_seed = derive_subseed(seed, "kmeans_k", k)
        km = KMeans(
            n_clusters=k,
            random_state=km_seed,
            n_init=int(kmeans_n_init),
            max_iter=100,
        )
        labels = km.fit_predict(arr)
        n_unique = len(np.unique(labels))
        if 2 <= n_unique < n_samples:
            sil = float(silhouette_score(dist_matrix, labels, metric="precomputed"))
        else:
            sil = -1.0
        silhouette_by_k[k] = sil
        # Strictly '>' selects smallest K on ties
        if sil > best_sil:
            best_sil = sil
            best_k = k

    raw_c = abs(int(best_k) - int(num_classes))
    zero_denom = raw_c == 0
    if zero_denom:
        warnings.warn(
            f"D01: K*={best_k} equals num_classes={num_classes} (c_j=0); applying pre-registered c_j=0.5 guard.",
            RuntimeWarning,
        )
        effective_c = 0.5
    else:
        effective_c = float(raw_c)

    return {
        "k_search_min": 2,
        "k_search_max": upper_k,
        "k_star": int(best_k),
        "best_silhouette": float(best_sil),
        "raw_c": int(raw_c),
        "effective_c": float(effective_c),
        "zero_denom_triggered": bool(zero_denom),
        "silhouette_sequence": {str(k): v for k, v in silhouette_by_k.items()},
    }


@dataclass(frozen=True)
class ModalityQualityDetail:
    modality: str
    feature_dim: int
    hopkins: float
    hopkins_trials: Tuple[float, ...]
    k_star: int
    best_silhouette: float
    raw_c: int
    effective_c: float
    zero_denom_triggered: bool
    q_score: float
    silhouette_sequence: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "modality": self.modality,
            "feature_dim": self.feature_dim,
            "hopkins": self.hopkins,
            "hopkins_trials": list(self.hopkins_trials),
            "k_star": self.k_star,
            "best_silhouette": self.best_silhouette,
            "raw_c": self.raw_c,
            "effective_c": self.effective_c,
            "zero_denom_triggered": self.zero_denom_triggered,
            "q_score": self.q_score,
            "silhouette_sequence": dict(self.silhouette_sequence),
        }


@dataclass(frozen=True)
class QoMReport:
    qom_space: str
    num_classes: int
    num_unlabeled: int
    unlabel_ids_sha256: str
    beta_qom: Tuple[float, float]
    is_v0_hardcoded_prior: bool
    imu_detail: Optional[ModalityQualityDetail]
    skeleton_detail: Optional[ModalityQualityDetail]
    sensitivity_c1_beta_qom: Optional[Tuple[float, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "qom_space": self.qom_space,
            "num_classes": self.num_classes,
            "num_unlabeled": self.num_unlabeled,
            "unlabel_ids_sha256": self.unlabel_ids_sha256,
            "beta_qom": list(self.beta_qom),
            "is_v0_hardcoded_prior": self.is_v0_hardcoded_prior,
            "sensitivity_c1_beta_qom": (
                list(self.sensitivity_c1_beta_qom)
                if self.sensitivity_c1_beta_qom is not None
                else None
            ),
            "imu_detail": self.imu_detail.to_dict() if self.imu_detail is not None else None,
            "skeleton_detail": (
                self.skeleton_detail.to_dict() if self.skeleton_detail is not None else None
            ),
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


def estimate_modality_quality_from_matrices(
    x_imu_flat: np.ndarray,
    x_skel_flat: np.ndarray,
    unlabel_record_ids: Sequence[str],
    forbidden_record_ids: Sequence[str] = (),
    qom_space: str = "input",
    num_classes: int = 27,
    seed: int = 0,
    hopkins_repeats: int = 20,
    k_max: Optional[int] = None,
    kmeans_n_init: int = 5,
) -> QoMReport:
    """Estimate offline QoM weights beta_QoM on unlabeled samples with zero test/val leakage (D01)."""
    if qom_space not in VALID_QOM_SPACES:
        raise ValueError(f"Invalid qom_space {qom_space!r}; expected {VALID_QOM_SPACES}")

    unlabel_set = set(unlabel_record_ids)
    forbid_set = set(forbidden_record_ids)
    leak = unlabel_set & forbid_set
    if leak:
        raise DataIsolationError(
            f"D01: Offline QoM estimation leaked validation/test record_ids: {sorted(leak)[:5]}"
        )

    uid_sha = sha256_id_list(unlabel_record_ids)
    n_u = len(unlabel_record_ids)

    if qom_space == "fixed_v0":
        return QoMReport(
            qom_space="fixed_v0",
            num_classes=num_classes,
            num_unlabeled=n_u,
            unlabel_ids_sha256=uid_sha,
            beta_qom=V0_FIXED_PRIOR,
            is_v0_hardcoded_prior=True,
            imu_detail=None,
            skeleton_detail=None,
            sensitivity_c1_beta_qom=None,
        )

    if x_imu_flat.shape[0] != n_u or x_skel_flat.shape[0] != n_u:
        raise ValueError("Feature matrix row count must match len(unlabel_record_ids).")

    details: List[ModalityQualityDetail] = []
    c1_q_scores: List[float] = []

    for mod_idx, (mod_name, mat) in enumerate([("imu", x_imu_flat), ("skeleton", x_skel_flat)]):
        mod_seed = derive_subseed(seed, f"qom_{mod_name}", mod_idx)
        h_mean, h_trials = compute_hopkins_statistic(
            mat, num_repeats=hopkins_repeats, seed=mod_seed
        )
        km_res = compute_optimal_kmeans_clusters(
            mat,
            num_classes=num_classes,
            k_max=k_max,
            kmeans_n_init=kmeans_n_init,
            seed=mod_seed,
        )
        q_val = float(h_mean / km_res["effective_c"])
        c1_denom = 1.0 if km_res["raw_c"] == 0 else float(km_res["raw_c"])
        c1_q_scores.append(float(h_mean / c1_denom))

        details.append(
            ModalityQualityDetail(
                modality=mod_name,
                feature_dim=int(mat.shape[1]),
                hopkins=h_mean,
                hopkins_trials=tuple(h_trials),
                k_star=int(km_res["k_star"]),
                best_silhouette=float(km_res["best_silhouette"]),
                raw_c=int(km_res["raw_c"]),
                effective_c=float(km_res["effective_c"]),
                zero_denom_triggered=bool(km_res["zero_denom_triggered"]),
                q_score=q_val,
                silhouette_sequence=km_res["silhouette_sequence"],
            )
        )

    q_sum = details[0].q_score + details[1].q_score
    if q_sum <= 0.0 or not np.isfinite(q_sum):
        raise ValueError(f"Invalid QoM score sum: {q_sum}")
    beta_qom = (float(details[0].q_score / q_sum), float(details[1].q_score / q_sum))

    c1_sum = c1_q_scores[0] + c1_q_scores[1]
    sens_c1 = (float(c1_q_scores[0] / c1_sum), float(c1_q_scores[1] / c1_sum))

    return QoMReport(
        qom_space=qom_space,
        num_classes=num_classes,
        num_unlabeled=n_u,
        unlabel_ids_sha256=uid_sha,
        beta_qom=beta_qom,
        is_v0_hardcoded_prior=False,
        imu_detail=details[0],
        skeleton_detail=details[1],
        sensitivity_c1_beta_qom=sens_c1,
    )


@torch.no_grad()
def extract_encoder_features_for_qom(
    encoder: nn.Module,
    unlabel_dataset: UTDPairedDataset,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract Stage 1 pretrained encoder latent vectors (z_1, z_2) in eval() mode for V2-QoM."""
    was_training = encoder.training
    encoder.eval()
    z1_chunks: List[np.ndarray] = []
    z2_chunks: List[np.ndarray] = []
    loader = torch.utils.data.DataLoader(unlabel_dataset, batch_size=batch_size, shuffle=False)
    for x_imu, x_skel, _y, _rids in loader:
        x_imu = x_imu.to(device=device)
        x_skel = x_skel.to(device=device)
        z1, z2 = encoder(x_imu, x_skel)
        z1_chunks.append(z1.detach().cpu().numpy().astype(np.float64))
        z2_chunks.append(z2.detach().cpu().numpy().astype(np.float64))
    if was_training:
        encoder.train()
    return np.concatenate(z1_chunks, axis=0), np.concatenate(z2_chunks, axis=0)


def estimate_dataset_qom(
    unlabel_dataset: UTDPairedDataset,
    qom_space: str = "input",
    num_classes: int = 27,
    seed: int = 0,
    forbidden_record_ids: Sequence[str] = (),
    encoder: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
    hopkins_repeats: int = 20,
    k_max: Optional[int] = None,
    kmeans_n_init: int = 5,
) -> QoMReport:
    """High-level offline QoM estimator supporting 'input' (V1), 'feature' (V2-QoM), and 'fixed_v0'."""
    rids = unlabel_dataset.record_ids
    n_u = len(rids)
    if qom_space == "fixed_v0":
        dummy = np.zeros((n_u, 1), dtype=np.float64)
        return estimate_modality_quality_from_matrices(
            dummy,
            dummy,
            unlabel_record_ids=rids,
            forbidden_record_ids=forbidden_record_ids,
            qom_space="fixed_v0",
            num_classes=num_classes,
            seed=seed,
        )
    if qom_space == "input":
        x1 = unlabel_dataset.imu.detach().cpu().numpy().reshape(n_u, -1).astype(np.float64)
        x2 = unlabel_dataset.skeleton.detach().cpu().numpy().reshape(n_u, -1).astype(np.float64)
    elif qom_space == "feature":
        if encoder is None:
            raise ValueError("V2-QoM qom_space='feature' requires a pretrained Stage 1 encoder.")
        dev = torch.device("cpu") if device is None else device
        x1, x2 = extract_encoder_features_for_qom(encoder, unlabel_dataset, device=dev)
    else:
        raise ValueError(f"Unsupported qom_space {qom_space!r}")

    return estimate_modality_quality_from_matrices(
        x_imu_flat=x1,
        x_skel_flat=x2,
        unlabel_record_ids=rids,
        forbidden_record_ids=forbidden_record_ids,
        qom_space=qom_space,
        num_classes=num_classes,
        seed=seed,
        hopkins_repeats=hopkins_repeats,
        k_max=k_max,
        kmeans_n_init=kmeans_n_init,
    )
