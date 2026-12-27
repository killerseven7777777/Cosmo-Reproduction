"""Pure-tensor checkpoint serialization, DataParallel key normalization, and C08 SHA-256 identity verification (Step 6)."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .config import ExperimentConfig
from .data import SplitManifest
from .normalization import NormalizationStats
from .provenance import sha256_file


class CheckpointIdentityError(ValueError):
    """Raised when a Stage 1 checkpoint fails path, SHA-256, or experiment identity checks."""


_PRIMITIVE_SCALARS = (int, float, str, bool, type(None))


def _assert_pure_serializable(obj: Any, path_ctx: str = "root") -> None:
    """Reject argparse.Namespace or arbitrary Python objects in torch.save payloads (C01)."""
    if isinstance(obj, argparse.Namespace):
        raise TypeError(f"C01: argparse.Namespace is forbidden in checkpoints ({path_ctx}).")
    if isinstance(obj, torch.Tensor):
        return
    if isinstance(obj, _PRIMITIVE_SCALARS):
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_pure_serializable(item, f"{path_ctx}[{idx}]")
        return
    if isinstance(obj, (dict, OrderedDict)):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"C01: Checkpoint dict keys must be str, got {type(k)} at {path_ctx}.")
            _assert_pure_serializable(v, f"{path_ctx}.{k}")
        return
    raise TypeError(
        f"C01: Non-pure object of type {type(obj).__name__} forbidden in checkpoint at {path_ctx}."
    )


def unwrap_model(module: nn.Module) -> nn.Module:
    """Unwrap DataParallel or DistributedDataParallel wrappers (C02)."""
    cur = module
    while isinstance(cur, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        cur = cur.module
    return cur


def strip_module_prefix(key: str) -> str:
    """Normalize 'module.' prefixes at root or nested submodule boundaries (C02)."""
    out = key
    while out.startswith("module."):
        out = out[len("module.") :]
    out = out.replace(".module.", ".")
    return out


def normalize_state_dict_keys(state_dict: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Return a clean CPU state_dict with 'module.' prefixes stripped (C02)."""
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            raise TypeError(f"State dict value for {k!r} must be a torch.Tensor, got {type(v)}")
        norm_k = strip_module_prefix(str(k))
        if norm_k in cleaned:
            raise ValueError(f"Duplicate normalized key {norm_k!r} in state_dict.")
        cleaned[norm_k] = v.detach().cpu().clone()
    return cleaned


def extract_clean_state_dict(module: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract unwrapped, CPU-cloned, prefix-free state_dict from any nn.Module (C02)."""
    bare = unwrap_model(module)
    return normalize_state_dict_keys(bare.state_dict())


def load_clean_state_dict(
    module: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    strict: bool = True,
) -> None:
    """Load any normal or DataParallel-prefixed state_dict into bare module with strict=True (C02)."""
    bare = unwrap_model(module)
    cleaned = normalize_state_dict_keys(state_dict)
    bare.load_state_dict(cleaned, strict=strict)


def save_pure_checkpoint(path: Path, payload: Mapping[str, Any]) -> str:
    """Save pure tensor/primitive dictionary to disk and return its SHA-256 hex digest (C01)."""
    plain_payload = dict(payload)
    _assert_pure_serializable(plain_payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(plain_payload, str(path))
    return sha256_file(path)


def load_pure_checkpoint(path: Path, map_location: str = "cpu") -> Dict[str, Any]:
    """Cross-version loader compatible with PyTorch 1.8.1 and PyTorch 2.x weights_only=True (C01)."""
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    sig = inspect.signature(torch.load)
    kwargs: Dict[str, Any] = {"map_location": map_location}
    if "weights_only" in sig.parameters:
        kwargs["weights_only"] = True
    loaded = torch.load(str(path), **kwargs)
    if not isinstance(loaded, dict):
        raise CheckpointIdentityError(f"Expected dict checkpoint payload in {path}, got {type(loaded)}")
    _assert_pure_serializable(loaded)
    return loaded


def resolve_explicit_checkpoint_path(ckpt_path: Optional[str]) -> Path:
    """Enforce R10: require an explicit existing '.pth' file path; never guess or append suffixes."""
    if ckpt_path is None or not str(ckpt_path).strip():
        raise CheckpointIdentityError(
            "R10: Stage 2 requires an explicit '--ckpt' path to a Stage 1 '.pth' file."
        )
    raw = str(ckpt_path).strip()
    p = Path(raw)
    if p.suffix.lower() != ".pth":
        raise CheckpointIdentityError(
            f"R10: Checkpoint path must point explicitly to a '.pth' file, not a prefix or directory: {raw!r}"
        )
    if not p.exists():
        raise FileNotFoundError(f"R10: Stage 1 checkpoint file does not exist: {p}")
    if not p.is_file():
        raise CheckpointIdentityError(f"R10: Checkpoint path is not a regular file: {p}")
    return p.resolve()


def save_config_json(config: ExperimentConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(config.to_dict(include_code_version=True), f, indent=2, ensure_ascii=False)


@dataclass(frozen=True)
class Stage1Manifest:
    """10+ field cross-stage identity record with SHA-256 verification (C08)."""

    method: str
    dataset: str
    split_id: str
    protocol: str
    norm_mode: str
    label_rate: int
    trial_id: int
    seed: int
    split_seed: int
    selected_actions: Tuple[int, ...]
    unlabel_ids_sha256: str
    norm_stats_sha256: str
    encoder_arch: str
    ckpt_filename: str
    ckpt_sha256: str
    epochs_completed: int
    qom_space: Optional[str] = None
    beta_qom: Optional[Tuple[float, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "cosmo_v1_stage1_manifest",
            "method": self.method,
            "dataset": self.dataset,
            "split_id": self.split_id,
            "protocol": self.protocol,
            "norm_mode": self.norm_mode,
            "label_rate": self.label_rate,
            "trial_id": self.trial_id,
            "seed": self.seed,
            "split_seed": self.split_seed,
            "selected_actions": list(self.selected_actions),
            "unlabel_ids_sha256": self.unlabel_ids_sha256,
            "norm_stats_sha256": self.norm_stats_sha256,
            "encoder_arch": self.encoder_arch,
            "ckpt_filename": self.ckpt_filename,
            "ckpt_sha256": self.ckpt_sha256,
            "epochs_completed": self.epochs_completed,
            "qom_space": self.qom_space,
            "beta_qom": list(self.beta_qom) if self.beta_qom is not None else None,
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Stage1Manifest":
        required = (
            "method",
            "dataset",
            "split_id",
            "protocol",
            "norm_mode",
            "label_rate",
            "trial_id",
            "seed",
            "split_seed",
            "selected_actions",
            "unlabel_ids_sha256",
            "norm_stats_sha256",
            "encoder_arch",
            "ckpt_filename",
            "ckpt_sha256",
            "epochs_completed",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise CheckpointIdentityError(f"C08: Stage 1 manifest missing fields: {missing}")
        bq = data.get("beta_qom")
        return cls(
            method=str(data["method"]),
            dataset=str(data["dataset"]),
            split_id=str(data["split_id"]),
            protocol=str(data["protocol"]),
            norm_mode=str(data["norm_mode"]),
            label_rate=int(data["label_rate"]),
            trial_id=int(data["trial_id"]),
            seed=int(data["seed"]),
            split_seed=int(data["split_seed"]),
            selected_actions=tuple(int(x) for x in data["selected_actions"]),
            unlabel_ids_sha256=str(data["unlabel_ids_sha256"]),
            norm_stats_sha256=str(data["norm_stats_sha256"]),
            encoder_arch=str(data["encoder_arch"]),
            ckpt_filename=str(data["ckpt_filename"]),
            ckpt_sha256=str(data["ckpt_sha256"]),
            epochs_completed=int(data["epochs_completed"]),
            qom_space=str(data["qom_space"]) if data.get("qom_space") is not None else None,
            beta_qom=(float(bq[0]), float(bq[1])) if bq is not None else None,
        )

    @classmethod
    def load_json(cls, path: Path) -> "Stage1Manifest":
        if not path.is_file():
            raise CheckpointIdentityError(f"C08: Missing Stage 1 manifest file: {path}")
        with path.open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def sidecar_manifest_path(ckpt_path: Path) -> Path:
    return ckpt_path.with_name(f"{ckpt_path.stem}.manifest.json")


def save_stage1_checkpoint_bundle(
    ckpt_path: Path,
    encoder: nn.Module,
    projection_heads: Optional[nn.Module],
    config: ExperimentConfig,
    split_manifest: SplitManifest,
    norm_stats: NormalizationStats,
    epochs_completed: int,
    beta_qom: Optional[Tuple[float, float]] = None,
    qom_space: Optional[str] = None,
    canonical_manifest_path: Optional[Path] = None,
) -> Stage1Manifest:
    """Save pure Stage 1 checkpoint + sidecar & canonical Stage1Manifest with SHA-256 (C01, C02, C08)."""
    payload: Dict[str, Any] = {
        "format": "cosmo_v1_pure_state_dict",
        "stage": "pretrain",
        "method": config.method,
        "epoch": int(epochs_completed),
        "encoder": extract_clean_state_dict(encoder),
    }
    if projection_heads is not None:
        payload["projection_heads"] = extract_clean_state_dict(projection_heads)

    ckpt_sha = save_pure_checkpoint(ckpt_path, payload)
    s1_manifest = Stage1Manifest(
        method=config.method,
        dataset=config.dataset,
        split_id=split_manifest.split_id,
        protocol=config.protocol,
        norm_mode=norm_stats.norm_mode,
        label_rate=split_manifest.label_rate,
        trial_id=config.trial_id,
        seed=config.seed,
        split_seed=split_manifest.split_seed,
        selected_actions=split_manifest.selected_actions,
        unlabel_ids_sha256=split_manifest.unlabel_ids_sha256,
        norm_stats_sha256=norm_stats.stats_sha256(),
        encoder_arch=config.encoder_arch_id,
        ckpt_filename=ckpt_path.name,
        ckpt_sha256=ckpt_sha,
        epochs_completed=int(epochs_completed),
        qom_space=qom_space,
        beta_qom=beta_qom,
    )
    s1_manifest.save_json(sidecar_manifest_path(ckpt_path))
    if canonical_manifest_path is not None and canonical_manifest_path.resolve() != sidecar_manifest_path(ckpt_path).resolve():
        s1_manifest.save_json(canonical_manifest_path)
    return s1_manifest


def verify_and_load_stage1_checkpoint(
    ckpt_path_str: Optional[str],
    encoder: nn.Module,
    expected_config: ExperimentConfig,
    expected_split: SplitManifest,
    expected_norm: NormalizationStats,
    explicit_manifest_path: Optional[Path] = None,
) -> Tuple[Stage1Manifest, Dict[str, Any]]:
    """Verify full path (R10), SHA-256 & 12 identity fields (C08), and strict-load encoder (C01, C02)."""
    ckpt_path = resolve_explicit_checkpoint_path(ckpt_path_str)

    # Locate Stage 1 manifest
    candidates: List[Path] = []
    if explicit_manifest_path is not None:
        candidates.append(explicit_manifest_path)
    candidates.append(sidecar_manifest_path(ckpt_path))
    candidates.append(ckpt_path.parent / "stage1_manifest.json")

    manifest_file = next((p for p in candidates if p.is_file()), None)
    if manifest_file is None:
        raise CheckpointIdentityError(
            f"C08: No Stage 1 identity manifest found next to checkpoint {ckpt_path}."
        )
    s1_manifest = Stage1Manifest.load_json(manifest_file)

    # 1. Verify checkpoint file SHA-256 first (C08)
    actual_sha = sha256_file(ckpt_path)
    if actual_sha != s1_manifest.ckpt_sha256:
        raise CheckpointIdentityError(
            f"C08: Checkpoint SHA-256 mismatch for {ckpt_path}: "
            f"actual={actual_sha} vs manifest={s1_manifest.ckpt_sha256}"
        )

    # 2. Verify experiment identity fields (C08)
    mismatches: List[str] = []
    checks = [
        ("method", s1_manifest.method, expected_config.method),
        ("dataset", s1_manifest.dataset, expected_config.dataset),
        ("split_id", s1_manifest.split_id, expected_split.split_id),
        ("norm_mode", s1_manifest.norm_mode, expected_norm.norm_mode),
        ("label_rate", s1_manifest.label_rate, expected_split.label_rate),
        ("seed", s1_manifest.seed, expected_config.seed),
        ("split_seed", s1_manifest.split_seed, expected_split.split_seed),
        ("selected_actions", s1_manifest.selected_actions, expected_split.selected_actions),
        ("unlabel_ids_sha256", s1_manifest.unlabel_ids_sha256, expected_split.unlabel_ids_sha256),
        ("norm_stats_sha256", s1_manifest.norm_stats_sha256, expected_norm.stats_sha256()),
        ("encoder_arch", s1_manifest.encoder_arch, expected_config.encoder_arch_id),
    ]
    if expected_config.protocol == "v0_reuse":
        # V2-Rep V0 control explicitly reuses trial_0 Stage 1 checkpoint under loose split
        if s1_manifest.trial_id != 0:
            mismatches.append(f"trial_id (v0_reuse requires 0, got {s1_manifest.trial_id})")
        if s1_manifest.protocol not in ("loose", "v0_reuse"):
            mismatches.append(f"protocol ({s1_manifest.protocol!r} incompatible with 'v0_reuse')")
    else:
        checks.append(("protocol", s1_manifest.protocol, expected_config.protocol))
        checks.append(("trial_id", s1_manifest.trial_id, expected_config.trial_id))

    for field_name, actual_val, exp_val in checks:
        if actual_val != exp_val:
            mismatches.append(f"{field_name}: stage1={actual_val!r} != stage2={exp_val!r}")

    if mismatches:
        raise CheckpointIdentityError(
            "C08: Stage 2 refused mismatched Stage 1 checkpoint (" + "; ".join(mismatches) + ")"
        )

    # 3. Load pure tensor state_dict and strict-load encoder (C01, C02)
    payload = load_pure_checkpoint(ckpt_path, map_location="cpu")
    if "encoder" not in payload or not isinstance(payload["encoder"], dict):
        raise CheckpointIdentityError(f"Checkpoint {ckpt_path} missing pure 'encoder' state_dict.")
    if payload.get("method") != expected_config.method:
        raise CheckpointIdentityError(
            f"C08: Payload internal method {payload.get('method')!r} != {expected_config.method!r}"
        )

    load_clean_state_dict(encoder, payload["encoder"], strict=True)
    return s1_manifest, payload
