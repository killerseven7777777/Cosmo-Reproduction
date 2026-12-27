"""Unified experiment configuration, deterministic seed derivation, run ID, and layout."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .provenance import WORKSPACE_ROOT, assert_inside_workspace, get_code_version


CANONICAL_METHODS = (
    "imu_only",
    "skeleton_only",
    "deepsense",
    "attnsense",
    "cmc",
    "cosmo",
)

METHOD_ALIASES: Dict[str, str] = {
    "imu": "imu_only",
    "imu_only": "imu_only",
    "imu-only": "imu_only",
    "inertial": "imu_only",
    "skeleton": "skeleton_only",
    "skeleton_only": "skeleton_only",
    "skeleton-only": "skeleton_only",
    "deepsense": "deepsense",
    "attnsense": "attnsense",
    "cmc": "cmc",
    "cosmo": "cosmo",
}

TWO_STAGE_METHODS = ("cmc", "cosmo")
VALID_STAGES = ("pretrain", "supervised")
VALID_LABEL_RATES = (5, 10, 15, 20, 30, 40)
VALID_NORM_MODES = ("train_only", "published")
VALID_PROTOCOLS = ("strict", "loose", "v0_reuse")
VALID_WEIGHT_SCHEMES = (
    "uniform",
    "fixed",
    "jitter",
    "uniform_per_sample",
    "cmc_two_view",
)
VALID_QOM_SPACES = ("input", "feature", "fixed_v0")
VALID_SUP_TRAIN_MODES = ("iterative", "finetune", "v0_mode_switch")
VALID_RNN_POS = ("encoder", "classifier")
VALID_RNN_AXIS = ("time", "channel")
VALID_ATTN_TYPES = ("independent", "joint_mlp_v0")
VALID_LOSS_REDUCTIONS = ("sum", "mean")
VALID_TAIL_STRATEGIES = ("redistribute", "drop_last")
VALID_LR_SCHEDULES = ("constant", "step")

VALID_SPLIT_IDS = tuple(
    f"s{i}_s{j}" for i in range(1, 9) for j in range(i + 1, 9)
)


def canonicalize_method(raw_method: str) -> str:
    if not isinstance(raw_method, str) or not raw_method.strip():
        raise ValueError(f"Invalid empty method name: {raw_method!r}")
    cleaned = raw_method.strip()
    if cleaned.lower() == "confusion":
        raise ValueError(
            "T12: '--method ConFusion' is an invalid V0 dead branch on CMC and is explicitly rejected."
        )
    key = cleaned.lower()
    if key not in METHOD_ALIASES:
        raise ValueError(
            f"Unsupported method {raw_method!r}; expected one of {CANONICAL_METHODS}."
        )
    return METHOD_ALIASES[key]


def derive_subseed(base_seed: int, stream_name: str, trial_id: int) -> int:
    payload = f"cosmo_v1|{int(base_seed)}|{stream_name}|{int(trial_id)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    # Keep within signed 31-bit positive integer range for universal NumPy/PyTorch compatibility
    return int.from_bytes(digest[:4], byteorder="big") & 0x7FFFFFFF


@dataclass(frozen=True)
class ExperimentConfig:
    """Immutable configuration covering V1 defaults and registered V2/V3 switches."""

    method: str = "cosmo"
    stage: str = "supervised"
    dataset: str = "UTD-MHAD"
    split_id: str = "s7_s8"
    protocol: str = "strict"
    label_rate: int = 5
    norm_mode: str = "train_only"
    trial_id: int = 0
    num_trials: int = 5
    seed: int = 2026

    # Class mapping (L10: default all 27 UTD actions 1..27)
    num_classes: int = 27
    selected_classes: Optional[Tuple[int, ...]] = None

    # Stage 1 contrastive settings (B01, D02, D06, D07, R02, C04, C05)
    pretrain_batch_size: int = 64
    pretrain_lr: float = 0.01
    pretrain_epochs: int = 300
    temperature: float = 0.07
    num_positive: Optional[int] = None
    weight_scheme: Optional[str] = None
    weight_range: Tuple[float, float] = (0.1, 0.9)
    jitter_radius: float = 0.1
    loss_reduction: str = "sum"
    tail_strategy: str = "redistribute"

    # Stage 2 / supervised settings (T01-T05, B02, B03, B05-B07, D01, D03-D05, D07, L09)
    sup_batch_size: int = 16
    sup_lr: float = 0.001
    encoder_lr: Optional[float] = None
    sup_epochs: int = 500
    snapshot_epochs: Tuple[int, ...] = (300,)
    lr_schedule: str = "constant"
    lr_decay_rate: float = 0.9
    momentum: float = 0.9
    weight_decay: float = 1e-4

    sup_train_mode: Optional[str] = None
    iterative_epochs: Optional[int] = None
    guide_flag: Optional[int] = None
    qom_space: str = "input"
    lamda: Optional[float] = None

    # Backbone & attention architecture switches (D03, D04, D05, B07)
    rnn_pos: str = "encoder"
    rnn_axis: str = "time"
    attn_type: str = "independent"

    # Cross-stage checkpoint & runtime settings (R10, C08, L08)
    stage1_ckpt_path: Optional[str] = None
    split_manifest_path: Optional[str] = None
    num_workers: int = 0
    device: str = "cpu"
    save_periodic_freq: int = 0

    # Forbidden V0 legacy switches (T10, C07) - kept only to reject explicitly
    warm: bool = False
    syncBN: bool = False

    # Derived seeds populated in __post_init__
    split_seed: int = field(init=False)
    init_seed: int = field(init=False)
    shuffle_seed: int = field(init=False)
    weight_seed: int = field(init=False)

    def __post_init__(self) -> None:
        # 1. Reject forbidden legacy flags (T10, C07)
        if self.warm:
            raise ValueError(
                "T10: '--warm' learning-rate warmup is not in the paper and is rejected in V1."
            )
        if self.syncBN:
            raise ValueError(
                "C07: '--syncBN' (apex SyncBatchNorm) is not in the paper and is rejected in V1."
            )

        # 2. Dataset check (T11)
        if self.dataset != "UTD-MHAD":
            raise ValueError(
                f"T11: Unsupported dataset {self.dataset!r}; V1 strictly accepts 'UTD-MHAD' only."
            )

        # 3. Canonicalize method (T12)
        canon_method = canonicalize_method(self.method)
        object.__setattr__(self, "method", canon_method)

        # 4. Stage validation
        if self.stage not in VALID_STAGES:
            raise ValueError(f"Invalid stage {self.stage!r}; expected {VALID_STAGES}.")
        if self.stage == "pretrain" and self.method not in TWO_STAGE_METHODS:
            raise ValueError(
                f"Method {self.method!r} is single-stage supervised and has no 'pretrain' stage."
            )

        # 5. Split, protocol, label_rate, norm_mode, trial_id checks
        if self.split_id not in VALID_SPLIT_IDS:
            raise ValueError(
                f"Invalid split_id {self.split_id!r}; must be one of the 28 leave-two-out splits."
            )
        if self.protocol not in VALID_PROTOCOLS:
            raise ValueError(f"Invalid protocol {self.protocol!r}; expected {VALID_PROTOCOLS}.")
        if not isinstance(self.label_rate, int) or isinstance(self.label_rate, bool) or (
            self.label_rate not in VALID_LABEL_RATES
        ):
            raise ValueError(
                f"C06: Unsupported label_rate {self.label_rate!r}; allowed whitelist is {VALID_LABEL_RATES}."
            )
        if self.norm_mode not in VALID_NORM_MODES:
            raise ValueError(f"Invalid norm_mode {self.norm_mode!r}; expected {VALID_NORM_MODES}.")
        if not isinstance(self.trial_id, int) or isinstance(self.trial_id, bool) or self.trial_id < 0:
            raise ValueError(f"R01/R09: trial_id must be a non-negative int, got {self.trial_id!r}.")
        if not isinstance(self.num_trials, int) or isinstance(self.num_trials, bool) or self.num_trials <= 0:
            raise ValueError(f"R09: num_trials must be a positive int, got {self.num_trials!r}.")

        # 6. Class subset validation (L10)
        if self.selected_classes is not None:
            sel = tuple(int(c) for c in self.selected_classes)
            if len(sel) < 2 or len(sel) != len(set(sel)):
                raise ValueError(f"selected_classes must contain >=2 unique actions, got {sel}.")
            if any(c < 1 or c > 27 for c in sel):
                raise ValueError(f"UTD actions must be 1..27, got {sel}.")
            object.__setattr__(self, "selected_classes", sel)
            object.__setattr__(self, "num_classes", len(sel))
        else:
            if self.num_classes != 27:
                raise ValueError(
                    "L10: Full UTD-MHAD has 27 classes; pass selected_classes explicitly for class subsets."
                )

        # 7. Method-specific Stage 1 defaults & C04 / C05 checks
        if self.method == "cmc":
            if self.num_positive is not None and self.num_positive != 2:
                raise ValueError(
                    f"C05: CMC is strictly fixed to 2 unimodal views; num_positive={self.num_positive} is rejected."
                )
            object.__setattr__(self, "num_positive", 2)
            if self.weight_scheme is not None and self.weight_scheme != "cmc_two_view":
                raise ValueError(
                    f"C05/T12: CMC does not use fusion weights; weight_scheme={self.weight_scheme!r} is rejected."
                )
            object.__setattr__(self, "weight_scheme", "cmc_two_view")
        elif self.method == "cosmo":
            np_val = 9 if self.num_positive is None else int(self.num_positive)
            if np_val < 2:
                raise ValueError(f"C04: Cosmo num_positive must be >= 2, got {np_val}.")
            ws_val = "uniform" if self.weight_scheme is None else self.weight_scheme
            if ws_val not in ("uniform", "fixed", "jitter", "uniform_per_sample"):
                raise ValueError(f"Invalid Cosmo weight_scheme {ws_val!r}.")
            low, high = float(self.weight_range[0]), float(self.weight_range[1])
            if not (0.0 <= low <= high <= 1.0):
                raise ValueError(
                    f"C04: weight_range must satisfy 0.0 <= low <= high <= 1.0, got {(low, high)}."
                )
            if self.jitter_radius < 0.0:
                raise ValueError(f"jitter_radius must be >= 0, got {self.jitter_radius}.")
            object.__setattr__(self, "num_positive", np_val)
            object.__setattr__(self, "weight_scheme", ws_val)
            object.__setattr__(self, "weight_range", (low, high))
        else:
            object.__setattr__(self, "num_positive", 0)
            object.__setattr__(self, "weight_scheme", "none")

        if self.loss_reduction not in VALID_LOSS_REDUCTIONS:
            raise ValueError(f"Invalid loss_reduction {self.loss_reduction!r}.")
        if self.tail_strategy not in VALID_TAIL_STRATEGIES:
            raise ValueError(f"Invalid tail_strategy {self.tail_strategy!r}.")
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}.")

        # 8. Method-specific Stage 2 / supervised defaults & T01-T05 / R03 / D01 checks
        if self.method == "cosmo":
            gf = 1 if self.guide_flag is None else int(self.guide_flag)
            if gf not in (0, 1):
                raise ValueError(f"R03: guide_flag must be 0 or 1, got {gf}.")
            lam = (0.8 if gf == 1 else 0.0) if self.lamda is None else float(self.lamda)
            if gf == 0:
                lam = 0.0
            mode = "iterative" if self.sup_train_mode is None else self.sup_train_mode
            t_iter = 5 if self.iterative_epochs is None else int(self.iterative_epochs)
        else:
            gf = 0 if self.guide_flag is None else int(self.guide_flag)
            if gf != 0:
                raise ValueError(f"Method {self.method!r} does not use QoM guidance (guide_flag must be 0).")
            lam = 0.0 if self.lamda is None else float(self.lamda)
            if lam != 0.0:
                raise ValueError(f"Method {self.method!r} requires lamda=0.0, got {lam}.")
            mode = "finetune" if self.sup_train_mode is None else self.sup_train_mode
            t_iter = 0 if self.iterative_epochs is None else int(self.iterative_epochs)

        if not (0.0 <= lam <= 1.0):
            raise ValueError(f"lamda must be in [0.0, 1.0], got {lam}.")
        if mode not in VALID_SUP_TRAIN_MODES:
            raise ValueError(f"Invalid sup_train_mode {mode!r}; expected {VALID_SUP_TRAIN_MODES}.")
        if t_iter < 0:
            raise ValueError(f"T04: iterative_epochs must be >= 0, got {t_iter}.")
        # T04: T_iter == 0 explicitly routes to joint finetuning without modulo
        if t_iter == 0 and mode == "iterative":
            mode = "finetune"
        if mode == "finetune":
            t_iter = 0

        object.__setattr__(self, "guide_flag", gf)
        object.__setattr__(self, "lamda", lam)
        object.__setattr__(self, "sup_train_mode", mode)
        object.__setattr__(self, "iterative_epochs", t_iter)

        if self.qom_space not in VALID_QOM_SPACES:
            raise ValueError(f"Invalid qom_space {self.qom_space!r}; expected {VALID_QOM_SPACES}.")

        # 9. Backbone & optimizer validation (D03, D04, D05, L09)
        if self.rnn_pos not in VALID_RNN_POS:
            raise ValueError(f"Invalid rnn_pos {self.rnn_pos!r}; expected {VALID_RNN_POS}.")
        if self.rnn_axis not in VALID_RNN_AXIS:
            raise ValueError(f"Invalid rnn_axis {self.rnn_axis!r}; expected {VALID_RNN_AXIS}.")
        if self.rnn_pos == "classifier" and self.rnn_axis == "time":
            raise ValueError(
                "D03/D05: Post-fusion single classifier GRU cannot iterate along unmatched physical time axes (118 vs 24)."
            )
        if self.attn_type not in VALID_ATTN_TYPES:
            raise ValueError(f"Invalid attn_type {self.attn_type!r}; expected {VALID_ATTN_TYPES}.")
        if self.lr_schedule not in VALID_LR_SCHEDULES:
            raise ValueError(f"Invalid lr_schedule {self.lr_schedule!r}; expected {VALID_LR_SCHEDULES}.")

        if self.pretrain_batch_size <= 0 or self.sup_batch_size <= 0:
            raise ValueError("Batch sizes must be positive integers.")
        if self.pretrain_epochs <= 0 or self.sup_epochs <= 0:
            raise ValueError("Epoch budgets must be positive integers.")
        if self.pretrain_lr <= 0.0 or self.sup_lr <= 0.0:
            raise ValueError("Learning rates must be positive.")

        eff_enc_lr = float(self.sup_lr if self.encoder_lr is None else self.encoder_lr)
        if eff_enc_lr <= 0.0:
            raise ValueError(f"encoder_lr must be positive, got {eff_enc_lr}.")
        object.__setattr__(self, "encoder_lr", eff_enc_lr)
        object.__setattr__(
            self,
            "snapshot_epochs",
            tuple(sorted({int(e) for e in self.snapshot_epochs if int(e) > 0})),
        )

        # 10. R10 explicit full checkpoint path format validation for Stage 2 of two-stage methods
        if self.stage1_ckpt_path is not None:
            ckpt_str = str(self.stage1_ckpt_path).strip()
            if not ckpt_str.endswith(".pth"):
                raise ValueError(
                    f"R10: stage1_ckpt_path must be an explicit full '.pth' file path, not a prefix ({ckpt_str!r})."
                )
            object.__setattr__(self, "stage1_ckpt_path", ckpt_str)

        # 11. Deterministic 4-stream seed derivation (L04, D02)
        if self.protocol == "strict":
            s_split = derive_subseed(self.seed, "split", self.trial_id)
        else:
            s_split = derive_subseed(self.seed, "split_loose", 0)
        s_init = derive_subseed(self.seed, "init", self.trial_id)
        s_shuf = derive_subseed(self.seed, "shuffle", self.trial_id)
        s_w = derive_subseed(self.seed, "weight", self.trial_id)

        object.__setattr__(self, "split_seed", s_split)
        object.__setattr__(self, "init_seed", s_init)
        object.__setattr__(self, "shuffle_seed", s_shuf)
        object.__setattr__(self, "weight_seed", s_w)

    @property
    def encoder_arch_id(self) -> str:
        """Architecture tag checked across stages (C08)."""
        if self.rnn_pos == "encoder" and self.rnn_axis == "time":
            return "G2_encoder_time_gru120x2"
        if self.rnn_pos == "encoder" and self.rnn_axis == "channel":
            return "G1_encoder_channel_gru120x2"
        return "G0_classifier_channel_cnn_only"

    def semantic_identity_dict(self) -> Dict[str, Any]:
        """Fields that uniquely determine experimental outcomes (E01-E03)."""
        base: Dict[str, Any] = {
            "method": self.method,
            "stage": self.stage,
            "dataset": self.dataset,
            "split_id": self.split_id,
            "protocol": self.protocol,
            "label_rate": self.label_rate,
            "norm_mode": self.norm_mode,
            "trial_id": self.trial_id,
            "seed": self.seed,
            "num_classes": self.num_classes,
            "selected_classes": list(self.selected_classes) if self.selected_classes else None,
            "rnn_pos": self.rnn_pos,
            "rnn_axis": self.rnn_axis,
            "tail_strategy": self.tail_strategy,
            "lr_schedule": self.lr_schedule,
            "lr_decay_rate": self.lr_decay_rate,
            "momentum": self.momentum,
            "weight_decay": self.weight_decay,
            "split_manifest_path": self.split_manifest_path,
        }
        if self.stage == "pretrain":
            base.update(
                {
                    "pretrain_batch_size": self.pretrain_batch_size,
                    "pretrain_lr": self.pretrain_lr,
                    "pretrain_epochs": self.pretrain_epochs,
                    "temperature": self.temperature,
                    "num_positive": self.num_positive,
                    "weight_scheme": self.weight_scheme,
                    "weight_range": list(self.weight_range),
                    "jitter_radius": self.jitter_radius if self.weight_scheme == "jitter" else 0.0,
                    "loss_reduction": self.loss_reduction,
                    "qom_space": self.qom_space if self.method == "cosmo" else "none",
                }
            )
        else:
            base.update(
                {
                    "sup_batch_size": self.sup_batch_size,
                    "sup_lr": self.sup_lr,
                    "encoder_lr": self.encoder_lr,
                    "sup_epochs": self.sup_epochs,
                    "sup_train_mode": self.sup_train_mode,
                    "iterative_epochs": self.iterative_epochs,
                    "guide_flag": self.guide_flag,
                    "qom_space": self.qom_space if self.guide_flag == 1 else "none",
                    "lamda": self.lamda,
                    "attn_type": self.attn_type
                    if self.method in ("cosmo", "cmc", "attnsense")
                    else "none",
                    "stage1_ckpt_path": self.stage1_ckpt_path,
                }
            )
        return base

    def config_hash(self) -> str:
        canonical = json.dumps(
            self.semantic_identity_dict(), sort_keys=True, ensure_ascii=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def run_id(self) -> str:
        """Compact, Windows MAX_PATH-safe, collision-free run ID encoding key factors + SHA-256."""
        short_hash = self.config_hash()[:12]
        st_tag = "pre" if self.stage == "pretrain" else "sup"
        norm_tag = "tr" if self.norm_mode == "train_only" else "pub"
        proto_map = {"strict": "st", "loose": "ls", "v0_reuse": "v0r"}
        proto_tag = proto_map.get(self.protocol, self.protocol[:3])
        arch_tag = (
            "G2"
            if (self.rnn_pos == "encoder" and self.rnn_axis == "time")
            else ("G1" if self.rnn_pos == "encoder" else "G0")
        )
        parts = [
            self.method,
            st_tag,
            self.split_id,
            f"r{self.label_rate}",
            norm_tag,
            proto_tag,
            arch_tag,
        ]
        if self.stage == "pretrain":
            ws_map = {
                "uniform": "uni",
                "fixed": "fix",
                "jitter": "jit",
                "uniform_per_sample": "ups",
                "cmc_two_view": "2v",
            }
            ws_tag = ws_map.get(str(self.weight_scheme), str(self.weight_scheme)[:4])
            tail_tag = " tailC".strip() if self.tail_strategy == "redistribute" else "dropA"
            parts.extend(
                [
                    f"P{self.num_positive}",
                    ws_tag,
                    str(self.loss_reduction),
                    tail_tag,
                    f"e{self.pretrain_epochs}",
                ]
            )
        else:
            m_map = {"iterative": "it", "finetune": "ft", "v0_mode_switch": "v0m"}
            m_tag = m_map.get(str(self.sup_train_mode), "sup")
            q_map = {"input": "in", "feature": "ft", "fixed_v0": "fv0"}
            q_tag = q_map.get(self.qom_space, self.qom_space[:3])
            parts.extend(
                [
                    f"{m_tag}{self.iterative_epochs}",
                    f"g{self.guide_flag}",
                    q_tag,
                    f"l{self.lamda:g}",
                    f"e{self.sup_epochs}",
                ]
            )
        parts.extend([f"t{self.trial_id}", f"s{self.seed}", short_hash])
        return "_".join(parts)

    def to_dict(self, include_code_version: bool = True) -> Dict[str, Any]:
        payload = asdict(self)
        payload["encoder_arch_id"] = self.encoder_arch_id
        payload["config_hash"] = self.config_hash()
        payload["run_id"] = self.run_id()
        if include_code_version:
            payload["code_version"] = get_code_version()
        return payload

    def with_overrides(self, **kwargs: Any) -> "ExperimentConfig":
        return replace(self, **kwargs)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExperimentConfig":
        init_keys = {
            f.name for f in cls.__dataclass_fields__.values() if f.init  # type: ignore[attr-defined]
        }
        filtered: Dict[str, Any] = {}
        for k, v in data.items():
            if k not in init_keys:
                continue
            if k == "weight_range" and isinstance(v, list):
                filtered[k] = (float(v[0]), float(v[1]))
            elif k == "snapshot_epochs" and isinstance(v, list):
                filtered[k] = tuple(int(x) for x in v)
            elif k == "selected_classes" and isinstance(v, list):
                filtered[k] = tuple(int(x) for x in v)
            else:
                filtered[k] = v
        return cls(**filtered)


@dataclass(frozen=True)
class RunLayout:
    """Standardized output directory structure for a single run."""

    root_dir: Path
    run_dir: Path
    checkpoints_dir: Path
    artifacts_dir: Path
    config_json_path: Path
    split_manifest_path: Path
    norm_stats_path: Path
    metrics_jsonl_path: Path
    metrics_csv_path: Path
    summary_json_path: Path
    log_path: Path
    stage1_manifest_path: Path
    qom_report_path: Path


def build_run_layout(
    config: ExperimentConfig,
    output_root: Optional[Path] = None,
    enforce_workspace_boundary: bool = True,
) -> RunLayout:
    base_root = (WORKSPACE_ROOT / "runs") if output_root is None else Path(output_root)
    if enforce_workspace_boundary:
        base_root = assert_inside_workspace(base_root)
    else:
        base_root = base_root.resolve()

    run_dir = base_root / f"{config.method}_{config.stage}" / config.run_id()
    checkpoints_dir = run_dir / "checkpoints"
    artifacts_dir = run_dir / "artifacts"
    return RunLayout(
        root_dir=base_root,
        run_dir=run_dir,
        checkpoints_dir=checkpoints_dir,
        artifacts_dir=artifacts_dir,
        config_json_path=run_dir / "config.json",
        split_manifest_path=run_dir / "split_manifest.json",
        norm_stats_path=run_dir / "normalization_stats.json",
        metrics_jsonl_path=run_dir / "metrics_epoch.jsonl",
        metrics_csv_path=run_dir / "metrics_epoch.csv",
        summary_json_path=run_dir / "results_summary.json",
        log_path=run_dir / "run.log",
        stage1_manifest_path=checkpoints_dir / "stage1_manifest.json",
        qom_report_path=checkpoints_dir / "qom_report.json",
    )


def prepare_run_directory(
    config: ExperimentConfig,
    output_root: Optional[Path] = None,
    enforce_workspace_boundary: bool = True,
) -> RunLayout:
    """Create a unique run directory with exist_ok=False to prevent overwriting results (R04, E01)."""
    layout = build_run_layout(
        config=config,
        output_root=output_root,
        enforce_workspace_boundary=enforce_workspace_boundary,
    )
    if layout.run_dir.exists():
        raise FileExistsError(
            f"R04/E01: Run directory already exists and will not be overwritten: {layout.run_dir}"
        )
    layout.run_dir.mkdir(parents=True, exist_ok=False)
    layout.checkpoints_dir.mkdir(parents=False, exist_ok=False)
    layout.artifacts_dir.mkdir(parents=False, exist_ok=False)

    with layout.config_json_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(config.to_dict(include_code_version=True), f, indent=2, ensure_ascii=False)
    return layout
