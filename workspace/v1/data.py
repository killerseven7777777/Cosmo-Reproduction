"""Data catalog indexing, frozen split manifests, isolation guards, and Dataset (Step 4)."""
from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import VALID_LABEL_RATES, ExperimentConfig
from .provenance import SPLITS_ROOT, UTD_DATA_ROOT


UTD_RECORDS_CSV = SPLITS_ROOT / "utd_records.csv"
LEAVE_TWO_OUT_CSV = SPLITS_ROOT / "leave_two_out.csv"


def sha256_id_list(ids: Sequence[str]) -> str:
    joined = ",".join(ids)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RecordEntry:
    record_id: str
    action: int  # 1..27
    subject: str  # 's1'..'s8'
    trial: int  # 1..4
    published_group: str  # 'label' | 'unlabel' | 'test'
    imu_rel_path: str
    skeleton_rel_path: str


@dataclass(frozen=True)
class SubjectSplitSpec:
    split_id: str
    train_subjects: Tuple[str, ...]
    test_subjects: Tuple[str, ...]
    train_pool_n: int
    test_n: int
    published_split: bool


class DataIsolationError(ValueError):
    """Raised when record-level or subject-level isolation is violated."""


@dataclass(frozen=True)
class ClassLabelMapper:
    """Bijective mapping between 1-based UTD action IDs and 0..K-1 contiguous indices (L10)."""

    selected_actions: Tuple[int, ...]

    def __post_init__(self) -> None:
        acts = tuple(int(a) for a in self.selected_actions)
        if len(acts) < 2 or len(acts) != len(set(acts)):
            raise ValueError(f"selected_actions must have >=2 unique values, got {acts}")
        if any(a < 1 or a > 27 for a in acts):
            raise ValueError(f"UTD action IDs must be in 1..27, got {acts}")
        object.__setattr__(self, "selected_actions", acts)

    @classmethod
    def default_utd27(cls) -> "ClassLabelMapper":
        return cls(tuple(range(1, 28)))

    @classmethod
    def from_config(cls, config: ExperimentConfig) -> "ClassLabelMapper":
        if config.selected_classes is not None:
            return cls(tuple(config.selected_classes))
        return cls.default_utd27()

    @property
    def num_classes(self) -> int:
        return len(self.selected_actions)

    def action_to_index(self, action: int) -> int:
        try:
            return self.selected_actions.index(int(action))
        except ValueError as exc:
            raise KeyError(f"Action {action} is not in selected_actions {self.selected_actions}") from exc

    def index_to_action(self, index: int) -> int:
        if index < 0 or index >= len(self.selected_actions):
            raise IndexError(f"Class index {index} out of range [0, {len(self.selected_actions)})")
        return self.selected_actions[index]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_classes": self.num_classes,
            "selected_actions": list(self.selected_actions),
            "action_to_index": {str(a): i for i, a in enumerate(self.selected_actions)},
        }


def load_utd_catalog(records_csv: Path = UTD_RECORDS_CSV) -> Dict[str, RecordEntry]:
    if not records_csv.is_file():
        raise FileNotFoundError(f"Missing UTD record catalog: {records_csv}")
    catalog: Dict[str, RecordEntry] = {}
    with records_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rid = row["sample_id"].strip()
            if rid in catalog:
                raise ValueError(f"Duplicate record_id in catalog: {rid}")
            catalog[rid] = RecordEntry(
                record_id=rid,
                action=int(row["action"]),
                subject=row["subject"].strip(),
                trial=int(row["trial"]),
                published_group=row["published_group"].strip(),
                imu_rel_path=row["imu_path"].strip(),
                skeleton_rel_path=row["skeleton_path"].strip(),
            )
    if len(catalog) != 861:
        raise ValueError(f"P03: Expected 861 UTD records in catalog, got {len(catalog)}")
    return catalog


def load_leave_two_out_splits(
    splits_csv: Path = LEAVE_TWO_OUT_CSV,
) -> Dict[str, SubjectSplitSpec]:
    if not splits_csv.is_file():
        raise FileNotFoundError(f"Missing leave-two-out splits CSV: {splits_csv}")
    splits: Dict[str, SubjectSplitSpec] = {}
    with splits_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sid = row["split_id"].strip()
            train_subj = tuple(s.strip() for s in row["train_subjects"].split(";") if s.strip())
            test_subj = tuple(s.strip() for s in row["test_subjects"].split(";") if s.strip())
            splits[sid] = SubjectSplitSpec(
                split_id=sid,
                train_subjects=train_subj,
                test_subjects=test_subj,
                train_pool_n=int(row["train_pool_n"]),
                test_n=int(row["test_n"]),
                published_split=bool(int(row["published_split"])),
            )
    if len(splits) != 28:
        raise ValueError(f"Expected 28 leave-two-out splits, got {len(splits)}")
    return splits


@dataclass(frozen=True)
class SplitManifest:
    """Frozen, verifiable sample-ID partition shared across all 6 methods."""

    dataset: str
    split_id: str
    protocol: str
    label_rate: int
    split_seed: int
    selected_actions: Tuple[int, ...]
    train_subjects: Tuple[str, ...]
    test_subjects: Tuple[str, ...]
    sup_train_ids: Tuple[str, ...]
    unlabel_pretrain_ids: Tuple[str, ...]
    val_ids: Tuple[str, ...]
    idle_train_ids: Tuple[str, ...]
    test_ids: Tuple[str, ...]

    @property
    def train_only_norm_fit_ids(self) -> Tuple[str, ...]:
        """Training-side feature pool excluding validation and test records (T06, X02: 619 for s7_s8)."""
        combined = set(self.sup_train_ids) | set(self.unlabel_pretrain_ids) | set(self.idle_train_ids)
        return tuple(sorted(combined))

    @property
    def sup_ids_sha256(self) -> str:
        return sha256_id_list(self.sup_train_ids)

    @property
    def unlabel_ids_sha256(self) -> str:
        return sha256_id_list(self.unlabel_pretrain_ids)

    @property
    def val_ids_sha256(self) -> str:
        return sha256_id_list(self.val_ids)

    @property
    def test_ids_sha256(self) -> str:
        return sha256_id_list(self.test_ids)

    @property
    def train_only_fit_ids_sha256(self) -> str:
        return sha256_id_list(self.train_only_norm_fit_ids)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "split_id": self.split_id,
            "protocol": self.protocol,
            "label_rate": self.label_rate,
            "split_seed": self.split_seed,
            "selected_actions": list(self.selected_actions),
            "train_subjects": list(self.train_subjects),
            "test_subjects": list(self.test_subjects),
            "counts": {
                "sup_train": len(self.sup_train_ids),
                "unlabel_pretrain": len(self.unlabel_pretrain_ids),
                "val": len(self.val_ids),
                "idle_train": len(self.idle_train_ids),
                "train_only_norm_fit": len(self.train_only_norm_fit_ids),
                "test": len(self.test_ids),
            },
            "digests": {
                "sup_ids_sha256": self.sup_ids_sha256,
                "unlabel_ids_sha256": self.unlabel_ids_sha256,
                "val_ids_sha256": self.val_ids_sha256,
                "train_only_fit_ids_sha256": self.train_only_fit_ids_sha256,
                "test_ids_sha256": self.test_ids_sha256,
            },
            "sup_train_ids": list(self.sup_train_ids),
            "unlabel_pretrain_ids": list(self.unlabel_pretrain_ids),
            "val_ids": list(self.val_ids),
            "idle_train_ids": list(self.idle_train_ids),
            "train_only_norm_fit_ids": list(self.train_only_norm_fit_ids),
            "test_ids": list(self.test_ids),
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        catalog: Optional[Mapping[str, RecordEntry]] = None,
        strict_validate: bool = True,
    ) -> "SplitManifest":
        manifest = cls(
            dataset=str(data["dataset"]),
            split_id=str(data["split_id"]),
            protocol=str(data["protocol"]),
            label_rate=int(data["label_rate"]),
            split_seed=int(data["split_seed"]),
            selected_actions=tuple(int(a) for a in data["selected_actions"]),
            train_subjects=tuple(str(s) for s in data["train_subjects"]),
            test_subjects=tuple(str(s) for s in data["test_subjects"]),
            sup_train_ids=tuple(str(x) for x in data["sup_train_ids"]),
            unlabel_pretrain_ids=tuple(str(x) for x in data["unlabel_pretrain_ids"]),
            val_ids=tuple(str(x) for x in data["val_ids"]),
            idle_train_ids=tuple(str(x) for x in data["idle_train_ids"]),
            test_ids=tuple(str(x) for x in data["test_ids"]),
        )
        if strict_validate and catalog is not None:
            validate_split_manifest(manifest, catalog)
        return manifest

    @classmethod
    def load_json(
        cls,
        path: Path,
        catalog: Optional[Mapping[str, RecordEntry]] = None,
        strict_validate: bool = True,
    ) -> "SplitManifest":
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls.from_dict(payload, catalog=catalog, strict_validate=strict_validate)


def validate_split_manifest(
    manifest: SplitManifest,
    catalog: Mapping[str, RecordEntry],
    check_quotas: bool = True,
) -> None:
    """Enforce record-level mutual exclusion, cross-subject isolation, and class quotas."""
    if manifest.dataset != "UTD-MHAD":
        raise DataIsolationError(f"T11: Invalid dataset in manifest: {manifest.dataset!r}")
    if manifest.label_rate not in VALID_LABEL_RATES:
        raise DataIsolationError(f"C06: Invalid label_rate in manifest: {manifest.label_rate!r}")

    train_subj_set = set(manifest.train_subjects)
    test_subj_set = set(manifest.test_subjects)
    if not train_subj_set or not test_subj_set:
        raise DataIsolationError("train_subjects and test_subjects must be non-empty.")
    if train_subj_set & test_subj_set:
        raise DataIsolationError(
            f"B04: Cross-subject overlap between train_subjects and test_subjects: {train_subj_set & test_subj_set}"
        )

    partitions: Dict[str, Tuple[str, ...]] = {
        "sup_train_ids": manifest.sup_train_ids,
        "unlabel_pretrain_ids": manifest.unlabel_pretrain_ids,
        "val_ids": manifest.val_ids,
        "idle_train_ids": manifest.idle_train_ids,
        "test_ids": manifest.test_ids,
    }
    sets: Dict[str, set] = {}
    for name, seq in partitions.items():
        if len(seq) != len(set(seq)):
            raise DataIsolationError(f"Duplicate record_id inside {name}.")
        unknown = [rid for rid in seq if rid not in catalog]
        if unknown:
            raise DataIsolationError(f"Unknown record_id(s) in {name}: {unknown[:5]}")
        sets[name] = set(seq)

    # Strict pairwise mutual exclusion across all 5 partitions
    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = sets[names[i]] & sets[names[j]]
            if overlap:
                raise DataIsolationError(
                    f"Record-level leak between {names[i]} and {names[j]}: {sorted(overlap)[:5]}"
                )

    # Verify norm_fit_ids excludes val_ids and test_ids (T06)
    fit_set = set(manifest.train_only_norm_fit_ids)
    if fit_set & sets["val_ids"]:
        raise DataIsolationError("T06: train_only_norm_fit_ids must not include val_ids.")
    if fit_set & sets["test_ids"]:
        raise DataIsolationError("T06: train_only_norm_fit_ids must not include test_ids.")

    # Verify empirical subject isolation and active action filtering
    active_actions = set(manifest.selected_actions)
    train_side_ids = (
        sets["sup_train_ids"]
        | sets["unlabel_pretrain_ids"]
        | sets["val_ids"]
        | sets["idle_train_ids"]
    )
    emp_train_subjects = set()
    for rid in train_side_ids:
        rec = catalog[rid]
        if rec.action not in active_actions:
            raise DataIsolationError(f"Record {rid} action {rec.action} not in selected_actions.")
        if rec.subject not in train_subj_set:
            raise DataIsolationError(
                f"B04: Training/val record {rid} belongs to subject {rec.subject} outside train_subjects {train_subj_set}."
            )
        emp_train_subjects.add(rec.subject)

    emp_test_subjects = set()
    for rid in sets["test_ids"]:
        rec = catalog[rid]
        if rec.action not in active_actions:
            raise DataIsolationError(f"Test record {rid} action {rec.action} not in selected_actions.")
        if rec.subject not in test_subj_set:
            raise DataIsolationError(
                f"B04: Test record {rid} belongs to subject {rec.subject} outside test_subjects {test_subj_set}."
            )
        emp_test_subjects.add(rec.subject)

    if emp_train_subjects & emp_test_subjects:
        raise DataIsolationError(
            f"B04: Empirical subject overlap detected: {emp_train_subjects & emp_test_subjects}"
        )

    if check_quotas:
        k_classes = len(active_actions)
        n_sup_per_class = manifest.label_rate // 5
        n_unlabel_per_class = 20 - n_sup_per_class
        expected_sup = k_classes * n_sup_per_class
        expected_unlabel = k_classes * n_unlabel_per_class
        expected_val = k_classes * 1
        if len(manifest.sup_train_ids) != expected_sup:
            raise DataIsolationError(
                f"Expected {expected_sup} sup_train_ids, got {len(manifest.sup_train_ids)}"
            )
        if len(manifest.unlabel_pretrain_ids) != expected_unlabel:
            raise DataIsolationError(
                f"Expected {expected_unlabel} unlabel_pretrain_ids, got {len(manifest.unlabel_pretrain_ids)}"
            )
        if len(manifest.val_ids) != expected_val:
            raise DataIsolationError(f"Expected {expected_val} val_ids, got {len(manifest.val_ids)}")

        # Check all records for active_actions are accounted for without fabricated or dropped records
        expected_all = {
            rid
            for rid, rec in catalog.items()
            if rec.action in active_actions
            and (rec.subject in train_subj_set or rec.subject in test_subj_set)
        }
        actual_all = train_side_ids | sets["test_ids"]
        if actual_all != expected_all:
            raise DataIsolationError(
                f"P03/X02: Manifest record union size {len(actual_all)} != catalog active records {len(expected_all)}"
            )


def build_split_manifest(
    config: ExperimentConfig,
    catalog: Optional[Mapping[str, RecordEntry]] = None,
    splits: Optional[Mapping[str, SubjectSplitSpec]] = None,
) -> SplitManifest:
    """Build or load a frozen SplitManifest deterministically from config."""
    cat = load_utd_catalog() if catalog is None else catalog
    if config.split_manifest_path is not None:
        loaded = SplitManifest.load_json(Path(config.split_manifest_path), catalog=cat)
        if loaded.split_id != config.split_id or loaded.label_rate != config.label_rate:
            raise DataIsolationError(
                f"Loaded split_manifest ({loaded.split_id}, rate={loaded.label_rate}) "
                f"does not match config ({config.split_id}, rate={config.label_rate})."
            )
        return loaded

    sp_map = load_leave_two_out_splits() if splits is None else splits
    if config.split_id not in sp_map:
        raise ValueError(f"Unknown split_id {config.split_id!r}")
    spec = sp_map[config.split_id]
    mapper = ClassLabelMapper.from_config(config)

    train_subj_set = set(spec.train_subjects)
    test_subj_set = set(spec.test_subjects)

    n_sup = config.label_rate // 5
    n_unlabel = 20 - n_sup
    n_val = 1

    rng = random.Random(config.split_seed)

    sup_ids: List[str] = []
    unlabel_ids: List[str] = []
    val_ids: List[str] = []
    idle_ids: List[str] = []
    test_ids: List[str] = []

    # Group records by action in deterministic sorted record_id order
    by_action_train: Dict[int, List[RecordEntry]] = {a: [] for a in mapper.selected_actions}
    for rid in sorted(cat.keys()):
        rec = cat[rid]
        if rec.action not in by_action_train:
            continue
        if rec.subject in train_subj_set:
            by_action_train[rec.action].append(rec)
        elif rec.subject in test_subj_set:
            test_ids.append(rid)

    use_author_fixed_5pct = (
        config.protocol in ("loose", "v0_reuse")
        and config.split_id == "s7_s8"
        and config.label_rate == 5
    )

    for action in mapper.selected_actions:
        cands = list(by_action_train[action])
        cands.sort(key=lambda r: (r.subject, r.trial, r.record_id))
        if len(cands) < n_sup + n_unlabel + n_val:
            raise DataIsolationError(
                f"Action {action} in split {config.split_id} has only {len(cands)} training records, "
                f"need {n_sup + n_unlabel + n_val}."
            )
        if use_author_fixed_5pct:
            fixed_sup = [r.record_id for r in cands if r.published_group == "label"]
            if len(fixed_sup) != 1:
                raise DataIsolationError(
                    f"Expected 1 published 5% label for action {action}, got {fixed_sup}"
                )
            rem = [r.record_id for r in cands if r.published_group != "label"]
            rng.shuffle(rem)
            sup_ids.extend(fixed_sup)
            unlabel_ids.extend(rem[:n_unlabel])
            val_ids.extend(rem[n_unlabel : n_unlabel + n_val])
            idle_ids.extend(rem[n_unlabel + n_val :])
        else:
            cand_ids = [r.record_id for r in cands]
            rng.shuffle(cand_ids)
            sup_ids.extend(cand_ids[:n_sup])
            unlabel_ids.extend(cand_ids[n_sup : n_sup + n_unlabel])
            val_ids.extend(cand_ids[n_sup + n_unlabel : n_sup + n_unlabel + n_val])
            idle_ids.extend(cand_ids[n_sup + n_unlabel + n_val :])

    manifest = SplitManifest(
        dataset=config.dataset,
        split_id=config.split_id,
        protocol=config.protocol,
        label_rate=config.label_rate,
        split_seed=config.split_seed,
        selected_actions=mapper.selected_actions,
        train_subjects=spec.train_subjects,
        test_subjects=spec.test_subjects,
        sup_train_ids=tuple(sup_ids),
        unlabel_pretrain_ids=tuple(unlabel_ids),
        val_ids=tuple(val_ids),
        idle_train_ids=tuple(idle_ids),
        test_ids=tuple(sorted(test_ids, key=lambda x: (cat[x].action, cat[x].subject, cat[x].trial))),
    )
    validate_split_manifest(manifest, cat, check_quotas=True)
    return manifest


def load_raw_arrays_by_ids(
    record_ids: Sequence[str],
    catalog: Mapping[str, RecordEntry],
    data_root: Path = UTD_DATA_ROOT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load raw IMU (N, 120, 6) and transposed Skeleton (N, 40, 20, 3) arrays by record_id (L02)."""
    if not record_ids:
        raise ValueError("record_ids must be non-empty")
    imu_list: List[np.ndarray] = []
    skel_list: List[np.ndarray] = []
    actions: List[int] = []

    for rid in record_ids:
        if rid not in catalog:
            raise KeyError(f"Unknown record_id: {rid}")
        rec = catalog[rid]
        imu_arr = np.load(data_root / rec.imu_rel_path, allow_pickle=False)
        skel_arr = np.load(data_root / rec.skeleton_rel_path, allow_pickle=False)
        if imu_arr.shape != (120, 6):
            raise ValueError(f"Unexpected IMU shape for {rid}: {imu_arr.shape}")
        if skel_arr.shape != (20, 3, 40):
            raise ValueError(f"Unexpected Skeleton shape for {rid}: {skel_arr.shape}")
        # Match V0 data_pre.py:250 swapaxes(1,3).swapaxes(2,3) -> (40, 20, 3) = (time, joints, xyz)
        skel_transposed = np.transpose(skel_arr, (2, 0, 1))
        imu_list.append(np.asarray(imu_arr, dtype=np.float64))
        skel_list.append(np.asarray(skel_transposed, dtype=np.float64))
        actions.append(rec.action)

    return (
        np.stack(imu_list, axis=0),
        np.stack(skel_list, axis=0),
        np.asarray(actions, dtype=np.int64),
    )


class UTDPairedDataset(Dataset):
    """Paired IMU + Skeleton dataset always returning (x_imu, x_skel, y, record_id) (L08)."""

    def __init__(
        self,
        imu: np.ndarray,
        skeleton: np.ndarray,
        labels: Sequence[int],
        record_ids: Sequence[str],
    ) -> None:
        n = len(record_ids)
        if imu.shape != (n, 120, 6):
            raise ValueError(f"Expected imu shape ({n}, 120, 6), got {imu.shape}")
        if skeleton.shape != (n, 40, 20, 3):
            raise ValueError(f"Expected skeleton shape ({n}, 40, 20, 3), got {skeleton.shape}")
        if len(labels) != n:
            raise ValueError(f"Expected {n} labels, got {len(labels)}")
        if len(set(record_ids)) != n:
            raise ValueError("Duplicate record_id passed to UTDPairedDataset.")

        self.imu = torch.as_tensor(np.asarray(imu, dtype=np.float32)).unsqueeze(1)  # (N, 1, 120, 6)
        self.skeleton = torch.as_tensor(np.asarray(skeleton, dtype=np.float32)).unsqueeze(1)  # (N, 1, 40, 20, 3)
        self.labels = torch.as_tensor(np.asarray(labels, dtype=np.int64), dtype=torch.long)
        self.record_ids: Tuple[str, ...] = tuple(str(r) for r in record_ids)

    def __len__(self) -> int:
        return len(self.record_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        return self.imu[idx], self.skeleton[idx], self.labels[idx], self.record_ids[idx]
