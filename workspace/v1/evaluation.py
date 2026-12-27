"""Unified evaluation, independent validation checkpoint selection (C), last-epoch (B), and diagnostic test peak (A) (Step 11)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .checkpoint import extract_clean_state_dict, save_pure_checkpoint
from .data import ClassLabelMapper, RecordEntry


# Official UTD-MHAD 1-based action names (Chen et al., ICIP 2015)
UTD_ACTION_NAMES: Dict[int, str] = {
    1: "swipe_left",
    2: "swipe_right",
    3: "wave",
    4: "clap",
    5: "throw",
    6: "arm_cross",
    7: "basketball_shoot",
    8: "draw_x",
    9: "draw_circle_cw",
    10: "draw_circle_ccw",
    11: "draw_triangle",
    12: "bowling",
    13: "boxing",
    14: "baseball_swing",
    15: "tennis_swing",
    16: "arm_curl",
    17: "tennis_serve",
    18: "push",
    19: "knock",
    20: "catch",
    21: "pickup_throw",
    22: "jog",
    23: "walk",
    24: "sit2stand",
    25: "stand2sit",
    26: "lunge",
    27: "squat",
}

# Paper Fig. 15(b) right-panel 10 actions (P01)
FIG15B_ACTION_IDS: Tuple[int, ...] = (1, 6, 8, 13, 15, 18, 21, 22, 24, 25)


def select_best_epoch_from_validation(val_top1_history: Sequence[float]) -> Tuple[int, float]:
    """
    Pure checkpoint selection function reading ONLY validation Top-1 accuracies (T07, Q01).

    Rules:
      - Maximizes validation sample-level Top-1 accuracy.
      - On exact ties, selects the EARLIEST 1-based epoch (strict '>' comparison).
      - Has zero access to test-set accuracies or predictions.
    """
    if not val_top1_history:
        raise ValueError("val_top1_history must be non-empty.")

    best_epoch = 1
    best_acc = float("-inf")
    for epoch_1based, raw_acc in enumerate(val_top1_history, start=1):
        acc = float(raw_acc)
        if not np.isfinite(acc):
            raise ValueError(f"Non-finite validation accuracy at epoch {epoch_1based}: {raw_acc}")
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch_1based
    return best_epoch, best_acc


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int,
) -> Dict[str, Any]:
    """
    Compute clearly named [0, 1] metrics and K x K confusion matrix from predictions (T08, P02).
    """
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError(f"Invalid y_true ({len(y_true)}) / y_pred ({len(y_pred)}) lengths.")
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.min() < 0 or yt.max() >= num_classes or yp.min() < 0 or yp.max() >= num_classes:
        raise ValueError("Class indices out of [0, num_classes) range.")

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)

    total = int(cm.sum())
    correct = int(np.trace(cm))
    top1_acc = float(correct) / float(total)

    labels_all = list(range(num_classes))
    per_class_f1_arr = f1_score(yt, yp, labels=labels_all, average=None, zero_division=0)
    macro_f1 = float(f1_score(yt, yp, labels=labels_all, average="macro", zero_division=0))

    row_sums = cm.sum(axis=1)
    per_class_recall: List[float] = []
    active_recalls: List[float] = []
    for c in range(num_classes):
        sup = int(row_sums[c])
        rec_c = (float(cm[c, c]) / float(sup)) if sup > 0 else 0.0
        per_class_recall.append(rec_c)
        if sup > 0:
            active_recalls.append(rec_c)

    equal_class_recall_all = float(np.mean(per_class_recall))
    equal_class_recall_active = float(np.mean(active_recalls)) if active_recalls else 0.0

    return {
        "num_samples": total,
        "num_correct": correct,
        "top1_acc": top1_acc,
        "macro_f1": macro_f1,
        "equal_class_recall": equal_class_recall_all,
        "active_class_recall": equal_class_recall_active,
        "per_class_f1": [float(x) for x in per_class_f1_arr],
        "per_class_recall": per_class_recall,
        "confusion_matrix": cm,
    }


def _infer_subject(record_id: str, catalog: Optional[Mapping[str, RecordEntry]]) -> str:
    if catalog is not None and record_id in catalog:
        return catalog[record_id].subject
    m = re.fullmatch(r"a\d+_(s\d+)_t\d+", record_id)
    return m.group(1) if m else "unknown"


def summarize_attention_by_action(
    sample_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Summarize raw beta_Attn, offline beta_QoM, and final guided beta per action (P01)."""
    grouped: Dict[int, List[Mapping[str, Any]]] = {}
    for row in sample_rows:
        act = int(row["action_id"])
        grouped.setdefault(act, []).append(row)

    per_action: Dict[str, Any] = {}
    for act in sorted(grouped.keys()):
        rows = grouped[act]
        name = UTD_ACTION_NAMES.get(act, f"action_{act}")
        acc = float(np.mean([float(r["correct"]) for r in rows]))
        per_action[str(act)] = {
            "action_id": act,
            "action_name": name,
            "count": len(rows),
            "accuracy": acc,
            "mean_beta_attn_imu": float(np.mean([float(r["beta_attn_imu"]) for r in rows])),
            "mean_beta_attn_skel": float(np.mean([float(r["beta_attn_skel"]) for r in rows])),
            "mean_beta_qom_imu": float(np.mean([float(r["beta_qom_imu"]) for r in rows])),
            "mean_beta_qom_skel": float(np.mean([float(r["beta_qom_skel"]) for r in rows])),
            "mean_beta_final_imu": float(np.mean([float(r["beta_final_imu"]) for r in rows])),
            "mean_beta_final_skel": float(np.mean([float(r["beta_final_skel"]) for r in rows])),
        }

    fig15b_subset = {
        UTD_ACTION_NAMES[a]: per_action[str(a)]
        for a in FIG15B_ACTION_IDS
        if str(a) in per_action
    }
    return {
        "all_actions": per_action,
        "fig15b_10_actions": fig15b_subset,
    }


@dataclass
class EvaluationBundle:
    """Complete epoch evaluation snapshot binding metrics, confusion matrix, and per-sample predictions (E05)."""

    epoch: int
    split_name: str
    loss: float
    metrics: Dict[str, Any]
    sample_predictions: List[Dict[str, Any]]
    attention_summary: Dict[str, Any]

    @property
    def top1_acc(self) -> float:
        return float(self.metrics["top1_acc"])

    @property
    def macro_f1(self) -> float:
        return float(self.metrics["macro_f1"])

    @property
    def equal_class_recall(self) -> float:
        return float(self.metrics["equal_class_recall"])

    @property
    def confusion_matrix(self) -> np.ndarray:
        return self.metrics["confusion_matrix"]

    def to_summary_dict(self, is_diagnostic_only: bool = False) -> Dict[str, Any]:
        return {
            "selected_epoch": self.epoch,
            "split_name": self.split_name,
            "is_diagnostic_only": bool(is_diagnostic_only),
            "loss": self.loss,
            "num_samples": int(self.metrics["num_samples"]),
            "num_correct": int(self.metrics["num_correct"]),
            "top1_acc": self.top1_acc,
            "macro_f1": self.macro_f1,
            "equal_class_recall": self.equal_class_recall,
            "active_class_recall": float(self.metrics["active_class_recall"]),
            "per_class_f1": list(self.metrics["per_class_f1"]),
            "per_class_recall": list(self.metrics["per_class_recall"]),
            "attention_summary": self.attention_summary,
        }


@torch.no_grad()
def evaluate_supervised_dataloader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    mapper: ClassLabelMapper,
    device: torch.device,
    epoch: int,
    split_name: str,
    catalog: Optional[Mapping[str, RecordEntry]] = None,
    default_modality_weights: Tuple[float, float] = (0.5, 0.5),
) -> EvaluationBundle:
    """Evaluate model in eval() mode and return deterministic record_id-sorted predictions & weights (E05, P01)."""
    model.eval()

    total_loss_sum = 0.0
    total_count = 0
    rows_unsorted: List[Dict[str, Any]] = []

    for x_imu, x_skel, labels, record_ids in loader:
        x_imu = x_imu.to(device=device, non_blocking=False)
        x_skel = x_skel.to(device=device, non_blocking=False)
        labels = labels.to(device=device, non_blocking=False)
        bsz = int(labels.size(0))

        outputs = model(x_imu, x_skel)
        if isinstance(outputs, tuple):
            logits, details = outputs[0], outputs[1]
        else:
            logits, details = outputs, {}

        loss = criterion(logits, labels)
        total_loss_sum += float(loss.detach().cpu().item()) * bsz
        total_count += bsz

        probs = torch.softmax(logits, dim=1)
        conf_vals, preds = probs.max(dim=1)

        y_true_np = labels.detach().cpu().numpy()
        y_pred_np = preds.detach().cpu().numpy()
        conf_np = conf_vals.detach().cpu().numpy()

        def _extract_pair(key: str, fallback: Tuple[float, float]) -> np.ndarray:
            if key in details and isinstance(details[key], torch.Tensor):
                arr = details[key].detach().cpu().numpy()
                if arr.shape == (bsz, 2):
                    return arr
            return np.tile(np.asarray(fallback, dtype=np.float64), (bsz, 1))

        scores_arr = _extract_pair("scores", (0.0, 0.0))
        b_attn_arr = _extract_pair("beta_attn", default_modality_weights)
        b_qom_arr = _extract_pair("beta_qom", default_modality_weights)
        b_final_arr = _extract_pair("beta_final", default_modality_weights)

        for i in range(bsz):
            rid = str(record_ids[i])
            yt_i = int(y_true_np[i])
            yp_i = int(y_pred_np[i])
            act_true = mapper.index_to_action(yt_i)
            act_pred = mapper.index_to_action(yp_i)
            rows_unsorted.append(
                {
                    "record_id": rid,
                    "subject": _infer_subject(rid, catalog),
                    "action_id": act_true,
                    "pred_action_id": act_pred,
                    "y_true": yt_i,
                    "y_pred": yp_i,
                    "correct": int(yt_i == yp_i),
                    "confidence": float(conf_np[i]),
                    "score_imu": float(scores_arr[i, 0]),
                    "score_skel": float(scores_arr[i, 1]),
                    "beta_attn_imu": float(b_attn_arr[i, 0]),
                    "beta_attn_skel": float(b_attn_arr[i, 1]),
                    "beta_qom_imu": float(b_qom_arr[i, 0]),
                    "beta_qom_skel": float(b_qom_arr[i, 1]),
                    "beta_final_imu": float(b_final_arr[i, 0]),
                    "beta_final_skel": float(b_final_arr[i, 1]),
                }
            )

    # Sort deterministically by record_id so order is invariant to loader batching / workers (L08)
    rows_sorted = sorted(rows_unsorted, key=lambda r: str(r["record_id"]))
    if len({r["record_id"] for r in rows_sorted}) != len(rows_sorted):
        raise ValueError(f"Duplicate record_id encountered while evaluating {split_name}.")

    metrics = compute_classification_metrics(
        y_true=[int(r["y_true"]) for r in rows_sorted],
        y_pred=[int(r["y_pred"]) for r in rows_sorted],
        num_classes=mapper.num_classes,
    )
    attn_summary = summarize_attention_by_action(rows_sorted)

    return EvaluationBundle(
        epoch=int(epoch),
        split_name=split_name,
        loss=total_loss_sum / float(total_count) if total_count > 0 else float("nan"),
        metrics=metrics,
        sample_predictions=rows_sorted,
        attention_summary=attn_summary,
    )


def write_confusion_csv(path: Path, cm: np.ndarray, mapper: ClassLabelMapper) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["true_action\\pred_action"] + [f"a{a}" for a in mapper.selected_actions]
    with path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for row_idx, act in enumerate(mapper.selected_actions):
            writer.writerow([f"a{act}"] + [int(x) for x in cm[row_idx]])


def write_predictions_csv(path: Path, sample_predictions: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "record_id",
        "subject",
        "action_id",
        "pred_action_id",
        "y_true",
        "y_pred",
        "correct",
        "confidence",
        "score_imu",
        "score_skel",
        "beta_attn_imu",
        "beta_attn_skel",
        "beta_qom_imu",
        "beta_qom_skel",
        "beta_final_imu",
        "beta_final_skel",
    ]
    with path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in sample_predictions:
            writer.writerow({k: row[k] for k in fieldnames})


class CheckpointSelectionTracker:
    """
    Manages epoch-by-epoch checkpoint selection:
      - Primary column C ('primary_val_selected_C'): independent validation highest Top-1, earliest epoch on ties.
      - Control column B ('last_epoch_B'): fixed final epoch checkpoint.
      - Diagnostic column A ('diagnostic_test_peak_A'): test-set peak across epochs (strictly diagnostic only).
    """

    def __init__(self) -> None:
        self.val_top1_history: List[float] = []
        self.test_top1_history: List[float] = []

        self.best_val_epoch: Optional[int] = None
        self.best_val_bundle: Optional[EvaluationBundle] = None
        self.best_val_test_bundle: Optional[EvaluationBundle] = None
        self.best_val_ckpt_sha256: Optional[str] = None

        self.last_epoch: Optional[int] = None
        self.last_val_bundle: Optional[EvaluationBundle] = None
        self.last_test_bundle: Optional[EvaluationBundle] = None
        self.last_ckpt_sha256: Optional[str] = None

        self.diag_peak_epoch: Optional[int] = None
        self.diag_peak_test_bundle: Optional[EvaluationBundle] = None

    def update(
        self,
        epoch: int,
        val_bundle: EvaluationBundle,
        test_bundle: EvaluationBundle,
        model: Optional[nn.Module] = None,
        best_val_ckpt_path: Optional[Path] = None,
    ) -> bool:
        """
        Update tracker after one epoch. Returns True iff validation accuracy achieved a new strict maximum.
        Selection of best_val_epoch depends EXCLUSIVELY on self.val_top1_history via select_best_epoch_from_validation.
        """
        if epoch != len(self.val_top1_history) + 1:
            raise ValueError(
                f"Tracker expects sequential 1-based epochs; expected {len(self.val_top1_history) + 1}, got {epoch}"
            )

        self.val_top1_history.append(val_bundle.top1_acc)
        self.test_top1_history.append(test_bundle.top1_acc)

        # Pure validation-only decision (T07)
        chosen_val_epoch, _ = select_best_epoch_from_validation(self.val_top1_history)
        is_new_val_best = chosen_val_epoch == epoch
        if is_new_val_best:
            self.best_val_epoch = epoch
            self.best_val_bundle = val_bundle
            self.best_val_test_bundle = test_bundle
            if model is not None and best_val_ckpt_path is not None:
                self.best_val_ckpt_sha256 = save_pure_checkpoint(
                    best_val_ckpt_path,
                    {
                        "format": "cosmo_v1_pure_state_dict",
                        "stage": "supervised",
                        "selection": "best_val_C",
                        "epoch": int(epoch),
                        "val_top1_acc": float(val_bundle.top1_acc),
                        "encoder": extract_clean_state_dict(model.encoder),  # type: ignore[arg-type]
                        "classifier": extract_clean_state_dict(model.classifier),  # type: ignore[arg-type]
                    },
                )

        # Diagnostic-only test peak tracking (never read by select_best_epoch_from_validation)
        if (
            self.diag_peak_test_bundle is None
            or test_bundle.top1_acc > self.diag_peak_test_bundle.top1_acc
        ):
            self.diag_peak_epoch = epoch
            self.diag_peak_test_bundle = test_bundle

        # Always refresh latest epoch for fixed last-epoch B
        self.last_epoch = epoch
        self.last_val_bundle = val_bundle
        self.last_test_bundle = test_bundle

        return is_new_val_best

    def save_last_checkpoint(self, model: nn.Module, last_ckpt_path: Path) -> str:
        if self.last_epoch is None or self.last_val_bundle is None:
            raise RuntimeError("Cannot save last checkpoint before at least 1 epoch.")
        self.last_ckpt_sha256 = save_pure_checkpoint(
            last_ckpt_path,
            {
                "format": "cosmo_v1_pure_state_dict",
                "stage": "supervised",
                "selection": "last_epoch_B",
                "epoch": int(self.last_epoch),
                "val_top1_acc": float(self.last_val_bundle.top1_acc),
                "encoder": extract_clean_state_dict(model.encoder),  # type: ignore[arg-type]
                "classifier": extract_clean_state_dict(model.classifier),  # type: ignore[arg-type]
            },
        )
        return self.last_ckpt_sha256

    def build_summary_and_export(
        self,
        artifacts_dir: Optional[Path] = None,
        mapper: Optional[ClassLabelMapper] = None,
        prefix: str = "",
    ) -> Dict[str, Any]:
        """Export bound confusion matrices & per-sample predictions for C, B, and diagnostic A (E05)."""
        if (
            self.best_val_bundle is None
            or self.best_val_test_bundle is None
            or self.last_val_bundle is None
            or self.last_test_bundle is None
            or self.diag_peak_test_bundle is None
        ):
            raise RuntimeError("Tracker incomplete; run at least 1 epoch before exporting.")

        p_tag = f"{prefix}_" if prefix else ""
        if artifacts_dir is not None and mapper is not None:
            for tag, bundle in [
                ("best_val_C", self.best_val_test_bundle),
                ("last_B", self.last_test_bundle),
                ("diag_test_peak_A", self.diag_peak_test_bundle),
            ]:
                cm = bundle.confusion_matrix
                # E05 integrity assertion: diagonal trace / total == recorded top1_acc
                cm_acc = float(np.trace(cm)) / float(cm.sum())
                if abs(cm_acc - bundle.top1_acc) > 1e-12:
                    raise RuntimeError(
                        f"E05 mismatch for {tag}: confusion trace acc {cm_acc} != bundle acc {bundle.top1_acc}"
                    )
                write_confusion_csv(artifacts_dir / f"{p_tag}confusion_{tag}.csv", cm, mapper)
                write_predictions_csv(
                    artifacts_dir / f"{p_tag}predictions_{tag}.csv", bundle.sample_predictions
                )

        return {
            "primary_metric_rule": "independent_val_top1_max_tie_earliest_epoch",
            "selected_val_epoch_C": int(self.best_val_epoch or 1),
            "selected_val_top1_acc_C": float(self.best_val_bundle.top1_acc),
            "last_epoch_B": int(self.last_epoch or 1),
            "diagnostic_test_peak_epoch_A": int(self.diag_peak_epoch or 1),
            "best_val_ckpt_sha256": self.best_val_ckpt_sha256,
            "last_ckpt_sha256": self.last_ckpt_sha256,
            "primary_val_selected_C": self.best_val_test_bundle.to_summary_dict(
                is_diagnostic_only=False
            ),
            "last_epoch_B_result": self.last_test_bundle.to_summary_dict(
                is_diagnostic_only=False
            ),
            "diagnostic_test_peak_A": self.diag_peak_test_bundle.to_summary_dict(
                is_diagnostic_only=True
            ),
        }


def aggregate_multi_trial_summaries(
    trial_summaries: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Aggregate independent multi-run (e.g. 5-run) results using arithmetic mean and std without cherry-picking (P02, T07).
    """
    if not trial_summaries:
        raise ValueError("trial_summaries must be non-empty.")

    def _agg_column(col_key: str, is_diag: bool) -> Dict[str, Any]:
        cols = [s[col_key] for s in trial_summaries]
        out: Dict[str, Any] = {
            "num_trials": len(cols),
            "is_diagnostic_only": is_diag,
            "selected_epochs": [int(c["selected_epoch"]) for c in cols],
        }
        for metric_name in ("top1_acc", "macro_f1", "equal_class_recall"):
            vals = np.asarray([float(c[metric_name]) for c in cols], dtype=np.float64)
            out[metric_name] = {
                "values": [float(v) for v in vals],
                "mean": float(np.mean(vals)),
                "std_pop_ddof0": float(np.std(vals, ddof=0)),
                "std_sample_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        return out

    return {
        "aggregation_rule": "all_runs_arithmetic_mean_and_std_no_single_run_cherry_picking",
        "num_trials": len(trial_summaries),
        "primary_val_selected_C": _agg_column("primary_val_selected_C", is_diag=False),
        "last_epoch_B_result": _agg_column("last_epoch_B_result", is_diag=False),
        "diagnostic_test_peak_A": _agg_column("diagnostic_test_peak_A", is_diag=True),
    }
