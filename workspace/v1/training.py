"""Stage 2 / supervised training control: true alternating freeze, finetune routing, and T_iter boundaries (Step 10)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .config import VALID_SUP_TRAIN_MODES, ExperimentConfig
from .contrastive import TailSafeBatchSampler, compute_scheduled_lr


def safe_topk_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    topk: Tuple[int, ...] = (1,),
) -> Tuple[float, ...]:
    """
    Compute top-k accuracy in [0, 1] proportion with maxk safely clamped to num_classes (C03, T08).
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits (B, K), got {tuple(logits.shape)}")
    bsz, num_classes = logits.shape
    if targets.shape != (bsz,):
        raise ValueError(f"Target shape {tuple(targets.shape)} != ({bsz},)")
    if bsz == 0:
        return tuple(0.0 for _ in topk)

    with torch.no_grad():
        clamped_ks = tuple(min(max(1, int(k)), num_classes) for k in topk)
        maxk = max(clamped_ks)
        _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
        pred_t = pred.t()  # (maxk, B)
        correct = pred_t.eq(targets.view(1, -1).expand_as(pred_t))

        results: List[float] = []
        for eff_k in clamped_ks:
            correct_k = float(correct[:eff_k].reshape(-1).float().sum().item())
            results.append(correct_k / float(bsz))
        return tuple(results)


def resolve_supervised_phase(
    epoch: int,
    sup_train_mode: str = "iterative",
    iterative_epochs: int = 5,
) -> str:
    """
    Determine active parameter phase for 1-based epoch (T03, T04, T05, B03).

    Returns:
      - 'joint' when sup_train_mode == 'finetune' or iterative_epochs == 0 (no modulo executed!)
      - 'encoder' for epochs 1..T, 2T+1..3T, ...
      - 'classifier' for epochs T+1..2T, 3T+1..4T, ...
    """
    if epoch < 1:
        raise ValueError(f"Epoch must be 1-based (>= 1), got {epoch}")
    if sup_train_mode not in VALID_SUP_TRAIN_MODES:
        raise ValueError(f"Invalid sup_train_mode {sup_train_mode!r}")
    if iterative_epochs < 0:
        raise ValueError(f"T04: iterative_epochs must be >= 0, got {iterative_epochs}")

    if sup_train_mode == "finetune" or iterative_epochs == 0:
        return "joint"

    segment_index = (int(epoch) - 1) // int(iterative_epochs)
    return "encoder" if (segment_index % 2 == 0) else "classifier"


def set_module_trainable(module: nn.Module, trainable: bool) -> None:
    """Set train/eval mode (freezing BN running stats & Dropout) and toggle requires_grad (T01)."""
    module.train(trainable)
    for param in module.parameters():
        param.requires_grad_(trainable)


def module_state_sha256(module: nn.Module) -> str:
    """Deterministic SHA-256 over all parameter tensors and buffers (including BN running stats)."""
    h = hashlib.sha256()
    state = module.state_dict()
    for key in sorted(state.keys()):
        tensor = state[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("ascii"))
        h.update(str(tensor.dtype).encode("ascii"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


@dataclass
class SupervisedOptimizerBundle:
    """Independent encoder & classifier SGD optimizers preventing momentum/weight-decay bleed on frozen side (T01)."""

    encoder_optimizer: optim.Optimizer
    classifier_optimizer: optim.Optimizer
    v0_joint_optimizer: Optional[optim.Optimizer] = None


def build_supervised_optimizers(
    encoder: nn.Module,
    classifier: nn.Module,
    config: ExperimentConfig,
) -> SupervisedOptimizerBundle:
    """Construct independent SGD optimizers with paper §5.3.3 lr=0.001 (T01, T02, B05)."""
    enc_lr = float(config.encoder_lr if config.encoder_lr is not None else config.sup_lr)
    clf_lr = float(config.sup_lr)

    enc_params = list(encoder.parameters())
    clf_params = list(classifier.parameters())
    if not enc_params:
        raise ValueError("Encoder has zero parameters.")
    if not clf_params:
        raise ValueError("Classifier has zero parameters.")

    enc_opt = optim.SGD(
        enc_params,
        lr=enc_lr,
        momentum=float(config.momentum),
        weight_decay=float(config.weight_decay),
    )
    clf_opt = optim.SGD(
        clf_params,
        lr=clf_lr,
        momentum=float(config.momentum),
        weight_decay=float(config.weight_decay),
    )

    v0_joint: Optional[optim.Optimizer] = None
    if config.sup_train_mode == "v0_mode_switch":
        v0_joint = optim.SGD(
            [
                {"params": enc_params, "lr": enc_lr},
                {"params": clf_params, "lr": clf_lr},
            ],
            momentum=float(config.momentum),
            weight_decay=float(config.weight_decay),
        )

    return SupervisedOptimizerBundle(
        encoder_optimizer=enc_opt,
        classifier_optimizer=clf_opt,
        v0_joint_optimizer=v0_joint,
    )


def apply_supervised_lr_schedule(
    optimizers: SupervisedOptimizerBundle,
    config: ExperimentConfig,
    epoch: int,
) -> Tuple[float, float]:
    """Update encoder and classifier LRs according to L09 ('constant' V1) or V2-Budget ('step')."""
    base_enc_lr = float(config.encoder_lr if config.encoder_lr is not None else config.sup_lr)
    base_clf_lr = float(config.sup_lr)

    enc_lr_now = compute_scheduled_lr(
        base_lr=base_enc_lr,
        epoch=epoch,
        schedule=config.lr_schedule,
        decay_epochs=(350, 400, 450),
        decay_rate=config.lr_decay_rate,
    )
    clf_lr_now = compute_scheduled_lr(
        base_lr=base_clf_lr,
        epoch=epoch,
        schedule=config.lr_schedule,
        decay_epochs=(350, 400, 450),
        decay_rate=config.lr_decay_rate,
    )

    for pg in optimizers.encoder_optimizer.param_groups:
        pg["lr"] = enc_lr_now
    for pg in optimizers.classifier_optimizer.param_groups:
        pg["lr"] = clf_lr_now
    if optimizers.v0_joint_optimizer is not None:
        optimizers.v0_joint_optimizer.param_groups[0]["lr"] = enc_lr_now
        optimizers.v0_joint_optimizer.param_groups[1]["lr"] = clf_lr_now

    return enc_lr_now, clf_lr_now


def run_supervised_epoch(
    model: nn.Module,
    loader: DataLoader,
    sampler: TailSafeBatchSampler,
    criterion: nn.Module,
    optimizers: SupervisedOptimizerBundle,
    config: ExperimentConfig,
    epoch: int,
    device: torch.device,
    verify_freeze_hash: bool = True,
    *,
    objective: Optional[Callable[..., Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> Dict[str, Any]:
    """
    Execute one supervised epoch under 'iterative' (true freeze, T01), 'finetune' (joint, T03/T04),
    or 'v0_mode_switch' (V3-2b control).
    """
    if not hasattr(model, "encoder") or not hasattr(model, "classifier"):
        raise TypeError("Supervised model must expose '.encoder' and '.classifier' submodules.")
    encoder: nn.Module = model.encoder  # type: ignore[assignment]
    classifier: nn.Module = model.classifier  # type: ignore[assignment]

    sampler.set_epoch(epoch)
    enc_lr_now, clf_lr_now = apply_supervised_lr_schedule(optimizers, config, epoch)
    phase = resolve_supervised_phase(
        epoch=epoch,
        sup_train_mode=str(config.sup_train_mode),
        iterative_epochs=int(config.iterative_epochs or 0),
    )

    frozen_module: Optional[nn.Module] = None
    frozen_name: Optional[str] = None
    frozen_hash_before: Optional[str] = None

    if config.sup_train_mode == "v0_mode_switch" and phase != "joint":
        # V3-2b diagnostic control only: V0 toggled train()/eval() without freezing requires_grad
        for p in model.parameters():
            p.requires_grad_(True)
        if phase == "encoder":
            encoder.train(True)
            classifier.train(False)
        else:
            encoder.train(False)
            classifier.train(True)
    elif phase == "joint":
        set_module_trainable(encoder, True)
        set_module_trainable(classifier, True)
    elif phase == "encoder":
        set_module_trainable(encoder, True)
        set_module_trainable(classifier, False)
        frozen_module = classifier
        frozen_name = "classifier"
        if verify_freeze_hash:
            frozen_hash_before = module_state_sha256(classifier)
    elif phase == "classifier":
        set_module_trainable(encoder, False)
        set_module_trainable(classifier, True)
        frozen_module = encoder
        frozen_name = "encoder"
        if verify_freeze_hash:
            frozen_hash_before = module_state_sha256(encoder)
    else:
        raise RuntimeError(f"Unexpected phase {phase!r}")

    total_loss_sum = 0.0
    total_correct_sum = 0.0
    total_samples = 0
    batch_sizes: List[int] = []

    for x_imu, x_skel, labels, _record_ids in loader:
        x_imu = x_imu.to(device=device, non_blocking=False)
        x_skel = x_skel.to(device=device, non_blocking=False)
        labels = labels.to(device=device, non_blocking=False)
        bsz = int(labels.size(0))
        batch_sizes.append(bsz)

        if objective is None:
            outputs = model(x_imu, x_skel)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            loss = criterion(logits, labels)
        else:
            # 扩展仍复用原有优化器、冻结检查和更新次数，准确率记录完整输入。
            logits, loss = objective(model, x_imu, x_skel, labels, criterion)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite supervised training loss at epoch {epoch}.")

        top1 = safe_topk_accuracy(logits, labels, topk=(1,))[0]
        total_loss_sum += float(loss.detach().cpu().item()) * bsz
        total_correct_sum += top1 * bsz
        total_samples += bsz

        if config.sup_train_mode == "v0_mode_switch" and optimizers.v0_joint_optimizer is not None:
            optimizers.v0_joint_optimizer.zero_grad()
            loss.backward()
            optimizers.v0_joint_optimizer.step()
        elif phase == "joint":
            optimizers.encoder_optimizer.zero_grad()
            optimizers.classifier_optimizer.zero_grad()
            loss.backward()
            optimizers.encoder_optimizer.step()
            optimizers.classifier_optimizer.step()
        elif phase == "encoder":
            optimizers.encoder_optimizer.zero_grad()
            loss.backward()
            optimizers.encoder_optimizer.step()
        elif phase == "classifier":
            optimizers.classifier_optimizer.zero_grad()
            loss.backward()
            optimizers.classifier_optimizer.step()

    frozen_unchanged = True
    if verify_freeze_hash and frozen_module is not None and frozen_hash_before is not None:
        frozen_hash_after = module_state_sha256(frozen_module)
        frozen_unchanged = frozen_hash_after == frozen_hash_before
        if not frozen_unchanged:
            raise RuntimeError(
                f"T01 violation: frozen {frozen_name} state changed during {phase} phase at epoch {epoch}!"
            )

    return {
        "epoch": epoch,
        "phase": phase,
        "frozen_side": frozen_name,
        "frozen_side_unchanged": frozen_unchanged,
        "encoder_lr": enc_lr_now,
        "classifier_lr": clf_lr_now,
        "num_steps": len(batch_sizes),
        "batch_sizes": batch_sizes,
        "num_samples": total_samples,
        "train_loss": total_loss_sum / float(total_samples) if total_samples > 0 else float("nan"),
        "train_top1_acc": total_correct_sum / float(total_samples) if total_samples > 0 else 0.0,
    }
