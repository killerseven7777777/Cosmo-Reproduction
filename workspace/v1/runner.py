"""Unified experiment runner and CLI entrypoint for all 6 Table-2 UTD methods (Step 12)."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .checkpoint import (
    Stage1Manifest,
    load_clean_state_dict,
    load_pure_checkpoint,
    save_pure_checkpoint,
    save_stage1_checkpoint_bundle,
    verify_and_load_stage1_checkpoint,
)
from .config import (
    CANONICAL_METHODS,
    TWO_STAGE_METHODS,
    ExperimentConfig,
    RunLayout,
    prepare_run_directory,
)
from .contrastive import (
    ContrastiveFusionLoss,
    FusionWeightSampler,
    build_paired_dataloader,
    run_pretrain_epoch,
)
from .data import (
    ClassLabelMapper,
    RecordEntry,
    SplitManifest,
    UTDPairedDataset,
    build_split_manifest,
    load_utd_catalog,
    validate_split_manifest,
)
from .evaluation import (
    CheckpointSelectionTracker,
    evaluate_supervised_dataloader,
)
from .models.backbones import FusionAugmentationModule
from .models.methods import build_stage1_model, build_supervised_model
from .normalization import NormalizationStats, build_normalized_datasets
from .provenance import get_code_version
from .qom import QoMReport, estimate_dataset_qom
from .training import build_supervised_optimizers, run_supervised_epoch


class StructuredRunLogger:
    """Zero-external-dependency structured file + optional stdout logger (L01)."""

    def __init__(self, log_path: Path, echo_stdout: bool = False) -> None:
        self.log_path = log_path
        self.echo_stdout = echo_stdout
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def info(self, message: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"[{ts}] INFO {message}"
        with self.log_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
        if self.echo_stdout:
            print(line)

    def error(self, message: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"[{ts}] ERROR {message}"
        with self.log_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
        if self.echo_stdout:
            print(line, file=sys.stderr)


def _write_epoch_records(
    jsonl_path: Path,
    csv_path: Path,
    records: Sequence[Mapping[str, Any]],
) -> None:
    if not records:
        return
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as jf:
        for rec in records:
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    scalar_keys = [
        k
        for k, v in records[0].items()
        if isinstance(v, (int, float, str, bool)) or v is None
    ]
    with csv_path.open("w", encoding="utf-8", newline="\n") as cf:
        writer = csv.DictWriter(cf, fieldnames=scalar_keys)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k) for k in scalar_keys})


def _resolve_runtime_data(
    config: ExperimentConfig,
    catalog: Optional[Mapping[str, RecordEntry]],
    split_manifest: Optional[SplitManifest],
    norm_stats: Optional[NormalizationStats],
    datasets: Optional[Mapping[str, UTDPairedDataset]],
    include_pretrain: bool,
    include_supervised: bool,
) -> Tuple[
    Mapping[str, RecordEntry],
    SplitManifest,
    NormalizationStats,
    Dict[str, UTDPairedDataset],
]:
    if datasets is not None and split_manifest is not None and norm_stats is not None:
        cat = {} if catalog is None else catalog
        if cat:
            validate_split_manifest(split_manifest, cat, check_quotas=False)
        # Always check record-level mutual exclusion even on synthetic mini-catalogs
        parts = [
            set(split_manifest.sup_train_ids),
            set(split_manifest.unlabel_pretrain_ids),
            set(split_manifest.val_ids),
            set(split_manifest.idle_train_ids),
            set(split_manifest.test_ids),
        ]
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                if parts[i] & parts[j]:
                    raise ValueError("Overlapping record_ids in custom split_manifest.")
        if norm_stats.norm_mode == "train_only":
            if set(norm_stats.fit_record_ids) & (set(split_manifest.val_ids) | set(split_manifest.test_ids)):
                raise ValueError("T06: train_only fit_record_ids overlap with val or test.")
        return cat, split_manifest, norm_stats, dict(datasets)

    cat_real = load_utd_catalog() if catalog is None else catalog
    manifest_real = (
        build_split_manifest(config, catalog=cat_real)
        if split_manifest is None
        else split_manifest
    )
    validate_split_manifest(manifest_real, cat_real, check_quotas=True)
    stats_real, dsets_real, _ = build_normalized_datasets(
        config=config,
        manifest=manifest_real,
        catalog=cat_real,
        norm_stats=norm_stats,
        include_pretrain=include_pretrain,
        include_supervised=include_supervised,
    )
    return cat_real, manifest_real, stats_real, dsets_real


def run_stage1_pretrain(
    config: ExperimentConfig,
    output_root: Optional[Path] = None,
    enforce_workspace_boundary: bool = True,
    catalog: Optional[Mapping[str, RecordEntry]] = None,
    split_manifest: Optional[SplitManifest] = None,
    norm_stats: Optional[NormalizationStats] = None,
    datasets: Optional[Mapping[str, UTDPairedDataset]] = None,
    qom_options: Optional[Mapping[str, Any]] = None,
    max_steps_per_epoch: Optional[int] = None,
    echo_stdout: bool = False,
) -> Dict[str, Any]:
    """Run Stage 1 contrastive pretraining for 'cosmo' or 'cmc' and emit verified checkpoint bundle."""
    if config.stage != "pretrain" or config.method not in TWO_STAGE_METHODS:
        raise ValueError(
            f"run_stage1_pretrain requires stage='pretrain' and method in {TWO_STAGE_METHODS}, "
            f"got ({config.stage!r}, {config.method!r})."
        )

    layout = prepare_run_directory(
        config=config,
        output_root=output_root,
        enforce_workspace_boundary=enforce_workspace_boundary,
    )
    logger = StructuredRunLogger(layout.log_path, echo_stdout=echo_stdout)
    t_start = time.time()

    try:
        logger.info(f"Starting Stage 1 pretrain: run_id={config.run_id()}")
        _cat, manifest, stats, dsets = _resolve_runtime_data(
            config=config,
            catalog=catalog,
            split_manifest=split_manifest,
            norm_stats=norm_stats,
            datasets=datasets,
            include_pretrain=True,
            include_supervised=False,
        )
        manifest.save_json(layout.split_manifest_path)
        stats.save_json(layout.norm_stats_path)

        unlabel_ds = dsets["unlabel_pretrain"]
        device = torch.device(config.device)

        loader, sampler = build_paired_dataloader(
            dataset=unlabel_ds,
            batch_size=config.pretrain_batch_size,
            training=True,
            tail_strategy=config.tail_strategy,
            shuffle_seed=config.shuffle_seed,
            num_workers=config.num_workers,
        )

        model = build_stage1_model(config).to(device)
        criterion = ContrastiveFusionLoss(
            temperature=config.temperature, reduction=config.loss_reduction
        ).to(device)
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.pretrain_lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )

        fuser: Optional[FusionAugmentationModule] = None
        weight_sampler: Optional[FusionWeightSampler] = None
        if config.method == "cosmo":
            fuser = FusionAugmentationModule(
                num_positive=int(config.num_positive or 9),
                weight_range=config.weight_range,
            ).to(device)
            weight_sampler = FusionWeightSampler(
                scheme=str(config.weight_scheme),
                num_positive=int(config.num_positive or 9),
                weight_range=config.weight_range,
                jitter_radius=config.jitter_radius,
                weight_seed=config.weight_seed,
            )

        epoch_records: List[Dict[str, Any]] = []
        for epoch in range(1, config.pretrain_epochs + 1):
            if max_steps_per_epoch is None:
                ep_rec = run_pretrain_epoch(
                    model=model,
                    loader=loader,
                    sampler=sampler,
                    criterion=criterion,
                    optimizer=optimizer,
                    config=config,
                    epoch=epoch,
                    device=device,
                    fuser=fuser,
                    weight_sampler=weight_sampler,
                )
            else:
                # Step-capped diagnostic/smoke hook while exercising exact model/loss/optimizer code
                model.train()
                sampler.set_epoch(epoch)
                step_losses: List[float] = []
                b_sizes: List[int] = []
                seen_ids: List[str] = []
                for step_i, (x_imu, x_skel, _y, rids) in enumerate(loader):
                    if step_i >= int(max_steps_per_epoch):
                        break
                    x_imu = x_imu.to(device)
                    x_skel = x_skel.to(device)
                    bsz = int(x_imu.size(0))
                    b_sizes.append(bsz)
                    seen_ids.extend(str(r) for r in rids)
                    r1, r2 = model(x_imu, x_skel)
                    if config.method == "cosmo":
                        assert fuser is not None and weight_sampler is not None
                        w = weight_sampler.sample(bsz, device=device, dtype=r1.dtype)
                        views = fuser(r1, r2, w)
                    else:
                        from .contrastive import build_cmc_two_views
                        views = build_cmc_two_views(r1, r2, num_positive=2)
                    loss = criterion(views)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    step_losses.append(float(loss.detach().cpu().item()))
                ep_rec = {
                    "epoch": epoch,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "num_steps": len(b_sizes),
                    "batch_sizes": b_sizes,
                    "num_samples_seen": sum(b_sizes),
                    "num_unique_records": len(set(seen_ids)),
                    "mean_batch_loss": float(sum(step_losses) / max(1, len(step_losses))),
                    "sample_weighted_loss": float(
                        sum(l * b for l, b in zip(step_losses, b_sizes)) / max(1, sum(b_sizes))
                    ),
                    "non_finite_steps": 0,
                }

            epoch_records.append(ep_rec)
            logger.info(
                f"Stage1 Epoch {epoch}/{config.pretrain_epochs}: "
                f"steps={ep_rec['num_steps']} loss={ep_rec['sample_weighted_loss']:.4f}"
            )
            if config.save_periodic_freq > 0 and (epoch % config.save_periodic_freq == 0):
                save_pure_checkpoint(
                    layout.checkpoints_dir / f"stage1_epoch_{epoch}.pth",
                    {
                        "format": "cosmo_v1_pure_state_dict",
                        "stage": "pretrain",
                        "method": config.method,
                        "epoch": epoch,
                        "encoder": {k: v.detach().cpu() for k, v in model.encoder.state_dict().items()},
                    },
                )

        _write_epoch_records(layout.metrics_jsonl_path, layout.metrics_csv_path, epoch_records)

        # Offline cloud QoM estimation on unlabeled pretrain dataset only (D01)
        beta_qom: Optional[Tuple[float, float]] = None
        qom_report: Optional[QoMReport] = None
        if config.method == "cosmo":
            qom_kw = dict(qom_options) if qom_options is not None else {}
            forbidden_ids = tuple(manifest.val_ids) + tuple(manifest.test_ids)
            qom_report = estimate_dataset_qom(
                unlabel_dataset=unlabel_ds,
                qom_space=config.qom_space,
                num_classes=config.num_classes,
                seed=config.seed,
                forbidden_record_ids=forbidden_ids,
                encoder=model.encoder,
                device=device,
                **qom_kw,
            )
            qom_report.save_json(layout.qom_report_path)
            beta_qom = qom_report.beta_qom
            logger.info(
                f"Computed offline QoM ({config.qom_space}): beta_qom={beta_qom}"
            )

        stage1_ckpt_path = layout.checkpoints_dir / "stage1_last.pth"
        s1_manifest: Stage1Manifest = save_stage1_checkpoint_bundle(
            ckpt_path=stage1_ckpt_path,
            encoder=model.encoder,
            projection_heads=model.projection_heads,
            config=config,
            split_manifest=manifest,
            norm_stats=stats,
            epochs_completed=config.pretrain_epochs,
            beta_qom=beta_qom,
            qom_space=config.qom_space if config.method == "cosmo" else None,
            canonical_manifest_path=layout.stage1_manifest_path,
        )

        elapsed = time.time() - t_start
        summary = {
            "run_id": config.run_id(),
            "method": config.method,
            "stage": "pretrain",
            "status": "completed",
            "elapsed_sec": elapsed,
            "code_version": get_code_version(),
            "seeds": {
                "seed": config.seed,
                "split_seed": config.split_seed,
                "init_seed": config.init_seed,
                "shuffle_seed": config.shuffle_seed,
                "weight_seed": config.weight_seed,
            },
            "stage1_ckpt_path": str(stage1_ckpt_path),
            "stage1_manifest_path": str(layout.stage1_manifest_path),
            "ckpt_sha256": s1_manifest.ckpt_sha256,
            "beta_qom": list(beta_qom) if beta_qom is not None else None,
            "qom_space": config.qom_space if config.method == "cosmo" else None,
            "final_epoch": epoch_records[-1] if epoch_records else None,
        }
        with layout.summary_json_path.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        logger.info(f"Stage 1 completed cleanly: ckpt={stage1_ckpt_path}")
        return {
            "layout": layout,
            "summary": summary,
            "stage1_ckpt_path": stage1_ckpt_path,
            "stage1_manifest": s1_manifest,
            "qom_report": qom_report,
        }
    except Exception as exc:
        logger.error(f"Stage 1 failed with {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        raise


def run_supervised_experiment(
    config: ExperimentConfig,
    output_root: Optional[Path] = None,
    enforce_workspace_boundary: bool = True,
    catalog: Optional[Mapping[str, RecordEntry]] = None,
    split_manifest: Optional[SplitManifest] = None,
    norm_stats: Optional[NormalizationStats] = None,
    datasets: Optional[Mapping[str, UTDPairedDataset]] = None,
    qom_options: Optional[Mapping[str, Any]] = None,
    echo_stdout: bool = False,
) -> Dict[str, Any]:
    """Run supervised training & evaluation for any of the 6 Table-2 UTD methods."""
    if config.stage != "supervised" or config.method not in CANONICAL_METHODS:
        raise ValueError(
            f"run_supervised_experiment requires stage='supervised' and method in {CANONICAL_METHODS}, "
            f"got ({config.stage!r}, {config.method!r})."
        )

    layout = prepare_run_directory(
        config=config,
        output_root=output_root,
        enforce_workspace_boundary=enforce_workspace_boundary,
    )
    logger = StructuredRunLogger(layout.log_path, echo_stdout=echo_stdout)
    t_start = time.time()

    try:
        logger.info(f"Starting supervised experiment: method={config.method} run_id={config.run_id()}")
        need_unlabel = config.method == "cosmo" and int(config.guide_flag or 0) == 1
        cat, manifest, stats, dsets = _resolve_runtime_data(
            config=config,
            catalog=catalog,
            split_manifest=split_manifest,
            norm_stats=norm_stats,
            datasets=datasets,
            include_pretrain=need_unlabel,
            include_supervised=True,
        )
        manifest.save_json(layout.split_manifest_path)
        stats.save_json(layout.norm_stats_path)

        mapper = ClassLabelMapper(manifest.selected_actions)
        device = torch.device(config.device)

        sup_loader, sup_sampler = build_paired_dataloader(
            dataset=dsets["sup_train"],
            batch_size=config.sup_batch_size,
            training=True,
            tail_strategy=config.tail_strategy,
            shuffle_seed=config.shuffle_seed,
            num_workers=config.num_workers,
        )
        # Evaluation loaders always use shuffle=False (L08)
        val_loader = DataLoader(
            dsets["val"],
            batch_size=config.sup_batch_size,
            shuffle=False,
            num_workers=config.num_workers,
        )
        test_loader = DataLoader(
            dsets["test"],
            batch_size=config.sup_batch_size,
            shuffle=False,
            num_workers=config.num_workers,
        )

        # Build supervised model (seeded with init_seed)
        placeholder_qom = (0.5, 0.5) if (config.method == "cosmo" and config.guide_flag == 1) else None
        model = build_supervised_model(config, beta_qom=placeholder_qom)

        # For two-stage methods ('cmc', 'cosmo'), verify & load Stage 1 checkpoint (R10, C08)
        loaded_s1_manifest: Optional[Stage1Manifest] = None
        beta_qom: Optional[Tuple[float, float]] = None
        qom_report: Optional[QoMReport] = None

        if config.method in TWO_STAGE_METHODS:
            loaded_s1_manifest, _ = verify_and_load_stage1_checkpoint(
                ckpt_path_str=config.stage1_ckpt_path,
                encoder=model.encoder,  # type: ignore[arg-type]
                expected_config=config,
                expected_split=manifest,
                expected_norm=stats,
            )
            logger.info(
                f"Verified Stage 1 checkpoint: sha256={loaded_s1_manifest.ckpt_sha256}"
            )

            if config.method == "cosmo" and config.guide_flag == 1:
                if (
                    loaded_s1_manifest.beta_qom is not None
                    and loaded_s1_manifest.qom_space == config.qom_space
                ):
                    beta_qom = loaded_s1_manifest.beta_qom
                    logger.info(
                        f"Using Stage 1 precomputed QoM ({config.qom_space}): beta_qom={beta_qom}"
                    )
                else:
                    qom_kw = dict(qom_options) if qom_options is not None else {}
                    forbidden_ids = tuple(manifest.val_ids) + tuple(manifest.test_ids)
                    qom_report = estimate_dataset_qom(
                        unlabel_dataset=dsets["unlabel_pretrain"],
                        qom_space=config.qom_space,
                        num_classes=config.num_classes,
                        seed=config.seed,
                        forbidden_record_ids=forbidden_ids,
                        encoder=model.encoder.to(device),  # type: ignore[union-attr]
                        device=device,
                        **qom_kw,
                    )
                    qom_report.save_json(layout.qom_report_path)
                    beta_qom = qom_report.beta_qom
                    logger.info(
                        f"Computed Stage 2 offline QoM ({config.qom_space}): beta_qom={beta_qom}"
                    )
                model.classifier.set_beta_qom(beta_qom)  # type: ignore[operator]

        model = model.to(device)
        criterion = nn.CrossEntropyLoss().to(device)
        optimizers = build_supervised_optimizers(
            encoder=model.encoder,  # type: ignore[arg-type]
            classifier=model.classifier,  # type: ignore[arg-type]
            config=config,
        )

        best_val_ckpt_path = layout.checkpoints_dir / "best_val.pth"
        last_ckpt_path = layout.checkpoints_dir / "last.pth"
        tracker = CheckpointSelectionTracker()
        epoch_records: List[Dict[str, Any]] = []
        snapshots: Dict[str, Any] = {}

        default_weights = (
            (1.0, 0.0)
            if config.method == "imu_only"
            else (0.0, 1.0)
            if config.method == "skeleton_only"
            else (0.5, 0.5)
        )

        for epoch in range(1, config.sup_epochs + 1):
            train_rec = run_supervised_epoch(
                model=model,
                loader=sup_loader,
                sampler=sup_sampler,
                criterion=criterion,
                optimizers=optimizers,
                config=config,
                epoch=epoch,
                device=device,
                verify_freeze_hash=True,
            )

            val_bundle = evaluate_supervised_dataloader(
                model=model,
                loader=val_loader,
                criterion=criterion,
                mapper=mapper,
                device=device,
                epoch=epoch,
                split_name="val",
                catalog=cat if cat else None,
                default_modality_weights=default_weights,
            )
            test_bundle = evaluate_supervised_dataloader(
                model=model,
                loader=test_loader,
                criterion=criterion,
                mapper=mapper,
                device=device,
                epoch=epoch,
                split_name="test",
                catalog=cat if cat else None,
                default_modality_weights=default_weights,
            )

            is_new_best = tracker.update(
                epoch=epoch,
                val_bundle=val_bundle,
                test_bundle=test_bundle,
                model=model,
                best_val_ckpt_path=best_val_ckpt_path,
            )

            row = {
                "epoch": epoch,
                "phase": train_rec["phase"],
                "frozen_side": train_rec["frozen_side"],
                "frozen_side_unchanged": train_rec["frozen_side_unchanged"],
                "encoder_lr": train_rec["encoder_lr"],
                "classifier_lr": train_rec["classifier_lr"],
                "train_loss": train_rec["train_loss"],
                "train_top1_acc": train_rec["train_top1_acc"],
                "val_loss": val_bundle.loss,
                "val_top1_acc": val_bundle.top1_acc,
                "val_macro_f1": val_bundle.macro_f1,
                "val_equal_class_recall": val_bundle.equal_class_recall,
                "diag_test_loss": test_bundle.loss,
                "diag_test_top1_acc": test_bundle.top1_acc,
                "diag_test_macro_f1": test_bundle.macro_f1,
                "diag_test_equal_class_recall": test_bundle.equal_class_recall,
                "is_new_val_best": is_new_best,
            }
            epoch_records.append(row)

            # B06 / V2-Budget intermediate snapshot (e.g. epoch 300)
            if epoch in config.snapshot_epochs and epoch < config.sup_epochs:
                snap_ckpt = layout.checkpoints_dir / f"epoch_{epoch}.pth"
                snap_sha = save_pure_checkpoint(
                    snap_ckpt,
                    {
                        "format": "cosmo_v1_pure_state_dict",
                        "stage": "supervised",
                        "selection": f"snapshot_epoch_{epoch}",
                        "epoch": epoch,
                        "encoder": {k: v.detach().cpu() for k, v in model.encoder.state_dict().items()},  # type: ignore[union-attr]
                        "classifier": {k: v.detach().cpu() for k, v in model.classifier.state_dict().items()},  # type: ignore[union-attr]
                    },
                )
                snap_summary = tracker.build_summary_and_export(
                    artifacts_dir=layout.artifacts_dir,
                    mapper=mapper,
                    prefix=f"epoch{epoch}",
                )
                snap_summary["snapshot_ckpt_path"] = str(snap_ckpt)
                snap_summary["snapshot_ckpt_sha256"] = snap_sha
                snapshots[f"epoch_{epoch}"] = snap_summary

            if epoch == 1 or epoch == config.sup_epochs or is_new_best or (epoch % 25 == 0):
                logger.info(
                    f"Epoch {epoch}/{config.sup_epochs} [{row['phase']}]: "
                    f"train_loss={row['train_loss']:.4f} val_acc={row['val_top1_acc']:.4f} "
                    f"best_val_ep={tracker.best_val_epoch}"
                )

        tracker.save_last_checkpoint(model, last_ckpt_path)
        _write_epoch_records(layout.metrics_jsonl_path, layout.metrics_csv_path, epoch_records)
        selection_summary = tracker.build_summary_and_export(
            artifacts_dir=layout.artifacts_dir,
            mapper=mapper,
        )

        # Save dedicated attention-by-action JSON for primary C and last B (P01)
        attn_json_path = layout.artifacts_dir / "attention_by_action.json"
        with attn_json_path.open("w", encoding="utf-8", newline="\n") as af:
            json.dump(
                {
                    "beta_qom": list(beta_qom) if beta_qom is not None else None,
                    "guide_flag": config.guide_flag,
                    "lamda": config.lamda,
                    "primary_val_selected_C": selection_summary["primary_val_selected_C"][
                        "attention_summary"
                    ],
                    "last_epoch_B": selection_summary["last_epoch_B_result"][
                        "attention_summary"
                    ],
                },
                af,
                indent=2,
                ensure_ascii=False,
            )

        # E04 + Post-selection final evaluation check: reload best_val.pth and verify 100% match on test_loader
        replay_model = build_supervised_model(config, beta_qom=beta_qom).to(device)
        best_payload = load_pure_checkpoint(best_val_ckpt_path, map_location="cpu")
        load_clean_state_dict(replay_model.encoder, best_payload["encoder"], strict=True)  # type: ignore[arg-type]
        load_clean_state_dict(replay_model.classifier, best_payload["classifier"], strict=True)  # type: ignore[arg-type]
        replay_test = evaluate_supervised_dataloader(
            model=replay_model,
            loader=test_loader,
            criterion=criterion,
            mapper=mapper,
            device=device,
            epoch=int(selection_summary["selected_val_epoch_C"]),
            split_name="test_replay_best_val",
            catalog=cat if cat else None,
            default_modality_weights=default_weights,
        )
        recorded_preds = [
            (r["record_id"], r["y_pred"])
            for r in tracker.best_val_test_bundle.sample_predictions  # type: ignore[union-attr]
        ]
        replayed_preds = [
            (r["record_id"], r["y_pred"]) for r in replay_test.sample_predictions
        ]
        if recorded_preds != replayed_preds:
            raise RuntimeError(
                "E04 verification failed: reloaded best_val.pth predictions differ from recorded epoch predictions!"
            )

        elapsed = time.time() - t_start
        full_summary: Dict[str, Any] = {
            "run_id": config.run_id(),
            "method": config.method,
            "stage": "supervised",
            "status": "completed",
            "elapsed_sec": elapsed,
            "code_version": get_code_version(),
            "seeds": {
                "seed": config.seed,
                "split_seed": config.split_seed,
                "init_seed": config.init_seed,
                "shuffle_seed": config.shuffle_seed,
                "weight_seed": config.weight_seed,
            },
            "stage1_ckpt_path": config.stage1_ckpt_path,
            "stage1_ckpt_sha256": (
                loaded_s1_manifest.ckpt_sha256 if loaded_s1_manifest is not None else None
            ),
            "beta_qom": list(beta_qom) if beta_qom is not None else None,
            "checkpoints": {
                "best_val_C_path": str(best_val_ckpt_path),
                "best_val_C_sha256": selection_summary["best_val_ckpt_sha256"],
                "last_B_path": str(last_ckpt_path),
                "last_B_sha256": selection_summary["last_ckpt_sha256"],
                "replay_best_val_verified": True,
            },
            **selection_summary,
            "snapshots": snapshots,
        }
        with layout.summary_json_path.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(full_summary, f, indent=2, ensure_ascii=False)
        logger.info(
            f"Completed {config.method}: selected_val_ep={full_summary['selected_val_epoch_C']} "
            f"test_top1(C)={full_summary['primary_val_selected_C']['top1_acc']:.4f} "
            f"test_top1(B)={full_summary['last_epoch_B_result']['top1_acc']:.4f}"
        )
        return {
            "layout": layout,
            "summary": full_summary,
            "best_val_ckpt_path": best_val_ckpt_path,
            "last_ckpt_path": last_ckpt_path,
        }
    except Exception as exc:
        logger.error(f"Supervised run failed with {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        raise


def execute_experiment(
    config: ExperimentConfig,
    output_root: Optional[Path] = None,
    enforce_workspace_boundary: bool = True,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Unified dispatch entrypoint for both 'pretrain' and 'supervised' stages."""
    if config.stage == "pretrain":
        return run_stage1_pretrain(
            config=config,
            output_root=output_root,
            enforce_workspace_boundary=enforce_workspace_boundary,
            **kwargs,
        )
    return run_supervised_experiment(
        config=config,
        output_root=output_root,
        enforce_workspace_boundary=enforce_workspace_boundary,
        **kwargs,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cosmo V1 unified paper-aligned controlled runner (6 Table-2 UTD methods)."
    )
    parser.add_argument("--method", type=str, required=True, help="Method name (imu_only, skeleton_only, deepsense, attnsense, cmc, cosmo)")
    parser.add_argument("--stage", type=str, default="supervised", choices=["pretrain", "supervised"])
    parser.add_argument("--dataset", type=str, default="UTD-MHAD")
    parser.add_argument("--split_id", type=str, default="s7_s8")
    parser.add_argument("--protocol", type=str, default="strict", choices=["strict", "loose", "v0_reuse"])
    parser.add_argument("--label_rate", type=int, default=5)
    parser.add_argument("--norm_mode", type=str, default="train_only", choices=["train_only", "published"])
    parser.add_argument("--trial", dest="trial_id", type=int, default=0)
    parser.add_argument("--num_trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)

    parser.add_argument("--pretrain_batch_size", type=int, default=64)
    parser.add_argument("--pretrain_lr", type=float, default=0.01)
    parser.add_argument("--pretrain_epochs", type=int, default=300)
    parser.add_argument("--temp", dest="temperature", type=float, default=0.07)
    parser.add_argument("--num_positive", type=int, default=None)
    parser.add_argument("--weight_scheme", type=str, default=None)
    parser.add_argument("--loss_reduction", type=str, default="sum", choices=["sum", "mean"])
    parser.add_argument("--tail_strategy", type=str, default="redistribute", choices=["redistribute", "drop_last"])

    parser.add_argument("--sup_batch_size", type=int, default=16)
    parser.add_argument("--sup_lr", type=float, default=0.001)
    parser.add_argument("--encoder_lr", type=float, default=None)
    parser.add_argument("--sup_epochs", type=int, default=500)
    parser.add_argument("--lr_schedule", type=str, default="constant", choices=["constant", "step"])
    parser.add_argument("--sup_train_mode", type=str, default=None)
    parser.add_argument("--iterative_epochs", type=int, default=None)
    parser.add_argument("--guide_flag", type=int, default=None)
    parser.add_argument("--qom_space", type=str, default="input", choices=["input", "feature", "fixed_v0"])
    parser.add_argument("--lamda", type=float, default=None)

    parser.add_argument("--rnn_pos", type=str, default="encoder", choices=["encoder", "classifier"])
    parser.add_argument("--rnn_axis", type=str, default="time", choices=["time", "channel"])
    parser.add_argument("--attn_type", type=str, default="independent", choices=["independent", "joint_mlp_v0"])

    parser.add_argument("--ckpt", dest="stage1_ckpt_path", type=str, default=None)
    parser.add_argument("--split_manifest_path", type=str, default=None)
    parser.add_argument("--output_root", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")

    # Legacy forbidden flags retained strictly to return explicit non-zero rejection (T10, C07)
    parser.add_argument("--warm", action="store_true")
    parser.add_argument("--syncBN", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    out_root = Path(args.output_root) if args.output_root else None

    cfg = ExperimentConfig(
        method=args.method,
        stage=args.stage,
        dataset=args.dataset,
        split_id=args.split_id,
        protocol=args.protocol,
        label_rate=args.label_rate,
        norm_mode=args.norm_mode,
        trial_id=args.trial_id,
        num_trials=args.num_trials,
        seed=args.seed,
        pretrain_batch_size=args.pretrain_batch_size,
        pretrain_lr=args.pretrain_lr,
        pretrain_epochs=args.pretrain_epochs,
        temperature=args.temperature,
        num_positive=args.num_positive,
        weight_scheme=args.weight_scheme,
        loss_reduction=args.loss_reduction,
        tail_strategy=args.tail_strategy,
        sup_batch_size=args.sup_batch_size,
        sup_lr=args.sup_lr,
        encoder_lr=args.encoder_lr,
        sup_epochs=args.sup_epochs,
        lr_schedule=args.lr_schedule,
        sup_train_mode=args.sup_train_mode,
        iterative_epochs=args.iterative_epochs,
        guide_flag=args.guide_flag,
        qom_space=args.qom_space,
        lamda=args.lamda,
        rnn_pos=args.rnn_pos,
        rnn_axis=args.rnn_axis,
        attn_type=args.attn_type,
        stage1_ckpt_path=args.stage1_ckpt_path,
        split_manifest_path=args.split_manifest_path,
        num_workers=args.num_workers,
        device=args.device,
        warm=args.warm,
        syncBN=args.syncBN,
    )
    execute_experiment(cfg, output_root=out_root, echo_stdout=not args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
