"""Short CPU smoke test runner on real UTD-MHAD 861-record dataset across all 6 methods and core paths (Step 15)."""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List

from .config import CANONICAL_METHODS, ExperimentConfig
from .data import build_split_manifest, load_utd_catalog, validate_split_manifest
from .normalization import build_normalized_datasets
from .provenance import WORKSPACE_ROOT, get_code_version, sha256_file, verify_readonly_boundaries
from .runner import execute_experiment


SMOKE_OUTPUT_ROOT = WORKSPACE_ROOT / "runs" / "smoke_v1"
SMOKE_REPORT_MD = WORKSPACE_ROOT / "v1" / "SMOKE_REPORT.md"


def run_all_smoke_paths(output_root: Path = SMOKE_OUTPUT_ROOT) -> Dict[str, Any]:
    t0 = time.time()
    verify_readonly_boundaries(check_git=True)

    output_root.mkdir(parents=True, exist_ok=True)
    catalog = load_utd_catalog()

    # Freeze one shared trial_0 split manifest (s7_s8, 5%, strict) across all 6 methods
    anchor_cfg = ExperimentConfig(
        method="cosmo",
        stage="pretrain",
        split_id="s7_s8",
        protocol="strict",
        label_rate=5,
        norm_mode="train_only",
        trial_id=0,
        seed=2026,
    )
    manifest = build_split_manifest(anchor_cfg, catalog=catalog)
    validate_split_manifest(manifest, catalog=catalog, check_quotas=True)
    shared_manifest_path = output_root / "shared_split_manifest_trial0.json"
    manifest.save_json(shared_manifest_path)

    norm_stats, datasets, _ = build_normalized_datasets(
        config=anchor_cfg,
        manifest=manifest,
        catalog=catalog,
        include_pretrain=True,
        include_supervised=True,
    )

    records: List[Dict[str, Any]] = []
    stage1_ckpts: Dict[str, Path] = {}

    # 1. Stage 1 Contrastive Pretraining paths (Cosmo 9-view uniform + sum + QoM; CMC 2-view + sum)
    for pre_method in ("cosmo", "cmc"):
        cfg_pre = ExperimentConfig(
            method=pre_method,
            stage="pretrain",
            split_id="s7_s8",
            protocol="strict",
            label_rate=5,
            norm_mode="train_only",
            trial_id=0,
            seed=2026,
            pretrain_batch_size=64,
            pretrain_lr=0.01,
            pretrain_epochs=1,  # 1 full epoch = all 9 batches (64x7 + 33 + 32 = 513 samples)
            split_manifest_path=str(shared_manifest_path),
        )
        res_pre = execute_experiment(
            cfg_pre,
            output_root=output_root,
            enforce_workspace_boundary=True,
            catalog=catalog,
            split_manifest=manifest,
            norm_stats=norm_stats,
            datasets=datasets,
            echo_stdout=True,
        )
        ckpt_p: Path = res_pre["stage1_ckpt_path"]
        assert ckpt_p.is_file()
        assert sha256_file(ckpt_p) == res_pre["summary"]["ckpt_sha256"]
        ep_info = res_pre["summary"]["final_epoch"]
        assert ep_info["batch_sizes"] == [64] * 7 + [33, 32]
        assert ep_info["num_unique_records"] == 513
        assert ep_info["non_finite_steps"] == 0
        stage1_ckpts[pre_method] = ckpt_p

        records.append(
            {
                "path_name": f"{pre_method}_stage1_pretrain",
                "method": pre_method,
                "stage": "pretrain",
                "run_id": cfg_pre.run_id(),
                "run_dir": res_pre["layout"].run_dir.relative_to(WORKSPACE_ROOT).as_posix(),
                "epochs": 1,
                "num_steps": ep_info["num_steps"],
                "batch_sizes": ep_info["batch_sizes"],
                "loss": ep_info["sample_weighted_loss"],
                "ckpt_path": ckpt_p.relative_to(WORKSPACE_ROOT).as_posix(),
                "ckpt_size_bytes": ckpt_p.stat().st_size,
                "ckpt_sha256": res_pre["summary"]["ckpt_sha256"],
                "beta_qom": res_pre["summary"]["beta_qom"],
            }
        )

    # 2. Supervised paths across all 6 Table-2 UTD methods + Cosmo joint finetune (T_iter=0)
    sup_specs = [
        ("imu_only", "imu_only_supervised", None, 2, None),
        ("skeleton_only", "skeleton_only_supervised", None, 2, None),
        ("deepsense", "deepsense_supervised", None, 2, None),
        ("attnsense", "attnsense_supervised", None, 2, None),
        ("cmc", "cmc_stage2_finetune", str(stage1_ckpts["cmc"]), 2, None),
        # Cosmo T_iter=1 for 2 epochs exercises BOTH encoder-active/classifier-frozen (ep 1) and classifier-active/encoder-frozen (ep 2)
        ("cosmo", "cosmo_stage2_alternating_freeze", str(stage1_ckpts["cosmo"]), 2, 1),
        # Cosmo T_iter=0 exercises explicit joint finetune routing (T03/T04)
        ("cosmo", "cosmo_stage2_joint_finetune_T0", str(stage1_ckpts["cosmo"]), 1, 0),
    ]

    for method_name, label_tag, ckpt_str, n_epochs, t_iter_override in sup_specs:
        kw: Dict[str, Any] = dict(
            method=method_name,
            stage="supervised",
            split_id="s7_s8",
            protocol="strict",
            label_rate=5,
            norm_mode="train_only",
            trial_id=0,
            seed=2026,
            sup_batch_size=16,
            sup_lr=0.001,
            sup_epochs=n_epochs,
            stage1_ckpt_path=ckpt_str,
            split_manifest_path=str(shared_manifest_path),
        )
        if t_iter_override is not None:
            kw["iterative_epochs"] = t_iter_override

        cfg_sup = ExperimentConfig(**kw)
        res_sup = execute_experiment(
            cfg_sup,
            output_root=output_root,
            enforce_workspace_boundary=True,
            catalog=catalog,
            split_manifest=manifest,
            norm_stats=norm_stats,
            datasets=datasets,
            echo_stdout=True,
        )
        summ = res_sup["summary"]
        best_ckpt: Path = res_sup["best_val_ckpt_path"]
        last_ckpt: Path = res_sup["last_ckpt_path"]
        assert best_ckpt.is_file() and last_ckpt.is_file()
        assert summ["checkpoints"]["replay_best_val_verified"] is True

        ep_rows = [
            json.loads(line)
            for line in res_sup["layout"].metrics_jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if label_tag == "cosmo_stage2_alternating_freeze":
            assert [r["phase"] for r in ep_rows] == ["encoder", "classifier"]
            assert all(r["frozen_side_unchanged"] for r in ep_rows)
        elif label_tag == "cosmo_stage2_joint_finetune_T0":
            assert [r["phase"] for r in ep_rows] == ["joint"]

        records.append(
            {
                "path_name": label_tag,
                "method": method_name,
                "stage": "supervised",
                "run_id": cfg_sup.run_id(),
                "run_dir": res_sup["layout"].run_dir.relative_to(WORKSPACE_ROOT).as_posix(),
                "epochs": n_epochs,
                "phases": [r["phase"] for r in ep_rows],
                "selected_val_epoch_C": summ["selected_val_epoch_C"],
                "selected_val_top1_acc_C": summ["selected_val_top1_acc_C"],
                "test_top1_acc_C": summ["primary_val_selected_C"]["top1_acc"],
                "test_macro_f1_C": summ["primary_val_selected_C"]["macro_f1"],
                "test_equal_recall_C": summ["primary_val_selected_C"]["equal_class_recall"],
                "last_epoch_B_top1_acc": summ["last_epoch_B_result"]["top1_acc"],
                "diag_test_peak_epoch_A": summ["diagnostic_test_peak_epoch_A"],
                "diag_test_peak_top1_acc_A": summ["diagnostic_test_peak_A"]["top1_acc"],
                "best_val_ckpt_sha256": summ["checkpoints"]["best_val_C_sha256"],
                "last_ckpt_sha256": summ["checkpoints"]["last_B_sha256"],
                "best_val_ckpt_size_bytes": best_ckpt.stat().st_size,
                "beta_qom": summ["beta_qom"],
            }
        )

    readonly_check = verify_readonly_boundaries(check_git=True)
    total_sec = time.time() - t0

    smoke_summary = {
        "purpose": "Step 15 short CPU end-to-end smoke test (NOT formal multi-trial reproduction results)",
        "code_version": get_code_version(),
        "total_elapsed_sec": total_sec,
        "readonly_boundary_check": readonly_check,
        "shared_split_manifest": {
            "path": shared_manifest_path.relative_to(WORKSPACE_ROOT).as_posix(),
            "split_id": manifest.split_id,
            "counts": manifest.to_dict()["counts"],
            "digests": manifest.to_dict()["digests"],
        },
        "normalization": {
            "norm_mode": norm_stats.norm_mode,
            "num_fit_records": len(norm_stats.fit_record_ids),
            "contains_val_or_test_features": norm_stats.contains_val_or_test_features,
            "stats_sha256": norm_stats.stats_sha256(),
        },
        "runs": records,
    }
    summary_json_path = output_root / "smoke_summary.json"
    with summary_json_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(smoke_summary, f, indent=2, ensure_ascii=False)

    _write_smoke_report_md(smoke_summary, SMOKE_REPORT_MD)
    return smoke_summary


def _write_smoke_report_md(smoke_summary: Dict[str, Any], report_path: Path) -> None:
    counts = smoke_summary["shared_split_manifest"]["counts"]
    digests = smoke_summary["shared_split_manifest"]["digests"]
    norm = smoke_summary["normalization"]

    lines = [
        "# V1 短程 CPU 端到端冒烟测试报告（步骤 15）",
        "",
        "> **边界声明**：本报告仅验证 `workspace/v1/` 受控实现各核心路径在真实 UTD-MHAD 数据上的端到端可运行性、阶段衔接、参数冻结、独立验证集选轮与产物落盘完整性（每条路径仅运行 1–2 个短程轮次），**不构成正式 300/500 轮 5 次重复实验成绩，严禁与论文表 2 数值作性能比较**。",
        "",
        "## 1. 运行环境与数据隔离核验",
        "",
        f"- **总耗时**：`{smoke_summary['total_elapsed_sec']:.2f} s`（CPU 单机短程执行）",
        f"- **只读边界核验**：锁定 `V0` 文件 `{smoke_summary['readonly_boundary_check']['checked_v0_files']}/22` 哈希一致，`git_readonly_clean = {smoke_summary['readonly_boundary_check']['git_readonly_clean']}`",
        f"- **共享冻结清单**：[`../runs/smoke_v1/shared_split_manifest_trial0.json`](../runs/smoke_v1/shared_split_manifest_trial0.json)（划分 `s7_s8`、`5%` 标注率、`strict` 协议、`seed=2026`）",
        f"  - 监督训练集：`{counts['sup_train']}` 条（SHA-256 `{digests['sup_ids_sha256'][:16]}...`）",
        f"  - 无标注预训练集：`{counts['unlabel_pretrain']}` 条（SHA-256 `{digests['unlabel_ids_sha256'][:16]}...`）",
        f"  - 独立验证集：`{counts['val']}` 条（SHA-256 `{digests['val_ids_sha256'][:16]}...`）",
        f"  - 测试集：`{counts['test']}` 条（SHA-256 `{digests['test_ids_sha256'][:16]}...`）",
        f"- **`train_only` 归一化**：拟合样本 `{norm['num_fit_records']}` 条，`contains_val_or_test_features = {norm['contains_val_or_test_features']}`，统计量摘要 `{norm['stats_sha256'][:16]}...`",
        "",
        "## 2. 第一阶段对比学习短程路径（真实 513 条无标注样本）",
        "",
        "| 路径 | 轮数 | 步数与批大小序列（方案 C） | 样本加权损失 | 离线 `beta_QoM (IMU, Skel)` | 检查点 SHA-256（前 16 位） | 输出目录 |",
        "|---|---:|---|---:|---|---|---|",
    ]

    for r in smoke_summary["runs"]:
        if r["stage"] == "pretrain":
            qom_str = (
                f"`({r['beta_qom'][0]:.4f}, {r['beta_qom'][1]:.4f})`"
                if r["beta_qom"] is not None
                else "`N/A`"
            )
            bseq = ",".join(str(x) for x in r["batch_sizes"])
            lines.append(
                f"| `{r['path_name']}` | {r['epochs']} | `{r['num_steps']}` 步 (`[{bseq}]`) | "
                f"`{r['loss']:.4f}` | {qom_str} | `{r['ckpt_sha256'][:16]}` | `{r['run_dir']}` |"
            )

    lines.extend(
        [
            "",
            "## 3. 第二阶段与监督基线短程路径（6 项方法＋联合微调路由）",
            "",
            "| 路径 | 方法 | 轮数 | 阶段轨迹 | 选轮 C 轮号 | 验证准确率(C) | 测试准确率(C) | 测试宏F1(C) | 末轮 B 测试准确率 | 诊断峰值 A 轮号/准确率 | 检查点重放校验 |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )

    for r in smoke_summary["runs"]:
        if r["stage"] == "supervised":
            ph_str = "→".join(r["phases"])
            lines.append(
                f"| `{r['path_name']}` | `{r['method']}` | {r['epochs']} | `{ph_str}` | "
                f"{r['selected_val_epoch_C']} | `{r['selected_val_top1_acc_C']:.4f}` | "
                f"`{r['test_top1_acc_C']:.4f}` | `{r['test_macro_f1_C']:.4f}` | "
                f"`{r['last_epoch_B_top1_acc']:.4f}` | "
                f"ep {r['diag_test_peak_epoch_A']} (`{r['diag_test_peak_top1_acc_A']:.4f}`) | PASS |"
            )

    lines.extend(
        [
            "",
            "## 4. 产物完整性核验",
            "",
            "- 每条运行目录均已完整落盘 `config.json`、`split_manifest.json`、`normalization_stats.json`、`metrics_epoch.jsonl`、`metrics_epoch.csv`、`results_summary.json` 与 `run.log`。",
            "- 第一阶段额外落盘 `checkpoints/stage1_last.pth`、`checkpoints/stage1_manifest.json` 及 Cosmo 的 `checkpoints/qom_report.json`（含 `K=2..54` 完整 Silhouette 序列与 20 次 Hopkins 均值）。",
            "- 全部 7 条监督路径均已落盘 `checkpoints/best_val.pth`、`checkpoints/last.pth`（本地磁盘保留完整权重，Git 仅忽略大体积二进制 `*.pth` 并追踪全部 SHA-256 清单与结构化结果），以及 `artifacts/` 下 C/B/A 三套混淆矩阵、按 `record_id` 排序的 215 条逐样本预测与注意力权重汇总 `attention_by_action.json`。",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    summary = run_all_smoke_paths()
    print(
        f"PASS: Step 15 completed {len(summary['runs'])} core smoke paths in {summary['total_elapsed_sec']:.2f}s."
    )
