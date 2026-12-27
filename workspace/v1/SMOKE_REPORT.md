# V1 短程 CPU 端到端冒烟测试报告（步骤 15）

> **边界声明**：本报告仅验证 `workspace/v1/` 受控实现各核心路径在真实 UTD-MHAD 数据上的端到端可运行性、阶段衔接、参数冻结、独立验证集选轮与产物落盘完整性（每条路径仅运行 1–2 个短程轮次），**不构成正式 300/500 轮 5 次重复实验成绩，严禁与论文表 2 数值作性能比较**。

## 1. 运行环境与数据隔离核验

- **总耗时**：`113.31 s`（CPU 单机短程执行）
- **只读边界核验**：锁定 `V0` 文件 `22/22` 哈希一致，`git_readonly_clean = True`
- **共享冻结清单**：[`../runs/smoke_v1/shared_split_manifest_trial0.json`](../runs/smoke_v1/shared_split_manifest_trial0.json)（划分 `s7_s8`、`5%` 标注率、`strict` 协议、`seed=2026`）
  - 监督训练集：`27` 条（SHA-256 `dac07571002d109f...`）
  - 无标注预训练集：`513` 条（SHA-256 `a00344294693e22d...`）
  - 独立验证集：`27` 条（SHA-256 `e513531f3338f5b2...`）
  - 测试集：`215` 条（SHA-256 `9be1c0a9105dd07e...`）
- **`train_only` 归一化**：拟合样本 `619` 条，`contains_val_or_test_features = False`，统计量摘要 `ebbf8d56fcc53ce0...`

## 2. 第一阶段对比学习短程路径（真实 513 条无标注样本）

| 路径 | 轮数 | 步数与批大小序列（方案 C） | 样本加权损失 | 离线 `beta_QoM (IMU, Skel)` | 检查点 SHA-256（前 16 位） | 输出目录 |
|---|---:|---|---:|---|---|---|
| `cosmo_stage1_pretrain` | 1 | `9` 步 (`[64,64,64,64,64,64,64,33,32]`) | `3938.4037` | `(0.5952, 0.4048)` | `f241f805ac96e19c` | `runs/smoke_v1/cosmo_pretrain/cosmo_pre_s7_s8_r5_tr_st_G2_P9_uni_sum_tailC_e1_t0_s2026_cf41ddfaef14` |
| `cmc_stage1_pretrain` | 1 | `9` 步 (`[64,64,64,64,64,64,64,33,32]`) | `3350.9766` | `N/A` | `eba2aded704ed124` | `runs/smoke_v1/cmc_pretrain/cmc_pre_s7_s8_r5_tr_st_G2_P2_2v_sum_tailC_e1_t0_s2026_6715a2ba81c8` |

## 3. 第二阶段与监督基线短程路径（6 项方法＋联合微调路由）

| 路径 | 方法 | 轮数 | 阶段轨迹 | 选轮 C 轮号 | 验证准确率(C) | 测试准确率(C) | 测试宏F1(C) | 末轮 B 测试准确率 | 诊断峰值 A 轮号/准确率 | 检查点重放校验 |
|---|---|---:|---|---:|---:|---:|---:|---:|---|---|
| `imu_only_supervised` | `imu_only` | 2 | `joint→joint` | 1 | `0.0370` | `0.0372` | `0.0027` | `0.0372` | ep 1 (`0.0372`) | PASS |
| `skeleton_only_supervised` | `skeleton_only` | 2 | `joint→joint` | 1 | `0.0370` | `0.0372` | `0.0027` | `0.0372` | ep 1 (`0.0372`) | PASS |
| `deepsense_supervised` | `deepsense` | 2 | `joint→joint` | 1 | `0.0370` | `0.0372` | `0.0027` | `0.0372` | ep 1 (`0.0372`) | PASS |
| `attnsense_supervised` | `attnsense` | 2 | `joint→joint` | 1 | `0.0370` | `0.0372` | `0.0027` | `0.0372` | ep 1 (`0.0372`) | PASS |
| `cmc_stage2_finetune` | `cmc` | 2 | `joint→joint` | 1 | `0.0370` | `0.0512` | `0.0203` | `0.0419` | ep 1 (`0.0512`) | PASS |
| `cosmo_stage2_alternating_freeze` | `cosmo` | 2 | `encoder→classifier` | 2 | `0.0741` | `0.0605` | `0.0184` | `0.0605` | ep 2 (`0.0605`) | PASS |
| `cosmo_stage2_joint_finetune_T0` | `cosmo` | 1 | `joint` | 1 | `0.0741` | `0.0419` | `0.0104` | `0.0419` | ep 1 (`0.0419`) | PASS |

## 4. 产物完整性核验

- 每条运行目录均已完整落盘 `config.json`、`split_manifest.json`、`normalization_stats.json`、`metrics_epoch.jsonl`、`metrics_epoch.csv`、`results_summary.json` 与 `run.log`。
- 第一阶段额外落盘 `checkpoints/stage1_last.pth`、`checkpoints/stage1_manifest.json` 及 Cosmo 的 `checkpoints/qom_report.json`（含 `K=2..54` 完整 Silhouette 序列与 20 次 Hopkins 均值）。
- 全部 7 条监督路径均已落盘 `checkpoints/best_val.pth`、`checkpoints/last.pth`（本地磁盘保留完整权重，Git 仅忽略大体积二进制 `*.pth` 并追踪全部 SHA-256 清单与结构化结果），以及 `artifacts/` 下 C/B/A 三套混淆矩阵、按 `record_id` 排序的 215 条逐样本预测与注意力权重汇总 `attention_by_action.json`。
