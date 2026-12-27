# Cosmo `V1` 论文口径受控实现交付说明（步骤 17）

- **关联工单**：[`../工单-V1论文口径受控实现.md`](../工单-V1论文口径受控实现.md)
- **口径基线**：[`../audit/论文口径实现基线.md`](../audit/论文口径实现基线.md)（69项）
- **实现审核记录**：[`IMPLEMENTATION_REVIEW.md`](IMPLEMENTATION_REVIEW.md)
- **短程冒烟报告**：[`SMOKE_REPORT.md`](SMOKE_REPORT.md)（产物目录 [`../runs/smoke_v1/`](../runs/smoke_v1/)）
- **负责组员 / 工作分支**：朱海洋（`zhy`） / `review/zhy`（基于 `main@16d128c` 演进）

---

## 1. 已实现的 `V1` 主配置与 `V2/V3` 扩展开关

### 1.1 覆盖方法与统一入口

统一 CLI / Python 运行入口 [`runner.py`](runner.py)（`python -B -m v1.runner` / `execute_experiment`）完整支持论文表 2 UTD-MHAD 全部 6 项方法：

1. `imu_only`（IMU-only）
2. `skeleton_only`（Skeleton-only）
3. `deepsense`（DeepSense）
4. `attnsense`（AttnSense）
5. `cmc`（CMC：第一阶段两模态双视图直接对比预训练 ＋ 第二阶段式(5)-(6) 注意力联合微调）
6. `cosmo`（Cosmo：第一阶段九视图随机融合对比预训练与无标注集离线质量估计 ＋ 第二阶段质量引导注意力与真正参数交替冻结训练）

### 1.2 已锁定的 `V1` 默认主配置

- **数据与隔离**：UTD-MHAD 实有 `861` 对记录；表 2 主划分 `s1–s6` 训练池 `646` 条、`s7–s8` 测试集 `215` 条；`5%` 档严格抽取 `27` 条有标注监督集、`513` 条无标注预训练集、`27` 条独立验证集（其余 `79` 条闲置），五组集合按 `record_id` 两两严格互斥且跨受试者零重叠；6 项方法同次运行严格共享同一份冻结样本清单。
- **特征归一化（`T06`）**：默认 `train_only`，仅在当前划分非验证、非测试的训练侧特征池（`619` 条）上拟合总体均值与标准差（`ddof=0`），落盘全部拟合 `record_id` 与 SHA-256。
- **第一阶段对比融合（`B01, D02, D06, D07, R02`）**：`batch_size=64, lr=0.01, epochs=300, temp=0.07`；2D/3D-CNN ＋ 物理时间轴（118 步 / 24 帧）2 层单向 GRU 编码器（`G2`）；128 维投影头与式(3) 融合视图双重单位超球面 L2 归一化；`Uniform(0.1, 0.9)` 每批重采样、批内共享 9 视图权重；尾批方案 C 重分配（`513 → 64×7 + 33 + 32` 共 9 步无丢样）；式(4) 外层对全部 `P×N` 锚点 `sum` 求和。
- **离线模态质量与第二阶段引导融合（`D01, D04, B02, P01`）**：在 `513` 条无标注归一化输入空间 `x_j` 上离线计算标准 Hopkins 统计量（20 次独立探针均值，对数和指数精确防溢出）与 K-means `K=2..54` 最优 Silhouette 簇数，导出 `qom_report.json` 与 `beta_QoM`；式(5)-(6) 逐模态独立 MLP＋`tanh` 与未缩放单模态内积跨模态 Softmax；式(7) `λ=0.8` 凸组合并重新 L1 归一化；式(9) 异质特征加权拼接 `[β_1 z_1, β_2 z_2]`。
- **交替冻结训练（`T01–T05, B03, L09`）**：`batch_size=16, lr=0.001（全程恒定）, epochs=500, T_iter=5`；双独立 `SGD(momentum=0.9, weight_decay=1e-4)` 优化器；1-based 轮号严格第 1–5 轮训练编码器（冻结分类器参数与 BN 缓冲区）、第 6–10 轮训练分类器（冻结编码器参数与 BN 缓冲区）；`T_iter=0` 不取模直接路由至双侧同时更新的联合微调分支。
- **检查点身份校验与选轮主口径（`R10, C01, C02, C08, T07, T08, E04, E05`）**：纯 CPU 张量与基础标量序列化（禁 `argparse.Namespace`，兼容 PyTorch 1.8.1 与 2.x）；第二阶段只接受显式 `.pth` 完整路径，强制校验文件 SHA-256 及 12 项阶段清单身份字段；每次运行独立按验证集逐样本 Top-1 准确率最高选轮（同分取最早 epoch，主列 `C`），选定后在 `best_val.pth` 重载验证测试集；同步留存固定末轮 `B`（及第 300 轮快照）；测试集逐轮峰值 `A` 仅标为 `is_diagnostic_only: true` 留作诊断对照；多轮汇总函数 `aggregate_multi_trial_summaries` 对全部独立运行取算术均值与标准差（`ddof=0` 与 `ddof=1` 并列），不挑最接近均值的单次运行。

### 1.3 已预留并验证配置切换的 `V2` 扩展入口

全部 13 项已登记 `V2` 开关均已接入 `ExperimentConfig` 并通过单测校验：
- `V2-W`：`weight_scheme in {"uniform", "fixed", "jitter"}`
- `V2-W-Gran`：`weight_scheme="uniform_per_sample"`（`(B, 9)` 逐样本独立权重）
- `V2-QoM`：`qom_space in {"input", "feature", "fixed_v0"}`
- `V2-Lam`：`lamda in {0.8, 0.5}`（及 `V3` 消融 `0.0 / 1.0`、`guide_flag in {0, 1}`）
- `V2-RNN-Axis`：`rnn_axis in {"time", "channel"}`（`G2` vs `G1`）
- `V2-RNN-Pos`：`rnn_pos in {"encoder", "classifier"}`（`G1` vs `G0`）
- `V2-Loss`：`loss_reduction in {"sum", "mean"}`
- `V2-Norm`：`norm_mode in {"train_only", "published"}`
- `V2-Rep`：`protocol in {"strict", "loose", "v0_reuse"}`
- `V2-Budget`：`snapshot_epochs=(300,)`、`lr_schedule in {"constant", "step"}`、`encoder_lr=1e-4`
- `V2-BaseArch`：`rnn_pos="classifier", rnn_axis="channel", attn_type="joint_mlp_v0"`
- `V2-Tail`：`tail_strategy in {"redistribute", "drop_last"}`
- `V2-Split28`：`split_id` 支持 `leave_two_out.csv` 全部 28 组受试者划分

---

## 2. 已通过的自动化测试与冒烟验证

1. **基线与只读边界校验**：
   - `python -B workspace/audit/check_baseline.py`（69 项 MD/CSV 一致性校验：**PASS**）
   - `python -B workspace/audit/check_matrix.py`（60 项原台账只读一致性校验：**PASS**）
   - `python -B -m v1.provenance`（22 份 `V0` 文件与论文 PDF SHA-256 及 Git 只读路径校验：**PASS**）
2. **单元测试（[`../tests/test_unit_v1.py`](../tests/test_unit_v1.py)，16 项测试全部 `OK`）**：
   - 覆盖配置默认值、`V2` 唯一 `run_id` 与防覆盖、非法参数拦截、五分区数据互斥、跨受试者隔离、归一化拟合 ID 无泄漏、类别子集双射与安全 Top-k、`G2/G1/G0` 形状与物理时间轴因果性、128 维投影与融合 L2 归一化、权重和与粒度、方案 C 尾批重分配、式(4) 独立参考核对与 `sum/mean` 锚点缩放、式(5)-(6) 可分性二阶混合差分、Hopkins/K-means 质量估计与式(7)/(9)、交替冻结侧参数及 BN 缓冲区 SHA-256 不变、`T_iter` 分段与 `T_iter=0` 路由、Cosmo↔CMC 互换拦截与 SHA-256 校验、验证选轮零测试集依赖。
3. **集成测试（[`../tests/test_integration_v1.py`](../tests/test_integration_v1.py)，2 项综合端到端套件全部 `OK`）**：
   - 极小固定隔离数据集完成第一阶段单批更新、第二阶段单批更新、交替冻结两段循环、联合微调、验证选轮重放及全部 6 项方法统一入口运行与 16 类产物完整性核验。
4. **真实数据短程 CPU 冒烟测试（[`smoke_test.py`](smoke_test.py) & [`SMOKE_REPORT.md`](SMOKE_REPORT.md)，9 条核心路径全部 `PASS`）**：
   - 在真实 861 条 UTD-MHAD 数据（`s7_s8, 5%, strict`）上跑通 Cosmo/CMC 第一阶段（513 条方案 C 全部 9 批＋离线 `K=2..54` 质量估计）、Cosmo 第二阶段交替冻结与 `T_iter=0` 联合微调及全部 6 项方法监督路径。

---

## 3. 已知限制、未执行的正式训练与后续拆单建议

### 3.1 已知限制与客观观察

1. **大体积权重文件 Git 隔离**：`G2` 物理时间轴编码器输出维度为 `14160 + 2880 = 17040`，单个第二阶段纯张量 `.pth` 检查点约 `265 MB`（超出 GitHub 单文件 `100 MB` 上限）。`workspace/.gitignore` 已配置忽略 `runs/**/*.pth` 二进制大文件，本地/算力节点磁盘完整保留全部 `.pth` 供跨阶段加载与重放校验，Git 仓库完整追踪全部 `stage1_manifest.json`（含 `.pth` SHA-256）、配置、日志、混淆矩阵与逐样本预测。
2. **输入空间 `x_j` 离线质量分布观察**：在本次 `s7_s8` `trial_0` 的 513 条真实无标注归一化输入空间 `x_j` 上，高维输入流形相对轴对齐包围盒的 Hopkins 统计量两模态均趋近 `1.0`，K-means Silhouette 最优簇数分别为 IMU `K*_1=44`（`c_1=17`）、Skeleton `K*_2=2`（`c_2=25`），给出 `beta_QoM = (0.5952, 0.4048)`（IMU 略高于骨架，与 `V0` 硬编码 `(0.3, 0.7)` 方向相反）。这属于严格按字面 `H(x_j)` 公式客观计算出的先验事实，严禁人为篡改；建议在后续 `V2-QoM` 工单中重点对比第一阶段完整预训练 300 轮后编码器特征空间 `z_j` 上的 `beta_QoM`。
3. **式(4) `sum` 归约梯度尺度观察**：满批 `N=64, P=9`（`576` 锚点）下 `sum` 归约损失约为 `~3938`（单锚点均值约 `6.84`），因投影头与融合模块末端均有单位超球面 L2 归一化，短程冒烟全程梯度与损失有限（`non_finite_steps=0`）；正式 300 轮预训练时需按 `D06` 持续监控 `sum` 与 `V2-Loss` `mean` 的收敛曲线与梯度范数。

### 3.2 按工单边界明确未执行的项目

严格遵守执行规则第 10–11 条，本工单**未执行**：
- 表 2 UTD 列 6 项方法的正式完整预算（300/500 轮 × 5 次独立重复或 20 次严格重复）训练；
- 全部 28 组受试者留二（`V2-Split28`）与 13 组 `V2` 分歧完整性能扫描；
- `V3` 组件因果消融正式训练与 `Q02` 表征漂移正式测量；
- 第二阶段缺模态增强与显式门控扩展（PLAN 研究问题 D）；
- 课程报告与 PPT 改写。

### 3.3 后续工单建议

1. **先拆立「表 2 UTD 主复现（`V1` 5 次独立重复）」正式训练工单**：在 GPU 算力节点按固定种子表先为每个 `trial_id ∈ {0..4}` 生成并锁定共享 `split_manifest.json`，再依次运行 Cosmo/CMC 第一阶段 300 轮与 6 项方法第二阶段/监督 500 轮，使用 `aggregate_multi_trial_summaries` 汇总 `C`（主列）、`B`（末轮对照，含第 300 轮快照）与 `A`（诊断列）。
2. **随后拆立「`V2` 核心分歧与 `V3` 组件因果消融」工单**：复用 `V1` 同划分清单与第一阶段检查点，优先执行 `V2-Loss`（`sum` vs `mean`）、`V2-QoM`（`x_j` vs 300 轮预训练后 `z_j`）、`V2-W / V2-W-Gran`、`V2-RNN-Axis / Pos` 及 `V3-0..V3-4b` 阶梯消融。
