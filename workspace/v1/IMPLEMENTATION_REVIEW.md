# V1 论文口径受控实现审核记录（步骤 16）

- **审核人（负责实现组员）**：朱海洋（`zhy`）
- **审核日期**：2026-12-27
- **基准分支与提交**：`main@16d128c6ff63b532cb4a0484d1c73021926f9f3e` → `review/zhy@8bd4c00b296c5cc4ac5b8e1b00d4801877a06a86`（步骤 1–15 共 15 个按序原子提交）
- **运行与测试环境**：`D:\Anaconda\envs\cosmo_py397`（`Python 3.9.7`、`PyTorch 1.8.1+cpu`、`numpy 1.20.3`、`scikit-learn 0.24.2`，全程 `-B` 禁止字节码污染）

---

## 1. 修改文件范围与只读边界核查

1. **`git diff main...HEAD` 路径核查**：
   - 执行 `git -c core.quotepath=false diff --name-status main...HEAD` 核验：全部新增与修改文件 **100% 位于 `workspace/` 内**。
   - 只读资产零改动：`Cosmo/`（含 20 份 `V0` Python 源码、`LICENSE`、`UTD-data.zip` 及解压数据）、`data/`、`paper/`、仓库根目录 `MEMORY.md` 以及历史审计台账 `workspace/audit/问题台账.csv`、`逐条复核.csv`、`六轮证据矩阵.csv`、`source_manifest.csv` 均保持零变更。
   - 自动化守卫核验：`python -B -m v1.provenance`、`python -B workspace/audit/check_baseline.py`、`python -B workspace/audit/check_matrix.py` 全部返回 `0`（`PASS`）。

2. **模块清单核查**：
   - `workspace/v1/provenance.py`：上游 `7f6d849` 22 项对象校验、只读目录写保护、Git 版本记录。
   - `workspace/v1/config.py`：6 项方法统一配置对象、四路确定性随机种子派生、Windows `MAX_PATH` 安全且无碰撞的 `run_id`、防覆盖 `exist_ok=False` 目录布局，以及 `T10/T11/T12/C04/C05/C06/C07/R10` 非法输入显式拒绝。
   - `workspace/v1/data.py`：861 条配对记录与 28 组留二划分加载、五分区（监督/无标注/验证/闲置训练/测试）严格按 `record_id` 互斥及跨受试者隔离校验、`L10` 类别双射映射器、回传 `record_id` 的 `UTDPairedDataset`。
   - `workspace/v1/normalization.py`：`train_only`（619 条非验证、非测试训练侧样本拟合 `ddof=0`）与 `published`（861 条常数对照，显式标记含测试分布）两套可追溯归一化。
   - `workspace/v1/checkpoint.py`：纯张量与标量字典序列化（禁 `argparse.Namespace`，通吃 PyTorch 1.8.1 与 2.x `weights_only=True`）、`DataParallel` `module.` 前缀剥离、显式 `.pth` 完整路径要求（`R10`）、12 字段 `stage1_manifest.json` ＋ 检查点文件实时 SHA-256 跨阶段强校验（`C08`）。
   - `workspace/v1/models/backbones.py`：统一 2D/3D-CNN 底座（`B05`）、`G2` 物理时间轴（118 步 / 24 帧）与 `G1/G0` 编码器（`D03, D05`）、128 维 L2 归一化投影头与式(3) L2 归一化融合增强模块（`B01`）、逐批形状与有限值断言。
   - `workspace/v1/contrastive.py`：`uniform / fixed / jitter / uniform_per_sample` 四种融合权重采样（`D02`）、CMC 严格双视图构造（`C05`）、尾批方案 C 重分配与 `drop_last` 对照（`R02`）、温度 `0.07` 式(4) 对比损失（`V1` `sum` 与 `V2-Loss` `mean`，`D06`）。
   - `workspace/v1/qom.py` & `workspace/v1/models/fusion.py`：无标注集离线 Hopkins 统计量（对数和指数防高维溢出精确等价实现）＋ K-means `K=2..54` Silhouette 最优簇数质量估计（`D01`）、式(5)-(6) 独立模态内积软融合注意力（`D04`）、式(7) 混合与 L1 再归一化、式(9) 异质加权拼接（`B02`）。
   - `workspace/v1/training.py`：双独立 SGD 优化器下的真正参数与 BN 缓冲区交替冻结（`T01`）、统一监督学习率 `0.001`（`T02`）、`((epoch-1)//T_iter)%2` 1-based 精确整段切换（`T05, B03`）、`T_iter=0` 不取模直入联合微调（`T03, T04`）、安全 Top-k 钳制（`C03`）。
   - `workspace/v1/evaluation.py` & `workspace/v1/runner.py`：只读独立验证集指标的选轮纯函数 `select_best_epoch_from_validation`（同分取最早 epoch，`T07, Q01`）、`best_val.pth` 重载重放校验（`E04`）、C/B/诊断 A 三套混淆矩阵与带 `record_id` 及三组注意力权重的逐样本预测精确绑定（`E05, P01, P02`）、6 项方法统一运行入口（`B07, D07, T09`）。

---

## 2. 工单七项重点人工核查结论

| 核查维度 | 核查方法与实测证据 | 审核结论 |
|---|---|---|
| 子代理/实现代码与测试范围 | 逐文件审阅 `workspace/v1/`（11 个源码模块）与 `workspace/tests/`（2 个测试模块共 18 个测试项），确认无死分支、无硬编码测试峰值择优、无未登记魔数。 | **通过** |
| 修改文件边界 | `git diff main...HEAD` 零工作区外文件；`v1.provenance` 校验 22 份 `V0` 文件与论文 PDF 哈希完全未变。 | **通过** |
| 测试对工单验收项覆盖度 | 覆盖数据五分区互斥、跨受试者隔离、归一化拟合 ID、张量形状、物理时间轴因果性、128 维与融合 L2 归一化、权重约束与粒度、尾批方案 C、式(4) `sum` 独立公式对照及 `sum/mean` 锚点倍数关系、式(5)-(6) 可分性二阶混合差分 `<1e-12`、式(7)/(9) 归一化与拼接、冻结侧参数与 BN 缓冲区 SHA-256 不变、`T_iter` 边界与 `0` 路由、Cosmo↔CMC 互换拦截与 SHA-256 篡改拦截、选轮函数不读测试集及全部 13 项 `V2` 配置开关。 | **通过** |
| 测试真实执行路径核查 | `test_integration_v1.py` 与 `v1.smoke_test` 均未使用 `Mock` 替代模型前向、反向传播、优化器更新、检查点落盘或选轮逻辑；`smoke_test` 在真实 861 条 UTD 数据上完整执行了 513 条方案 C 预训练（`[64×7, 33, 32]`）、`K=2..54` 离线质量估计及 6 项方法的真实参数更新与 `best_val.pth` 重载验证。 | **通过** |
| 日志与检查点身份校验 | 检查点仅存纯 CPU `Tensor` 与标量（禁 `Namespace`），`stage1_manifest.json` 含 12 项身份字段及 `.pth` 实时 SHA-256；实测将同结构 CMC 一阶段检查点传给 Cosmo 二阶段或篡改权重字节均立即抛 `CheckpointIdentityError`。 | **通过** |
| 选轮逻辑零测试集读取 | `select_best_epoch_from_validation(val_top1_history)` 签名仅接收验证集准确率序列；单测反转测试集准确率曲线后选中轮号恒定不变；测试集峰值仅标记 `is_diagnostic_only: true` 写入 `diagnostic_test_peak_A`。 | **通过** |
| 论文明确项未被发布默认值覆盖 | 预训练锁定 `bsz=64, lr=0.01, epochs=300, temp=0.07, uniform[0.1,0.9], Eq.(4) sum`；监督锁定 `bsz=16, lr=0.001, epochs=500, T_iter=5 真冻结, train_only, Eq.(5)-(6) 独立内积注意力`；`--warm`、`--syncBN`、`ConFusion`、CMC 非 2 视图均已显式拒绝。 | **通过** |

---

## 3. 全量回归测试执行结果

在步骤 15 提交 `8bd4c00` 上重跑完整回归套件：

- `python -B workspace/audit/check_baseline.py`：**PASS**（MD 与 CSV 69 项逐格一致）
- `python -B workspace/audit/check_matrix.py`：**PASS**（原 60 项台账与矩阵完全未变）
- `python -B -m v1.provenance`：**PASS**（22/22 `V0` 文件只读完好，`git_readonly_clean=True`）
- `python -B -m unittest discover -s workspace/tests -p "test_*.py" -v`：**Ran 18 tests in 52.517s — OK**（16 项单测 ＋ 2 项全链路多方法集成测试全部通过）
- `python -B -m v1.smoke_test`：**PASS**（真实 UTD-MHAD 数据 9 条核心路径端到端通过，产物存于 `workspace/runs/smoke_v1/` 与 `workspace/v1/SMOKE_REPORT.md`）

审核结论：`V1` 受控实现代码准确、隔离严密、验收项全部满足，准予进入步骤 17 整理最终交付说明并流转至 `needs-review`。
