# 阶段 0.5 第二人独立复核总汇（zhy｜朱海洋）

> 组内校订：原报告及生成归档证据的脚本见提交`2df7001`。本版校正证据边界，未改动复核者的逐项判定和建议。详见[复核校订记录](复核校订记录.md)。

- **复核者**：`zhy`（朱海洋，第二人独立复核员）
- **日期**：`2026-12-26`
- **基准提交 / 工作分支**：`main@8337e40`（上游锁定快照 `7f6d849`） / `review/zhy`
- **按README所列版本搭建的CPU复核环境**：`D:\Anaconda\envs\cosmo_py397`（Windows 64-bit CPU，无 CUDA）：
  - `Python 3.9.7`、`PyTorch 1.8.1+cpu`、`torchvision 0.9.1+cpu`、`scikit-learn 0.24.2`、`opencv-python 4.5.5`、`numpy 1.20.3`
  - 刻意不安装 README Requirements 未声明的 `tensorboard_logger` 与 `apex`，核对仅按清单准备依赖时的表现，不代表作者实际机器的完整环境。
- **只读边界自检**：全部 Python 调用强制携带 `-B`；未修改 `Cosmo/`、`data/`、`paper/`、根目录 `MEMORY.md` 以及 `workspace/audit/` 原台账与六轮证据矩阵；`git diff` 为空，所有新增记录与实测证据仅位于 `workspace/audit/reviews/`。

---

## 1. 交付物索引

| 分包 | 覆盖条目数 | 稳定编号范围 | 独立复核报告 | 独立探针与证据 |
|---|---:|---|---|---|
| 分包 1：核心组件与因果 | 15 | `T01–T05, D01–D06, P01, P05, Q02, Q03` | [zhy_pkg1_core.md](zhy_pkg1_core.md) | `zhy_evidence/probe_pkg1.py`, `pkg1_results_py397_pt181.json`, `fig15_calibration_overlay.png` |
| 分包 2：数据与评测 | 17 | `T06–T09, E01–E05, P02–P04, L04, L05, Q01, X01, X02` | [zhy_pkg2_data_eval.md](zhy_pkg2_data_eval.md) | `zhy_evidence/probe_pkg2.py`, `pkg2_results_py397_pt181.json`, `probe_pkg2_extra.py`, `pkg2_extra_py397_pt181.json` |
| 分包 3：入口与兼容 | 20 + 2 候选 | `R01–R10, C01–C06, T10–T12, L01` + `候选甲/乙` | [zhy_pkg3_entrypoints_compat.md](zhy_pkg3_entrypoints_compat.md) | `zhy_evidence/probe_pkg3.py`, `pkg3_results_py397_pt181.json`, `upstream_README_7f6d849.md` |
| 分包 4：配置与材料 | 8 | `D07, L02, L03, L06–L10` | [zhy_pkg4_config_materials.md](zhy_pkg4_config_materials.md) | `zhy_evidence/probe_pkg4.py`, `pkg4_results_py397_pt181.json`, `verify_pkg4_zhy.py`, `pkg4_extended_zhy.json` |
| 全量自动校验 | 60 + 2 候选 | 覆盖 11 项必填字段 + 证据路径 + 矩阵交叉核对 | 本汇总 | `zhy_evidence/check_zhy_reviews.py`（已通过） |

---

## 2. 60 条稳定编号复核统计（对照 `六轮证据矩阵.csv`）

### 2.1 主处理方向 × 独立判定交叉表（60 条）

| 主处理方向 | 确认 | 限定成立 | 待证（同意待证） | 排除 | 合计 | 与矩阵主处理分歧 |
|---|---:|---:|---:|---:|---:|---:|
| 运行修复 | 18 | 10 | 0 | 0 | **28** | 0 |
| 训练语义修复 | 8 | 1 | 0 | 0 | **9** | 0 |
| 方法重建 | 4 | 1 | 0 | 0 | **5** | 0 |
| 无需修复 | 8 | 5 | 3 | 2 | **18** | 0 |
| **合计（`zhy` 独立判定）** | **38** | **17** | **3** | **2** | **60** | **0** |
| 对照：`六轮证据矩阵.csv` | 36 | 19 | 3 | 2 | 60 | — |

### 2.2 全部判定级别分歧（共 2 项，建议处理均一致）

| 编号 | 矩阵判定 | `zhy` 独立判定 | 建议处理（一致） | 分歧理由摘要 |
|---|---|---|---|---|
| `R10` | `限定成立` | **`确认`** | `运行修复` | 事实层一致；但 README 官方 CMC 两阶段命令（L75 `bsz_32` → L76 `bsz_27`）必然断链，且两套二阶段脚本对 `--ckpt` 无条件拼接硬编码后缀（传入任何完整 `.pth` 路径必然损坏），而 Cosmo 唯一匹配的 `bsz=32` 又必然撞 `R02`。 |
| `C05` | `限定成立` | **`确认`** | `运行修复` | `CMC/cmc_design.py:FeatureConstructor` 函数体内零次读取 `num_positive`，实测 `k ∈ {0,1,2,5,9}` 输出逐比特相同；“二模态固定两视图本身合理”决定修复方式，不改变该参数完全无效的事实。 |

---

## 3. 作者声明环境（Python 3.9.7 + PyTorch 1.8.1）关键补测与新增发现

1. **8 条 README 命令原环境双层重放（`L01, R01, R03, R06, R09, R10`）**：
   - 在严格按 README Requirements 搭建的 `cosmo_py397` 环境中，**8 条命令原样执行 0/8 可启动**：6 条顶层报 `ModuleNotFoundError: No module named 'tensorboard_logger'`（`L01`），`Cosmo/main_linear_iterative.py` 报 `NameError: name 'guide_flag' is not defined`（`R03`），`CMC/main_linear.py` 报 `FileNotFoundError` 且硬拼 `bsz_27`（`R10` 线索）。
   - 占位日志包并拦截建目录后，6条命令仍遇到其他阻断；IMU和骨架均到达日志构造处并主动停止。另设`num_workers=0`、`epochs=1`、`trial=1`，用空日志器并拦截模型与结果保存，两个单模态入口各完成1轮训练和验证。**不代表默认300轮、3次重复或真实落盘成功。**
2. **`C01` 原环境关键定案（补齐六轮矩阵留白）**：
   - 在作者声明版本 PyTorch `1.8.1+cpu` 中，`torch.load` 签名无 `weights_only` 参数，原代码加载 `save_model` 生成的含 `argparse.Namespace` 完整包**直接成功**；
   - **新发现跨版本修复陷阱**：PyTorch `1.8.1` 显式传 `weights_only=False` 会反报 `TypeError: 'weights_only' is an invalid keyword argument for Unpickler()`。后续可考虑将配置转为基础类型字典，另测新旧版本兼容性；本次未验证该修复。
3. **核心组件与数据评测新增定量证据**：
   - **`T01`**：原环境双模式实测均更新全部 `66/66` 参数张量；无学习纯模式切换（BN 统计冻结）产生均值差 **`0.118404`** 的规则方波；若跳过 `adjust_learning_rate` 留 `lr=1e-4`，可观测到 BN 前 8 个卷积偏置的 float32 舍入细节。
   - **`D06` / `D04`**：真实 `N=64, P=9` 批次（576 锚点，8 正 / 567 负 / 575 分母）float64 统一均值归约下损失差 `1.78e-15`、梯度差 `2.08e-17`；`D04` 独立种子混合二阶差分 `0.020915` vs 式 (5)–(6) 基线 `0.0`。
   - **`P01` / `P05`**：经叠加校验图 [fig15_calibration_overlay.png](zhy_evidence/fig15_calibration_overlay.png) 确认 `Fig15(b)` 右图 10 点读数（`push=0.7219` 吻合正文 `0.722`，最小 `arm_cross=0.4360`，跨度 **`0.2859 > 0.20`**，5/10 低于 `0.58384`、3/10 低于 `0.50`）；`Fig15(a)` `AttnSense=33.90%`（误差棒下界 `30.65%` 仍高于表 2 `29.30%`）。
   - **`T06`、`E02/E05`**：按自然顺序重算861条数据，10项归一化常数最大绝对误差为0；单模态入口未保存`record_acc`。
   - **`L08`**：用27条监督数据对AttnSense做8轮诊断性SGD。三次打乱测试顺序，准确率、宏F1和混淆矩阵均未变；按数据集索引可还原预测类别。固定`num_workers=0`时改变`shuffle`，后续CPU随机排列不同。另固定`shuffle=False`，在该Windows机器各遍历一次，0和2个加载进程分别耗时0.0022秒和2.5323秒。两项测试不能合并归因。
   - **`L09`**：若将监督基线延长至500轮且保持原调度，学习率在第351、401、451轮各降至上一步的十分之一，累计缩小1000倍；不是第351轮一次下降1000倍。

---

## 4. 两项未编号候选与阶段 0.5 组内决议建议

| 议题 | `zhy` 独立意见 | 理由与验收要点 |
|---|---|---|
| **候选甲**（`--syncBN` 缺 `apex` 报 `NameError`） | **建议增号（`C07`），归入 `运行修复`（条件项）** | 全部 5 个脚本原环境实测均触发，触发开关与缺失依赖均独立于 `L01`；修复时可明确报错拒绝或改用原生 `SyncBatchNorm`。 |
| **候选乙**（Cosmo ↔ CMC 一阶段 74 项 `state_dict` 双向严格加载兼容） | **建议增号（`C08`），归入 `运行修复`（与 `R10` 联动）** | 同一UTD数据集的不同方法和标注率元数据下，内存交叉加载与编码器前向成功，未跑第二阶段完整入口；修复 `R10` 开放自定义 `--ckpt` 后须校验检查点元信息（`method/dataset/label_rate/split`）。 |
| **`R10` / `C05` 判定分歧** | 提请组内确认定级（不影响修复清单） | 双方在事实与 `运行修复` 动作上完全一致，仅定级为 `确认` 还是 `限定成立`。 |
| **本机未覆盖边界** | 单列保留，不超范围外推 | ① 本机无多 GPU（`C02` 为 CPU 模拟）；② 本机无 PyTorch 2.6+/2.10（`C01` 2.10 侧沿用前人实测）；③ `UTD-data.zip` 仅含 5% 目录（10%–40% 为同 ID 重定向实测）。 |
| **`Q01–Q03` 待证命题** | **全部维持 `待证`（同意待证）** | 分别缺原始逐次选轮/混淆矩阵日志、获准后的同起点配对训练实验、2022-07-17 之前的实验期源码快照；不据此作有利或不利推断。 |

---

## 5. 阶段 0.5 停止点声明

第二人复核已归档，PR#1已合入远端`main`。短程诊断和单批更新不属于正式复现。依据[计划](../../PLAN.md)和[交接要求](../六轮审计汇总与复核交接.md)，组内仍需裁决定级、候选增号及修复边界；**尚未授权修改训练实现、正式训练或改写课程报告与PPT。**
