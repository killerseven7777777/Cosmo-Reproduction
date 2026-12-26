# 阶段 0.5 第二人独立复核报告｜分包 4：配置与材料（8 条）

> **复核范围**：`D07, L02, L03, L06, L07, L08, L09, L10`（共 8 条，对应 [六轮审计汇总与复核交接](../六轮审计汇总与复核交接.md) 第 5 节“配置与材料”分包）。
> **独立性声明**：本报告先直接核对 `Cosmo/sample-code-UTD/` 全部 7 个入口脚本与 `data_pre.py`/`util.py`/模型文件、锁定上游 README（blob `3dfc4e6d2121589f13dcb1541544197f54507377`）、`Cosmo/LICENSE`、`Cosmo/UTD-data.zip` 及论文 §5.3.3/§6.1/§6.6，在作者声明精确匹配环境 `cosmo_py397` 中独立运行探针得出判断，最后再与 `workspace/audit/六轮证据矩阵.csv` 逐条比对分歧。

---

## 1. 复核元数据与只读自检

| 项目 | 记录值 |
| --- | --- |
| 复核者代号 / 姓名 | `zhy`（朱海洋） |
| 复核日期 | `2026-12-26` |
| 基准提交 | `main@8337e40` |
| 复核分支 | `review/zhy` |
| 锁定上游快照与 README | 上游 `7f6d849743b68d5b326834dea53c6b203b8a55f5`；README 本地锁定副本 `workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md`（Git blob SHA-1 实测：`3dfc4e6d2121589f13dcb1541544197f54507377`） |
| 作者声明复核环境 | `D:\Anaconda\envs\cosmo_py397`（Windows 64-bit，16 逻辑核 CPU，无 CUDA） |
| 精确依赖版本（实测） | Python `3.9.7` (`[MSC v.1916 64 bit (AMD64)]`)；PyTorch `1.8.1+cpu` (`CUDA: False`)；torchvision `0.9.1+cpu`；scikit-learn `0.24.2`；opencv-python `4.5.5`；numpy `1.20.3` |
| 独立运行脚本与产物 | 初探脚本：`workspace/audit/reviews/zhy_evidence/probe_pkg4.py` → `pkg4_results_py397_pt181.json`；独立扩展复核脚本：`workspace/audit/reviews/zhy_evidence/verify_pkg4_zhy.py` → `pkg4_extended_zhy.json` |
| 只读纪律与字节码控制 | 全部 Python 调用强制使用 `-B` 参数禁用 `__pycache__` 写入；未改动 `Cosmo/`、`data/`、`paper/`、`workspace/audit/问题台账.csv`、`workspace/audit/逐条复核.csv`、`workspace/audit/六轮证据矩阵.csv`；复核前后实测 `git status --short Cosmo` 均为空 |

---

## 2. 论文 §5.3.3 / README 示例 / 7 个入口脚本默认配置三方对照与快照范围清单

### 2.1 核心训练超参三方对照表

> 论文依据：[Cosmo-mobicom22-final.pdf](../../../paper/Cosmo-mobicom22-final.pdf) §5.1.2（p.6，τ=0.07）、§5.3.3（p.9，“The learning rate and batch size are set as 0.01 and 64 for contrastive learning and as 0.001 and 16 for supervised learning. Each experiment is repeated five times.”）、§6.5.2（p.11，UTD 5% 最优 T_iter=5）、§6.5.3（p.12，9 positives on [0.1, 0.9]）。
> README 依据：`workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md` L65–L86。

| 入口脚本 / 阶段 | 配置来源 | `batch_size` | `learning_rate` | `epochs` | `lr_decay_epochs` | `lr_decay_rate` | `trial`（重复/标识） | `num_workers` | 其他关键参数 / 硬编码约束 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **第一阶段：对比学习（通用声明）** | 论文 §5.3.3 | **64** | 0.01 | 未说明 | 未说明 | 未说明 | 5（实验重复） | 未说明 | `temp=0.07`、`num_positive=9`（Cosmo）；未要求衰减策略 |
| `Cosmo/main_con.py` | 脚本默认 | **32** (L36) | 0.01 (L44) | 300 (L40) | `'100,200,300'` (L46) | 0.9 (L48) | **未定义**（L97–99 引用 `opt.trial`） | 16 (L38) | `num_positive=9` (L71)，`temp=0.07` (L75)，`label_rate=5` (L65) |
| `Cosmo/main_con.py` | README L69 | **32**（显式） | 0.01（显式） | 默认 300 | 默认 `'100,200,300'` | 默认 0.9 | 未传（仍缺声明） | 默认 16 | `label_rate=5`（显式） |
| `CMC/main_con.py` | 脚本默认 | **27** (L36) | 0.01 (L44) | 300 (L40) | `'100,200,300'` (L46) | 0.9 (L48) | `'0'` (`str`, L85) | 16 (L38) | `num_positive=2` (L71)，`temp=0.07` (L75)，`method='CMC'` (L69) |
| `CMC/main_con.py` | README L75 | **32**（显式） | 0.01（显式） | 默认 300 | 默认 `'100,200,300'` | 默认 0.9 | 默认 `'0'` | 默认 16 | 保存路径含 `bsz_32`，与 `CMC/main_linear.py:142` 硬编码 `bsz_27` 冲突（R10） |
| **第二阶段 / 监督学习（通用声明）** | 论文 §5.3.3 | **16** | 0.001 | 未说明（§6.3 称 30–50 轮收敛） | 未说明 | 未说明 | **5**（实验重复） | 未说明 | “all baseline models are trained with the same hyper-parameters and labeled set” |
| `Cosmo/main_linear_iterative.py` | 脚本默认 | 16 (L34) | 0.001 (L44) | **500** (L38) | `'350,400,450'` (L46) | **0.9** (L48) | **3** (`int`, default `'3'`, L78) | 16 (L36) | `iterative_epochs=5` (L40)，`guide_flag=1` (L80)，`method='iterative'` (L59)；L146 硬拼 `bsz_32` 检查点 |
| `Cosmo/main_linear_iterative.py` | README L70 | 16（显式） | 0.001（显式） | 默认 500 | 默认 `'350,400,450'` | 默认 0.9 | 默认 **3** | 默认 16 | 显式传 `--guide_flag 1 --method iterative --label_rate 5` |
| `CMC/main_linear.py` | 脚本默认 | **27** (L34) | 0.001 (L44) | **500** (L38) | `'350,400,450'` (L46) | **0.9** (L48) | **3** (`int`, default `'3'`, L77) | 16 (L36) | `iterative_epochs=20` (L40，脚本中未使用)；L142 硬拼 `bsz_27` 检查点 |
| `CMC/main_linear.py` | README L76 | **16**（显式） | 0.001（显式） | 默认 500 | 默认 `'350,400,450'` | 默认 0.9 | 默认 **3** | 默认 16 | 显式 `--batch_size 16` 覆盖默认 `27`，使 5% 档更新步数与 Cosmo 对齐为 1000 步 |
| `supervised-baselines/attnsense_main_ce.py` | 脚本默认 / README L82 | 16 (L38) | 0.001 (L46) | **300** (L42) | `'350,400,450'` (L52) | **0.1** (L54) | **`'3'` (`str`, L77)** | 16 (L40) | README 未传 `--epochs`/`--trial`；300 轮内衰减永不触发（L09）；`trial` 为 `str` 阻断（R09） |
| `supervised-baselines/deepsense_main_ce.py` | 脚本默认 / README L83 | 16 (L37) | 0.001 (L45) | **300** (L41) | `'350,400,450'` (L51) | **0.1** (L53) | **`'3'` (`str`, L76)** | 16 (L39) | 同上（L09、R09）；`dataset` 含 `'ours'` |
| `supervised-baselines/single_main_ce.py` | 脚本默认 / README L84–85 | 16 (L37) | 0.001 (L45) | **300** (L41) | `'350,400,450'` (L51) | **0.1** (L53) | **3** (`int`, default `'3'`, L79) | 16 (L39) | README 分别传 `--modality inertial` / `skeleton`；300 轮内衰减永不触发（L09） |

### 2.2 UTD 5% 档与六档标注率下的优化器更新步数预算核验（`verify_pkg4_zhy.py` 实测）

基于实际 `data_pre.load_data` 实测样本数（5% 档：标注训练 **27** 条、未标注训练 **513** 条、测试 **215** 条）：

| 训练阶段与口径 | 样本数 N | `batch_size` | `epochs` | 每轮步数 ceil(N/bsz) | 尾批大小 | 总更新步数 | 首/末轮 LR | 有效学习率步长和 sum(lr·steps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Stage 1：论文口径（若跑 300 轮） | 513 | 64 | 300 | 9 | **1** | 2,700 | `0.01 → 0.0081` | 24.3900 |
| Stage 1：Cosmo 默认 / README / CMC README | 513 | 32 | 300 | 17 | **1** | 5,100 | `0.01 → 0.0081` | 46.0700 |
| Stage 1：CMC 脚本默认 | 513 | 27 | 300 | 19 | 27 | 5,700 | `0.01 → 0.0081` | 51.4900 |
| Stage 2：Cosmo 默认与 README | 27 | 16 | 500 | 2 | 11 | **1,000** | `0.001 → 0.000729` | 0.9439 |
| Stage 2：CMC 脚本默认 | 27 | **27** | 500 | **1** | 27 | **500** | `0.001 → 0.000729` | **0.47195** |
| Stage 2：CMC README（`--batch_size 16`） | 27 | **16** | 500 | **2** | 11 | **1,000** | `0.001 → 0.000729` | **0.9439** |
| 监督基线（AttnSense/DeepSense/SingleModal）默认与 README | 27 | 16 | **300** | 2 | 11 | **600** | `0.001 → 0.001`（恒定） | 0.6000 |

多档位（5%–40%）监督阶段总更新步数对照：

| 标注档位 | 标注样本数 | Cosmo / CMC(README, bsz=16, 500ep) | CMC(默认 bsz=27, 500ep) | 三监督基线 (bsz=16, 300ep) | bsz=16 尾批大小 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | 27 | 1,000 | 500 | 600 | 11 |
| 10% | 54 | 2,000 | 1,000 | 1,200 | 6 |
| 15% | 81 | 3,000 | 1,500 | 1,800 | **1**（触发 R02 尾批 BN 异常） |
| 20% | 108 | 3,500 | 2,000 | 2,100 | 12 |
| 30% | 162 | 5,500 | 3,000 | 3,300 | 2 |
| 40% | 216 | 7,000 | 4,000 | 4,200 | 8 |

### 2.3 本地快照覆盖范围与论文实验材料对照清单

| 论文实验/材料模块 | 论文位置 | 本地快照 `Cosmo/`（`8337e40`）现状 | 上游锁定 README（`7f6d849`）说明 |
| --- | --- | --- | --- |
| UTD-MHAD 样例代码（Cosmo / CMC / AttnSense / DeepSense / SingleModal） | §5.3.2, §6.1, 表 2, 图 11(b), 图 15–16 | **存在**（`Cosmo/sample-code-UTD/` 共 20 个 `.py` 文件） | L28 明确标注 `sample-code-UTD // sample code of each approach on the UTD dataset` |
| UTD-MHAD 预处理数据包 `UTD-data.zip` | §6.1 表 1（写 864 条）, 表 2（写测试 216 条） | **部分存在**：仅含 `split-6-2/test`（215 对）与 `split-6-2/train/label-27-5-percent`（27 标注 + 619 未标注 = 646 对；合计 861 对 = 1,722 个 `.npy`）；无 10%/15%/20%/30%/40% 目录，无原始预处理/归一化拟合脚本 | L56 仅列 `UTD-data` 压缩包，L64 指示解压到 `sample-code-UTD` |
| USC-HAD 数据集与完整训练代码 | §3, §6.1 表 1（38,312 条）, 表 2, 图 11(a), 图 12–14 | **缺失**（仅在 7 个入口的 `--dataset` `choices` 中保留 `'USC-HAR'` 字符串及若干注释数组，实际读取器仍硬读 UTD） | 无本地 USC 目录或脚本 |
| 自采多模态数据集（RGB/Depth/IMU/mmWave Radar）与代码 | §6.1 表 1（30 人 3,434 条）, 表 2, 图 10, 图 11(c), 图 12–14, §6.6 | **缺失**（仅 4 个入口 `--dataset` `choices` 留有 `'ours'` 字符串；20 个 `.py` 仅在注释中出现 `depth`） | 无自采数据或代码 |
| CPC 基线 | §5.3.2, 图 11(a) | **缺失**（本地 20 个 `.py` 零命中 `CPC` / `predictive`） | L88 提供外链：`https://github.com/harkash/contrastive-predictive-coding-for-har` |
| 离线数据质量评估（Hopkins 统计量 + K-means Silhouette → QoM 权重） | §5.2.1, 图 7（IMU 0.26 / Depth 0.74） | **缺失**（20 个 `.py` 零命中 `hopkins` / `silhouette` / `kmeans`；`Cosmo/cosmo_model_guide.py:156` 直接硬编码 `[0.3, 0.7]`） | L19 概述云端评估数据质量，未附离线脚本 |
| Jetson TX2 边缘端训练/推理时延与能耗评测脚本 | §5.3.1, §6.6 表 3, 图 17 | **缺失**（20 个 `.py` 零命中 `jetson` / `tx2` / `energy` / `power`） | 无 TX2 部署或功耗测量脚本 |
| 仓库根级 `README.md` 与 `materials/` | — | 本地 `Cosmo/` 工作目录不含 `README.md` 与 `materials/`（仅含 `LICENSE`、`UTD-data.zip`、`sample-code-UTD/`）；上游 README 单独锁定于 `workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md` | L58–60 列出 `README.md` 与 `materials` |

---

## 3. 逐条独立复核记录（8 条）

### 3.1 `D07`

- **编号**：`D07`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`（分支 `review/zhy`）；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、PyTorch `1.8.1+cpu`、torchvision `0.9.1+cpu`、scikit-learn `0.24.2`、opencv-python `4.5.5`、numpy `1.20.3`）。
- **原始位置**：
  - 论文：[Cosmo-mobicom22-final.pdf](../../../paper/Cosmo-mobicom22-final.pdf) §5.3.3（p.9）、§6.5.3（p.12）；
  - 锁定上游 README：`workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md` L65–L86；
  - 7 个入口脚本 `parse_option()` 及检查点路径：
    - `Cosmo/sample-code-UTD/Cosmo/main_con.py:36,40,44,46,48,97-99`
    - `Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py:34,38,40,44,46,48,78,146`
    - `Cosmo/sample-code-UTD/CMC/main_con.py:36,40,44,46,48,85`
    - `Cosmo/sample-code-UTD/CMC/main_linear.py:34,38,40,44,46,48,77,142`
    - `Cosmo/sample-code-UTD/supervised-baselines/attnsense_main_ce.py:38,42,46,52,54,77`
    - `Cosmo/sample-code-UTD/supervised-baselines/deepsense_main_ce.py:37,41,45,51,53,76`
    - `Cosmo/sample-code-UTD/supervised-baselines/single_main_ce.py:37,41,45,51,53,79`
- **是否隔离及隔离内容**：否（静态 AST 解析 7 个入口 `add_argument` 源码定义，并直接只读调用原始 `Cosmo/data_pre.py` 的 `load_data` 确认 5% 档真实样本规模，未改动任何源码，未运行端到端训练）。
- **实际观察或反例**：
  1. **三方超参显式分歧**：论文 §5.3.3 声明对比学习 `lr=0.01, bsz=64`、监督学习 `lr=0.001, bsz=16`、重复 `5` 次且所有基线采用相同超参；README 示例命令则对对比学习传 `--batch_size 32`、对监督与全部基线传 `--batch_size 16`，但未传 `--epochs` 与 `--trial`；而脚本默认值中，`CMC/main_con.py` 与 `CMC/main_linear.py` 的 `--batch_size` 均为 `27`（且 `CMC/main_linear.py:142` 硬编码加载 `bsz_27` 检查点，与 README L75 的 `32` 冲突），五个监督/评测脚本 `--trial` 默认均为 `3`（且 `attnsense`/`deepsense` 为 `str`），两套两阶段监督默认 `epochs=500, lr_decay_rate=0.9`，而三个监督基线默认 `epochs=300, lr_decay_rate=0.1`（且 300 轮内衰减不触发）。
  2. **5% 档实测样本数与更新步数预算差异**：在 `cosmo_py397` 调用 `Cosmo/data_pre.load_data` 实测 5% 档未标注训练 `513` 条、标注训练 `27` 条、测试 `215` 条。由此推算监督阶段更新预算：
     - `Cosmo/main_linear_iterative.py`（默认与 README 均 `bsz=16, epochs=500`）：`ceil(27/16) × 500 = 2 × 500 = 1000` 步，有效学习率步长和 `0.94390`；
     - `CMC/main_linear.py`（脚本默认 `bsz=27, epochs=500`）：`ceil(27/27) × 500 = 1 × 500 = 500` 步（单步全批梯度），有效学习率步长和 `0.47195`（恰好为 Cosmo 的一半）；
     - `CMC/main_linear.py`（按 README L76 显式传 `--batch_size 16`, `epochs=500`）：`2 × 500 = 1000` 步，有效学习率步长和 `0.94390`（与 Cosmo 一致）；
     - 三个监督基线（默认与 README 均 `bsz=16, epochs=300`）：`2 × 300 = 600` 步，有效学习率步长和 `0.60000`（比 Cosmo/CMC 少 400 步且全程恒定 `0.001`）。
  3. **第一阶段对比学习步数预算差异**：513 条按论文 `bsz=64`（若 300 轮）为 `9 × 300 = 2700` 步（尾批 1 条）；按 Cosmo 默认 / README `bsz=32` 为 `17 × 300 = 5100` 步（尾批 1 条）；按 CMC 默认 `bsz=27` 为 `19 × 300 = 5700` 步（整除无余数）。
  4. **证据边界**：上述步数均为基于代码与命令参数的条件推算；默认参数或示例命令不同，不能直接反推论文作者实际实验时采用了脚本默认值。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg4.py`；`workspace/audit/reviews/zhy_evidence/pkg4_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/verify_pkg4_zhy.py`；`workspace/audit/reviews/zhy_evidence/pkg4_extended_zhy.json`；`workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md`。
- **与现有结论的分歧**：与 `workspace/audit/六轮证据矩阵.csv`（判定 `确认`、建议处理 `训练语义修复`）**完全一致，无分歧**。本独立复核补充了完整 7 脚本 × 全参数三方对照表、第一阶段对比步数（2700/5100/5700 步）、监督阶段 5%–40% 全六档步数矩阵及有效学习率步长和，同时严格保持“区分默认配置与 README 示例、不以默认值反推作者实跑”的边界。
- **建议处理**：`训练语义修复`

---

### 3.2 `L02`

- **编号**：`L02`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`（分支 `review/zhy`）；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、numpy `1.20.3`）。
- **原始位置**：
  - 数据包：`Cosmo/UTD-data.zip` 及解压副本 `Cosmo/sample-code-UTD/UTD-data/split-6-2/`；
  - 三套数据读取器：`Cosmo/sample-code-UTD/Cosmo/data_pre.py:78-154,160-199`、`Cosmo/sample-code-UTD/CMC/data_pre.py:77-153,159-198`、`Cosmo/sample-code-UTD/supervised-baselines/data_pre.py:77-153,159-198`。
- **是否隔离及隔离内容**：否（只读遍历 `Cosmo/UTD-data.zip` 全部条目与磁盘 `.npy` 文件，并在 `Cosmo/sample-code-UTD/Cosmo` 下直接调用原始 `data_pre.load_class_data_single` 复测 `label_rate=5,10,15,20,30,40` 及 `25` 的真实行为）。
- **实际观察或反例**：
  1. **压缩包结构精确核验（并修正初探过滤细节）**：`Cosmo/UTD-data.zip` 共 1,753 个条目，其中 9 条为 macOS 资源元目录 `__MACOSX/...`、9 条为 `.DS_Store`，有效业务条目 1,744 条，含 `.npy` 文件精确为 `1,722` 个，与解压目录 `Cosmo/sample-code-UTD/UTD-data/` 的 `1,722` 个 `.npy` 文件集合完全一致（`zip_equals_extracted_npy_set: true`）。注意初探脚本 `probe_pkg4.py` 因未排除 `__MACOSX/` 前缀导致路径切分 `split("/")[3]` 多出一个 `'train'`；在 `verify_pkg4_zhy.py` 排除 `__MACOSX/` 后实测 `UTD-data/split-6-2/train/` 下**仅有唯一目录** `['label-27-5-percent']`。
  2. **训练池与测试池统计**：`label-27-5-percent/label` 含 IMU 27 条 + 骨架 27 条，`unlabel` 含 IMU 619 条 + 骨架 619 条，两者完全互斥，合计训练池 `646` 对（`27×6×4 - 2`，缺失 `a8_s1_t4`、`a23_s6_t4`）；`test` 含 `215` 对（`27×2×4 - 1`，缺失 `a27_s8_t4`），与训练池完全互斥，总有效 UTD 样本 `861` 对（1,722 个 `.npy`）。
  3. **代码六档声明与原样调用报错**：三套 `data_pre.py` 的六档 `label_rate`（`5, 10, 15, 20, 30, 40`）映射目录名与 `label_file_name` 名单逐项完全一致（`all_three_data_pre_identical_rate_tables: true`）。直接调用 `load_class_data_single('inertial', 0, flag, rate)` 实测：
     - `rate=5`（`label-27-5-percent`）：`flag=1` 与 `flag=3` 均正常返回；
     - `rate=10`（`label-54-10-percent`）：`flag=1` 报 `FileNotFoundError: ... 'label-54-10-percent/label/inertial/a1_s6_t3_inertial.npy'`，`flag=3` 报 `FileNotFoundError: ... 'label-54-10-percent/unlabel/inertial/a1_s1_t1_inertial.npy'`；
     - `rate=15, 20, 30, 40`（`label-81-15-percent`, `label-108-20-percent`, `label-162-30-percent`, `label-216-40-percent`）：`flag=1` 与 `flag=3` 均以同样路径缺失报 `FileNotFoundError`；
     - 顺带核对非支持档 `rate=25`（关联 C06）：报 `UnboundLocalError: local variable 'label_file_name' referenced before assignment`。
  4. **高档位可重建性核验**：对 `10/15/20/30/40%` 五档名单（分别 54、81、108、162、216 条）逐条核对：均无重复 ID、均满足每类精确 `rate/5` 条且覆盖全部 27 类、受试者严格限于 `s1..s6`（与 `s7..s8` 测试池交集为空），且 **100% 全部 ID 的 IMU 与骨架 `.npy` 均已存在于现有 5% 压缩包的 646 条训练池（`label ∪ unlabel`）中**。因此不需外部数据即可在工作区副本按官方名单无损重构其余 5 档，但不能向原始 `Cosmo/UTD-data.zip` 或 `Cosmo/sample-code-UTD/UTD-data/` 补写。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg4.py`；`workspace/audit/reviews/zhy_evidence/pkg4_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/verify_pkg4_zhy.py`；`workspace/audit/reviews/zhy_evidence/pkg4_extended_zhy.json`；`Cosmo/UTD-data.zip`。
- **与现有结论的分歧**：与 `workspace/audit/六轮证据矩阵.csv`（判定 `确认`、建议处理 `无需修复`）**完全一致，无分歧**。本独立复核补充了排除 `__MACOSX` 后的精确压缩包审计（并指正 `probe_pkg4.py` 中因 `__MACOSX/` 产生的 `'train'` 伪目录名），实测了 5 个缺失档位的精确 `FileNotFoundError` 及双模态 100% 池内可重构性。按交接文档第 3 节对 `无需修复` 的定义（不修改原始资料与算法，若后续执行图 11(b) 多档复现则在 `workspace/` 副本另建数据路由并标注来源），维持 `无需修复`。
- **建议处理**：`无需修复`

---

### 3.3 `L03`

- **编号**：`L03`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`（分支 `review/zhy`）；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`）。
- **原始位置**：
  - 仓库快照目录：`Cosmo/` 全部顶层与 `Cosmo/sample-code-UTD/` 全部 20 个 `.py` 文件；
  - 锁定上游 README：`workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md` L26–L60, L88；
  - 论文对照：[Cosmo-mobicom22-final.pdf](../../../paper/Cosmo-mobicom22-final.pdf) §5.2.1（p.7 图 7）、§5.3.1–§5.3.2（p.8–9）、§6.1（p.9 表 1）、§6.6（p.12 表 3 与图 17）。
- **是否隔离及隔离内容**：否（全量枚举 `Cosmo/` 文件树、对全部 20 个 `.py` 文件做关键词全文扫描并逐项对照论文与锁定上游 README）。
- **实际观察或反例**：
  1. **文件树清点**：本地 `Cosmo/` 顶层仅含 3 项：`LICENSE`、`UTD-data.zip`、`sample-code-UTD/`（内含 `Cosmo/` 6 个 `.py`、`CMC/` 6 个 `.py`、`supervised-baselines/` 8 个 `.py`，共计 20 个 `.py` 文件，以及解压的 `UTD-data/split-6-2/`）。注意本地 `Cosmo/` 快照中不含上游 README L58–60 所列的 `README.md` 与 `materials/`，上游 README 单独锁定于 `workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md`（SHA-1 `3dfc4e6d2121589f13dcb1541544197f54507377`）。
  2. **20 个 `.py` 源码全文检索结果**：
     - `hopkins`：0 命中；`silhouette|kmeans|KMeans`：0 命中（§5.2.1 离线质量估计流程缺失，`Cosmo/cosmo_model_guide.py:156` 直接硬编码 `init_score = np.array([0.3, 0.7])`）；
     - `\bCPC\b|predictive`：0 命中；
     - `jetson|tx2|energy|power`：0 命中；
     - `radar|depth`：仅在三套 `data_pre.py` 的注释中出现 6 次（`# except a8_s1_t4_depth, a23_s6_t4_depth, a27_s8_t4_depth`），无任何 Depth 或 mmWave Radar 加载/模型代码；
     - `USC` / `'ours'`：仅作为未接线的 `--dataset` argparse `choices` 字符串出现（7 处 `USC-HAR`，4 处 `'ours'`），不存在对应的 USC-HAD 或自采数据集预处理、加载器与模型实现。
  3. **限定边界（为何不是无条件缺陷）**：锁定上游 README 第 28 行明确将发布代码定位为 `sample-code-UTD // sample code of each approach on the UTD dataset`（即本身声明为 UTD 样例快照而非全论文完整复现包），且第 88 行明确给出 USC 上 CPC 基线的外部实现链接：`* Note: For the CPC baseline on the USC dataset, please refer to <a href="https://github.com/harkash/contrastive-predictive-coding-for-har">this repo</a>.`。因此本项只刻画**当前锁定快照的覆盖边界**，不能延伸为“作者从未在其他位置保存或提供相关代码/数据”。
- **独立判定**：`限定成立`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg4.py`；`workspace/audit/reviews/zhy_evidence/pkg4_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/verify_pkg4_zhy.py`；`workspace/audit/reviews/zhy_evidence/pkg4_extended_zhy.json`；`workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md`。
- **与现有结论的分歧**：与 `workspace/audit/六轮证据矩阵.csv`（判定 `限定成立`、建议处理 `无需修复`）**完全一致，无分歧**。本独立复核补充了 20 个 `.py` 源码的 8 组关键词全量扫描证据（证实 Hopkins/Silhouette/TX2/CPC/Radar/Depth 实现均为 0 命中），以及本地 `Cosmo/` 目录未随带 `README.md` 与 `materials/` 的快照细节。
- **建议处理**：`无需修复`

---

### 3.4 `L06`

- **编号**：`L06`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`（分支 `review/zhy`）；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`）。
- **原始位置**：
  - 锁定上游 README：`workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md` L38–L44（Project Structure 中的 CMC 树）与 L72–L77（Quick Start 中的 CMC 命令）；
  - 实际目录：`Cosmo/sample-code-UTD/CMC/`。
- **是否隔离及隔离内容**：否（直接逐行比对锁定上游 README 文本与 `Cosmo/sample-code-UTD/CMC/` 实际文件名）。
- **实际观察或反例**：
  1. **README 目录树（L38–L44）原文本**：
     - L39: `main_con.py/`（存在）
     - L40: `main_linear_iterative.py/`（**不存在**，系从 L32 Cosmo 段复制粘贴残留）
     - L41: `data_pre.py/`（存在）
     - L42: `cosmo_design.py/`（**不存在**，复制粘贴残留）
     - L43: `cosmo_model_guide.py/`（**不存在**，复制粘贴残留）
     - L44: `util.py/`（存在）
  2. **磁盘实际文件清单**（`Cosmo/sample-code-UTD/CMC/`）：`cmc_design.py`、`cmc_model.py`、`data_pre.py`、`main_con.py`、`main_linear.py`、`util.py`。目录树中 6 个文件名错列 3 个（`main_linear_iterative.py` → `main_linear.py`、`cosmo_design.py` → `cmc_design.py`、`cosmo_model_guide.py` → `cmc_model.py`）。
  3. **README 内部自相矛盾**：Quick Start L75–L76 实际启动命令为 `python3 main_con.py ...` 与 `python3 main_linear.py ...`，使用了正确的 `main_linear.py`，直接与同文档 L40 的 `main_linear_iterative.py` 矛盾。
  4. **顺带记录的次要文档瑕疵**：L26 标题拼写 `Project Strcuture`、L34 `quality-quided`、L56 写 `UTD-data` 而实际文件为 `UTD-data.zip`、且树中所有 `.py` 文件后误带目录斜杠 `/`；均属上游文档编辑瑕疵，不影响源码执行。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg4.py`；`workspace/audit/reviews/zhy_evidence/pkg4_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/verify_pkg4_zhy.py`；`workspace/audit/reviews/zhy_evidence/pkg4_extended_zhy.json`；`workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md`。
- **与现有结论的分歧**：与 `workspace/audit/六轮证据矩阵.csv`（判定 `确认`、建议处理 `无需修复`）**完全一致，无分歧**。
- **建议处理**：`无需修复`

---

### 3.5 `L07`

- **编号**：`L07`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`（分支 `review/zhy`）；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`）。
- **原始位置**：
  - 锁定上游 README：`workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md` L97–L98；
  - 许可证文件：`Cosmo/LICENSE` L1–L21。
- **是否隔离及隔离内容**：否（逐字核对两个原始文本文件）。
- **实际观察或反例**：
  1. **`Cosmo/LICENSE` 原文（L1–L9）**：标准 `MIT License`（`Copyright (c) 2022 Xiaomin OUYANG`），第 5–9 行明文授予“without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software”。
  2. **锁定上游 README 原文（L98）**：在 `# Citation` 节下明文声称：`The code of this project are made available for non-commercial, academic research only. If you would like to use the code of this project, please cite the following paper:`。
  3. **冲突事实与边界**：MIT 许可允许不受限制的商业使用、再许可与销售，而 README 第 98 行声明“仅限非商业、学术研究使用”，两份上游官方文件的授权表述存在直接文字矛盾。本复核仅客观记录文本差异，不对最终法律效力作司法裁断；本课题属于非商业学术课程复现，遵循两者的交集（仅作学术研究并规范引用论文）且不修改上游 `LICENSE`。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg4.py`；`workspace/audit/reviews/zhy_evidence/pkg4_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/verify_pkg4_zhy.py`；`workspace/audit/reviews/zhy_evidence/pkg4_extended_zhy.json`；`Cosmo/LICENSE`；`workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md`。
- **与现有结论的分歧**：与 `workspace/audit/六轮证据矩阵.csv`（判定 `确认`、建议处理 `无需修复`）**完全一致，无分歧**。
- **建议处理**：`无需修复`

---

### 3.6 `L08`

- **编号**：`L08`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`（分支 `review/zhy`）；`D:\Anaconda\envs\cosmo_py397`（Windows 16 逻辑核 CPU，Python `3.9.7`、PyTorch `1.8.1+cpu`、scikit-learn `0.24.2`、numpy `1.20.3`）。
- **原始位置**：
  - 7 个入口脚本 `--num_workers` 默认值 `16`：`Cosmo/main_con.py:38`、`Cosmo/main_linear_iterative.py:36`、`CMC/main_con.py:38`、`CMC/main_linear.py:36`、`supervised-baselines/attnsense_main_ce.py:40`、`supervised-baselines/deepsense_main_ce.py:39`、`supervised-baselines/single_main_ce.py:39`；
  - 5 个监督/评估入口 `val_loader` 设置 `shuffle=True`：`Cosmo/main_linear_iterative.py:132`、`CMC/main_linear.py:129`、`supervised-baselines/attnsense_main_ce.py:141`、`supervised-baselines/deepsense_main_ce.py:140`、`supervised-baselines/single_main_ce.py:151`；
  - 三套 `data_pre.py` 的 Dataset 返回签名：`Multimodal_dataset.__getitem__`（L31–41 返回 `(sensor_data1, sensor_data2, activity_label)`）与 `Unimodal_dataset.__getitem__`（L59–66 返回 `(sensor_data, activity_label)`），均未返回样本 ID/索引。
- **是否隔离及隔离内容**：是（局部隔离实测）：不修改 `Cosmo/` 原代码，在 `verify_pkg4_zhy.py` 中直接加载真实 UTD 5% 标注训练集（27 条）与完整测试集（215 条），使用 `supervised-baselines/attnsense_model.py` 原始 `MyUTDmodel` 经过 8 轮真实 SGD 更新以产生多类别非退化预测，再在 `model.eval()` + `torch.no_grad()` 下用一个只读包装类 `IndexedDataset` 附加原始样本序号 `idx`，对比 `shuffle=False` 与 3 个不同随机种子（`0, 1, 2026`）的 `shuffle=True` 评估输出、按 ID 还原顺序、后续训练 RNG 序列以及 Windows `num_workers=0` vs `num_workers=2` 遍历开销（避免在 Windows 直接拉起 16 进程引发页面文件/内存冲击）。
- **实际观察或反例**：
  1. **静态核实全覆盖**：7/7 脚本默认 `num_workers=16`；5/5 含 `val_loader` 的评估脚本均写死 `shuffle=True`；3/3 `data_pre.py` 的两个 Dataset 类 `__getitem__` 均不返回样本索引或文件名。
  2. **评估指标排列不变性（非准确率计算错误）**：在 215 条真实 UTD 测试样本上，经 8 轮 SGD 后的真实 `MyUTDmodel`（`eval()` 模式）预测覆盖 14 个不同类别，基准（`shuffle=False`）指标为 `Acc=10.232558%`、`Macro-F1=0.084848`、`avg_loss=3.32574159`。在 `seed=0, 1, 2026` 三组 `shuffle=True` 实测中：
     - `acc_equal`: 三组均为 `True`（精确相等）；
     - `macro_f1_equal`: 三组均为 `True`（精确相等）；
     - `confusion_equal`: 三组均为 `True`（27×27 混淆矩阵逐元素相等）；
     - `loss_abs_diff`: 分别为 `5.66e-8`、`1.11e-8`、`5.43e-8`（仅浮点求和顺序舍入差）。
  3. **样本级预测对齐失效与“通过样本 ID 还原预测顺序”实测验证**：
     - 未附带样本 ID 时，`shuffle=True` 收集到的原始 `pred_list` 顺序与基准顺序大面积错位：`seed=0` 错位 `153/215` 条、`seed=1` 错位 `148/215` 条、`seed=2026` 错位 `142/215` 条（`raw_pred_order_matches_ref: False`，`raw_label_order_matches_ref: False`），无法直接与测试样本 ID 对齐用于逐样本误差分析或模型间配对检验（如 McNemar 检验）。
     - 在 `IndexedDataset` 随批返回样本 ID 后，将打乱输出按 `sample_id` 升序重排：三组种子均实现 **`restored_pred_exact_match: True`**、**`restored_label_exact_match: True`**，逐样本 27 维 logits 最大绝对误差仅 `4.77e-7` / `5.96e-7` / `7.15e-7`（CPU 批维度 BLAS 浮点舍入量级），证实只要保留样本 ID 即可无损还原预测顺序，而将 `val_loader` 改为 `shuffle=False` 则是更简洁的工程根治方案。
  4. **独立复核新增两项实测证据（原六轮矩阵未显式测试）**：
     - **Windows `spawn` 多进程实测开销**：因 `Multimodal_dataset` 已将 215 条张量全量常驻内存，在 `cosmo_py397`（Windows `spawn`）遍历一遍测试集，`num_workers=0` 仅需 `0.0022 s`，而仅设为 `num_workers=2` 就飙升至 `2.5323 s`（慢 **1,151 倍**）；默认 `num_workers=16` 在 Windows 及 Jetson TX2（6 核）等资源受限环境下极易造成严重进程启动开销或内存/句柄瓶颈（但仍遵守边界：本机未强跑 16 进程，不声称必然资源耗尽）。
     - **全局 RNG 状态污染副作用**：固定 `torch.manual_seed(123)`，先遍历一遍 `val_loader(shuffle=False)` 后取 `torch.randperm(27)` 前 10 项为 `[21, 25, 7, 5, 1, 14, 11, 0, 19, 16]`；若改为遍历 `val_loader(shuffle=True)`，同一位置后续 `torch.randperm(27)` 前 10 项变为 `[1, 13, 11, 20, 16, 24, 7, 15, 25, 5]`（`val_shuffle_perturbs_subsequent_rng: True`）。即每轮验证打乱都会额外消耗全局 CPU RNG，从而隐性改变下一轮训练的 batch 划分与 Dropout 随机轨迹。
- **独立判定**：`限定成立`（限定在于：`val_loader(shuffle=True)` 不扭曲 `eval()` 态下的总体 Top-1/Macro-F1/混淆矩阵，且本机未实测 16 进程资源耗尽；但对样本级可追溯性、Windows/边缘端多进程开销与跨轮 RNG 可复现性构成明确工程问题）。
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg4.py`；`workspace/audit/reviews/zhy_evidence/pkg4_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/verify_pkg4_zhy.py`；`workspace/audit/reviews/zhy_evidence/pkg4_extended_zhy.json`。
- **与现有结论的分歧**：与 `workspace/audit/六轮证据矩阵.csv`（判定 `限定成立`、建议处理 `运行修复`）**判定与建议处理完全一致**；且本独立复核把该条从原矩阵的“静态核对”升级补充为 `cosmo_py397` 真实 215 样本真实网络实测，补齐了样本 ID 还原预测顺序验证、Windows 多进程实测开销（`0.0022 s` vs `2.5323 s`）与 `val_loader` 污染后续训练 RNG 轨迹的新反例。
- **建议处理**：`运行修复`

---

### 3.7 `L09`

- **编号**：`L09`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`（分支 `review/zhy`）；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、PyTorch `1.8.1+cpu`、numpy `1.20.3`）。
- **原始位置**：
  - 三个监督基线入口：`Cosmo/sample-code-UTD/supervised-baselines/attnsense_main_ce.py:42,46,52,54,311-312`、`deepsense_main_ce.py:41,45,51,53,313-314`、`single_main_ce.py:41,45,51,53,320-321`；
  - 学习率调度函数：`Cosmo/sample-code-UTD/supervised-baselines/util.py:45-56`（对照 `Cosmo/util.py:44-55`、`CMC/util.py:44-55`）。
- **是否隔离及隔离内容**：是（隔离调用原调度函数）：直接导入 `supervised-baselines/util.py` 的原始 `adjust_learning_rate`，配单个 `torch.nn.Parameter` 与真实 `torch.optim.SGD`，逐轮记录 `epoch=1..300`（默认）、`1..500`（若调高轮数）、`cosine=True`（余弦模式）以及第一阶段（`100,200,300`）与第二阶段（`350,400,450`, `decay=0.9`）的完整学习率序列。
- **实际观察或反例**：
  1. **监督基线默认配置（`epochs=300, lr=0.001, lr_decay_epochs=[350,400,450], lr_decay_rate=0.1, cosine=False`）实测**：
     - 调度器判定式为严格大于 `steps = np.sum(epoch > np.asarray(args.lr_decay_epochs))`（`util.py:52`）；
     - 实测 `epoch=1..300` 全程唯一学习率集合 `unique_lrs = [0.001]`，**跳变次数 = 0**；
     - 即使到 `epoch=350`，学习率仍为 `0.001`；首次衰减仅发生在 `epoch=351`（`0.001 → 0.0001`），随后 `epoch=401`（`→ 1e-5`）、`epoch=451`（`→ 1e-6`）。
  2. **非默认配置与相邻阶段对照实测**：
     - 若开启 `--cosine`（300 轮）：余弦调度绕开 `lr_decay_epochs`，实测正常衰减（`epoch=1` 为 `0.00099997`，`epoch=300` 降至 `eta_min = 1e-6`）；
     - 第一阶段预训练（`Cosmo/main_con.py`、`CMC/main_con.py`，默认 `epochs=300, lr=0.01, lr_decay_epochs=[100,200,300], lr_decay_rate=0.9`）：因严格 `>` 判断，实测仅在 `epoch=101`（`0.01 → 0.009`）与 `epoch=201`（`→ 0.0081`）发生两次衰减，第三个节点 `300` 同样在 300 轮内不可达；
     - 第二阶段监督（`Cosmo/main_linear_iterative.py`、`CMC/main_linear.py`，默认 `epochs=500, lr=0.001, lr_decay_epochs=[350,400,450], lr_decay_rate=0.9`）：实测在 `epoch=351, 401, 451` 依次降至 `0.0009`、`0.00081`、`0.000729`。
  3. **设计边界与与 D07 的耦合提醒**：论文 §5.3.3 未规定学习率衰减策略，300 轮恒定 `0.001` 本身不能直接判为论文错误（可能是从 500 轮模板复用参数后有意或无意保留恒定学习率），不应单凭本项擅自向 300 轮内插入衰减点；但需特别提示：**若后续在 `D07` 修复中把监督基线 `epochs` 统一提升至 `500` 轮以对齐 Cosmo/CMC，则会意外激活监督基线原本处于休眠状态的 `lr_decay_rate=0.1`（351–500 轮骤降 1000 倍至 `1e-6`，远剧烈于 Cosmo/CMC 的 `0.9` 倍至 `7.29e-4`）**，因此 `D07` 统一轮数时须同步显式锁定各方法调度策略。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg4.py`；`workspace/audit/reviews/zhy_evidence/pkg4_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/verify_pkg4_zhy.py`；`workspace/audit/reviews/zhy_evidence/pkg4_extended_zhy.json`。
- **与现有结论的分歧**：与 `workspace/audit/六轮证据矩阵.csv`（判定 `确认`、建议处理 `无需修复`）**判定与建议处理一致，无分歧**。本独立复核额外指出两点工程细节：(1) 严格 `>` 导致第一阶段 `lr_decay_epochs='100,200,300'` 中的 `300` 节点同样不可达；(2) `L09` 与 `D07` 存在强耦合——一旦 `D07` 将监督基线 `epochs` 改为 `500`，原休眠的 `lr_decay_rate=0.1` 将在 351 轮被意外激活，须在 `D07` 修复方案中一并决策。
- **建议处理**：`无需修复`

---

### 3.8 `L10`

- **编号**：`L10`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`（分支 `review/zhy`）；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、PyTorch `1.8.1+cpu`、numpy `1.20.3`）。
- **原始位置**：
  - 三套数据读取器 `load_data` 与 `load_class_data_single`：`Cosmo/sample-code-UTD/Cosmo/data_pre.py:160-199,217-258`、`CMC/data_pre.py:159-198,217-258`、`supervised-baselines/data_pre.py:159-198,216-257`；
  - 关联跨项（Top-5 越界 `C03`）：`Cosmo/util.py:27-41` 及 5 个监督入口的 `accuracy(output, labels, topk=(1, 5))` 调用。
- **是否隔离及隔离内容**：否（在 `cosmo_py397` 直接导入 `Cosmo/data_pre.py` 与 `Cosmo/util.py`，通过临时包裹 `np.load` 记录实际访问文件名并测试 `num_class=3` 下全部三种 `train_test_flag=1/2/3` 及 `accuracy(..., topk=(1, 5))`）。
- **实际观察或反例**：
  1. **全三种读取模式均严格按前缀 `0..num_class-1` 加载前 k 类**：`load_data`（L223）循环写死 `for class_id in range(num_of_total_class):`，在 `num_class=3, label_rate=5` 下实测：
     - `flag=1`（标注训练）：精确加载 3 条 `['a1_s6_t3', 'a2_s5_t4', 'a3_s3_t4']`，返回标签 `y = [0, 1, 2]`（仅 `a1, a2, a3`）；
     - `flag=2`（测试集）：精确加载 24 条（`a1, a2, a3` × `s7, s8` × `t1..t4`），前 10 条为 `a1_s7_t1..a1_s8_t4, a2_s7_t1, a2_s7_t2`，`y` 取值严格限于 `{0, 1, 2}`；
     - `flag=3`（未标注训练）：扫描加载 69 个文件（每类 23 条），经随机采样返回 57 条，类前缀严格限于 `['a1', 'a2', 'a3']`，`y` 取值严格限于 `{0, 1, 2}`。
     - 无法通过命令行参数指定任意非前缀动作子集（例如 `[a5, a12, a20]`），且归一化仍沿用硬编码的 27 类全局常数。
  2. **与 `C03` 的实测联动验证**：当 `num_class=3`（任何 `< 5` 的类别数）传入 `Cosmo/util.py:accuracy(torch.randn(4, 3), torch.tensor([0, 1, 2, 0]), topk=(1, 5))` 时，直接抛出 `RuntimeError: selected index k out of range`；而 `num_class=5` 可正常通过。
  3. **边界定位**：论文 UTD 主任务为完整 27 类（`num_class=27`），前缀加载不影响论文原任务；任意选类属于课程子集扩展或小规模冒烟测试需求，不属于论文原任务的算法错误。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg4.py`；`workspace/audit/reviews/zhy_evidence/pkg4_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/verify_pkg4_zhy.py`；`workspace/audit/reviews/zhy_evidence/pkg4_extended_zhy.json`。
- **与现有结论的分歧**：与 `workspace/audit/六轮证据矩阵.csv`（判定 `确认`、建议处理 `无需修复`）**完全一致，无分歧**。本独立复核补充了 `flag=2`（测试 24 条）与 `flag=3`（未标注 69→57 条）的完整前缀加载实测，并在 `cosmo_py397` 同步复核了与 `C03` 的 Top-5 越界联动。
- **建议处理**：`无需修复`

---

## 4. 分包 4 汇总统计表

### 4.1 8 条逐条独立复核结果一览

| 编号 | 主题摘要 | 六轮矩阵判定 | `zhy` 独立判定 | 判定分歧 | 六轮建议处理 | `zhy` 建议处理 | 处理分歧 | 独立复核核心新增实证 / 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `D07` | 论文 §5.3.3 / README / 7 脚本配置与步数预算差异 | 确认 | **确认** | 无 | 训练语义修复 | **训练语义修复** | 无 | 补全 7 脚本三方参数表、两阶段更新步数（500 vs 1000 vs 600；2700/5100/5700）与六档步数矩阵 |
| `L02` | `UTD-data.zip` 仅含 5% 目录，其余 5 档有名单无目录 | 确认 | **确认** | 无 | 无需修复 | **无需修复** | 无 | 排除 `__MACOSX` 修正伪目录计数；实测 5 档 `FileNotFoundError` 与 646 池 100% 双模态可重构性 |
| `L03` | 公开快照仅含 UTD 样例，缺 USC/自采/TX2/本地 CPC/QoM | 限定成立 | **限定成立** | 无 | 无需修复 | **无需修复** | 无 | 20 源码 8 组关键词全扫零命中；补记本地 `Cosmo/` 无 `README.md`/`materials/`；尊重 README L28/L88 边界 |
| `L06` | README 目录树误列 CMC 3 个文件名，与磁盘和 Quick Start 冲突 | 确认 | **确认** | 无 | 无需修复 | **无需修复** | 无 | 逐行核对 L38–44 vs 实际文件 vs L75–76；补记拼写与尾斜杠瑕疵 |
| `L07` | `Cosmo/LICENSE`（MIT）与 README L98（仅非商业学术）冲突 | 确认 | **确认** | 无 | 无需修复 | **无需修复** | 无 | 逐字核对 `LICENSE` L1–21 与 README L98，仅记文字差异 |
| `L08` | 默认 `num_workers=16`、`val_loader` `shuffle=True` 且无样本 ID | 限定成立 | **限定成立** | 无 | 运行修复 | **运行修复** | 无 | **升级为真实网络实测**：确认指标不变、原始预测错位 142–153/215、按 ID 100% 精确还原；新增 Windows `spawn` 1,151× 耗时实测与 RNG 污染反例 |
| `L09` | 三监督基线默认 300 轮触不及 350/400/450 衰减点 | 确认 | **确认** | 无 | 无需修复 | **无需修复** | 无 | 逐轮实测 1..300 恒定 `0.001`、351 才降；补充 Stage 1 的 `300` 节点亦不可达，及与 `D07` 调高至 500 轮时的 `0.1` 骤降耦合警示 |
| `L10` | `--num_class` 仅按前缀加载 `a1..ak`，不支持任意选类 | 确认 | **确认** | 无 | 无需修复 | **无需修复** | 无 | 实测 `flag=1/2/3` 均严格前缀 `a1..a3`（3 / 24 / 57 条），并联动复核 `num_class=3` 触发 `C03` Top-5 越界 |

### 4.2 判定分布与建议处理统计

| 维度 | 类别 | 条数 | 对应编号 |
| --- | --- | ---: | --- |
| **独立判定分布** | 确认 | 6 | `D07, L02, L06, L07, L09, L10` |
| | 限定成立 | 2 | `L03, L08` |
| | 待证 | 0 | — |
| | 排除 | 0 | — |
| **建议处理分布** | 运行修复 | 1 | `L08` |
| | 训练语义修复 | 1 | `D07` |
| | 方法重建 | 0 | — |
| | 无需修复 | 6 | `L02, L03, L06, L07, L09, L10` |
| **与六轮矩阵一致性** | 判定与建议处理均一致 | 8 / 8 | 全部 8 条（零分歧；其中 `L08` 补充真实网络与 Windows 多进程/RNG 实证，`L09` 补充与 `D07` 耦合警示） |
