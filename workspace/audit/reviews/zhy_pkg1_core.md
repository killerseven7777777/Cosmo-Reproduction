# Cosmo 阶段 0.5 独立复核报告｜分包 1：核心组件与因果（15 条）

## 1. 复核元数据与只读自检声明

| 字段 | 内容 |
|---|---|
| 分包范围 | 分包 1：核心组件与因果（15 条：`T01, T02, T03, T04, T05, D01, D02, D03, D04, D05, D06, P01, P05, Q02, Q03`） |
| 复核者代号 | `zhy`（朱海洋，第二人独立复核员） |
| 复核日期 | `2026-12-26` |
| 基准提交与分支 | 基准提交 `main@8337e40`；当前复核分支 `review/zhy` |
| 复核执行环境 | 作者 README 精确匹配环境 `D:\Anaconda\envs\cosmo_py397`：`Python 3.9.7`、`PyTorch 1.8.1+cpu`、`torchvision 0.9.1+cpu`、`scikit-learn 0.24.2`、`opencv-python 4.5.5`、`numpy 1.20.3`（全部探针均以 `python -B` 运行，禁止在源码树生成 `__pycache__`；硬件为 CPU，无多卡 CUDA 环境） |
| 独立复核方法 | 直接阅读 `Cosmo/sample-code-UTD/` 原始源码、论文原文 `paper/Cosmo-mobicom22-final.pdf`（第 1–14 页）及原始图表 `paper/original/Fig02.png, Fig07.png, Fig08.png, Fig09.png, Fig15.png, Fig16.png, Table02.png`；独立编写并运行验证脚本 `workspace/audit/reviews/zhy_evidence/probe_pkg1.py`，输出实测数据 `workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json` 与图 15 标定叠加校验图 `workspace/audit/reviews/zhy_evidence/fig15_calibration_overlay.png`；全部独立结论定稿后再与 `workspace/audit/六轮证据矩阵.csv` 逐条比对分歧。未抄录 `C1.md`、`C2.md`、`C3.md`、`编码器与特征距离.md`。 |
| 只读自检声明 | 严格遵守“仅写入 `workspace/audit/reviews/`”纪律，未修改 `Cosmo/`、`data/`、`paper/` 及 `workspace/audit/` 既有台账与证据矩阵，未执行 `git commit`。复核结束前核验 `git status --short Cosmo` 为空、`git status --short` 仅包含 `workspace/audit/reviews/` 下新增复核文件。 |

---

## 2. 核心组件独立实测摘要

### 2.1 C1：融合对比学习（`D02`、`D06`、`Q03`）
- **特征增强采样（`D02`）**：对 `Cosmo/sample-code-UTD/Cosmo/cosmo_design.py` 中 `FeatureConstructor` 注入正交基向量 $e_1=(1,0), e_2=(0,1)$ 反查融合权重，在默认 `num_positive=9` 下两次调用逐元素完全一致，输出固定等距网格 `[(0.1,0.9), (0.2,0.8), ..., (0.9,0.1)]`，而非论文式 (3) 所称的随机采样 $\alpha_{jk}\in[0,1]$。进一步测试 `num_positive=5, 10, 12` 证实：因其固定公式为 `np.arange(1, num_positive+1)/10`，`P=5` 仅产生非对称区间 `[0.1..0.5]`，`P=12` 产生越界与负权重 `(1.1, -0.1)`、`(1.2, -0.2)`，无法通过仅调整 `num_positive` 复现图 16(a) 的 `[0.2,0.8]`、`[0.3,0.7]`、`[0.4,0.6]` 区间。
- **对比融合损失（`D06`）**：在真实 UTD 未标注 5% 分支批次（$N=64, P=9$，共 576 锚点）上用 `float64` 独立按 sample-first 重写论文式 (4)，并与原 `ConFusionLoss` 逐项比对。每个锚点实际包含 **8** 个正样本（$P-1$）、**567** 个负样本（$P(N-1)$）与 **575** 个分母项（$PN-1$），程序掩码完全符合式 (4) 的 $\sum_{a\in S\setminus\{s\}}$，并未漏计正样本；论文 §5.1.2 正文称“分母有 $P\times(N-1)$ 项（包含正负样本）”为正文算术笔误。代码与式 (4) 的唯一数学差异在于外层取均值而非求和（比值精确等于 `576.0000000000001`）以及非默认温度下的 SupCon 缩放因子 $\tau/\tau_{\text{base}}$（测试 $\tau=0.1, \tau_{\text{base}}=0.07$ 得比值 `1.4285714285714286 == 0.1/0.07`）。在默认 $\tau=\tau_{\text{base}}=0.07$ 且统一均值归约下，损失绝对差 **`1.776e-15`**，梯度最大绝对差 **`2.082e-17`**。
- **版本证据边界（`Q03`）**：核验 `workspace/audit/source_manifest.csv` 与 `git ls-tree -r 8337e40`（按 LF 规范化消除 Windows 检出 CRLF 差异），全部 20 个 `.py` 文件的 LF SHA-256（20/20）与 git blob（20/20）与清单完全一致；`cosmo_design.py` 从最早公开提交 `0221e28` 到上游 `7f6d849`、本地 `76a0d15` 及当前 `8337e40` 均为同一 blob `14ee2cae751c0a6ab79fe7a58adad22db2aec0f6`。但因缺少论文实验期间内部快照与提交时间线，无法断定固定网格是实验时原代码还是发版前改写。

### 2.2 C2：交替融合训练（`T01`、`T02`、`T03`、`T04`、`T05`、`P05`）
- **假冻结与双侧更新（`T01`）**：隔离 `R03` 与 `R05` 后，在真实 UTD 5% 监督批次（`bsz=16`）上直接调用原 `main_linear_iterative.train()`：
  - 按 `main()` 真实顺序（先执行 `adjust_learning_rate`，两侧学习率均为 `0.001`）：`epoch=1`（`model.train(), clf.eval()`）与 `epoch=5`（`model.eval(), clf.train()`）均更新全部 **`66/66`** 个参与监督的参数张量（编码器 `32/32` + 分类器 `34/34`；冻结的 `head_*` `12/12` 为 `0` 更新），最大梯度分别为 `enc=4.028e-3 / clf=3.996e-2`（ep1）与 `enc=9.165e-1 / clf=1.849e-1`（ep5）。切换 `train()/eval()` 仅改变 `BatchNorm` 统计缓冲更新（ep1 仅编码器 16 个 `running_*` 更新，ep5 仅分类器 10 个 `running_*` 更新）与 `Dropout` 开关，未冻结任何一侧梯度或优化器步进。
  - 独立补充发现：若刻意跳过 `adjust_learning_rate` 保持 `lr=[1e-4, 1e-3]`，`epoch=1`（`model.train()`）下编码器为 `24/32` 更新，未变的恰好是紧邻 `BatchNorm` 之前的 8 个卷积偏置（批均值抵消其梯度至 `5.5e-10`–`2.8e-9`，且 `lr*wd=1e-8` 低于 float32 半 ULP `5.96e-8`）；而在 `epoch=5`（`model.eval()`）下 BN 改用 `running_mean`，此 8 个偏置反而恢复真实梯度并更新（`32/32`）。无论哪种顺序，处于 `eval()` 态的一侧均全量更新，核心结论完全一致。
  - **零学习模式切换方波反例**：严格不执行参数更新（`torch.no_grad()`），仅按 `int(ep/5)%2` 在 20 轮间切换 `train()/eval()`，在 BN 统计演进下两模式均值差 **`0.027150`**（跨边界跳变 `-0.045060 / +0.043295 / +0.098429 / -0.109277`），在 BN 统计亦冻结（`momentum=0`）下呈规则方波，均值差 **`0.118404`**（跨边界跳变 `-0.118066 / +0.119839 / -0.117912 / +0.116607`）。由此证明论文图 9(a) 的方波形态本身不足以证成交替冻结。
- **学习率覆盖与控制流缺陷（`T02`–`T05`）**：
  - `T02`：Cosmo（step 与 cosine 两种调度）和 CMC 的优化器虽将编码器学习率设为 `1e-4`，但第 1 轮调用 `adjust_learning_rate` 即被统一覆盖为 `1e-3`（第 351/401/451 轮按 `0.9^k` 同步衰减）。
  - `T03`：同批同初值连续运行 10 轮，`--method iterative` 与 `--method finetune` 逐轮损失与模型/分类器状态哈希完全一致（`a71dd4e36c673ae6` / `e8422d6e975376f0`）；源码中 `opt.method` 仅用于参数声明与末尾打印。
  - `T04`：传入 `--iterative_epochs 0` 在 `train()` 首行即抛出 `ZeroDivisionError: division by zero`。
  - `T05`：1-indexed 轮次 `range(1, 501)` 与 `int(epoch/T_iter)%2` 错位，`T_iter=5` 时首段仅 4 轮（1–4）、末轮 500 单独 1 轮，共 100 个边界轮次错位；`T_iter=10/20/50` 分别错位 50/25/10 轮（`T_iter=20` 时总 E/C 轮次失衡为 259 vs 241）。
- **图 15(a) 与表 2 / 图 16 核对（`P05`）**：独立像素标定 `paper/original/Fig15.png` 左图（7 刻度拟合最大残差 `0.0865%`，并经视觉叠加图核验）：`AttnSense` 柱高 **`33.90%`**（误差棒 `[30.65%, 37.14%]`），显著高于表 2 所报 UTD 5% 的 `29.30%`（高出 **`+4.60 pp`**，且表 2 数值低于该柱误差棒下界）；`Cosmo with C1` = **`52.18%`**、`Cosmo with C1+C2` = **`56.58%`**（`+4.40 pp`）、`full-fledged Cosmo` = **`60.98%`**（`+4.40 pp`，与表 2 的 `60.93%` 吻合在 `0.05 pp` 内）。同步标定图 16(b) 得 `None=56.75%` vs `T_iter=5` 为 `60.04%`（`+3.29 pp`），图 16(a) `[0.1,0.9]=60.90%`、`[0.4,0.6]=53.46%` 与论文 §6.5.1 正文 `60.93% / 53.48%` 误差均 $\le 0.03\text{ pp}$。

### 2.3 C3：质量引导注意力融合（`D01`、`D04`、`P01`）
- **质量先验来源与边界（`D01`）**：全仓 20 个 `.py` 文件检索 `hopkins|silhouette|kmeans|cluster|quality` 命中 0 处；`cosmo_model_guide.py:153` 硬编码 `init_score = [0.3, 0.7]`；论文图 7 的 UTD 质量示例针对 **IMU (`0.26`) 与 Depth (`0.74`)**，并非 UTD 实验所用的 Skeleton，数值亦非 `[0.3, 0.7]`；且式 $q_j = H(x_j)/c_j$ 在 $c_j=|k_j^*-C|=0$ 时抛出 `ZeroDivisionError`。
- **联合 MLP vs 式 (5)–(6) 不可分反例（`D04`）**：式 (5)–(6) 按单模态独立打分，其二模态对数几率 $\log(\beta_1^{(Attn)}/\beta_2^{(Attn)})=s_1(z_1)-s_2(z_2)$ 必满足混合二阶差分恒为 `0`。对 `Attn`（隔离 R05，`guide=0`，`float64`）输入四组合张量测得混合二阶差分为 **`0.020914778720780763`**（而严格可分式 (5)–(6) 基线为 `0.0`），直接证明两者不等价；同时验证式 (7) 质量混合与式 (9) 加权拼接在代码中准确执行（最大绝对误差均为 `0.0`）。
- **图 15(b) 右图 10 点读数与 `weight_revise` 上下界（`P01`）**：解析推导并用原函数 `weight_revise` 实测确认：在默认末层 `Tanh` + `init_score=[0.3,0.7]` + `lamda=0.8` 下，最终骨架权重严格落在 **`(0.58384058, 0.73615942)`**（最大跨度 `0.152319`）；即便去掉末层 `Tanh`，在 `[0.3,0.7], lamda=0.8` 下仍落在 **`[0.56, 0.76]`**；对任意共享常量先验只要 `lamda=0.8`，全动作跨度上界为 **`0.20`**。独立标定 `paper/original/Fig15.png` 右图（6 刻度拟合最大残差 `0.00027`）并经视觉叠加图核验全部 **10 个蓝点**：`swipe_left=0.4499`、`arm_cross=0.4360`、`draw_x=0.6206`、`boxing=0.5955`、`tennis_swing=0.5147`、`push=0.7219`（与论文 §6.4.2 声明 `0.722` 仅差 `0.0001`）、`pickup_throw=0.7022`、`jog=0.6241`、`sit2stand=0.4397`、`stand2sit=0.5319`。其中 **5/10** 点低于 `0.58384`（且 5 点低于 `0.56`、**3/10** 点低于 `0.50`），跨度 **`0.2859`** 超过 `0.20` 上限。

### 2.4 编码器、RNN 架构与跨模态距离（`D03`、`D05`、`Q02`）
- **GRU 递推轴（`D03`）**：以真实 UTD 输入实测全 6 条监督路径前向挂钩，CNN 输出为 IMU `[bsz, 16, 118, 4]` 与 Skeleton `[bsz, 16, 24, 7, 1]`，各模型 `view(bsz, 16, -1)` 均将 **16 个卷积通道**作为 `nn.GRU(..., batch_first=True)` 的序列步长，而将时间轴（118 / 24）与空间/传感器轴压平进特征维（472 / 168 / 拼接 640）。
- **GRU 模块归属位置（`D05`）**：遍历模块树确认 `Cosmo` 与 `CMC` 的预训练模型 `MyUTDModelFeature`（含 `Encoder`）内均 **0 个 RNN/GRU/LSTM**，`nn.GRU(640, 120, 2, batch_first=True)` 仅存在于监督阶段随机初始化的 `LinearClassifierAttn` 中，与论文 §5.3.3 “编码器为 CNN + RNN、分类器为 MLP”不符。
- **跨模态距离与灾难性遗忘边界（`Q02`）**：编码器裸特征维度不等（7552 vs 2688），无法直接算余弦距离；在 128 维单位球面构造正交旋转 `Q`（严格保持模态内 Gram 矩阵最大差 `9.992e-16` 与线性可分性），跨模态平均余弦距离即由 `0.7204` 变为 `1.0188`（反号变为 `1.2796`）。加之图 15(b) 左图缺测距层、对齐和聚合说明，且缺少同起点受控配对训练实验，故是否发生灾难性遗忘仍属待证。

---

## 3. 逐条独立复核记录（全部 15 条）

### T01
- **编号**：`T01`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / numpy 1.20.3）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py:165-167, 174-179, 196-211, 313-317, 323-328`；论文 §5.2.2（p. 8）与 Fig. 8–9（p. 8）
- **是否隔离及隔离内容**：是。因原 `main_linear_iterative.py:142` 缺 `opt.`（R03）且 `cosmo_model_guide.py:170-171` `Attn.__init__` 签名错误（R05），探针仅隔离 `Attn.__init__` 构造缺陷，保留原 `Attn.forward`、`weight_revise`、`LinearClassifierAttn`、`MyUTDModelFeature` 与原 `mli.train()` 函数本体，并在真实 UTD 5% 监督批次（`bsz=16`）上实测。
- **实际观察或反例**：
  1. 按 `main()` 真实顺序（先调用 `adjust_learning_rate`，两侧 `lr=[0.001, 0.001]`）：`epoch=1`（`model.training=True, clf.training=False`）单步后，编码器 **`32/32`**、分类器 **`34/34`**（合计 **`66/66`** 个参与监督的参数张量）全部更新，仅冻结的 `head_*` `0/12` 不变；最大梯度 `enc=4.028e-3, clf=3.996e-2`，最大参数变化 `enc=4.034e-6, clf=3.997e-5`，BN 缓冲仅编码器 `16` 个更新、分类器 `0` 个更新。`epoch=5`（`model.training=False, clf.training=True`）单步后，编码器 **`32/32`**、分类器 **`34/34`**（合计 **`66/66`**）同样全部更新，`head_*` `0/12` 不变；最大梯度 `enc=9.165e-1, clf=1.849e-1`，最大参数变化 `enc=9.165e-4, clf=1.849e-4`，BN 缓冲仅分类器 `10` 个更新、编码器 `0` 个更新。
  2. 补充对照（未先调 `adjust_learning_rate`，保持 `lr=[1e-4, 1e-3]`）：`epoch=1`（`model.train()`）下编码器为 `24/32` 更新（未变的恰好是 BN 前 8 个卷积偏置 `features.{0,4,8,12}.bias`，因批均值抵消其损失梯度至 `5.46e-10`–`2.79e-9` 且 `lr*wd=1e-8` 低于 float32 舍入阈值 `5.96e-8`），但处于 `eval()` 态的分类器仍 **`34/34`** 全更新；`epoch=5`（`model.eval()`）下 BN 改用 `running_mean`，此 8 个偏置反而恢复梯度使编码器 **`32/32`** 全更新、分类器 **`34/34`** 全更新。
  3. 零学习模式切换反例（`torch.no_grad()`，权重零更新，连续 20 轮按 `int(ep/5)%2` 切换模式）：BN 统计演进时两模式损失均值 `3.302046` vs `3.329196`（绝对差 **`0.027150`**，边界跳变 `4->5: -0.045060`、`9->10: +0.043295`、`14->15: +0.098429`、`19->20: -0.109277`）；BN 统计亦冻结（`momentum=0`）时呈规则方波，两模式均值 `3.305394` vs `3.186990`（绝对差 **`0.118404`**，边界跳变 `-0.118066 / +0.119839 / -0.117912 / +0.116607`）。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c2.T01`）；`paper/original/Fig09.png`
- **与现有结论的分歧**：**无分歧（判定与处理方向完全一致）**。补充贡献：在作者声明环境 PyTorch 1.8.1+cpu 复验 `66/66` 全量更新，并额外揭示未调 `adjust_learning_rate` 时 `lr=1e-4` 下 BN 前 8 个卷积偏置的 float32 舍入细节，以及 BN 冻结态下幅度更规则（`0.118404`）的无学习方波反例。
- **建议处理**：`训练语义修复`

---

### T02
- **编号**：`T02`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py:313-317, 323-324`；`Cosmo/sample-code-UTD/Cosmo/util.py:44-56`；`Cosmo/sample-code-UTD/CMC/main_linear.py:305-309, 316-317`；`Cosmo/sample-code-UTD/CMC/util.py:44-56`；论文 §5.3.3（p. 9）
- **是否隔离及隔离内容**：是。隔离 Cosmo `Attn.__init__`（R05），分别构造与原入口一致的双参数组 `SGD`（`lr=[1e-4, 1e-3]`），调用原 `util.adjust_learning_rate()` 检查阶梯衰减（`cosine=False`）与余弦退火（`cosine=True`）下的逐轮学习率。
- **实际观察或反例**：
  - Cosmo（step 衰减）：初始化 `before_epoch1 = [0.0001, 0.001]`；`epoch=1` 调用后即变为 `[0.001, 0.001]`；`epoch=100, 350` 保持 `[0.001, 0.001]`；`epoch=351` 变为 `[0.0009, 0.0009]`；`epoch=401` 为 `[0.00081, 0.00081]`；`epoch=451..500` 为 `[0.000729, 0.000729]`。
  - Cosmo（cosine 退火）：`epoch=1` 即覆盖为 `[0.0009999973, 0.0009999973]`，全程两组相等直至 `epoch=500` 的 `0.000729`。
  - CMC：`before_epoch1 = [0.0001, 0.001]`，`epoch=1` 调用后同样被覆盖为 `[0.001, 0.001]`。
  - 论文核对：§5.3.3（p. 9）仅规定监督阶段学习率为 `0.001`，未要求对编码器使用 `0.0001`。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c2.T02_cosmo_step`, `c2.T02_cosmo_cosine`, `c2.T02_cmc`）
- **与现有结论的分歧**：**无分歧**。同意“覆盖事实成立，但统一 `0.001` 与论文不冲突，后续修复应按论文保留统一学习率作为基准，而非擅自强行改为差分学习率”。
- **建议处理**：`训练语义修复`

---

### T03
- **编号**：`T03`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py:59-60, 174-179, 347`；论文 §6.4.1（p. 11）与 Fig. 15(a)
- **是否隔离及隔离内容**：是。隔离 `R05` 后，在相同随机种子（`seed=99`）与同一真实 UTD 5% 批次上分别设置 `opt.method='iterative'` 与 `opt.method='finetune'`，逐轮同步设置随机种子并执行 10 轮 `adjust_learning_rate + mli.train()`。
- **实际观察或反例**：
  - 源码全文检索 `method` 仅命中 2 处：L59 参数定义（`choices=['iterative', 'finetune']`）与 L347 控制台打印（`print("confusion_result_labelrate_{:,}_{}:".format(opt.label_rate, opt.method))`），训练循环完全未读取 `opt.method`。
  - 10 轮配对实测：两条分支逐轮训练损失完全相等（`losses_identical = True`），最终模型参数哈希同为 `a71dd4e36c673ae6`，分类器参数哈希同为 `e8422d6e975376f0`。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c2.T03`）
- **与现有结论的分歧**：**无分歧**。
- **建议处理**：`训练语义修复`

---

### T04
- **编号**：`T04`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py:40-41, 174`；论文 §6.5.2（p. 11：“directly supervised training (i.e., 0 epoch)”）与 Fig. 16(b)（x 轴 `None`）
- **是否隔离及隔离内容**：是。隔离 `R05`，以 `opt.iterative_epochs = 0`、`epoch = 1` 调用原 `mli.train()`。
- **实际观察或反例**：在进入首批迭代前的第 174 行 `int(epoch / opt.iterative_epochs) % 2` 立即抛出 `ZeroDivisionError: division by zero`。正整数 `iterative_epochs`（如默认 `5`）不触发此异常；且图 16(b) 标注为 `None`，论文并未在命令行层面文档化 `--iterative_epochs 0`。
- **独立判定**：`限定成立`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c2.T04`）；`paper/original/Fig16.png`
- **与现有结论的分歧**：**无分歧**。
- **建议处理**：`训练语义修复`

---

### T05
- **编号**：`T05`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py:174-179, 323`；论文 §5.2.2（p. 8，每 $T_{iter}$ 轮交替一次）与 Fig. 16(b)
- **是否隔离及隔离内容**：否（直接按原循环 `for epoch in range(1, 501)` 与原分支表达式 `(int(epoch / T_iter) % 2) == 0` 枚举验证，无需改动模型或输入）。
- **实际观察或反例**：
  - 默认 `T_iter=5`：前 15 轮模式序列为 `EEEE CCCCC EEEEE C`，首段 E 仅持续 **4 轮**（`epoch 1..4`），随后按 5 轮切换（`5..9` 为 C、`10..14` 为 E、…、`495..499` 为 C），末轮 `500` 单独 **1 轮**为 E；虽然总计仍为 250E / 250C，但与 1-indexed 标准 5 轮分块 `((epoch-1)//5)%2` 相比，恰有 **`100/500`** 个边界轮次（`5, 10, 15, ..., 500`）错位。
  - 独立扩展核对图 16(b) 其余周期：`T_iter=10` 错位 `50` 轮（首段 1–9，末轮 500 单独 1 轮）；`T_iter=20` 错位 `25` 轮（首段 1–19，末轮 500 为 C，且总 E/C 轮次失衡为 **`259` vs `241`**）；`T_iter=50` 错位 `10` 轮（首段 1–49，末轮 500 单独 1 轮）。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c2.T05`）
- **与现有结论的分歧**：**无分歧**。额外补充了 `T_iter=10, 20, 50` 下的边界错位及 `T_iter=20` 的总轮次失衡（259E vs 241C）。
- **建议处理**：`训练语义修复`

---

### D01
- **编号**：`D01`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/cosmo_model_guide.py:146-162`（尤见 L153 `init_score = np.array([0.3, 0.7])`）；论文 §5.2.1（p. 7–8）与 Fig. 7（p. 7）
- **是否隔离及隔离内容**：否（全仓 20 个 `.py` 文件静态正则检索 + 论文公式 $q_j = H(x_j)/c_j$ 边界验证 + 原始图 7 与 §6.1 对照）。
- **实际观察或反例**：
  1. 对 `Cosmo/sample-code-UTD/` 下全部 20 个 `.py` 文件检索 `hopkins|silhouette|kmeans|cluster|quality`，命中 **`0`** 处，公开仓库无任何无监督质量估计脚本或函数。
  2. `cosmo_model_guide.py:153` 直接硬编码 `init_score = np.array([0.3, 0.7])` 与 `lamda = 0.8`（L157）。
  3. 论文 Fig. 7（p. 7）给出的 UTD 质量示例为 `(a) IMU (q1 = 0.26)` 与 `(b) Depth (q2 = 0.74)`（文字载明 Depth 聚类倾向 0.8513、最优簇数 24、总类别数 27），而论文 §6.1（p. 9）与公开 UTD 代码使用的模态是 **IMU 与 Skeleton**（非 Depth），且硬编码值 `[0.3, 0.7]` 与图 7 的 `[0.26, 0.74]` 不一致。
  4. 论文 §5.2.1（p. 7）定义 $q_j = H(x_j)/c_j$（$c_j = |k_j^* - C|$），但未给出 $k_j^* = C$（最理想聚类情形，$c_j=0$）时的平滑项或边界规则，直接按式计算触发 `ZeroDivisionError`。
  5. 边界限制：论文 §5.2.1（p. 8）明确说明质量先验可在云端离线计算后发送至边缘端，因此“公开样例仅存常量且未公开估计脚本”不能推出“作者从未离线计算”。
- **独立判定**：`限定成立`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c3_and_encoder.D01`）；`paper/original/Fig07.png`
- **与现有结论的分歧**：**无分歧**。
- **建议处理**：`方法重建`

---

### D02
- **编号**：`D02`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/cosmo_design.py:8-20`；论文 §5.1.1 式 (3)（p. 6）、§6.5.1（p. 11）与 Fig. 16(a)
- **是否隔离及隔离内容**：否（直接调用原函数 `cosmo_design.FeatureConstructor`）。
- **实际观察或反例**：
  1. 输入正交基向量 $e_1=(1,0), e_2=(0,1)$ 且 `num_positive=9`，连续两次调用输出完全相同（`deterministic_identical = True`），精确反查权重为固定网格 `[(0.1,0.9), (0.2,0.8), (0.3,0.7), (0.4,0.6), (0.5,0.5), (0.6,0.4), (0.7,0.3), (0.8,0.2), (0.9,0.1)]`，而非式 (3) 描述的随机采样 $\alpha_{1k}, \dots, \alpha_{Mk}\in[0,1]$。
  2. 因 L10 写死 `np.arange(1, num_positive + 1) / 10`，测试 `num_positive = 5, 10, 12` 分别得到：`P=5` 为非对称 `[0.1..0.5]`；`P=10` 含纯单模态 `(1.0, 0.0)`；`P=12` 出现越界与负权重 `(1.1, -0.1)`、`(1.2, -0.2)`。因此无法仅通过改变 `num_positive` 构造图 16(a) 报告的 `[0.2,0.8]`、`[0.3,0.7]`、`[0.4,0.6]` 采样范围。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c1.D02`）；`paper/original/Fig16.png`
- **与现有结论的分歧**：**无分歧**。
- **建议处理**：`方法重建`

---

### D03
- **编号**：`D03`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/cosmo_model_guide.py:225, 242-247`；`Cosmo/sample-code-UTD/CMC/cmc_model.py:194, 211-216`；`Cosmo/sample-code-UTD/supervised-baselines/attnsense_model.py:42, 84, 151, 171-177`；`Cosmo/sample-code-UTD/supervised-baselines/deepsense_model.py:102, 122-127`；`Cosmo/sample-code-UTD/supervised-baselines/single_model.py:41, 63-65, 109, 134-135`；论文 §5.3.3（p. 9）
- **是否隔离及隔离内容**：是（仅对 Cosmo 分类器隔离 `R05`；CMC 与 4 条监督基线路径原样实例化），使用真实 UTD 5% 样本（`bx1=[2,1,120,6]`，`bx2=[2,1,40,20,3]`）注册 `GRU` 前向挂钩进行张量形状与元素对应核验。
- **实际观察或反例**：
  - 真实 UTD 输入经 CNN 后：IMU 输出 `[2, 16, 118, 4]`（`16` 为末层 Conv2d 通道数，`118` 为时间维，`4` 为传感轴维），Skeleton 输出 `[2, 16, 24, 7, 1]`（`16` 为末层 Conv3d 通道数，`24` 为时间维，`7×1` 为关节空间维）。
  - 逐元素校验 `torch.equal(imu_v[:, 0, :], imu_c[:, 0, :, :].reshape(2, -1))` 与 `torch.equal(skel_v[:, 0, :], skel_c[:, 0, :, :, :].reshape(2, -1))` 均为 `True`，确证 `view(bsz, 16, -1)` 将第 1 维锁定为 **16 个卷积通道**，而将物理时间维展平至特征维（IMU `472=118×4`，Skeleton `168=24×7×1`）。
  - 全部 6 条监督路径的 `nn.GRU(..., batch_first=True)` 实测输入形状分别为：Cosmo `[2, 16, 640]`、CMC `[2, 16, 640]`、AttnSense `[2, 16, 640]`、DeepSense `[2, 16, 640]`、Single_IMU `[2, 16, 472]`、Single_Skeleton `[2, 16, 168]`——全员沿 16 个卷积通道做循环递推而非物理时间轴。
  - 边界声明：物理时间轴坐标仍包含在展平后的 472 / 168 维向量里，不能据此宣称网络完全丧失时序信息；且重排递推轴属于架构级改造，须与 `D05` 分开评估。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c3_and_encoder.D03_D05_arch`）
- **与现有结论的分歧**：**无分歧**。
- **建议处理**：`方法重建`

---

### D04
- **编号**：`D04`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/cosmo_model_guide.py:169-215`（及 `CMC/cmc_model.py:142-184`、`supervised-baselines/attnsense_model.py:93-138`）；论文 §5.2.1 式 (5)–(9)（p. 7–8）
- **是否隔离及隔离内容**：是。隔离 `R05` 构造 `Attn`，在 `float64`、`eval()` 与 `guide=0` 下测试未混合质量先验的原始注意力对数几率可分性；同时在 `guide=1` 下验证式 (7) 与式 (9) 的数值执行精度。
- **实际观察或反例**：
  1. **数学推导**：按论文式 (5)–(6)，$\mu_j = \tanh(W \cdot z_j + b)$，$\beta_j^{(Attn)} = \frac{\exp(\mu_j \cdot z_j)}{\sum_k \exp(\mu_k \cdot z_k)}$。每个模态的 logit $s_j(z_j) = \mu_j(z_j)\cdot z_j$ 仅依赖本模态特征 $z_j$，故二模态对数几率 $L(z_1, z_2) = \log(\beta_1^{(Attn)}/\beta_2^{(Attn)}) = s_1(z_1) - s_2(z_2)$ 必满足混合二阶差分 $\Delta = [L(z_1^a, z_2^a) - L(z_1^a, z_2^b)] - [L(z_1^b, z_2^a) - L(z_1^b, z_2^b)] \equiv 0$。
  2. **双精度反例实测**：固定 `seed=2026` 生成四组随机输入 $(z_1^a, z_1^b)\in\mathbb{R}^{1\times 16\times 472}$、$(z_2^a, z_2^b)\in\mathbb{R}^{1\times 16\times 168}$，原代码联合 MLP `Attn` 测得 `lo_aa=-0.21616026, lo_ab=-0.12900576, lo_ba=+0.04826984, lo_bb=+0.15633912`，混合二阶差分 **`0.020914778720780763`** $\neq 0$；同等输入下独立可分式 (5)–(6) 基线的混合二阶差分为精确 **`0.0`**。由此严格证伪“联合 MLP 与式 (5)–(6) 函数等价”。
  3. **式 (7) 与式 (9) 核验**：在 `guide=1` 下，代码 `weight_revise` 与式 (7) 最大绝对误差为 **`0.0`**，加权拼接与式 (9) 最大绝对误差为 **`0.0`**。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c3_and_encoder.D04`）
- **与现有结论的分歧**：**无分歧**。注：六轮矩阵示例中的混合差分为 `3.05e-7`（取决于所用具体输入/权重样本），本独立复核采用独立随机种子 `seed=2026` 测得更显著的 `0.020915`，双方数学结论完全一致，且该数值为函数结构不等价反例，不代表分类准确率差异。
- **建议处理**：`方法重建`

---

### D05
- **编号**：`D05`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/cosmo_model_guide.py:97-141, 218-256`；`Cosmo/sample-code-UTD/CMC/cmc_model.py:92-135, 187-225`；论文 §3.1（p. 3）与 §5.3.3（p. 9）
- **是否隔离及隔离内容**：是（仅对 Cosmo 分类器隔离 `R05`；两套预训练模型与 CMC 分类器原样实例化），遍历 `named_modules()` 统计全部 `RNN/GRU/LSTM` 模块。
- **实际观察或反例**：
  - `Cosmo` 预训练模型 `MyUTDModelFeature`（含 `Encoder`、`cnn_layers_1`、`cnn_layers_2`、`head_1`、`head_2`）中 `RNN/GRU/LSTM` 模块数为 **`0`**；`CMC` 预训练模型 `MyUTDModelFeature` 中同样为 **`0`**。
  - 2 层 `nn.GRU(640, 120, 2, batch_first=True)` 均放置于监督阶段新建并随机初始化的 `LinearClassifierAttn` 中，在融合拼接后执行；这与论文 §5.3.3（p. 9）“For the feature encoders, we use CNN layers to extract deep features and plus RNN layers to capture the time-series properties... and multi-layer perceptions are used for the classifier”存在直接结构差异，意味着一阶段对比学习并未预训练任何 RNN 权重。
  - 边界说明：论文 §3.1 对 USC 提到 2 层 GRU，而 §5.3.3 对编码器仅笼统称 RNN layers、未特指 UTD 必须将 GRU 置于各单模态编码器内部还是融合后，故重排时应作为独立架构对照处理。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c3_and_encoder.D03_D05_arch`）
- **与现有结论的分歧**：**无分歧**。
- **建议处理**：`方法重建`

---

### D06
- **编号**：`D06`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/cosmo_design.py:24-91`（尤见 L66–89）；论文 §5.1.2 式 (4) 及其后正文计数（p. 6）
- **是否隔离及隔离内容**：否（直接调用原 `cosmo_design.ConFusionLoss` 与真实 UTD 5% 未标注数据前 64 条样本、`num_positive=9`，转 `float64` 进行数值与梯度精密比对）。
- **实际观察或反例**：
  1. **正负项与分母项核验**：在真实批次 $N=64, P=9$（总锚点数 $PN=576$）上，每个锚点精确拥有 **`8`** 个正样本（$P-1$）、**`567`** 个负样本（$P(N-1)$）与 **`575`** 个分母项（$PN-1$）。原代码 `logits_mask` 仅清零对角线自对比项，分母严格包含全部 575 项（正+负），与式 (4) 中的 $\sum_{a\in S\setminus\{s\}}$ 完全一致；论文 p. 6 正文“The denominator has $P\times(N-1)$ terms (including the positive and negatives)”系正文算术笔误（漏计 $P-1=8$ 个正项），代码并无漏正样本缺陷。
  2. **归约与梯度比对（默认 $\tau=\tau_{\text{base}}=0.07$）**：
     - 原代码输出（均值归约）`code_loss_mean = 8.240193632967088`；
     - 独立 sample-first 式 (4) 均值 `eq4_mean_loss = 8.240193632967090`；
     - 独立 sample-first 式 (4) 求和 `eq4_sum_loss = 4746.351532589044`；
     - 求和与代码之比 **`576.0000000000001`**（精确等于锚点数 $PN=576$）；
     - 统一均值归约后：损失绝对差 **`1.7763568394002505e-15`**，对全部 $64\times 9\times 128$ 输入特征的梯度最大绝对差 **`2.0816681711721685e-17`**。
  3. **非默认温度缩放**：当 $\tau=0.1, \tau_{\text{base}}=0.07$ 时，`ConFusionLoss` 沿用 SupCon 缩放因子 $\tau/\tau_{\text{base}}$，实测 `code / eq4_mean = 1.4285714285714286 == 0.1/0.07`。
- **独立判定**：`限定成立`（归约尺度求和 vs 均值差异成立，且非默认温度存在缩放系数；但默认温度统一归约后损失与梯度在机器精度内完全等价，不存在漏正样本错误）
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c1.D06`）
- **与现有结论的分歧**：**无分歧**。
- **建议处理**：`无需修复`

---

### P01
- **编号**：`P01`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / opencv-python 4.5.5）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/cosmo_model_guide.py:146-162, 187-189, 201-208`；论文 §6.4.2（p. 11：“0.722 for the activity ‘push’”）与 `paper/original/Fig15.png`（Fig. 15(b) 右图）
- **是否隔离及隔离内容**：否（直接调用原函数 `weight_revise` 验证极值界，并对原始 `paper/original/Fig15.png` 做独立像素标定与视觉叠加复核）。
- **实际观察或反例**：
  1. **数学与实测严格上下界**：
     - 因 `Attn.weight` 末层为 `nn.Tanh()`（L189），logits $a_1, a_2 \in (-1, 1)$，经 `softmax` 后原始骨架权重 $s_2 \in \left(\frac{1}{1+e^2}, \frac{1}{1+e^{-2}}\right) = (0.11920292, 0.88079708)$。
     - 经 `weight_revise`（`init_score=[0.3, 0.7]`, `lamda=0.8`，因加权和恒为 1 故 L1 归一化不变），默认最终骨架权重严格落于 **`(0.58384058, 0.73615942)`**（最大跨度 `0.152319`）；实测 `weight_revise(softmax([[1,-1],[-1,1]]))` 得 `[0.58384061, 0.73615944]`。
     - 即使去除末层 `Tanh`（允许 $s_2\in[0,1]$），在 `[0.3, 0.7], lamda=0.8` 下仍受限于 **`[0.56, 0.76]`**；即使允许任意各动作共享的常量先验 $q_2\in[0,1]$，只要 `lamda=0.8`，全动作跨度绝对上界仍为 $1 - \lambda = \mathbf{0.20}$。
  2. **图 15(b) 右图 10 点独立标定与视觉校验**：
     - 右轴 6 刻度（`0.8..0.3`）线性拟合最大残差 **`0.00027`**；严格 `tab:blue` 掩码（排除青色 IMU 柱与橙色 Skeleton 柱及图例区）检出全部 **10 个蓝点**，经叠加图 `fig15_calibration_overlay.png` 逐点人工目视确认全部圆心精准重合：
       | 序号 | 动作 | 像素中心 $(x, y)$ | 标定骨架权重 | 与默认下界 `0.58384` / `0.50` 关系 |
       |---:|---|---:|---:|---|
       | 1 | `swipe_left` | `(1062.11, 249.33)` | **`0.4499`** | `< 0.58384`, `< 0.56`, `< 0.50` |
       | 2 | `arm_cross` | `(1094.00, 255.20)` | **`0.4360`** | 最小值；`< 0.58384`, `< 0.56`, `< 0.50` |
       | 3 | `draw_x` | `(1126.18, 176.82)` | **`0.6206`** | 界内 |
       | 4 | `boxing` | `(1158.20, 187.50)` | **`0.5955`** | 界内 |
       | 5 | `tennis_swing` | `(1190.00, 221.80)` | **`0.5147`** | `< 0.58384`, `< 0.56` |
       | 6 | `push` | `(1222.00, 133.80)` | **`0.7219`** | 最大值；与论文正文 `0.722` 差 **`0.0001`** |
       | 7 | `pickup_throw` | `(1254.00, 142.20)` | **`0.7022`** | 界内 |
       | 8 | `jog` | `(1286.09, 175.36)` | **`0.6241`** | 界内 |
       | 9 | `sit2stand` | `(1317.89, 253.67)` | **`0.4397`** | `< 0.58384`, `< 0.56`, `< 0.50` |
       | 10 | `stand2sit` | `(1350.00, 214.50)` | **`0.5319`** | `< 0.58384`, `< 0.56` |
     - 统计：**`5/10`** 点低于默认下界 `0.58384`（同为 5 点低于 `0.56`，**`3/10`** 点低于 `0.50`）；全动作跨度 `0.7219 - 0.4360 =` **`0.2859`**，超过共享常量先验且 $\lambda=0.8$ 的 `0.20` 理论上限。
  3. **边界限定**：该反例仅排除“图 15(b) 右图直接取自公开默认 `weight_revise`（$\lambda=0.8$ 且共享常量先验）输出”的假设，但未排除绘制自修正前原始注意力 `score`（`guide=0`）、更小 $\lambda$（无 Tanh 需 $\lambda \le 0.714$，有 Tanh 需 $\lambda \le 0.625$）或不同实验设定等合理解释。
- **独立判定**：`限定成立`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c3_and_encoder.P01_weight_revise_bounds`, `c3_and_encoder.P01_P05_fig15_fig16`）；`workspace/audit/reviews/zhy_evidence/fig15_calibration_overlay.png`；`paper/original/Fig15.png`
- **与现有结论的分歧**：**无分歧**。本独立标定跨度为 `0.2859`，与六轮矩阵 `0.28609` 仅存在 `0.00019` 的正常亚像素标定差异；`5/10` 点低于 `0.58384`、超过 `0.20` 跨度界以及排除范围限定结论完全一致。
- **建议处理**：`无需修复`

---

### P05
- **编号**：`P05`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / opencv-python 4.5.5）
- **原始位置**：论文 §6.2.1 Table 2（p. 10）、§6.4.1 Fig. 15(a)（p. 11）、§6.5.2 Fig. 16(b)（p. 11）；原始图片 `paper/original/Fig15.png`、`paper/original/Fig16.png`、`paper/original/Table02.png`
- **是否隔离及隔离内容**：否（直接对原始图 PNG 像素轴标定与目视叠加核验）。
- **实际观察或反例**：
  1. **Fig. 15(a) 四柱独立标定**（左轴 7 刻度 `0..60%` 线性拟合最大残差 `0.0865%`，经 `fig15_calibration_overlay.png` 人工核验红线与柱顶重合）：
     - `AttnSense`：**`33.90%`**（误差棒 `[30.65%, 37.14%]`，约 `±3.25 pp`）；
     - `Cosmo with C1`：**`52.18%`**（误差棒 `[48.71%, 55.65%]`，较 AttnSense `+18.28 pp`）；
     - `Cosmo with C1+C2`：**`56.58%`**（误差棒 `[55.88%, 57.50%]`，较 C1 `+4.40 pp`）；
     - `full-fledged Cosmo`：**`60.98%`**（误差棒 `[60.28%, 61.44%]`，较 C1+C2 `+4.40 pp`）。
  2. **与 Table 2 及 Fig. 16 交叉核对**：
     - Table 2（p. 10，UTD 5% 标注率）载明 `AttnSense = 0.2930`（`29.30%`）、`Cosmo = 0.6093`（`60.93%`）。图 15(a) 末柱 `60.98%` 与表 2 的 `60.93%` 吻合（仅差 `0.05 pp`），但首柱 `AttnSense` 约 `33.90%` 比表 2 的 `29.30%` 高 **`4.60 pp`**，且表 2 数值低于图 15(a) 首柱整条误差棒下界 `30.65%`。
     - 同步标定 `Fig16.png` 证实：Fig. 16(a) `[0.1,0.9]=60.90%`、`[0.4,0.6]=53.46%` 与论文 §6.5.1 正文 `60.93% / 53.48%` 仅差 `0.02–0.03 pp`；Fig. 16(b) `None=56.75%`、`T_iter=5` 为 `60.04%`（增益约 `+3.29 pp`，与图 15(a) 中 `C1+C2` 相对 `C1` 的 `+4.40 pp` 并非同口径一次实验）；Fig. 16(c) `bsz=64` 为 `54.62%`、`bsz=32` 为 `56.56%`，与表 2 `60.93%` 亦不相等。
  3. **边界限定**：论文未披露图 15(a)、图 16 与表 2 是否复用同一组 5 次运行、相同种子、相同选轮或同一预处理快照，读图近似值差异不能直接定性为错误或伪造，应作为向作者核实实验口径的问题保留。
- **独立判定**：`限定成立`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c3_and_encoder.P01_P05_fig15_fig16`）；`workspace/audit/reviews/zhy_evidence/fig15_calibration_overlay.png`；`paper/original/Fig15.png`；`paper/original/Fig16.png`；`paper/original/Table02.png`
- **与现有结论的分歧**：**无分歧**。本复核读出 `AttnSense` 为 `33.90%`（矩阵记约 `34.0%`，误差 `0.10 pp`），并额外补充了误差棒下界（`30.65%` 仍高于 `29.30%`）及图 16(a)(b)(c) 的同口径交叉读数。
- **建议处理**：`无需修复`

---

### Q02
- **编号**：`Q02`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/cosmo_model_guide.py:112-141`；`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py:165-167, 196-197, 250-251`；论文 §3.1.2（p. 3）、§5.2.2（p. 8）、§6.4.2 与 Fig. 15(b) 左图（p. 11）
- **是否隔离及隔离内容**：否（静态核对编码器输出维度与 `head` 冻结调用路径，并在 128 维单位球面构造正交变换反例）。
- **实际观察或反例**：
  1. **特征距离口径缺口**：编码器 `Encoder` 裸输出展平维度不等（IMU `7552` 维 vs Skeleton `2688` 维），无法直接计算余弦距离；而映射至等长 128 维的 `head_1 / head_2` 在二阶段 `main_linear_iterative.py` 中参数被冻结且全程从未被调用。论文 §6.4.2 与 Fig. 15(b) 左图未说明 `0.7028`（对比 SingleModal `0.7981`）究竟取自哪一层、是否对齐坐标系、BN 处于何态以及如何聚合。
  2. **坐标变换反例**：对 50 条 128 维单位向量对 $(u_1, u_2)$，基础跨模态平均余弦距离为 **`0.720417`**；仅对第二模态施加正交旋转 $Q$（严格保持全部模态内 Gram 矩阵，最大绝对差 **`9.992e-16`**，线性可分性与单模态表征完全等价），跨模态平均余弦距离立即跃升为 **`1.018808`**；取反号 $-u_2$ 则变为 **`1.279583`**。故无共同对齐约束的跨模态余弦距离不足以单独判定是否遗忘一致性。
  3. **因果缺口**：尽管 `T01` 与 `T02` 已证明编码器在二阶段全程未冻结且以 `lr=0.001` 更新，但在未获准执行“同预训练起点下配对对比（冻结 vs 不冻结 × 学习率 × 固定测距协议与下游准确率）”受控实验前，既不能断言已发生灾难性遗忘，也不能断言未发生遗忘。
- **独立判定**：`待证（同意待证）`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c3_and_encoder.Q02_coord_counterexample`）；`paper/original/Fig15.png`
- **与现有结论的分歧**：**无分歧（同意待证）**。
- **建议处理**：`无需修复`

---

### Q03
- **编号**：`Q03`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7）+ `git ls-tree -r 8337e40`
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/cosmo_design.py:8-20`；`workspace/audit/source_manifest.csv:10`；论文 §5.1.1 式 (3)（p. 6）与 §6.5.3（p. 12）
- **是否隔离及隔离内容**：否（直接读取 `source_manifest.csv` 并独立计算 LF 规范化 SHA-256、git blob SHA-1 及比对 `git ls-tree -r 8337e40`）。
- **实际观察或反例**：
  1. **清单与提交一致性核验**：`sample-code-UTD/` 全部 20 个 `.py` 文件经 LF 规范化后的 SHA-256（`20/20`）和 git blob SHA-1（`20/20`）与 `source_manifest.csv` 及当前提交 `8337e40` 树对象完全一致（注：Windows 工作区因 `autocrlf` 检出含 CRLF，如 `cosmo_design.py` 91 行均为 CRLF，语义逐字节等价）。
  2. **`cosmo_design.py` 历史证据**：该文件在公开仓库最早提交 `0221e28`、上游最终提交 `7f6d849`、本地首次导入 `76a0d15` 及当前基准 `8337e40` 中均为完全相同的 blob `14ee2cae751c0a6ab79fe7a58adad22db2aec0f6`（LF SHA-256 `ac427d72bf08eacdbf1bd268aa7853d8a12b052c9e5e68cdb8534adc967b5081`），说明公开仓库历史上从未在 `0221e28` 之后修改过 `FeatureConstructor`。
  3. **材料缺口**：论文 §6.5.3（p. 12）虽提及“nine positives for the range of [0.1, 0.9]”，但仓库最早公开提交 `0221e28` 之前缺少作者论文实验期的内部快照、实际训练日期、超参日志与变更记录。既无证据证明固定网格是发表后的改进，也无证据证明论文实验一定跑在固定网格而非随机采样上。
- **独立判定**：`待证（同意待证）`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg1.py`；`workspace/audit/reviews/zhy_evidence/pkg1_results_py397_pt181.json`（`c3_and_encoder.Q03_manifest_verify`）；`workspace/audit/source_manifest.csv`
- **与现有结论的分歧**：**无分歧（同意待证）**。
- **建议处理**：`无需修复`

---

## 4. 分包 1 汇总统计表

### 4.1 逐条总览

| 编号 | 所属维度 | 独立判定 | 建议处理 | 与六轮证据矩阵分歧 | 核心实测锚点（`cosmo_py397`） |
|---|---|---|---|---|---|
| `T01` | C2 交替训练 | 确认 | 训练语义修复 | 无分歧（补 1.8.1 实测与 BN 前 8 偏置细节） | `main()` 顺序下 ep1/ep5 均 `66/66` 全更新；无学习切换差 `0.02715` / `0.11840` |
| `T02` | C2 学习率调度 | 确认 | 训练语义修复 | 无分歧 | Cosmo（step/cosine）与 CMC 编码器 `1e-4` 首轮覆盖为 `1e-3` |
| `T03` | C2 消融开关 | 确认 | 训练语义修复 | 无分歧 | `iterative` vs `finetune` 10 轮损失与哈希逐字节相同 |
| `T04` | C2 零周期边界 | 限定成立 | 训练语义修复 | 无分歧 | `iterative_epochs=0` 于 `train()` L174 抛 `ZeroDivisionError` |
| `T05` | C2 轮次对齐 | 确认 | 训练语义修复 | 无分歧（补 `T_iter=10/20/50`） | `T_iter=5` 首段 1–4、末轮 500 单轮，100/500 轮错位 |
| `D01` | C3 质量先验 | 限定成立 | 方法重建 | 无分歧 | 20 文件 0 处质量估计算法；硬编码 `[0.3,0.7]` vs 图 7 Depth `0.74`；$c_j=0$ 除零 |
| `D02` | C1 特征增强 | 确认 | 方法重建 | 无分歧（补 `P=5/10/12` 越界） | 正交基反查固定 9 点网格 `[0.1..0.9]`，非式 (3) 随机采样 |
| `D03` | 编码器 GRU 轴 | 确认 | 方法重建 | 无分歧 | 6 条监督路径均沿 16 卷积通道递推（`[2,16,640/472/168]`） |
| `D04` | C3 注意力打分 | 确认 | 方法重建 | 无分歧（独立种子差分更大） | `float64` 联合 MLP 混合二阶差分 `0.020915` vs 式 (5)–(6) 恒 `0.0` |
| `D05` | 编码器 GRU 位置 | 确认 | 方法重建 | 无分歧 | Cosmo/CMC 预训练模型 `0` 个 RNN；GRU 仅在分类器中新建 |
| `D06` | C1 对比损失 | 限定成立 | 无需修复 | 无分歧 | `N=64,P=9` 为 8 正 567 负 575 分母项；统一均值后损差 `1.78e-15`、梯差 `2.08e-17` |
| `P01` | 图 15(b) 权重界 | 限定成立 | 无需修复 | 无分歧（跨度差 `0.00019`） | 10 蓝点 `min=0.4360, max=0.7219(push), span=0.2859>0.20`；5 点 `<0.58384` |
| `P05` | 图 15(a) vs 表 2 | 限定成立 | 无需修复 | 无分歧（补误差棒与图 16 核对） | `AttnSense=33.90%`（误差棒下界 `30.65%`）vs 表 2 `29.30%`（`+4.60 pp`） |
| `Q02` | 灾难性遗忘 | 待证（同意待证） | 无需修复 | 无分歧（同意待证） | 裸维不等（7552 vs 2688）；正交旋转改余弦距离 `0.7204->1.0188`；缺配对训练 |
| `Q03` | 固定网格版本史 | 待证（同意待证） | 无需修复 | 无分歧（同意待证） | 20/20 文件 LF SHA-256 与 blob 一致；缺 `0221e28` 之前实验期快照 |

### 4.2 判定 × 建议处理交叉统计

| 建议处理 \ 独立判定 | 确认 | 限定成立 | 待证（同意待证） | 排除 | 合计 |
|---|---:|---:|---:|---:|---:|
| 运行修复 | 0 | 0 | 0 | 0 | **0** |
| 训练语义修复 | 4 (`T01, T02, T03, T05`) | 1 (`T04`) | 0 | 0 | **5** |
| 方法重建 | 4 (`D02, D03, D04, D05`) | 1 (`D01`) | 0 | 0 | **5** |
| 无需修复 | 0 | 3 (`D06, P01, P05`) | 2 (`Q02, Q03`) | 0 | **5** |
| **合计** | **8** | **5** | **2** | **0** | **15** |
