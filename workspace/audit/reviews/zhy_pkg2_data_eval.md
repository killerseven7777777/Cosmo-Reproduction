# 阶段 0.5 第二人独立复核报告｜分包 2：数据与评测（17 条）

## 1. 复核元数据与只读自检声明

| 字段 | 内容 |
| --- | --- |
| 分包范围 | 分包 2：数据与评测（17 条：`T06, T07, T08, T09, E01, E02, E03, E04, E05, P02, P03, P04, L04, L05, Q01, X01, X02`） |
| 复核者代号 | `zhy`（朱海洋） |
| 复核日期 | `2026-12-26` |
| 基准提交 / 分支 | `main@8337e40`（上游公开 UTD 样例基准 `7f6d849`） / 当前分支 `review/zhy` |
| 作者声明复核环境 | `D:\Anaconda\envs\cosmo_py397`：Python `3.9.7` (MSC v.1916 64 bit)、PyTorch `1.8.1+cpu` (`cuda=False`)、torchvision `0.9.1+cpu`、scikit-learn `0.24.2`、opencv-python `4.5.5`、numpy `1.20.3`（与 `Cosmo` README 声明版本精确一致） |
| 独立证据脚本与产物 | `workspace/audit/reviews/zhy_evidence/probe_pkg2.py`、`workspace/audit/reviews/zhy_evidence/pkg2_results_py397_pt181.json`、`workspace/audit/reviews/zhy_evidence/probe_pkg2_extra.py`、`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json` |
| 只读与隔离自检 | 全部 Python 执行均强制携带 `-B` 参数；所有受控运行测试均在内存中截获 `np.savetxt`、`save_model`、`torch.save`、`os.makedirs` 与 `tensorboard_logger`，未向 `Cosmo/`、`data/`、`paper/` 及任何台账/矩阵 CSV 写入或改动任何字节；`git status --short Cosmo` 复检为空；未执行 `git commit`。 |

**独立复核方法说明**：本次复核直接阅读 `Cosmo/sample-code-UTD/` 下三份 `data_pre.py`、五个监督训练入口、两个预训练入口、三份 `util.py`、原始数据包 `Cosmo/UTD-data.zip` 及解压目录 `Cosmo/sample-code-UTD/UTD-data/split-6-2/`、论文原文 `paper/Cosmo-mobicom22-final.pdf` 与原图 `paper/original/Table02.png`、`paper/original/Fig11.png`，在作者声明环境 `cosmo_py397` 中独立运行探针并得出判断后，再与 `workspace/audit/六轮证据矩阵.csv` 逐条比对分歧；未抄写或引用 `workspace/audit/数据隔离与评测口径.md`。

---

## 2. 独立实测摘要

### 2.1 数据包清点、格式一致性与 5% 档数据隔离核验

1. **压缩包与磁盘一致性（P03）**：
   - `Cosmo/UTD-data.zip` 内含 `1722` 个 `.npy` 文件（`861` 对 `inertial` + `skeleton`），与磁盘 `Cosmo/sample-code-UTD/UTD-data/split-6-2/` 逐路径完全一致（`zip_equals_disk = True`）。
   - 压缩包仅包含 `split-6-2/test/` 与 `split-6-2/train/label-27-5-percent/`，**不含** 10%、15%、20%、30%、40% 五个高标签档目录。
   - 全部 `861` 对 `.npy` 文件维度与数据类型高度统一：全部 `861` 份 `inertial` 为 `(120, 6)`、`float64`，全部 `861` 份 `skeleton` 为 `(20, 3, 40)`、`float64`（每文件恰好 1 条样本）。
   - 分组计数：`train/label-27-5-percent/label` 为 `27` 对，`train/label-27-5-percent/unlabel` 为 `619` 对（训练受试者 `s1–s6` 合计 `646` 对），`test`（测试受试者 `s7–s8`）为 `215` 对；全包 `861` 对较理论满格 `27 × 8 × 4 = 864` 缺失 **3 条**：`a8_s1_t4`、`a23_s6_t4`（训练池）与 `a27_s8_t4`（测试集，导致第 27 类测试样本仅 `7` 条，其余 26 类各 `8` 条）。三份 `data_pre.py` 均在代码中硬编码跳过此 3 条 ID。
2. **5% 档跨方法名单一致性与互斥性（X02）**：
   - 在 5% 档原生重放全部 6 条监督路径（`Cosmo`、`CMC`、`AttnSense`、`DeepSense`、`Single_IMU`、`Single_Skeleton`）与 2 条预训练路径（`Cosmo`、`CMC`）：
     - 6 条监督路径加载的 `27` 条标注样本顺序与 ID 列表 **100% 一致**，加载的 `215` 条测试样本顺序与 ID 列表 **100% 一致**；
     - `Cosmo` 与 `CMC` 预训练加载的 `513` 条未标注样本列表 **100% 一致**；
     - 三集合两两严格互斥：`len(train_27 ∩ unlabel_513) = 0`、`len(train_27 ∩ test_215) = 0`、`len(unlabel_513 ∩ test_215) = 0`；
     - 训练池 `646` 条中未使用的 `106` 条精准分布在每类：`25` 个类各剩余 `24 - 20 = 4` 条（`100` 条），`a8` 与 `a23` 各剩余 `23 - 20 = 3` 条（`6` 条），合计 `106` 条。每类固定取 `20` 条使 6 档总训练量均恒为 `540`，并满足 `27 / 540 = 5.0%`（相对 `646` 则为 `4.1796%`）。

### 2.2 归一化常数全量重算核验（T06）

三份 `data_pre.py`（`Cosmo`、`CMC`、`supervised-baselines` 第 6–9 行）硬编码的 10 项归一化常数逐字节完全一致。在 `cosmo_py397`（NumPy `1.20.3`）上分别按不同样本子集重算均值与总体标准差（`ddof=0`），与发布常数对比结果如下：

| 重算子集 | 样本数 | 10 项精确匹配数（`< 1e-12`） | 最大绝对误差 | 误差最大项（发布值 vs 重算值） |
| --- | ---: | ---: | ---: | --- |
| 全量 861 条（自然顺序 `a1..a27, s1..s8, t1..t4`） | 861 | **10 / 10** | **`0.0`**（位级完全一致） | 全部 10 项严格为 `0.0` |
| 全量 861 条（字典序排序） | 861 | **10 / 10** | `2.842170943040401e-14` | `STD_OF_IMU[1]`（浮点求和 1 ULP） |
| 仅训练受试者全池 `s1–s6` | 646 | **0 / 10** | `0.323087120841554` | `MEAN_OF_IMU[1]`: `-0.866111` vs `-0.543024` |
| 5% 档磁盘未标注池 `unlabel` | 619 | **0 / 10** | `0.290990571595965` | `MEAN_OF_IMU[1]`: `-0.866111` vs `-0.575121` |
| 5% 档实际使用训练全集（`27 + 513`） | 540 | **0 / 10** | `0.248424940022315` | `MEAN_OF_IMU[1]`: `-0.866111` vs `-0.617687` |
| 5% 档预训练未标注子集 | 513 | **0 / 10** | `0.205766766795923` | `MEAN_OF_IMU[1]`: `-0.866111` vs `-0.660345` |
| 仅测试受试者 `s7–s8` | 215 | **0 / 10** | `0.970764093319273` | `MEAN_OF_IMU[1]`: `-0.866111` vs `-1.836876` |

结论：公开常数严格由**含 215 条测试受试者在内的全部 861 条样本**计算得到（自然顺序误差严格为 `0.0`），与任何仅限训练侧的子集（646/619/540/513）均 0/10 匹配；这属于**特征分布统计量泄露**，而非测试样本或测试标签进入训练集。

### 2.3 六档样本演进、请求截断与跨档身份置换核验（T09、P04、L05、X01）

三份 `data_pre.py` 内硬编码的 6 档 `label_file_name` 名单逐字节完全一致；每档名单长度依次为 `27, 54, 81, 108, 162, 216`，均满足：**无重复 ID、100% 落在 646 训练池内、与 215 测试集交集为 0、严格按 `a1..a27` 每类 `label_rate/5` 条连续排列**。由于磁盘仅随包提供 5% 目录，10%–40% 在隔离测试中采用**同 ID 重定向**至 646 真实磁盘文件执行原 `data_pre.py` 读取逻辑：

| 标签率 | `AttnSense/DeepSense` 请求总数 | `Cosmo/CMC/Single` 请求总数 | 读取器每类候选数 × 27 | 双方实际返回样本数 | 双方样本集是否完全一致 | 预训练未标注实取数 | 总训练量（标注+未标注） | 标注与未标注交集 |
| ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 5%（原生） | 135 | 27 | 27 | 27 vs 27 | 是 | 513 | 540 | 0 |
| 10%（同 ID 重定向） | 270 | 54 | 54 | 54 vs 54 | 是 | 486 | 540 | 0 |
| 15%（同 ID 重定向） | 405 | 81 | 81 | 81 vs 81 | 是 | 459 | 540 | 0 |
| 20%（同 ID 重定向） | 540 | 108 | 108 | 108 vs 108 | 是 | 432 | 540 | 0 |
| 30%（同 ID 重定向） | 810 | 162 | 162 | 162 vs 162 | 是 | 378 | 540 | 0 |
| 40%（同 ID 重定向） | 1080 | 216 | 216 | 216 vs 216 | 是 | 324 | 540 | 0 |

**六档跨档身份变化（L05，固定总量 540 但样本身份大幅置换）**：

| 跨档迁移 | 低档标注数 → 高档标注数 | 标注集共享条数 | 540 总池共享条数（`seed=0`） | 540 总池替换条数（`seed=0`） | 原标注转为高档未标注条数 | 原标注彻底退出 540 池条数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `5% → 10%`（图 11b 相邻） | `27 → 54` | **2**（`a1_s6_t3`, `a19_s5_t4`） | **450** | **90** | 18 | 7 |
| `10% → 15%` | `54 → 81` | **7** | **460** | **80** | 39 | 8 |
| `15% → 20%` | `81 → 108` | **17** | **455** | **85** | 54 | 10 |
| `10% → 20%`（图 11b 相邻） | `54 → 108` | **7** | **450** | **90** | 35 | 12 |
| `20% → 30%`（图 11b 相邻） | `108 → 162` | **25** | **453** | **87** | 65 | 18 |
| `30% → 40%`（图 11b 相邻） | `162 → 216` | **50** | **454** | **86** | 84 | 28 |

（完整 6×6 标注集两两交集矩阵见 `pkg2_extra_py397_pt181.json`：`5%` 与 `{10,15,20,30,40}%` 分别共享 `2, 3, 4, 12, 6` 条，均非嵌套。）

### 2.4 表 2（UTD 5% 档）精确有理数算术核验（P02）

直接读取 `paper/original/Table02.png`（UTD 列：标签率 `5%`、标注训练 `27`、测试 `216`，6 项均值：`IMU 0.2279`、`Skeleton 0.4008`、`DeepSense 0.3348`、`AttnSense 0.2930`、`CMC 0.5062`、`Cosmo 0.6093`），结合论文 5.3.3 节“Each experiment is repeated five times”，使用 `fractions.Fraction` + `Decimal` 精确有理数枚举验证：

| 口径假设 | 舍入方式 | 不可还原项数 | 不可还原方法 | 可达项与最近整数示例 |
| --- | --- | ---: | --- | --- |
| 固定 `N=215`，5 次样本等权 `k/1075`，末次舍入 | `ROUND_HALF_UP` / `ROUND_HALF_EVEN`（完全相同） | **3 / 6** | `Skeleton (0.4008)`, `DeepSense (0.3348)`, `CMC (0.5062)` | `IMU=245/1075`, `AttnSense=315/1075`, `Cosmo=655/1075`；`Skeleton` 最近 `431/1075=0.400930`、`DeepSense` 最近 `360/1075=0.334884`、`CMC` 最近 `544/1075=0.506047` |
| 固定 `N=215`，5 次样本等权，**单次先舍入 4 位小数（对应 `{:.2f}%`）再求 5 次均值** | `ROUND_HALF_UP` / `ROUND_HALF_EVEN` | **2 / 6** | `Skeleton (0.4008)`, `CMC (0.5062)` | `DeepSense 0.3348` 经单次量化误差组合可变为可达（但单次留 5 位小数 `{:.3f}%` 仍为 3 项不符） |
| 固定 `N=215`，5 次样本等权，末次直接截断 | `ROUND_DOWN` | **2 / 6** | `Skeleton (0.4008)`, `CMC (0.5062)` | `360/1075=0.334883...` 截断为 `0.3348` |
| 固定 `N=216`，5 次样本等权 `k/1080`，末次舍入 | `ROUND_HALF_UP` / `ROUND_HALF_EVEN`（单次预舍入亦同） | **5 / 6** | `IMU`, `Skeleton`, `DeepSense`, `AttnSense`, `CMC` | 仅 `Cosmo=658/1080=0.609259` 可达（截断下 6/6 全不可达） |
| 真实 `N=215`（26 类各 8 条 + 第 27 类 7 条），5 次 **27 类等权宏召回** `(7A+8B)/7560` | `ROUND_HALF_UP` / `ROUND_HALF_EVEN`（完全相同） | **0 / 6**（全部可构造） | 无 | 每项存在 5–6 组整数解，如 `Skeleton (A=426,B=6)=0.40079365`, `DeepSense (A=357,B=4)=0.33478836`, `CMC (A=541,B=5)=0.50621693`, `Cosmo (A=658,B=0)=0.60925926` |

**严格边界声明**：
1. 固定 `N=215` / `N=216` 的不可还原结论**仅否定“固定分母 + 样本等权 + 5 次均值 + 末次四舍五入”这一联合假设**，且 `Cosmo 0.6093` 在 `215` 与 `216` 两种固定分母下均可达；
2. 27 类等权宏召回构造**仅是存在性可达反例**（证明改变聚合口径即可恢复 6 项可达性），**绝不可误写成作者实际采用的评测口径**——在 `cosmo_py397` 中实测公开 `util.py` 的 `AverageMeter` + `accuracy()`（`bsz=16` 与 `27`）证实：公开代码计算的是**样本等权准确率**（对 `208/215` 实测 `96.7441864%`，与样本等权精确值误差 `3.55e-7`，与 27 类宏召回 `96.296296%` 相差 `0.4479%`）；
3. 附带观察：论文 6.2.1 节正文（第 10 页）称 Cosmo 相对 Skeleton-only 提升 `20.93%`，但按表 2 做差为 `0.6093 - 0.4008 = 20.85%`（`20.93%` 恰好对应 `0.6093 - 0.4000`，而 `430/1075 = 0.4000`）；缺乏原始日志前仅作文本差异记录，不推断成因。

### 2.5 受控真实评测循环实测（T07、T08、E01–E05、L04）

在 `cosmo_py397` 中对 5 个监督脚本（6 条路径）执行真实 `set_loader` + 真实 `validate()`（2 次 trial × 2 个 epoch、`--save_freq 1`；Trial 0 设定 Epoch 1 正确 `180/215 = 83.7209%`、Epoch 2 正确 `120/215 = 55.8140%`；Trial 1 设定 Epoch 1 正确 `190/215 = 88.3721%`、Epoch 2 正确 `110/215 = 51.1628%`），并在内存中拦截全部保存与日志调用，结果汇总如下：

| 脚本（路径） | `val_loader` 样本源 | 三列打印标签与实测值（col0 / col1 / col2） | `save_model` / `torch.save` 次数（2t×2e, `save_freq=1`） | 落盘混淆矩阵对角线迹（Trial 0 / Trial 1） | 跨 trial / 跨配置路径冲突实测 | 是否保存 `record_acc` |
| --- | --- | --- | ---: | --- | --- | :---: |
| `Cosmo/main_linear_iterative.py` | 测试集 `215` 条 | 全称 `mean accuracy:`（`86.0465` / `53.4884` / `0.5292`） | **0**（E04） | `120.0` / `110.0`（末轮，E05） | `guide_flag=1,method=iterative` 与 `guide_flag=0,method=finetune` 4 个 `.txt` 路径全重合（E03）；两次均加载同一 `trial_0` 预训练权重（L04） | 是 |
| `CMC/main_linear.py` | 测试集 `215` 条 | 全称 `mean accuracy:`（`86.0465` / `53.4884` / `0.5226`） | **0**（E04） | `120.0` / `110.0`（末轮，E05） | 2 次 trial 共 4 次 `np.savetxt` 仅写入 2 个唯一文件名，Trial 1 覆盖 Trial 0（E01）；两次均加载同一 `trial_0` 权重（L04） | 是 |
| `supervised-baselines/attnsense_main_ce.py` | 测试集 `215` 条 | 全称 `mean accuracy:`（`86.0465` / `53.4884` / `0.5258`） | 单档 6 次；2t×2档共 12 次（4 次 `last.pth`） | `120.0` / `110.0`（末轮，E05） | 2 trial × 2 标签率（5%/10%）4 次运行共用 **1** 个 `save_folder`（`last.pth` 4→1）与 **1** 个 `tb_folder`（E02） | 是 |
| `supervised-baselines/deepsense_main_ce.py` | 测试集 `215` 条 | 全称 `mean accuracy:`（`86.0465` / `53.4884` / `0.5246`） | 单档 6 次；2t×2档共 12 次（4 次 `last.pth`） | `120.0` / `110.0`（末轮，E05） | 同上，4 次运行共用 **1** 个 `save_folder`（`last.pth` 4→1）与 **1** 个 `tb_folder`（E02） | 是 |
| `supervised-baselines/single_main_ce.py`（`inertial` / `skeleton`） | 测试集 `215` 条 | 全称 `mean accuracy:`（`86.0465` / `53.4884` / `0.5291` & `0.5251`） | 单模态单档 6 次；2t×2档共 12 次 | `120.0` / `110.0`（末轮，E05） | 按 `opt.modality` 区分顶层目录 `./save/inertial/...` 与 `./save/skeleton/...`，但同模态内 2 trial × 2 标签率仍 4→1 共用 `save_folder` 与 `tb_folder`（E02） | **否**（未定义且未保存） |

---

## 3. 逐条独立复核记录（全部 17 条）

### T06：发布归一化 10 项全匹配 861 条且均不匹配 646 条

- **编号**：`T06`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、NumPy `1.20.3`、PyTorch `1.8.1+cpu`）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/data_pre.py#L6-L9,L204-L214`、`Cosmo/sample-code-UTD/CMC/data_pre.py#L6-L9,L204-L214`、`Cosmo/sample-code-UTD/supervised-baselines/data_pre.py#L6-L9,L203-L213`、`Cosmo/sample-code-UTD/UTD-data/split-6-2/`
- **是否隔离及隔离内容**：否（直接只读加载原始 `.npy` 数据与三份 `data_pre.py` 常数模块，使用 `python -B` 无磁盘写入）
- **实际观察或反例**：三份 `data_pre.py` 的 10 项归一化常数完全相同。用全部 `861` 条样本（`646` 训练 + `215` 测试）按自然序 `(a1..a27, s1..s8, t1..t4)` 计算均值与标准差（`ddof=0`），10 项常数误差严格为 **`0.0`**（位级完全一致；字典序最大误差 `2.842170943040401e-14`，即 1 ULP）。改用仅训练受试者 `646` 条计算，10 项 **0/10** 匹配，最大误差 `0.323087120841554`（`MEAN_OF_IMU[1]`：发布 `-0.8661114601303396` vs 仅训练 `-0.5430243392887856`）；与 `unlabel_619`（最大误差 `0.290991`）、5% 实际使用 `540` 条（`0.248425`）、预训练 `513` 条（`0.205767`）均 0/10 匹配。说明输入归一化引入了测试集特征分布统计量，但未将测试样本或测试标签混入训练样本。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2.py`；`workspace/audit/reviews/zhy_evidence/pkg2_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/probe_pkg2_extra.py`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无定性分歧（与 `六轮证据矩阵.csv` 的“确认 / 训练语义修复”一致）。补充实证了按自然顺序重算 861 条时误差严格为 `0.0`，并补测了 540/513 子集同样 0/10 匹配。
- **建议处理**：`训练语义修复`（修复阶段保留“发布 861 常数”和“仅训练侧拟合常数”双模式并记录拟合样本 ID）。

---

### T07：测试集充当 `val_loader` 且逐轮计算测试峰值

- **编号**：`T07`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、PyTorch `1.8.1+cpu`、scikit-learn `0.24.2`）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py#L124-L134,L334-L340`、`Cosmo/sample-code-UTD/CMC/main_linear.py#L121-L131,L327-L333`、`Cosmo/sample-code-UTD/supervised-baselines/attnsense_main_ce.py#L133-L143,L325-L343`、`Cosmo/sample-code-UTD/supervised-baselines/deepsense_main_ce.py#L132-L142,L327-L345`、`Cosmo/sample-code-UTD/supervised-baselines/single_main_ce.py#L135-L153,L333-L350`
- **是否隔离及隔离内容**：是（控制流静态核验未隔离；受控 2-trial×2-epoch 运行循环中隔离了无关前置阻断：`Cosmo` 补注 `guide_flag` 及空权重 `torch.load`，`CMC` 隔离空权重 `torch.load`，`attnsense`/`deepsense` 隔离 `--trial` 的 `str→int` 与 `tb_logger`，全脚本拦截 `np.savetxt`/`save_model`/`os.makedirs`，并以可控分类头输出替换模型前向以走通真实 `set_loader` 与 `validate()`）
- **实际观察或反例**：全部 5 个监督脚本（覆盖 6 条监督路径）均将 `train_test_flag=2` 读取的 `215` 条测试样本（受试者 `s7–s8`）直接封装为 `val_loader`，每轮调用 `validate(val_loader, ...)` 并执行 `if val_acc > best_acc: best_acc = val_acc`，最终写入 `result_record[trial_id, 0] = best_acc` 并汇总均值。受控实测确认所有 6 条路径 `val_loader` 样本量均为 `215`，且当 Epoch 1 正确 `180/215`（`83.72%`）、Epoch 2 降至 `120/215`（`55.81%`）时，`result_record[:, 0]` 均记录测试集峰值 `83.72%`（2 次 trial 均值 `86.0465%`）。边界：该事实仅确认代码逐轮在测试集上追踪峰值，不能单独证明论文表 2 采用了该峰值列（见 Q01）。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2.py`；`workspace/audit/reviews/zhy_evidence/pkg2_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/probe_pkg2_extra.py`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 的“确认 / 训练语义修复”完全一致），在作者声明环境补齐了全部 6 条路径的真实 `set_loader` + `validate()` 受控执行证据。
- **建议处理**：`训练语义修复`（拆分为独立验证选轮与最终测试评测，区分峰值诊断、末轮和独立验证选轮口径）。

---

### T08：末轮宏 F1 也打印成 `mean accuracy` 且量纲不同

- **编号**：`T08`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、PyTorch `1.8.1+cpu`、scikit-learn `0.24.2`）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py#L287,L340-L342,L353-L358`、`Cosmo/sample-code-UTD/CMC/main_linear.py#L280,L333-L335,L345-L350`、`Cosmo/sample-code-UTD/supervised-baselines/attnsense_main_ce.py#L276,L343-L345,L355-L360`、`Cosmo/sample-code-UTD/supervised-baselines/deepsense_main_ce.py#L277,L345-L347,L357-L362`、`Cosmo/sample-code-UTD/supervised-baselines/single_main_ce.py#L285,L350-L352,L362-L367`
- **是否隔离及隔离内容**：是（同 T07，在受控真实 `validate()` + `main()` 循环中隔离无关启动阻断与写盘操作，直接捕获 stdout 汇总打印）
- **实际观察或反例**：5 个监督脚本末尾均以完全相同的 6 行输出打印 `result_record` 的 3 列：`mean accuracy:` / `std accuracy:` 重复三次。实测全部 6 条路径输出均为：第 0 列为测试峰值准确率（百分制 `0–100`，受控实测 `mean accuracy: 86.04651260375977`），第 1 列为末轮准确率（百分制 `0–100`，受控实测 `mean accuracy: 53.488372802734375`），第 2 列为 `sklearn.metrics.f1_score(label_list, pred_list, average="macro")` 计算的末轮宏 F1（比例制 `0–1`，受控实测 `mean accuracy: 0.5226–0.5292`）。`f1_score(..., average="macro")` 计算公式本身无误，缺陷在于三列全部误标为 `mean accuracy` 且百分制与比例制混杂。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2_extra.py`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 的“确认 / 运行修复”完全一致）。
- **建议处理**：`运行修复`（修正打印与记录字段名及单位，不改宏 F1 数学定义）。

---

### T09：DeepSense 及 AttnSense 请求标签量少除了 5，但读取器限制候选并截断

- **编号**：`T09`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、NumPy `1.20.3`）
- **原始位置**：`Cosmo/sample-code-UTD/supervised-baselines/attnsense_main_ce.py#L126`、`Cosmo/sample-code-UTD/supervised-baselines/deepsense_main_ce.py#L125`；对照 `Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py#L117`、`CMC/main_linear.py#L114`、`supervised-baselines/single_main_ce.py#L128`；截断机制见 `Cosmo/sample-code-UTD/supervised-baselines/data_pre.py#L157-L165,L231-L233`
- **是否隔离及隔离内容**：5% 档**未隔离**（直接读取磁盘 `label-27-5-percent`）；10%、15%、20%、30%、40% 五档因压缩包缺失对应目录，采用**同 ID 文件路径重定向**至 646 真实磁盘样本以检验原读取器与截断逻辑
- **实际观察或反例**：`attnsense_main_ce.py:126` 与 `deepsense_main_ce.py:125` 均写成 `num_of_train = (opt.num_train_basic * opt.label_rate * np.ones(opt.num_class)).astype(int)`，漏掉 `/ 5`，在 `5/10/15/20/30/40%` 六档下分别请求 `135, 270, 405, 540, 810, 1080` 条（预期值的 5 倍）。但 `data_pre.py:157-165`（`train_test_flag == 1`）每类只按 `file_per_class = int(label_rate / 5)` 读取恰好 `1, 2, 3, 4, 6, 8` 个文件（且全部 861 份 `.npy` 均为单样本），随后 `data_pre.py:231-233` 执行 `if class_all_num_data < num_per_class[class_id]: num_per_class[class_id] = class_all_num_data`，将请求量强行截断至 `27, 54, 81, 108, 162, 216`。实测 6 档返回的样本量及样本 ID 集合与 `Cosmo`/`CMC`/`Single` 100% 相同。该代码缺陷真实存在，但仅当候选读取上限放宽或迁移至每文件含多样本的数据集时才会引发实际超取，在当前 UTD `data_pre.py` 下被完全遮蔽。
- **独立判定**：`限定成立`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2.py`；`workspace/audit/reviews/zhy_evidence/pkg2_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/probe_pkg2_extra.py`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 的“限定成立 / 运行修复”一致；与 `X01` 分列表述清晰）。补充验证了全部 861 份 `.npy` 文件均为单样本 `(120,6)`/`(20,3,40)`，从而彻底排除了“单文件多样本触发超取”的可能。
- **建议处理**：`运行修复`（补齐 `/ 5` 并保持既有六档 `27..216` 预算不变）。

---

### E01：CMC 监督各次试验曲线和混淆矩阵同名覆盖

- **编号**：`E01`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、PyTorch `1.8.1+cpu`）
- **原始位置**：`Cosmo/sample-code-UTD/CMC/main_linear.py#L295,L342-L343`
- **是否隔离及隔离内容**：是（在真实 `CMC/main_linear.py:main()` 中执行 `--trial 2 --epochs 2`，仅隔离缺失的预训练权重 `torch.load`、用受控分类头控制各轮正确数，并在内存中截获 `np.savetxt` 调用以避免写盘）
- **实际观察或反例**：`CMC/main_linear.py:342-343` 在 `for trial_id in range(opt.trial):` 循环内写入 `"CMC_result_labelrate_{:,}_finetune.txt".format(opt.label_rate)` 与 `"CMC_record_acc_labelrate_{:,}_finetune.txt".format(opt.label_rate)`，未包含 `trial_id`。实测 2 次 trial 产生 **4 次 `np.savetxt` 调用**，但目标路径仅 **2 个唯一文件名**：Trial 0 写入 `trace=120.0` 混淆矩阵与 `[83.7209, 55.8140]` 曲线后，Trial 1 立刻向完全相同的两个文件名写入 `trace=110.0` 与 `[88.3721, 51.1628]`，覆盖前一次试验落盘结果；但内存数组 `result_record`（形状 `(2, 3)`）仍同时汇总了两次试验的均值与标准差（`mean accuracy: 86.0465` / `53.4884`）。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2_extra.py`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 的“确认 / 运行修复”完全一致），在作者声明环境直接截获了真实 `main()` 循环内两次 trial 的载荷覆盖反例。
- **建议处理**：`运行修复`（在输出文件名中加入 `trial_id` 及完整运行标识）。

---

### E02：监督基线目录使用总重复数而非当前编号且未隔离标签率

- **编号**：`E02`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、PyTorch `1.8.1+cpu`）
- **原始位置**：`Cosmo/sample-code-UTD/supervised-baselines/attnsense_main_ce.py#L77,L83-L93,L112-L118,L290,L302,L333-L341,L352-L353`、`deepsense_main_ce.py#L76,L82-L92,L111-L117,L291,L303,L335-L343,L354-L355`、`single_main_ce.py#L79,L85-L95,L114-L120,L299,L311,L340-L348,L360`
- **是否隔离及隔离内容**：是（在真实 `parse_option()` + `main()` 中执行 `2 trial × 2 label_rate (5%, 10%) × 2 epochs, --save_freq 1`；隔离 `attnsense`/`deepsense` 的 `--trial` `str→int`、10% 同 ID 文件重定向、stub `tensorboard_logger` 记录 `logdir`，并在内存中拦截 `os.makedirs`、`save_model` 与 `np.savetxt`）
- **实际观察或反例**：
  - 三个脚本均在 `parse_option()` 中一次性构造 `opt.model_name = '..._trial_{}'.format(..., opt.trial)`，填入的是**总重复次数** `opt.trial`（例如 `2` 或默认 `3`）而非循环变量 `trial_id`（`0, 1, ...`），且完全不包含 `opt.label_rate`。
  - 受控实测 `2 trial × 2 标签率 (5%, 10%)` 共 4 次完整运行（`--save_freq 1, --epochs 2`）：
    - `attnsense_main_ce.py`：共 `12` 次 `save_model` 调用（含 `4` 次 `last.pth`），仅落盘至 **1** 个 `save_folder`（`./save/attnsense/UTD-MHAD_models/attnsense_UTD-MHAD_MyUTDmodel_lr_0.001_decay_0.0001_bsz_16_trial_2/`，3 个唯一文件名 `ckpt_epoch_1.pth`/`ckpt_epoch_2.pth`/`last.pth` 均被 4→1 覆盖）；`4` 次 `tb_logger.Logger` 初始化均指向同 **1** 个 `tb_folder`（注意 TensorBoard 按时间戳创建独立 event 文件，日志混写于同目录而非必然字节覆盖）。
    - `deepsense_main_ce.py`：与上同，`12` 次 `save_model`（`4` 次 `last.pth`）全部碰撞至 **1** 个 `save_folder`，`4` 次 `tb_logger` 指向 **1** 个 `tb_folder`。
    - `single_main_ce.py`：`opt.model_path = './save/{}/{}_models'.format(opt.modality, opt.dataset)` 成功隔离了 `inertial` 与 `skeleton` 两种模态；但在**同一模态内**，2 trial × 2 标签率（`inertial` 与 `skeleton` 各自独立实测）仍发生完全相同的 `12→3`、`4→1` 覆盖（如 `./save/inertial/UTD-MHAD_models/single_UTD-MHAD_MyUTDmodel_lr_0.001_decay_0.0001_bsz_16_trial_2/last.pth`）。
  - 文本输出核验：`attnsense` 与 `deepsense` 的 `.txt` 混淆矩阵与 `record_acc` 文件名包含 `label_rate` 和 `trial_id`（4 次运行生成 8 个不冲突文件名）；但 **`single_main_ce.py` 未定义也未保存 `record_acc` 文件**，仅每 trial 保存 1 份混淆矩阵 `single_result_{modality}_labelrate_{label_rate}_{trial_id}.txt`（4 次运行仅 4 个 `.txt`，`saves_record_acc = False`）。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2_extra.py`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无定性分歧（与 `六轮证据矩阵.csv` 的“确认 / 运行修复”一致）。本次实测额外纠偏并细化了两项细节：(1) `single_main_ce.py` 的真实保存顶层目录为 `./save/{modality}/UTD-MHAD_models/...`（而非 `./save/single/...`），且完全不保存 `record_acc`；(2) 区分了 `attnsense`/`deepsense` 需先隔离 `--trial` 的 `str` 类型缺陷而 `single_main_ce.py` 本身为 `int`。
- **建议处理**：`运行修复`（按 `label_rate` 与 `trial_id` 隔离模型目录、TensorBoard 目录及统一补齐 `single_main_ce.py` 的逐轮记录）。

---

### E03：Cosmo 预训练路径缺视图数且监督结果文件名缺引导开关

- **编号**：`E03`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、PyTorch `1.8.1+cpu`）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/main_con.py#L71-L72,L97-L99,L118-L124`、`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py#L60-L61,L80-L81,L347,L350-L351`
- **是否隔离及隔离内容**：是（预训练 `main_con.py:parse_option()` 因第 99 行引用了未在 parser 中注册的 `opt.trial`，实测中隔离补注 `trial='0'` 并拦截 `os.makedirs`；监督 `main_linear_iterative.py` 在受控真实 `main()` 循环中拦截 `np.savetxt` 并隔离 `guide_flag`/`torch.load`）
- **实际观察或反例**：
  - 预训练（`Cosmo/main_con.py`）：分别传入 `--num_positive 9` 与 `--num_positive 5`，实测 `opt.model_name`、`opt.save_folder`、`opt.tb_folder` 完全相同，均为 `Cosmo_UTD-MHAD_MyUTDmodel_label_5_lr_0.01_decay_0.9_bsz_32_temp_0.07_trial_0_epoch_300`，缺少 `num_positive`。
  - 监督微调（`Cosmo/main_linear_iterative.py`）：第 350–351 行输出路径 `./record/confusion_result_labelrate_{:,}_epoch{}_{}.txt` 与 `./record/confusion_record_acc_labelrate_{:,}_epoch_{}_{}.txt` 仅含 `label_rate`、`iterative_epochs`、`trial_id`，**既缺失 `opt.guide_flag`，也缺失 `opt.method`**（尽管第 347 行打印了 `opt.method`）。实测运行 `--guide_flag 1 --method iterative` 与 `--guide_flag 0 --method finetune` 两组配置，4 次 `np.savetxt` 落盘路径 100% 相同。
  - 条件边界：单次运行内部因已含 `trial_id` 不会自覆盖，仅当在同一工作目录下连续改变 `--num_positive`、`--guide_flag` 或 `--method` 运行时发生路径覆盖；若外部按独立工作目录隔离运行则可避免。
- **独立判定**：`限定成立`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2_extra.py`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无定性分歧（与 `六轮证据矩阵.csv` 的“限定成立 / 运行修复”完全一致）。补充实证了 `Cosmo/main_linear_iterative.py` 同时遗漏 `opt.method`，以及 `Cosmo/main_con.py` 存在未注册 `opt.trial` 的前置依赖。
- **建议处理**：`运行修复`（在阶段 1 路径补入 `num_positive`，在阶段 2 结果文件名补入 `guide_flag` 与 `method`）。

---

### E04：Cosmo 及 CMC 监督脚本接受 `--save_freq` 却不保存第二阶段模型

- **编号**：`E04`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、PyTorch `1.8.1+cpu`）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py#L13-L16,L32-L33,L300-L358`、`Cosmo/sample-code-UTD/CMC/main_linear.py#L13-L16,L32-L33,L292-L350`
- **是否隔离及隔离内容**：静态 AST 扫描未隔离；受控实测在 `Cosmo/main_linear_iterative.py` 与 `CMC/main_linear.py` 的真实 `main()` 中传入 `--save_freq 1 --epochs 2 --trial 2`，拦截 `torch.save` 并隔离 `guide_flag`/`torch.load`/`np.savetxt`
- **实际观察或反例**：两份脚本均在第 32 行声明 `--save_freq`（默认 50），但均未从 `util` 导入 `save_model`，全文件 AST 扫描调用 `save_model` 或 `torch.save` 的行数为 **0**。受控运行 `--save_freq 1 --epochs 2 --trial 2` 时，两脚本实际触发的 `torch.save` 调用数均为 **`0`**（作为对照，同样参数下 `attnsense`/`deepsense`/`single` 均各自触发了 6 次 `save_model`）。因此两阶段方法训练完成后无法落盘微调后的编码器与分类器权重。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2.py`；`workspace/audit/reviews/zhy_evidence/pkg2_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/probe_pkg2_extra.py`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 的“确认 / 运行修复”完全一致）。
- **建议处理**：`运行修复`（按 `--save_freq` 与最终/最佳轮次完整保存第二阶段 `model` + `classifier` 状态，或明确校验无用参数）。

---

### E05：全部模型峰值未绑定对应轮次的混淆矩阵与逐样本预测

- **编号**：`E05`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、PyTorch `1.8.1+cpu`）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py#L334-L351`、`CMC/main_linear.py#L327-L343`、`supervised-baselines/attnsense_main_ce.py#L325-L353`、`deepsense_main_ce.py#L327-L355`、`single_main_ce.py#L333-L360`
- **是否隔离及隔离内容**：是（在全部 5 个监督脚本 6 条路径的真实 `main()` + `validate()` 中构造“峰值早于末轮”的受控序列：Trial 0 Epoch 1 正确 `180/215`、Epoch 2 正确 `120/215`；Trial 1 Epoch 1 正确 `190/215`、Epoch 2 正确 `110/215`，拦截 `np.savetxt` 并检验写入的混淆矩阵）
- **实际观察或反例**：5 个脚本在更新 `if val_acc > best_acc: best_acc = val_acc` 时仅保留标量 `best_acc`，均未快照 `best_confusion`、`best_epoch`、逐样本预测 `pred_list`/`label_list` 或峰值模型权重，循环结束后统一将末轮变量 `confusion` 写入 `.txt`。受控实测中全部 6 条路径落盘的混淆矩阵元素之和为 `215.0`，对角线迹分别为 Trial 0 = **`120.0`**（`55.8140%`）与 Trial 1 = **`110.0`**（`51.1628%`），逐元素对应末轮结果而非峰值轮（`180.0` / `190.0`）；全部脚本均未保存逐样本 ID 与预测结果，且 `single_main_ce.py` 连逐轮准确率数组 `record_acc` 也未保存。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2_extra.py`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 的“确认 / 运行修复”完全一致）；额外记录了 `single_main_ce.py` 缺失 `record_acc` 的差异。
- **建议处理**：`运行修复`（按 `trial_id`、选定轮号绑定保存对应混淆矩阵、逐样本 ID/真值/预测及模型权重）。

---

### P02：表 2 固定 215 条测 5 次时有 3 项不能按末次四舍五入还原；216 条时有 5 项

- **编号**：`P02`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、`fractions.Fraction` / `Decimal`、PyTorch `1.8.1+cpu`）
- **原始位置**：`paper/original/Table02.png`（UTD 列 6 项数值：`0.2279 / 0.4008 / 0.3348 / 0.2930 / 0.5062 / 0.6093`）、`paper/Cosmo-mobicom22-final.pdf` 第 9–10 页（Sec 5.3.3 “repeated five times”、Table 2、Sec 6.2.1）、`Cosmo/sample-code-UTD/Cosmo/util.py#L8-L41`
- **是否隔离及隔离内容**：否（纯精确有理数整数枚举与原 `util.py` `AverageMeter`/`accuracy` 函数实测，无外部环境依赖或隔离）
- **实际观察或反例**：
  - 在 `ROUND_HALF_UP`（传统四舍五入）与 `ROUND_HALF_EVEN`（银行家舍入）两种规则下结果完全一致：
    - 固定 `N=215`、5 次等权样本均值 `k/1075`、末次舍入至 4 位小数：**3 项不可还原**——`Skeleton 0.4008`（最近 `431/1075=0.400930`，误差 `1.30e-4`）、`DeepSense 0.3348`（最近 `360/1075=0.334884`，误差 `8.37e-5`）、`CMC 0.5062`（最近 `544/1075=0.506047`，误差 `1.53e-4`）；`IMU=245/1075`、`AttnSense=315/1075`、`Cosmo=655/1075` 均可达（且对 `R=1,2,3,4,5` 次重复，不符集合均为此 3 项）。
    - 固定 `N=216`、5 次等权样本均值 `k/1080`、末次舍入至 4 位小数：**5 项不可还原**（`IMU, Skeleton, DeepSense, AttnSense, CMC`），仅 `Cosmo 0.6093 = 658/1080 (0.609259)` 可达。
  - **边界扩展与反例**：
    1. 在 `N=215` 下，若每轮先舍入 4 位小数（对应代码中 `best accuracy: {:.2f}` 百分比输出）再求 5 次均值，或末次采用截断 `ROUND_DOWN`，则 `DeepSense 0.3348` 变为可达，仅余 `Skeleton` 与 `CMC` 2 项不符（而单次留 5 位小数对应 `{:.3f}%` 仍为 3 项不符；`N=216` 下即使单次预舍入仍为 5 项不符）。
    2. 在真实 `N=215`（26 类各 8 条 + 第 27 类 7 条）下若换用 **27 类等权宏召回** `(A/40 + B/35)/27 = (7A + 8B)/7560`，精确有理数枚举在两种舍入方式下均可为**全部 6 项**找到 5–6 组整数解（如 `Skeleton: A=426, B=6 -> 0.40079365`）。**重要边界**：该 27 类等权构造仅为存在性反例，**不代表作者实际使用了宏召回**——实测公开 `util.py` 的 `AverageMeter` + `accuracy()`（`bsz=16, 27`）证实代码计算的是样本等权准确率（误差 `3.55e-7`），与 27 类宏召回差异显著（`0.4479%`）。
    3. 本条仅否定“固定 `215`/`216` + 样本等权 + 5 次均值 + 末次四舍五入”的特定联合假设，不能作为伪造或特定聚合方式的直接证据。另附带记录论文 6.2.1 节正文 `20.93%` 与表 2 差值 `0.6093 - 0.4008 = 20.85%` 不一致。
- **独立判定**：`限定成立`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2.py`；`workspace/audit/reviews/zhy_evidence/pkg2_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/probe_pkg2_extra.py`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`；`paper/original/Table02.png`
- **与现有结论的分歧**：无定性分歧（与 `六轮证据矩阵.csv` 的“限定成立 / 无需修复”一致）。补充了精确有理数双舍入一致性证明、单次 4 位舍入/截断边界（2 项 vs 3 项）、`AverageMeter` 样本级口径实证及论文 6.2.1 节 `20.93%` 附带观察。
- **建议处理**：`无需修复`（属论文算术核验边界，需向作者核实逐次分母与汇总脚本，不得修改原始论文或代码以倒推口径）。

---

### P03：论文 864 及 216 与数据包内 861 及 215 不一致

- **编号**：`P03`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、NumPy `1.20.3`）
- **原始位置**：`paper/Cosmo-mobicom22-final.pdf` 第 9 页 Table 1 & Sec 6.1（UTD 总样本 `864`）、`paper/original/Table02.png`（UTD Testing data `216`）；`Cosmo/UTD-data.zip`；`Cosmo/sample-code-UTD/UTD-data/split-6-2/`；`Cosmo/sample-code-UTD/Cosmo/data_pre.py#L175-L177,L190-L192`（另两份 `data_pre.py` 同）
- **是否隔离及隔离内容**：否（直接只读清点 `UTD-data.zip` 与磁盘 `split-6-2/` 全部 `.npy` 文件并比对原图与源码）
- **实际观察或反例**：论文表 1 及 6.1 节称 UTD 共 `864` 条样本，表 2 称 UTD 测试集 `216` 条。实测 `Cosmo/UTD-data.zip` 与磁盘解压目录完全一致，均含 `1722` 个 `.npy` 文件 = **`861` 对样本**（5% 标注 `27` + 未标注 `619` = 训练池 `646`；测试集 **`215`**）。相对满格 `27 × 8 × 4 = 864` 精确缺失 3 条 ID：**`a8_s1_t4`**、**`a23_s6_t4`**（训练侧）、**`a27_s8_t4`**（测试侧，使第 27 类测试仅 7 条，其余 26 类各 8 条）。三份 `data_pre.py` 均显式以 `if temp_file == 'a8_s1_t4' or temp_file == 'a23_s6_t4' or temp_file == 'a27_s8_t4'` 跳过该 3 条记录（与公开 UTD-MHAD 数据集本身缺损 3 条深度/序列的历史事实吻合，但论文表 1/表 2 仍写名义满格数 864/216）。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2.py`；`workspace/audit/reviews/zhy_evidence/pkg2_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`；`paper/original/Table02.png`
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 的“确认 / 无需修复”完全一致）。
- **建议处理**：`无需修复`（如实按 `861 / 215` 报告并记录差异，严禁复制样本补齐至 216）。

---

### P04：图 11(b) 10% 标签图注 56 与硬编码名单 54 不一致

- **编号**：`P04`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`）
- **原始位置**：`paper/original/Fig11.png` 子图 `(b) UTD` 横轴刻度；`Cosmo/sample-code-UTD/Cosmo/data_pre.py#L83-L91`、`CMC/data_pre.py#L82-L90`、`supervised-baselines/data_pre.py#L82-L90`
- **是否隔离及隔离内容**：静态与图面核对未隔离；10% 读取重放因磁盘缺失 `label-54-10-percent` 采用同 ID 重定向至 646 真实池
- **实际观察或反例**：`paper/original/Fig11.png` 中 `(b) UTD` 横轴明确标注五档为 `27 (5%)`、**`56 (10%)`**、`108 (20%)`、`162 (30%)`、`216 (40%)`。而三份 `data_pre.py` 在 `elif label_rate == 10:` 分支一致定义为 `train_folder = 'label-54-10-percent'`，硬编码 `label_file_name` 长度严格为 **`54`**（27 类 × 每类 2 条，无重复，`54 / 540 = 10.0%`；而 `56` 不能被 `27` 整除）。同 ID 重放实际加载量亦严格为 `54` 条。另附带核实代码包含 `15%`（`label-81-15-percent`，81 条）分支，但图 11(b) 未绘制该档。
- **独立判定**：`确认`
- **证据路径**：`paper/original/Fig11.png`；`workspace/audit/reviews/zhy_evidence/probe_pkg2.py`；`workspace/audit/reviews/zhy_evidence/pkg2_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 的“确认 / 无需修复”完全一致）。
- **建议处理**：`无需修复`（保留文档记录并待向作者确认原始 10% 名单，不得擅自多补 2 条样本）。

---

### L04：固定监督名单且重复加载同一预训练检查点

- **编号**：`L04`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、PyTorch `1.8.1+cpu`）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/data_pre.py#L78-L165,L231-L234`、`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py#L146,L303-L309`、`Cosmo/sample-code-UTD/CMC/main_linear.py#L142,L295-L301`
- **是否隔离及隔离内容**：5% 档 3 次重复取样核验**未隔离**；检查点路径核验在受控真实 `main()` 中通过拦截 `torch.load` 路径完成（隔离缺失 `.pth` 与 `guide_flag`）
- **实际观察或反例**：
  - 连续 3 次调用 `Cosmo/data_pre.py:load_data(..., flag=1, label_rate=5)`（不重置全局随机数状态），3 次返回完全相同的 `27` 条硬编码样本 ID（`all_3_trials_same_27_label_ids = True`）；高档位因 `class_all_num_data == file_per_class`，同样只会全量加载该档固定的 `label_file_name` 集合（仅类内排列顺序可置换）。
  - `Cosmo/main_linear_iterative.py:146` 与 `CMC/main_linear.py:142` 的 `set_model(opt)` 均硬编码 `..._trial_0_epoch_300/last.pth` 且不接收 `trial_id`。受控 2 次 trial 实测拦截到两次 `torch.load` 路径完全一致：Cosmo 两次均为 `./save/Cosmo/UTD-MHAD_models/Cosmo_UTD-MHAD_MyUTDmodel_label_5_lr_0.01_decay_0.9_bsz_32_temp_0.07_trial_0_epoch_300/last.pth`，CMC 两次均为 `./save/CMC/UTD-MHAD_models/CMC_UTD-MHAD_MyUTDmodel_label_5_lr_0.01_decay_0.9_bsz_27_temp_0.07_trial_0_epoch_300/last.pth`。
  - 边界说明：该设计下重复试验仍含分类器随机初始化与 DataLoader `shuffle=True` 的随机性，并非零随机性，但不反映预训练种子变化或标注子集重抽样方差。另注：阶段 1 `flag=3` 读取未标注数据时虽按类分层抽取每类 19 条，但对比损失训练循环忽略标签 `y`（`for idx, (input_data1, input_data2, _) in enumerate(train_loader)`）。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2.py`；`workspace/audit/reviews/zhy_evidence/pkg2_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/probe_pkg2_extra.py`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 的“确认 / 训练语义修复”完全一致）。
- **建议处理**：`训练语义修复`（复现实验中明确区分“固定预训练重复微调”与“多种子全流程独立重复”，并为每次试验显式绑定检查点与样本清单）。

---

### L05：6 档标签集不嵌套且 5% 升 10% 只保留 2 条

- **编号**：`L05`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、NumPy `1.20.3`）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/data_pre.py#L78-L154`（`CMC/data_pre.py`、`supervised-baselines/data_pre.py` 逐字节一致）；对照 `paper/original/Fig11.png` 子图 `(b) UTD` 与论文 Sec 6.2.2（第 10 页）
- **是否隔离及隔离内容**：6 档硬编码标签名单集合运算**未隔离**；完整 540 样本池（`label ∪ unlabel`）跨档重放对 10%–40% 采用**同 ID 重定向**至 646 真实磁盘文件并在每档独立重置 `random.seed(0)`（等价于各档作为独立进程运行）
- **实际观察或反例**：
  - 6 档硬编码标注集（`27, 54, 81, 108, 162, 216`）彼此均不嵌套：
    - `5% (27) → 10% (54)`：标注集仅共享 **2 条**（精确 ID：`a1_s6_t3`、`a19_s5_t4`），其余 25 条离开标注集；
    - `10% → 15%` 共享 `7` 条；`15% → 20%` 共享 `17` 条；`10% → 20%`（图 11b 相邻档）共享 `7` 条；`20% → 30%` 共享 `25` 条；`30% → 40%` 共享 `50` 条。
  - 进一步重放各档完整 540 训练总池（`label ∪ unlabel`，独立进程 `random.seed(0)`）：虽然总量均固定为 `540`，但样本身份跨档持续置换——`5% → 10%` 共享 **450** 条、替换 **90** 条（原 27 条标注中 2 条留标注、18 条转未标注、7 条退出 540 池）；`10% → 15%` 共享 `460` / 替换 `80`；`15% → 20%` 共享 `455` / 替换 `85`；`10% → 20%` 共享 **`450`** / 替换 **`90`**；`20% → 30%` 共享 `453` / 替换 `87`；`30% → 40%` 共享 `454` / 替换 `86`。
  - 边界说明：论文 Sec 6.2.2 原文仅声明“fix the amount of total training data”，并未承诺标注集逐档嵌套或 540 样本身份恒定；故本条揭示的是固定总量与固定样本身份之间的实验解释边界，而非代码崩溃错误。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2.py`；`workspace/audit/reviews/zhy_evidence/pkg2_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/probe_pkg2_extra.py`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 的“确认 / 无需修复”完全一致）；额外给出 5%→10% 唯一共享的两条精确 ID（`a1_s6_t3`、`a19_s5_t4`）以及全部 6 组迁移与 6×6 交集矩阵。
- **建议处理**：`无需修复`（不改动作者公开名单；后续消融实验若需控制样本身份，可另行设计嵌套划分对照）。

---

### Q01：论文表 2 是否使用测试峰值作为最终成绩

- **编号**：`Q01`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`）
- **原始位置**：`paper/original/Table02.png`、`paper/Cosmo-mobicom22-final.pdf` 第 10–11 页（Sec 6.2.1、Sec 6.3）；五个监督脚本汇总段（`Cosmo/main_linear_iterative.py#L340-L358`、`CMC/main_linear.py#L333-L350`、`attnsense_main_ce.py#L343-L360`、`deepsense_main_ce.py#L345-L362`、`single_main_ce.py#L350-L367`）
- **是否隔离及隔离内容**：否（直接对照源码输出结构、论文原文与表 2 算术核验边界，确认缺失材料）
- **实际观察或反例**：
  - 全部 5 个监督脚本在运行时同时维护并打印 `result_record[:, 0]`（测试集峰值 `best_acc`）和 `result_record[:, 1]`（末轮测试准确率 `val_acc`），且均将二者打印为同名 `mean accuracy:`，落盘混淆矩阵又属于末轮（E05）。
  - 论文 6.2.1 节与表 2 仅报告 `mean accuracy`，未说明对应代码第 0 列还是第 1 列（或独立早停轮次）；6.3 节虽称 Cosmo 约 30–50 轮达到最高测试准确率，但无法据此判定表 2 是否直接取测试峰值。
  - P02 算术核验亦无法区分峰值与末轮（尤其 Cosmo `0.6093` 在 `N=215` 与 `N=216` 下均可达）。
  - 关键缺失材料：各方法 5 次试验的原始样本 ID、逐轮准确率曲线（`record_acc` 或控制台日志）、表 2 实际采用轮号、对应混淆矩阵与汇总脚本均未公开。
- **独立判定**：`待证（同意待证）`
- **证据路径**：`paper/original/Table02.png`；`workspace/audit/reviews/zhy_evidence/pkg2_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 的“待证 / 无需修复”完全一致，确认现有证据既不能证实也不能排除表 2 采用测试峰值）。
- **建议处理**：`无需修复`（保留待证状态，待补充作者原始逐轮日志与汇总脚本后再行判定）。

---

### X01：升到高标签档必然多取 5 倍样本

- **编号**：`X01`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、NumPy `1.20.3`）
- **原始位置**：`Cosmo/sample-code-UTD/supervised-baselines/attnsense_main_ce.py#L126`、`deepsense_main_ce.py#L125`、`supervised-baselines/data_pre.py#L157-L165,L231-L234`
- **是否隔离及隔离内容**：5% 档**未隔离**；10%–40% 五档因 `UTD-data.zip` 未提供高档目录，通过**同 ID 文件路径重定向**至 646 真实池执行原 `data_pre.py` 逻辑（隔离目录缺失，不改任何读取或截断逻辑）
- **实际观察或反例**：直接反例覆盖全部 6 个支持档位（`5, 10, 15, 20, 30, 40%`）。尽管 `AttnSense`/`DeepSense` 传入的 `num_of_train` 总和高达 `135, 270, 405, 540, 810, 1080`，但：(1) `data_pre.py:157-165` 每类严格仅加载 `file_per_class = int(label_rate / 5)` 个文件，(2) 全部 `861` 份 `.npy` 文件每份严格仅含 1 条样本，(3) `data_pre.py:231-233` 的截断分支将 `num_per_class[class_id]` 钳制为 `class_all_num_data`。实测 6 档实际返回样本量严格为 **`27, 54, 81, 108, 162, 216`**，样本 ID 集合与 `Cosmo`/`CMC`/`Single` 100% 相同，直接证伪“升到高标签档必然多取 5 倍样本”。（同时保留 T09 的请求式笔误，且注明 10%–40% 缺目录无法原样直接运行。）
- **独立判定**：`排除`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2.py`；`workspace/audit/reviews/zhy_evidence/pkg2_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 的“排除 / 无需修复”完全一致）。
- **建议处理**：`无需修复`（原命题已证伪；请求式笔误由 `T09` 单独承接）。

---

### X02：剩余 106 条没用就算程序错误

- **编号**：`X02`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`D:\Anaconda\envs\cosmo_py397`（Python `3.9.7`、NumPy `1.20.3`）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/main_con.py#L132-L135`、`CMC/main_con.py#L134-L137`、`Cosmo/main_linear_iterative.py#L117-L122`、`Cosmo/UTD-data.zip`、`paper/Cosmo-mobicom22-final.pdf` 第 10 页（Sec 6.2.2）
- **是否隔离及隔离内容**：否（5% 档原生重放训练、未标注、测试三路数据加载并清点 646 训练池每类余额）
- **实际观察或反例**：训练受试者 `s1–s6` 共 `646` 条（25 类各 `24` 条，`a8` 与 `a23` 各 `23` 条）。两阶段预训练固定按每类 `20 - label_rate / 5` 条取未标注数据，监督阶段按每类 `label_rate / 5` 条取标注数据，二者之和恒为 **每类 20 条 × 27 类 = 540 条**，从而在全部 6 档下同时实现：(1) 各类严格均衡（不受 `a8`/`a23` 缺 1 条影响），(2) 标签率恰好等于整数百分比 `27/540 = 5.0%`、……、`216/540 = 40.0%`（若使用全部 646 条，则 `27/646 = 4.1796%` 且类不均衡），(3) 符合论文 Sec 6.2.2“固定总训练量”的实验设定。5% 档原生实测三集合互斥（交集全 `0`），剩余 `25 × 4 + 2 × 3 = 106` 条仅留在训练池中未被抽入（不可将其误称为已有验证集）。因此剩余 106 条属有意识的类均衡与定额比例设计，不能仅凭未用即认定为程序错误。
- **独立判定**：`排除`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg2.py`；`workspace/audit/reviews/zhy_evidence/pkg2_results_py397_pt181.json`；`workspace/audit/reviews/zhy_evidence/probe_pkg2_extra.py`；`workspace/audit/reviews/zhy_evidence/pkg2_extra_py397_pt181.json`
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 的“排除 / 无需修复”完全一致）。
- **建议处理**：`无需修复`（原命题已排除；文档中清楚说明 540 均衡预算与 646 训练池的关系即可）。

---

## 4. 分包 2 汇总统计表

### 4.1 17 条逐项总览

| 编号 | 核心命题 | 原始定位（简） | 独立判定（`zhy`） | 六轮矩阵判定 | 是否存在定性分歧 | 建议处理 |
| --- | --- | --- | --- | --- | :---: | --- |
| `T06` | 发布归一化 10 项全匹配 861 条、不匹配 646 条 | 三份 `data_pre.py#L6-L9` | 确认 | 确认 | 否（补证自然序误差 `0.0`） | 训练语义修复 |
| `T07` | 测试集充当 `val_loader` 且逐轮计算测试峰值 | 5 个监督入口 `set_loader`/`main` | 确认 | 确认 | 否 | 训练语义修复 |
| `T08` | 末轮宏 F1 也打印成 `mean accuracy` 且量纲不同 | 5 个监督入口 `main` 末尾 | 确认 | 确认 | 否 | 运行修复 |
| `T09` | AttnSense/DeepSense 请求少除 5 但被读取器截断 | `attnsense_main_ce.py#L126`、`deepsense_main_ce.py#L125`、`data_pre.py#L157-L234` | 限定成立 | 限定成立 | 否（补证全 861 文件均为单样本） | 运行修复 |
| `E01` | CMC 监督各次试验曲线和混淆矩阵同名覆盖 | `CMC/main_linear.py#L342-L343` | 确认 | 确认 | 否 | 运行修复 |
| `E02` | 监督基线目录用总重复数且未隔离标签率 | 3 个监督基线 `parse_option`/`main` | 确认 | 确认 | 否（纠偏 `single` 路径及无 `record_acc`） | 运行修复 |
| `E03` | Cosmo 预训练路径缺视图数、监督文件名缺引导开关 | `Cosmo/main_con.py#L97-L99`、`main_linear_iterative.py#L350-L351` | 限定成立 | 限定成立 | 否（补证同时缺 `method` 及缺 `--trial`） | 运行修复 |
| `E04` | Cosmo/CMC 监督接受 `--save_freq` 却不保存模型 | `Cosmo/main_linear_iterative.py#L32`、`CMC/main_linear.py#L32` | 确认 | 确认 | 否 | 运行修复 |
| `E05` | 全部模型峰值未绑定对应轮次混淆矩阵与逐样本预测 | 5 个监督入口 `main` 循环尾 | 确认 | 确认 | 否（补记 `single` 不存 `record_acc`） | 运行修复 |
| `P02` | 表 2 固定 215 条 5 次有 3 项不符；216 条有 5 项不符 | `paper/original/Table02.png`、`util.py` | 限定成立 | 限定成立 | 否（补精确有理数/单次舍入边界/`AverageMeter` 实证） | 无需修复 |
| `P03` | 论文 864/216 与包内 861/215 不一致 | Table 1/2、`UTD-data.zip`、`data_pre.py` | 确认 | 确认 | 否 | 无需修复 |
| `P04` | 图 11(b) 10% 图注 56 与硬编码名单 54 不一致 | `paper/original/Fig11.png`、三份 `data_pre.py#L83-L91` | 确认 | 确认 | 否 | 无需修复 |
| `L04` | 固定监督名单且重复加载同一 `trial_0` 预训练检查点 | `data_pre.py`、`Cosmo/CMC` 监督 `set_model` | 确认 | 确认 | 否 | 训练语义修复 |
| `L05` | 6 档标签集不嵌套且 5%→10% 仅保留 2 条 | 三份 `data_pre.py#L78-L154`、`Fig11.png` | 确认 | 确认 | 否（补精确 2 条 ID 及 6×6 矩阵） | 无需修复 |
| `Q01` | 论文表 2 是否使用测试峰值作为最终成绩 | `Table02.png`、5 个监督入口 | 待证（同意待证） | 待证 | 否 | 无需修复 |
| `X01` | 升到高标签档必然多取 5 倍样本 | `attnsense`/`deepsense` + `data_pre.py` | 排除 | 排除 | 否 | 无需修复 |
| `X02` | 剩余 106 条没用就算程序错误 | `main_con.py`、`UTD-data.zip`、Sec 6.2.2 | 排除 | 排除 | 否 | 无需修复 |

### 4.2 判定 × 建议处理交叉统计

| 唯一主处理方向 | 确认 | 限定成立 | 待证（同意待证） | 排除 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 运行修复 | 5（`T08, E01, E02, E04, E05`） | 2（`T09, E03`） | 0 | 0 | **7** |
| 训练语义修复 | 3（`T06, T07, L04`） | 0 | 0 | 0 | **3** |
| 方法重建 | 0 | 0 | 0 | 0 | **0** |
| 无需修复 | 3（`P03, P04, L05`） | 1（`P02`） | 1（`Q01`） | 2（`X01, X02`） | **7** |
| **合计** | **11** | **3** | **1** | **2** | **17** |
