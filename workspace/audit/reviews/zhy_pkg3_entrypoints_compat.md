# 分包 3 独立复核报告：入口与兼容（R01–R10、C01–C06、T10–T12、L01 及候选甲/乙）

## 1. 复核元数据与只读自检声明

| 字段 | 内容 |
|---|---|
| 复核分包 | 分包 3：入口与兼容（20 条稳定编号 + 2 个未编号候选，共 22 项） |
| 覆盖编号 | `R01, R02, R03, R04, R05, R06, R07, R08, R09, R10, C01, C02, C03, C04, C05, C06, T10, T11, T12, L01`；未编号候选：`候选甲`、`候选乙` |
| 复核者代号 | `zhy`（朱海洋） |
| 复核日期 | `2026-12-26` |
| 基准提交与分支 | `main@8337e40`（当前工作分支：`review/zhy`；上游锁定 README 快照：`7f6d849`） |
| 精确复核环境 | Conda 环境 `D:\Anaconda\envs\cosmo_py397`（精确匹配上游 README 声明）：Python `3.9.7`（MSC v.1916 64 bit）、PyTorch `1.8.1+cpu`、torchvision `0.9.1+cpu`、scikit-learn `0.24.2`、opencv-python `4.5.5`、numpy `1.20.3`；操作系统 `Windows-10-10.0.26300-SP0`；`torch.cuda.is_available() == False`；未安装 `tensorboard_logger` 与 `apex` |
| 复核方法 | 全程直接通读 `Cosmo/sample-code-UTD/` 下全部 20 个 `.py` 源码及 `workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md`，独立编写并运行只读探针 `workspace/audit/reviews/zhy_evidence/probe_pkg3.py` 产出 `workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`，先独立给出全部 22 项判定，最后逐条比对 `workspace/audit/六轮证据矩阵.csv`（未抄写 `workspace/audit/运行阻断与兼容性.md` 等前人报告） |
| 只读自检声明 | 所有 Python 调用均附加 `-B` 与 `PYTHONDONTWRITEBYTECODE=1`，动态探针均以内存拦截替代 `os.makedirs`、`torch.save`、`np.savetxt` 等写盘操作；严禁修改 `workspace/audit/reviews/` 之外的任何文件。核验完成后执行 `git status --short Cosmo` 输出为空，确认 `Cosmo/`、`data/`、`paper/` 及原有审计台账/矩阵均零修改、零残留 `__pycache__` |

### 本机未覆盖的设备、版本与数据边界（单列）

依据交接文档第 5 节要求，以下受限于本机软硬件或原始分发包条件的验证边界特此单列，不作超范围外推：

1. **无 CUDA / 多 GPU 硬件**（`torch.cuda.is_available() == False`）：`C02` 中的单卡（`device_count == 1`）与多卡（`device_count > 1`）分支在 CPU 上以等价 `DataParallel` 包装与键名去前缀逻辑模拟验证，未在实机多 GPU 上实测跨卡迁移。
2. **本机未安装 PyTorch 2.6+ / 2.10 环境**：`C01` 在作者声明环境 PyTorch `1.8.1+cpu` 上已**实测通过**（且实测显式传 `weights_only=False` 会触发 `TypeError`）；PyTorch `>= 2.6` 默认 `weights_only=True` 拒绝 `argparse.Namespace` 属于公开 API 变更事实与前人 PyTorch `2.10.0` 记录，本机未复跑 PyTorch `2.10.0`。
3. **发布包 `UTD-data` 仅含 `5%` 目录**：`Cosmo/sample-code-UTD/UTD-data/split-6-2/train/` 下仅有 `label-27-5-percent`，缺失 `10%/15%/20%/30%/40%` 目录；因此 `R02` 中 `15%` 监督 81 样本（`81 % 16 == 1`）的单条尾批复核采用真实 UTD 样本张量构造 `bsz=1` 输入配合算术校验与模型模式切换实测完成，未在真实 `label-81-15-percent` 目录上全量读取；`C06` 对 `10%/15%` 验证了精确的 `FileNotFoundError`。
4. **未实装 `tensorboard_logger` 与 `apex`**：本机严格按照上游 README Requirements（`upstream_README_7f6d849.md:4-11`）搭建环境，未额外安装未声明包；后续层级的隔离实测使用内存 stub 模块实现。

---

## 2. 作者声明环境（Python 3.9.7 + PyTorch 1.8.1）8 条 README 命令实测汇总

### 2.1 原样执行首错汇总表（无任何隔离，`python -B`）

证据来源：`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json` → `readme_raw_commands`。

| 序号 | README 行号 | 工作目录（相对仓库） | 原样命令（`python -B`） | 退出码 | stdout 关键摘要 | 实际首错异常与源码位置 | 对应编号 |
|---:|---:|---|---|---:|---|---|---|
| 1 | L69 | `Cosmo/sample-code-UTD/Cosmo` | `main_con.py --batch_size 32 --label_rate 5 --learning_rate 0.01` | `1` | （空） | `ModuleNotFoundError: No module named 'tensorboard_logger'`（`Cosmo/main_con.py:10`） | `L01` |
| 2 | L70 | `Cosmo/sample-code-UTD/Cosmo` | `main_linear_iterative.py --batch_size 16 --label_rate 5 --learning_rate 0.001 --guide_flag 1 --method iterative` | `1` | 正常加载 5% 训练集 `(27, 120, 6)` / `(27, 40, 20, 3)` 与测试集 `(215, ...)`（打印 `No such file: a27_s8_t4` 两次） | `NameError: name 'guide_flag' is not defined`（`Cosmo/main_linear_iterative.py:142`） | `R03` |
| 3 | L75 | `Cosmo/sample-code-UTD/CMC` | `main_con.py --batch_size 32 --label_rate 5 --learning_rate 0.01` | `1` | （空） | `ModuleNotFoundError: No module named 'tensorboard_logger'`（`CMC/main_con.py:10`） | `L01` |
| 4 | L76 | `Cosmo/sample-code-UTD/CMC` | `main_linear.py --batch_size 16 --label_rate 5 --learning_rate 0.001` | `1` | 正常加载 5% 训练集 `(27, ...)` 与测试集 `(215, ...)` | `FileNotFoundError: [Errno 2] No such file or directory: './save/CMC/UTD-MHAD_models/CMC_UTD-MHAD_MyUTDmodel_label_5_lr_0.01_decay_0.9_bsz_27_temp_0.07_trial_0_epoch_300/last.pth'`（`CMC/main_linear.py:143`） | 缺一阶段产物；路径硬拼 `bsz_27` 构成 `R10` 线索（需配路径比对） |
| 5 | L82 | `Cosmo/sample-code-UTD/supervised-baselines` | `attnsense_main_ce.py --batch_size 16 --label_rate 5 --learning_rate 0.001` | `1` | （空） | `ModuleNotFoundError: No module named 'tensorboard_logger'`（`supervised-baselines/attnsense_main_ce.py:9`） | `L01` |
| 6 | L83 | `Cosmo/sample-code-UTD/supervised-baselines` | `deepsense_main_ce.py --batch_size 16 --label_rate 5 --learning_rate 0.001` | `1` | （空） | `ModuleNotFoundError: No module named 'tensorboard_logger'`（`supervised-baselines/deepsense_main_ce.py:9`） | `L01` |
| 7 | L84 | `Cosmo/sample-code-UTD/supervised-baselines` | `single_main_ce.py --modality inertial --batch_size 16 --label_rate 5 --learning_rate 0.001` | `1` | （空） | `ModuleNotFoundError: No module named 'tensorboard_logger'`（`supervised-baselines/single_main_ce.py:9`） | `L01` |
| 8 | L85 | `Cosmo/sample-code-UTD/supervised-baselines` | `single_main_ce.py --modality skeleton --batch_size 16 --label_rate 5 --learning_rate 0.001` | `1` | （空） | `ModuleNotFoundError: No module named 'tensorboard_logger'`（`supervised-baselines/single_main_ce.py:9`） | `L01` |

> **原样实测小结**：在严格按上游 README Requirements 搭建的精确环境中，8 条 Quick Start 命令 **0/8 可启动**：6 条（涉及 5 个脚本）在顶层导入即因未声明的 `tensorboard_logger`（`L01`）失败，1 条因 `guide_flag` 未定义（`R03`）失败，1 条因缺一阶段检查点（且硬拼 `bsz_27` 与 README 第 75 行 `--batch_size 32` 冲突）失败。

### 2.2 仅隔离日志依赖（内存占位 `tensorboard_logger` + 拦截 `os.makedirs`）后的下一处停止点汇总表

证据来源：`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json` → `readme_after_tb_isolation`。

| 序号 | 命令标识 | 隔离内容 | 拦截到的 `os.makedirs` 次数 | 下一处停止点（异常类型、信息与行号） | 对应编号 / 说明 |
|---:|---|---|---:|---|---|
| 1 | `cmd1_cosmo_con` | 内存 stub `tensorboard_logger` + 拦截 `os.makedirs` | `0` | `AttributeError: 'Namespace' object has no attribute 'trial'`（`Cosmo/main_con.py:99`） | `R01`（解析阶段即断，尚未建目录） |
| 2 | `cmd2_cosmo_lin` | 同上（本脚本未导入 `tensorboard_logger`） | `0` | `NameError: name 'guide_flag' is not defined`（`Cosmo/main_linear_iterative.py:142`） | `R03` |
| 3 | `cmd3_cmc_con` | 内存 stub `tensorboard_logger` + 拦截 `os.makedirs` | `0` | `ImportError: cannot import name 'TwoCropTransform' from 'util'`（`CMC/main_con.py:14`） | `R06`（导入阶段即断） |
| 4 | `cmd4_cmc_lin` | 同上（本脚本未导入 `tensorboard_logger`） | `0` | `FileNotFoundError: './save/CMC/UTD-MHAD_models/...bsz_27.../last.pth'`（`CMC/main_linear.py:143`） | 缺一阶段产物；与 `R10` 关联 |
| 5 | `cmd5_attnsense` | 内存 stub `tensorboard_logger` + 拦截 `os.makedirs` | `2`（tb 与 models 目录） | `TypeError: 'str' object cannot be interpreted as an integer`（`supervised-baselines/attnsense_main_ce.py:288`） | `R09`（`opt.trial == '3'` 为 `str`） |
| 6 | `cmd6_deepsense` | 内存 stub `tensorboard_logger` + 拦截 `os.makedirs` | `2` | `TypeError: 'str' object cannot be interpreted as an integer`（`supervised-baselines/deepsense_main_ce.py:289`） | `R09`（`opt.trial == '3'` 为 `str`） |
| 7 | `cmd7_single_imu` | 内存 stub `tensorboard_logger`（`StopAtLogger`）+ 拦截 `os.makedirs` | `2` | 顺利通过 `parse_option`、`set_loader`、`set_model`、`set_optimizer`，安全抵达 `single_main_ce.py:311` `tb_logger.Logger(logdir=./save/inertial/UTD-MHAD_tensorboard\single_UTD-MHAD_MyUTDmodel_lr_0.001_decay_0.0001_bsz_16_trial_3)` | **无前置阻断**；进一步以 `noop` stub + `--num_workers 0 --epochs 1 --trial 1` 并内存拦截 `torch.save`/`np.savetxt` 实测，**完整跑通 1 轮真实训练与验证**（`ok=True`，记录 7 条 tb 日志，模拟落盘 `last.pth` 与 `single_result_inertial_labelrate_5_0.txt`） |
| 8 | `cmd8_single_skel` | 内存 stub `tensorboard_logger`（`StopAtLogger`）+ 拦截 `os.makedirs` | `2` | 顺利通过前置初始化，安全抵达 `single_main_ce.py:311` `tb_logger.Logger(logdir=./save/skeleton/UTD-MHAD_tensorboard\single_UTD-MHAD_MyUTDmodel_lr_0.001_decay_0.0001_bsz_16_trial_3)` | **无前置阻断**；进一步以 `noop` stub + `--num_workers 0 --epochs 1 --trial 1` 实测，**完整跑通 1 轮真实训练与验证**（`ok=True`，记录 7 条 tb 日志，模拟落盘 `last.pth` 与 `single_result_skeleton_labelrate_5_0.txt`） |

> **关键新发现**：全仓 7 个入口脚本中，**仅 `supervised-baselines/single_main_ce.py`（`inertial` 与 `skeleton` 两条命令）在补齐/隔离 `tensorboard_logger` 后即可直接完成 5% 默认任务的完整训练-验证循环**；其余 6 个入口脚本均存在独立于 `L01` 之外的代码级运行阻断或衔接断链。

---

## 3. 逐条独立复核记录（20 条稳定编号 + 2 个未编号候选）

### R01

- **编号**：`R01`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/main_con.py:29-85`（`parse_option` 参数定义区未声明 `--trial`）、`Cosmo/sample-code-UTD/Cosmo/main_con.py:97-99`（`opt.model_name` 格式化引用 `opt.trial`）；对照 `workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md:69`
- **是否隔离及隔离内容**：是；内存 stub `tensorboard_logger` 以绕过顶层 `L01`，拦截 `os.makedirs` 避免建目录
- **实际观察或反例**：
  1. 传入 README 第 69 行参数（`--batch_size 32 --label_rate 5 --learning_rate 0.01`）调用 `parse_option()`，在 `Cosmo/main_con.py:99` 抛出 `AttributeError: 'Namespace' object has no attribute 'trial'`。
  2. 不传任何参数（默认参数）调用 `parse_option()`，抛出完全相同的 `AttributeError`。
  3. 显式传入 `--trial 0`，argparse 直接退出（`SystemExit: 2`），stderr 输出 `argument for training: error: unrecognized arguments: --trial 0`。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`readme_after_tb_isolation.cmd1_cosmo_con`、`isolated_probes.R01_cosmo_main_con`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `确认` / `运行修复`）；补充了默认无参与显式 `--trial 0` 报 `unrecognized arguments` 的双侧反例，进一步排除“命令漏传参数”的可能。
- **建议处理**：`运行修复`（在 `Cosmo/main_con.py` 补全 `--trial` 参数，并与二阶段默认路径的 `trial_0` 约定协调）。

---

### R02

- **编号**：`R02`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：
  - `DataLoader` 未设 `drop_last=True`：`Cosmo/main_con.py:132-143`、`Cosmo/main_linear_iterative.py:129-134`、`CMC/main_con.py:134-145`、`CMC/main_linear.py:126-131`、`supervised-baselines/attnsense_main_ce.py:138-143`、`deepsense_main_ce.py:137-142`、`single_main_ce.py:148-153`
  - `nn.BatchNorm1d` 所在位置：`Cosmo/cosmo_model_guide.py:122,131,184,188,192,235,239`、`CMC/cmc_model.py:120,129,160,164,168,204,208`、`supervised-baselines/attnsense_model.py:109,113,117,160,164`、`deepsense_model.py:108,112`、`single_model.py:48,52,120,124`
  - Cosmo 迭代模式切换：`Cosmo/main_linear_iterative.py:177-182`（`int(epoch / opt.iterative_epochs) % 2`）
- **是否隔离及隔离内容**：是；绕过入口前置错误（`L01/R01/R03/R05/R06/R07/R08/R09`），直接加载真实 5% UTD 未标注数据并在原模型类上测试真实 `DataLoader` 与 `bsz=1` / `bsz=2` 前向；测 Cosmo 二阶段分类器第 4/5 轮时仅在内存中替换 `Attn.__init__` 签名以隔离 `R05`（不改层结构与 `BatchNorm1d`）。
- **实际观察或反例**：
  1. **真实 5% 未标注预训练（`N = 513`）**：真实加载 5% 未标注数据得 `n_samples = 513`。`DataLoader(batch_size=32, drop_last=False)` 产出 17 批，批大小序列为 `[32]*16 + [1]`；因 $513 = 2^9 + 1$，所有 2 的幂次批大小（`16/32/64/128/256`）余数均为 `1`；而 `CMC/main_con.py` 脚本默认 `batch_size=27` 产出 `[27]*19`（余数 `0`）。
  2. **Cosmo & CMC 一阶段 `MyUTDModelFeature`**：
     - `model.train()` + `bsz=1`：Cosmo 与 CMC 均在 `head_1` 的 `BatchNorm1d(1280)` 抛出 `ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 1280])`。
     - `model.train()` + `bsz=2`：均通过，输出 `(torch.Size([2, 128]), torch.Size([2, 128]))`。
     - `model.eval()` + `bsz=1`：通过，输出 `(torch.Size([1, 128]), torch.Size([1, 128]))`。
  3. **15% 监督（算术 `N = 81`，`81 % 16 == 1`）及 Cosmo 第 4 轮 vs 第 5 轮差异**（注：发布包缺 15% 目录，使用真实 UTD 样本张量测 `bsz=1`）：
     - Cosmo 第 1–4 轮（`int(4/5) % 2 == 0` → `model.train(), classifier.eval()`）：仅调用 `model.encoder`（`BatchNorm2d`/`BatchNorm3d` 空间维度 $> 1$）与评估态 `classifier`，`bsz=1` **通过**，输出 `(torch.Size([1, 27]), torch.Size([1]), torch.Size([1]))`。
     - Cosmo 第 5 轮（`int(5/5) % 2 == 1` → `model.eval(), classifier.train()`）：在 `Attn.weight` 的 `BatchNorm1d(1280)` 立即抛出 `ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 1280])`。
     - CMC 二阶段第 1 轮（`model.train(), classifier.train()`）及全部 4 个监督基线模型（`attnsense`、`deepsense`、`single_inertial`、`single_skeleton`）在 `bsz=1` 训练态均直接抛出相同 `ValueError`（`torch.Size([1, 1280])`）。
  4. **全档位余数核对**：`label_rate ∈ {10, 15, 20, 30, 40}` 预训练总量分别为 `486, 459, 432, 378, 324`（`bsz=32/64` 均不余 1）；`5%` 监督 `27 % 16 == 11` 不触发，仅 `15%` 监督 `81 % 16 == 1` 触发。
- **独立判定**：`限定成立`（严格依赖 `N % batch_size == 1` 且含 `BatchNorm1d` 的模块处于 `train()` 模式；如 CMC 默认 `bsz=27` 或 5% 监督 `bsz=16` 不触发）
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`isolated_probes.R02_batchnorm1d_tail1`）
- **与现有结论的分歧**：判定一致（`限定成立` / `运行修复`），但补充三点重要实测细节：① 特别强调该条件覆盖了 **README 第 69、75 行两条官方预训练命令（`bsz=32`）与 Cosmo 默认参数（`bsz=32`）**，在仅含 5% 数据的公开包上是官方路径首轮必崩；② 实测验证了 Cosmo 真实 `LinearClassifierAttn`（隔离 `R05`）第 4 轮通过与第 5 轮崩溃的精确分界；③ 补测证实 `attnsense`、`deepsense`、`single_inertial`、`single_skeleton` 四个监督基线在 `bsz=1` 训练态同样全数崩溃。
- **建议处理**：`运行修复`（修复时若采用 `drop_last=True` 或其它尾批策略，须显式记录样本覆盖变化，不可在丢弃样本的同时声称与原协议等价）。

---

### R03

- **编号**：`R03`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py:80-81`（定义 `--guide_flag` 写入 `opt.guide_flag`）、`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py:142`（`classifier = LinearClassifierAttn(num_classes=opt.num_class, guide = guide_flag)`）；对照 `upstream_README_7f6d849.md:70`
- **是否隔离及隔离内容**：原样入口实测**无任何隔离**（`readme_raw_commands.cmd2_cosmo_lin`）；另对 `--guide_flag 0` 与无参默认做局部 `set_model` 复测（仅跳过数据加载）。
- **实际观察或反例**：
  1. 原样执行 README 第 70 行命令：正常加载 5% 训练集 `(27, 120, 6)`、`(27, 40, 20, 3)` 与测试集 `(215, ...)`，随即在 `Cosmo/main_linear_iterative.py:142` 抛出 `NameError: name 'guide_flag' is not defined`（尚未执行至第 147 行 `torch.load`）。
  2. 分别以 `--guide_flag 1`、`--guide_flag 0` 及默认参数调用 `parse_option()` 均正确解析出 `opt.guide_flag`（`1`/`0`/`1`），但进入 `set_model(opt)` 均在 L142 因裸变量 `guide_flag` 报 `NameError`。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`readme_raw_commands.cmd2_cosmo_lin`、`isolated_probes.R03_cosmo_guide_flag`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `确认` / `运行修复`），且在作者声明环境中以零隔离原样重现了 README 第 70 行的首错。
- **建议处理**：`运行修复`（将 L142 `guide = guide_flag` 改为 `guide = opt.guide_flag`，并同步修复 `R05`）。

---

### R04

- **编号**：`R04`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py:350-351`（`np.savetxt("./record/confusion_result_labelrate_{:,}_epoch{}_{}.txt"...)`、`np.savetxt("./record/confusion_record_acc_labelrate_{:,}_epoch_{}_{}.txt"...)`）；全文件未导入 `os` 且无任何创建 `./record` 的调用；仓库 `Cosmo/sample-code-UTD/Cosmo/` 下仅含 6 个 `.py` 文件，无 `record/` 子目录。
- **是否隔离及隔离内容**：是；在临时空白目录 `tempfile.TemporaryDirectory()` 中分别测试无 `./record` 与已预建 `./record` 时执行原保存语句，避免向 `Cosmo/` 写文件。
- **实际观察或反例**：
  1. 静态核实 `repo_cosmo_has_record_dir == False`（干净仓库签出无 `./record` 目录）。
  2. 空白目录直接执行 `np.savetxt("./record/confusion_result_labelrate_5_epoch5_0.txt", arr)`：抛出 `FileNotFoundError: [Errno 2] No such file or directory: './record/confusion_result_labelrate_5_epoch5_0.txt'`（原脚本中该语句位于 `trial_id=0` 跑完 500 轮训练之后，而非启动时）。
  3. 预先 `os.makedirs("./record")` 后再执行同一 `np.savetxt` 语句：返回 `None`，写入成功（`ok=True`）。
- **独立判定**：`限定成立`（仅在当前工作目录缺少 `./record` 时触发；虽为干净仓库的默认状态，但用户预建目录时不触发）
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`isolated_probes.R04_record_dir`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `限定成立` / `运行修复`）。
- **建议处理**：`运行修复`（保存前显式 `os.makedirs("./record", exist_ok=True)` 或统一输出目录管理）。

---

### R05

- **编号**：`R05`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/cosmo_model_guide.py:173-175`（`class Attn(nn.Module): def __init__(self): super().__init__(self, guide)`）、`L197`（`self.guide_flag = guide`）、`L224-227`（`LinearClassifierAttn.__init__(self, num_classes, guide)` 调用 `self.attn = Attn(guide)`）
- **是否隔离及隔离内容**：是；直接导入 `Cosmo/cosmo_model_guide.py` 分三层独立构造 `LinearClassifierAttn` 与 `Attn`（第三层仅在内存临时注入模块全局 `guide=1` 后立即删除，用以显露 `super().__init__(self, guide)` 的独立签名错）。
- **实际观察或反例**：
  1. 经由 `LinearClassifierAttn(27, 1)` 或 `LinearClassifierAttn(27, 0)`：在 `L227` 调用 `Attn(guide)` 时抛出 `TypeError: __init__() takes 1 positional argument but 2 were given`。
  2. 直接无参调用 `Attn()`：在 `L175` `super().__init__(self, guide)` 抛出 `NameError: name 'guide' is not defined`（且即使通过 L175，L197 `self.guide_flag = guide` 仍缺形参）。
  3. 在内存注入模块全局 `guide = 1` 后调用 `Attn()`：在 `L175` `super().__init__(self, guide)` 抛出 `TypeError: __init__() takes 1 positional argument but 3 were given`（向 `nn.Module.__init__(self)` 多传了 `self` 与 `guide` 两个实参）。
  - 注：在原样运行 `main_linear_iterative.py` 时，该缺陷被前置的 `R03` 遮挡；上述三层错误须分别归因，不可写成一次运行中的同时首错。
- **独立判定**：`确认`（`Attn` 与 `LinearClassifierAttn` 在任何传参方式下均无法成功实例化）
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`isolated_probes.R05_attn_layers`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `确认` / `运行修复`）。
- **建议处理**：`运行修复`（改为 `def __init__(self, guide): super().__init__()` 并保留 `self.guide_flag = guide`）。

---

### R06

- **编号**：`R06`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：`Cosmo/sample-code-UTD/CMC/main_con.py:14`（`from util import TwoCropTransform, AverageMeter`）；`Cosmo/sample-code-UTD/CMC/util.py:1-86`（无 `TwoCropTransform` 定义）；对照 `upstream_README_7f6d849.md:75`
- **是否隔离及隔离内容**：是；仅在内存中占位 `tensorboard_logger` 以绕过第 10 行的 `L01`，随后直接导入本地 `CMC/main_con.py`。
- **实际观察或反例**：
  1. 原样运行 README 第 75 行先撞 `L01`（`CMC/main_con.py:10`）；仅隔离 `tensorboard_logger` 后，在 `CMC/main_con.py:14` 立即抛出 `ImportError: cannot import name 'TwoCropTransform' from 'util' (D:\Desktop\Cosmo修复\Cosmo\sample-code-UTD\CMC\util.py)`。
  2. 检查实际导入的 `CMC/util.py` 导出符号表，仅包含 `['AverageMeter', 'accuracy', 'adjust_learning_rate', 'math', 'np', 'optim', 'print_function', 'save_model', 'set_optimizer', 'torch', 'warmup_learning_rate']`，确无 `TwoCropTransform`。
  3. 扫描 `CMC/main_con.py` 全文，`TwoCropTransform` 仅在 L14 出现 1 次，全文件 0 处引用（系复制上游 `SupContrast` 的遗留无效导入）。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`readme_after_tb_isolation.cmd3_cmc_con`、`isolated_probes.R06_*`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `确认` / `运行修复`）；补充了 `TwoCropTransform` 全文件 0 处引用的核验。
- **建议处理**：`运行修复`（移除 `CMC/main_con.py:14` 中未使用的 `TwoCropTransform` 导入）。

---

### R07

- **编号**：`R07`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：`Cosmo/sample-code-UTD/CMC/main_con.py:18`（`from cmc_design import FeatureConstructor, CMCLoss`）、`Cosmo/sample-code-UTD/CMC/main_con.py:152`（`criterion = ConFusionLoss(temperature=opt.temp)`）
- **是否隔离及隔离内容**：是；内存占位 `tensorboard_logger`（绕过 `L01`）与 `util.TwoCropTransform`（绕过 `R06`），并拦截 `os.makedirs`，随后以 README 参数调用 `parse_option()` 与 `set_model(opt)`。
- **实际观察或反例**：`set_model(opt)` 执行至 `Cosmo/sample-code-UTD/CMC/main_con.py:152` 时，最后源码帧直接抛出 `NameError: name 'ConFusionLoss' is not defined`（L18 导入的名称为 `CMCLoss`，作用域内不存在 `ConFusionLoss`）。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`isolated_probes.R07_cmc_set_model`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `确认` / `运行修复`）。
- **建议处理**：`运行修复`（将 L152 `ConFusionLoss` 修正为已导入的 `CMCLoss`，并同步修复 `R08`）。

---

### R08

- **编号**：`R08`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：`Cosmo/sample-code-UTD/CMC/cmc_design.py:21-25`（`class CMCLoss(nn.Module): ... super(ConFusionLoss, self).__init__()`）
- **是否隔离及隔离内容**：是；绕过入口文件，直接导入 `CMC/cmc_design.py` 并实例化 `cmc_design.CMCLoss()`。
- **实际观察或反例**：调用 `cmc_design.CMCLoss()` 在 `Cosmo/sample-code-UTD/CMC/cmc_design.py:25` 立即抛出 `NameError: name 'ConFusionLoss' is not defined`。报错模块为 `cmc_design`、作用域为 `CMCLoss.__init__`，与 `R07`（`CMC/main_con.py:152` `set_model`）互相独立；仅修 `R07` 而不修 `R08` 仍会立即失败。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`isolated_probes.R08_cmc_loss_init`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `确认` / `运行修复`）。
- **建议处理**：`运行修复`（将 L25 改为 `super(CMCLoss, self).__init__()` 或 `super().__init__()`）。

---

### R09

- **编号**：`R09`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：
  - `Cosmo/sample-code-UTD/supervised-baselines/attnsense_main_ce.py:77`（`--trial`, `type=str, default='3'`）、`L288`（`result_record = np.zeros((opt.trial, 3))`）、`L290`（`for trial_id in range(opt.trial):`）
  - `Cosmo/sample-code-UTD/supervised-baselines/deepsense_main_ce.py:76`（`--trial`, `type=str, default='3'`）、`L289`（`result_record = np.zeros((opt.trial, 3))`）、`L291`（`for trial_id in range(opt.trial):`）
  - 对照正常脚本：`Cosmo/sample-code-UTD/supervised-baselines/single_main_ce.py:79`（`type=int, default='3'` → 解析为 `int(3)`）；对照 `upstream_README_7f6d849.md:82-85`
- **是否隔离及隔离内容**：是；内存占位 `tensorboard_logger`（`StopAtLogger`）以绕过顶层 `L01`，拦截 `os.makedirs`，执行 `main()`。
- **实际观察或反例**：
  1. `attnsense_main_ce.py` 使用 README 第 82 行参数（默认 `--trial`）时 `opt.trial == '3'`（`str`），在 `L288` 抛出 `TypeError: 'str' object cannot be interpreted as an integer`；显式传入 `--trial 5` 时 `opt.trial == '5'`（仍为 `str`），在 `L288` 抛出完全相同的 `TypeError`。
  2. `deepsense_main_ce.py` 使用 README 第 83 行参数或显式 `--trial 5` 时 `opt.trial` 均为 `str`（`'3'` / `'5'`），在 `L289` 抛出完全相同的 `TypeError`。
  3. 同期对照 `single_main_ce.py`（`inertial` 与 `skeleton`，README 第 84–85 行）：`opt.trial == 3`（`int`），顺利通过 `L297` `np.zeros`、`L299` `range`、`set_loader`、`set_model` 与 `set_optimizer`，直达 `L311` `tb_logger.Logger` 安全停止点，不受 `R09` 影响。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`readme_after_tb_isolation.cmd5_attnsense..cmd8_single_skel`、`isolated_probes.R09_trial_type`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `确认` / `运行修复`）。
- **建议处理**：`运行修复`（将 `attnsense_main_ce.py:77` 与 `deepsense_main_ce.py:76` 的 `--trial` 参数改为 `type=int, default=3`）。

---

### R10

- **编号**：`R10`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：
  - `Cosmo/sample-code-UTD/CMC/main_con.py:36,91,99-101,124,253`（默认 `batch_size=27`，README 传 `32`，保存至 `./save/CMC/{dataset}_models/{model_name}/last.pth`）
  - `Cosmo/sample-code-UTD/CMC/main_linear.py:75,142-143`（`ckpt_path = opt.ckpt + str(opt.label_rate) + '_lr_0.01_decay_0.9_bsz_27_temp_0.07_trial_0_epoch_300/last.pth'`）
  - `Cosmo/sample-code-UTD/Cosmo/main_con.py:36,89,97-99,122,251`（默认 `batch_size=32`）
  - `Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py:76,146-147`（`ckpt_path = opt.ckpt + str(opt.label_rate) + '_lr_0.01_decay_0.9_bsz_32_temp_0.07_trial_0_epoch_300/last.pth'`）
  - 对照 `upstream_README_7f6d849.md:69-70,75-76`
- **是否隔离及隔离内容**：① 原样运行 README 第 76 行 `CMC/main_linear.py` **无隔离**，保留缺产物首错；② 路径比对中对 `CMC/main_con.py` 内存占位 `tensorboard_logger` 与 `TwoCropTransform` 并拦截 `os.makedirs`；对 `Cosmo/main_con.py` 因 `R01` 缺 `opt.trial`，按 L97–99 源码模板假设 `trial=0` 与 `Cosmo/main_linear_iterative.py` 实测 `parse_option()` 比对。
- **实际观察或反例**：
  1. 原样执行 README 第 76 行 `CMC/main_linear.py` 在 L143 报 `FileNotFoundError`，目标路径固定含 `bsz_27`。
  2. 两阶段路径全场景实测比对如下：

| 框架 | 场景 | 一阶段实际写入路径 | 二阶段实际读取路径 | 是否匹配 |
|---|---|---|---|---|
| **CMC** | README 快速上手（`bsz=32`） | `.../CMC_..._label_5_lr_0.01_decay_0.9_bsz_32_temp_0.07_trial_0_epoch_300/last.pth` | `.../CMC_..._label_5_lr_0.01_decay_0.9_bsz_27_temp_0.07_trial_0_epoch_300/last.pth` | **不匹配** |
| **CMC** | 两脚本纯默认参数（`bsz=27`） | `..._bsz_27_..._epoch_300/last.pth` | `..._bsz_27_..._epoch_300/last.pth` | 匹配 |
| **CMC** | 论文批大小（`bsz=64`） | `..._bsz_64_..._epoch_300/last.pth` | `..._bsz_27_..._epoch_300/last.pth` | **不匹配** |
| **CMC** | 一阶段加 `--cosine` / `--epochs 100` | `..._epoch_300_cosine/last.pth` 或 `..._epoch_100/last.pth` | `..._epoch_300/last.pth` | **不匹配** |
| **CMC** | 二阶段传 `--ckpt ./custom/last.pth` | `./custom/last.pth` | `./custom/last.pth5_lr_0.01_decay_0.9_bsz_27_temp_0.07_trial_0_epoch_300/last.pth` | **不匹配（路径破坏）** |
| **Cosmo** | README 快速上手（假设 `R01` 补 `trial=0`） | `..._bsz_32_..._epoch_300/last.pth` | `..._bsz_32_..._epoch_300/last.pth` | 字符串匹配（但 `bsz=32` 撞 `R02`） |
| **Cosmo** | 为避 `R02` 改 `bsz=27` 或论文 `bsz=64` | `..._bsz_27_...` / `..._bsz_64_...` | `..._bsz_32_...` | **不匹配** |
| **Cosmo** | 一阶段加 `--cosine` / `--epochs 100` | `..._bsz_32_..._epoch_300_cosine/last.pth` / `..._bsz_32_..._epoch_100/last.pth` | `..._bsz_32_..._epoch_300/last.pth` | **不匹配** |
| **Cosmo** | 二阶段传 `--ckpt ./custom/last.pth` | `./custom/last.pth` | `./custom/last.pth5_lr_0.01_decay_0.9_bsz_32_temp_0.07_trial_0_epoch_300/last.pth` | **不匹配（路径破坏）** |

- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`readme_raw_commands.cmd4_cmc_lin`、`isolated_probes.R10_ckpt_paths`）
- **与现有结论的分歧**：**存在判定级别分歧**（`六轮证据矩阵.csv` 判为 `限定成立`，我方独立判为 `确认`；建议处理一致，均为 `运行修复`）。
  - **分歧依据**：事实层完全一致——矩阵因 Cosmo 官方 `bsz=32`（及 CMC 脚本默认 `bsz=27`）在字符串上恰好对齐而判 `限定成立`；但从命题本身（“第二阶段硬拼检查点名且 CMC 官方命令产生 `bsz_32` 却读取 `bsz_27`”）与 CLI 契约看：① **README 官方 CMC 两阶段流程必然断链**；② 两套二阶段脚本对 `--ckpt`（help 为 `path to pre-trained model`）均无条件拼接硬编码后缀，导致传入任何真实 `.pth` 路径必然被破坏为 `./custom/last.pth5_lr_0.01_...`；③ Cosmo 唯一匹配的 `bsz=32` 又与 `R02` 冲突，改 `bsz=27`/`64` 立刻失配。因此该缺陷在官方入口与 CLI 契约上均无条件成立，评为 `确认` 更准确。
- **建议处理**：`运行修复`（让 `--ckpt` 直接接受完整 `.pth` 路径，取消硬编码后缀拼接，并与 `候选乙` 联动校验检查点身份）。

---

### C01

- **编号**：`C01`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / **PyTorch `1.8.1+cpu`** / Windows 10）
- **原始位置**：
  - 保存端（含 `argparse.Namespace` 对象 `'opt': opt`）：`Cosmo/sample-code-UTD/Cosmo/util.py:77-85`、`CMC/util.py:77-85`、`supervised-baselines/util.py:78-86`
  - 读取端：`Cosmo/sample-code-UTD/Cosmo/main_linear_iterative.py:147`、`CMC/main_linear.py:143`（均为 `ckpt = torch.load(ckpt_path, map_location='cpu')`）
- **是否隔离及隔离内容**：是；使用 `Cosmo/util.py:save_model` 与真实 `MyUTDModelFeature`、真实 `SGD` 优化器及 `argparse.Namespace` 在内存 `io.BytesIO` 中构建检查点（不读取外部文件、不落盘），随后按原调用 `torch.load(buf, map_location='cpu')` 实测。
- **实际观察或反例（重要原环境新证据）**：
  1. **PyTorch `1.8.1+cpu` API 签名核对**：`inspect.signature(torch.load)` 为 `(f, map_location=None, pickle_module=<module 'pickle' ...>, **pickle_load_args)`——**PyTorch 1.8.1 根本不存在 `weights_only` 参数**。
  2. **原环境实测通过**：使用 `save_model` 保存含 `argparse.Namespace` 的完整检查点后，原代码 `torch.load(buf, map_location='cpu')` **直接成功**（`ok=True`），完整读出 `keys=['epoch', 'model', 'opt', 'optimizer']`、`type(ckpt['opt']).__name__ == 'Namespace'`、`opt.method == 'Cosmo'`、`epoch == 300`，且 `m2.load_state_dict(ckpt['model'])` 返回 `<All keys matched successfully>`；纯 `state_dict` 包亦正常通过。
  3. **跨版本修复陷阱实测**：在 PyTorch `1.8.1+cpu` 中若直接传 `torch.load(buf, map_location='cpu', weights_only=False)`，会抛出 `TypeError: 'weights_only' is an invalid keyword argument for Unpickler()`（因未知关键字参数透传给了 `pickle.Unpickler`）！
  4. **现代版本对照（未在本机复跑）**：自 PyTorch 2.6 起 `torch.load` 默认 `weights_only=True`，拒绝反序列化 `argparse.Namespace`（前人在 PyTorch `2.10.0` 上实测拒绝完整包而允许纯 `state_dict` 包）。本机未安装 PyTorch 2.6+/2.10，现代版本失败沿用上游 API 规范与前人记录。
- **独立判定**：`限定成立`（**在作者声明环境 PyTorch `1.8.1` 中不成立/实测通过**；仅在 PyTorch `>= 2.6` 读取含 `argparse.Namespace` 的完整检查点时触发）
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`env.torch_load_signature`、`isolated_probes.C01_torch_load_py397_pt181`）
- **与现有结论的分歧**：判定与建议处理均无分歧（同为 `限定成立` / `运行修复`），但**补齐了 `六轮证据矩阵.csv` 明确留白的作者声明原环境实测关键证据**：
  - 证实了矩阵所警惕的“不可回推 1.8.1”——在精确原环境 PyTorch `1.8.1` 下原代码**确实可以通过**，不属于原环境缺陷，而是典型的 **PyTorch `>= 2.6` 向前兼容问题**；
  - 新发现 PyTorch `1.8.1` 传入 `weights_only=False` 会报 `TypeError`，证明后续若要同时兼容 1.8.1 与 2.6+，**不能简单硬加 `weights_only=False`**，而应将保存端 `'opt'` 改为纯字典 `vars(opt)`（可被 2.6+ 默认 `weights_only=True` 安全加载且完全兼容 1.8.1），必要时再按签名探测兼容旧包。
- **建议处理**：`运行修复`（保存端将 `opt` 转为 `vars(opt)` 纯基础类型字典，兼顾安全加载与 PyTorch 1.8.1 / 2.6+ 双向兼容；严禁读取来历不明检查点）。

---

### C02

- **编号**：`C02`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10；**本机无 CUDA GPU，设备分支为 CPU 模拟**）
- **原始位置**：
  - 一阶段条件包装：`Cosmo/main_con.py:156-158`、`CMC/main_con.py:158-160`（`device_count() > 1` 时 `model.encoder = torch.nn.DataParallel(model.encoder)`）
  - 二阶段条件去前缀：`Cosmo/main_linear_iterative.py:150-164`、`CMC/main_linear.py:146-160`（仅当 `torch.cuda.is_available()` 且 `device_count() <= 1` 时执行 `k.replace("module.", "")`；无 GPU 时完全跳过 `if torch.cuda.is_available():` 块）
- **是否隔离及隔离内容**：是；本机 `cuda_available == False`，在 CPU 上用等价 `.module` 包装模拟多 GPU 的 `encoder.module.*` 键名与目标端 `DataParallel` 包装，并在 Cosmo 与 CMC 两套 `MyUTDModelFeature` 上完整测试 2×3 迁移矩阵。
- **实际观察或反例**：Cosmo 与 CMC 两套 74 项 `state_dict` 表现完全一致：
  - `plain`（CPU/单卡保存）→ `CPU`：**通过**（`<All keys matched successfully>`）
  - `plain`（CPU/单卡保存）→ `single_gpu`：**通过**（`replace("module.", "")` 为空操作）
  - `plain`（CPU/单卡保存）→ `multi_gpu`：**失败**（`RuntimeError`：`Missing key(s)=48` 个 `encoder.module.*`，`Unexpected key(s)=56` 个 `encoder.*`；注：多出的 8 个为 BN 的 `num_batches_tracked` buffer）
  - `dp_encoder`（多卡保存）→ `CPU`：**失败**（`RuntimeError`：跳过 `cuda` 块未去前缀，`Missing key(s)=48` 个 `encoder.*`，`Unexpected key(s)=56` 个 `encoder.module.*`）
  - `dp_encoder`（多卡保存）→ `single_gpu`：**通过**
  - `dp_encoder`（多卡保存）→ `multi_gpu`：**通过**
- **独立判定**：`限定成立`（仅在 `单卡/CPU → 多卡` 与 `多卡 → CPU` 两种跨设备拓扑迁移时触发；同拓扑及 `多卡 → 单卡` 均通过；**注：多卡/单卡路径为 CPU 模拟，未在实机多 GPU 复验**）
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`isolated_probes.C02_dataparallel_matrix`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `限定成立` / `运行修复`），并已在作者声明版本 PyTorch `1.8.1` 上独立核对 Cosmo 与 CMC 两套完整 2×3 矩阵与缺/多键精确计数（48 缺 / 56 多）。
- **建议处理**：`运行修复`（保存前统一剥离 `DataParallel` 保存裸 `state_dict`，或加载前先统一去 `module.` 并加载到裸 `model`，再按需包 `DataParallel`）。

---

### C03

- **编号**：`C03`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：
  - `accuracy` 实现：`Cosmo/util.py:27-41`（L33 `output.topk(maxk, 1, True, True)`）、`CMC/util.py:27-41`（L33）、`supervised-baselines/util.py:28-42`（L34）
  - 硬编码 `topk=(1, 5)` 调用点（且全部用 `_` 丢弃了 Top-5）：`Cosmo/main_linear_iterative.py:207,273`、`CMC/main_linear.py:199,265`、`supervised-baselines/attnsense_main_ce.py:191,259`、`deepsense_main_ce.py:190,258`、`single_main_ce.py:201,268`
- **是否隔离及隔离内容**：是；分别导入三套 `util.py`，直接以 `num_classes ∈ {3, 4, 5, 27}` 的真实形状随机 logits 张量调用 `accuracy(logits, tgt, topk=(1, 5))`。
- **实际观察或反例**：三套 `util.py` 结果完全一致：
  - `num_classes = 3`：`RuntimeError: selected index k out of range`
  - `num_classes = 4`：`RuntimeError: selected index k out of range`
  - `num_classes = 5`：通过，返回 `[25.0, 100.0]`
  - `num_classes = 27`（UTD-MHAD 默认）：通过，返回 `[0.0, 50.0]`
- **独立判定**：`限定成立`（仅当 `--num_class < 5` 时触发；不影响默认 27 类 UTD-MHAD 与 12 类 USC-HAR 主任务）
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`isolated_probes.C03_topk5_small_classes`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `限定成立` / `运行修复`）；补齐了临界点 `num_classes=4`（失败）与 `5`（通过）的精确分界。
- **建议处理**：`运行修复`（在 `accuracy` 内钳制 `maxk = min(max(topk), output.size(1))` 或仅请求实际使用的 `topk=(1,)`）。

---

### C04

- **编号**：`C04`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：`Cosmo/sample-code-UTD/Cosmo/cosmo_design.py:8-19`（L10 `fusion_weight = np.arange(1, num_positive + 1) / 10`）、`L84-90`（`mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)`）；CLI 入口 `Cosmo/main_con.py:71-72`（`--num_positive`, `default=9`）
- **是否隔离及隔离内容**：是；直接导入 `Cosmo/cosmo_design.py`，固定随机种子生成归一化双模态特征 `f1, f2`（形状 `[4, 128]`），依次测试 `num_positive ∈ {0, 1, 2, 5, 9, 10, 11}`。
- **实际观察或反例**：
  - `k = 0`：`RuntimeError: stack expects a non-empty TensorList`
  - `k = 1`：权重 `[0.1]`，骨架权重 `[0.9]`，形状 `[4, 1, 128]`；去自对比后正样本掩码全 0（`mask.sum(1) == 0`），`loss = nan`（`0/0`）
  - `k = 2`：权重 `[0.1, 0.2]`（严重偏斜骨架 `[0.9, 0.8]`），`loss = 5.9605e-06`
  - `k = 5`：权重 `[0.1, 0.2, 0.3, 0.4, 0.5]`（非对称），`loss = 1.711150`
  - `k = 9`（默认）：权重 `[0.1..0.9]`，骨架权重 `[0.9..0.1]`（对称凸组合），`loss = 4.144358`
  - `k = 10`：权重 `[0.1..1.0]`，骨架权重含 `0.0`（单侧退化为纯 IMU），`loss = 4.661407`
  - `k = 11`：权重 `[0.1..1.1]`，第 11 视图骨架权重为 **`-0.1`**（越出 `[0, 1]` 凸组合出现负权），`loss = 5.103775`
- **独立判定**：`限定成立`（默认 `num_positive=9` 未触发异常；非 9 取值分别导致崩溃、NaN、权重偏斜、退化为 0 或出现负权重）
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`isolated_probes.C04_cosmo_num_positive`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `限定成立` / `运行修复`）；补充了 `k=0` 崩溃、`k=2/5` 非对称与 `k=10` 单侧退化的完整谱系。
- **建议处理**：`运行修复`（校验 `num_positive >= 2` 并将硬编码 `/ 10` 修正为 `/ (num_positive + 1)`；注意此属参数边界修复，不与方法重建项 `D02` 混淆）。

---

### C05

- **编号**：`C05`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：`Cosmo/sample-code-UTD/CMC/cmc_design.py:8-17`（`def FeatureConstructor(f1, f2, num_positive):` 函数体完全未引用 `num_positive`，固定堆叠 `[f1, f2]`）；CLI 与打印：`CMC/main_con.py:71-72`（`--num_positive`, `default=2`）、`L188`、`L255`（`print("num_positive:", opt.num_positive)`）
- **是否隔离及隔离内容**：是；直接导入 `CMC/cmc_design.py`，固定张量 `f1, f2`（形状 `[4, 128]`）调用 `FeatureConstructor(f1, f2, k)`，测试 `k ∈ {0, 1, 2, 5, 9}` 并与 `k=2` 逐比特比对。
- **实际观察或反例**：对于全部 `k ∈ {0, 1, 2, 5, 9}`，`FeatureConstructor(f1, f2, k)` 输出形状恒为 `[4, 2, 128]`，且 `torch.equal(..., ref_k2)` 全部为 `True`（逐比特完全一致）；但 `CMC/main_con.py:255` 仍会按用户传入值打印 `num_positive: <k>`，造成该参数生效的假象。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`isolated_probes.C05_cmc_num_positive`）
- **与现有结论的分歧**：**存在判定级别分歧**（`六轮证据矩阵.csv` 判为 `限定成立`，我方独立判为 `确认`；建议处理一致，均为 `运行修复`）。
  - **分歧依据**：矩阵认为“固定两视图本身可能合理”而定为 `限定成立`；但该条待核验事实是“`num_positive` 配置对视图数无效”。源码中 `num_positive` 形参在函数体内**零次被读取**，即便默认传 `2` 也不是参数起效，只是硬编码两视图与默认值巧合一致；“二模态 CMC 固定两视图合理”决定的是**修复方式**（拒绝非 2 值或移除该 CLI 选项，而非改造为 Cosmo 融合），并不改变该参数完全失效这一无条件事实，故判 `确认`。
- **建议处理**：`运行修复`（移除 `--num_positive` 或显式拒绝 `num_positive != 2`，保持 CMC 标准二视图语义不变）。

---

### C06

- **编号**：`C06`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：
  - `Cosmo/sample-code-UTD/Cosmo/data_pre.py:78-155`（仅覆盖 `label_rate ∈ {5,10,15,20,30,40}`，无 `else`）、`L162-164`（`flag==1`）、`L193-194`（`flag==3`）
  - `Cosmo/sample-code-UTD/CMC/data_pre.py:77-154,161-163,192-193`
  - `Cosmo/sample-code-UTD/supervised-baselines/data_pre.py:77-154,161-163,192-193`
  - 7 个入口脚本的 `--label_rate` 均无 `choices` 约束；磁盘目录 `Cosmo/sample-code-UTD/UTD-data/split-6-2/train/` 仅含 `label-27-5-percent`
- **是否隔离及隔离内容**：是；分别导入三套 `data_pre.py`，直接调用 `load_class_data_single("inertial", 0, flag, rate)` 测试有目录档位（`5`）、有代码名单但缺目录档位（`10, 15`）以及无代码分支档位（`25`），覆盖 `flag ∈ {1, 2, 3}`。
- **实际观察或反例**：三套 `data_pre.py` 行为完全一致：
  1. `flag=1, label_rate=5`：通过，返回 `(120, 6)`。
  2. `flag=1, label_rate=10` / `15` 与 `flag=3, label_rate=10`：命中代码名单分支，但因磁盘缺失对应目录，分别抛出 `FileNotFoundError`（如 `'../UTD-data/split-6-2/train/label-54-10-percent/label/inertial/a1_s6_t3_inertial.npy'`、`'../UTD-data/split-6-2/train/label-81-15-percent/label/inertial/a1_s6_t4_inertial.npy'`、`'../UTD-data/split-6-2/train/label-54-10-percent/unlabel/inertial/a1_s1_t1_inertial.npy'`）。
  3. `flag=1, label_rate=25` 与 `flag=3, label_rate=25`：跳过所有 `if/elif`，直接抛出 `UnboundLocalError: local variable 'label_file_name' referenced before assignment`（`Cosmo/data_pre.py:162` 等）。
  4. `flag=2`（测试集），`label_rate=25`：通过，返回 `(960, 6)`（因测试分支不读取 `train_folder` 或 `label_file_name`）。
- **独立判定**：`限定成立`（`label_rate=5` 正常工作；`{10,15,20,30,40}` 缺磁盘目录报 `FileNotFoundError`；其余未定义档位在训练/未标注分支报 `UnboundLocalError`）
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`isolated_probes.C06_label_rate_handling`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `限定成立` / `运行修复`）；补充证实了 `train_test_flag=3`（未标注分支）同样触发 `UnboundLocalError`，而 `train_test_flag=2`（测试分支）不校验 `label_rate`。
- **建议处理**：`运行修复`（在 CLI 与 `data_pre.py` 显式校验合法 `label_rate` 与目标目录存在性，抛出清晰的 `ValueError` / `FileNotFoundError`）。

---

### T10

- **编号**：`T10`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：
  - 函数定义：`Cosmo/util.py:59-66`、`CMC/util.py:59-66`、`supervised-baselines/util.py:60-67`
  - 全部 7 个入口脚本均导入 `warmup_learning_rate` 且解析 `--warm`（并拼接 `_warm` 到 `model_name`，且其中 5 个脚本在 `batch_size > 256` 时自动置 `opt.warm = True`）：`Cosmo/main_con.py:15,83,105-116`、`Cosmo/main_linear_iterative.py:14,72,99-109`、`CMC/main_con.py:15,83,107-118`、`CMC/main_linear.py:14,70,94-104`、`attnsense_main_ce.py:15,75,100-110`、`deepsense_main_ce.py:14,74,99-109`、`single_main_ce.py:14,77,102-112`
- **是否隔离及隔离内容**：是；对全部 7 个入口脚本执行 AST 静态调用扫描，并在 `Cosmo/util.py` 上以 `learning_rate=0.1`、`warmup_from=0.01`、`warm_epochs=10` 对比“当前实际调用链（仅调用 `adjust_learning_rate`）”与“若调用 `warmup_learning_rate`”第 1–12 轮学习率曲线。
- **实际观察或反例**：
  1. AST 扫描确认全部 7 个入口脚本 `import_lines` 均非空（L14/L15），但 **`call_lines` 全部为 `[]`（0 处调用）**。
  2. `lr=0.1` 动态对照（第 1–12 轮）：
     - 无 `--warm` 实际学习率：`[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]`
     - 启用 `--warm` 实际学习率（按原训练循环只调 `adjust_learning_rate`）：`[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]`（**与无 `--warm` 完全一致**）
     - 若按 `util.py` 调用 `warmup_learning_rate` 的预期曲线：`[0.01, 0.019, 0.028, 0.037, 0.046, 0.055, 0.064, 0.073, 0.082, 0.091, 0.1, 0.1]`
  3. 与此同时，`--warm`（或 `batch_size > 256`）仍会向 `opt.model_name` 附加 `_warm` 后缀，误导产物命名。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`isolated_probes.T10_warmup`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `确认` / `运行修复`）；补充了 `lr=0.1`（`warmup_from != lr`）的逐轮学习率数值对照，更直观地显示“有配置无执行”。
- **建议处理**：`运行修复`（在没有目标实验需求前显式拒绝 `--warm` 或移除该死开关，避免误标 `_warm` 路径名，不自行引入未声明的预热训练改动）。

---

### T11

- **编号**：`T11`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：
  - 7 个入口的 `--dataset` 声明：`Cosmo/main_con.py:57`、`Cosmo/main_linear_iterative.py:57`、`deepsense_main_ce.py:58`、`single_main_ce.py:59`（均含 `choices=['USC-HAR', 'UTD-MHAD', 'ours']`）；`CMC/main_con.py:57`、`CMC/main_linear.py:57`、`attnsense_main_ce.py:59`（均含 `choices=['USC-HAR', 'UTD-MHAD']`）
  - 硬编码读取 UTD 路径：`Cosmo/data_pre.py:164,179,194`、`CMC/data_pre.py:163,178,193`、`supervised-baselines/data_pre.py:163,178,193`
- **是否隔离及隔离内容**：是；静态核查全部 7 个入口的 `set_loader` 函数体是否引用 `opt.dataset`；动态拦截 `np.load` 并隔离 `tensorboard_logger`/`os.makedirs`，运行 `single_main_ce.py --dataset USC-HAR --modality inertial --num_workers 0` 的 `parse_option()` 与 `set_loader(opt)`。
- **实际观察或反例**：
  1. 静态核查：7/7 入口接受 `'USC-HAR'`，4/7 额外接受 `'ours'`，而 **7/7 入口的 `set_loader` 对 `opt.dataset` 的引用次数均为 0**。
  2. 动态拦截实测：传入 `--dataset USC-HAR` 后，`opt.dataset == 'USC-HAR'`，`opt.model_name == 'single_USC-HAR_MyUTDmodel_lr_0.001_decay_0.0001_bsz_16_trial_3'`，`opt.save_folder` 指向 `./save/inertial/USC-HAR_models/...`；但 `set_loader(opt)` 实际触发的 **484 次 `np.load` 调用 100% 指向 `../UTD-data/split-6-2/...`**（前 3 次依次为 `a1_s6_t3_inertial.npy`、`a1_s6_t3_skeleton.npy`、`a2_s5_t4_inertial.npy`）。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`isolated_probes.T11_dataset_flag`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `确认` / `运行修复`）。
- **建议处理**：`运行修复`（在 UTD 样例代码中将 `--dataset` 限制为 `['UTD-MHAD']` 或对未实现数据集显式抛出 `ValueError`）。

---

### T12

- **编号**：`T12`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：`Cosmo/sample-code-UTD/CMC/main_con.py:18`（固定导入 `cmc_design` 的 `FeatureConstructor, CMCLoss`）、`L69-70`（`--method`, `default='CMC', choices=['ConFusion', 'CMC']`）、`L99-101`（`opt.model_name` 格式化）、`L152`（`set_model` 无分支）、`L188`（`train` 无分支）
- **是否隔离及隔离内容**：是；静态扫描 `CMC/main_con.py` 全部含 `method` 的代码行，并内存占位 `tensorboard_logger` 与 `TwoCropTransform` 后传入 `--method ConFusion` 调用 `parse_option()`。
- **实际观察或反例**：
  1. `CMC/main_con.py` 全文仅 L69–70（参数定义）与 L100（拼接 `opt.model_name`）出现 `method`，`set_model` 与 `train` 均未根据 `opt.method` 切换特征构造器或损失函数。
  2. 传入 `--method ConFusion` 后，`opt.model_name` 变为 `ConFusion_UTD-MHAD_MyUTDmodel_label_5_lr_0.01_decay_0.9_bsz_27_temp_0.07_trial_0_epoch_300`，保存目录变为 `./save/CMC/UTD-MHAD_models/ConFusion_...`，仅产生误导性命名而未切换方法（且实际运行受 `R06`–`R08` 遮挡）。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`isolated_probes.T12_cmc_method`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `确认` / `运行修复`）；补做了隔离前置导入后传入 `--method ConFusion` 的动态 `parse_option()` 输出核实。
- **建议处理**：`运行修复`（将 `CMC/main_con.py:70` 限制为 `choices=['CMC']` 或显式拒绝 `'ConFusion'`）。

---

### L01

- **编号**：`L01`
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（精确匹配 README Requirements：Python 3.9.7 / PyTorch 1.8.1+cpu / torchvision 0.9.1+cpu / sklearn 0.24.2 / opencv 4.5.5 / numpy 1.20.3，未装 `tensorboard_logger`）
- **原始位置**：
  - 文档清单：`workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md:4-11`（仅列 6 个包，未含 `tensorboard_logger`）；命令见 `L69,75,82-85`
  - 强导入与无条件调用：`Cosmo/main_con.py:10,228,241-242`、`CMC/main_con.py:10,230,243-244`、`supervised-baselines/attnsense_main_ce.py:9,302,319-327`、`deepsense_main_ce.py:9,303,321-329`、`single_main_ce.py:9,311,327-335`
- **是否隔离及隔离内容**：原样入口实测**无任何隔离**（见第 2.1 节全部 8 条命令）；另在 2.2 节进行仅隔离 `tensorboard_logger` 的下一层推进实测。
- **实际观察或反例**：
  1. 在精确按 README 搭建的 `cosmo_py397` 环境中，8 条 Quick Start 命令有 **6 条（5 个脚本）** 在进程启动的顶层 `import tensorboard_logger as tb_logger` 即刻报错退出：`ModuleNotFoundError: No module named 'tensorboard_logger'`。
  2. 严谨边界声明：此实测证明“按 README Requirements 无法满足代码实际硬依赖”，但**不能也不应据此断言作者当年运行机器上未安装该包**。
- **独立判定**：`确认`
- **证据路径**：`workspace/audit/reviews/zhy_evidence/upstream_README_7f6d849.md`；`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`env`、`readme_raw_commands`、`readme_after_tb_isolation`）
- **与现有结论的分歧**：无分歧（与 `六轮证据矩阵.csv` 一致，均为 `确认` / `运行修复`）；首次在作者声明的精确版本环境（3.9.7 + 1.8.1）完成了全 8 条命令的原样与去日志隔离双表重放。
- **建议处理**：`运行修复`（在环境清单中补齐依赖，或将 `tensorboard_logger` 改为可选降级 / 标准 `torch.utils.tensorboard.SummaryWriter`）。

---

### 未编号候选甲（`--syncBN` 开启且缺 `apex`）

- **编号**：`候选甲`（未编号候选）
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10；未安装 `apex`）
- **原始位置**：
  - 吞掉 `ImportError` + 声明 `--syncBN` + 无保护调用 `apex.parallel.convert_syncbn_model(model)`（共 5 个脚本）：
    1. `Cosmo/sample-code-UTD/Cosmo/main_con.py:22-26,81-82,153-154`
    2. `Cosmo/sample-code-UTD/CMC/main_con.py:22-26,81-82,155-156`
    3. `Cosmo/sample-code-UTD/supervised-baselines/attnsense_main_ce.py:24-28,73-74,154-155`
    4. `Cosmo/sample-code-UTD/supervised-baselines/deepsense_main_ce.py:23-27,72-73,153-154`
    5. `Cosmo/sample-code-UTD/supervised-baselines/single_main_ce.py:23-27,75-76,164-165`
  - （另：`Cosmo/main_linear_iterative.py:20-24` 与 `CMC/main_linear.py:20-24` 含无引用的 `try: import apex` 死代码块，未声明 `--syncBN`。）
  - 文档清单：`upstream_README_7f6d849.md:4-11` 未列 `apex`，且 8 条 Quick Start 命令均未传 `--syncBN`。
- **是否隔离及隔离内容**：是；内存占位 `tensorboard_logger`（5 个脚本）及 `TwoCropTransform`/`ConFusionLoss`（仅 `CMC/main_con.py` 以抵达 L156），以 `syncBN=True` 调用全部 5 个脚本的 `set_model(opt)`。
- **实际观察或反例**：在 `apex_installed == False` 的精确原环境中，全部 5 个声明 `--syncBN` 的脚本在 `set_model(opt)` 中均立即抛出 `NameError: name 'apex' is not defined`（因顶层 `except ImportError: pass` 静默吞掉了缺失依赖，未做运行时守卫）。
- **独立判定**：`限定成立`（仅当显式传入 `--syncBN` 且未安装 `apex` 时触发；默认运行与 8 条 README 命令不触发）
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`env.apex_installed`、`isolated_probes.CandidateA_syncBN_no_apex`）
- **与现有结论的分歧**：与交接文档第 4 节观察一致（未入 `六轮证据矩阵.csv` 60 条），已在精确原环境 `cosmo_py397` 独立复测全部 5 个分支。
- **建议处理与是否增号**：**建议增号（例如编为 `C07`，归入 `运行修复` 条件项）**。理由：① 与 `L01`（顶层强导入、阻断 6/8 README 命令的 `tensorboard_logger`）依赖不同、触发开关独立（`--syncBN`）、报错机理不同（静默吞 `ImportError` 后在 `set_model` 报 `NameError`）；② 修复 `L01` 后该缺陷依然存在，具备完全独立的负例与验收条件；③ 修复成本极低（缺 `apex` 时明确报错拒绝 `--syncBN`，或改用 PyTorch 原生 `torch.nn.SyncBatchNorm.convert_sync_batchnorm` / 移除该过时外部依赖）。

---

### 未编号候选乙（Cosmo 与 CMC 一阶段 74 项 `state_dict` 双向严格加载兼容、缺实验身份校验）

- **编号**：`候选乙`（未编号候选）
- **复核者代号**：`zhy`
- **日期**：`2026-12-26`
- **核对的提交和环境**：`main@8337e40`；`cosmo_py397`（Python 3.9.7 / PyTorch 1.8.1+cpu / Windows 10）
- **原始位置**：
  - 同构一阶段模型：`Cosmo/sample-code-UTD/Cosmo/cosmo_model_guide.py:114-144` 与 `Cosmo/sample-code-UTD/CMC/cmc_model.py:112-142`（`MyUTDModelFeature` 结构、层名与张量形状完全相同）
  - 保存端已写入元数据 `'opt'`：`Cosmo/util.py:77-85`、`CMC/util.py:77-85`
  - 加载端仅取 `ckpt['model']`、完全忽略 `ckpt['opt']`：`Cosmo/main_linear_iterative.py:147-164`、`CMC/main_linear.py:143-160`
- **是否隔离及隔离内容**：是；分别实例化 Cosmo 与 CMC 的 `MyUTDModelFeature(input_size=1)`，通过各自 `util.save_model` 写入携带不同身份元数据（Cosmo：`method='Cosmo', label_rate=15`；CMC：`method='CMC', label_rate=5`）的内存检查点，经 `torch.load` 交叉执行 `load_state_dict(..., strict=True)` 并用真实 UTD 双模态批次跑通 `model.encoder` 前向。
- **实际观察或反例**：
  1. 两套模型的 `state_dict` 均精确包含 **74 项**，键名列表完全一致（`exact_same_keys == True`），全部 74 个张量形状完全一致（`exact_same_shapes == True`）。
  2. 将 `method='Cosmo', label_rate=15` 的完整检查点交叉加载进 CMC 模型：`cmc_m.load_state_dict(loaded_cosmo["model"], strict=True)` 返回 `<All keys matched successfully>`，随后 `cmc_m.encoder(b2_x1, b2_x2)` 正常输出 `(torch.Size([2, 16, 118, 4]), torch.Size([2, 16, 24, 7, 1]))`，**全程零报错、零警告**。
  3. 反向将 `method='CMC', label_rate=5` 的完整检查点加载进 Cosmo 模型：同样 `<All keys matched successfully>` 且编码器前向正常输出完全相同形状，零报错、零警告。
  4. 严谨边界声明：此反例仅证明“程序对跨方法、跨标注率、跨数据集的错配检查点无任何身份校验”，**不构成作者历史上发生过误载的证据**。
- **独立判定**：`限定成立`（默认目录 `./save/Cosmo/` 与 `./save/CMC/` 在路径层存在隔离；但一旦手工指定 `--ckpt`、复制重命名文件，或在修复 `R10` 允许传入任意 `.pth` 路径后，跨方法或跨 `label_rate` 误载将被静默接受）
- **证据路径**：`workspace/audit/reviews/zhy_evidence/probe_pkg3.py`；`workspace/audit/reviews/zhy_evidence/pkg3_results_py397_pt181.json`（`isolated_probes.CandidateB_cross_load_ckpt`）
- **与现有结论的分歧**：与交接文档第 4 节观察一致（未入 `六轮证据矩阵.csv` 60 条）；补做了端到端 `save_model → torch.load → load_state_dict(strict=True) → encoder forward` 双向实测，证实即便 `ckpt['opt']` 已明确记录不同 `method` 与 `label_rate` 仍完全静默通过。
- **建议处理与是否增号**：**建议增号（例如编为 `C08`，归入 `运行修复` / 复现工程防错项，并与 `R10` 联动验收）**。理由：① 一旦阶段 1 修复 `R10` 使 `--ckpt` 接受任意完整 `.pth` 文件路径，手工传错 Cosmo/CMC 或传错 5%/15% 检查点的风险将立刻显性化；② 该问题有独立可测负例（加载错配 `method`/`dataset`/`label_rate` 检查点须被拒绝），仅修好 `R10` 的路径拼接无法自动防范；③ 只需校验 `ckpt['opt']`（修复 `C01` 后为纯字典）中的 `method`、`dataset`、`label_rate` 即可低成本闭环。

---

## 4. 分包 3 汇总统计表

### 4.1 按独立判定统计

| 统计口径 | 确认 | 限定成立 | 待证 | 排除 | 合计 |
|---|---:|---:|---:|---:|---:|
| 20 条稳定编号（`zhy` 独立判定） | `13`（`R01, R03, R05, R06, R07, R08, R09, R10, C05, T10, T11, T12, L01`） | `7`（`R02, R04, C01, C02, C03, C04, C06`） | `0` | `0` | `20` |
| 20 条稳定编号（对照 `六轮证据矩阵.csv`） | `11` | `9` | `0` | `0` | `20` |
| 2 个未编号候选（`zhy` 独立判定） | `0` | `2`（`候选甲`, `候选乙`） | `0` | `0` | `2` |
| **分包 3 全部 22 项合计（`zhy`）** | **`13`** | **`9`** | **`0`** | **`0`** | **`22`** |

### 4.2 按建议处理统计

| 建议处理方向 | 稳定 20 条 | 未编号候选 2 条 | 合计 | 编号明细 |
|---|---:|---:|---:|---|
| `运行修复` | `20` | `2`（建议均增号） | `22` | `R01–R10, C01–C06, T10–T12, L01`；`候选甲`（建议编 `C07`）、`候选乙`（建议编 `C08`） |
| `训练语义修复` | `0` | `0` | `0` | — |
| `方法重建` | `0` | `0` | `0` | — |
| `无需修复` | `0` | `0` | `0` | — |

### 4.3 与 `六轮证据矩阵.csv` 分歧与重要补充汇总

| 类别 | 条数 | 涉及编号 | 核心内容 |
|---|---:|---|---|
| **判定级别分歧** | `2` | `R10`, `C05` | 矩阵判为 `限定成立`，我方独立判为 `确认`（建议处理均为 `运行修复`）：① `R10` 下 CMC 官方 README 两阶段必断链，且 Cosmo/CMC 的 `--ckpt` 路径拼接契约在任意自定义完整路径下必然损坏；② `C05` 下 `num_positive` 在 `CMC/cmc_design.py:FeatureConstructor` 函数体内零次被读取、所有取值逐比特等同于硬编码 2 视图，合理性只影响修复方式而非“参数无效”的真伪。 |
| **判定一致，但含重大原环境新证据** | `2` | `C01`, `L01` | ① **`C01`（关键新证）**：在作者声明环境 PyTorch `1.8.1+cpu` 中实测原 `torch.load(ckpt_path, map_location='cpu')` **可正常加载含 `argparse.Namespace` 的完整 `save_model` 包**，彻底证实不可将 PyTorch 2.10 的 `weights_only=True` 报错回推 1.8.1；并新发现 PyTorch 1.8.1 传 `weights_only=False` 会反报 `TypeError`，约束后续修复必须改存 `vars(opt)` 字典而非裸加 `weights_only=False`。<br>② **`L01`（原环境全量重放）**：首次在精确 README 环境（3.9.7 + 1.8.1）重放全部 8 条官方命令首错与隔离 `tensorboard_logger` 后下一停止点，并实测证实仅 `single_main_ce.py`（`inertial`/`skeleton`）隔离日志后即可跑通完整真实训练-验证循环。 |
| **判定一致，且补充关键边界/反例** | `5` | `R01`, `R02`, `C04`, `C06`, `T10` | `R01` 补 `--trial 0` 报 `unrecognized arguments`；`R02` 补真实 `DataLoader(bsz=32)` 批大小序列、Cosmo 真实分类器第 4/5 轮分界与 4 个监督基线 `bsz=1` 全崩；`C04` 补 `k=0/2/5/10` 完整谱系；`C06` 补 `flag=3` 同样 `UnboundLocalError` 而 `flag=2` 忽略 `label_rate`；`T10` 补 `lr=0.1` 逐轮曲线对比。 |
| **完全一致（无分歧）** | `11` | `R03, R04, R05, R06, R07, R08, R09, C02, C03, T11, T12` | 判定、建议处理、源码定位及边界均完全吻合；其中 `C02` 同样单列“本机无 GPU、多卡分支为 CPU 模拟”的未验边界。 |
| **未编号候选增号建议** | `2` | `候选甲`, `候选乙` | 均建议组内表决正式增号（如 `C07`、`C08`）并列入 `运行修复`：`候选甲` 有独立 CLI 开关与不同缺失依赖（`apex`），`候选乙` 在修复 `R10` 开放自定义 `--ckpt` 后构成直接的跨方法/跨标注率静默误载风险。 |
