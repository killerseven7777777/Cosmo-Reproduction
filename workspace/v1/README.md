# Cosmo `V1` 论文口径受控实现

本目录是 [工单-V1论文口径受控实现](../工单-V1论文口径受控实现.md) 与 [论文口径实现基线](../audit/论文口径实现基线.md)（69项）对应的受控实现工作副本，配套自动化测试位于 [`../tests/`](../tests/)。

## 1. 源码溯源与基线提交号

- **目标论文**：Xiaomin Ouyang, Xian Shuai, Jiayu Zhou, Jianwei Shi, Zhiyuan Xie, Guoliang Xing, Jiannong Cao. *Cosmo: Contrastive Fusion Learning with Small Data for Multimodal Human Activity Recognition*. ACM MobiCom 2022, DOI `10.1145/3495243.3560519`。
  - 锁定 PDF：`../../paper/Cosmo-mobicom22-final.pdf`（SHA-256：`004eac2685e8b8705f1d2a091c1163aba845a97c6fa3c38f352b389cb0290cb3`）。
- **作者上游仓库（`V0` 只读基准）**：`https://github.com/xmouyang/Cosmo`
  - 锁定审计快照提交：`7f6d849743b68d5b326834dea53c6b203b8a55f5`（20份 `sample-code-UTD` Python 源码与最早公开源码提交 `0221e282e2178c6ecf428c194f5f23a2037be90` 对象逐项一致，详见 [`../audit/source_manifest.csv`](../audit/source_manifest.csv)）。
- **本仓库基线提交号**：
  - 原始资料与划分核验锁定提交：`76a0d1527a6f7ab6eea6f8df1d9ad53f7ad27615`
  - 组内口径定案与 `V1` 工单发布提交：`16d128c6ff63b532cb4a0484d1c73021926f9f3e`

## 2. 许可证与学术使用范围说明（`L07`）

- 原始许可证文本完整保留于只读目录 `../../Cosmo/LICENSE`（MIT License, `Copyright (c) 2022 Xiaomin OUYANG`），并在本目录 [`LICENSE`](LICENSE) 中完整附上版权与许可声明及修改说明。
- 上游 `README.md` 同时附有非商业学术研究声明（`L07`）：本工作区全部代码与实验严格限定于课程教学与学术可复现性研究范围，不对许可证冲突做法律裁决，也不进行商业使用或越权再分发。

## 3. 只读目录与防污染边界

运行、测试与开发全过程严格执行以下只读边界（可由 `python -B -m v1.provenance` 自动校验）：

1. **仓库根与原始资产只读**：严禁修改、删除、重命名或向 `Cosmo/`、`data/`、`paper/` 及仓库根目录 `MEMORY.md` 写入任何文件（包括 `.pyc`、缓存目录、补造的标签率子目录或检查点）。
2. **历史审计台账只读**：严禁改写 `workspace/audit/问题台账.csv`、`workspace/audit/逐条复核.csv` 与 `workspace/audit/六轮证据矩阵.csv`。
3. **输出落盘隔离**：所有新版源码、测试、运行配置、数据划分清单、归一化统计量、模型检查点、预测结果与日志均只允许落在 `workspace/` 下的受控子目录（`workspace/v1/`、`workspace/tests/`、`workspace/runs/`）或系统临时测试目录中。

## 4. `V0` 原始 20 份源码与 `V1` 模块对照表

| `V0` 原始文件（相对 `../../Cosmo/sample-code-UTD/`，只读） | `V1` 对应受控模块（相对 `workspace/v1/`） | 关键基线编号 |
|---|---|---|
| `Cosmo/data_pre.py`、`CMC/data_pre.py`、`supervised-baselines/data_pre.py` | `data.py`、`normalization.py` | `T06, T09, T11, C06, L02, L08, L10, P03, X02` |
| `Cosmo/util.py`、`CMC/util.py`、`supervised-baselines/util.py` | `checkpoint.py`、`evaluation.py`、`training.py` | `C01, C02, C03, C08, R10, T02, T10, L09` |
| `Cosmo/cosmo_model_guide.py`、`CMC/cmc_model.py` | `models/backbones.py`、`models/fusion.py`、`qom.py` | `B01, B02, B05, D01, D03, D04, D05, R03, R05, P01` |
| `Cosmo/cosmo_design.py`、`CMC/cmc_design.py` | `contrastive.py` | `D02, D06, R02, R07, R08, C04, C05, T12` |
| `supervised-baselines/{single,deepsense,attnsense}_model.py` | `models/backbones.py`、`models/methods.py` | `B05, B07, D03, D04` |
| `Cosmo/main_con.py`、`Cosmo/main_linear_iterative.py`、`CMC/main_con.py`、`CMC/main_linear.py`、`supervised-baselines/*_main_ce.py` | `config.py`、`training.py`、`runner.py` | `R01, R04, R06, R09, C07, T01–T05, T07, T08, E01–E05, D07, B03, B04, B06, L01, L04` |
