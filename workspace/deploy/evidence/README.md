# 正式实验核验证据

本目录只同步非权重证据。可直接查配置、数据划分、选轮、日志、逐条预测和混淆矩阵，再按[正式结果](../表2UTD正式批次结果整理.md)及[扩展结果](../缺模态与课程子集正式结果.md)复算指标。未发布检查点，不能仅凭本目录从模型重跑预测。

| 批次 | 快速入口 | 完整记录 |
|---|---|---|
| UTD表2正式批次 | [汇总](table2/table2_v1_and_v2_loss_summary.json)、[27类F1](../table2_per_class_f1.csv)、[mean对照选轮锁](table2/v2_loss_selection_lock.json) | `table2/formal/`保存六项方法的原批次记录，`table2/diagnostics/`保存`V2-Loss mean`对照；原归档根`table2_v1/`对应这里的`table2/`。 |
| 27类缺模态 | [B/C汇总与配对差](missing_modalities/results/aggregate.json)、[选轮锁](missing_modalities/results/selection_lock.json)、[180项评估索引](missing_modalities/results/matrix_rows.json) | `missing_modalities/results/test/`含逐条预测、指标和混淆矩阵；`results/trial_*/`有训练侧证据。`baseline_table2_checkpoints.tsv`列出复用的15份原权重身份。 |
| 12类课程子集 | [汇总CSV](course_subset/summary.csv)、[逐类F1](course_subset/per_class_f1.csv)、[选轮锁](course_subset/selection_lock.json)、[40项评估索引](course_subset/matrix_rows.json) | `course_subset/`保留正式协议、源码指纹、训练记录、逐条预测和混淆矩阵；原归档根`course_subset_20261229/`已去除。 |
| 表2第08包补档重跑 | `rerun08_non_weights/`按`t0–t4`分组 | 配置、日志和结果只用于核对补档重跑。重跑权重身份与原批次不同，不能替代原表2预测。 |

## 核验范围

- 表2原归档SHA-256：`960e45f5607a8d4d0b0266b9a245e4a5228067be28fd45ae22d33be770210a6b`；27类缺模态：`0f29a2b06a68cdf589dba7d5eb8e077d4c2fa5453a087d80857b71a547a2d4cb`；12类课程子集：`7d2fe386dcc5fc085a7f4af5cf2f73e934e5de8b23aab2529c9a65d432b778f3`。归档本体保留在本地；这里按成员展开，省略空运行锁。路径缩短后仍可按运行ID与原归档对应。
- `weight_index/`仅包含检查点的名称、字节数、SHA-256和缺档说明，不包含张量。116份原表2可用权重、60份补档重跑和30份新增缺模态权重均保留在[本地交付分包](../../小组交付导航.md)；12类检查点未下载，28组留二未运行。
- C按独立验证Top-1选轮，同分取最早；B固定末轮；表2A仅用于诊断。缺模态主读B，表2和12类主读C。固定测试受试者下的5次重复不能代替跨受试者实验。
