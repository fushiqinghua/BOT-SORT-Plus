# 实验素材总览（不构成论文初稿）

证据版本 fb3f6967d010633af95fd3bf6ac14b86bc30e0fb，写作分支继承 c739cc84a37d9073219d6bebd0e2f8b0afb023d2。[此前已复核数值底稿](../../docs/botsort_plus/thesis_writing/EVIDENCE_TABLES.md) 集中保留完整 T1–T5、F5–F8 数值、归因及说明；本目录额外提供原表阅读副本及下列索引，来源 [manifest.json](manifest.json)。所有全量跟踪质量表使用相同 VT-Tiny-MOT 30 段、12590 输入帧、179772 有效 RGB GT 实例、CLEAR 计11995帧，全类别 pooled TrackEval COMBINED_SEQ。固定 YOLO11-M RGB-T 检测导出、按方法声明的 ReID/GMC。官方 test 已反复参与开发，不是独立盲测或 SOTA 结果。

## 已归档的03详细实验分析

[03_experiments_analysis.md](../materials/03_experiments_analysis.md) 是当前实验写作的完整入口，2026-11-29按用户确认归档。R6-Extended已核验10份发布文件SHA256，372条指标、2,976项全精度核对、360份轨迹，新增推理0次。新九组主表替代旧R6八组范围作为后续横向比较依据，阈值组单独保留。新增派生数据：[Final−N逐序列全精度](analysis/final_vs_native_per_sequence.csv) · [方向](analysis/final_vs_native_directions.csv) · [九组排名](analysis/final_sequence_rank_summary.csv) · [来源及Git blob](analysis/manifest.json) · [26张实验SVG](../figures/experiments_analysis/)。仅派生已有结果，不是重新试验；W相对BG_R的R5-D留一不等同Final相对N。04正式图表与真实图卡待整理。

## T1 三因子全组合（R 关）
| 组 | B | G | W | HOTA | DetA | AssA | IDF1 | MOTA | FP | FN | IDSW |
|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N | 0 | 0 | 0 | 37.8608 | 25.1865 | 58.3658 | 42.4507 | 25.7593 | 13397 | 119645 | 422 |
| B | 1 | 0 | 0 | 38.8450 | 26.0618 | 59.4095 | 44.0596 | 25.6942 | 15943 | 117264 | 374 |
| G | 0 | 1 | 0 | 37.9603 | 25.2035 | 58.6180 | 42.6228 | 25.7977 | 13401 | 119597 | 397 |
| W | 0 | 0 | 1 | 38.1010 | 25.4509 | 58.5123 | 42.7165 | 25.7960 | 14061 | 118907 | 430 |
| BG_core | 1 | 1 | 0 | 38.8654 | 26.0761 | 59.4453 | 44.0621 | 25.6664 | 16048 | 117225 | 358 |
| BW | 1 | 0 | 1 | 39.0174 | 26.2294 | 59.5615 | 44.2224 | 25.6697 | 16497 | 116756 | 372 |
| GW | 0 | 1 | 1 | 38.2047 | 25.4664 | 58.7780 | 42.9073 | 25.8483 | 14040 | 118858 | 406 |
| BG_core_W | 1 | 1 | 1 | 39.0330 | 26.2500 | 59.5726 | 44.2211 | 25.6325 | 16626 | 116710 | 356 |

另列含 R 的最终组，不误称无 R 三因子：
| 组 | HOTA | DetA | AssA | IDF1 | MOTA | FP | FN | IDSW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BG_R (0.10) | 38.8596 | 26.0733 | 59.4330 | 44.0828 | 25.7220 | 15945 | 117234 | 352 |
| Final (BG_R+W0) | 39.0339 | 26.2414 | 59.5899 | 44.2372 | 25.6842 | 16523 | 116724 | 352 |

[全精度](factorial.csv) · [条件增量](conditional_effects.csv) · [交互](interactions.csv) · [原始 R5-A](../../results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)。GW、BG_core_W 是 R5 新科学回放，其余六组复用；G/BG_core off 全量校验；八组统一重评。Final 相对 N HOTA+1.1731、IDF1+1.7864、DetA+1.0549、AssA+1.2240 pp；FN−2921、IDSW−70、FP+3126、MOTA−0.0751 pp。B 是主要增益，G 主要降低换号，W 主要增加覆盖。二阶 B×G、B×W HOTA 为负，功能互补不等于强正协同。

## R6-Extended 扩展横向统一复评

**已完成。** 使用同一套冻结输入和 TrackEval 复评 12 组、30 段共 360 份历史轨迹。372 条指标记录的 2,976 项核对全部通过。主表汇总八个基线和 Final，三档 `BG_R` 低分阈值与 Final 单列为强对照。历史参数使用过官方测试集选择，本轮属于同域开发集比较。[复评报告](../../results/vttiny/thesis-finalization/r6-extended/report/REPORT.md) · [12 组全量](../../results/vttiny/thesis-finalization/r6-extended/report/t4_extended_all12.csv) · [九组主表](../../results/vttiny/thesis-finalization/r6-extended/report/t4_extended_main9.csv) · [阈值对照](../../results/vttiny/thesis-finalization/r6-extended/report/threshold_controls4.csv) · [逐序列指标](../../results/vttiny/thesis-finalization/r6-extended/report/t4_extended_per_sequence.csv) · [校验回执](../../results/vttiny/thesis-finalization/r6-extended/complete.json) · [复现说明](r6_extended/README.md)

## 模块内部实验集中入口
| 板块 | 模块对应结果 | 直接写作依据 |
|---|---|---|
| G | [G 源码及消融](../modules/G/README.md) | T3 历史七组、跳过/重估/双门/长间隔保护 R；D2 诊断和单帧干预 |
| W | [W 源码及消融](../modules/W/README.md) | W1/W2/W3、R4.2锚点/反馈、0.10/.075/.05、R5-C覆盖 |
| B | [B 源码及消融](../modules/B/README.md) | B_ref、early_moderate、其他历史变体及 D1/D3问题定位 |
| T2 | [R5-B 原始表](../../results/vttiny/thesis-finalization/r5/b-threshold/report/REPORT.md) | 不删两个降阈值强对照；W0非最高HOTA |
| R5-D | [敏感性](grouped_sensitivity.csv) · [报告](../../results/vttiny/thesis-finalization/r5/d-sensitivity/report/REPORT.md) | 留一不是独立测试；母视频映射未核验 |
| T4 | [R6-Extended九组主表](../../results/vttiny/thesis-finalization/r6-extended/report/t4_extended_main9.csv) · [统一12组报告](../../results/vttiny/thesis-finalization/r6-extended/report/REPORT.md)；[历史R6八组](t4_comparison.csv) | 当前主表八基线+Final、三档低阈值另列；四种历史外观方法已统一重评，原R6范围和原表保持不变 |
| F8 | [分层数值](f8_difficulty_strata.csv) | 四种难度维度分别按统一 CLEAR 口径，非分层HOTA |
| F9 | [案例事件](case_events.csv) · [图卡索引](case_index.csv) · [R7](../../results/vttiny/thesis-finalization/r7/README.md) | 三段四窗口31对图，真实图卡仅本地，公开时间线 |
| T5 | [运行效率](t5_runtime.csv) · [方法差值](t5_method_deltas.csv) · [R8报告](../../results/vttiny/thesis-finalization/r8/report/REPORT.md) | 5方法×2阶段×3次固定片段；在线15.064 FPS、缓存93.998 FPS；在线历史MOT等价性未验证，NX未实测 |

所有原始逐序列、评测、运行、复现、文件哈希及已归档图表都仍保存在 [R5–R8 总归档](../../results/vttiny/thesis-finalization/README.md)；不为整理而重复运行。原始图像、完整GT、权重、缓存、MOT与部分诊断事件在私有环境。实际图表与示意图区分，不将官方开发集的全部样本等同于落水人员。数值有疑问直接核对全精度 CSV/JSON 与冻结报告。
