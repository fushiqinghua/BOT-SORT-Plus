# 图表导航与后续工作（非最终论文图片）

本目录保留引言研究思路图 I-1 与 D1 误差图的 SVG 重绘，另归档已复核的 B 方法配套18张 SVG、G 方法配套21张 SVG、W 方法配套27张 SVG、03实验素材26张 SVG（其中5张方法素材原blob复用）；其余已有定量图在原归档中，直接链接，不重新绘制或改变图像证据。I-1 依据此前对话完整示意图及用户提供的局部截图恢复，保留 G/W/B 三列配色和层次，嵌入 [引言第 02 节](../materials/01_introduction.md)；不属于定量实验图，也不代表执行顺序。

| 编号 | 已有文件及数值源 | 论文用途 |
|---|---|---|
| 引言 I-1 | [现实困难—科学问题—模块映射 SVG](intro_problem_mapping.svg) · [引言正文及 E01–E03、E08–E09 依据](../materials/01_introduction.md) | 研究意义与问题定位：真实困难、失效、科学问题、改进方案、主要作用（正式编号待定） |
| 引言 D1 | [D1 预测误差 SVG](d1_prediction_error.svg) · [源表](../modules/B/experiments/D1_paired_by_group.csv) | 间断观测问题定位，按间隔分桶的误差中位数 |
| F5 | [PDF](../../results/vttiny/thesis-finalization/r5/t3-f5/f5_conditional_effects.pdf) · [数据](../../results/vttiny/thesis-finalization/r5/t3-f5/f5_data.csv) | 条件增量 |
| F6 | [PDF](../../results/vttiny/thesis-finalization/r5/b-threshold/report/fn_fp_tradeoff.pdf) · [数据](../../results/vttiny/thesis-finalization/r5/b-threshold/report/figure_data.csv) | FP–FN 实测取舍，不虚构连续曲线 |
| F7 | [PDF](../../results/vttiny/thesis-finalization/r5/d-sensitivity/report/f7_paired_delta_heatmap.pdf) · [数据](../../results/vttiny/thesis-finalization/r5/d-sensitivity/report/paired_per_sequence.csv) | 逐序列增量 |
| F8 | [PDF](../../results/vttiny/thesis-finalization/r6/report/f8_difficulty_strata.pdf) · [数据](../experiments/f8_difficulty_strata.csv) | 困难目标分层覆盖与换号 |
| F9 | [PDF](../../results/vttiny/thesis-finalization/r7/figures/F9_case_timelines.pdf) · [索引](../experiments/case_index.csv) | 公开的逐帧时间线，不是原图卡；原图卡在本地 |
| F10 | [PDF](../../results/vttiny/thesis-finalization/r8/report/f10_runtime_latency.pdf) · [数据](../experiments/t5_runtime.csv) | 两类延迟测量 |

## B 方法素材图（B-01–B-18）

[方法正文及完整图表索引](../materials/02_method_B.md) · [SVG 目录](method_B/)。2026-11-29 经用户复核归档。B-01–B-03、B-05–B-14 为研究机制或数学示意；B-04 为 D1 实测数据重绘，B-15 为 D3 真实事件时间线，B-16–B-18 为真实归档数据图。保留原文件，不将示意图当作真实影像；正式编号、配色及图卡选图留待论文图表阶段。

## G 方法素材图（G-01–G-21）

[方法正文及完整图表索引](../materials/02_method_G.md) · [SVG 目录](method_G/)。2026-11-29 依据已确认的G方法解读直接归档。G-01–G-04、G-07–G-11、G-13–G-15 为原理示意，G-12 为构造的数学示例；G-05–G-06、G-16–G-21 为真实诊断、反事实、消融或运行效率数据重绘。G-17 为B/G组合案例，R不算纯G贡献。398/409帧的历史原图卡入口及冻结证据见正文，不把重绘时间线当成真实视频。正式编号和最终排版留待04图表阶段。

## W 方法素材图（W-01–W-27）

[方法正文及完整图表索引](../materials/02_method_W.md) · [SVG 目录](method_W/)。2026-11-29 依据已确认的W方法解读直接归档。W-01、W-03、W-07–W-10、W-12–W-13、W-27为机制示意；W-02、W-04、W-11为教学或数学示例；W-05–W-06、W-14–W-26为真实诊断、案例、消融、阈值及覆盖分层数据重绘。W-14中的FP*表示索引轨迹未命中且该GT仍漏检；所有案例ID按组内解释。W-21四个点为真实Pareto工作点，不插值；W-22轨迹实例与关联边为不同单位；W-27为真实集成顺序的机制示意。完整真实图卡仍需本地实验输入。三模块共66张方法素材SVG，正式编号及最终排版留待04阶段。

## 03 实验分析素材图（E-01–E-26）

[实验正文与图表完整索引](../materials/03_experiments_analysis.md) · [实验SVG目录](experiments_analysis/) · [来源与Git blob清单](../experiments/analysis/manifest.json)。2026-11-29依据已确认的实验解读和R6-Extended完成结果归档。E-01/E-03/E-22为组织或协议示意；E-10/E-11/E-12/E-17/E-18沿用B/G/W既有原SVG；E-16/E-25/E-26为已有数值派生，E-21为真实事件摘要（非视频截图）；其他为原始实测数据重绘。E-25/E-26为Final对N的完整算法逐序列比较，不等同W对BG_R；E-05/E-06为统一复评后的九组主表。图号为临时素材编号，不和引言E01–E16证据编号混用。既有F5–F10及方法素材原图保持不变；正式论文编号、统一排版和真实图卡仍留04阶段。

## 04 正式方法图

| 图号 | 复核状态 | 归档入口 |
|---|---|---|
| F1 · RAC-MOT | 用户已复核；源图另行归档 | 原候选源文件保留本地 |
| F2 · RA-GMC | 真实时序图版用户已复核 | [版本记录与原件指纹](formal/F2_RA-GMC/README.md)（初始索引提交时二进制待补交，以实际文件与 manifest 校验为准） |
| F3 · AC-WOC | 中文一体化精修候选已生成；原件待归档 | [W 方法](../materials/02_method_W.md) |
| F4 · STIR | 机制/流程候选已生成；原件待归档 | [B 方法](../materials/02_method_B.md) |

绘图规范见 [figure_design 分支](https://github.com/fushiqinghua/BOT-SORT-Plus/tree/figure_design)。B/G/W 真实场景正负图像补充、R7 本地图卡最终选图及配色统一仍属第四阶段工作。禁止用示意图代替真实跟踪输出或将 IR 背景当作独立 IR 跟踪机制。引言中 D1 SVG 基于原 Word 表格的相同 5 个桶数值重新绘制，非原 PNG 像素副本。

## 05 真实可视化专项（VIS-R1，待执行）

[执行入口](real_visualization/README.md) · [逐图任务](real_visualization/TASKS.md) · [本地执行手册](real_visualization/EXECUTE.md)。V-01～V-05优先选择最明显且有真实证据的优势画面；中性、混合、退化、失败单独归入V-06。保留完整因果窗口、所有候选选片记录及既有全量定量结果，禁止生成式伪造跟踪结果。R7原件优先恢复；仅提取已冻结资产，不默认重跑全量实验。正式图件原件与私有图卡不因本次任务安排自动标为已上传。
