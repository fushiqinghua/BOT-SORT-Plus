# RAC-MOT 论文正式图件

本目录现有四张JPEG由研究者上传，作为图5-2至图5-5的正式图源；5.2.4另预留图5-6完整跟踪流程图。文件名前缀为归档序号，不等同于论文图号；保持原件不修改。

## 图5-1 海上落水弱小目标跟踪的关键科学问题与研究方法

对应正文：[5.1 引言](../05_tracking/5.1_introduction.md)。原始[研究思路图SVG](../../figures/intro_problem_mapping.svg)保留，旧阶段名称G/W/B需分别统一为RA-GMC、AC-WOC、STIR后再作为正式图插入；现仅预留图题及位置，不将旧图作为最终版本。

## 图5-2 RAC-MOT总体框架

![RAC-MOT总体框架](02_rac_mot_overview.jpg)

对应正文：[5.2 RAC-MOT跟踪算法研究](../05_tracking/5.2_overall_framework.md)

## 图5-3 RA-GMC自适应相机运动补偿与关联保护机制

![RA-GMC变换选择与双重几何保护](01_ra_gmc.jpg)

对应正文：[5.2.1 RA-GMC](../05_tracking/5.2.1_ra_gmc.md)

## 图5-4 AC-WOC受约束弱观测续接方法总体框架

![AC-WOC弱观测续接](03_ac_woc.jpg)

对应正文：[5.2.2 AC-WOC](../05_tracking/5.2.2_ac_woc.md)

## 图5-5 STIR失联身份恢复方法总体框架

![STIR短轨迹身份恢复](04_stir.jpg)

对应正文：[5.2.3 STIR](../05_tracking/5.2.3_stir.md)

## 图5-6 RAC-MOT多机制协同与完整跟踪流程

对应正文：[5.2.4 多机制协同与完整跟踪流程](../05_tracking/5.2.4_integration.md)。

候选图已生成，尚待按正文和复核清单修订并上传，拟命名 `05_rac_mot_pipeline.png`。当前只保留图题和归档计划，不引用不存在的图片文件。后续实验图顺延为图5-7、图5-8。

图文对应、原件核验范围及待复核事项见 [review_notes.md](../review_notes.md)。

## 图5-7 不同跟踪算法在典型水域场景下的跟踪结果对比

对应正文：[5.3.2](../05_tracking/5.3_experiments.md)。沿用第一版图5-10真实跟踪结果组合图，J01、J02、J03；拟归档 `06_tracking_comparison.png`，原件尚待上传，暂保留图题。

## 图5-8 各核心模块在典型水域场景下的跟踪效果可视化

对应正文：[5.3.4](../05_tracking/5.3_experiments.md)。沿用第一版图5-11真实模块案例组合图；拟归档 `07_module_cases.png`，原件尚待上传，暂保留图题。不得以生成图或无原图像素的摘要图替代真实跟踪结果。数据与事件复核见 [实验复核清单](../experiment_review_notes.md)。
