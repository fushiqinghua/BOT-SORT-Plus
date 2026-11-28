# VT-Tiny-MOT 论文定型实验 R5–R8

实验基于冻结提交 `6451312bf8c96d66291cf3a850d9f1770998331c`。官方测试集的 30 段、12,590 帧曾用于项目开发、选模或调参，R5–R7 的指标和案例均按开发集证据解读。跟踪质量指标使用固定检测、RGB ReID 方案和 TrackEval。R8 单独报告相同硬件与输入下的运行效率。

| 批次 | 公开证据 | 复现 |
| --- | --- | --- |
| R5-A | [T1 三因子八组消融与交互](r5/a-factorial/report/REPORT.md) | [R5 复现](r5/REPRODUCE.md) |
| R5-B | [T2 三档低分阈值与 W0](r5/b-threshold/report/REPORT.md) · [F6 FP–FN 取舍](r5/b-threshold/report/fn_fp_tradeoff.pdf) | [R5 复现](r5/REPRODUCE.md) |
| R5-C | [新增、丢失命中、原 ID 和误报链](r5/c-attribution/REPORT.md) | [R5 复现](r5/REPRODUCE.md) |
| R5-D | [全量、具名子集、逐序列留一](r5/d-sensitivity/report/REPORT.md) · [F7 逐序列差值](r5/d-sensitivity/report/f7_paired_delta_heatmap.pdf) | [R5 复现](r5/REPRODUCE.md) |
| R5 模块与保护对照 | [T3 历史七组和 R 的条件增量](r5/t3-f5/README.md) · [F5 条件增量图](r5/t3-f5/f5_conditional_effects.pdf) | [表图脚本与数值源](r5/t3-f5/README.md) |
| R6 | [T4 同检测横向比较](r6/report/REPORT.md) · [F8 困难目标分层](r6/report/f8_difficulty_strata.pdf) | [R6 复现](r6/REPRODUCE.md) |
| R7 | [案例复核和 F9 案例证据](r7/) | [R7 脚本与说明](r7/) |
| R8 | [T5、F10、三次测速明细与轨迹校验](r8/) | [R8 脚本与计时口径](r8/) |

历史 W 内部消融可参照 [R4.2 五组](../wem_r4_2/full_20261128/README.md)。GMC 主版本与长间隔保护的历史对照见 [B＋GMC 第三轮](../iterations/v0.4-motion-blur/round3-b-gmc/README.md)。

## 结果摘要

- B 在四个配对条件下均提高 HOTA 与 IDF1，同时增加 FP。W0 在四个条件下均减少 FN，但无 B 时出现额外换号。联合方案的增量应按各自底座比较。
- 最终 `BG_R + W0` 相对原版 BoT-SORT 的 HOTA **+1.173**、IDF1 **+1.786** 个百分点，FP **+3,126**、FN **−2,921**、IDSW **−70**。相对 `BG_R 0.05`，W0 的 HOTA **−0.222**、IDF1 **−0.496** 个百分点，FP **−1,595**、FN **+1,145**、IDSW **−3**。
- R5-C 记录 W0 相对 0.10 新增 646 个 CLEAR 命中、丢失 136 个。新增命中中 632 个保持各自上次匹配的 ID。R7 的三段展示原 ID 补回、误报续接及状态反馈反例。母视频映射未获核验，R5-D 使用逐序列留一，公布的 R7 案例属于同域开发集。
- R8 关闭诊断后完整 30 段、五组共 150 个轨迹文件与归档逐字节一致。实际计时用三段固定片段，每段预热 20 帧、测 100 帧。每配置三次缓存回放和三次在线端到端，共 30 次。W0 为 **94.00 CPU 后端 FPS**、**15.06 服务器在线 FPS**，在线 P50/P95/P99 为 **52.25 / 129.21 / 137.06 ms**，进程显存采样峰值 **3,944 MiB**。

公开图表使用聚合数值和不含原图的案例图。原始 RGB／红外图像、官方真值文件、检测/ReID/GMC 缓存、模型权重和完整 MOT 轨迹保存在实验环境。原技术锁定凭据和公开副本的口径分别记录。
