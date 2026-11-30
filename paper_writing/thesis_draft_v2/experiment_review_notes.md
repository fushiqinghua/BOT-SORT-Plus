# 5.3实验结果与分析 · 精修复核清单（非论文正文）

本轮基准提交 12c1de58305a593aea7c6291b6e59404df73a2e9。正文为 [5.3_experiments.md](05_tracking/5.3_experiments.md)，已获研究者复核通过，未改变5.2、第一版、冻结源码或原始结果。

## 1. 重构策略与证据来源

| 新版位置 | 正式表图 | 原始证据 |
|---|---|---|
| 5.3.1 | 表5-1 设置与主要参数 | [第一版5.7](../thesis_draft/05_tracking/5.7_experiments.md)、[实验素材第2节](../materials/03_experiments_analysis.md)、[模块参数迁移清单](review_notes.md) |
| 5.3.2 | 表5-2 横向九组八项指标 | [R6-Extended主表全精度CSV](../../results/vttiny/thesis-finalization/r6-extended/report/t4_extended_main9.csv)、[统一复评报告](../../results/vttiny/thesis-finalization/r6-extended/report/REPORT.md) |
| 5.3.2 | 图5-7 全算法典型水域案例 | [VIS-R2报告](../figures/real_visualization/results/VIS-R2/REPORT.md)、[逐窗对照](../figures/real_visualization/results/VIS-R2/joint_window_comparisons.csv) |
| 5.3.2 | 运行效率（文字） | [R8测量报告](../../results/vttiny/thesis-finalization/r8/report/REPORT.md)、[计时CSV](../experiments/t5_runtime.csv) |
| 5.3.3 | 表5-3 三模块全组合及R | [全精度组合](../experiments/factorial.csv)、[含R组及阈值对照](../modules/W/experiments/r5_threshold_tradeoff.csv) |
| 5.3.4（1） | 表5-4 RA-GMC | [G方法素材](../materials/02_method_G.md)、[实验素材6.2.1/6.2.3](../materials/03_experiments_analysis.md)、[单帧干预](../modules/G/experiments/dji0030_single_frame_intervention.csv) |
| 5.3.4（2） | 表5-5 AC-WOC及低阈值强对照 | [R4.2专项对照](../modules/W/experiments/r42_comparison.csv)、[R5阈值对照](../modules/W/experiments/r5_threshold_tradeoff.csv)、[尺度与间隔分层](../experiments/f8_difficulty_strata.csv) |
| 5.3.4（3） | 表5-6 STIR时序确认 | [历史全部方法](../modules/B/experiments/historical_all_methods.csv)、[确认次数](../modules/B/experiments/historical_early_counts.json) |
| 5.3.4 | 图5-8 模块真实案例 | [VIS-R2报告](../figures/real_visualization/results/VIS-R2/REPORT.md)、[W当帧增益核验](../figures/real_visualization/results/VIS-R2/w_direct_gain_audit.csv) |
| 5.3.5 | 表5-7 M3OT补充 | [研究者提供的原始表](../experiments/m3ot_supplement/comparison.csv)、[来源与待核验事项](../experiments/m3ot_supplement/README.md) |

本轮不照搬素材库全部实验。保留第一版七张核心表与两幅真实场景图，将检测匹配、关联子指标及错误计数恢复到VT-Tiny-MOT主表（九组完整指标均有统一复评来源）；M3OT保持四项完整共有指标。消融表保留四位小数，主表采用两位小数，增量以原始精度计算。G内部表补回可核验FN计数。对实验设置表采用紧凑分组，将前一轮从方法正文迁出的主要参数移入此表；尚未逐项列出的参数保留于review_notes及冻结实现，不宣称表5-1包含全部程序配置。

增加两段有实证支持的分析：5.3.2运行效率（不是新测速）与5.3.4 AC-WOC固定BG_R底座尺度/间隔分层（不是完整算法对原生N的分层消融）。未增加单独章节或图件。引言后续可据此承诺困难目标分层分析，但只能明确为AC-WOC条件分层，不泛称所有模块均有独立困难分层实验。运行速度为服务器固定片段、3次重复合计900计时帧；在线轨迹与历史冻结MOT等价性未验证，不声称NX实测或硬实时。

## 2. 必须保持的科研口径

- VT-Tiny-MOT：官方测试划分曾用于开发、选模及调参，属于同域开发比较。30段、12,590输入帧、11,995 CLEAR有效评测帧、870 GT轨迹、179,772 GT实例；RGB坐标、冻结RGB-T检测与RGB ReID。原生阈值0.50/0.10/0.60/0.80，15 FPS为跟踪配置；原始track_buffer=60在当前帧率配置下对应30帧失联保留。各跟踪器保留历史各自配置，非等预算重新调参或SOTA排名。
- 完整RAC-MOT相对N：HOTA+1.17308434 pp，DetA+1.05491691 pp，AssA+1.22400729 pp，IDF1+1.78643896 pp，MOTA−0.07509512 pp，FP+3126、FN−2921、IDSW−70。16.59%是IDSW相对降幅，不是百分点。不要将DetA、AssA直接用平均值乘积复算HOTA。
- 三因素完整组合仅R关闭的八组；另列两组含R。G四种条件下降16–25次IDSW；B综合增益最大；W减少FN但增加FP，某些组合IDSW增加。R减少103 FP及6/4 IDSW，增加9/14 FN。组合收益非简单可加。
- G: 第398帧0.378和0.878为预测框与检测框IoU，不是检测与GT IoU；FP对应CLEAR未匹配输出，不能直接推断实际物体类别。W强对照保留0.075/0.05，二者HOTA及IDF1高于Final；W的约束优势主要是误报、身份错误控制。STIR专项仅确认策略的增量验证，恢复数量不是正确恢复次数。
- M3OT：最新研究者提供表独立于历史旧M3OT归档；不覆盖、拼接或用旧数填补。RAC-MOT仅有HOTA/IDF1/MOTA/IDSW，DetA/AssA/FP/FN缺失；新表检测输入、ReID、运行配置、完整评价器输出及选模协议仍待核验。不能将九种配置名称相同写成已核验同批检测输入/参数直接迁移，也不是独立盲测或完整测试集。两段RGB参考车辆验证序列不能作为真实落水人员实验。

## 3. 图件及版面

| 图号 | 原稿图号 | 选片证据 | 归档计划 |
|---|---|---|---|
| 图5-7 | 原图5-10 | J01：DJI_0028_3 GT5 f275–285（0/11→11/11）；J02：DJI_0030_2 GT2 f565–587（6/23→22/23）；J03：DJI_0028_3 GT9 f189–201（均13/13，2次→0次换号，部分其他方法亦无换号） | 沿用第一版真实组合图，拟 rac_mot_figures/06_tracking_comparison.png |
| 图5-8 | 原图5-11 | G：DJI_0030_2 GT2 f408–413，W：DJI_0028_3 GT6 f208，B：DJI_0028_3 GT10 f272–297 | 沿用第一版真实模块组合图，拟 rac_mot_figures/07_module_cases.png |

本轮依据原实验正文及VIS-R2报告/事件表核对案例，未重新生成跟踪画面。正式组合图JPEG/PNG未在第二版图件目录发现；本轮亦未能重新提取第一版PDF的对应页面，故只保留图题与位置，待原件上传后逐项核对具体子图选帧、框、ID及标注，不引用不存在的图像。VIS-R2为PARTIAL，真实图卡原件留在私有环境；图中水面目标不等同已确认落水人员，选片偏重白天场景。图5-6完整跟踪流程图同样仍待归档。

正文目标9–11页（含7表、2图），尚未按学校模板渲染，不能视为实测。表5-2采用8指标宽表，表5-3采用10列组合表，合稿时按实际宽度调整列标题及表格排版，不以删除已验证指标或缩小正文模板字号作为默认压缩手段。

## 4. 后续任务

5.3已获研究者复核通过，5.1与5.4已完成统一重写并归档，后续复核新增两节并统一引用、图表及最终排版。若M3OT原始协议仍未补齐，保留上述限制或在定稿前明确调整补充实验范围；不以本轮正文写作替代原始实验验收。
