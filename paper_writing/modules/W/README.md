# W：基于可靠历史锚点的受约束弱观测续接

**最终为 W0**，真实 S0 检测更新正式状态；保留原锚点约束和弱续接预算。W1/W2/W3、relaxed_anchor、emit_only、W_old、coast、原生降阈值只作消融或历史对照。本目录 code/ 为冻结源码阅读副本，文件可能改短名，不能从此处直接 import 执行；原路径及 blob 见 [manifest](manifest.json)。完整执行入口见 [公共实现](../common/README.md)。

## 方法详细素材（已归档）
- [02_method_W.md](../../materials/02_method_W.md)：现实问题、D3诊断、W-A独立可靠历史锚点、W-B多重几何及所有权准入、W-C正式弱量测反馈与私有预演、数学推导、伪代码、真实案例、历史评分消融、锚点与反馈消融、原生低阈值强对照、覆盖归因及困难分层；配套 [27张SVG](../../figures/method_W/)。2026-11-29 按用户确认直接归档，非论文正式初稿。W-A/B/C仅为论文内部组织编号，勿与历史W1/W2/W3评分版本混用。第19节给出三模块统一研究逻辑及真实执行顺序。

## 实现入口
- [r41_online.py](code/r41_online.py)：ClosedLoop.finish_before_output、_update_anchors；后置于原生高/低分、B 和正常起轨之后、正式整理前。仅帧首 confirmed active 当前 lost 且无常规匹配；独立 anchor ready、unspent、observed=t−1，与正式预测 IoU≥.5；真实 S0 band 且 .05≤score≤.1；对正式/anchor/适用备用框 IoU≥.5；排除已用/预留与 IoU≥.90近重复，最多5个几何候选组。
- [r31_engine.py](code/r31_engine.py)：evaluate_frame、_decision、_assign；W0 utility=IoU，分数/原检测行号稳定平局处理，按真实框分组一对一及零效用 dummy。W1 增加运动，W2 软外观，W3 相对竞争均为历史试验，不进入主方法。
- [r4_online.py](code/r4_online.py)：Anchor、native_preview、transact；独立 KF 锚点只用常规观测更新，弱观测通过深拷贝预演 re_activate 及原生最终整理，要求原 ID、原外观及其他轨迹输出/列表不变；失败拒绝。提交后 spent；后续连续正常观测重建支持。不新建 ID，不用弱框重建可靠锚点或写入 RGB/B 外观记忆。
- [capture.py](code/capture.py)、[score_features.py](code/score_features.py)：真实在线观察与候选评分支持，诊断计算并非额外的已证实算法贡献。
- [r42_online.py](code/r42_online.py)：仅用于放宽锚点/只输出等消融，不能冒充 W0 新机制；正式状态和额外输出隔离。
- [R4.1 协议](code/wem_r4_1_protocol.json)、[R4.2 协议](code/wem_r4_2_protocol.json)：固定范围、代码 pin 和组别。

## R5-A 独立与组合消融
| 只开启 W | ΔHOTA | ΔIDF1 | ΔMOTA | ΔFP | ΔFN | ΔIDSW |
|---|---:|---:|---:|---:|---:|---:|
| W−N | +0.2402 | +0.2657 | +0.0367 | +664 | −738 | +8 |
| BW−B | +0.1724 | +0.1628 | −0.0245 | +554 | −508 | −2 |
| GW−G | +0.2444 | +0.2845 | +0.0506 | +639 | −739 | +9 |
| BG_core_W−BG_core | +0.1676 | +0.1589 | −0.0339 | +578 | −515 | −2 |

[精确条件增量](experiments/conditional_effects_W.csv)，[R5-A](../../../results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)。R 不在八组内；在 Final 的 BG_R 底座，W 的 ΔHOTA=+0.1743，ΔIDF1=+0.1544，ΔFN=−510，ΔFP=+578，ΔIDSW=0。

## W 内部消融
[R4.1 十组完整结果](experiments/r41_comparison.csv) 与 [组件差值](experiments/r41_component_deltas.csv)，来源 [R4.1](../../../results/vttiny/wem_r4_1/full_20261128/README.md)：W0/W1/W2 输出一致；W3 比 W2 多57 FP、27 FN，HOTA/IDF1下降；不将无增量评分写成创新。
[R4.2 五组完整表](experiments/r42_comparison.csv)、[配对差值](experiments/r42_component_deltas.csv)、[曝光](experiments/r42_exposure.csv)，来源 [R4.2](../../../results/vttiny/wem_r4_2/full_20261128/README.md)。
| 对比 | ΔHOTA | ΔIDF1 | ΔMOTA | ΔFP | ΔFN | ΔIDSW |
|---|---:|---:|---:|---:|---:|---:|
| relaxed_anchor−W0 | −0.0104 | −0.0641 | −0.2019 | +449 | −95 | +9 |
| W0−emit_only | +0.0838 | +0.0567 | −0.0195 | +211 | −176 | 0 |

锚点三项整体消融，放宽组946输出 vs W0 730；同状态多196边、多191提交。emit_only 701输出/0正式更新，其正式状态和原生事件与 BG_off 一致；不能归因为纯 KF 公式。

## 原生低阈值强对照
| BG_R底座 | HOTA | IDF1 | MOTA | FP | FN | IDSW |
|---|---:|---:|---:|---:|---:|---:|
| low10 | 38.8596 | 44.0828 | 25.7220 | 15945 | 117234 | 352 |
| low075 | 39.1617 | 44.5939 | 25.7120 | 16875 | 116307 | 367 |
| low05 | 39.2564 | 44.7332 | 25.4322 | 18118 | 115579 | 355 |
| Final (low10+W0) | 39.0339 | 44.2372 | 25.6842 | 16523 | 116724 | 352 |

[原数值](experiments/r5_threshold_tradeoff.csv)、[差值](experiments/r5_threshold_pairwise.csv)；来源 [R5-B](../../../results/vttiny/thesis-finalization/r5/b-threshold/report/REPORT.md)。四点均为 FP–FN Pareto 工作点，W0 相对 .075/.05 少352/1595 FP、少15/3 IDSW、多417/1145 FN；两者 HOTA/IDF1 均比 W0 高，.075 MOTA 也高。W0 非全指标最优。

## 作用机理与案例
[R5-C 覆盖汇总](experiments/r5_coverage_summary.json)、[新增来源](experiments/r5_gains_by_origin.csv)；[报告](../../../results/vttiny/thesis-finalization/r5/c-attribution/REPORT.md)。W0 对 low10 新增646、丢失136，净增510，632个新增命中保持本组上次匹配 ID；730提交，346当帧匹配/384未匹配。不能把后续同轨迹事件直接因果归因于单次弱框。R6 尺度<16px净增476，参考gap1–2净增376；见 [分层](../../../results/vttiny/thesis-finalization/r6/report/REPORT.md)。[R7](../../../results/vttiny/thesis-finalization/r7/README.md) 正例0327 GT16、0339阈值/锚点、0181反馈反例；图卡原图仅本地，公开事件时间线可读。
