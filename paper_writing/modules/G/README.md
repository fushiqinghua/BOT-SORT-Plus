# G：基于可靠性评估的自适应相机运动补偿与关联保护

最终 G_core = adaptive GMC + dual_low。R 为 G/B 联合长间隔保护，R5 三因子八组组合中关闭，Final 含 R。原生 KF 不变；不是 IR GMC、图像去模糊、三维运动估计或新 LightGlue 模型。此处为论文阅读快照，不是独立运行包。原始位置与 Git blob 在 [manifest](manifest.json)，集成见 [公共实现](../common/README.md)。

## 方法详细素材（已归档）
- [02_method_G.md](../../materials/02_method_G.md)：现实问题、D2诊断、G1背景留出可靠性评估、G2多候选变换、G3双重几何低分保护、数学公式、伪代码、398/409帧反事实、R的组合边界、消融与效率；配套 [21张SVG](../../figures/method_G/)。2026-11-29 按用户要求直接归档，非论文正式初稿。

## 实现入口
- [frozen_gmc.py](code/frozen_gmc.py)：POLICY、foreground_free、heldout、residual、Matcher；原生像素坐标、前景屏蔽、4×4空间分区、留出 LK 双向光流验证、SuperPoint+LightGlue。
- [gmc_variants.py](code/gmc_variants.py)：Selector.apply、fit_lightglue、qualified。背景支持≥12点/≥4格，原生残差中位数>1px 或 P80>2px 触发；在恒等与重估候选中选择合格最优，改善≥max(0.35px,20%原中位残差)，P80增量≤0.25px，未通过保留原生 SOF。LightGlue 仿射需满足 RANSAC 与尺度/位移约束。
- [camera.py](code/camera.py)：冻结/实时相机流与备用变换，source/权重核验。
- [worker.py](code/worker.py)：warp、guard_low_cost，选 LightGlue 且与备用不同才实施双几何门，两份预测均须 IoU≥0.5。备用为合格恒等，否则原生；不无条件双门。
- [lost_camera_margin.py](code/lost_camera_margin.py)：R，LostCameraMargin.exposed / recovery_pair / high_cost；超过恢复窗口且失联期间暴露于变换改变的 Lost 轨迹更严格重连。与 B/G 组合相关，勿当第四核心创新。
- [reference.json](code/reference.json)：原始冻结策略与来源。

## 独立及组合消融
| R5-A 只开启 G | ΔHOTA | ΔIDF1 | ΔMOTA | ΔFP | ΔFN | ΔIDSW |
|---|---:|---:|---:|---:|---:|---:|
| G−N | +0.0994 | +0.1721 | +0.0384 | +4 | −48 | −25 |
| BG_core−B | +0.0205 | +0.0025 | −0.0278 | +105 | −39 | −16 |
| GW−W | +0.1037 | +0.1908 | +0.0523 | −21 | −49 | −24 |
| BG_core_W−BW | +0.0156 | −0.0013 | −0.0373 | +129 | −46 | −16 |

[精确条件增量](experiments/conditional_effects_G.csv)，[R5-A](../../../results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)。稳定贡献为减少换号，B 已开启后总体收益较小。

## 内部消融与 R
| 比较 | ΔHOTA | ΔIDF1 | ΔFP | ΔFN | ΔIDSW |
|---|---:|---:|---:|---:|---:|
| B_skip_only−B | +0.0161 | +0.0129 | +38 | −36 | −17 |
| B_adaptive_no_dual_low−B_skip_only | +0.0043 | −0.0114 | +73 | −3 | +1 |
| BG_core−B_adaptive_no_dual_low | +0.0000 | +0.0010 | −6 | 0 | 0 |
| BG_R_low10−BG_core | −0.0058 | +0.0207 | −103 | +9 | −6 |
| Final−BG_core_W | +0.0009 | +0.0161 | −103 | +14 | −4 |

[T3 原七组数据](experiments/t3_arms.csv)、[五个条件对比](experiments/t3_contrasts.csv)，来源 [R5-T3/F5](../../../results/vttiny/thesis-finalization/r5/t3-f5/README.md)。保留近零及负向结果。

## 问题定位与机制案例
[D2 逐序列](experiments/D2_frame_effect.csv)，来源 [D2](../../../results/vttiny/iterations/v0.4-motion-blur/README.md)：9675同状态帧中5337减小、4338增大，229帧恶化>1px；B_early_moderate底座，非 G 开关结果。  
[原生/跳过/重估/完整自适应逐序列](experiments/gmc_factorial_by_sequence.csv)，[原报告](../../../results/vttiny/iterations/v0.4-motion-blur/gmc/02-factorial/实验报告.md)；DJI_0109_1 与 DJI_0173_2 为典型场景。  
[DJI_0030_2 单帧干预](experiments/dji0030_single_frame_intervention.csv)，[GMC 第三轮](../../../results/vttiny/iterations/v0.4-motion-blur/gmc/README.md)：398帧 IoU 0.378→0.878引发9帧FP，撤回可消除；409帧撤回使412帧GT2重新换号，双重确认保留原ID且减少9 FP。案例是局部反事实，不是所有海况下因果证明。
