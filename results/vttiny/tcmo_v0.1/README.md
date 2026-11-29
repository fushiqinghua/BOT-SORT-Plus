# TCMO v0.1 实验结果

统一底座为 `M0 = BG_R + W0`。它包含 B 旧 ID 恢复、自适应 GMC、低分匹配双重确认、长间隔重连保护和 W0 弱框补接。各组冻结融合检测、RGB ReID、GMC 和辅助检测输入，使用 VT-Tiny-MOT 官方 30 段、12,590 帧的 RGB 真值与固定 TrackEval。以下结果按官方测试集开发实验解读。

| 阶段 | 已完成的实验与主要证据 |
| --- | --- |
| R0 只读分析 | [资产、配准与校准](r0_20261128/README.md) · [逐序列补回机会](r0_20261128/opportunity/per_sequence.csv) · [18 例逐帧复核](r0_20261128/cases/REVIEW.md) |
| R1 在线补接 | [M0、仅 RGB、仅红外、双模态](r1_ae15e6ea9c05c31d/report/REPORT.md) · [逐序列结果](r1_ae15e6ea9c05c31d/report/per_sequence.csv) · [DJI_0061_2、DJI_0327_3 错因分析](r1_ae15e6ea9c05c31d/forensics/REVIEW.md) |
| R2 配准与量测噪声 | [A0／A1／A2、M5、M6 全量消融](r2_b8a9a4c273eb69e8/REPORT.md) · [逐序列结果](r2_b8a9a4c273eb69e8/report/per_sequence.csv) · [M5 错因分析](r2_b8a9a4c273eb69e8/forensics/REVIEW.md) |
| M5 有条件写回 | [关键帧验收与全量对比](r2_b8a9a4c273eb69e8/conditional/REPORT.md) · [关键帧表](r2_b8a9a4c273eb69e8/conditional/focus/focus_frames.csv) · [全量逐序列指标](r2_b8a9a4c273eb69e8/conditional/full/per_sequence.csv) |

## 相对共同底座 M0 的全量变化

M0 的 HOTA、IDF1、MOTA 分别为 39.0339、44.2372、25.6842，误报、漏检、换号分别为 16,523、116,724、352。百分比指标的增量以百分点计。

| 组别 | ΔHOTA | ΔIDF1 | ΔMOTA | Δ误报 | Δ漏检 | Δ换号 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A2 | +0.054 | +0.030 | −0.014 | +172 | −160 | +13 |
| M5 | +0.147 | +0.170 | −0.017 | +249 | −221 | +3 |
| M6 | +0.042 | +0.042 | −0.014 | +199 | −167 | −6 |
| M5 有条件写回 | +0.090 | +0.072 | −0.006 | +206 | −191 | −4 |

R1 中，双模态相对仅 RGB 少 40 个漏检，同时多 69 个误报和 9 次换号。R2 的同状态对照将已选辅助框从固定 R 后验替换为自适应 R 后验，全量净多 16 个命中，当帧换号计数相同。M5 后续误报主要出现在原生关联和 B 恢复阶段。写回门控保住了 DJI_0061_2 中 GT101 在第 110、111 帧的原 ID 续接，并把第 104–107 帧该案例的误报从 4 帧减为 2 帧。全量相对 M5 少 43 个误报和 7 次换号，多 30 个漏检。相对 M0，四组均补回部分漏检，HOTA 与 IDF1 小幅上升，误报增加且 MOTA 小幅下降。写回门槛参考已知案例，整体收益按开发实验记录。

[R1、R2 与条件写回复现](repro/README.md) · [归档文件校验](archive_sha256.json) · [原始任务书](../../../docs/botsort_plus/tcmo_v0.1/EXPERIMENT_PLAN.md)
