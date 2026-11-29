# 03 实验分析

## R6-Extended 评测口径

在 VT-Tiny-MOT 官方测试集 30 段上复评 12 个历史配置，每组 12,590 个输入帧，共用固定的 YOLO11-M RGB-T 检测、官方 RGB 标注和同一版本 TrackEval。启用外观关联的方法复用原 RGB CLIP-VeRi 缓存。将七类目标合并评估，百分制指标采用 TrackEval `COMBINED_SEQ` 联合汇总。360 份轨迹均来自历史归档，新增跟踪运行数为 0。372 条记录的 2,976 项指标与冻结历史结果逐项核对通过。[运行协议](../../results/vttiny/thesis-finalization/r6-extended/protocol.json) · [完成回执](../../results/vttiny/thesis-finalization/r6-extended/complete.json) · [指标审计](../../results/vttiny/thesis-finalization/r6-extended/metric_audit.json)

官方测试集曾用于历史选模和关联阈值选择，各跟踪器的历史参数搜索预算也有差异。因此，本表采用**同域开发集比较**口径。表中排名仅适用于这批冻结实现和共同输入，独立海试泛化仍待验证。[历史参数选择](../../results/vttiny/rgb_reid_calibration/selection.json) · [R6-Extended 实验说明](../experiments/r6_extended/README.md)

## 九组横向主表

主表由八个跟踪器配置和 Final 构成。StrongSORT 采用在线配置，DeepSORT 使用官方核心和历史适配器，ImprAsso 使用历史适配器。原版对照为带 RGB ReID 的 BoT-SORT。Final 采用 `BG_R + W0`，即 B 旧 ID 恢复、自适应 GMC 与低分匹配双重确认、长间隔重连保护，以及 W0 弱框补接，原生低分阈值为 0.10。粗体标出本表各项最优。[九组全精度主表](../../results/vttiny/thesis-finalization/r6-extended/report/t4_extended_main9.csv) · [12 组数据](../../results/vttiny/thesis-finalization/r6-extended/report/t4_extended_all12.csv)

| 方法 | HOTA ↑ | DetA ↑ | AssA ↑ | IDF1 ↑ | MOTA ↑ | FP ↓ | FN ↓ | IDSW ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSORT | 34.7304 | 23.1092 | 53.5386 | 38.0921 | 23.7857 | 11,250 | 125,063 | 699 |
| StrongSORT（在线） | 34.0290 | 20.8628 | 56.5168 | 36.9732 | 23.3774 | **5,743** | 131,323 | 680 |
| ByteTrack | 36.6747 | 25.0059 | 55.2684 | 40.5996 | 24.2502 | 15,715 | 119,803 | 659 |
| OC-SORT | 33.9111 | 21.4362 | 54.7803 | 36.6754 | 23.4375 | 7,224 | 129,868 | 546 |
| Deep OC-SORT | 34.6087 | 21.7460 | 56.2286 | 38.0667 | 23.8330 | 7,398 | 129,107 | 422 |
| ImprAsso | 35.4868 | 25.5490 | 51.0577 | 37.0541 | 25.2631 | 14,182 | 118,672 | 1,502 |
| BoT-SORT（无 ReID） | 37.8120 | 25.1772 | 58.2414 | 42.3645 | 25.7532 | 13,392 | 119,658 | 425 |
| BoT-SORT（RGB ReID） | 37.8608 | 25.1865 | 58.3658 | 42.4507 | **25.7593** | 13,397 | 119,645 | 422 |
| Final（BG_R＋W0） | **39.0339** | **26.2414** | **59.5899** | **44.2372** | 25.6842 | 16,523 | **116,724** | **352** |

**相对原版 BoT-SORT，Final 提高了跟踪覆盖和关联准确性。** HOTA、DetA、AssA 和 IDF1 分别提高 **1.1731、1.0549、1.2240 和 1.7864 个百分点**，全量少 **2,921 个漏检、70 次换号**。该差值是 B、G、R、W0 组合的整体结果。[Final 逐方法配对差值](../../results/vttiny/thesis-finalization/r6-extended/report/final_pairwise.csv)

**代价是多 3,126 个误报，MOTA 下降 0.0751 个百分点。** MOTA 将误报、漏检和换号都计入误差。Final 少掉的漏检和换号合计 2,991 个，新增误报使三项错误总数净增 135。正文应同时呈现覆盖与身份收益和这项误报代价。[复评报告](../../results/vttiny/thesis-finalization/r6-extended/report/REPORT.md)

## 阈值强对照与 Final 的定型依据

阈值组统一使用 `BG_R`，分别把原生低分阈值设为 0.10、0.075 和 0.05。Final 在 0.10 上额外启用 W0。这一对照用于衡量弱框补接的收益与代价，单列于横向主表之外。[阈值强对照全精度表](../../results/vttiny/thesis-finalization/r6-extended/report/threshold_controls4.csv)

| 组别 | HOTA ↑ | DetA ↑ | AssA ↑ | IDF1 ↑ | MOTA ↑ | FP ↓ | FN ↓ | IDSW ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BG_R（0.10） | 38.8596 | 26.0733 | 59.4330 | 44.0828 | **25.7220** | **15,945** | 117,234 | **352** |
| BG_R（0.075） | 39.1617 | 26.3569 | **59.7163** | 44.5939 | 25.7120 | 16,875 | 116,307 | 367 |
| BG_R（0.05） | **39.2564** | **26.5610** | 59.5758 | **44.7332** | 25.4322 | 18,118 | **115,579** | 355 |
| Final（0.10＋W0） | 39.0339 | 26.2414 | 59.5899 | 44.2372 | 25.6842 | 16,523 | 116,724 | **352** |

下表为 Final 减各对照组，百分比指标的差值单位为百分点，计数按实际数量相减。

| 对照 | ΔHOTA | ΔIDF1 | ΔMOTA | ΔFP | ΔFN | ΔIDSW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BG_R（0.10） | +0.1743 | +0.1544 | −0.0378 | +578 | −510 | 0 |
| BG_R（0.075） | −0.1278 | −0.3567 | −0.0278 | −352 | +417 | −15 |
| BG_R（0.05） | −0.2224 | −0.4960 | +0.2520 | −1,595 | +1,145 | −3 |

**保留 Final 是对误报、漏检与身份连续性的取舍。** 两个降阈值组覆盖更多真值，HOTA 和 IDF1 均高于 Final，0.075 的 MOTA 也高 0.0278 个百分点。Final 在原生 0.10 下净补回 510 个真值帧，与基准组的换号总数相同。相对 0.075 和 0.05，Final 分别少 352 和 1,595 个误报、少 15 和 3 次换号，同时分别多 417 和 1,145 个漏检。这是选用 Final 作为论文方法配置的实测取舍。[阈值对照](../../results/vttiny/thesis-finalization/r6-extended/report/threshold_controls4.csv) · [W0 设计与消融](02_method_W.md#135-r5-b-原生低阈值强对照)

W0 将弱量测反馈限制在帧首活跃且已确认、当前常规关联失败的轨迹上，并检查历史锚点、几何与检测框归属。R5-C 的 DJI_0339_2 中，四组都命中 411 个真值实例，0.075 和 0.05 分别有 1,363 和 1,507 个误报，Final 有 1,172 个。另一段 DJI_0327_3 中，GT16 从第 230 帧起在 Final 中以原 ID 连续命中 7 帧，两个降阈值组到第 232、233 帧才分别经 B 恢复。Final 的这条轨迹在第 228、229 帧也各有一个误报。[逐帧覆盖与误报归因](../../results/vttiny/thesis-finalization/r5/c-attribution/REPORT.md)

换号差异会随序列构成变化。去掉 DJI_0327_3 后重新聚合，Final 相对 0.05 仍少 1,353 个误报，但多 2 次换号。现有实验证据支持在这一开发集上报告 Final 的误报与覆盖取舍。实际救援中漏检和误报的相对成本还没有独立量化，应用决策需要考虑任务代价。[逐序列敏感性](../../results/vttiny/thesis-finalization/r5/d-sensitivity/report/REPORT.md) · [R6-Extended 逐序列指标](../../results/vttiny/thesis-finalization/r6-extended/report/t4_extended_per_sequence.csv)
