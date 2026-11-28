# T3 相机补偿与长间隔保护消融

Round 3 的七组均使用固定 YOLO11-M RGB–T 检测、RGB ReID、原生 KF 和原生低分阈值 0.10。官方 30 段共 12,590 个输入帧，按已用于开发的 RGB 真值协议评测。下表数值来自 TrackEval `COMBINED_SEQ`。

| 历史组别 | HOTA | DetA | AssA | IDF1 | MOTA | FP | FN | IDSW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 BoT-SORT | 37.8608 | 25.1865 | 58.3658 | 42.4507 | 25.7593 | 13,397 | 119,645 | 422 |
| 仅 B | 38.8450 | 26.0618 | 59.4095 | 44.0596 | 25.6942 | 15,943 | 117,264 | 374 |
| 仅自适应 GMC＋低分双重确认 | 37.9603 | 25.2035 | 58.6180 | 42.6228 | 25.7977 | 13,401 | 119,597 | 397 |
| B＋仅跳过不可靠补偿 | 38.8611 | 26.0750 | 59.4316 | 44.0725 | 25.7026 | 15,981 | 117,228 | 357 |
| B＋完整自适应 GMC，关闭低分双重确认 | 38.8654 | 26.0761 | 59.4454 | 44.0611 | 25.6631 | 16,054 | 117,225 | 358 |
| B＋完整自适应 GMC＋低分双重确认 | 38.8654 | 26.0761 | 59.4453 | 44.0621 | 25.6664 | 16,048 | 117,225 | 358 |
| B＋G 加长间隔重连保护 R | 38.8596 | 26.0733 | 59.4330 | 44.0828 | 25.7220 | 15,945 | 117,234 | 352 |

## 固定其他组件后的增量

百分制指标差值单位为百分点。误报、漏检、换号使用差值计数。

| 条件 | 增量 | ΔHOTA | ΔIDF1 | ΔMOTA | ΔFP | ΔFN | ΔIDSW |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 允许跳过不可靠补偿（W0=0） | `B_skip_only` − `B_early_moderate` | +0.0161 | +0.0129 | +0.0083 | +38 | -36 | -17 |
| 在跳过对照上允许 LightGlue 重估（W0=0） | `B_adaptive_no_dual_low` − `B_skip_only` | +0.0043 | -0.0114 | -0.0395 | +73 | -3 | +1 |
| 在完整自适应 GMC 上加入低分双重确认（W0=0） | `B_early_moderate_dual_low` − `B_adaptive_no_dual_low` | +0.0000 | +0.0010 | +0.0033 | -6 | +0 | +0 |
| 加入长间隔重连保护（W0=0） | `BG_R_low10` − `BG_core` | -0.0058 | +0.0207 | +0.0556 | -103 | +9 | -6 |
| 加入长间隔重连保护（W0=1） | `Final` − `BG_core_W` | +0.0009 | +0.0161 | +0.0517 | -103 | +14 | -4 |

在仅 B 上允许跳过不可靠补偿，换号减少 17 次。再允许 LightGlue 重估，漏检少 3 个，同时误报多 73 个。最后加入低分双重确认减少 6 个误报，漏检与换号持平。两种固定 W0 条件下，长间隔保护 R 均减少 103 个误报，漏检分别增加 9 和 14 个。

# F5 模块的条件增量

B、G、W0 各有四对，只切换当前模块。G 包含自适应 GMC 与低分双重确认。R 的两对固定 B 和 G，单列于图底。F5 展示 HOTA、IDF1 的增量和 FP、FN、IDSW 计数差，未估计统计显著性。

![F5 模块的条件增量](f5_conditional_effects.svg)

[T3 七组数值](t3_arms.csv) · [T3 五组配对增量](t3_contrasts.csv) · [F5 数值源](f5_data.csv) · [F5 PDF](f5_conditional_effects.pdf) · [来源指纹](manifest.json)

## 复现

使用历史 round3 J2 的 `j2_evaluation/metrics/comparison.csv`、R5-A 的 `factorial.csv` 与 `conditional_effects.csv`、R5-B 的 `threshold_tradeoff.csv` 运行同目录 `build.py`。脚本先比对重复组的全精度 TrackEval 数值，再计算配对差值，无需输入图像、真值、缓存或轨迹。

```bash
python build.py --round3 ROUND3_METRICS_CSV --factorial R5A_FACTORIAL_CSV --conditional R5A_CONDITIONAL_CSV \
  --threshold R5B_THRESHOLD_CSV --output NEW_OUTPUT_DIR
```

仅重绘 F5 可直接使用随附数值源。

```bash
python build.py --f5-data f5_data.csv --output NEW_OUTPUT_DIR
```
