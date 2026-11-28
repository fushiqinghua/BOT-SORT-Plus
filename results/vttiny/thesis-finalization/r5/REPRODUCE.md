# R5 复现

实验使用冻结源码提交 `6451312bf8c96d66291cf3a850d9f1770998331c` 和 TrackEval `12c8791b303e0a0b50f753af204249e622d0281a`。完整实验依赖已有的 R4.1、R4.2、原生 W0、B＋GMC、TrackEval 归档和官方数据。应在可访问这些资源的 Linux 实验环境执行，使用 Python 3.11 和原运行时依赖。服务器自带的连接、上传和运行管理配置按实验环境提供。

## 用公开结果重建表和图

从本文档所在目录执行。指定新的输出目录可保留附带的原始报告版本。

```sh
python a-factorial/reproduction/report.py a-factorial --output /path/to/r5a-report
python b-threshold/reproduction/report.py b-threshold --output /path/to/r5b-report
python d-sensitivity/reproduction/report.py \
  --metrics b-threshold/metrics/summary.json \
  --sensitivity d-sensitivity/sensitivity.json \
  --output /path/to/r5d-report
```

R5-C 的聚合 CSV 和两个重点案例在 [归因报告](c-attribution/REPORT.md) 中索引。案例表是 CLEAR 匹配派生数据，去除了真值、检测与轨迹框坐标。轨迹 ID 在各运行内有效。R5-C 的原完成凭据和各报告的 `*.archive.json` 保留完整实验环境的原件摘要。各批次的 `publication_manifest.json` 校验此处发布的文件。

## 在冻结实验环境执行原实验

`SOURCE` 为上述提交的独立检出，`INTEGRATIONS` 为现有实验归档根目录，`OUT` 为写入目录。保留原归档布局与清单字节，脚本会上机校验路径及 SHA-256。[原生 W0 runner](a-factorial/reproduction/run_native.py)的 SHA-256 与 R5-A 的 `reproduction/native_core.py` 中固定值一致。R5-C 和 R5-D 从同一棵 `INTEGRATIONS` 树取 R5-B 的正式锁定结果，该树需提供原件和原评测审计。公开审计副本可用于重建图表。

```sh
python a-factorial/reproduction/runner.py run --source "$SOURCE" --integrations "$INTEGRATIONS" --output "$OUT/r5a"
python b-threshold/reproduction/runner.py run --source "$SOURCE" --integrations "$INTEGRATIONS" --output "$OUT/r5b"
python c-attribution/reproduction/runner.py extract --integrations "$INTEGRATIONS" --output "$OUT/clear"
python c-attribution/reproduction/runner.py analyze --integrations "$INTEGRATIONS" --output "$OUT/clear" --analysis-output "$OUT/r5c"
python d-sensitivity/reproduction/runner.py --integrations "$INTEGRATIONS" --output "$OUT/r5d" \
  --grouping d-sensitivity/reproduction/grouping_review.json
```

R5-A 从头回放新增的 GW、BG_core_W，并按原 TrackEval 复评八组。R5-B 补跑阈值 0.075，统一复评四组。R5-C 在离线评测进程使用官方 CLEAR 匹配，把逐帧结果按 GT 帧和冻结检测行配对。R5-D 重聚合固定轨迹的逐序列指标，三项具名子集还使用原轨迹直接运行 TrackEval。母视频映射未核实，留一范围为单条序列。
