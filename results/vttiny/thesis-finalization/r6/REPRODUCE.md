# R6 复现

横向 T4 和 F8 来自固定 YOLO11-M RGB-T 检测、统一 RGB 坐标和同一 TrackEval 评测。报告记录方法的外观与相机补偿设置、历史参数来源及纳入范围。困难分层按完整序列 CLEAR 匹配后统计。数据源保留每种分层的支持数，可核对相对 0.10 参考组的覆盖与身份事件变化。

## 用公开结果重建报表

从本文档所在目录执行。下列命令解压的是已汇总的 CLEAR 分层计数。生成的分层 CSV 可与 `report/f8_per_sequence.csv.gz` 解压后的表逐行对照。

```sh
gzip -dc strata.json.gz > /path/to/r6-strata.json
python reproduction/report.py --metrics metrics/summary.json --protocol protocol.json \
  --strata /path/to/r6-strata.json --output /path/to/r6-report
```

## 用冻结归档复评

`INTEGRATIONS` 为实验环境的归档根目录，包含历史 RGB-T 基准、R5-A、R5-B 和 R4.2 归档。运行脚本从同一目录取得固定提交 `6451312bf8c96d66291cf3a850d9f1770998331c` 的源码、官方真值和冻结相机记录，使用 Python 3.11 及原运行时依赖。先复评八组，再用同一份轨迹执行困难分层。

```sh
python reproduction/runner.py score --integrations "$INTEGRATIONS" --output "$OUT/r6"
python reproduction/runner.py stratify --integrations "$INTEGRATIONS" --output "$OUT/r6"
```

`score_complete.json` 与 `complete.json` 为原实验的校验凭据。`publication_manifest.json` 记录发布文件的原件与发布版 SHA-256。原始 MOT 轨迹、官方真值、图像和缓存由实验环境提供。
