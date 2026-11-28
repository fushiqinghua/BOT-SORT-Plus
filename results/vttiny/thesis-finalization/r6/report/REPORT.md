# R6 VT-Tiny-MOT 横向比较

各方法共用固定 RGB-T 检测导出、RGB 坐标、官方真值与 TrackEval。外观编码和相机补偿按各方法声明执行。官方测试集的 30 段、12,590 输入帧和 179,772 个有效 GT 已用于项目开发，表中结果沿用开发集评测口径。
各组使用通过同协议核验的历史轨迹，由本轮 TrackEval 统一重新计分。

## T4 全量跟踪指标

所有分数均来自 `COMBINED_SEQ`。HOTA、DetA、AssA、IDF1、MOTA 为百分制，FP、FN、IDSW 为计数。

| 方法 | ReID | GMC | HOTA | DetA | AssA | IDF1 | MOTA | FP | FN | IDSW |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ByteTrack | 否 | 否 | 36.675 | 25.006 | 55.268 | 40.600 | 24.250 | 15,715 | 119,803 | 659 |
| OC-SORT | 否 | 否 | 33.911 | 21.436 | 54.780 | 36.675 | 23.437 | 7,224 | 129,868 | 546 |
| BoT-SORT (no ReID) | 否 | Native SOF | 37.812 | 25.177 | 58.241 | 42.365 | 25.753 | 13,392 | 119,658 | 425 |
| BoT-SORT (RGB ReID) | Frozen RGB CLIP-VeRi | Native SOF | 37.861 | 25.186 | 58.366 | 42.451 | 25.759 | 13,397 | 119,645 | 422 |
| BG_R (0.10) | Frozen RGB CLIP-VeRi | Frozen adaptive GMC + dual_low | 38.860 | 26.073 | 59.433 | 44.083 | 25.722 | 15,945 | 117,234 | 352 |
| BG_R (0.075) | Frozen RGB CLIP-VeRi | Frozen adaptive GMC + dual_low | 39.162 | 26.357 | 59.716 | 44.594 | 25.712 | 16,875 | 116,307 | 367 |
| BG_R (0.05) | Frozen RGB CLIP-VeRi | Frozen adaptive GMC + dual_low | 39.256 | 26.561 | 59.576 | 44.733 | 25.432 | 18,118 | 115,579 | 355 |
| BG_R + W0 (0.10) | Frozen RGB CLIP-VeRi | Frozen adaptive GMC + dual_low | 39.034 | 26.241 | 59.590 | 44.237 | 25.684 | 16,523 | 116,724 | 352 |

各指标表现最佳的已完成方法依次为 HOTA BG_R (0.05)（39.256）、IDF1 BG_R (0.05)（44.733）、MOTA BoT-SORT (RGB ReID)（25.759）、FP OC-SORT（7,224）、FN BG_R (0.05)（115,579）、IDSW BG_R (0.10)、BG_R + W0 (0.10)（352）。
Final 相对 BoT-SORT (RGB ReID) 的变化为 HOTA +1.173 个百分点、IDF1 +1.786 个百分点、MOTA -0.075 个百分点、FP +3126、FN -2921、IDSW -70。
Final 相对 BG_R (0.05) 的变化为 HOTA -0.222 个百分点、IDF1 -0.496 个百分点、MOTA +0.252 个百分点、FP -1595、FN +1145、IDSW -3。

## 实现与参数来源

| 方法 | 实现来源 | 版本 | 参数来源或实际参数 | 状态 |
| --- | --- | --- | --- | --- |
| ByteTrack | Archived YOLO11-M RGB-T benchmark | BoxMOT 16.0.11 distribution, archived runtime | {"det_thresh": 0.5,"track_thresh": 0.5,"min_conf": 0.1,"match_thresh": 0.8,"track_buffer": 60,"frame_rate": 15} | COMPLETE |
| OC-SORT | Archived YOLO11-M RGB-T benchmark | BoxMOT 16.0.11 distribution, archived runtime | {"det_thresh": 0.5,"min_conf": 0.1,"max_age": 30,"min_hits": 3,"iou_threshold": 0.3,"use_byte": false} | COMPLETE |
| BoT-SORT (no ReID) | Archived YOLO11-M RGB-T benchmark | BoxMOT 16.0.11 distribution, archived runtime | {"det_thresh": 0.5,"track_high_thresh": 0.5,"track_low_thresh": 0.1,"new_track_thresh": 0.6,"match_thresh": 0.8,"track_buffer": 60,"frame_rate": 15,"with_reid": false,"cmc_method": "sof"} | COMPLETE |
| BoT-SORT (RGB ReID) | Archived YOLO11-M RGB-T benchmark | BoxMOT 16.0.11 distribution, archived runtime | {"det_thresh": 0.5,"track_high_thresh": 0.5,"track_low_thresh": 0.1,"new_track_thresh": 0.6,"match_thresh": 0.8,"track_buffer": 60,"frame_rate": 15,"with_reid": true,"cmc_method": "sof","proximity_thresh": 0.5,"appearance_thresh": 0.4,"fuse_first_associate": false} | COMPLETE |
| BG_R (0.10) | Verified R5-B frozen trajectory | BoT-SORT BoxMOT 16.0.11 distribution, archived runtime with fixed B+G_core+R | {"native_config": {"det_thresh": 0.5,"track_high_thresh": 0.5,"track_low_thresh": 0.1,"new_track_thresh": 0.6,"match_thresh": 0.8,"track_buffer": 60,"frame_rate": 15,"with_reid": true,"cmc_method": "sof","proximity_thresh": 0.5,"appearance_thresh": 0.4,"fuse_first_associate": false},"B": {"enabled": true,"min_hits": 3,"window": 5,"min_age": 2,"max_age": 30,"max_cost": 0.65,"ambiguity_margin": 0.1,"geometry_weight": 0.65,"appearance_weight": 0.25,"time_weight": 0.1,"appearance_max_cost": 0.65,"require_appearance": false,"reservation_frames": 5,"output_prediction_frames": 0,"early_evidence": "moderate"},"W0": false,"adaptive_gmc": true,"dual_low": true,"long_gap_reconnect_protection": true} | COMPLETE |
| BG_R (0.075) | Verified R5-B frozen trajectory | BoT-SORT BoxMOT 16.0.11 distribution, archived runtime with fixed B+G_core+R | {"native_config": {"det_thresh": 0.5,"track_high_thresh": 0.5,"track_low_thresh": 0.075,"new_track_thresh": 0.6,"match_thresh": 0.8,"track_buffer": 60,"frame_rate": 15,"with_reid": true,"cmc_method": "sof","proximity_thresh": 0.5,"appearance_thresh": 0.4,"fuse_first_associate": false},"B": {"enabled": true,"min_hits": 3,"window": 5,"min_age": 2,"max_age": 30,"max_cost": 0.65,"ambiguity_margin": 0.1,"geometry_weight": 0.65,"appearance_weight": 0.25,"time_weight": 0.1,"appearance_max_cost": 0.65,"require_appearance": false,"reservation_frames": 5,"output_prediction_frames": 0,"early_evidence": "moderate"},"W0": false,"adaptive_gmc": true,"dual_low": true,"long_gap_reconnect_protection": true} | COMPLETE |
| BG_R (0.05) | Verified R5-B frozen trajectory | BoT-SORT BoxMOT 16.0.11 distribution, archived runtime with fixed B+G_core+R | {"native_config": {"det_thresh": 0.5,"track_high_thresh": 0.5,"track_low_thresh": 0.05,"new_track_thresh": 0.6,"match_thresh": 0.8,"track_buffer": 60,"frame_rate": 15,"with_reid": true,"cmc_method": "sof","proximity_thresh": 0.5,"appearance_thresh": 0.4,"fuse_first_associate": false},"B": {"enabled": true,"min_hits": 3,"window": 5,"min_age": 2,"max_age": 30,"max_cost": 0.65,"ambiguity_margin": 0.1,"geometry_weight": 0.65,"appearance_weight": 0.25,"time_weight": 0.1,"appearance_max_cost": 0.65,"require_appearance": false,"reservation_frames": 5,"output_prediction_frames": 0,"early_evidence": "moderate"},"W0": false,"adaptive_gmc": true,"dual_low": true,"long_gap_reconnect_protection": true} | COMPLETE |
| BG_R + W0 (0.10) | Verified R5-B frozen trajectory | BoT-SORT BoxMOT 16.0.11 distribution, archived runtime with fixed B+G_core+R | {"native_config": {"det_thresh": 0.5,"track_high_thresh": 0.5,"track_low_thresh": 0.1,"new_track_thresh": 0.6,"match_thresh": 0.8,"track_buffer": 60,"frame_rate": 15,"with_reid": true,"cmc_method": "sof","proximity_thresh": 0.5,"appearance_thresh": 0.4,"fuse_first_associate": false},"B": {"enabled": true,"min_hits": 3,"window": 5,"min_age": 2,"max_age": 30,"max_cost": 0.65,"ambiguity_margin": 0.1,"geometry_weight": 0.65,"appearance_weight": 0.25,"time_weight": 0.1,"appearance_max_cost": 0.65,"require_appearance": false,"reservation_frames": 5,"output_prediction_frames": 0,"early_evidence": "moderate"},"W0": true,"adaptive_gmc": true,"dual_low": true,"long_gap_reconnect_protection": true} | COMPLETE |

归档的公开跟踪器运行时为 `BoxMOT 16.0.11; module reports 16.0.10`。

完整的 T4 数据与相对原始 BoT-SORT 的差值见 `t4_comparison.csv` 和 `t4_per_sequence.csv`。

## 历史方法的评测范围

- Deep OC-SORT。Historical association settings selected on the official test sequences
- DeepSORT。Historical association settings selected on the official test sequences
- StrongSORT。Historical association settings selected on the official test sequences
- ImprAsso。Historical association settings selected on the official test sequences

## F8 难度分层

图中覆盖率为 CLEAR 匹配命中数 / 有效 GT 支持数，身份事件为 CLEAR 换号计数。每个分桶共用相同的 GT 帧和全量匹配口径。换号按同一方法内上一次成功匹配的 ID 判定。

- 真值框等效边长。Official valid RGB GT equivalent pixel side sqrt(width × height), evaluated at the current frame.
- 距参考组上次命中的帧数。Frames since the preceding successful CLEAR match of this GT in the fixed reference; use the D1 1–2/3–5/6–10/11–30 boundaries. A previous-frame match has age 1. Separate no-prior-hit, >30 and interrupted valid-GT episodes. This is offline reference match age.
- 相机补偿可靠性。Frozen adaptive-GMC log's background validation of the native warp: >=12 pairs across >=4 cells. Median residual >1 px or p80 >2 px marks unreliable. Inadequate support and initialization have separate bins.
- 相机位移代理。Displacement in RGB pixels between the current GT center and its inverse projection through the same frozen native affine warp. The fixed bands are <=1, (1,4], >4 px. This is an estimated camera-motion proxy, not target motion or ground-truth optical flow.

下表以 BG_R (0.10) 为参考，比较代表性困难分桶。

| 方法 | 分层 | 有效 GT | Δ覆盖率（百分点） | 新增命中 | 丢失命中 | Δ换号 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BG_R (0.05) | 真值框等效边长 <8 | 86,974 | +0.640 | 830 | 273 | -1 |
| BG_R (0.05) | 距参考组上次命中的帧数 11–30 | 6,462 | +3.900 | 298 | 46 | -5 |
| BG_R (0.05) | 相机补偿可靠性 Unreliable | 3,545 | +0.423 | 30 | 15 | +0 |
| BG_R (0.05) | 相机位移代理 >4 | 1,158 | +1.036 | 15 | 3 | +0 |
| BG_R + W0 (0.10) | 真值框等效边长 <8 | 86,974 | +0.258 | 331 | 107 | +0 |
| BG_R + W0 (0.10) | 距参考组上次命中的帧数 11–30 | 6,462 | +0.402 | 39 | 13 | -3 |
| BG_R + W0 (0.10) | 相机补偿可靠性 Unreliable | 3,545 | +0.395 | 14 | 0 | +0 |
| BG_R + W0 (0.10) | 相机位移代理 >4 | 1,158 | +0.345 | 5 | 1 | +0 |

F8 数值源见 `f8_difficulty_strata.csv`，逐序列支持和计数见 `f8_per_sequence.csv.gz`。
