# 交付与验收协议

本地新输出根：
```text
VIS-R1/
  preflight.json
  case_selection.csv
  asset_index.csv
  panel_index.csv
  events.csv
  missing_assets.csv
  replay_log.json
  positive/
    V-01/  V-02/  V-03/  V-04/  V-05/
  limitations/
    V-06/
  r7_recovered/
  REPORT.md
  validation.json
  complete.json
```
同一素材可通过相对路径引用，避免复制。每案例至少：原始RGB/IR或明确IR缺失、固定ROI、真实GT与方法输出的原始记录及可编辑坐标标注（JSON/CSV/SVG）、关键帧图卡预览（PNG，建议300dpi）、必要事件及简明中文图注候选。保留全窗口记录和实际对照图像，不要求此阶段生成最终PPT。源照片可无损复制，非授权数据集像素不公开。图中算法名、组别、公式符号按v1.2；正向/局限性分类不改变评价语义。

## 最少索引字段（允许增加）
- case_selection.csv：case_id,figure_id,gallery,sequence,focus_gt,window_start,window_end,selected_frames,arms,selection_status,benefit_type,selection_reason,adverse_context,source_ref。gallery为positive/limitations/candidate，selection_status为selected/rejected/pending/blocked。记录扫描过的未入选案例，不能删掉失败记录。
- asset_index.csv：asset_id,case_id,sequence,mot_frame,source_frame,source_filename,modality,asset_kind,arm,relative_private_path,source_sha256,output_sha256,origin_status,availability。按真实源字段；原件缺失不可标verified。
- panel_index.csv：panel_id,case_id,figure_id,gallery,frame,arm,rgb_asset_id,ir_asset_id,crop_xyxy,overlay_asset_ids,preview_asset_id,focus_id,caption,review_status。
- events.csv：case_id,sequence,frame,arm,gt_id,track_id,det_index,detector_score,clear_status,target_coverage,association_stage,output_iou_gt,detector_iou_gt,selected_iou_det,backup_iou_det,source_ref；无记录留空并注明。可保留原R7事件表作附表。GT覆盖和输出匹配状态分开；同组ID才可解释。全量数值精度保留。
- missing_assets.csv：case_id,required_asset,checked_source,reason,impact,next_action,status。
- replay_log.json：新增运行次数、运行原因/许可、方法、序列、版本、输入输出哈希及等价检查；默认0。
- preflight.json：实际冻结资产核验、原目录保护、图像配对/帧/组别核验及失败项。
- validation.json：逐任务状态、实际素材计数、视觉人工核验结果、源文件未改、文件哈希及缺失项。
- complete.json：batch=VIS-R1, status=VIS_R1_COMPLETE/PARTIAL/BLOCKED, source_commit, plan_commit, task_status, positive_case_count, limitation_case_count, new_tracker_runs, publish_sha256, private_bundle_sha256（存在才填）。不能用空清单标COMPLETE。

## 完成标准
VIS-0原件或核验重建素材齐备；V-01～05各有实证可读的正向案例、同口径对照及可追溯原始图像/框/事件（缺目标数量但有核实结果需解释，必需对照缺失记PARTIAL）；V-06有单独的实际中性与失败/混合素材，主图库无为凑数而加入的普通画面；全部选片和不利帧保留，实际审阅未标为研究者定稿。若缺原图、真实对照、中间日志，按影响标PARTIAL/BLOCKED，不补造。
 
## 回传
在paper_writing分支新增 `paper_writing/figures/real_visualization/results/VIS-R1/`，仅提交经检查脱敏的报告、选片摘要、索引（相对本地标识、哈希）、必要公开来源事件摘要、validation/complete，不上传完整GT/MOT、图像、含数据集像素的图卡、权重、检测/ReID缓存、私有绝对路径或个人敏感内容。源文件和预览整理为本地private_review_bundle.zip，通过获授权的私有渠道交研究者；报告给出实际包哈希与文件清单。许可确认后再另行决定正式图件公开归档。既有实验报告、算法、数值表、方法图与figure_design分支不修改。
