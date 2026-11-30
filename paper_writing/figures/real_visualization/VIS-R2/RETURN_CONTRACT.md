# VIS-R2 回传、验收与证据合同

## 1. 输出目录

新私有输出根 VIS-R2/（不能覆盖VIS-R1）：
```text
VIS-R2/
  preflight.json
  scene_inventory.csv
  scene_segments.csv
  scene_contact_sheets/
  case_selection.csv
  seed_resolution.csv
  w_direct_gain_audit.csv
  mechanism_evidence.csv
  events.csv
  asset_index.csv
  panel_index.csv
  main_gallery/       # 仅核实主图候选
  supplementary/      # 非水域及重复机制辅助
  limitations/        # 中性/混合/退化/失败
  formal_candidates/  # R1重排及R2正式候选，非定稿
  missing_assets.csv
  replay_requests.csv
  replay_log.json
  review_checklist.csv
  validation.json
  REPORT.md
  complete.json
```
每案例包含真实原件或相对私有引用、原图/ROI、全窗口证据与可编辑标注、真实预览、简明中文图注。新正式候选建议同时保存300dpi PNG与可编辑SVG/PDF（照片栅格嵌入）。主图可见必要不利帧，局限库独立。完整原数据及路径保持私有。

## 2. 最小字段合同

- scene_inventory.csv：sequence,frame_count,representative_mot_frames,scene_type,water_present,scene_change,source_ref,review_method,review_status,missing_reason。30段各一行；未知明确。
- scene_segments.csv：sequence,start_frame,end_frame,scene_type,water_present,focus_area_hint,representative_frames,source_ref,review_status。对变化子段和水域段建立索引。
- case_selection.csv：复用R1字段，新增 source_batch(R1_reuse/R1_relayout/R2_new),event_group_id,task_id,scene_priority(P0/P1/P2/P3/UNKNOWN),focus_location(water_surface/shore/sky/other/unknown),focus_kind(true_target/water_false_output/other_false_output/unknown),target_semantics,semantic_evidence,scope_same_base,mechanism_score,effect_score,visibility_score,diversity_score,grade,final_gallery,review_status。selection_status 包含selected/rejected/blocked/pending；完整扫描策略与拒绝理由保留；主图按event_group_id去重。
- seed_resolution.csv：seed_id,sequence,window,actual_focus_gt,source_verified,visual_review,selected_case_id,status,reason。所有seed均有记录；数值种子不自动标成功。
- w_direct_gain_audit.csv：sequence,mot_frame,gt_id,det_index,source_origin,ref_arm,ref_status,arm,track_id,score,output_iou_gt,w_commit,anchor_ready,focus_location,semantic_status,event_group_id,source_ref,verification_status,missing_reason。追溯R5-C的0028_3六个、0030_2一个W_measurement新增GT命中；未能逐一定位时单列未解析计数及原因，不编造事件行。其他水域新增事件另列。
- mechanism_evidence.csv：case_id,module,arm,field,value,unit,frame,source_ref,source_sha256,verification_status,missing_reason。G实际矩阵、留出残差、点/掩膜、预测与检测IoU、实际关联；W锚点、score、准入/状态写入、匹配和后续；B最后匹配、lost age、短轨迹观测、逐时刻代价与竞争、恢复和后续。实际缺字段空白，不从总量反推。
- events.csv：沿用R1字段，增加 event_group_id,cohort,anchor_status,weak_commit,track_state_before,track_state_after,lost_age,source_sha256,field_availability；缺内部字段留空。GT覆盖与FP输出分开。完整窗口保留在私有包；公开只交必要焦点事件摘要。
- asset_index.csv / panel_index.csv：沿用R1字段，新增 scene_priority,source_batch,event_group_id,render_version,release_authorization；明确真实原件/核验重渲染/新诊断回放/缺失；保持原字节、ROI和实际预测。图卡记录实际图注、组别及复核状态。
- missing_assets.csv / replay_log.json：沿用R1合同；replay_requests.csv含 request_id,task_id,sequence,arm,missing_field,reason,source_commit,config_ref,causal_prefix,expected_equivalence,approval_status。默认未授权、0新增跟踪；若授权后运行，完整记录实际数量和输出等价性。
- review_checklist.csv：case_id,gallery,source_ok,frame_ok,same_roi,same_base,causal_window_ok,adverse_context_kept,identity_color_consistency,scene_confirmed,focus_confirmed,readable_at_print_size,review_method,review_status,review_notes。研究者未看标PENDING；模型辅助不能替代研究者确认。
- validation.json：逐任务状态、30段普查覆盖、各P级/焦点类别数量、候选及选片计数、去重主图事件数、水域焦点事件数及占比（P0/P1/水面FP分列）、独立场景/序列数、G/W/B水域机制数量、源哈希/协议校验、软件测试、视觉检查、缺失、源文件未改、私有包成员SHA256及公开发布检查。
- complete.json：batch=VIS-R2,status=VIS_R2_COMPLETE/PARTIAL/BLOCKED,base_commit,plan_commit,source_commit,task_status,main_case_count,water_focus_case_count,water_focus_ratio,water_positive_count,water_false_output_count,P0_person_count,module_water_case_counts,new_tracker_runs,researcher_review,publish_sha256,private_bundle_sha256（存在才填）。不要用计划数量填实际统计。

## 3. 验收门槛（不是强制画面配额）

R2-01：30段都有实际场景核验或明确缺失记录；若未覆盖全部，不标完整。R2-02：至少展示可信水域覆盖和身份保持各一组（可R1重排），新增候选按事实；强对照存在等优者明确。R2-03：有实际水域G关联/保护案例，至少尝试真实补偿链；缺关键内部证据标PARTIAL，不伪造。R2-04：逐一定位7个归因实例或报告可核验部分与缺口，并力争真正水上目标弱续接正例；无真实水上正例不得标该任务完成。R2-05：实际水面错误链、完整阈值或同底座锚点对照；仅岸边案例为partial。R2-06：实际B关闭/开启及失联前后同一GT身份，有长间隔则给真实长度；仅B_ref提前一帧不足。R2-07：实际竞争及短轨迹证据；缺对照不能将其标完整因果证明。R2-08：两项历史缺口核验；恢复不到则partial及授权请求。R2-09：实际主图候选全部可阅读、来源可追溯、局限独立，并有同窗口完整事件。

总状态 COMPLETE 要求主要P0任务完成、G/W/B各至少1个实证可读的水域机制案例、关键证据齐全、审计通过；可允许推荐数量和70–80%软目标未达到，必须解释；任何实质缺项标PARTIAL，关键源输入不可用标BLOCKED。即使提取完成，正式论文图仍须研究者最终复核，不能标已定稿。未经授权的回放请求不是完成证据。

## 4. 公开回传位置及隐私

提交 `paper_writing/figures/real_visualization/results/VIS-R2/`，只含脱敏REPORT、场景/事件/选片摘要、相对私有标识及文件哈希、missing/replay/validation/complete。所有公开文件须经实际检查，不含私有绝对路径、原始数据集像素、完整GT/MOT、缓存、权重、凭证或个人信息。完整原图、标注、接触表、预览及脚本放本地 private_review_bundle.zip，计算真实SHA256与成员清单，经授权私有渠道交研究者。公开图卡另行授权后再提交；R1已发布预览不等于新素材默认获准公开。不得更改VIS-R1原结果、历史训练/评测、算法或其他分支。
