# 公共集成：三个模块怎样构成真实算法

此处为源码导航与精确阅读副本，不是重新实现、重构或另一个可独立执行的包。原始目录结构、依赖、配置与代码哈希是历史复现依据；严禁从 code/ 副本启动生产/实验。副本改短名仅便于浏览，来源见 [manifest.json](manifest.json)。冻结代码与 R5–R8 归档在本分支均完整继承。

## 已验证方法的配置
N = 原始 BoT-SORT（RGB CLIP-VeRi ReID + native SOF）；B = B_early_moderate；G = adaptive GMC + dual_low；W = W0；R = evidence_both 的额外长间隔重连保护（非纯 G）。BG_core = B+G；BG_R = B+G+R；Final = BG_R+W0，原生 low=0.10。
主前端固定 YOLO11-M RGB-T 融合检测；跟踪 RGB 坐标，独立热红外不进入 G/B/W。原生 track_high_thresh=.5、track_low_thresh=.1、new_track_thresh=.6、match_thresh=.8、track_buffer=60、frame_rate=15（实际失联 buffer 按原实现为30帧）、proximity_thresh=.5、appearance_thresh=.4、fuse_first_associate=false。BoxMOT 16.0.11 发行包，模块报告16.0.10；源码哈希按原 adapter pin。不是全模态 ReID，也没有 TCMO。

## 真实执行顺序
1. RGB-T 主检测结果与 RGB ReID 特征按原检测行对齐。
2. 帧首轨迹分离，原 KF 预测；原生 SOF 以及 G 的可靠性候选选择；对 pool/unconfirmed 施加选定仿射，保留适用的备用几何。保存各时刻真实预测供 B。
3. 原生高分关联（适用 R 的 Lost 保护），原生低分关联（适用 G 的双几何门）；处理 unconfirmed。
4. B 从 residual low 与剩余高分候选构建无公开ID的短轨迹，按时序证据恢复旧ID；保留候选使用权，正常高分起轨继续执行。
5. W 在正式 _prepare_output 之前的固定 hook 中，处理帧首已确认、当前仍 lost 的合格轨迹；仅接纳实际缓存 S0 真实弱框，一对一、独立锚点、有限预算；对私有副本预演再提交，保护其他原生/B 输出。保留原 ID，不写外观。
6. 原生轨迹状态整理与输出记录、清理；下一帧继承状态。
功能层次 G→W→B 不代表代码顺序，实际 B 优先 W。最终不启用 A/C2/预测外推、W1–W3、TCMO。

## 源码与边界
| 文件 | 需要查阅的内容 |
|---|---|
| [native_adapter.py](code/native_adapter.py) | 原始 BoxMOT pin、RGB 特征、外观记忆、原生 cost 与关联 |
| [adapter_v2.py](code/adapter_v2.py) | update_v2，原生阶段、B候选/恢复/起轨，_update_track_states/_prepare_output/_record_output |
| [config.py](code/config.py) / [types.py](code/types.py) / [assignment.py](code/assignment.py) | 配置默认、观察/预测结构、一对一拒绝 |
| [joint_common.py](code/joint_common.py) | G/B/R 实际组别冻结配置 |
| [r41_batch.py](code/r41_batch.py) / [r41_assets.py](code/r41_assets.py) | 真实 hook 注入、输入校验、预测与 GT 分离、评测 |
| [run_wem_r41.py](code/run_wem_r41.py) / [run_wem_r42.py](code/run_wem_r42.py) | 历史闭环入口；R4.2 非额外最终模块 |
| [r5_native_core.py](code/r5_native_core.py) / [r5_runner.py](code/r5_runner.py) | R5 新组合真实实现与完整等价性回放 |
| [evaluate_botsort_plus.py](code/evaluate_botsort_plus.py) | 冻结 TrackEval 入口 |
| [r8_replay.py](code/r8_replay.py) / [r8_live.py](code/r8_live.py) | R8 实际计时脚本副本，缓存与在线边界不同 |

各模块源码：[G](../G/README.md)、[W](../W/README.md)、[B](../B/README.md)。原始实际运行的入口与命令优先读取 [R5 复现手册](../../../results/vttiny/thesis-finalization/r5/REPRODUCE.md)、[R6 复现](../../../results/vttiny/thesis-finalization/r6/REPRODUCE.md)、[R8](../../../results/vttiny/thesis-finalization/r8/README.md)。R5 源实验固定 6451312，公开结果 fb3f696，写作分支由 c739cc8 创建；本目录不改变任何生产源码。私有检测/图像/特征/权重/MOT/GT等需在本机恢复，不宣称新分支已经重新跑通。
