# B：基于尺度感知与短轨迹时序证据的失联身份恢复

**最终选用 B_early_moderate**，不是 B_ref、B_confirmed_early、early_motion2、C2 或弱起轨 A。此目录为论文阅读整理，不替代原代码、不能单独作为运行包。code/ 是下列冻结源码的逐字节副本（以 Git blob 校验），实验表源文件同理；原代码依赖、运行入口见 [公共集成](../common/README.md)。来源见 [manifest](manifest.json)。

## 方法详细素材（已复核）
- [02_method_B.md](../../materials/02_method_B.md)：现实问题、科学问题、尺度感知几何、候选短轨迹、同帧多时刻验证、提前恢复、双向竞争、正式状态更新、伪代码、真实案例和证据索引；配套 [18 张 SVG](../../figures/method_B/)。2026-11-29 经用户复核后归档，非论文正式初稿。

## 实现入口
- [recovery.py](code/recovery.py)：RecoveryConfig / RecoveryMatcher._pair / match，最近5帧的因果候选历史、逐时刻预测、几何和有效外观、恢复年龄、行列竞争、保留候选、拒绝与一对一。
- [candidates.py](code/candidates.py)：CandidatePool / Candidate，维护不具公开ID的残余检测短轨迹；不把 A 的弱新生当作 B。
- [geometry.py](code/geometry.py)：GeometryConfig / geometry_cost；尺度感知 IoU、中心、尺寸，协方差仅扩展有界搜索门。
- [appearance.py](code/appearance.py)：MemoryBank、appearance_distance；当前最终配置 RGB-only，非 IR ReID。
- [B_early_moderate.json](code/B_early_moderate.json)：实际配置开关。其余默认参数来自原配置 dataclass；B 窗口5、常规3次观测、连续2帧且均有外观证据、最差几何≤0.42/外观≤0.55可提前恢复；年龄2–30、成本<0.65、竞争0.10、候选保留5帧。原生关联优先，恢复通过当前真实检测 re_activate 原ID，不回填缺失输出。

## 主要实验结果（差值为百分点或计数）
| R5-A 只开启 B | ΔHOTA | ΔIDF1 | ΔMOTA | ΔFP | ΔFN | ΔIDSW |
|---|---:|---:|---:|---:|---:|---:|
| B−N | +0.9841 | +1.6089 | −0.0651 | +2546 | −2381 | −48 |
| BG_core−G | +0.9051 | +1.4393 | −0.1313 | +2647 | −2372 | −39 |
| BW−W | +0.9163 | +1.5059 | −0.1263 | +2436 | −2151 | −58 |
| BG_core_W−GW | +0.8283 | +1.3138 | −0.2158 | +2586 | −2148 | −50 |

[精确条件增量](experiments/conditional_effects_B.csv)，来源 [R5-A](../../../results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)。注意此处 R 关闭；B 是整体收益主体，同时增加 FP。

## 内部消融与问题定位
- [历史25组原表](experiments/historical_all_methods.csv)、[提前恢复计数](experiments/historical_early_counts.json)，来源 [03-b-recovery](../../../results/vttiny/iterations/v0.3-c2-identity/03-b-recovery/README.md)。B_ref vs early_moderate（HOTA 38.7270→38.8450，IDF1 43.8617→44.0596；FN 117482→117264，FP 15753→15943，IDSW381→374）；early_moderate 的二帧恢复301次。confirmed_early/预测外推/C2是历史对照，不是最终组成。
- [D1 预测/检测误差](experiments/D1_paired_by_group.csv)、[D3 后续保持](experiments/D3_recovery_windows.csv)；来源 [v0.4 D1/D3](../../../results/vttiny/iterations/v0.4-motion-blur/README.md)，基底 B_early_moderate。11–30帧配对预测误差14.157px，检测0.818px；935次恢复端点同GT302、异GT26、未知607。287个可观察10帧窗口中77个全程保持原ID；210首次中断中188缺满足几何与分数的检测。不是 Final 恢复统计，不将未知判为误报。
- 三个模块都使用 RGB-T 前端，但 B 不直接读 IR。完整证据见 [引言素材](../../materials/01_introduction.md) 与 [实验总览](../../experiments/README.md)。

方法详细推导已整理至上述 02-B 素材；正式论文正文留待后续写作阶段。
