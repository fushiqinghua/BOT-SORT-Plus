# 模块 W：基于可靠历史锚点的受约束弱观测续接

> **海上落水目标跟踪 · 毕业论文研究素材 02-W**  
> **用途**：方法理解、后续论文写作、答辩准备；不是论文正式初稿。  
> **依据**：`paper_writing` 分支已有引言、W 模块冻结源码、D3 检测可用性诊断、R4.1/R4.2、R5–R8 原始归档及已确认的对话解读。  
> **最终实现**：W0；使用真实 S0 弱检测对正式轨迹进行受约束的量测反馈。W1/W2/W3、W_old、coast、relaxed_anchor、emit_only、原生降阈值仅作历史探索或消融。  
> **整理日期**：2026-11-29。按用户要求直接归档，不改变算法、不重新开展实验。

## 00 阅读导览与版本口径

**核心思想：利用独立于弱观测直接反馈的可靠历史锚点，对原生检测关联范围之外的弱观测进行选择性接纳与受约束状态更新，在改善目标跟踪连续性的同时限制错误观测的累积传播。**

原始 BoT-SORT 已经具备高低分两阶段关联。W0 不是首次利用低置信度检测，也不是直接将原生低分门限降低至0.05。它在原生关联、B恢复和正常起轨后，针对帧首确认活跃但当前常规关联失败的轨迹，引入仅由常规真实观测维护的独立 KF 锚点，检查其成熟度、新鲜性与一次续接授权；对真实 S0 检测实施多重几何与所有权约束，完成一对一指派；最后经原生整理预演后，将通过验证的弱量测写入正式状态，保留原有 ID 与外观记忆。

| 阅读内容 | 对应章节 | 主要用途 |
|---|---|---|
| 研究定位、现实问题、基线失效 | §1–3 | 说明海上检测响应退化、短时失配及错误反馈问题 |
| 总体架构 | §4 | 从历史授权、准入到闭环反馈理解完整机制 |
| 独立历史锚点 | §5 | 状态表示、初始化、传播、成熟、预算及重建 |
| 弱观测准入与关联 | §6–7 | 轨迹资格、双状态几何、G协同、所有权与一对一匹配 |
| 正式反馈及事务式预演 | §8–9 | 原生KF真实量测、身份与其他输出保护 |
| 伪代码、计算实例及参数 | §10 | 对应实际代码的运行过程 |
| 真实正反案例 | §11 | 正式反馈、持续误报、锚点成熟度与反馈代价 |
| 历史评分探索及专项消融 | §12–13 | W0选择依据、锚点/反馈消融、阈值强对照 |
| 作用机理归因与分层 | §14 | 候选曝光、覆盖与原ID、困难目标收益和证据边界 |
| 论文组织与索引 | §15–18 | 供正式写作、制图、复现与交接 |
| 三模块集成 | §19 | 统一B/G/W研究逻辑与实际执行顺序 |

### 00.1 冻结版本与实验协议

- 写作分支：[paper_writing](https://github.com/fushiqinghua/BOT-SORT-Plus/tree/paper_writing)，由 `research/vttiny-thesis-finalization` 的 `c739cc84a37d9073219d6bebd0e2f8b0afb023d2` 冻结派生。本轮归档前提交 `5c3aa11ffd7e9b1f7fd84fce22d053cf862390d1` 已包含完整 B/G 方法素材。
- 证据冻结提交：[fb3f6967d010633af95fd3bf6ac14b86bc30e0fb](https://github.com/fushiqinghua/BOT-SORT-Plus/commit/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb)；R5–R8 历史执行代码源提交 `6451312bf8c96d66291cf3a850d9f1770998331c`。W阅读快照的原路径、Git blob与协议见 [W/manifest.json](../modules/W/manifest.json)。不从缩短文件名后的阅读副本直接运行实验。
- N = 原生 BoT-SORT + RGB ReID + native SOF；B = `B_early_moderate`；G = adaptive GMC + `dual_low`；W = W0；R = G/B联合长间隔重连保护；Final = B+G+R+W0，原生 low=.10。
- R5-A 八组全因子实验关闭R，`BG_core` 与 `BG_core_W` 均不含R。历史 R4.1/R4.2 中的 BG 底座为 `evidence_both`，即 BG_R；不能将历史 BG 与 BG_core 混用。
- 固定前端：YOLO11-M RGB-T 融合检测，冻结 RGB CLIP-VeRi ReID 特征；跟踪、几何和评价采用 RGB 坐标。G/B/W 后端没有独立热红外 ReID；最终 W0 不额外提取 S0 RGB 外观特征，也不写入弱观测外观。
- 主要实验：VT-Tiny-MOT 官方测试划分，30段、12,590输入帧、179,772有效RGB GT实例帧；TrackEval `COMBINED_SEQ`，全类别 pooled。HOTA、DetA、AssA、IDF1、MOTA 为百分制，差值为百分点；FP、FN、IDSW 为计数。R5-B 的 CLEAR 计11,995评测帧，不能与12,590输入帧混为一谈。
- 原生 high=.50、low=.10、new_track=.60、match=.80；track_buffer=60、frame_rate=15（实际原生Lost buffer为30帧）。这些是固定协议，不是本轮选择的新门限。
- 官方测试划分已参与开发、规则选择和错因分析，不是独立盲测。海上落水场景是真实研究动机；公共无人机数据的实证不能直接等价于不同真实海况中的泛化能力。

### 00.2 图表及证据标识

沿用 [01_introduction.md](01_introduction.md) 中 E03、E06、E08–E12、E15、E16 证据编号，并与 [02_method_B.md](02_method_B.md)、[02_method_G.md](02_method_G.md) 保持一致的图文组织。W-01～W-27 为本素材临时图号，配套 SVG 存于 `../figures/method_W/`，均可编辑。明确区分原理示意、数学示例、真实归档数据重绘、历史原图卡。R7 公开真实事件时间线及数据可读，原始裁剪图卡、完整 GT/MOT、权重和缓存保留于本地实验环境。

---

## 1. 模块 W 的研究定位

### 1.1 三模块的功能层次

![W研究定位](../figures/method_W/W01_module_position.svg)

**图 W-01　三模块研究定位（原理示意）。** G 解决空间状态一致性；W 解决退化观测的短时连续利用；B 解决失联后的身份一致性。功能层次不代表代码执行顺序。

| 模块 | 核心科学问题 | 主要作用 |
|---|---|---|
| G | 当前空间预测是否可信？ | 可靠性驱动的相机运动补偿与关联保护 |
| W | 当前弱观测能否被可信利用？ | 独立历史锚点约束下的弱量测准入及闭环反馈 |
| B | 重新出现的目标属于哪个旧身份？ | 尺度感知短轨迹、多时刻身份验证与旧ID重激活 |

W 位于观测更新层，G 的预测和备用几何可以为其提供空间参考；W 对正式状态的持续维护又会改变后续 B 的恢复需求及候选分布。

### 1.2 W 与 B 的机制区别

| 比较维度 | W0 | B_early_moderate |
|---|---|---|
| 研究重点 | 尽量避免当前短时观测失配进一步发展为长时间断裂 | 已失联目标的旧身份恢复 |
| 轨迹资格 | 帧首确认活跃、当帧新Lost且无常规接受事件 | 满足恢复年龄及联合证据要求的Lost轨迹 |
| 观测来源 | 原生低分下限之外的真实S0 | 原生匹配后剩余的高分、低分真实检测 |
| 历史依据 | 仅常规观测直接更新的独立KF锚点 | 历史同帧预测、RGB恢复记忆与候选短轨迹 |
| 决策粒度 | 当前弱观测与合格旧轨迹的配对 | 多时刻候选短轨迹与旧身份的配对 |
| 外观证据 | 最终W0不进行额外RGB弱框评分、不写外观 | 可用RGB外观比较及冲突拒绝 |
| 反馈限制 | 成熟锚点每周期一次W授权，后续连续常规观测重建 | 满足时序验证、竞争及拒绝式关联后恢复 |

从功能角度，W 尽可能维持轨迹连续性，B 重新建立已经发生的身份连续性。但实际代码调度为 G/原生关联 → B及正常起轨 → W → 正式输出。W 不撤回已经成立的原生或 B 关联，也不抢占 B 当前预留候选。W 能独立在 N、G 底座运行，B 并非其必要前置模块。

---

## 2. 现实难题与基线失效机理

### 2.1 检测响应的间歇性退化

无人机高空观测中的落水人员可能仅有少量可见像素，部分时刻只能观察到头部、肩部或救生衣；物理目标持续存在不意味着每一帧都具有稳定检测置信度。

| 现实因素 | 对检测观测的影响 | 对跟踪的影响 |
|---|---|---|
| 波浪起伏、部分浸没、水花遮挡 | 可见区域缩小、间歇出现 | 置信度下降、观测失配 |
| 海面反光、泡沫及动态纹理 | 目标背景对比度降低、伪响应 | 真实弱框与干扰混杂 |
| 高空、小尺度目标 | 像素支持不足 | 分数、框定位容易波动 |
| 运动模糊、姿态变化 | 局部结构与外观退化 | 检测响应及关联证据减弱 |
| 无人机视角变化 | 投影尺度、形态变化 | 观测质量随时间变化 |

![间歇性检测响应](../figures/method_W/W02_score_degradation.svg)

**图 W-02　检测响应间歇性退化（场景与分数教学示例）。** 示例目标连续分数为0.71、0.56、0.07、0.24、0.62；中间一帧真实目标仍存在，但已跌出原生关联范围。图中海面、目标及检测分数均非真实海试数据。

研究动机：**检测分数不足，不必然意味着目标已经消失；但低分框的存在同样不能证明它就是可靠的真实目标观测。**

### 2.2 原生高低分关联的覆盖范围

ByteTrack、BoT-SORT 已使用低分检测，因此“利用低分框”本身不是 W 的创新。设当前真实缓存检测集合：

$$
\mathcal D_t=\{d_{j,t}=(b_{j,t},s_{j,t},j)\},
$$

其中 $b_{j,t}$ 为原始边界框，$s_{j,t}$ 为检测分数，$j$ 为原检测行号。

按冻结原生分带：

$$
\mathcal D_t^H=\{d_{j,t}\in\mathcal D_t:s_{j,t}>0.50\},
$$

$$
\mathcal D_t^L=\{d_{j,t}\in\mathcal D_t:0.10<s_{j,t}<0.50\}.
$$

W0 关注原生低分下限之外仍真实存在的弱框：

$$
\boxed{
\mathcal D_t^{S0,W}
=\{d_{j,t}\in\mathcal D_t:
\operatorname{band}(d_{j,t})=S0,\quad
0.05\le s_{j,t}\le0.10\}.
}
$$

S0 为实际代码中的分带标签：原生 low=.10 时，分数不高于 low 的行进入 S0 类别，W 再检查下限.05。原生 high=.50 的恰好等值行被单独标记为 `high_equal_excluded`，不是 S0。公式按配置的数值阈值表达，实际判断使用缓存 float32 转换后的分数与原生分带条件，不对日志中四舍五入后的显示值重新分带。

![检测分带](../figures/method_W/W03_score_bands.svg)

**图 W-03　原生分带与W0额外观测来源（机制示意）。** W0 保持原生高、低分门限，不将S0整体并入原生低分关联；原生及B处理优先。图中区间宽度仅供示意。

每次W续接均能对应原始检测行，检测框与分数在缓存中可追溯。W 不重新生成检测、不以预测框假装真实量测，也不使用未来帧。完全没有可用检测的场景无法通过该机制直接解决。

### 2.3 一次短时失配如何影响后续覆盖？

假设上一帧 $t-1$ 目标为确认活跃轨迹。当帧 $t$ 检测分数降至0.07，原生关联无法使用该行，未匹配轨迹转入Lost。下一帧即使分数已恢复至0.24，原生第二阶段也只允许第一阶段未匹配且仍为Tracked的轨迹参加。此前的状态转移可能使后续可用的原生低分检测也无法继续接上旧轨迹。

![短时失配状态传播](../figures/method_W/W04_lifecycle_gap.svg)

**图 W-04　一次分数退化可能造成后续关联中断（教学示例）。** 假设其他高分或B恢复路径未出现，W的锚点、几何与提交条件均成立，正式弱量测重激活可以维持下一帧原生低分关联资格。

| 时刻 | 检测分数（示例） | 关闭W | 允许一次W续接 |
|---|---:|---|---|
| t−1 | 0.56 | Tracked | Tracked |
| t | 0.07 | 新Lost | 真实弱量测重激活 |
| t+1 | 0.24 | 原生低分不接历史Lost | 有机会正常低分续接 |
| t+2 | 0.31 | 继续等待其他恢复路径 | 有机会继续跟踪 |

因此，弱观测利用的目标不仅是增加一帧输出，更重要的是通过受约束的真实量测反馈维持正式状态及后续关联条件。

---

## 3. 真实错因诊断与科学问题

### 3.1 D3：B 恢复后仍出现跟踪中断

此前 D3 针对历史 `B_early_moderate` 进行了恢复后稳定性诊断。935次显式B恢复中，端点同GT、窗口完整可观察事件的后续保持统计如下：

| 恢复后窗口 | 完整可观察事件 | 全程保持原ID | 比例 |
|---|---:|---:|---:|
| 3帧 | 295 | 154 | 52.2% |
| 5帧 | 292 | 122 | 41.8% |
| 10帧 | 287 | 77 | 26.8% |

在10帧窗口中，287−77=210个事件出现首次中断。进一步按当帧真实检测是否可用进行归因：

![D3检测可用性](../figures/method_W/W05_d3_detection_availability.svg)

**图 W-05　恢复后首次中断的检测可用性（E03，真实统计重绘）。** 188/210次缺少满足几何与分数要求的可用检测，其中89次已经有足够重叠的框，但检测分数不在原跟踪可用区间。

| 首次中断的错因 | 数量 | 对W研究的意义 |
|---|---:|---|
| 当帧存在检测行，但没有与目标IoU≥0.5的框 | 95 | 定位不合格，W不能保证修复 |
| 已有足够重叠的框，但分数不在跟踪可用区间 | 89 | 已存在但未充分利用的观测证据 |
| 当帧没有检测行 | 4 | W无真实量测可用 |
| 存在符合几何与分数要求的检测 | 22 | 可继续检查关联与状态变化 |
| 合计 | 210 | — |

188次占89.5%，89次占42.4%。后一类说明部分中断与观测准入不足有关，而不仅仅是检测器未产生目标框。不能将89个事件直接等价为89个W0可补回事件：W0只接纳真实S0的.05–.10分带、合格短时轨迹，还需通过锚点、几何与所有权等验证。

证据：[E03 · D3 原始诊断](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)、[B方法素材](02_method_B.md)。该实验为历史B底座诊断，非最终W开关消融，也不将公共数据中的具体检测退化全部归因于海浪或反光。

### 3.2 简单降低阈值的收益及错误反馈风险

最直接的替代方法是将原生低分下限从0.10降低至0.075或0.05。R5-B 已在固定BG_R底座上验证其真实收益与代价。

![原生低阈值动机](../figures/method_W/W06_threshold_motivation.svg)

**图 W-06　扩大低分检测使用范围的真实收益与代价（E08）。** 相对原生low=.10且W关闭，降低门限及W0均减少漏检、增加误报；各组是不同工作点，不是固定召回率下的误报比较。

| 相对 BG_R_low10 | 减少FN | 增加FP |
|---|---:|---:|
| low=.075 | 927 | 930 |
| low=.05 | 1,655 | 2,173 |
| W0 | 510 | 578 |

阈值降低有明确价值，并在开发数据中取得更高HOTA及IDF1；不应虚构其全面失败。问题在于更弱的检测可以反复参与原生低分关联。假如某次错误弱量测进入正式KF：

$$
\hat{\mathbf x}_t^+
=\hat{\mathbf x}_t^-+
K_t(\mathbf z_t^{weak}-H\hat{\mathbf x}_t^-),
$$

$$
\hat{\mathbf x}_{t+1}^-=F\hat{\mathbf x}_t^+,
$$

下一帧的预测会继承本次弱量测的影响。若附近干扰继续与已经偏移的正式状态重叠，则有可能再次通过关联门。

潜在错误传播链：错误弱观测 → 正式状态改变 → 新预测接近干扰 → 再次接纳低分观测 → 持续误报与身份风险。

这不是说每次低分量测必然错误，而是说明在线跟踪的准入与状态反馈形成闭环，不能仅以当帧IoU判断所有后续弱观测的可靠性。

### 3.3 科学问题

**在海上弱小目标观测质量时变、检测响应间歇性退化的条件下，如何利用可靠历史观测约束弱量测的选择性接纳与在线状态反馈，在维持目标轨迹连续性的同时限制错误观测累积传播？**

| 技术子问题 | 对应机制 |
|---|---|
| 哪些轨迹具有继续利用弱框的资格？ | 帧首已确认活跃、当帧新失配、常规关联优先 |
| 如何判断当前弱观测是否仍有可信空间支持？ | 独立常规历史锚点、成熟与新鲜性、多重几何门 |
| 如何避免弱续接抢占已有观测？ | 检测行所有权、近重复排除、候选组与一对一指派 |
| 如何维持状态连续性又限制错误弱反馈？ | 私有预演、真实量测正式重激活、有限授权与锚点重建 |

---

## 4. W0 总体架构

### 4.1 从扩大门限转变为独立受约束观测通路

![W总体架构](../figures/method_W/W07_architecture.svg)

**图 W-07　基于可靠历史锚点的受约束弱观测续接总体结构（机制示意）。** 左侧为正式轨迹，右侧为独立常规锚点。原生关联、B与正常起轨先完成；合格轨迹和S0边经约束、指派及试探性原生整理后提交正式状态。

建议将 W 的三个内部组成部分组织为：

- W-A：独立可靠历史锚点与有限授权。
- W-B：多重几何一致性、所有权及一对一弱观测准入。
- W-C：基于私有预演的正式弱量测闭环反馈。

这里的 W-A/B/C 为学术写作组织编号，不使用 W1/W2/W3，避免与仓库中已经完成消融的历史评分版本混淆。最终整体机制仍称 W0。

### 4.2 总体设计原则

1. 只处理具有最近可靠常规支持的确认旧轨迹。
2. 保留原生门限及关联优先级，真实S0作为额外通路，不新建身份。
3. 正式轨迹与独立锚点的量测更新路径分离，弱框不能直接建立下一次可靠授权。
4. 充分约束候选后使用简单原生IoU效用，避免堆叠未经实证有效的外观或运动评分。
5. 弱框必须经正式量测预演及原生输出保护才能提交，并消耗一次授权。
6. 仅用后续连续常规真实观测重建锚点，限制反复接纳S0所引起的错误传播。

---

## 5. 独立历史锚点与有限弱续接授权（W-A）

### 5.1 为什么正式状态不能成为唯一的弱观测准入依据？

如果仅根据正式预测框判断：

$$
\operatorname{IoU}(\hat b_{i,t}^F,b_{j,t}^{weak})\ge\tau,
$$

则当前弱检测只要与正式状态接近，就可以获得继续更新的资格。然而正式状态可能已受到此前错误观测影响，下一次弱观测与它一致，并不等于与可靠历史目标一致。

因此引入独立于 W 弱量测直接更新的辅助KF状态，以提供另一份常规历史运动参考。

### 5.2 双状态表示

正式轨迹状态记为：

$$
\mathcal T_i^F=(\mathbf x_i^F,P_i^F).
$$

独立历史锚点定义为：

$$
\boxed{
\mathcal A_i=(\mathbf x_i^A,P_i^A,t_i^A,r_i,u_i).
}
$$

| 数学变量 | 源码字段 | 含义 |
|---|---|---|
| $\mathbf x_i^A$ | mean | 辅助KF状态均值 |
| $P_i^A$ | covariance | 辅助状态协方差 |
| $t_i^A$ | observed | 最近一次常规真实观测帧 |
| $r_i$ | ready | 是否具有成熟常规支持 |
| $u_i$ | spent | 本周期一次弱续接授权是否已消耗 |

![独立历史锚点双状态](../figures/method_W/W08_dual_state_anchor.svg)

**图 W-08　正式轨迹与独立历史锚点（机制示意）。** 正式状态和独立锚点均接受常规观测和所选GMC传播；只有正式状态允许直接使用通过W验证的真实弱量测。

独立锚点不是简单缓存上一帧检测框，也不是另一个产生公开ID的跟踪器。独立指W弱量测不直接写入该辅助状态；两者共享原生KF模型、相机运动变换及关联观测来源，不具有统计意义上的完全独立性。W改变正式状态后，也可能间接改变后续常规关联选择，因此该隔离不等价于锚点永远不受错误观测影响。

### 5.3 锚点初始化及常规观测定义

对于当前被接受的常规检测框 $b=(x_1,y_1,x_2,y_2)$，构造原生量测：

$$
\mathbf z_{i,t}=
\begin{bmatrix}
(x_1+x_2)/2\\
(y_1+y_2)/2\\
x_2-x_1\\
y_2-y_1
\end{bmatrix}.
$$

当没有可继续使用的锚点时，独立调用原生KF初始化：

$$
(\mathbf x_{i,t}^A,P_{i,t}^A)=\operatorname{KF.Init}(\mathbf z_{i,t}),
$$

$$
\boxed{t_i^A=t,\quad r_i=0,\quad u_i=0.}
$$

初始化不直接复制正式轨迹已更新的均值及协方差，也不将一次观测视为足够可靠的历史支持。

源码中的常规观测来自 `current_assignments(tracker.last_events)`：原生match（高分、低分、unconfirmed等）、B的recovered、native_birth。W提交前捕获接受事件，最终只对仍处于正式活跃列表的轨迹更新锚点。S0弱提交不属于该集合。

因此“可靠历史”并非“仅高分检测”“人工真值”或“身份已确定正确”。它是具有常规关联和连续空间支持的算法内部参考。

### 5.4 原生 KF 预测及同帧 GMC 传播

对已存在的锚点，先使用原生KF预测：

$$
\hat{\mathbf x}_{i,t}^{A,-}=F\mathbf x_{i,t-1}^{A,+},
$$

$$
P_{i,t}^{A,-}=FP_{i,t-1}^{A,+}F^\top+Q_{i,t}.
$$

实际 $F,Q_{i,t}$ 由原生运动模型及其噪声规则决定。然后应用当前所选仿射变换：

$$
\boxed{
(\hat{\mathbf x}_{i,t}^{A,G},P_{i,t}^{A,G})
=\operatorname{NativeGMC}
(\hat{\mathbf x}_{i,t}^{A,-},P_{i,t}^{A,-},M_t^{selected}).
}
$$

原生SOF、恒等、LightGlue重估等均使用实际选定的 $M_t^{selected}$，与正式轨迹处在当前帧同一图像坐标系。

实际代码（`r4_online.py`）：

~~~python
@dataclass
class Anchor:
    mean: np.ndarray
    covariance: np.ndarray
    observed: int
    ready: bool = False
    spent: bool = False

    def advance(self, kf, warp):
        from boxmot.trackers.botsort.botsort_track import STrack
        self.mean, self.covariance = kf.predict(
            self.mean, self.covariance
        )
        STrack.multi_gmc([self], warp)
~~~

锚点在当帧所选GMC完成时推进，并非先根据弱框建立状态再倒推历史。W没有改变原生KF或重新训练运动网络。

### 5.5 成熟条件及独立锚点量测更新

如果轨迹已存在锚点，当前帧又获得被常规关联接受的真实检测，则首先检查：

$$
t_i^A=t-1,\qquad u_i=0,
$$

$$
\operatorname{IoU}(\hat b_{i,t}^{A},b_{i,t}^{regular})\ge0.5.
$$

满足条件才使用当前常规量测更新辅助KF：

$$
\boxed{
(\mathbf x_{i,t}^{A,+},P_{i,t}^{A,+})
=\operatorname{KF.Update}
(\hat{\mathbf x}_{i,t}^{A,G},P_{i,t}^{A,G},\mathbf z_{i,t}^{regular}).
}
$$

随后：

$$
\boxed{t_i^A=t,\qquad r_i=1.}
$$

即至少需要两次相邻、且第二次常规观测与当帧锚点预测具有足够空间一致性的常规量测支持，才能获得成熟资格。

若已有锚点不存在、已spent、与上一帧不连续或预测—常规量测IoU<.5，则使用当前被接受的常规量测重新初始化，ready=False。若当帧没有常规观测则不执行该量测更新，授权会因新鲜性要求失效。

![锚点成熟条件](../figures/method_W/W09_anchor_maturation.svg)

**图 W-09　常规观测支持的锚点成熟流程（机制示意）。** 首次常规观测建立未成熟锚点；后续连续且空间一致的常规观测更新并使其成熟。若当前常规观测无法延续原参考，则从该观测重建，而非自动认为原历史可靠。

### 5.6 一次弱续接预算与重新授权

允许进行W弱续接的成熟锚点需要同时满足：

$$
r_i=1,\quad u_i=0,\quad t_i^A=t-1.
$$

当真实弱量测通过正式提交后：

$$
\boxed{u_i\leftarrow1.}
$$

锚点本身不使用该弱量测更新。弱续接后的第一帧常规观测仅建立一个未成熟的新锚点；在下一帧仍有空间一致的常规观测时，才能重新标记ready。

![锚点生命周期](../figures/method_W/W10_anchor_lifecycle.svg)

**图 W-10　一次续接授权与重建状态机（机制示意）。** 弱观测可改变正式轨迹，但不能直接为下一次弱续接建立可靠历史；必须重新获得连续常规支持。

| 示例帧号 | 观测 | 锚点状态 | W授权 |
|---:|---|---|---|
| 100 | 常规观测 | 初始化未成熟 | 否 |
| 101 | 连续且几何一致的常规观测 | 成熟、未消耗 | 可授权下一帧 |
| 102 | 合格S0并成功提交 | spent=True | 本次可 |
| 103 | S0 | 已消耗且无新常规历史 | 否 |
| 104 | 经其他路径恢复的常规观测 | 新锚点初始化 | 否 |
| 105 | 连续常规观测 | 新锚点成熟 | 可授权下一帧 |
| 106 | 合格S0 | 再次消耗 | 本次可 |

以上为教学例，假定相应常规恢复、轨迹资格及全部关联门成立。若某次弱续接预演拒绝，则不消耗授权，但该轨迹仍可能Lost，且下一帧会受帧首活跃资格和历史新鲜性限制。W不保证能够再次立即恢复。

### 5.7 锚点生命周期与代码依据

实际 `_update_anchors` 根据W执行前记录的常规接受事件更新。每次重新初始化同时重建 `deque(maxlen=3)` 常规历史，连续观测追加记录。若 $\mathrm{frame}-\mathrm{observed}>2$，清理旧锚点及其历史。清理保留长度不等于续接可用年龄：W仍严格要求 `observed == frame - 1`。

历史趋势诊断只使用最近1～5帧范围内的常规历史记录，实际最多保存3条。W0的最终关联效用不使用显式运动评分，但冻结实现仍计算运动证据供诊断与断言；严格W0共同候选若缺失该两帧历史，代码会报错。这不能写成最终W0完全不做历史运动相关计算。

源码：[r4_online.py](../modules/W/code/r4_online.py) 的 `Anchor, compensated`；[r41_online.py](../modules/W/code/r41_online.py) 的 `_update_anchors, motion_context, finish_before_output`。

---

## 6. 多重几何一致性的弱观测准入（W-B）

### 6.1 轨迹生命周期资格

W不处理任意长失联轨迹。设帧首活跃轨迹集合为 $\mathcal T_t^{active,start}$，帧首确认标志为 $\mathrm{conf}_i$，帧首状态为 $S_{i,t}^{start}$；当前原生关联、B及正常起轨后新Lost列表为 $\mathcal T_t^{lost,new}$，接受常规检测的ID集合为 $\mathcal I_t^{accepted}$。则：

$$
\boxed{
\mathcal T_t^W=
\left\{i:
\begin{aligned}
&i\in\mathcal T_t^{active,start},\\
&\mathrm{conf}_i=1,\quad S_{i,t}^{start}=\mathrm{Tracked},\\
&i\in\mathcal T_t^{lost,new},\\
&i\notin\mathcal I_t^{accepted}
\end{aligned}
\right\}.
}
$$

帧首已经Lost、尚未确认的轨迹、已获得正常关联或B恢复的轨迹均不属于W的续接对象。这里的new Lost来自当前帧原生更新的lost列表与帧首状态交集，不是遍历所有历史Lost列表。

### 6.2 锚点资格与新鲜性

对上述轨迹还需存在锚点，并满足：

$$
\boxed{
\mathcal E_i^{anchor}(t)=
\mathbb I(\mathcal A_i\text{存在})\,
\mathbb I(r_i=1)\,
\mathbb I(u_i=0)\,
\mathbb I(t_i^A=t-1)=1.
}
$$

最近一次可靠常规支持必须恰好在上一帧，且当前锚点成熟、未消耗。单纯曾经存在很长时间的历史轨迹不是充分条件。

### 6.3 正式预测与独立锚点的一致性

当前正式预测框 $\hat b_{i,t}^{F}$ 来自当帧原生KF预测与所选GMC后的真实缓存；锚点预测框 $\hat b_{i,t}^{A}$ 则来自独立KF和相同GMC传播。首先要求两者一致：

$$
\boxed{
I_i^{FA}=\operatorname{IoU}(\hat b_{i,t}^{F},\hat b_{i,t}^{A})\ge0.5.
}
$$

若正式状态与独立历史参考已经偏离，则当前空间证据不足，不再尝试S0反馈。这一条件是在候选遍历前施加于轨迹的，不是加入某个连续加权分数。

### 6.4 弱框—正式、弱框—锚点双重一致性

对真实S0弱检测 $b_{j,t}$：

$$
I_{ij}^F=\operatorname{IoU}(\hat b_{i,t}^{F},b_{j,t}),
\qquad
I_{ij}^A=\operatorname{IoU}(\hat b_{i,t}^{A},b_{j,t}).
$$

$$
\boxed{I_{ij}^{F}\ge0.5\quad\land\quad I_{ij}^{A}\ge0.5.}
$$

候选不仅要符合当前正式预测，还要符合不能由W弱量测直接更新的历史参考。任何一个硬门失败都拒绝该关联边，不允许较高的另一项IoU抵消失败。

### 6.5 与 G 模块的备用预测协同

当G的 `dual_low` 适用（当前选中LightGlue且与备用变换不同）时，同样要求真实S0满足备用预测几何：

$$
I_{ij}^{backup}
=\operatorname{IoU}(\hat b_{i,t}^{backup},b_{j,t})\ge0.5.
$$

备用框按 G 所定义的规则从补偿前同一正式先验经保守变换得到（合格恒等，否则原生SOF），不是对已经补偿的正式预测再次变换。W锚点自身使用所选正式变换传播。

设 $\gamma_t=1$ 表示适用备用几何门，其他为0，统一表达：

$$
\boxed{
\begin{aligned}
\mathcal G_{ij}(t)={}&
\mathbb I(I_i^{FA}\ge0.5)
\mathbb I(I_{ij}^{F}\ge0.5)
\mathbb I(I_{ij}^{A}\ge0.5)\\
&\cdot\left[(1-\gamma_t)
+\gamma_t\mathbb I(I_{ij}^{backup}\ge0.5)\right].
\end{aligned}}
$$

只有 $\mathcal G_{ij}=1$ 的边有资格进入后续所有权检查和指派。正式/锚点/备用三类框是同一轨迹的不同状态或变换参考，不是三次独立检测。G未启用或双几何门不适用时，不无条件要求第三个备用门。

### 6.6 数学计算例

假设各框均为8×8像素且纵向中心相同。正式预测、独立锚点、备用预测的水平中心分别为：

$$
c_F=100,\quad c_A=102,\quad c_{backup}=99.
$$

对于等尺寸框的水平偏移 $d$，若 $0\le d<8$：

$$
\operatorname{IoU}(d)=\frac{8-d}{8+d}.
$$

当 $d\ge8$ 时为0。因此：

$$
I_i^{FA}=\frac{8-2}{8+2}=0.600.
$$

若弱检测中心为101：

$$
I^F=I^A=\frac{7}{9}=0.778,\qquad
I^{backup}=\frac{6}{10}=0.600.
$$

全部几何门通过。

若另一个弱检测中心为99：

$$
I^F=\frac79=0.778,\qquad
I^A=\frac5{11}=0.455,\qquad
I^{backup}=1.
$$

尽管正式与备用预测均高度支持该检测，历史锚点几何失败仍需拒绝。

![多重几何门数学示例](../figures/method_W/W11_multi_geometry.svg)

**图 W-11　同尺寸框的多重几何准入实例（数学示例）。** 为清楚展示水平位置，图中各框分行绘制；真实计算假定纵坐标一致。几何通过仅代表空间准入，不等于已经完成所有权、指派及正式状态提交。

源码：[r41_online.py](../modules/W/code/r41_online.py) 的 `finish_before_output`；[capture.py](../modules/W/code/capture.py) 的 `pre_gmc, compensated, projected_backup`。

---

## 7. 弱观测所有权保护、候选组与全局关联（W-B）

### 7.1 常规关联优先与检测所有权

若仅检查弱框与正式状态及锚点的几何关系，仍可能造成同一检测被多个轨迹使用，或侵犯已经完成的常规关联、B的候选预留。因此先保护原生/B及正常起轨所使用的检测。

令：

$$
\mathcal O_t=
\mathcal D_t^{accepted}\cup\mathcal D_t^{consumed},
$$

$$
\mathcal P_t^B=\{j:\text{B中已预留候选的latest观测位于当前帧且检测行为}j\}.
$$

这里集合元素为检测行号。W候选要求：

$$
\boxed{j\notin\mathcal O_t\cup\mathcal P_t^B.}
$$

这项约束即使在通常S0与B常规残余检测分带不同的情况下也保留。W不取消或抢占已有分配。

### 7.2 与已占用框的近重复排除

不同原检测行可能代表同一个物理区域，故进一步要求：

$$
\boxed{
\max_{k\in\mathcal O_t\cup\mathcal P_t^B}
\operatorname{IoU}(b_{j,t},b_{k,t})<0.90.
}
$$

若集合为空，则该检查自动通过。IoU≥.90的近重复框不能作为额外弱续接观测。该规则只用于保护已接受或预留检测，不重新执行全图NMS，也不宣称不同但近重叠的全部S0互相排斥；S0自身的完全相同坐标通过后面的组约束处理。

### 7.3 候选组与Top-5

将已经通过轨迹、锚点、S0分带、几何和所有权约束的候选组成合法边集合 $\mathcal E_t^W$。

对每条轨迹按以下字典序排序：

$$
\operatorname{Sort}(-I_{ij}^F,-s_j,j).
$$

即正式IoU较大优先，其次原始检测分数高者，最后原始检测行号小者。相同 `raw_box_xyxy` 坐标作为同一个几何组：

$$
g(j)=(x_1,y_1,x_2,y_2)_j.
$$

每条轨迹最多保留5个不同几何组的资格，多个相同坐标的检测行不额外占据组预算。这里不采用聚类IoU近似分组，而是按照真实原始框坐标的精确元组。

严格W0全量实验中 `exposure_outside_top5=0`，因此这一限制为保留的工程容量约束，不能仅凭全量W指标把它写成单独已验证的性能贡献。

### 7.4 W0 最终效用

$$
\boxed{
U_{ij}^{W0}=I_{ij}^{F}
=\operatorname{IoU}(\hat b_{i,t}^{F},b_{j,t}).
}
$$

复杂历史可靠性已在外层准入完成，W0并不再将历史趋势、检测分数、RGB外观等线性融合为新的主体效用。W1、W2、W3的完整消融未显示额外运动/外观评分有有效增量，故最终保留简单几何效用。

### 7.5 带拒绝选项的一对一最大效用指派

建立合格轨迹与候选几何组的效用矩阵。令 $x_{ig}\in\{0,1\}$ 表示轨迹 $i$ 分配到几何组 $g$，同一槽位选择其中按效用、分数、检测行排序最优的检测行。

$$
\boxed{
\max_{\mathbf X}
\sum_{i=1}^{N}\sum_{g=1}^{M}
U_{ig}x_{ig}.
}
$$

约束：

$$
\sum_gx_{ig}\le1,\qquad \sum_ix_{ig}\le1,
$$

$$
x_{ig}=0\quad\text{若该槽位没有合法候选}.
$$

实际用SciPy的 `linear_sum_assignment(matrix, maximize=True)`，并为每条轨迹提供零效用虚拟列，保留拒绝选项。矩阵中的不可用槽位也置0，但只有真实合法槽位会返回为选中关联，所以不会将零效用空槽误认为有效检测。

源码在效用值上添加极小确定性平局项：

$$
\bar s_j=\operatorname{clip}((s_j-0.05)/0.05,0,1),
$$

$$
\boxed{
\widetilde U_{ij}
=U_{ij}^{W0}+10^{-10}\bar s_j+
\frac{10^{-12}}{j+1}.
}
$$

该微小数值项用于稳定接近/相同效用下的分配，不是新的置信度主权重；理论优化以IoU为主体，实际加入上述平局项。

### 7.6 全局指派教学例

假设两条合格旧轨迹与三个合法候选组的效用如下：

| 轨迹 | S0-A | S0-B | S0-C |
|---|---:|---:|---:|
| ID7 | 0.82 | 0.75 | 不合法 |
| ID8 | 0.80 | 0.54 | 0.60 |

若逐轨迹贪心，先分配ID7→A，再分配ID8→C，总效用1.42；全局一对一最大化可分配ID7→B、ID8→A，总效用1.55。该例说明同一候选不能同时被两个身份消费，允许没有合法配对的轨迹未匹配。

与B的分配思想有联系，但B比较Lost身份与多时刻短轨迹的代价，而W比较合格当帧新失配轨迹与当前真实弱框组的IoU效用。

源码：[r31_engine.py](../modules/W/code/r31_engine.py) 的 `_decision, _assign, evaluate_frame`；[score_features.py](../modules/W/code/score_features.py) 的 `groups_and_margins`。

---

## 8. 真实弱量测的正式状态反馈（W-C）

### 8.1 区分预测补框、仅输出及正式反馈

| 历史方式 | 发布输出 | 正式状态 | 最终是否采用 |
|---|---|---|---|
| coast | 预测支持的输出 | 不用当前真实检测更新 | 否 |
| emit_only | 私有真实量测预演后的弱续接输出 | 正式链路仍与关闭W一致 | 否，反馈消融 |
| W0 | 正式原生滤波后的恢复结果 | 真实S0量测更新、保持旧ID | 是 |

W0 并非将原始S0检测框直接作为最终输出，也不是在MOT文件后处理时插入一帧，输出来自原生重激活与最终整理结果。

### 8.2 原生KF量测反馈

正式轨迹当前补偿后的预测为 $(\hat{\mathbf x}_{i,t}^{F,-},P_{i,t}^{F,-})$，真实S0量测为 $\mathbf z_{j,t}^{weak}=[c_x,c_y,w,h]^\top$。

以标准线性KF解释其作用：

$$
\mathbf y_t=\mathbf z_{j,t}^{weak}-H\hat{\mathbf x}_{i,t}^{F,-},
$$

$$
S_t=HP_{i,t}^{F,-}H^\top+R_t,\qquad
K_t=P_{i,t}^{F,-}H^\top S_t^{-1},
$$

$$
\boxed{
\hat{\mathbf x}_{i,t}^{F,+}
=\hat{\mathbf x}_{i,t}^{F,-}+K_t\mathbf y_t.
}
$$

$$
P_{i,t}^{F,+}=P_{i,t}^{F,-}-K_tS_tK_t^\top.
$$

以上为原生滤波量测更新的理论表达，不是W新设计的KF。实际保持BoxMOT的状态转移、过程噪声及量测噪声规则，不根据S0置信度额外学习或调整 $R_t$，可靠性控制发生在准入与提交环节。

### 8.3 当前弱量测为何影响后续跟踪？

在简化的同先验一步线性状态传播下，关闭W的下一帧预测：

$$
\hat{\mathbf x}_{t+1}^{off,-}=F\hat{\mathbf x}_{t}^{F,-},
$$

采用弱量测反馈后：

$$
\hat{\mathbf x}_{t+1}^{W,-}
=F(\hat{\mathbf x}_{t}^{F,-}+K_t\mathbf y_t),
$$

所以：

$$
\boxed{\Delta\mathbf x_{t+1}^-=FK_t\mathbf y_t.}
$$

这说明弱量测的正向修正或错误偏移均可能进入下一帧的预测。实际完整闭环还包含GMC、生命周期、最近观测时钟、后续关联资格、B候选与其他检测分配等变化；不同状态不一定仅通过这个线性式即可精确比较。

![正式反馈与仅输出](../figures/method_W/W12_state_feedback.svg)

**图 W-12　真实量测仅发布与正式反馈的机制区别。** emit_only在私有状态生成可发布结果，但正式轨迹继承原生状态；W0则真正恢复Tracked及运动状态，影响下一帧的关联资格。反馈可以增加正确覆盖，也可能增加后续FP。

### 8.4 保留原 ID 的真实重激活

冻结实现的核心：

~~~python
weak = STrack(all_dets[det], max_obs=tracker.max_obs)
private.re_activate(weak, tracker.frame_count, new_id=False)
~~~

即：

$$
\mathcal T_i^{Lost,new}
\xrightarrow[\text{new\_id=False}]{\text{真实S0量测}}
\mathcal T_i^{Tracked}.
$$

私有候选轨迹获得当前真实量测、原ID与原生KF更新；未为该弱STrack附加新RGB ReID特征，并显式比较 `curr_feat` 与 `smooth_feat` 的指纹。最终W0不会将S0弱观测写入B外观恢复记忆或独立锚点的常规历史；不新建ID，不回填历史缺失帧。

需要强调：保留轨迹ID是代码行为约束，不代表该ID一定与真实目标身份一致。真实评测仍可能产生FP、错误GT关联或后续IDSW。

---

## 9. 私有预演与事务式状态提交保护（W-C）

### 9.1 为什么指派后仍需预演？

在线多目标跟踪器在最终输出前还会进行活跃、失联、移除列表整理、重复轨迹处理等。弱重激活虽然通过自身几何准入，但可能在原生整理过程中挤掉已经正常输出的另一条轨迹，或者使其他轨迹列表产生变化。因此不直接无条件提交。

### 9.2 原生无W参考及私有候选状态

设当帧已经完成原生关联、B、正常起轨的状态及暂存列表为 $\mathcal S_t^0$，先利用原生整理获得参考：

$$
\mathcal O_t^0=\operatorname{Finalize}(\mathcal S_t^0).
$$

对当前已指派的弱提议 $(i,j)$：

$$
\widetilde{\mathcal T}_i=\operatorname{DeepCopy}(\mathcal T_i^{Lost,new}),
$$

$$
\widetilde{\mathcal T}_i^+
=\operatorname{Reactivate}
(\widetilde{\mathcal T}_i,d_{j,t}^{S0};\mathrm{new\_id=False}).
$$

在试探列表中以私有恢复轨迹替换当前Lost项，并保留已经通过预演的其他W提议：

$$
\widetilde{\mathcal S}_t
=\operatorname{ReplaceLost}(\mathcal S_t^{ref},i,\widetilde{\mathcal T}_i^+),
$$

$$
\widetilde{\mathcal O}_t
=\operatorname{Finalize}(\widetilde{\mathcal S}_t).
$$

其中 $\mathcal S_t^{ref}$ 初始为常规结果，随后为已经接受的W提议结果。实际 `native_preview` 使用浅拷贝tracker代理与独立removed列表，目标Lost轨迹使用深拷贝。其余轨迹由已固定的原生整理逻辑及指定不变量保护，不宣称整个跟踪器、GPU模型及所有内部状态都进行完全深拷贝。

### 9.3 提交不变量

**身份与外观不变量：**

$$
ID(\widetilde{\mathcal T}_i^+)=ID(\mathcal T_i),
$$

$$
f_i^{curr,new}=f_i^{curr,old},\qquad
f_i^{smooth,new}=f_i^{smooth,old}.
$$

实际比较ID与特征数组指纹；如果身份或外观状态意外变化，则报错，不静默接受。

**当前目标输出恰好一次：**

$$
\left|\{o\in\widetilde{\mathcal O}_t:ID(o)=i\}\right|=1.
$$

**其他轨迹输出数组精确一致：**

$$
\boxed{
\operatorname{Rows}_{-i}(\widetilde{\mathcal O}_t)
=\operatorname{Rows}_{-i}(\mathcal O_t^{ref}).
}
$$

该表达表示按原有数组顺序移除目标ID行后的逐元素比较，并非仅比较其他ID集合。

**原生轨迹列表ID序列不变：**

$$
\boxed{
\operatorname{IDs}_{-i}(\widetilde{\mathcal L}_{t,k})
=\operatorname{IDs}_{-i}(\mathcal L_{t,k}^{ref}),
\quad
k\in\{active,lost,removed\}.
}
$$

实际使用 `np.array_equal` 及各列表中排除目标ID后的ID顺序比较。若目标输出数、其他输出或列表检查失败，拒绝当前提议；不会为了输出S0强制牺牲其他轨迹。

![事务式提交](../figures/method_W/W13_transaction_preview.svg)

**图 W-13　私有轨迹预演及正式状态提交（机制示意）。** 原生参考与试探重激活分别执行原生最终整理，验证指定不变量后才提交；同帧多个提议逐项处理，接受结果成为后续参考。

### 9.4 成功提交、失败拒绝与证据边界

通过预演后，保存该私有恢复轨迹、替换相应Lost项；所有提议处理完后，将最终合法代理的active/lost/removed列表提交回正式跟踪器，返回原生整理后的输出。成功提交才标记对应锚点spent。

整个流程不再额外执行一次重复的正式KF更新或第二次原生整理。W插入原生最终整理hook，利用 `transact` 的结果作为正式输出，然后维护仅常规观测支持的锚点及原适配后续记录清理。

该保护约束的是当帧原ID、外观、其他输出与指定列表不变量，并非对未来跟踪正确性的证明。在最终BG_R+W0的730个提议中，730个均提交，未出现最终整理拒绝；因此此机制是实际保留的安全边界，不能仅凭总体消融声称其独立带来某个可测性能增量。

源码：[r4_online.py](../modules/W/code/r4_online.py) 的 `native_preview, transact`；[r41_online.py](../modules/W/code/r41_online.py) 的 `finish_before_output`。

---

## 10. 完整算法流程、数学实例及参数

### 10.1 W0 逐帧伪代码

以下为对应实际执行的逻辑伪代码，省略数据校验、诊断日志、上游轨迹类型、历史计分对照及适配器细节。实际W0仍计算常规历史运动上下文供审计与断言，但最终候选效用仅IoU。

~~~python
for frame in video:
    start_tracks = capture_start_tracks()

    # 原生KF时间预测及选定的GMC
    predict_formal_tracks()
    selected_warp, backup_warp = camera_compensation()
    save_same_frame_formal_and_backup_priors()

    # 独立锚点同帧预测、使用同一个选定变换
    for anchor in anchors.values():
        anchor.advance(kf, selected_warp)

    # 正常路径优先
    native_high_association()       # 适用R的长间隔Lost保护
    native_low_association()        # 适用G的Dual-low
    unconfirmed_association()
    B_identity_recovery_if_enabled()
    native_birth()

    accepted = collect_regular_assignments()  # W执行之前
    owned = accepted_det_indices | consumed_det_indices
    reserved = collect_current_B_reserved_det_indices()
    accepted_ids = accepted_track_ids

    eligible_tracks = []
    for track in current_new_lost_list:
        if not confirmed_tracked_active_at_start(track.id):
            continue
        if track.id in accepted_ids:
            continue
        anchor = anchors.get(track.id)
        if anchor is None or not anchor.ready or anchor.spent:
            continue
        if anchor.observed != frame - 1:
            continue
        if iou(anchor.predicted_box, formal_prior(track.id)) < 0.5:
            continue
        eligible_tracks.append(track)

    # 真实原始缓存检测行；不生成虚拟弱框
    edges = []
    for track in eligible_tracks:
        for det in frozen_raw_detections:
            if det.band != "S0" or not 0.05 <= det.score <= 0.10:
                continue
            if det.index in owned or det.index in reserved:
                continue

            geom = iou(det.box, formal_prior(track.id))
            if geom < 0.5:
                continue
            if backup_guard_active:
                if iou(det.box, backup_prior(track.id)) < 0.5:
                    continue
            if iou(det.box, anchors[track.id].predicted_box) < 0.5:
                continue
            if any(iou(det.box, raw_box[k]) >= 0.90
                   for k in owned | reserved):
                continue
            edges.append((track.id, det.index, geom))

    # 按精确框坐标分组；稳定排序；最多5个组
    candidates = rank_groups(edges, top_groups=5)
    proposals = assign_max_iou_with_zero_dummy(candidates)

    # 原生最终整理由预演/事务执行；不是再次调用第二次正式更新
    output, committed, rejected = transact(
        tracker, activated, refound, lost, removed,
        proposals, all_dets, measurement=True
    )

    for match in committed:
        anchors[match.track_id].spent = True

    # 仅使用W之前的常规接受事件及最终仍活跃的轨迹
    update_anchors_from_regular_assignments(accepted)
    cleanup_stale_anchors(max_age=2)

    record_and_publish(output)
~~~

真实调用链：Observer.start → 原生predict/GMC → `ClosedLoop.compensated`/`Anchor.advance` → 原生高/低分、unconfirmed、B与正常起轨 → `ClosedLoop.finish_before_output` → `motion_scores / groups_and_margins / evaluate_frame(W0)` → `transact` → `_update_anchors` → 正式适配输出记录。

W与G、B集成时，备用几何及常规事件来自实际同帧缓存，不对已完成关联进行第二次推理或未来帧重放。

### 10.2 完整数学计算实例

假设ID7在第100、101帧连续取得常规真实检测，分数0.62、0.28，第二次常规观测通过锚点几何；第102帧只出现S0弱检测，分数0.07。

| 帧 | 原生关联 | 锚点 | 当前弱续接 |
|---:|---|---|---|
| 100 | 常规成功 | 初始化未成熟 | 无 |
| 101 | 常规成功 | 成熟、未消耗 | 授权下一帧 |
| 102 | 常规失败，当前新Lost | observed=101, ready=True, spent=False | 检查全部W门 |

设第102帧三个8×8框的中心：

$$
\hat{\mathbf c}^{F,-}=(100,80),\quad
\hat{\mathbf c}^{A,-}=(102,80),\quad
\mathbf c^{weak}=(101,80).
$$

在备用几何门不适用时，计算 $I^{FA}=0.6$、$I^F=I^A=7/9\approx0.778$，通过全部当前几何门。再假设所有权、分配与最终整理预演均成立。

为理解正式KF反馈，简化为一维位置标量，设 $\hat x^-=100$、$P^-=3$、$R=2$、$z=101$。则：

$$
K=\frac{3}{3+2}=0.6,
$$

$$
\hat x^+=100+0.6(101-100)=100.6,
$$

$$
P^+=(1-0.6)3=1.2.
$$

正式状态获得当前真实量测反馈，重新成为Tracked，保留ID7；独立锚点保持只由常规量测更新的路径，本次不写入101弱量测，标记spent；下一帧不能依赖本次弱续接直接授权另一个S0。原外观状态不变。

以上所有框位置、KF方差及增益为教学假设，非真实日志中的八维滤波参数。

### 10.3 冻结参数

| 分类 | 参数 | 实际值 |
|---|---|---|
| 原生分带 | track_high_thresh | .50 |
| 原生分带 | track_low_thresh | .10 |
| 弱观测 | score范围 | [.05,.10] 且S0 |
| 轨迹资格 | 帧首 | active、confirmed、Tracked |
| 轨迹资格 | 当帧 | 新Lost且无常规接受事件 |
| 锚点 | 成熟支持 | 至少两次相邻且几何一致的常规观测 |
| 锚点 | observed | t−1 |
| 锚点 | ready | True |
| 锚点 | spent | False，成功弱提交后True |
| 锚点 | 常规预测—量测IoU | ≥.50 |
| 几何 | 正式预测—锚点IoU | ≥.50 |
| 几何 | 正式预测—S0 IoU | ≥.50 |
| 几何 | 锚点预测—S0 IoU | ≥.50 |
| G协同 | 适用备用预测—S0 IoU | ≥.50 |
| 所有权 | 已占用/预留近重复排除 | IoU≥.90时拒绝 |
| 候选组 | 每轨迹不同原框坐标组预算 | 5 |
| 评分 | W0 utility | 正式预测IoU |
| 分配 | dummy效用 | 0 |
| 正式反馈 | 当前量测 | 真实S0原检测行 |
| 外观/身份 | 新建ID、弱外观写入、历史插值 | 禁止 |
| 常规历史 | deque | maxlen=3；趋势诊断使用1～5帧内 |
| 清理 | anchor age | >2帧清理 |

以上源于 [R4.1协议](../modules/W/code/wem_r4_1_protocol.json)、[R4.2协议](../modules/W/code/wem_r4_2_protocol.json) 和对应冻结源码，不代表重新选择参数。

---

## 11. 真实案例：状态反馈收益、降阈值风险与锚点作用

本节以R4.2和R7的真实逐帧数据解释机制。轨迹ID只在对应运行组内解释；对于同GT窗口，通过固定RGB真值与CLEAR匹配比较。组间相同数值ID不自动代表相同真实目标；无GT锚点的ID2案例只说明评测中的未匹配输出。

### 11.1 正例：DJI_0327_3 的正式状态反馈

研究对象 GT16、组内ID55。第228帧W0与emit_only使用相同冻结检测行42，原始分数约0.0747（R5-C给0.07475的显示口径）。W0输出对GT16的IoU=0.3861，只输出版约0.387，均未通过CLEAR匹配，属于FP，GT16该帧仍漏检。

![正式反馈正例](../figures/method_W/W14_feedback_positive_case.svg)

**图 W-14　同一真实弱观测的不同反馈路径（R4.2/E09、R7/E12，真实事件数据重绘）。** W0在228帧将弱量测写入正式状态，229帧仍为原生低分FP，但230–236帧连续7帧通过原生低分匹配以原ID命中GT16。仅输出组和关闭组在这七帧均漏检。

| 帧 | BG_off | emit_only | W0 |
|---:|---|---|---|
| 228 | GT16漏检 | 弱框FP，不写正式状态 | 弱框FP，正式状态更新 |
| 229 | 漏检 | 漏检 | 原生低分FP |
| 230–236 | 七帧全部漏检 | 七帧全部漏检 | 七帧均原生低分命中ID55 |
| 237 | 高分找回ID55 | 高分找回ID55 | 高分续接ID55 |

第237帧三组均使用高分检测行20命中。R5-B阈值对照中，low=.075到232帧经B接回ID55、low=.05到233帧经B接回ID55。两种降阈值组在227帧已与原阈值组状态分叉，因此不能简单将不同组的后续路径差异全部归因于228帧的同一弱检测。

**关键证据：** emit_only的原生事件与正式状态链和BG_off逐段逐字节一致。即使当前弱框是FP，正式反馈仍可能为后续正常低分关联提供生命周期及运动参考；该案例支持闭环反馈，而非证明其中某一项KF公式单独带来七帧增益。

证据：[R4.2逐帧分析](../../results/vttiny/wem_r4_2/full_20261128/cases/ANALYSIS.md)、[R5-C覆盖归因](../../results/vttiny/thesis-finalization/r5/c-attribution/REPORT.md)、[R7逐帧案例](../../results/vttiny/thesis-finalization/r7/README.md)。

### 11.2 负例：DJI_0339_2 简单降阈值引发持续误报

第48帧，W0与low=.05均接纳ID2的检测行7，分数0.0680，均为FP（最大GT IoU为0）。

![持续误报链](../figures/method_W/W15_lower_threshold_fp_chain.svg)

**图 W-15　降阈值与一次弱续接的真实差异（R4.2/R7）。** 第49–53帧，low=.05继续原生低分输出FP；W0没有ID2输出。第53帧检测分数已经超过原生.10，说明此前的状态变化仍影响后续正常分带。

| 帧 | 检测行 | 分数 | low=.05 | W0 |
|---:|---:|---:|---|---|
| 48 | 7 | .0680 | 低分FP | 弱框FP |
| 49 | 3 | .0973 | 低分FP | 无ID2输出 |
| 50 | 4 | .0925 | 低分FP | 无 |
| 51 | 5 | .0856 | 低分FP | 无 |
| 52 | 5 | .0775 | 低分FP | 无 |
| 53 | 4 | .2000 | 低分FP | 无 |

第54帧，W0和原low=.10又可经B恢复并输出FP。因此W不能永久消除这条错误轨迹，只限制了特定短时弱观测反复使用链。组内ID2实际物体身份仍待图像独立确认，不能把CLEAR未匹配一律解释成浪花。

整段指标：

| 方法（BG_R底座） | FP | FN | IDSW |
|---|---:|---:|---:|
| low=.10 | 1,155 | 1,389 | 0 |
| low=.075 | 1,363 | 1,389 | 0 |
| low=.05 | 1,507 | 1,389 | 0 |
| W0 | 1,172 | 1,389 | 0 |

在该序列的固定评测下，降阈值未改善正确覆盖，但明显增加误报；W0比low=.05少335个FP。该针对性案例不是全量阈值比较的替代，其他序列降阈值可取得显著召回收益。

### 11.3 锚点成熟度的直接案例：DJI_0339_2 第97帧

第95帧W0与relaxed_anchor均接纳弱框；第96帧均完成一次原生低分续接；第97帧仅有一次新的常规历史支持，出现检测行4：

$$
s=0.0640,\qquad I^F=0.7200.
$$

实际诊断中 `anchor_not_ready=True`，而两项锚点几何不一致标记均为False。该次候选明确触及成熟度约束。W0拒绝，放宽锚点组接受且输出与GT的最大IoU=0。

![锚点成熟度反例](../figures/method_W/W16_anchor_rejection_case.svg)

**图 W-16　成熟度约束阻止一次不可靠的再授权（真实数据重绘）。** W0第97–98帧无ID2输出；第99帧通过B恢复并仍为FP。放宽组在97帧接纳弱框，之后由原生低分延续。图中“无”为索引轨迹无输出，并非整帧没有目标。

| 帧 | W0 | relaxed_anchor |
|---:|---|---|
| 95 | 弱框FP | 弱框FP |
| 96 | 原生低分FP | 原生低分FP |
| 97 | 无输出 | 弱框FP |
| 98 | 无输出 | 原生低分FP |
| 99 | B恢复FP | 原生低分FP |

整段放宽组FP从1,172增加至1,384，净增212个，FN持平。同帧检测行配对的212个FP均来自该组内ID2，阶段来源分别为弱框28次、原生低分157次、B恢复20次、原生高分7次。说明一次准入条件改变可以影响后续其他关联阶段。

需要保留消融口径：97帧这个个例直接触及ready条件；全量relaxed_anchor同时放宽了成熟度、正式—锚点及弱框—锚点三个约束，不能将全量结果全部算成只去除ready的独立增量。

### 11.4 反馈也可能产生错误：DJI_0181_3

研究对象GT22、组内ID21。第58帧W0与emit_only使用检测行37，分数0.0777，均成功命中GT22。W0第59帧通过原生低分继续命中，而关闭组和仅输出组漏检。第60帧W0接受检测行11、分数0.4710，原始检测对GT IoU为0.4748，滤波输出为0.4808，仍低于.5，因此产生FP。

| 帧 | BG_R_low10 | emit_only | W0 |
|---:|---|---|---|
| 58 | 漏检 | 弱框TP | 弱框TP |
| 59 | 漏检 | 漏检 | 原生低分TP |
| 60 | 无ID21输出 | 无ID21输出 | 原生低分FP |
| 61 | B恢复命中 | B恢复命中 | 原生低分命中 |

该例说明同一正式反馈路径可能同时增加后续正确命中与定位不足的输出。可靠锚点与预算限制弱框直接自我授权，但不能保证后续原生低分关联永远正确。

三段四个窗口的真实事件图：[F9 SVG](../../results/vttiny/thesis-finalization/r7/figures/F9_case_timelines.svg)、[case_events.csv](../../results/vttiny/thesis-finalization/r7/case_events.csv)、[case_index.csv](../../results/vttiny/thesis-finalization/r7/case_index.csv)。R7的31对同步RGB/IR原始图卡与完整缓存需本地恢复，不将事件图当作原始视频。

---

## 12. 历史评分探索与 W0 定型依据

W0与历史W1/W2/W3共享严格外层准入、锚点、所有权、候选组与正式反馈；其主要区别发生在候选评分及竞争门阶段。以下仅说明探索过程，不把未采用的评分机制混入最终W0。

### 12.1 W1：历史运动趋势

对最近常规观测的中心，利用各帧实际所选GMC逐步变换到当前帧。历史观测时间为 $t_k$，其当前参考系中心为 $\widetilde{\mathbf c}_k^t$，拟合线性运动趋势：

$$
(\mathbf a^*,\mathbf v^*)=
\arg\min_{\mathbf a,\mathbf v}
\sum_k\|\widetilde{\mathbf c}_k^t-\mathbf a-\mathbf v(t_k-t)\|_2^2.
$$

$\mathbf a^*$ 是拟合的当前帧位置。定义运动趋势一致性：

$$
M_{ij}=\operatorname{clip}
\left(
1-\frac{\|\mathbf c_j-\mathbf a_i^*\|_2}
{\max(1,\sqrt{w_i^2+h_i^2})},0,1
\right),
$$

其中分母采用正式预测框的对角线尺度。W1要求运动证据存在且 $M_{ij}\ge0.25$，效用：

$$
U_{ij}^{W1}=(I_{ij}^F+M_{ij})/2.
$$

在严格锚点条件下，两个历史底座各769条评分候选均具有可计算运动证据且通过运动门；增加趋势评分没有改变正式指派和轨迹输出。不能声称该额外评分已验证有效。

### 12.2 W2：软RGB外观评分

历史常规外观特征 $\{\mathbf f_i^k\}$ 与S0弱框特征 $\mathbf f_j$ 的相似度为：

$$
A_{ij}=\operatorname{Median}_{k}\cos(\mathbf f_i^k,\mathbf f_j).
$$

有可用外观时：

$$
U_{ij}^{W2}
=0.8\frac{I_{ij}^F+M_{ij}}2+0.2\frac{A_{ij}+1}{2}.
$$

外观缺失退化为W1的效用，不额外拒绝；W2与W1的全部正式轨迹一致。因此最终W0不为弱框提取额外RGB外观特征。

### 12.3 W3：相对外观竞争

历史W3基于W2增加双向相对外观证据。为理解其原理，可写为：

$$
\Delta A_{ij}^{row}=A_{ij}-\max_{k\ne j}A_{ik},
$$

$$
\Delta A_{ij}^{col}=A_{ij}-\max_{\ell\ne i}A_{\ell j}.
$$

实际按其他几何组的可用外观、列竞争身份计算；存在竞争而证据不完整时拒绝，存在可比较竞争时要求相对裕量≥.05，无竞争时按不适用处理。并不是所有边都能直接用上述简式定义两个最大值。

W3更严格地拒绝部分候选，但会改变后续正式轨迹及B恢复，最终反而出现更多FP和FN。说明当前帧更严格的门控不必然产生整体闭环收益。

### 12.4 R4.1 十组全量消融

![历史评分消融](../figures/method_W/W17_scoring_ablation.svg)

**图 W-17　历史评分策略逐项探索与最终W0选择（E15，真实消融结论）。** W1和W2与W0轨迹一致；W3在两个底座上均出现退化。

| 底座 | 版本 | HOTA | IDF1 | MOTA | FP | FN | IDSW |
|---|---|---:|---:|---:|---:|---:|---:|
| B | off | 38.8450 | 44.0596 | 25.6942 | 15,943 | 117,264 | 374 |
| B | W0 | 39.0174 | 44.2224 | 25.6697 | 16,497 | 116,756 | 372 |
| B | W1 | 39.0174 | 44.2224 | 25.6697 | 16,497 | 116,756 | 372 |
| B | W2 | 39.0174 | 44.2224 | 25.6697 | 16,497 | 116,756 | 372 |
| B | W3 | 38.9959 | 44.2018 | 25.6230 | 16,554 | 116,783 | 372 |
| BG_R | off | 38.8596 | 44.0828 | 25.7220 | 15,945 | 117,234 | 352 |
| BG_R | W0 | 39.0339 | 44.2372 | 25.6842 | 16,523 | 116,724 | 352 |
| BG_R | W1 | 39.0339 | 44.2372 | 25.6842 | 16,523 | 116,724 | 352 |
| BG_R | W2 | 39.0339 | 44.2372 | 25.6842 | 16,523 | 116,724 | 352 |
| BG_R | W3 | 39.0125 | 44.2166 | 25.6375 | 16,580 | 116,751 | 352 |

| 组件增量 | ΔHOTA | ΔIDF1 | ΔMOTA | ΔFP | ΔFN | ΔIDSW |
|---|---:|---:|---:|---:|---:|---:|
| B: W1−W0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B: W2−W1 | 0 | 0 | 0 | 0 | 0 | 0 |
| B: W3−W2 | −0.0214 | −0.0205 | −0.0467 | +57 | +27 | 0 |
| BG_R: W1−W0 | 0 | 0 | 0 | 0 | 0 | 0 |
| BG_R: W2−W1 | 0 | 0 | 0 | 0 | 0 | 0 |
| BG_R: W3−W2 | −0.0214 | −0.0205 | −0.0467 | +57 | +27 | 0 |

历史R4.1的BG即BG_R，不是BG_core。W1、W2在两个底座上分别逐轨迹复现W0，不能把未产生增量的评分当作新方法。W3虽提交更少的弱框，但闭环后的其他原生与B关联可能产生额外错误。W_old的硬外观及复合打分、coast的预测发布也不进入最终方法。

证据：[E15 · R4.1全量报告](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/wem_r4_1/full_20261128/README.md)、[r41_comparison.csv](../modules/W/experiments/r41_comparison.csv)、[r41_component_deltas.csv](../modules/W/experiments/r41_component_deltas.csv)。

---

## 13. W0 核心设计的实验证据

本节保留与设计直接对应的实证，后续03实验素材阶段再统一正式实验表。百分制增量来自未取整归档原值，可能与表内四位小数直接相减有末位差。

### 13.1 R5-A 全因子中的条件有效性

![W条件增量](../figures/method_W/W18_factorial_effects.svg)

**图 W-18　四种组合中仅开启W的条件增量（E06，真实数据重绘）。** R关闭。HOTA、IDF1四组均提高，FN均减少；FP均增加。IDSW方向随是否启用B而变化。

| 对照 | ΔHOTA | ΔDetA | ΔAssA | ΔIDF1 | ΔMOTA | ΔFP | ΔFN | ΔIDSW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W − N | +0.2402 | +0.2644 | +0.1464 | +0.2657 | +0.0367 | +664 | −738 | +8 |
| BW − B | +0.1724 | +0.1676 | +0.1521 | +0.1628 | −0.0245 | +554 | −508 | −2 |
| GW − G | +0.2444 | +0.2629 | +0.1600 | +0.2845 | +0.0506 | +639 | −739 | +9 |
| BG_core_W − BG_core | +0.1676 | +0.1739 | +0.1273 | +0.1589 | −0.0339 | +578 | −515 | −2 |

四个对照支持W覆盖收益方向的一致性；无B时减少更多漏检但IDSW增加8/9，有B时均减少2次换号。这提示W与B互补及闭环交互，不足以证明减少的每次换号均由B修复W错误。总体FP均增加，因此不能声称W无损增加召回或绝对降低误报。

证据：[E06 · R5-A](../../results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)、[conditional_effects_W.csv](../modules/W/experiments/conditional_effects_W.csv)。

### 13.2 最终算法中 W 的独立增量

比较 Final 与 BG_R_low10，而不是把完整算法相对原始BoT-SORT的全部收益归给W。

| 指标 | BG_R（W关闭） | Final（W0开启） | Δ |
|---|---:|---:|---:|
| HOTA ↑ | 38.8596 | 39.0339 | +0.1743 |
| DetA ↑ | 26.0733 | 26.2414 | +0.1681 |
| AssA ↑ | 59.4330 | 59.5899 | +0.1568 |
| IDF1 ↑ | 44.0828 | 44.2372 | +0.1544 |
| MOTA ↑ | 25.7220 | 25.6842 | −0.0378 |
| FP ↓ | 15,945 | 16,523 | +578 |
| FN ↓ | 117,234 | 116,724 | −510 |
| IDSW ↓ | 352 | 352 | 0 |

W0改善覆盖与综合关联指标，IDSW总数不变，但FP增加、MOTA略降。

### 13.3 R4.2 锚点约束整体消融

`W0_relaxed_anchor` 仅移除以下三项：

$$
r_i=1,\quad
\operatorname{IoU}(\hat b_i^F,\hat b_i^A)\ge0.5,\quad
\operatorname{IoU}(b_j^{weak},\hat b_i^A)\ge0.5.
$$

仍保留锚点存在、observed=t−1、未消耗预算、轨迹资格、正式及适用备用几何、所有权、Top-5、一对一分配、原生整理预演、正式反馈及外观保护。

| 指标 | W0 | relaxed_anchor | relaxed−W0 |
|---|---:|---:|---:|
| HOTA | 39.0339 | 39.0235 | −0.0104 |
| DetA | 26.2414 | 26.2316 | −0.0098 |
| AssA | 59.5899 | 59.5834 | −0.0064 |
| IDF1 | 44.2372 | 44.1730 | −0.0641 |
| MOTA | 25.6842 | 25.4823 | −0.2019 |
| FP | 16,523 | 16,972 | +449 |
| FN | 116,724 | 116,629 | −95 |
| IDSW | 352 | 361 | +9 |

![锚点约束消融](../figures/method_W/W19_anchor_ablation.svg)

**图 W-19　可靠历史锚点约束的整体消融（E09）。** 严格W0提交730次，放宽组946次。放宽组三个锚点条件的同状态反事实额外开放196条候选边，新增选中且提交191次。

两种计数必须分开：独立闭环回放的总提交差为216次，而191次是放宽组自身当前状态上的额外候选决策结果。后者不直接等于两个独立运行的总差。放宽锚点减少95个FN，却增加449个FP和9次IDSW，主要综合指标下降，支持保留三项锚点约束组成的整体机制。没有分别独立消融三项约束，不能分配每项的精确贡献。

### 13.4 R4.2 正式反馈消融

`emit_only` 复用严格W0候选决策、真实量测重激活及原生最终整理预演，但在分离的跟踪列表上执行，正式跟踪器继续走关闭W的路径；适配器完成正式整理后，才发布私有预演得到的弱续接结果。其正式状态摘要及原生事件与BG_off逐段、逐字节相同。

| 指标 | emit_only | W0 | W0−emit_only |
|---|---:|---:|---:|
| HOTA | 38.9502 | 39.0339 | +0.0838 |
| IDF1 | 44.1805 | 44.2372 | +0.0567 |
| MOTA | 25.7037 | 25.6842 | −0.0195 |
| FP | 16,312 | 16,523 | +211 |
| FN | 116,900 | 116,724 | −176 |
| IDSW | 352 | 352 | 0 |

![正式反馈消融](../figures/method_W/W20_feedback_ablation.svg)

**图 W-20　正式状态反馈与仅输出的全量消融（E09）。** emit_only发布701次弱输出、0次正式弱状态更新；W0提交730次。相对于BG_R关闭组，仅输出已减少334个FN并增加367个FP；正式反馈减少510个FN并增加578个FP。

完整反馈在仅输出基础上进一步减少176个FN，说明状态反馈具有额外覆盖收益，也增加211个FP，MOTA略下降。两个方法独立闭环回放，状态及后续候选会分叉，不能把差异解释为固定同样730个事件下仅修改一个KF公式的实验。

证据：[E09 · R4.2](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/wem_r4_2/full_20261128/README.md)、[r42_comparison.csv](../modules/W/experiments/r42_comparison.csv)、[r42_component_deltas.csv](../modules/W/experiments/r42_component_deltas.csv)、[r42_exposure.csv](../modules/W/experiments/r42_exposure.csv)、[r42_online.py](../modules/W/code/r42_online.py)。

### 13.5 R5-B 原生低阈值强对照

固定BG_R底座、检测、RGB ReID、相机变换和评价协议。三个原生阈值组关闭W，仅修改原生low；Final保持low=.10、开启W0。

| 方法 | HOTA ↑ | DetA ↑ | AssA ↑ | IDF1 ↑ | MOTA ↑ | FP ↓ | FN ↓ | IDSW ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| low=.10 | 38.8596 | 26.0733 | 59.4330 | 44.0828 | 25.7220 | 15,945 | 117,234 | 352 |
| low=.075 | 39.1617 | 26.3569 | 59.7163 | 44.5939 | 25.7120 | 16,875 | 116,307 | 367 |
| low=.05 | 39.2564 | 26.5610 | 59.5758 | 44.7332 | 25.4322 | 18,118 | 115,579 | 355 |
| W0, low=.10 | 39.0339 | 26.2414 | 59.5899 | 44.2372 | 25.6842 | 16,523 | 116,724 | 352 |

| 对照 | ΔHOTA | ΔIDF1 | ΔMOTA | ΔFP | ΔFN | ΔIDSW |
|---|---:|---:|---:|---:|---:|---:|
| .075 − .10 | +0.3020 | +0.5111 | −0.0100 | +930 | −927 | +15 |
| .05 − .10 | +0.3967 | +0.6504 | −0.2898 | +2173 | −1655 | +3 |
| W0 − .10 | +0.1743 | +0.1544 | −0.0378 | +578 | −510 | 0 |
| W0 − .075 | −0.1278 | −0.3567 | −0.0278 | −352 | +417 | −15 |
| W0 − .05 | −0.2224 | −0.4960 | +0.2520 | −1595 | +1145 | −3 |

![FP-FN Pareto工作点](../figures/method_W/W21_threshold_pareto.svg)

**图 W-21　原生降阈值与W0的FP–FN实测取舍（E08）。** 横轴FN、纵轴FP，左下更好；四个独立实测点均处于本四组的FP–FN Pareto前沿，不在点之间虚构连续性能曲线。原归档亦有F6 SVG/PDF/PNG。

必须保留强对照的真实结论：low=.05在四组中的HOTA、IDF1最高，FN最低；low=.075同样比W0具有更高HOTA、IDF1及MOTA；W0相对两者FP更低、IDSW更少，但FN更多。W0相对.05的MOTA更高，而相对.075的MOTA更低。

W0是一个受约束的覆盖—误报工作点，而非全指标最优方法。海上搜救既重视漏检，又可能受到虚假持续目标引发的复核、定位及资源分配成本影响。当前没有量化真实救援应用的统一FP/FN成本函数，因此不能证明W0对所有实际搜救场景均优于降低阈值。

证据：[E08 · R5-B报告](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/b-threshold/report/REPORT.md)、[r5_threshold_tradeoff.csv](../modules/W/experiments/r5_threshold_tradeoff.csv)、[r5_threshold_pairwise.csv](../modules/W/experiments/r5_threshold_pairwise.csv)。

---

## 14. W 的作用机理归因及困难场景分层

### 14.1 真实候选曝光与准入

R4.2的BG_W0在30段、12,590输入帧上的计数：

![候选曝光与准入](../figures/method_W/W22_candidate_exposure.svg)

**图 W-22　W0真实候选曝光与提交统计（E09）。** 轨迹实例与轨迹—检测边是不同统计单位；不能当作单一候选数连续漏斗直接计算比例。

| 阶段 | 数值 | 计数单位 |
|---|---:|---|
| 帧首确认活跃、当帧新失配且无常规接受 | 2,694 | 轨迹帧实例 |
| 锚点资格不足 | 926 | 轨迹帧实例 |
| 正式预测与锚点偏离 | 28 | 轨迹帧实例 |
| 通过锚点资格与一致性 | 1,740 | 轨迹帧实例 |
| S0所有权检查前候选边 | 11,420 | 轨迹—检测边 |
| 正式/备用几何拒绝 | 10,646 | 关联边 |
| 弱框—锚点几何拒绝 | 5 | 关联边 |
| 通过外层约束的共同评分边 | 769 | 关联边 |
| 缺少历史运动证据 | 0 | 评分边 |
| 运动门下方 | 0 | 评分边 |
| 超出Top-5几何组 | 0 | 评分边 |
| 指派提议 | 730 | 提议 |
| 实际提交 | 730 | 提交 |

严格W0中2694−926−28=1740；候选边11420−10646−5=769。769条边进入一对一指派，730个提议全部通过最终整理。所有权及近重复、Top-5、最终整理保护虽是实际实现边界，但本归档不支持其各自独立贡献被充分激发或证明。当前严格候选集合较受限，这与历史附加评分无增量现象一致。

### 14.2 730次弱量测提交的当帧匹配情况

![弱提交当帧结果](../figures/method_W/W23_commit_outcomes.svg)

**图 W-23　真实730次弱量测提交的CLEAR当帧结果（E10）。** 346次当帧匹配、384次未匹配；匹配率约47.4%，不能把每次正式提交描述为正确身份恢复。

| 事件 | 计数 |
|---|---:|
| 全部W0正式提交 | 730 |
| 当帧匹配 | 346 |
| 当帧未匹配 | 384 |
| 匹配至本轨迹组内上次命中的GT | 338 |
| 匹配至不同GT | 5 |
| 无可用先前GT命中记录 | 3 |

346次匹配中的后三项按轨迹的历史GT比较；CLEAR IDSW按同一GT之前匹配的轨迹ID计算，二者不是同一指标。未匹配事件不必然代表图像中没有真实对象，可能还包含定位尺度不足或官方分配竞争。

当帧未匹配的弱量测既可能带来后续收益（DJI_0327_3），也可能带来错误反馈。必须结合完整闭环比较，而不是只报告当帧接纳次数。

### 14.3 新增覆盖与丢失覆盖

R5-C按同一序列、帧和GT ID对 Final、BG_R_low10进行CLEAR配对：

- 新增命中：基准未命中、W0命中。
- 丢失命中：基准命中、W0未命中。
- 净增：新增减丢失，与漏检减少量一致。
- 保持原ID：每个方法内比较同一GT之前的成功匹配ID，允许中间间断，不根据跨方法数值ID直接判定。

![覆盖与身份归因](../figures/method_W/W24_coverage_attribution.svg)

**图 W-24　W0新增覆盖与身份连续性（E10）。** 646个新增命中、136个丢失命中、净增510。新增中632个保持本组之前匹配ID，另6个换ID、8个首次匹配。按当帧输出阶段，343来自W提交、17来自B恢复、286来自其他关联阶段。

| 组别 | CLEAR命中 | 新增 | 丢失 | 净增 | 共同命中 |
|---|---:|---:|---:|---:|---:|
| BG_R_low10 | 62,538 | — | — | — | — |
| BG_R_low075 | 63,465 | 1,242 | 315 | +927 | 62,223 |
| BG_R_low05 | 64,193 | 2,176 | 521 | +1,655 | 62,017 |
| Final | 63,048 | 646 | 136 | +510 | 62,402 |

730次W提交中346次当帧匹配，而646个相对于基准的新增命中中343个来自W当帧输出，前者为事件本身的匹配，后者为相对新增覆盖，不能混用。其余303个新增命中出现在B或其他阶段，说明整条闭环路径改变；未经单事件反事实重放，不能把每一个其他阶段新增命中直接因果归于单次弱量测。

### 14.4 误报与换号的闭环阶段归因

R5-C按同帧冻结检测行对FP进行增减配对，并按同帧同GT对换号增减配对。当前事件优先标记为当帧来源；其他输出若存在同轨迹此前W/低阈值/B事件则记录最近事件上下文。

| Final 相对 BG_R_low10 | 计数 |
|---|---:|
| 直接W当帧新增FP | 384 |
| 当帧B恢复新增FP | 53 |
| 后续W上下文新增FP | 296 |
| 后续B上下文新增FP | 104 |
| 其他新增FP | 50 |
| 新增FP合计 | 887 |
| 消失FP | 309 |
| 净增FP | +578 |
| 新增/消失IDSW | 36/36 |

新增36个IDSW分布于B恢复5、原生高分18、原生低分8、unconfirmed5；弱框提交当帧未出现相对基准新增IDSW，但这不证明所有弱框身份正确或永远不会引发后续换号。后续上下文计数可覆盖10帧及更长误报链，单次事件的因果增量仍需单独重放确定。

### 14.5 与 B 恢复次数的关系

| BG_R底座 | 显式B恢复事件数 |
|---|---:|
| W关闭 | 922 |
| W0开启 | 771 |

B恢复减少151次，与W维持短时连续性、B处理后续失联的功能定位一致。但事件集合和轨迹状态随闭环变化，151次差值不能等价为151个正确身份断裂被W成功避免。

证据：[E10 · R5-C](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/c-attribution/REPORT.md)、[r5_coverage_summary.json](../modules/W/experiments/r5_coverage_summary.json)、[r5_gains_by_origin.csv](../modules/W/experiments/r5_gains_by_origin.csv)、[R4.2曝光表](../modules/W/experiments/r42_exposure.csv)。

### 14.6 目标尺度分层（R6）

采用官方RGB GT框等效边长：

$$
s=\sqrt{wh}.
$$

各方法在相同GT支持桶中计算覆盖率，Final相对BG_R_low10的覆盖率变化：

$$
\Delta Cov_k=100\frac{Gained_k-Lost_k}{N_k}\quad\mathrm{pp}.
$$

![尺度分层](../figures/method_W/W25_size_strata.svg)

**图 W-25　W0在不同尺度目标上的净覆盖增量（E11，真实数据）。** 476/510=93.33%的净增覆盖来自等效边长小于16px的目标。

| 尺度 | GT支持数 | 新增 | 丢失 | 净增 | Δ覆盖率/pp |
|---|---:|---:|---:|---:|---:|
| <8px | 86,974 | 331 | 107 | +224 | +0.258 |
| 8–<16px | 62,234 | 280 | 28 | +252 | +0.405 |
| 16–<32px | 27,540 | 31 | 1 | +30 | +0.109 |
| ≥32px | 3,024 | 4 | 0 | +4 | +0.132 |

小于16px的GT支持本来占约83.0%，因此不能只用93.33%的绝对净增份额证明方法针对尺度的独立优势。结合支持数和覆盖率，当前数据的<16px分组均有净覆盖增量，8–<16px分组的覆盖率增幅较大。该数据是公共无人机数据全类别RGB标注，并非真实海上落水人员专属分层。

### 14.7 参考匹配间隔分层

按固定BG_R_low10参考组中同一GT距此前成功CLEAR匹配的帧间隔分层，而非根据最终W轨迹重新定义分桶。

![参考匹配间隔分层](../figures/method_W/W26_reference_gap_strata.svg)

**图 W-26　W0净覆盖的参考匹配间隔分布（E11）。** 1–2帧贡献376/510≈73.7%的净增命中，支持主要针对短时观测退化的研究定位。

| 参考间隔 | GT支持数 | 新增 | 丢失 | 净增 | Δ覆盖率/pp |
|---|---:|---:|---:|---:|---:|
| 1–2帧 | 64,778 | 455 | 79 | +376 | +0.580 |
| 3–5帧 | 4,097 | 74 | 11 | +63 | +1.538 |
| 6–10帧 | 3,612 | 39 | 18 | +21 | +0.581 |
| 11–30帧 | 6,462 | 39 | 13 | +26 | +0.402 |
| >30帧 | 14,158 | 12 | 4 | +8 | +0.057 |
| 无此前命中 | 85,155 | 22 | 8 | +14 | +0.016 |
| 标注有效区间中断 | 1,510 | 5 | 3 | +2 | +0.132 |

1–2帧绝对净增最多，而3–5帧覆盖率相对增量更高，需同时报告两种指标。参考间隔是固定参考轨迹的离线成功匹配年龄，不是物理遮挡时长。较长间隔组的净增可以来自其他阶段的状态演化，不代表W0直接支持长Lost恢复。

证据：[E11 · R6困难分层](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r6/report/REPORT.md)、[f8_difficulty_strata.csv](../../results/vttiny/thesis-finalization/r6/report/f8_difficulty_strata.csv)。

### 14.8 运行效率边界

R8在同一服务器RTX PRO 6000 Blackwell上，固定三段各100帧有效测量窗口（300帧）、各方法重复3次，比较完整链路。BG_R_low10与Final：

| 方法 | 缓存后端FPS | 缓存P95/ms | 在线端到端FPS | 在线P95/ms | 观测显存峰值/MiB |
|---|---:|---:|---:|---:|---:|
| BG_R_low10 | 104.438 | 34.693 | 15.202 | 126.139 | 3,944 |
| Final | 93.998 | 37.686 | 15.064 | 129.210 | 3,944 |

归档报告Final相对BG_R在线平均时延增加0.600ms、P95增加3.071ms，观测显存峰值持平。该组比较反映固定完整底座开启W后的实测系统代价，非W独立模块单独FPS。缓存后端不计在线重估及检测特征提取，不能与在线端到端混用；在线等价性状态与固定片段限制见原报告。Jetson Orin NX尚无本轮实测数据。

证据：[E16 · R8运行效率](../../results/vttiny/thesis-finalization/r8/README.md)。

---

## 15. 与原始 BoT-SORT 的方法差异

| 维度 | 原始 BoT-SORT | W0 |
|---|---|---|
| 检测准入 | 固定高低分门限 | 保持原门限，独立接纳真实S0 |
| 适用轨迹 | 原生关联与Lost找回 | 仅帧首确认活跃且当帧新失配旧轨 |
| 历史依据 | 正式轨迹状态 | 正式状态及独立常规历史锚点 |
| 额外资格 | 原生生命周期 | 锚点成熟、新鲜性、一次授权 |
| 空间准入 | 原生低分IoU | 正式、锚点及适用备用框一致性 |
| 所有权 | 原生分配 | 保护已用/预留、近重复及弱框几何组 |
| 评分 | 原生匹配 | 受约束IoU效用及一对一拒绝式分配 |
| 更新 | 常规真实检测 | 通过验证后追加真实S0正式更新 |
| 反馈 | 原生状态演化 | W弱框不直接更新锚点，每周期一次授权 |
| 最终整理 | 原生整理 | 私有预演、其他输出与列表保护 |
| 外观 | 原生ReID及更新 | W不提取弱框额外外观、不写记忆 |
| ID与历史 | 原生机制 | 不新建ID、不插值补写历史、不预测冒充真实 |

---

## 16. 建议的论文组织与命名

### 16.1 三个递进组成

- **W-A 独立可靠历史锚点与有限授权机制。** 解决正式状态可能受到弱反馈影响的问题；用常规真实观测独立维护KF参考，连续支持、成熟度、新鲜性、一次授权及重建。
- **W-B 多重几何一致性与所有权约束的弱观测准入。** 解决真实弱目标响应与低分干扰混杂；正式/锚点/备用门，常规及预留检测保护、候选分组及全局一对一。
- **W-C 基于状态提交保护的弱量测闭环反馈。** 解决仅增加当帧输出无法充分维持后续关联的问题；真实量测重激活，原ID、外观与已有输出保护，成功后消耗锚点授权。

可靠历史授权 → 受约束弱观测准入 → 正式状态反馈。建议不将三个内部子机制重复包装为三项主创新。W1–W3为历史评分版本，不用于上述内部编号。

中文名称建议：**基于可靠历史锚点的受约束弱观测续接模块**。

英文名称暂定：Reliable Anchor-guided Weak Observation Continuation（RAWOC），亦可简化为 Anchor-guided Weak Observation Continuation（AWOC）。与B的STIR、G的RAMC-AG一样，仅为命名建议，后续统一确定完整算法和正式论文名称。

### 16.2 核心公式建议

| 核心公式 | 体现机制 |
|---|---|
| 真实S0集合 | 与直接降低原生门限区分 |
| 独立锚点状态、预测及GMC | 常规历史参考的构建与传播 |
| 成熟条件、新鲜性、有限授权 | 限制弱证据直接自我授权 |
| 正式—锚点及弱框多重几何门 | 受约束观测准入 |
| 所有权、几何组及拒绝式指派 | 避免重复使用观测 |
| 原生真实量测反馈 | 解释后续状态与关联资格改变 |
| 提交不变量 | 原身份、外观、其他输出及列表保护 |

原生KF公式用于说明反馈原理，不是独立新的滤波算法。W0的创新重点是可靠历史与反馈控制，而非新打分函数、复杂外观融合或调节KF噪声。

### 16.3 论文贡献表述素材（非最终正文）

针对海上落水弱小目标观测质量时变、检测响应间歇性退化以及低置信度观测可能引发错误状态传播的问题，提出一种基于可靠历史锚点的受约束弱观测续接方法。首先，构建由连续常规观测独立维护的历史锚点，并建立锚点成熟度、新鲜性及有限续接授权机制，避免弱观测直接参与可靠历史证据的重建；其次，结合正式运动预测、独立历史锚点与适用的备用几何参考，对原生关联范围之外的真实弱观测进行空间一致性验证，并通过检测所有权保护及一对一关联实现选择性准入；最后，设计基于私有轨迹预演的状态提交保护机制，在保持原有身份、外观状态及其他轨迹输出的条件下，将通过验证的弱量测反馈至正式跟踪状态，从而改善弱小目标在间断观测条件下的轨迹连续性，并限制不可靠弱观测的累积传播风险。

正式论文应紧接真实实验结果：W0在不同底座下均减少FN、提高HOTA和IDF1，伴随FP增长；相比直接降阈值提供更受约束的工作点，但不是全指标最优。不要宣称所有弱观测正确、各项工程约束均独立显著有效或不同真实海况已验证。

---

## 17. 源码、实验证据与配套图表索引

### 17.1 冻结源码及原始位置

完整文件来源及Git blob见 [W/manifest.json](../modules/W/manifest.json)。以下按本轮读取的冻结源码版本列出，阅读副本不能代替原始执行入口。

| 冻结阅读文件 | Git blob | 机制 |
|---|---|---|
| [r41_online.py](../modules/W/code/r41_online.py) | `3a998ecd6177e562827c4d2999d7669b7f3bd531` | finish_before_output、锚点更新、S0准入、预算、诊断 |
| [r4_online.py](../modules/W/code/r4_online.py) | `6918f8f35d9e702d3874aed19efc98348ef8bd88` | Anchor、advance、native_preview、transact |
| [r31_engine.py](../modules/W/code/r31_engine.py) | `0e229fb2a77136239c7a8eddf00bbe32779821d4` | W0效用、几何组一对一、历史评分对照 |
| [capture.py](../modules/W/code/capture.py) | `0c912f7e37eae7ce10042b6985582c00ff43d659` | 原分带、帧首状态、真实行号、正式与备用预测、常规事件 |
| [score_features.py](../modules/W/code/score_features.py) | `426b951e86cfdab2f43ac4f937aef08c63e1ddbc` | 几何分组、稳定排序、历史运动/外观诊断 |
| [r42_online.py](../modules/W/code/r42_online.py) | `0d08bd9a4d326630922ec642991746c4ef2096f4` | relaxed_anchor、emit_only消融 |
| [wem_r4_1_protocol.json](../modules/W/code/wem_r4_1_protocol.json) | `1619f271c185206ff877896843ec0e2419ad722a` | R4.1固定协议、评分参数 |
| [wem_r4_2_protocol.json](../modules/W/code/wem_r4_2_protocol.json) | `3e9e47166cf481ebbb43e7fb2d63fb91447c7354` | R4.2三类强对照定义 |
| [r5_native_core.py](../modules/common/code/r5_native_core.py) | `c06bec915ebe339fd32824b8598b2bcf8e1f18fc` | 无B底座及G/W的真实适配 |
| [公共集成](../modules/common/README.md) | 见公共manifest | 全流程、执行顺序、实际复现入口 |
| [W README](../modules/W/README.md) | 本分支 | 最终定义、实验结论、冻结导航 |

原始路径分别为 `tools/research/wem_r41/online.py`、`tools/research/vttiny_wem_r4/online.py`、`tools/research/wem_r31/engine.py`、`tools/research/vttiny_wem_r3/observer/capture.py`、`tools/research/vttiny_wem_r3/score_features.py`、`tools/research/wem_r42/online.py` 及 `configs/research/wem_r4_1_protocol.json`、`configs/research/wem_r4_2_protocol.json`。完整历史入口见 `tools/run_wem_r41.py`、`tools/run_wem_r42.py` 及R5–R8复现手册。

### 17.2 已有引言证据及实验原始入口

| 引言证据 | 归档入口 | 对应内容 |
|---|---|---|
| E03 | [D3诊断](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md) | 恢复后首次中断、检测可用性 |
| E06 | [R5-A全因子](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)；[W条件增量](../modules/W/experiments/conditional_effects_W.csv) | 四种组合的W增量，R关闭 |
| E08 | [R5-B](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/b-threshold/report/REPORT.md)；[四组指标](../modules/W/experiments/r5_threshold_tradeoff.csv)、[配对差值](../modules/W/experiments/r5_threshold_pairwise.csv) | 原生低阈值强对照及FP–FN工作点 |
| E09 | [R4.2](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/wem_r4_2/full_20261128/README.md)；[五组指标](../modules/W/experiments/r42_comparison.csv)、[组件差值](../modules/W/experiments/r42_component_deltas.csv)、[曝光](../modules/W/experiments/r42_exposure.csv) | 锚点整体消融、正式反馈、逐帧案例 |
| E10 | [R5-C](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/c-attribution/REPORT.md)；[覆盖](../modules/W/experiments/r5_coverage_summary.json)、[新增来源](../modules/W/experiments/r5_gains_by_origin.csv) | 730弱提交、覆盖、原ID、FP及换号归因 |
| E11 | [R6](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r6/report/REPORT.md)；[F8数据](../../results/vttiny/thesis-finalization/r6/report/f8_difficulty_strata.csv) | 目标尺度与参考间隔分层 |
| E12 | [R7](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r7/README.md)；[事件](../../results/vttiny/thesis-finalization/r7/case_events.csv)、[原图卡索引](../../results/vttiny/thesis-finalization/r7/case_index.csv) | 0327正例、0339两例、0181反馈反例 |
| E15 | [R4.1](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/wem_r4_1/full_20261128/README.md)；[十组指标](../modules/W/experiments/r41_comparison.csv)、[组件增量](../modules/W/experiments/r41_component_deltas.csv) | W1/W2无增量、W3退化 |
| E16 | [R8](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r8/README.md) | 缓存后端和完整在线效率，不是NX部署 |

### 17.3 配套图表清单

| 临时图号 | 文件 | 性质与用途 |
|---|---|---|
| W-01 | [W01_module_position.svg](../figures/method_W/W01_module_position.svg) | 原理：研究定位 |
| W-02 | [W02_score_degradation.svg](../figures/method_W/W02_score_degradation.svg) | 教学：间歇检测响应退化 |
| W-03 | [W03_score_bands.svg](../figures/method_W/W03_score_bands.svg) | 原理：原生分带及S0来源 |
| W-04 | [W04_lifecycle_gap.svg](../figures/method_W/W04_lifecycle_gap.svg) | 教学：一次失配的状态传播 |
| W-05 | [W05_d3_detection_availability.svg](../figures/method_W/W05_d3_detection_availability.svg) | 实测：D3检测可用性 |
| W-06 | [W06_threshold_motivation.svg](../figures/method_W/W06_threshold_motivation.svg) | 实测：阈值及W取舍动机 |
| W-07 | [W07_architecture.svg](../figures/method_W/W07_architecture.svg) | 原理：总体结构 |
| W-08 | [W08_dual_state_anchor.svg](../figures/method_W/W08_dual_state_anchor.svg) | 原理：独立历史双状态 |
| W-09 | [W09_anchor_maturation.svg](../figures/method_W/W09_anchor_maturation.svg) | 原理：锚点成熟条件 |
| W-10 | [W10_anchor_lifecycle.svg](../figures/method_W/W10_anchor_lifecycle.svg) | 原理：有限授权及重建 |
| W-11 | [W11_multi_geometry.svg](../figures/method_W/W11_multi_geometry.svg) | 数学示例：多重几何准入 |
| W-12 | [W12_state_feedback.svg](../figures/method_W/W12_state_feedback.svg) | 原理：仅输出与正式反馈 |
| W-13 | [W13_transaction_preview.svg](../figures/method_W/W13_transaction_preview.svg) | 原理：私有预演及提交保护 |
| W-14 | [W14_feedback_positive_case.svg](../figures/method_W/W14_feedback_positive_case.svg) | 实测：0327正式反馈正例 |
| W-15 | [W15_lower_threshold_fp_chain.svg](../figures/method_W/W15_lower_threshold_fp_chain.svg) | 实测：0339阈值误报链 |
| W-16 | [W16_anchor_rejection_case.svg](../figures/method_W/W16_anchor_rejection_case.svg) | 实测：0339锚点成熟度 |
| W-17 | [W17_scoring_ablation.svg](../figures/method_W/W17_scoring_ablation.svg) | 实测：W0–W3消融结论 |
| W-18 | [W18_factorial_effects.svg](../figures/method_W/W18_factorial_effects.svg) | 实测：四种条件增量 |
| W-19 | [W19_anchor_ablation.svg](../figures/method_W/W19_anchor_ablation.svg) | 实测：锚点三项整体消融 |
| W-20 | [W20_feedback_ablation.svg](../figures/method_W/W20_feedback_ablation.svg) | 实测：仅输出与正式反馈消融 |
| W-21 | [W21_threshold_pareto.svg](../figures/method_W/W21_threshold_pareto.svg) | 实测：FP–FN工作点 |
| W-22 | [W22_candidate_exposure.svg](../figures/method_W/W22_candidate_exposure.svg) | 实测：候选曝光及提交 |
| W-23 | [W23_commit_outcomes.svg](../figures/method_W/W23_commit_outcomes.svg) | 实测：弱提交当帧匹配 |
| W-24 | [W24_coverage_attribution.svg](../figures/method_W/W24_coverage_attribution.svg) | 实测：覆盖与身份归因 |
| W-25 | [W25_size_strata.svg](../figures/method_W/W25_size_strata.svg) | 实测：尺度分层 |
| W-26 | [W26_reference_gap_strata.svg](../figures/method_W/W26_reference_gap_strata.svg) | 实测：参考匹配间隔 |
| W-27 | [W27_integrated_pipeline.svg](../figures/method_W/W27_integrated_pipeline.svg) | 原理：整体执行与反馈 |

图表均由此前确认的对话机制及真实归档数据重新绘制为静态矢量素材，非原始视频截图。正式论文编号、最终排版、原始真实图卡选取和统一视觉规范留在04阶段。

---

## 18. W 模块结论及实验边界

W0的研究闭环为：海上弱小目标检测响应时变 → 原生准入排除真实弱框及短时生命周期断裂 → 无条件降阈值可能反复错误反馈 → 独立常规历史锚点及有限授权 → 多重几何和所有权约束 → 真实弱量测受保护的正式反馈 → 全因子、锚点消融、仅输出消融、阈值强对照与真实正反案例。

| 评价维度 | 当前判断 |
|---|---|
| 现实针对性 | 明确，面向高空微小目标的短时退化观测 |
| 方法逻辑 | 历史授权、观测准入、状态提交形成完整闭环 |
| 实验支撑 | R4.1/R4.2与R5–R7；保留失败和负向消融 |
| 主要增量 | 四种组合均减少FN并提高HOTA、IDF1；完整底座净增510命中 |
| 反馈证据 | 正式反馈相对仅输出减少176个FN、增加211个FP |
| 阈值取舍 | 相对.075/.05少FP、少IDSW、多FN，HOTA/IDF1更低 |
| 主要不足 | 730提交中384次当帧未匹配；FP仍增加；部分规则未被充分激发；真实海况泛化待验证 |

重点论证三项证据：锚点整体消融、正式反馈消融、原生低阈值强对照。这三项能分别支持为何需要可靠历史、为何不仅仅输出弱框、为何选择受约束而非无条件降低门限。不能把“受约束”解释为不存在FP、所有未来状态安全或所有条件的独立性能贡献均得到证明。

本轮仅依据冻结代码和真实结果整理方法素材，不重新运行实验，不改变最终W0及历史对照配置。图表未作最终论文排版审校。英文命名及W-A/B/C组织仍属写作建议。

---

## 19. B、G、W 三个创新模块的研究逻辑与实际集成

### 19.1 功能层次的统一

| 层次 | 模块 | 主要问题 | 设计回应 |
|---|---|---|---|
| 空间预测层 | G | 非稳定背景下相机补偿与目标预测不可靠 | 背景留出验证、多候选变换、双重几何关联保护 |
| 观测更新层 | W | 检测响应退化及弱量测错误反馈 | 独立历史锚点、有限授权、多重准入、正式反馈 |
| 身份恢复层 | B | 失联后单帧身份证据不足 | 尺度感知残余短轨迹、多时刻联合验证、竞争约束 |

科学主线可凝练为：

$$
\boxed{\text{空间一致性}+\text{观测连续性}+\text{身份一致性}.}
$$

三个模块针对在线状态估计与跨帧关联的不同环节；效果相互影响，不假设独立增量能直接线性相加。额外R是B/G组合保护，不是第四个核心创新。

### 19.2 实际执行顺序

![三模块集成流程](../figures/method_W/W27_integrated_pipeline.svg)

**图 W-27　最终整体算法的实际运行逻辑（机制示意）。** G在预测与原生低分阶段生效，R限制适用Lost高分找回与B恢复；B及正常起轨优先；W位于正式输出整理前。W历史锚点随当前所选GMC同步预测，只有常规接受事件维护锚点。

最终：RGB-T融合检测、RGB ReID（RGB坐标） → 原生KF预测及G相机补偿 → 原生高/低分、未确认关联（适用G/R） → B身份恢复（适用R）及正常起轨 → W0弱续接及原生整理预演 → 正式输出、锚点维护与下一帧状态反馈。

G、W、B的功能层次不等于代码调度顺序。最终方法不包含独立IR ReID、历史A/C2、预测外推、KF重估、W1–W3、TCMO及其他未经定型的实验模块。

至此，引言及B/G/W详细方法素材均已归档。后续03阶段可统一组织全因子、阈值强对照、内部消融、分层、横向对比、错因归因与运行效率；04阶段选择真实原始视频案例并统一正式论文插图。当前仍处于研究素材整理阶段，尚未形成正式论文初稿。
