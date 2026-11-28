# 海上落水目标跟踪引言研究素材与问题定位

面向毕业论文后续写作的独立交接文档 · 非论文初稿

> 转换说明：依据已交付的《海上落水目标跟踪_引言研究素材与问题定位.docx》全部正文、表格及超链接转换。保留 E01–E16 编号、原章节次序和原证据提交。省略 Word 的分页装饰；D1 插图按原表重绘为 SVG。更新主写作分支名称，依据原表精确对照将 R 说明中的“在 B 上加 R”明确为“在 B+G 上加 R”；不修改实验数值或新增实验结论。

使用范围：仅针对已经完成实测验证的 B、G、W 三个跟踪模块。TCMO 独立多模态观测研究暂不纳入；本文件不重新开展实验，不将理论动机写成已证实的海试结论。

核心研究问题：复杂海况与无人机动态观测条件下，如何获得可靠、连续且身份一致的落水弱小目标视觉轨迹？

### 阅读与复用方式

| 部分 | 用途 |
| --- | --- |
| 01 研究定位 | 明确跟踪在“搜索—检测—跟踪—搜救决策”中的价值。 |
| 02 问题映射 | 现实困难 → 基线失效 → 科学问题 → 对应改进。 |
| 03–05 三个模块 | 按 G、W、B 顺序保留问题诊断、具体机制及其可查实验依据。 |
| 06 统一研究逻辑 | 说明三个模块的功能边界、作用互补性及最终组合。 |
| 07 证据索引 | 冻结提交、精确文件路径、实验组、对照及后续使用限制。 |

### 资料快照与实验口径

仓库：fushiqinghua/BOT-SORT-Plus；主写作分支：`paper_writing`（自 `research/vttiny-thesis-finalization` 的 c739cc8 冻结派生）。

证据冻结提交：[fb3f6967d010633af95fd3bf6ac14b86bc30e0fb](https://github.com/fushiqinghua/BOT-SORT-Plus/commit/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb)

R5–R8 汇总入口：[results/vttiny/thesis-finalization/README.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/README.md)

主要实验：VT-Tiny-MOT 官方测试划分，30 段、12,590 输入帧、179,772 有效 GT 实例帧；该划分已用于开发与选模，按开发评测解释。跟踪使用固定 YOLO11-M RGB-T 融合检测、RGB ReID 及 RGB 官方真值，全类别合并 TrackEval COMBINED_SEQ。HOTA、IDF1 等以百分制报告，差值为百分点；FP、FN、IDSW 为计数。

标记说明：正文 [E01]–[E16] 为可点击的仓库证据入口，附录列出批次、组别及相对路径；“场景动机”“数学示例”“已有实证”严格区分。研究总结报告和中期报告用于任务定位，不混入不同实验协议的历史 Precision 数值。

## 01  研究定位：为什么检测之后仍需跟踪？

### 1.1  在三项研究中的位置

搜索规划解决“去哪里找”，多模态检测解决“当前图像中是否存在可疑目标”，跟踪解决“如何将离散观测变成可靠的跨帧轨迹”。中期报告将跟踪定位为检测触发后的短时确认、误检抑制及低空复核支撑，研究总结报告 §4.8.1–4.8.3 进一步明确检测驱动在线跟踪、跨帧关联与相机运动补偿的需求。

| 任务阶段 | 输入与核心输出 | 与本章关系 |
| --- | --- | --- |
| 自主搜索规划 | 漂移概率、航迹与搜索区域 | 将传感器引导至高可能区域 |
| RGB-T 落水目标检测 | 同步图像；单帧框及置信度 | 提供当前时刻真实观测候选 |
| 目标时序跟踪 | 历史状态、检测、外观与运动；轨迹 ID、位置序列 | 本章：可靠预测、连续观测、身份恢复 |
| 定位、复核与救援引导 | 视觉轨迹＋外部姿态/定位、任务策略 | 下游应用需求，非本章直接实证指标 |

### 1.2  从单帧检测到时序感知的必要性

| 研究意义 | 具体作用与边界 |
| --- | --- |
| 持续观测与目标确认 | 单帧可疑响应可能来自背景干扰，跨帧证据有助于复核；持续响应本身不保证真实目标。 |
| 避免重复发现与失联 | 在暂时遮挡或检测退化后尽量保持原身份，减少重复起轨和确认。 |
| 支撑连续定位 | 持续输出图像坐标，为结合平台、云台姿态的地理定位提供输入。 |
| 支撑任务决策 | 为持续观察、低空复核、失联后局部重搜索和救援引导提供信息。 |

### 1.3  研究对象与边界

本章关注在线 MOT 的图像平面位置、观测连续性和身份一致性，不等同于海面真实地理运动估计，也不等同于遇险状态识别。三模块共享 RGB-T 检测前端，但 G、B、W 不直接读取独立热红外特征。实际海试中的热红外、近红外或多光谱条件需分别验证。

项目材料来源：《中期报告.pdf》研究内容与跟踪任务定位；《海上搜救研究总结报告_v2.docx》§4.8 海上遇险小目标视觉跟踪算法研究。

## 02  从现实困难提炼科学问题

海上无人机观测的关键不是笼统的“场景复杂”，而是识别现实因素如何破坏检测驱动跟踪对稳定空间参考、有效观测及可辨识身份的假设。三个层次具有递进关系，但问题与模块并非一一排他：错误空间预测可能导致失配，失配又可能造成身份中断。

![海上无人机弱小目标跟踪的现实困难—算法失效—科学问题—改进模块映射](../figures/intro_problem_mapping.svg)

**图 I-1　现实难题、科学问题与改进方案的总体映射（研究素材图，正式编号待定）。** 自上而下依次是现实因素、基线失效表现、凝练的科学问题、对应模块和预期作用；三列汇聚于可靠连续目标跟踪。橙色 G 关注空间一致性，绿色 W 关注观测连续性，蓝色 B 关注身份一致性。该图按此前对话中的完整图恢复截图顶部内容，并重绘为可编辑 SVG；它不是定量结果、真实海试图或程序执行顺序。

读图时应结合真实问题诊断，不能只从模块名称倒推研究动机：

- **G：空间预测是否可信？** D2 在冻结 `B_early_moderate` 的 9,675 个同状态比较帧中，原生 SOF 补偿使 5,337 帧中心误差减小、4,338 帧增大（其中 229 帧恶化超过 1 px）。这说明原生补偿整体有益但存在局部失效，因而需要可靠性评估，而非无条件改用新的匹配器。见 [E01 · v0.4 D2](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)。
- **W：当前弱观测是否还能被可信利用？** D3 的 210 个可观察首次中断中有 188 个缺少满足几何与分数要求的检测；其中 89 个已有足够重叠的框但分数不在跟踪可用区间。R5-B 的 `BG_R_low10`、`BG_R_low075`、`BG_R_low05` 与 `Final` 又表明降阈值有召回收益，也伴随误报与身份风险。这是受约束弱续接的直接问题依据，不代表 W 可以补出完全不存在的检测。见 [E03 · v0.4 D3](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)、[E08 · R5-B](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/b-threshold/report/REPORT.md)、[E09 · W R4.2](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/wem_r4_2/full_20261128/README.md)。
- **B：重新出现的候选是否属于旧身份？** D1 中距最近一次真实观测 11–30 帧的 1,511 个同身份可配对轨迹帧，预测中心误差中位数达 14.157 px，而检测为 0.818 px。此证据说明失联后单时刻预测可靠性下降，支持引入短轨迹时序证据，而非声称已证实所有身份错误均来自海浪遮挡。见 [E02 · v0.4 D1](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)。

下表进一步将图中的三条研究主线与具体方法对应；各模块的作用和代价见第 03–05 节及 E06 等证据。

| 现实困难 | 基线失效与科学问题 | 对应改进及主要目标 |
| --- | --- | --- |
| 无人机平移、姿态和云台变化；海浪/反光使背景难以稳定匹配 | 空间预测偏离；GMC 估计可能错误。科学问题：动态非稳定背景下，如何评估相机补偿可靠性并保持空间状态一致？ | G：可靠性评估、候选变换选择、双几何确认。主要改善空间关联与换号风险。 |
| 目标像素少、部分浸没、水花遮挡、姿态与检测响应波动 | 真实弱框被固定阈值排除；盲目降低阈值会引入错误量测并传播。科学问题：如何可信利用退化观测并约束状态反馈？ | W：可靠历史锚点、弱框准入、一对一、有限续接与真实状态更新。主要改善覆盖和短时连续性。 |
| 目标间断可见、重新出现；外观信息弱、相似干扰多 | 失联后预测误差累积，单次关联易错接或重复起轨。科学问题：如何利用多时刻证据恢复原身份？ | B：尺度感知几何、残余检测短轨迹、时序联合验证及有条件提前恢复。主要改善恢复与身份一致性。 |

### 2.1  统一的状态估计视角

把在线跟踪抽象为三个互相联系的不确定性来源：预测状态 x̂⁻（状态转移与空间参考）、观测准入 a（当前量测是否值得接纳）、身份关联 π（观测属于哪条旧轨迹）。G、W、B 分别针对这些环节。此处符号是研究问题的概念化表达，不表示现有实现构成一个联合概率优化模型。

| 空间一致性 G | 观测连续性 W | 身份一致性 B |
| --- | --- | --- |
| 预测在哪里？ | 是否还有可信观测？ | 重新出现的是谁？ |
| 可靠空间参考 | 选择性量测反馈 | 因果时序身份验证 |

空间上保持可靠预测，时间上维持连续观测，身份上实现一致恢复。

场景动机来自项目材料与 SeaDronesSee 海上基准、VT-Tiny-MOT 无人机小目标基准；具体失效证据来自本仓库诊断，而不是将公共数据中的所有错误直接解释为风浪、反光或浸没。

## 03  G：相机运动干扰与空间状态一致性

### 3.1  现实因素及失效链

落水人员真实运动与无人机机体平移、姿态变化、云台转动及视角变化共同决定图像位移。海面波纹、飞沫和反光又使背景匹配难以满足静态刚性假设。原生 BoT-SORT 已具有 GMC；关键问题不是简单地引入补偿，而是补偿本身可能不可靠，从而给预测和关联带来系统偏差。G 不估计真实海流或完整三维相机运动。

### 3.2  小目标的尺度敏感性（数学示例）

等尺寸正方形框边长 s，仅有水平偏差 d 时（0≤d<s），IoU=(s−d)/(s+d)。若 d≥s 则 IoU=0。IoU≥0.5 等价于 d≤s/3。相同绝对像素偏差对小目标更致命。

| 边长 s | 偏差 d=3 px 时 IoU | IoU≥0.5? | 含义 |
| --- | --- | --- | --- |
| 8 px | 0.455 | 否 | 小框仅3像素偏差即越过门限 |
| 16 px | 0.684 | 是 | 关联余量有限 |
| 32 px | 0.829 | 是 | 相同偏差相对影响较小 |

实测背景：R6 的有效 GT 中，等效边长 s=√(wh) 小于 8 px 有 86,974 个，小于 16 px 合计 149,208 个（约 83.0%）。该值是公共数据的目标实例帧分布，不是海试落水人员专属尺度统计。

证据定位：[[E11]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r6/report/REPORT.md)  R6/F8，gt_size 的 lt8 与 8_to_lt16，GT 支持数共 179,772。

### 3.3  问题定位证据：D2 原生 SOF 补偿并非总是有利

| 统计口径 | 数量 | 进一步说明 |
| --- | --- | --- |
| 可比较的同状态帧 | 9,675 | 同一轨迹状态，对比补偿前后中心误差 |
| 中心误差减小 | 5,337 | 改善超过1 px：464帧 |
| 中心误差增大 | 4,338 | 恶化超过1 px：229帧 |

D2 帧内均值变化的跨帧均值为 −0.430 px，中位数 −0.006 px；原生 GMC 整体有益，但存在局部失效。误差变大包含很小的变化，不能将 4,338 帧都称为严重错误。DJI_0173_2 同状态平均变化 +0.665 px，131 帧恶化超过 1 px；DJI_0277_2 为 −3.089 px。

证据定位：[[E01]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)  历史 v0.4 D2；同状态原生 SOF 补偿前/后，冻结 B_early_moderate，非最终 G 效果。

科学问题：动态且非稳定观测背景下，如何评价运动补偿可靠性，并维持弱小目标跨帧预测与空间关联的一致性？

## 03  G：研究机制及验证证据

| 科学子问题 | 实际实现及解决方式 |
| --- | --- |
| 如何知道补偿不可靠？ | 检测框屏蔽前景；4×4 空间分区，使用留出的背景光流点评估重投影残差。足够支持（≥12点、≥4格）时，中位残差>1 px 或 P80>2 px 触发。 |
| 不可靠时如何处理？ | 比较原生 SOF、恒等变换（跳过补偿）与 SuperPoint/LightGlue 重估的仿射候选。候选满足几何有效性且中位残差改善≥max(0.35 px,20%)、P80 恶化≤0.25 px 才采用；无合格候选则保持原生。 |
| 如何防止新变换引入误接？ | 当使用 LightGlue 且与备用变换不同，对低分关联同时检查所选及备用预测框 IoU≥0.5；备用是合格恒等变换，否则原生 SOF。原有 KF 不变。 |

R（长间隔重连保护）作为 G 与 B 的组合保护，针对超过恢复窗口且暴露于相机补偿变更的 Lost 轨迹进一步限制边缘匹配。R 不属于三因子中的 G_core，不应把其收益归给纯 GMC，也不需单独包装为第四项创新。

证据定位：[[E04]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/gmc/02-factorial/实验报告.md)  ·  [[E05]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/gmc/README.md)  ·  [[E07]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/t3-f5/README.md)  具体阈值与代码索引见附录 M-G。

### 3.4  实证：独立 G 与条件增量

| 开启 G 的比较 | ΔHOTA | ΔIDF1 | ΔFN | ΔFP | ΔIDSW |
| --- | --- | --- | --- | --- | --- |
| G − N | +0.0994 | +0.1721 | −48 | +4 | −25 |
| BG_core − B | +0.0205 | +0.0025 | −39 | +105 | −16 |
| GW − W | +0.1037 | +0.1908 | −49 | −21 | −24 |
| BG_core_W − BW | +0.0156 | −0.0013 | −46 | +129 | −16 |

证据定位：[[E06]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)  R5-A 四种条件下 G 的单因素增量。主收益是减少 IDSW（16–25 次），B 已启用时 HOTA 增量较小。

### 3.5  机制案例：为什么重估后还需要双重确认？

历史 GMC 第3轮 DJI_0030_2：第398帧 LightGlue 将低分候选与轨迹4的 IoU 从0.378提高到0.878，产生连续9帧误报；单帧撤回可消掉这9个 FP。撤回第409帧变换又使 GT2 在412帧重新换号。双重确认将该段 FP 从1,177降至1,168，并保住 GT2 原ID。这是局部反事实证据，不意味着所有替代变换都更好。

证据定位：[[E05]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/gmc/README.md)  GMC 第3轮（dual_low）；对照完整 adaptive GMC 与 dual_low 及单帧撤回。

R5 T3：在 B+G 上加 R，W 关/开两种条件均少103个 FP，IDSW 少6/4次，但 FN 多9/14。LightGlue、SOF 是已有技术；本章贡献是可靠性驱动选择及关联保护。

证据定位：[[E07]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/t3-f5/README.md)  BG_R_low10 − BG_core；Final − BG_core_W。

## 04  W：退化观测与短时连续性

### 4.1  现实因素及失效链

高空落水目标可见部分可能仅为头部、肩部或救生衣。少量像素、部分浸没、海面反光、水花遮挡、姿态和模糊变化均可能使同一物理目标的检测分数快速波动。目标持续存在不等于每帧都具有足够检测置信度。另一方面，背景干扰也可能连续出现，低分框的时间连续性本身不能证明真实身份。

BoT-SORT、ByteTrack 已采用高低分关联，故“利用低分框”不是新增科学贡献。本研究关注原有低分关联下限之外仍真实存在的检测，及其进入正式状态后的连锁影响。W0 不是预测插值、目标新生或重新生成检测。

科学问题：观测质量时变及检测响应间歇性退化时，如何利用可靠历史状态约束弱观测的接纳与反馈，维持轨迹连续性的同时限制错误状态传播？

### 4.2  与普通降阈值的机制区别

| 子问题 | W0 的实际机制 |
| --- | --- |
| 谁可以使用弱框？ | 帧首已确认活跃、经过原生关联、B 恢复及正常起轨后仍未获得常规观测的旧轨迹；不新建 ID，不处理任意长 Lost。 |
| 弱框是否与原轨迹一致？ | 独立常规历史锚点，前一帧常规观测、ready、unspent；锚点与正式预测 IoU≥0.5。S0 为实际缓存中约 0.05–0.10 且分带定义匹配的弱候选。弱框对正式预测、锚点及适用备用预测均满足 IoU 门。 |
| 如何防止重复占用？ | 排除原生/B 已用或预留候选及近重复框（IoU≥0.90）；每轨迹至多5个候选组，按几何效用全局一对一指派，允许不匹配。 |
| 如何控制状态反馈？ | 使用真实弱测量 re_activate 保持原ID、更新原 KF；私有副本预演并保护其他输出；一次弱续接后锚点 spent，不写常规历史或外观。重新有连续正常观测支撑方可再授权。 |

概念流程：连续正常观测建立锚点 → 短时弱观测准入 → 正式状态反馈 → 禁止弱证据自我授权 → 连续常规观测重建锚点。此为作用逻辑，不等于固定时刻总能重新捕获目标。

证据定位：[[E09]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/wem_r4_2/full_20261128/README.md)  ·  [[E15]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/wem_r4_1/full_20261128/README.md)  冻结 W0；W1 运动排序、W2 软外观无轨迹增量，W3 竞争门有退化，不写进最终机制。

机制边界：若没有真实可用检测框，W 无法凭空生成观测；它约束错误弱反馈而非保证消除误报。

## 04  W：阈值取舍与状态传播证据

### 4.3  强对照：简单降低低分阈值与 W0

| 组别（固定 BG_R） | HOTA | IDF1 | MOTA | FP | FN | IDSW |
| --- | --- | --- | --- | --- | --- | --- |
| low10：0.10，W关 | 38.8596 | 44.0828 | 25.7220 | 15,945 | 117,234 | 352 |
| low075：0.075，W关 | 39.1617 | 44.5939 | 25.7120 | 16,875 | 116,307 | 367 |
| low05：0.05，W关 | 39.2564 | 44.7332 | 25.4322 | 18,118 | 115,579 | 355 |
| Final：0.10，W0开 | 39.0339 | 44.2372 | 25.6842 | 16,523 | 116,724 | 352 |

W0 相对 low10：HOTA +0.1743、IDF1 +0.1544、FN −510、FP +578、IDSW 持平、MOTA −0.0378。相对 low075：FP 少352、IDSW 少15、FN 多417，HOTA/IDF1/MOTA 均较低；相对 low05：FP 少1,595、IDSW 少3、FN 多1,145，MOTA 高0.2520。四点均为 FP–FN 实测 Pareto 工作点；0.05 的 HOTA/IDF1 最高。W0 是受约束的折中，不是全面最优。

证据定位：[[E08]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/b-threshold/report/REPORT.md)  R5-B：BG_R_low10、BG_R_low075、BG_R_low05、Final。

### 4.4  设计依据：锚点和正式反馈的内部消融

| 对照（差值=前者−后者） | ΔHOTA | ΔIDF1 | ΔFP | ΔFN | ΔIDSW |
| --- | --- | --- | --- | --- | --- |
| relaxed_anchor − W0 | −0.0104 | −0.0641 | +449 | −95 | +9 |
| W0 − emit_only | +0.0838 | +0.0567 | +211 | −176 | 0 |

放宽三项锚点约束后独立回放提交946次（原730）；放宽组同状态多开放196条边、实际多提交191次，两种计数不可混同。锚点消融支持整体错误传播约束，不是每个条件的独立贡献。emit_only 正式更新0次、发布701个弱框，状态及原生事件与 BG_off 一致；完整反馈减少更多 FN，也增加 FP。

证据定位：[[E09]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/wem_r4_2/full_20261128/README.md)  R4.2：BG_W0_relaxed_anchor、BG_W0、BG_W0_emit_only、BG_off。

### 4.5  分层与逐帧归因

Final 提交730次，其中346次当帧匹配、384次当帧未匹配。相对 low10 新增646个 GT 命中、丢失136个，净增510；646中632个保持本组上次匹配 ID，6个换ID、8个首次匹配。343个增益来自弱提交当帧，17个来自当帧 B，286个在其他阶段。小于16 px 净增476（93.33%）；参考 gap 1–2帧净增376。分层是离线参考匹配间隔，不是真实遮挡时长。

证据定位：[[E10]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/c-attribution/REPORT.md)  ·  [[E11]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r6/report/REPORT.md)  R5-C / R6：Final − BG_R_low10。

## 05  B：间断观测与失联身份恢复

### 5.1  现实因素及失效链

落水目标可因波浪遮挡、视场变化或持续检测退化而失联；重新出现时，旧轨迹缺少真实量测校正，历史预测可能已偏离目标。无人机极小目标的身份外观信息有限，单次位置或外观判断不足以保证当前检测属于原目标。错误关联、漏恢复或过早起轨都可能破坏身份一致性。

### 5.2  问题定位证据：D1 失联间隔增长时预测误差显著增大

![D1 失联间隔与中心误差（基于原 Word 数据重绘，见下方原始数据表）](../figures/d1_prediction_error.svg)

图1  D1 实测中心误差中位数。分组为离散间隔桶，不是连续拟合曲线；同身份可配对样本，不代表全量 Lost。

| 距最近真实观测 | 可配对轨迹帧 | 预测中心误差 / px | 检测中心误差 / px |
| --- | --- | --- | --- |
| 1 | 57,274 | 1.097 | 0.985 |
| 2–3 | 1,070 | 1.625 | 0.879 |
| 4–10 | 1,313 | 2.273 | 0.820 |
| 11–30 | 1,511 | 14.157 | 0.818 |
| ≥31 | 133 | 22.783 | 0.844 |

D1 有历史身份锚点且当帧有真值的预测 68,060 个轨迹帧，其中 61,301 个具有同目标检测配对。11–30帧组预测中心误差中位数14.157 px，而检测中心误差0.818 px；预测位置不确定性增大不能直接等价于更宽门限就更可靠。D1 各组样本量不同，以上为描述性诊断。

证据定位：[[E02]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)  v0.4 D1，B_early_moderate；同身份预测和检测误差。

科学问题：在目标间断可见、预测误差累积且单帧身份表征不足时，如何借助跨帧时序证据实现旧身份的可靠恢复？

## 05  B：短轨迹证据驱动的恢复机制

| 实际机制 | 对应解决的问题 |
| --- | --- |
| 残余候选短轨迹构建 | 汇集常规高/低分关联后未被占用的观测；暂存潜在旧身份候选，避免过早新生。候选自身不分配公开 ID。 |
| 尺度感知几何 | 小框降低纯 IoU 权重，结合归一化中心距离与尺度差异；协方差仅扩展有界搜索门，不直接降低有限代价。 |
| 同帧预测与多时刻联合验证 | 对候选每次观测读取该时刻真实的历史预测；平均几何、可用外观与失联时间代价，避免由未来或当前反推历史。 |
| 有条件提前恢复 | 最近5帧≥3次观测为常规条件；连续2帧均有外观支持、最差几何代价≤0.42、最差外观代价≤0.55可提前恢复；仍需总成本与竞争门。 |
| 身份竞争与重激活 | Lost 恢复年龄2–30帧，成本<0.65；行列竞争间隔0.10，未成熟竞争者也参与。原生匹配优先，恢复用当前真实检测重新激活旧ID，不回填此前缺失输出。 |

成本为几何0.65、外观0.25（可用时）、时间0.10加权并按有效权重归一。当前或平均可信外观成本>0.65拒绝。独立候选保留、尺度门及恢复的详细公式留待方法素材部分。

证据定位：[[E14]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.3-c2-identity/03-b-recovery/README.md)  历史 B_ref 与 early_moderate；实际实现见附录 M-B。

### 5.3  全量消融：B 是主要 HOTA 和 IDF1 收益来源

| 开启 B 的比较 | ΔHOTA | ΔIDF1 | ΔFP | ΔFN | ΔIDSW |
| --- | --- | --- | --- | --- | --- |
| B − N | +0.9841 | +1.6089 | +2,546 | −2,381 | −48 |
| BG_core − G | +0.9051 | +1.4393 | +2,647 | −2,372 | −39 |
| BW − W | +0.9163 | +1.5059 | +2,436 | −2,151 | −58 |
| BG_core_W − GW | +0.8283 | +1.3138 | +2,586 | −2,148 | −50 |

证据定位：[[E06]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)  R5-A 四种条件下仅开启 B。四对 HOTA、IDF1 均提高且 FN、IDSW 均减少，FP 同时增加。

D3（历史 B_early_moderate）：935 次 B 恢复中302次端点同 GT、26次异 GT、607次未知。正确端点且10帧窗口完整的287次中77次全程保持原 ID。210个首次中断中188个没有满足几何和分数要求的可用检测（89.5%）。这既解释时序恢复的价值，也说明 B 不能解决所有真实观测缺失，未知身份不能算作正确或误报。

证据定位：[[E03]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)  D3 恢复端点与后续窗口；不是 R5 Final 的恢复计数。

## 06  统一研究逻辑与可用结论

### 6.1  功能边界与真实执行顺序

从轨迹生命周期解释：G 为正常及失联预测提供较可靠的空间参考；W 针对短时退化争取维持已确认轨迹；B 针对已经中断的轨迹，利用短候选轨迹验证后恢复原身份。实际源码中，G/KF 预测与原生关联在前，B 恢复及正常起轨后，W 在最终整理前补接。G→W→B 是问题层次，不是程序执行顺序。

| 比较维度 | W：连续性维持 | B：连续性恢复 |
| --- | --- | --- |
| 轨迹资格 | 帧首已确认活跃、当前失配 | Lost 且符合恢复时间条件 |
| 观测来源 | 原生关联范围外的 S0 真实弱框 | 原生未使用的残余高、低分检测 |
| 主要证据 | 可靠正常历史锚点＋当前弱观测 | 候选短轨迹与旧预测、外观记忆 |
| 主要风险 | 弱量测造成错误状态延续 | 错误重连或错误新身份 |
| 保护机制 | 所有权、有限续接、状态预演 | 候选保留、联合时序验证、竞争约束 |

### 6.2  组合效果与模块间关系

| 参考/最终组合 | HOTA | IDF1 | MOTA | FP | FN | IDSW |
| --- | --- | --- | --- | --- | --- | --- |
| N：原生 BoT-SORT | 37.8608 | 42.4507 | 25.7593 | 13,397 | 119,645 | 422 |
| Final：B+G+R+W0 | 39.0339 | 44.2372 | 25.6842 | 16,523 | 116,724 | 352 |
| Final − N | +1.1731 | +1.7864 | −0.0751 | +3,126 | −2,921 | −70 |

证据定位：[[E06]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)  ·  [[E08]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/b-threshold/report/REPORT.md)  ·  [[E11]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r6/report/REPORT.md)  R5-A 核心八组不含 R；R5-B / R6 中 Final 含 R。DetA +1.0549、AssA +1.2240 pp。

B×G 与 B×W 的 HOTA 二阶交互为负（分别 −0.0790/−0.0881、−0.0678/−0.0768）；功能互补伴随收益重叠，不能简单相加或宣称强正协同。W 的四个条件均有 HOTA/IDF1 及 FN 改善，但无 B 时 IDSW +8/+9，有 B 时 −2/−2；G 的优势更集中于换号，B 是整体收益主体。

证据定位：[[E06]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)  conditional_effects.csv、interactions.csv。

### 6.3  建议暂定命名

G：基于可靠性评估的自适应相机运动补偿与关联保护机制；W：基于可靠历史锚点的受约束弱观测续接机制；B：基于尺度感知与短轨迹时序证据的失联身份恢复机制。采用问题导向命名，后续根据整篇论文结构统一术语。

## 06  真实案例素材与论述边界

### 6.4  重点案例（可视化候选）

| 证据案例 | 现象及写作意义 |
| --- | --- |
| DJI_0327_3 / GT16，228–237帧 | W0 在228帧真实弱框（0.0747）输出 IoU约0.386，按CLEAR未匹配；229仍未匹配；230–236七帧原生低分同 ID 命中，237高分接回。emit_only 与 off 在230–236漏检。支持整体状态反馈的时序价值，不能证明单次更新独占全部因果贡献。 |
| DJI_0339_2 / ID2，47–54、94–100帧 | 降到0.05后49–53持续FP；放宽锚点后97帧仅一帧正常历史仍接纳弱框，原W0在97–98不输出，99经B恢复。解释错误延续与重新授权约束；实际对象身份待人工确认。 |
| DJI_0181_3 / GT22，57–61帧 | 58弱框命中，59完整反馈多一帧命中，60输出IoU约0.481仍低于0.5。展示反馈也会产生定位不足输出。 |
| GMC 第2/3轮，DJI_0109_1、DJI_0173_2、DJI_0030_2 | 分别用于跳过/重估收益、学习匹配不适用时回退、双几何保护；需从历史 GMC 原始图卡或服务器日志生成正式图。 |

证据定位：[[E12]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r7/README.md)  ·  [[E04]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/gmc/02-factorial/实验报告.md)  ·  [[E05]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/gmc/README.md)  R7 仅公开逐帧时间线和索引；真实 31 对同步 RGB/IR 图像及12页图卡在本地。

### 6.5  可以主张什么，哪些表述必须避免？

| 已获证据支持 | 尚不能主张 |
| --- | --- |
| G 减少身份切换；W 提升覆盖并提供受约束工作点；B 改善恢复与总体指标。 | 三模块所有指标全面最优；完全消除误报、遮挡或失联。 |
| 固定公开数据协议下，Final 相对 N HOTA/IDF1 提高；W 相对 off 的留一 HOTA/IDF1 正向。 | 独立盲测、统计显著性、SOTA、真实落水人员专属泛化；母视频映射尚未核验。 |
| 融合检测前端使用 RGB-T，跟踪后端采用已验证时序机制。 | G/B/W 独立利用红外特征；将 TCMO 待验证机制计入当前成果。 |
| 服务器 15.064 FPS 在线测量及 CPU 缓存后端94.0 FPS。 | Jetson NX 实测实时性；缓存速度等同端到端；将跟踪收益直接等同搜救成功率。 |

证据定位：[[E13]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/d-sensitivity/report/REPORT.md)  ·  [[E16]](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r8/README.md)  R5-D 逐序列留一是同域敏感性检验；R8 未做本轮 NX 实测。

写作顺序建议：先交代任务意义与三类现实难题，再用 D1/D2 和阈值、归因证据定位基线失效；由此提出科学问题与三项机制。详细算法、完整实验表和最终论文图表留待第二至第四部分素材整理。

## 07  仓库证据索引（1/3）

所有下列路径均相对于 fushiqinghua/BOT-SORT-Plus 仓库根目录，固定在 fb3f6967d010633af95fd3bf6ac14b86bc30e0fb。打开链接即可定位；新会话也可用“固定提交＋文件路径＋实验组”重新读取。此处为证据入口而非新的独立实验。

#### E01  [README.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)

results/vttiny/iterations/v0.4-motion-blur/README.md

v0.4 诊断 D2；冻结 B_early_moderate，原生 SOF 补偿前后同状态比较；D2_frame_effect.csv 与 D2 诊断明细。

#### E02  [README.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)

results/vttiny/iterations/v0.4-motion-blur/README.md

v0.4 诊断 D1；B_early_moderate，按距最近真实观测帧数分组，预测/检测同 GT 中心误差；D1_paired_by_group.csv。

#### E03  [README.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)

results/vttiny/iterations/v0.4-motion-blur/README.md

v0.4 诊断 D3；B_early_moderate 恢复事件、3/5/10 帧窗口及首次中断，D3_recovery_events.csv、D3_recovery_windows.csv、D3_complete_first_failure_candidates.csv。

#### E04  [实验报告.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/gmc/02-factorial/实验报告.md)

results/vttiny/iterations/v0.4-motion-blur/gmc/02-factorial/实验报告.md

GMC 第2轮：原生、仅跳过、仅 LightGlue、完整自适应 GMC；全量与 DJI_0109_1 / DJI_0173_2 特例。

#### E05  [README.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/gmc/README.md)

results/vttiny/iterations/v0.4-motion-blur/gmc/README.md

GMC 第3轮：主版本 dual_low；DJI_0030_2 逐帧诊断及单帧撤回；03-dji0030/diagnosis/frames.csv、03-dji0030/counterfactual/metrics_rows.csv。

#### E07  [README.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/t3-f5/README.md)

results/vttiny/thesis-finalization/r5/t3-f5/README.md

R5 T3/F5：历史七组 GMC 对照；R 保护条件增量；t3_arms.csv、t3_contrasts.csv、f5_data.csv。

### M-G  方法实现的核对入口

[experiments/vttiny_gmc/native_botsort_gmc_factorial_v1/gmc_variants.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/experiments/vttiny_gmc/native_botsort_gmc_factorial_v1/gmc_variants.py)  Selector、fit_lightglue、qualified：真实触发及选择规则。

[experiments/vttiny_gmc/native_botsort_gmc_factorial_v1/frozen_gmc.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/experiments/vttiny_gmc/native_botsort_gmc_factorial_v1/frozen_gmc.py)  POLICY、heldout、residual：背景验证点、阈值与重投影误差。

[experiments/vttiny_gmc/round3_joint/worker.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/experiments/vttiny_gmc/round3_joint/worker.py)  guard_low_cost / warp：双重确认与备用变换；R 的 high/recovery 保护另见下一索引。

## 07  仓库证据索引（2/3）

#### E06  [REPORT.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)

results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md

R5-A：N、B、G、W、BG_core、BW、GW、BG_core_W；R 关闭；factorial.csv、conditional_effects.csv、interactions.csv。

#### E08  [REPORT.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/b-threshold/report/REPORT.md)

results/vttiny/thesis-finalization/r5/b-threshold/report/REPORT.md

R5-B：BG_R_low10、BG_R_low075、BG_R_low05、Final；threshold_tradeoff.csv、pairwise.csv；FN–FP 实测散点。

#### E09  [README.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/wem_r4_2/full_20261128/README.md)

results/vttiny/wem_r4_2/full_20261128/README.md

W R4.2：BG_off、BG_W0、BG_lower_low、BG_W0_relaxed_anchor、BG_W0_emit_only；report/comparison.csv、report/component_deltas.csv、report/exposure.csv。

#### E10  [REPORT.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/c-attribution/REPORT.md)

results/vttiny/thesis-finalization/r5/c-attribution/REPORT.md

R5-C：Final 相对 BG_R_low10 及两档低阈值；coverage_summary.json、coverage.csv、gains_by_origin.csv、origin_counts.csv、switch_stage_counts.csv。

#### E11  [REPORT.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r6/report/REPORT.md)

results/vttiny/thesis-finalization/r6/report/REPORT.md

R6：T4 同检测对照及 F8 困难目标分层；Final 与 BG_R_low10，report/f8_difficulty_strata.csv。

#### E15  [README.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/wem_r4_1/full_20261128/README.md)

results/vttiny/wem_r4_1/full_20261128/README.md

W R4.1：B/BG × off、W0–W3；report/component_deltas.csv；验证 W1/W2 无额外增益、W3 退化。

### M-W  W0 的真实实现入口

[tools/research/wem_r41/online.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/tools/research/wem_r41/online.py)  ClosedLoop.finish_before_output、_update_anchors：轨迹资格、几何/所有权、续接预算和锚点。

[tools/research/vttiny_wem_r4/online.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/tools/research/vttiny_wem_r4/online.py)  transact/native_preview、Anchor：正式更新预演与状态保持。

[tools/research/wem_r31/engine.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/tools/research/wem_r31/engine.py)  W0 的 IoU utility、top5候选组、稳定平局与一对一指派。

## 07  仓库证据索引（3/3）

#### E14  [README.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.3-c2-identity/03-b-recovery/README.md)

results/vttiny/iterations/v0.3-c2-identity/03-b-recovery/README.md

历史 B 恢复消融：B_ref、early_moderate（B_early_moderate）、confirmed_early 等；evidence/all_methods.csv、evidence/early_counts.json。

#### E12  [README.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r7/README.md)

results/vttiny/thesis-finalization/r7/README.md

R7：四个案例窗口，DJI_0327_3 / DJI_0339_2 / DJI_0181_3；case_events.csv、case_index.csv；F9_case_timelines.pdf；原图卡仅本地。

#### E13  [REPORT.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/d-sensitivity/report/REPORT.md)

results/vttiny/thesis-finalization/r5/d-sensitivity/report/REPORT.md

R5-D：四组阈值/续接的逐序列、具名删段、单序列留一；grouped_sensitivity.csv、sign_distribution.csv；F7。

#### E16  [README.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r8/README.md)

results/vttiny/thesis-finalization/r8/README.md

R8：原生、B、BG_R 0.10、Final、BG_R 0.05；缓存后端与在线端到端各3次；report/t5_runtime.csv；NX 未实测。

### M-B  B 与组合保护的真实实现入口

[configs/botsort_plus/B_early_moderate.json](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/configs/botsort_plus/B_early_moderate.json)  最终 B 配置，不是历史 confirmed_early 或 motion2。

[botsort_plus/recovery.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/recovery.py)  RecoveryConfig / RecoveryMatcher：窗口、成本、早确认、竞争。

[botsort_plus/geometry.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/geometry.py)  GeometryConfig / geometry_cost：尺度自适应几何及有界不确定性搜索。

[botsort_plus/candidates.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/candidates.py)  CandidatePool 与短候选轨迹维护。

[botsort_plus/adapter_v2.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/adapter_v2.py)  update_v2：原生关联、B 恢复、正常起轨、最终整理。

[experiments/vttiny_gmc/b_gmc_recovery/forensics/lost_camera_margin.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/experiments/vttiny_gmc/b_gmc_recovery/forensics/lost_camera_margin.py)  LostCameraMargin：相机变更暴露与长间隔重连保护 R。

R5-A 的完整组别符号：N=原始 BoT-SORT（RGB ReID+SOF）；B=B_early_moderate；G=自适应 GMC+dual_low（无R）；W=W0；BG_core 与 BG_core_W 均无R；BG_R=evidence_both；Final=BG_R+W0。历史 W 归档的 BG 即 BG_R，不要与 BG_core 混用。

## 08  文献素材与新会话交接提示

以下文献用于建立研究问题的外部依据及已有方法边界。正式论文写作时需按学校参考文献规范核对作者、卷期、DOI、版本与原文表述。本文件保留上一轮已讨论的文献入口，不声称进行了新的系统综述。

[1] [SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water（WACV 2022）](https://openaccess.thecvf.com/content/WACV2022/html/Varga_SeaDronesSee_A_Maritime_Benchmark_for_Detecting_Humans_in_Open_Water_WACV_2022_paper.html)。海上无人机视觉基准与应用意义。

[2] [SeaDronesSee MOT Challenge](https://seadronessee.cs.uni-tuebingen.de/wacv23_SeaDronesSee_tracking)。反光、浪花、视角变化、小尺度跟踪挑战；查阅原始页面。

[3] [HGT-Track / VT-Tiny-MOT](https://arxiv.org/abs/2412.10861)。无人机可见光-热红外小目标跟踪数据和已有研究背景。

[4] [BoT-SORT: Robust Associations Multi-Pedestrian Tracking](https://arxiv.org/abs/2206.14651)。现有运动、外观与相机补偿框架；明确 G/B/W 的相对增量。

[5] [LightGlue: Local Feature Matching at Light Speed（ICCV 2023）](https://openaccess.thecvf.com/content/ICCV2023/html/Lindenberger_LightGlue_Local_Feature_Matching_at_Light_Speed_ICCV_2023_paper.html)。已有局部特征匹配技术；本研究非新设计 LightGlue。

[6] [ByteTrack: Multi-Object Tracking by Associating Every Detection Box（ECCV 2022）](https://arxiv.org/abs/2110.06864)。低分检测利用是既有思想；W 贡献为受约束准入和反馈。

[7] [Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking（CVPR 2023）](https://openaccess.thecvf.com/content/CVPR2023/html/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.html)。运动预测误差和间断观测问题；与 B 的时序验证区分。

### 新会话交接说明

使用本文时，以研究素材库为基础，而非将表格直接改写成论文初稿。先读取本文及仓库固定提交中的证据索引；再分别整理方法、实验、可视化三部分。实验组名、参考组、GT 范围和数据来源不得在后续会话中自行替换。若 TCMO 有新的实验结果，单独核对其研究分支后再更新。

本文件整理时已对照已提供的项目报告、R5–R8 公开结果与已查阅的具体源码；未重新运行私有原图、检测或跟踪实验。原始图片、完整真值、轨迹与运行缓存仍在实验环境。

下一份素材：三个改进模块的完整方法解读（原理、公式、伪代码、参数、实际源码和对应消融），不在本次文件中提前写成论文正文。
