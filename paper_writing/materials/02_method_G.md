# 模块 G：基于可靠性评估的自适应相机运动补偿与关联保护

> **海上落水目标跟踪 · 毕业论文研究素材 02-G**  
> **用途**：方法理解、论文后续写作、答辩准备；不是论文正式初稿。  
> **依据**：`paper_writing` 分支已有引言、G 模块冻结实现、D2 诊断、GMC 三轮专项研究、B/G 联合错因及 R5–R8 归档。  
> **最终实现**：G = adaptive GMC + `dual_low`；R 属于 B/G 联合长间隔重连保护，不计入 G_core 的独立增量。  
> **整理日期**：2026-11-29。依据已确认的对话方法素材直接归档，不修改算法或开展新实验。

## 00 阅读导览与版本口径

**核心思想：将传统固定相机运动补偿转化为可靠性驱动的空间变换选择与目标级关联风险控制。**

原始 BoT-SORT 已具有全局运动补偿（GMC）。G 并不是首次为跟踪器增加 GMC，也不是以更复杂的局部特征匹配器无条件替换原生光流。它首先判断原生补偿是否存在值得干预的背景运动残差，在具有充分验证支持时允许恒等变换和 SuperPoint + LightGlue 重新估计的部分仿射变换参与候选选择；然后在选择 LightGlue 且与保守备用变换不同时，约束原生低分关联，降低不安全的量测反馈风险。

| 阅读内容 | 对应章节 | 主要用途 |
|---|---|---|
| 研究定位、现实难题与基线失效 | §1–3 | 从海上无人机复合运动推导科学问题，以 D2 真实诊断定位原生 GMC 局部失效 |
| 总体设计 | §4 | 理解 G1 可靠性评估、G2 候选选择、G3 关联保护的递进关系 |
| 背景验证与运动变换 | §5–6 | 详细公式、参数、RANSAC、候选决策实例 |
| 正式状态补偿与双重几何门 | §7–8 | 区分背景估计质量与目标级关联质量 |
| 真实反事实案例及 B/G 联合保护 | §9–10 | 解释为什么保留有益补偿、拒绝不安全关联，并明确 R 边界 |
| 完整伪代码与参数 | §11 | 对应真实调用流程及实现 |
| 专项消融、条件增量与效率 | §12 | 实验证据与作用边界 |
| 论文组织、源码和证据索引 | §13–16 | 供后续写作、制图、复现与交接 |

### 00.1 冻结版本与实验协议

- 写作分支：[paper_writing](https://github.com/fushiqinghua/BOT-SORT-Plus/tree/paper_writing)，由 `research/vttiny-thesis-finalization` 的 `c739cc84a37d9073219d6bebd0e2f8b0afb023d2` 冻结派生。本轮归档前写作素材提交为 `a8e889f298d5cddfa761c55a44859d0e9f775efc`，与此前 B 素材保持相同组织方式。
- 证据冻结提交：[fb3f6967d010633af95fd3bf6ac14b86bc30e0fb](https://github.com/fushiqinghua/BOT-SORT-Plus/commit/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb)；历史执行代码源提交 `6451312bf8c96d66291cf3a850d9f1770998331c`。阅读副本的来源及 Git blob 见 [G/manifest.json](../modules/G/manifest.json)，原代码和历史运行入口仍是复现依据。
- N = 原生 BoT-SORT + RGB ReID + SOF；B = `B_early_moderate`；G = adaptive GMC + `dual_low`；W = W0；R = B/G 组合下长间隔重连的额外保护；Final = B+G+R+W0。R5-A 八组全因子消融关闭 R；`BG_core` 和 `BG_core_W` 均无 R；历史 `evidence_both` 对应 BG_R，不能把 R 的收益归给 G。
- 固定输入：YOLO11-M RGB-T 融合检测、微调 RGB CLIP-VeRi ReID；G 使用 RGB 图像中的灰度背景运动，检测结果、轨迹与评价均在 RGB 坐标。并非独立红外 GMC、三维相机姿态估计或海流估计。
- 主要实验：VT-Tiny-MOT 官方测试划分，30 段、12,590 个输入帧、179,772 个有效 RGB GT 实例帧；全类别 pooled，TrackEval `COMBINED_SEQ`。HOTA、DetA、AssA、IDF1、MOTA 按百分制报告，差值单位为百分点（pp），FP、FN、IDSW 为事件计数。
- 官方测试划分已参与算法开发、错因分析与选模，不是独立盲测。海上场景提供真实应用动机；公共无人机数据的表现不能直接解释为不同海况下的海试泛化结果。

### 00.2 图文及证据标识

本文沿用 [01_introduction.md](01_introduction.md) 的 E01、E04、E05、E06、E07、E11、E16 等证据编号，并延续 [02_method_B.md](02_method_B.md) 的图文方式。原理示意、数学示例、真实归档数据重绘及原始图卡明确区分。G-01～G-21 均为素材临时图号；SVG 保存在 `../figures/method_G/`，可独立编辑。原始视频、完整检测缓存和模型权重仍以实验环境为准。

---

## 1. 模块 G 的研究定位

### 1.1 三模块的功能关系

![三模块研究定位](../figures/method_G/G01_module_position.svg)

**图 G-01　三模块研究定位（原理示意）。** G 重点解决空间状态一致性；W 处理退化观测的连续利用；B 负责失联后的身份恢复。该图表达科学问题层次，不是程序执行顺序。

| 模块 | 核心问题 | 作用 |
|---|---|---|
| G | 预测位置是否可信？ | 自适应相机运动补偿与空间关联保护 |
| W | 当前弱观测是否还能被利用？ | 受约束弱观测续接及反馈 |
| B | 重新出现的候选属于哪个历史身份？ | 尺度感知短轨迹验证与原 ID 恢复 |

后续低分关联、B 的同帧预测验证及 W 的观测准入都可能受空间预测质量影响。因此 G 位于跟踪链路的较前端：原生 KF 预测 → 相机变换估计与选择 → 原生关联（低分阶段使用双重保护）→ B 与正常起轨 → W → 正式输出。R 在符合暴露条件时限制原生高分找回及 B 恢复。

### 1.2 创新切入点

不能将研究动机表述为“原始 BoT-SORT 没有考虑无人机运动，所以引入 GMC”。原生方法已经包含相机运动补偿，且历史 D2 结果表明其整体有效。真正的不足是：对非稳定背景下运动补偿结果的可靠性、是否应采用替代变换，以及替代变换可能引发的局部目标关联风险，缺少本研究所采用的额外显式验证。

因此，本模块的贡献是 **背景级可靠性评估 + 自适应变换选择 + 目标级关联保护**，保持原生卡尔曼滤波模型不变。

## 2. 现实难题与基线失效机理

### 2.1 无人机海上观测的复合运动

![复合运动示意](../figures/method_G/G02_compound_motion.svg)

**图 G-02　落水目标与观测平台的复合运动（场景原理示意）。** 落水目标受海流漂移、波浪起伏、姿态变化影响；机体飞行、姿态变化和云台转动改变成像参考系。观察到的图像位移不等于目标自身的世界坐标运动。

设世界坐标中的目标位置为 $\mathbf X_t$，相机外参为 $R_t,\mathbf T_t$，内参为 $K$，透视除法记为 $\pi$，则图像位置可以表达为：

$$
\mathbf p_t=\pi\left(K(R_t\mathbf X_t+\mathbf T_t)\right).
$$

在小时间间隔下，对位置和相机位姿进行局部线性化：

$$
\boxed{\Delta\mathbf p_t\approx J_X\Delta\mathbf X_t+J_\xi\Delta\boldsymbol\xi_t.}
$$

其中 $J_X$、$J_\xi$ 为投影关于目标位置、相机位姿的局部雅可比，第一项表示目标真实运动产生的图像位移，第二项表示观测平台运动导致的图像位移。该式用于建立研究动机，并不是 G 在线求解的三维模型。实际算法不读取真实位姿、海流或三维相机标定参数，而利用相邻 RGB 帧的二维背景对应关系。

### 2.2 非稳定海面背景对运动估计的影响

传统背景运动估计依赖图像中存在足够多相对稳定的结构，并假设其变化可被某个统一二维变换近似。海面场景可能破坏该假设。

| 现实因素 | 对背景匹配的影响 | 跟踪风险 |
|---|---|---|
| 波浪、泡沫与水面非刚性变化 | 背景纹理自身运动 | 目标预测被错误校正 |
| 镜面反射与高亮响应移动 | 亮度恒定假设退化 | 光流漂移或错误对应 |
| 开阔海面纹理稀少及重复纹理 | 有效匹配不足、空间覆盖不充分 | 全局拟合被少量局部点主导 |
| 平台机动、云台转动和运动模糊 | 关键点定位及跨帧对应不稳定 | 空间关联门限穿越 |
| 高空弱小目标 | 较少像素支持 | 数像素误差引发明显 IoU 下降 |

![稳定与动态背景运动](../figures/method_G/G03_background_motion.svg)

**图 G-03　统一背景运动假设可能失效的示意。** 左侧为近似一致运动；右侧为非稳定动态纹理造成的局部运动差异。不是实际测得的海面光流。

对背景特征点 $k$ 可概念化表达为：

$$
\Delta\mathbf p_k=\Delta\mathbf p_k^{camera}
+\Delta\mathbf p_k^{water}+\boldsymbol\epsilon_k.
$$

$\Delta\mathbf p_k^{water}$ 为动态水面产生的表观位移，$\boldsymbol\epsilon_k$ 为定位、匹配误差。若将所有背景变化解释为相机运动，则可能引入全局估计偏差。G 不直接分解海浪物理运动，而是利用观测支持及留出残差判断是否值得替换原生补偿。

### 2.3 原生 BoT-SORT 的 SOF 相机补偿

原生方法使用 Sparse Optical Flow（SOF，稀疏光流）估计相邻帧变换。一般原理为背景特征提取、稀疏光流跟踪、鲁棒拟合全局运动，再将 KF 预测轨迹变换至当前帧参考坐标系。原生实现依旧由冻结的 BoxMOT 接口负责，本素材不将后续留出验证的 LK 参数误认为上游 SOF 的全部内部参数。

设从上一帧到当前帧的变换为：

$$
M_t=[A_t,\mathbf b_t]=
\begin{bmatrix}
a_{11}&a_{12}&b_x\\
a_{21}&a_{22}&b_y
\end{bmatrix},
$$

$$
\boxed{\mathbf p_t=A_t\mathbf p_{t-1}+\mathbf b_t.}
$$

![原生GMC与KF](../figures/method_G/G04_native_gmc.svg)

**图 G-04　原生 KF 预测与 GMC 坐标校正（原理示意）。** KF 完成预测后，GMC 将轨迹状态对齐到当前帧坐标，再进行数据关联；G 改变的是变换选择和低分关联保护，而非重新设计 KF。

### 2.4 运动补偿误差与小目标空间关联

设理想背景变换为 $M_t^*=[A_t^*,\mathbf b_t^*]$，估计变换为 $\hat M_t=[\hat A_t,\hat{\mathbf b}_t]$。对位置 $\mathbf p$，估计变换相对于理想变换的残差为：

$$
\boxed{
\boldsymbol\epsilon_{GMC}(\mathbf p)
=(\hat A_t-A_t^*)\mathbf p+
(\hat{\mathbf b}_t-\mathbf b_t^*).
}
$$

若把补偿前先验误差和估计变换偏差分开，目标中心误差可概念化为：

$$
\mathbf e_t^{post}\approx A_t^*\mathbf e_t^{KF}
+\boldsymbol\epsilon_{GMC}(\hat{\mathbf p}_t^-).
$$

该分解用于说明预测误差如何与坐标变换误差叠加；动态背景未必存在唯一严格正确的二维全局变换，不能将 $M_t^*$ 理解为实测相机位姿。

对于等边长 $s$ 的正方形框，水平偏移 $d$ 且 $0\le d<s$ 时：

$$
S_{\mathrm{inter}}=s(s-d),\quad
S_{\mathrm{union}}=s(s+d),
$$

$$
\operatorname{IoU}(s,d)=\frac{s-d}{s+d}.
$$

当 $d\ge s$，IoU 为0。当要求 IoU 不低于阈值 $\tau$ 时：

$$
d\le s\frac{1-\tau}{1+\tau}.
$$

在原生第二阶段的 IoU 0.5 门限下：

$$
\boxed{d\le\frac{s}{3}.}
$$

| 目标边长 | 允许最大水平偏移 | 3 px 偏移的 IoU |
|---:|---:|---:|
| 4 px | 1.33 px | 0.143 |
| 8 px | 2.67 px | 0.455 |
| 16 px | 5.33 px | 0.684 |
| 32 px | 10.67 px | 0.829 |

这是数学示例，并非实测 IoU 分布。R6/F8 真实尺度统计中，按等效边长 $\sqrt{wh}$ 分层，86,974 个 GT 实例帧小于 8 px，62,234 个处于 8～<16 px，合计 149,208/179,772（约83.0%）。由此可见，数像素的预测误差对当前研究对象具有实际影响，但这些 GT 是公共无人机数据中的全类别实例，不是海上落水人员专属尺度统计。

证据：[E11 · R6/F8 困难分层](../../results/vttiny/thesis-finalization/r6/report/REPORT.md)、[f8_difficulty_strata.csv](../../results/vttiny/thesis-finalization/r6/report/f8_difficulty_strata.csv)。

## 3. 真实错因诊断与科学问题

### 3.1 D2：同状态的原生 SOF 补偿前后对比

D2 使用冻结 `B_early_moderate` 底座及固定检测、ReID、原图与真值，对同一 KF 预测状态比较原生 SOF 补偿前后的中心位置误差。诊断真值仅由离线评估读取；预测过程不读取 GT。12,560 帧有原生 SOF 估计，30 帧用于序列初始化，其中 9,675 帧具备同状态对比条件。

对第 $t$ 帧的可比较轨迹 $i$，定义：

$$
e_{i,t}^{before}=
\|\hat{\mathbf c}_{i,t}^{before}-\mathbf c_{i,t}^{GT}\|_2,
$$

$$
e_{i,t}^{after}=
\|\hat{\mathbf c}_{i,t}^{after}-\mathbf c_{i,t}^{GT}\|_2.
$$

帧内误差变化取均值：

$$
\boxed{\Delta e_t=
\frac{1}{N_t}\sum_{i=1}^{N_t}
(e_{i,t}^{after}-e_{i,t}^{before}).}
$$

负值表示补偿使同状态中心误差减小，正值表示增大。

![D2 实测统计](../figures/method_G/G05_d2_frame_statistics.svg)

**图 G-05　D2 原生 SOF 补偿效果（真实归档统计重绘，E01）。** 补偿整体有益，但并非每帧都提高预测精度。

| 同状态统计 | 数值 |
|---|---:|
| 可比较帧 | 9,675 |
| 误差减小 | 5,337（约55.2%） |
| 误差增大 | 4,338（约44.8%） |
| 改善超过1 px | 464 |
| 恶化超过1 px | 229 |
| 帧内平均变化的跨帧均值 | −0.430 px |
| 帧内平均变化的跨帧中位数 | −0.006 px |

原生 SOF 的整体价值明确，因此无需将其完全废弃；同时，229 帧存在超过 1 px 的恶化，说明有必要显式评估局部可靠性。误差增大中的许多变化可能非常小，不能把 4,338 帧全部称为严重失效。

### 3.2 不同序列的真实差异

![D2 典型序列误差变化](../figures/method_G/G06_d2_sequence_effect.svg)

**图 G-06　D2 典型序列的同状态平均误差变化（真实数据重绘）。** 负值表示改善；不同序列中同一种原生补偿方法的表现存在差异。

| 序列 | 可比较帧 | 改善帧 | 恶化帧 | 恶化>1 px | 平均变化/px |
|---|---:|---:|---:|---:|---:|
| DJI_0277_2 | 329 | 182 | 147 | 0 | −3.089 |
| DJI_0109_1 | 89 | 31 | 58 | 12 | +0.386 |
| DJI_0173_2 | 330 | 129 | 201 | 131 | +0.665 |

DJI_0173_2 的 330 个可比较帧中有 131 帧恶化超过 1 px。原归档还给出光流重投影残差与共同预测残差的 Spearman 相关系数 0.265：背景残差具有一定诊断价值，但不能完全代替真实目标预测质量。因此后续还需从关联层面抑制替代变换的局部风险。

D2 是原生 SOF 在历史 B 底座上的同状态前后对照，并非最终 G 的开关消融。实际错因受平台、目标运动、检测质量等共同影响，不能将公共数据的全部问题直接归因为海浪或反光。

证据：[E01 · D2 诊断报告](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)、[D2_frame_effect.csv](../modules/G/experiments/D2_frame_effect.csv)。

### 3.3 科学问题凝练

**在无人机动态观测及非稳定背景条件下，如何评估全局运动补偿的可靠性，并通过自适应空间变换选择与关联约束，保持弱小目标运动预测和跨帧数据关联的空间一致性？**

| 技术子问题 | 设计回应 |
|---|---|
| 原生补偿是否可信？ | G1：检测引导前景屏蔽、棋盘格分区、双向 LK 留出点和 Median/P80 残差评估 |
| 原生补偿不可靠时如何处理？ | G2：原生 SOF 优先，恒等及 LightGlue 重估候选经几何有效性和相对/绝对残差改善检验后选择 |
| 背景对齐变好是否意味着目标关联安全？ | G3：同先验下构建正式与备用预测框，对原生低分匹配施加双重几何门控 |

---

## 4. 总体设计与架构

### 4.1 多候选补偿的设计

设候选集合为：

$$
\mathcal M_t=\{M_t^{SOF},M_t^I,M_t^{LG}\}.
$$

| 候选 | 功能 | 适用动机 |
|---|---|---|
| $M_t^{SOF}$ | 原生稀疏光流 | 保留原生估计的效率和大部分有效补偿 |
| $M_t^I$ | 恒等变换 | 原生补偿不如不补偿时避免无效校正 |
| $M_t^{LG}$ | SuperPoint + LightGlue 重估 | 在传统光流退化时提供另一种运动估计假设 |

候选集合仅在背景验证支持充分、原生残差触发时扩展。原生 SOF 始终是默认；没有合格替代时保留 SOF。不是每帧并行运行三个跟踪器，也不是将三种变换加权融合。

![G总体架构](../figures/method_G/G07_architecture.svg)

**图 G-07　G 总体结构（机制示意）。** G1 评价原生补偿；G2 生成和选择可靠替代变换；G3 对 LightGlue 诱发的低分关联进行保护。正式轨迹只采用一个变换更新状态，备用框用于门控。B 与 W 的正式状态更新见公共集成说明。

### 4.2 实际模块划分

1. G1：根据前后帧检测框构建背景掩膜，将图像划分为4×4棋盘格，以奇数格双向光流点作为统一验证集合，使用残差分位数判断是否触发。
2. G2：触发后考察恒等变换和学习匹配重估的部分仿射变换；拟合必须通过数量、覆盖、内点、尺度与平移约束，再以统一留出点比较残差。
3. G3：选中 LightGlue 时保存保守备用变换；从相同补偿前 KF 状态生成备用预测框，保留原生低分匹配代价，对不满足双重门限的配对进行屏蔽。

本素材将 G1–G3 作为学术组织层次，实际仓库命名为 adaptive GMC + `dual_low`。

## 5. 基于背景留出验证的可靠性评估（G1）

### 5.1 检测引导的前景屏蔽

在相机运动估计中，运动目标自身的位移可能被误认为相机运动。对第 $t$ 帧检测集合 $\mathcal D_t=\{b_t^i\}$，以 $\delta=2$ px 扩展检测框：

$$
\widetilde b_t^i=\operatorname{Expand}(b_t^i,\delta),
$$

$$
\boxed{
\mathcal B_t(\mathbf p)=
\begin{cases}
0,& \mathbf p\in\bigcup_i\widetilde b_t^i,\\
1,& \text{其他情况}.
\end{cases}}
$$

![前景屏蔽机制](../figures/method_G/G08_foreground_mask.svg)

**图 G-08　检测框扩展与背景掩膜（原理示意）。** 真实实现分别维护上一帧、当前帧掩膜，检测框坐标向外扩2个原始像素并限制在图像区域内。对每条候选对应关系同时检查两个端点，避免上一帧背景点落入当前已检测目标框后仍被使用。

前景屏蔽只是降低已检测运动目标的干扰，并非语义海面分割或静态背景保证；未检目标及波浪仍可能留在背景有效区域中。

源码：`frozen_gmc.py::foreground_free, inside`。

### 5.2 棋盘格式拟合区与验证区分离

如果用同一批点进行拟合和评价，某些被局部动态背景主导的候选可能获得过于乐观的残差。因此将图像划分成4×4网格，按行列奇偶交错分区。

对上一帧位置 $\mathbf p=(x,y)$，原图宽高为 $W,H$：

$$
u(\mathbf p)=\operatorname{clip}(\lfloor4x/W\rfloor,0,3),
$$

$$
v(\mathbf p)=\operatorname{clip}(\lfloor4y/H\rfloor,0,3).
$$

$$
\chi(\mathbf p)=(u(\mathbf p)+v(\mathbf p))\bmod2.
$$

$$
\boxed{\chi=0:\text{LightGlue拟合格};\qquad
\chi=1:\text{背景LK验证格}.}
$$

![棋盘格留出](../figures/method_G/G09_checkerboard_holdout.svg)

**图 G-09　4×4 空间交错划分（机制示意）。** 两类区域在整幅图像中交错分布，有助于降低局部拟合偏差。定义奇偶的是行号与列号之和，而不是简单判断网格线性编号奇偶。

严格边界：该划分保证 LightGlue 拟合点来源格与留出 LK 评价格分离（以上一帧位置为准）；原生 SOF 仍由上游独立估计，不能声称验证点与原生 SOF 拟合点绝对没有空间重合，也不能认为棋盘格分区使动态海面自动满足刚性假设。

源码：`frozen_gmc.py::cell_id, even_cells, heldout`；`gmc_variants.py::fit_lightglue`。

### 5.3 双向稀疏光流与前后向一致性

先从留出格提取背景角点，再通过金字塔 Lucas–Kanade（LK）光流跟踪到当前帧。

LK 的原理基于局部亮度恒定假设：

$$
I(x,y,t)=I(x+\Delta x,y+\Delta y,t+\Delta t).
$$

一阶泰勒展开得到：

$$
I_x\Delta x+I_y\Delta y+I_t\Delta t=0,
$$

用速度 $u,v$ 表示即：

$$
I_xu+I_yv+I_t=0.
$$

局部窗口内假设运动近似一致，求解局部最小二乘：

$$
\min_{u,v}\sum_{\mathbf p\in\Omega}(I_xu+I_yv+I_t)^2.
$$

以上为算法原理解释；实际使用 OpenCV `calcOpticalFlowPyrLK`，不重新实现 LK。动态反光、遮挡、重复纹理都可能使亮度恒定和局部运动假设失效，因此采用双向检查过滤不一致对应。

令上一帧点为 $\mathbf p_k$，前向光流得到 $\mathbf q_k$，反向跟踪得到 $\mathbf p'_k$：

$$
\mathbf q_k=\operatorname{LK}_{t-1\to t}(\mathbf p_k),\qquad
\mathbf p'_k=\operatorname{LK}_{t\to t-1}(\mathbf q_k).
$$

定义前后向误差：

$$
\boxed{e_k^{FB}=\|\mathbf p_k-\mathbf p'_k\|_2.}
$$

$$
\boxed{e_k^{FB}\le1.0\ \mathrm{px}.}
$$

仅保留前向、反向均成功、前后端点均位于有效背景掩膜且满足误差阈值的对应点。

![双向LK](../figures/method_G/G10_bidirectional_lk.svg)

**图 G-10　前向—反向光流一致性（原理示意）。** 先前向找到对应点，再返回上一帧检查闭环误差。图中距离不按像素比例绘制。

| 参数 | 实际设置 |
|---|---:|
| 验证图像缩放 | 0.5 |
| 空间划分 | 4×4 |
| 每个验证格最多角点数 | 12 |
| Shi–Tomasi 角点 qualityLevel | 0.015 |
| 角点最小距离 | 缩放图4 px |
| LK 局部窗口 | 15×15 |
| LK maxLevel | 2 |
| 前后向误差上限 | 原图1 px |

实际代码在半分辨率图像上提取角点与执行双向 LK，将点坐标乘2恢复至原始图像尺度，再计算 FB 误差和后续重投影残差。因此 1 px、2 px 等可靠性门限均在原始图像像素坐标下解释。此处 LK 参数属于 G 的留出验证流程，并非原生 SOF 参数说明。

### 5.4 点数与覆盖约束

对有效背景验证集合 $\mathcal V_t=\{(\mathbf p_k,\mathbf q_k)\}_{k=1}^{N_v}$，令：

$$
N_c=\left|\{\operatorname{Cell}(\mathbf p_k)\}\right|.
$$

需要同时满足：

$$
\boxed{N_v\ge12,\quad N_c\ge4.}
$$

| 教学示例 | 点数 | 覆盖格数 | 结果 |
|---|---:|---:|---|
| 多点集中在局部 | 28 | 2 | 支持不足 |
| 分布较广、数量过少 | 8 | 6 | 支持不足 |
| 点数和覆盖均充分 | 24 | 6 | 允许评价 |

当验证支持不足时保持原生 SOF，并不自动判定它可靠，也不自动采用恒等变换。设计原则是：没有充分证据支持替换时，不额外干预原生方法。

### 5.5 背景重投影残差及联合统计量

对任意变换 $M=[A,\mathbf b]$，预测留出点在当前帧的位置：

$$
\hat{\mathbf q}_k=A\mathbf p_k+\mathbf b.
$$

定义对应残差：

$$
\boxed{e_k(M)=\|A\mathbf p_k+\mathbf b-\mathbf q_k\|_2.}
$$

![背景重投影残差](../figures/method_G/G11_reprojection_residual.svg)

**图 G-11　重投影残差的计算（原理示意）。** 变换作用于上一帧背景点，将映射位置和 LK 对应点比较；所有候选在完全相同的验证集合上评分。

G 不是仅以平均误差或拟合内点数评价候选，而是同时使用：

$$
\boxed{
\begin{aligned}
E_{50}(M)&=\operatorname{Median}\{e_k(M)\},\\
E_{80}(M)&=\operatorname{Quantile}_{0.8}\{e_k(M)\}.
\end{aligned}}
$$

中位数反映典型背景点对齐质量，较少受极端错误影响。P80 对较大残差的变化更加敏感，用于限制“多数点改善而部分区域明显恶化”的情况，但它不是最大残差，也不保证所有局部区域都准确。

![Median与P80数学示例](../figures/method_G/G12_median_p80.svg)

**图 G-12　Median 和 P80 联合评估的数学动机（构造数据）。** 两组示例残差按大小排序，B 的中位误差更低但较大误差区显著恶化。图中10点仅用于说明分位数作用，实际评估至少12点。

### 5.6 可靠性触发变量

对原生 SOF 变换，实际触发规则为：

$$
\boxed{
\begin{aligned}
\mathcal T_t={}&
\mathbb I(N_v\ge12)\,\mathbb I(N_c\ge4)\\
&\cdot\mathbb I(E_{50}(M_t^{SOF})>1.0
\ \lor\ E_{80}(M_t^{SOF})>2.0).
\end{aligned}}
$$

$\mathcal T_t=0$ 时保留原生 SOF；$\mathcal T_t=1$ 时才进入替代候选评估。首次帧无历史对应时也保留原生返回结果。

该触发规则不是学习得到的可靠性概率，不等于真实位姿误差估计。它利用背景观测残差提供是否值得干预的证据。

源码：`frozen_gmc.py::POLICY, heldout, residual`；`gmc_variants.py::Selector.apply`。

---

## 6. 多候选变换构建与自适应选择（G2）

### 6.1 原生 SOF 作为保守默认

每帧仍得到 $M_t^{SOF}$。当触发替代评价但无合格候选时，继续使用原生 SOF。因此“触发”不等于“拒绝原生补偿”，候选必须证明相对原生具有充分改善。

### 6.2 恒等变换：跳过不可靠的额外补偿

在无人机悬停、低速运动或云台较稳定的情况下，相机图像运动可能较小，而动态海面纹理却产生不合理的估计位移。在这种情况下，无条件执行非零变换可能损害原生 KF 预测。

定义恒等变换：

$$
\boxed{
M_t^I=
\begin{bmatrix}
1&0&0\\
0&1&0
\end{bmatrix}.}
$$

对任意点 $M_t^I(\mathbf p)=\mathbf p$，其留出点残差为：

$$
e_k(M_t^I)=\|\mathbf p_k-\mathbf q_k\|_2.
$$

![恒等变换](../figures/method_G/G13_identity_candidate.svg)

**图 G-13　恒等变换作为保守替代候选（机制示意）。** 跳过当帧补偿不会取消 KF 自身运动预测，也不证明无人机完全静止。只有它相对于原生变换通过后续改善门限，才允许使用。

恒等变换不是“把所有运动都设为零”的经验补丁，而是在相同背景验证集上与原生变换进行有条件竞争的候选。DJI_0173_2 的专项结果（§12.2）说明它具有独立价值。

### 6.3 条件触发的 SuperPoint + LightGlue 运动重估

如果无人机确实发生较明显运动，而传统 SOF 的对应关系受到干扰，恒等变换也可能不合适。因此引入另一种局部特征匹配路径。

SuperPoint 提取关键点与描述子：

$$
\mathcal F_{t-1}=\{(\mathbf p_i,\mathbf f_i)\},\qquad
\mathcal F_t=\{(\mathbf q_j,\mathbf g_j)\}.
$$

LightGlue 建立跨帧对应关系：

$$
\mathcal P_t^{LG}=\operatorname{LightGlue}(\mathcal F_{t-1},\mathcal F_t).
$$

仅选择上一帧位于拟合格且两帧均未被检测前景掩膜覆盖的匹配：

$$
\mathcal P_t^{fit}=\left\{
(\mathbf p_k,\mathbf q_k)\in\mathcal P_t^{LG}:
\begin{aligned}
&\chi(\mathbf p_k)=0,\\
&\mathcal B_{t-1}(\mathbf p_k)=1,\\
&\mathcal B_t(\mathbf q_k)=1
\end{aligned}\right\}.
$$

![学习式重估](../figures/method_G/G14_lightglue_reestimate.svg)

**图 G-14　学习式局部特征重估流程（机制示意）。** SuperPoint 提供关键点、描述子；LightGlue 建立对应；RANSAC 鲁棒拟合。图中点线不代表真实匹配。

实际采用已有预训练模型，不提出新网络结构、不额外训练海上匹配模型。SuperPoint 最多提取512个关键点，原图灰度输入，`resize=None`，LightGlue `features="superpoint", flash=False`，GPU 推理；冻结权重与源码指纹见 `reference.json`。只有 G 的原生残差触发后才调用匹配器。若前一帧缓存特征可用则复用，否则提取上一帧特征；本轮不以缓存回放时间冒充完整在线重估成本。

### 6.4 部分仿射变换与 RANSAC

实际估计函数：

~~~python
mat, inliers = cv2.estimateAffinePartial2D(
    a, b,
    method=cv2.RANSAC,
    ransacReprojThreshold=2.0,
    maxIters=1000,
    confidence=0.99,
    refineIters=10
)
~~~

注意是四自由度部分仿射（旋转、统一尺度和平移），不是任意六参数仿射，更不是单应矩阵或三维相机位姿估计。

$$
\boxed{
M_t^{LG}=
\begin{bmatrix}
s\cos\theta&-s\sin\theta&t_x\\
s\sin\theta&s\cos\theta&t_y
\end{bmatrix}.}
$$

其中 $s$ 为统一尺度，$\theta$ 为平面旋转，$\mathbf t=(t_x,t_y)^\top$ 为平移。理想无外点拟合可抽象为：

$$
\min_{s,\theta,\mathbf t}\sum_k
\|sR(\theta)\mathbf p_k+\mathbf t-\mathbf q_k\|_2^2.
$$

为降低错误对应的影响，RANSAC 搜索具有一致支持的模型。定义：

$$
\mathcal I(M)=\{k:e_k(M)\le\tau_R\},\quad\tau_R=2.0\ \mathrm{px},
$$

$$
M^*\approx\arg\max_M|\mathcal I(M)|.
$$

随后基于一致支持点细化模型；该式解释鲁棒拟合原理，实际 OpenCV 内部实现不等于穷举严格全局最优。

### 6.5 候选的几何有效性约束

在对候选进行留出点评价之前，LightGlue 重估必须满足如下条件。

| 检查 | 实际值 | 作用 |
|---|---|---|
| 有效拟合点数 | ≥12 | 防止少量匹配支配拟合 |
| 拟合点覆盖格数 | ≥4 | 避免局部拟合 |
| 矩阵有效性 | 返回非空、元素有限 | 排除数值异常 |
| RANSAC 内点数 | ≥10 | 一致支持充分 |
| RANSAC 内点比例 | ≥0.50 | 排除外点主导 |
| 内点覆盖格数 | ≥4 | 保证一致支持有空间分布 |
| 尺度因子 | 0.85～1.18 | 抑制异常尺度变化 |
| 平移上限 | 图像对角线的0.25倍 | 抑制极端平移 |

设 $A=sR(\theta)$，由于 $\det R(\theta)=1$：

$$
\det(A)=s^2,\qquad
\boxed{s=\sqrt{\det(A)}}.
$$

平移上限为：

$$
\boxed{\|\mathbf b\|_2\le0.25\sqrt{W^2+H^2}.}
$$

以640×512原图为数学示例，平移上限约204.9 px。这是全局候选变换的有效性上限，不是单个目标数据关联的允许位移门限。

对恒等候选不需要学习特征拟合检查；对原生 SOF 不额外施加 LightGlue 专用几何筛选条件。

### 6.6 绝对改善、相对改善与 P80 约束

设原生评分为 $(E_{50}^S,E_{80}^S)$。对替代候选 $M$，定义中位残差改善量：

$$
\Delta E_{50}(M)=E_{50}^S-E_{50}(M).
$$

候选的绝对改善至少0.35 px，同时至少达到原生中位误差的20%：

$$
\boxed{\Delta E_{50}(M)\ge\max(0.35,\ 0.20E_{50}^S).}
$$

该写法也适用于原生中位误差接近零的情况，避免把相对改善率写成可能出现零分母的判断。为限制较大残差恶化，进一步要求：

$$
\boxed{E_{80}(M)\le E_{80}^S+0.25.}
$$

令 $\mathcal A_t$ 为合法替代候选集合（恒等及通过几何筛选的 LightGlue 变换），定义合格集合：

$$
\mathcal Q_t=\left\{M\in\mathcal A_t:
\begin{aligned}
&E_{50}^S-E_{50}(M)\ge\max(0.35,0.20E_{50}^S),\\
&E_{80}(M)\le E_{80}^S+0.25
\end{aligned}\right\}.
$$

$$
\boxed{
M_t^{selected}=
\begin{cases}
\displaystyle\arg\min_{M\in\mathcal Q_t}^{lex}
(E_{50}(M),E_{80}(M)),
&\mathcal T_t=1,\ \mathcal Q_t\ne\varnothing,\\
M_t^{SOF},&\text{其他情况}.
\end{cases}}
$$

字典序首先最小化中位残差，完全相同再比较 P80。若两项完全相同，实际候选遍历顺序下恒等候选在前；不将这种罕见平局写成另一项创新。正式变换始终只有一个，不对候选做数值平均。

### 6.7 候选决策计算实例

假设当前帧24个有效验证点覆盖6格，LightGlue 候选已通过几何筛选：

| 候选 | E50/px | E80/px |
|---|---:|---:|
| 原生 SOF | 1.80 | 3.00 |
| 恒等变换 | 1.25 | 2.80 |
| LightGlue | 0.75 | 2.70 |

原生中位误差大于1 px，触发替代评估。最低改善为 $\max(0.35,0.2\times1.80)=0.36$ px；P80允许的最大值为 $3.00+0.25=3.25$ px。

| 候选 | 中位改善 | P80约束 | 结论 |
|---|---:|---|---|
| 恒等 | 0.55 | 2.80≤3.25 | 合格 |
| LightGlue | 1.05 | 2.70≤3.25 | 合格 |

两者均合格，因此采用中位数更低的 LightGlue；保留合格的恒等为备用。若 LightGlue 的 P80 为3.60 px，即使中位数仍为0.75 px也必须拒绝，最终选择合格恒等。若两者均不合格则保留原生 SOF。

此处为数学教学示例，不是实际帧数据。实际候选选择统计及典型序列见§12。

源码：[gmc_variants.py](../modules/G/code/gmc_variants.py) 的 `fit_lightglue, qualified, Selector.apply`；[frozen_gmc.py](../modules/G/code/frozen_gmc.py) 的 `Matcher, POLICY`。

---

## 7. 空间变换与正式跟踪状态

### 7.1 保持原生 KF 不变

原生运动状态为：

$$
\mathbf x_t=[c_x,c_y,w,h,v_x,v_y,v_w,v_h]^\top.
$$

首先进行 KF 预测：

$$
\hat{\mathbf x}_{t|t-1}=F\hat{\mathbf x}_{t-1|t-1},\qquad
P_{t|t-1}=FP_{t-1|t-1}F^\top+Q_t.
$$

选中相机变换后，中心及中心速度的空间校正可写为：

$$
\boxed{
\hat{\mathbf c}_t^G=A_t^{selected}\hat{\mathbf c}_t^-+\mathbf b_t^{selected},
\qquad
\hat{\mathbf v}_t^G=A_t^{selected}\hat{\mathbf v}_t^-.
}
$$

一般坐标变换下，若其状态雅可比为 $J_t$，协方差传播可概念化表达为：

$$
P_t^G=J_tP_t^-J_t^\top.
$$

实际正式轨迹通过上游 `STrack.multi_gmc()` 进行状态补偿，保留原生 KF、协方差传播及真实量测更新实现；不新增 $Q$、$R$ 的自适应学习，不使用找回后 KF 重估、预测外推或输出中心替换。以上状态和协方差公式用于帮助理解原理，不宣称逐项重新实现了上游所有状态操作。

### 7.2 备用变换

背景整体对齐更好不意味着某条目标轨迹一定更加准确。对当前 LightGlue 候选，保留一条不依赖学习匹配器的保守运动估计路径：

$$
\boxed{
M_t^{backup}=
\begin{cases}
M_t^I,& M_t^I\in\mathcal Q_t,\\
M_t^{SOF},&\text{其他情况}.
\end{cases}}
$$

即若恒等通过相对于原生的改善要求，则用恒等作为备用，否则用原生 SOF。这与仅允许跳过补偿的策略一致。备用变换不是固定原生 SOF，也不是另一个并行更新状态的跟踪器。

---

## 8. 双重几何一致性低分关联保护（G3）

### 8.1 背景级可靠性与目标级关联质量是两个层次

某条轨迹附近存在低分观测时，所选新变换可能使原先不满足 IoU 门限的配对突然满足门限。如果该观测真实定位不可靠，低分关联会将其写入 KF，继而改变下一帧的预测，引起错误持续传播。

**变化的补偿 → 关联门限穿越 → 低分量测被接纳 → 轨迹状态改变 → 后续关联与输出传播。**

因此即使 G2 已经证明新变换改善了背景留出点残差，也仍需从目标空间关联层判断这一变换是否会引入新的不安全边。

### 8.2 真实诊断案例：DJI_0030_2 第398帧

历史第3轮 GMC 专项中，DJI_0030_2（590帧、4,596个有效 RGB 标注框）完整自适应 GMC 相对仅跳过补偿出现净增11个 FP（13个新增、2个原有FP消失）。其中9个来自同一轨迹 ID 4 的连续低分续接。

第398帧的真实数据：

| 项目 | 数值 |
|---|---:|
| 原生背景中位残差 | 1.624 px |
| LightGlue 背景中位残差 | 1.096 px |
| 冻结检测行 | 3（0起始） |
| 检测置信度 | 0.4692875 |
| 备用预测框与检测框 IoU | 0.378 |
| LightGlue 预测框与检测框 IoU | 0.878 |
| 原生低分 IoU 门限 | 0.5 |
| 连续新增 FP | 398–406帧，共9个 |

背景中位误差改善0.528 px；但在替代变换下，低分观测跨过原生 IoU 门限。实际第398帧的原始检测最大 GT IoU 约0.0762，输出最大 GT IoU 约0.0751（附近 GT 6），两个 IoU 口径不能混淆：**0.378/0.878 是跟踪预测框对检测框的 IoU，不是检测框对 GT 的 IoU。**

进一步检查发现，398–406帧附近 GT 6 框均为4×4 px，冻结检测框宽约8.0～9.0、高约8.0～9.1 px。若小框完全包含于大框，最大的可能 IoU 为：

$$
\operatorname{IoU}_{max}=\frac{S_{GT}}{S_{det}}.
$$

例如4×4与8×8完全对齐时，IoU上限 $16/64=0.25$。原报告给出的实际9帧面积比上限约0.211～0.227，因此即使这些原检测框位置更准确，其尺寸仍无法满足官方 IoU 0.5 匹配门限。历史轨迹 ID 4 在仅跳过组、完整 GMC 组的363/372次输出全部计为FP。

这里不能武断地称其为“海浪背景伪目标”。真实证据支持的是尺寸与标注不符的定位失败，以及补偿变更导致低分续接状态传播。背景重投影残差与目标跟踪的官方真值匹配是不同测量。

原始图卡（历史公开归档，非本次重绘）：[01_low_score_chain.png](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/gmc/03-dji0030/figures/01_low_score_chain.png)。数据：[changed_fp.csv](../../results/vttiny/iterations/v0.4-motion-blur/gmc/03-dji0030/diagnosis/changed_fp.csv)、[第3轮原报告（E05）](../../results/vttiny/iterations/v0.4-motion-blur/gmc/03-dji0030/实验报告.md)。

### 8.3 从同一补偿前状态构建双重预测框

设轨迹 $i$ 补偿前的 KF 先验为 $\hat{\mathbf x}_{i,t}^-$：

$$
\hat b_{i,t}^{selected}=\Phi(\hat{\mathbf x}_{i,t}^-,M_t^{selected}),
$$

$$
\hat b_{i,t}^{backup}=\Phi(\hat{\mathbf x}_{i,t}^-,M_t^{backup}).
$$

$\Phi$ 表示由预测状态生成空间补偿后的预测框。实际备用框在正式 `multi_gmc` 执行前，通过 `guard.py::projected_xyxy, capture_priors` 从预测状态计算。

~~~python
def projected_xyxy(mean, H):
    z = mean[:4].copy()
    z[:2] = H[:, :2] @ mean[:2] + H[:, 2]
    z[2:4] = H[:, :2] @ mean[2:4]
    return np.asarray(xywh2xyxy(z))
~~~

注意保留真实实现：备用框的中心与宽高采用上述上游兼容投影，不替换为另一个自行设计的四角包络框变换。备用框不更新第二份 KF 状态；正式轨迹只执行一次选定变换，不在 LightGlue 补偿后再叠加备用补偿。

### 8.4 双重 IoU 门控

对第二阶段低分检测 $d_j$：

$$
I_{ij}^{selected}=\operatorname{IoU}(\hat b_{i,t}^{selected},d_j),
\qquad
I_{ij}^{backup}=\operatorname{IoU}(\hat b_{i,t}^{backup},d_j).
$$

为解释双重几何一致性，可以定义 $I_{ij}^{dual}=\min(I_{ij}^{selected},I_{ij}^{backup})$。实际接受要求等价于：

$$
\boxed{
I_{ij}^{selected}\ge0.5\quad\land\quad I_{ij}^{backup}\ge0.5.}
$$

![双几何一致性](../figures/method_G/G15_dual_geometry.svg)

**图 G-15　Dual-low 双重几何门（机制示意）。** 同一先验产生正式和备用预测。若某低分边仅在正式变换下通过，而在备用变换下失败，则屏蔽该边。并非融合两份 IoU 或改写合法配对的原生排序。

原生低分关联成本：

$$
C_{ij}^{low}=1-I_{ij}^{selected}.
$$

定义启用条件：

$$
\mathcal L_t=\mathbb I(\text{choice}=\mathrm{LightGlue})
\mathbb I(M_t^{selected}\ne M_t^{backup})
\mathbb I(\mathrm{dual\_low\ enabled}).
$$

与 B 集成的实际 `guard_low_cost` 等价表示为：

$$
\boxed{
\widetilde C_{ij}^{low}=
\begin{cases}
1,&\mathcal L_t=1,\ C_{ij}^{low}\le0.5,\
I_{ij}^{backup}<0.5,\\
C_{ij}^{low},&\text{其他情况}.
\end{cases}}
$$

代价1无法通过原生第二阶段0.5成本门。无 B 的原生适配 `LowMatchGuard` 可以直接屏蔽备用 IoU 不合格边，对于原本不合格的正式配对不改变最终资格；两条接入路径维持原生排序和一对一分配。

### 8.5 只保护原生低分关联的原因和边界

实际 Dual-low 仅当选中 LightGlue 且与备用变换不完全相同时启用；仅处理原生第二阶段未在第一阶段匹配、仍为 Tracked 的轨迹与低分检测。原生高分、unconfirmed 关联没有因此全部改为双重几何门。B 与 W 是其他阶段，不能声称 Dual-low 对全部恢复及弱观测直接生效。

设计理由是低分观测的续接主要依靠几何证据；替代变换诱发的门限穿越需要更谨慎确认。高分观测的检测证据相对充分（并非总正确），保留原生关联避免过度干预。

该机制可能拒绝真实低分观测，也不能保证每个被挡下的观测都是误报。是否有效依靠真实消融与错误归因。

源码：[guard.py](../../experiments/vttiny_gmc/native_botsort_gmc_0030_fp_v1/guard.py)、[worker.py](../modules/G/code/worker.py)、[camera.py](../modules/G/code/camera.py)、[r5_native_core.py](../modules/common/code/r5_native_core.py)。

## 9. 真实反事实验证：为什么不能单纯提高重估采用门限

对 DJI_0030_2 的十个差异变换分别执行两种单帧干预（只撤回一个变换、仅在一个帧启用重估），共20次从序列开始的完整重放，而非对已生成输出直接删框或修改 ID。

![398与409反事实](../figures/method_G/G16_counterfactual_398_409.svg)

**图 G-16　两个关键变换帧的真实事件时间线（E05，依据反事实数据重绘）。** 398帧重估导致9个连续FP；409帧重估则保留GT 2原身份。说明背景变换的作用在不同帧、不同轨迹上可能不同。

| 单序列方案/干预 | FP | FN | IDSW | GT 2 换号帧 |
|---|---:|---:|---:|---|
| 仅跳过补偿 | 1,166 | 3,053 | 2 | 412 |
| 完整 adaptive GMC | 1,177 | 3,054 | 1 | 无 |
| 完整组仅撤回398 | 1,168 | 3,054 | 1 | 无 |
| 完整组仅撤回409 | 1,176 | 3,055 | 2 | 412 |
| 仅跳过组只在398启用重估 | 1,175 | 3,054 | 2 | 412 |
| 仅跳过组只在409启用重估 | 1,167 | 3,054 | 2 | 无（GT1后来再换号） |
| 完整 adaptive GMC + Dual-low | 1,168 | 3,054 | 1 | 无 |

撤回398帧即可切断9个FP，但撤回409帧会让GT 2在412帧重新换号。另一个提高总体采用门限的历史对照要求 LightGlue 相对备用中位残差额外改善1 px，虽然保住GT2，但GT1后来又发生换号，整段IDSW回到2。说明无差别削弱替代变换的使用存在代价。

因此，最终方法不根据具体帧号撤回变换，而以普适的、因果在线的双几何门控制低分关联。规则只读取当前及过去的信息，不读取真值、序列名、GT或轨迹编号。

全量30段验证：

| 方案 | FP | FN | IDSW |
|---|---:|---:|---:|
| 完整自适应 GMC | 13,411 | 119,597 | 397 |
| 最终 G（+Dual-low） | 13,401 | 119,597 | 397 |
| 差值 | −10 | 0 | 0 |

10个减少的FP有9个来自设计规则的 DJI_0030_2，另1个来自 DJI_0303_2。其余序列合计效果较小；此证据说明所针对的错误链被抑制，不能解释为大幅提升所有场景的误报性能。

证据：[单帧干预原表](../modules/G/experiments/dji0030_single_frame_intervention.csv)、[第3轮报告](../../results/vttiny/iterations/v0.4-motion-blur/gmc/03-dji0030/实验报告.md)、[逐帧变化](../../results/vttiny/iterations/v0.4-motion-blur/gmc/03-dji0030/diagnosis/frames.csv)。

---

## 10. G/B 协同保护：长间隔重连 R（非 G_core 独立贡献）

### 10.1 组合错因

G 改变轨迹的空间状态，而 B 使用这些真实同帧预测与候选短轨迹进行身份验证。因此二者之间存在跨帧交互：补偿改变可能经过 Lost 期间的状态传播，在后续 B 恢复或者原生高分找回时改变匹配成本。

![长间隔重连耦合](../figures/method_G/G17_joint_long_gap.svg)

**图 G-17　G/B 联合错因及单轨迹干预（真实事件数据重绘）。** 不同于§8–9的无B单G实验，本图是 G 与 B 组合后的另一条状态传播路径。

DJI_0030_2 真实归因：

- 第409帧 LightGlue 改变历史轨迹 ID 4 的状态；该轨迹在427帧之前的399次输出均被官方CLEAR计为FP。
- 第423、424、427帧积累三次候选观测，分数0.135、0.115、0.192，均无有效外观比较。当前恢复年龄19帧。
- 第427帧 BG_core 的 B 恢复成本为0.6491，刚好通过原0.65门限；单B的相应成本为0.7516。ID 4 命中GT 4，发生从原ID 7到ID 4的换号。
- 427帧后轨迹ID 4 在尾部共输出66框，只有427和433帧命中GT 4，另64框均为FP。
- 仅将第409帧 ID 4 的状态补偿换回原生、其他轨迹和候选池保留完整策略，从头重放后FP由1347降至1283、IDSW由1降至0；撤回该帧全局变换则在427帧的相应成本升至0.7941。只拒绝427帧那一次恢复仍可能在428帧重试成功。

另一典型序列 DJI_0169_3 有两条路径：174帧失联22帧的ID12通过原生高分成本0.741接回，后续新增22个FP；108帧ID7通过B成本0.6454接回已被ID6匹配的GT6附近检测，随后身份归属切换又切回。它们说明只保护B恢复或只保护当帧低分关联都不够。

证据：[B/G组合错因与修正报告](../../results/vttiny/iterations/v0.4-motion-blur/gmc/04-b-gmc-recovery/forensics/逐帧归因与修正实验.md)。

### 10.2 长间隔暴露条件

设轨迹最后一次真实观测帧为 $t_i^{last}$，当前恢复年龄：

$$
\Delta t_i=t-t_i^{last}.
$$

记最近一次正式变换不同于原生 SOF 的帧为：

$$
t^{change}=\max\{k\le t:M_k^{selected}\ne M_k^{SOF}\}.
$$

未出现变换改变时，实际实现初始值为−1。定义：

$$
\boxed{
\mathcal R_i(t)=\mathbb I(\Delta t_i>5)
\mathbb I(t^{change}\ge t_i^{last}).
}
$$

5帧对应 B 的证据窗口，实际是严格大于窗口。代码记录的是全局最近变换改变帧，而不是逐条轨迹传播的精确不确定性概率。符合暴露条件只表示需要更加谨慎，并不等于确认该轨迹一定错误。

### 10.3 两处代价裕量及额外观测证据

对受暴露的 Lost 轨迹，利用 B 已有歧义裕量 $\mu=0.10$：

$$
\boxed{
\tau_B^R=0.65-0.10=0.55,\quad
\tau_H^R=0.80-0.10=0.70.
}
$$

B 恢复原本要求成本严格小于0.65；R 对已 plausible 的长间隔候选进一步拒绝成本大于0.55者，故新增上限为≤0.55。原生高分关联对受暴露的 Lost 轨迹将原本处于 $(0.70,0.80]$ 的边设为1。除此之外，`evidence_both` 还拒绝如下 B 恢复证据不足的候选：

$$
\boxed{
\left(\max_k s_k\le0.50\right)\land
\left(|\mathcal K_a|=0\right)
\Rightarrow\text{拒绝本次恢复}.
}
$$

这里 $\mathcal K_a$ 为可用外观比较索引集合。全低分且无外观时，在长间隔暴露条件下不恢复。每帧重新判断，后续获得充分证据仍可恢复；最终不启用历史 `pending_guarded` 原ID额外暂存方案。

源码：[lost_camera_margin.py](../modules/G/code/lost_camera_margin.py)，`observe, exposed, recovery_pair, high_cost`。

### 10.4 R 的独立条件增量

| 固定B+G，加入R | ΔHOTA | ΔIDF1 | ΔMOTA | ΔFP | ΔFN | ΔIDSW |
|---|---:|---:|---:|---:|---:|---:|
| W关闭：BG_R_low10 − BG_core | −0.0058 | +0.0207 | +0.0556 | −103 | +9 | −6 |
| W开启：Final − BG_core_W | +0.0009 | +0.0161 | +0.0517 | −103 | +14 | −4 |

在无W的历史 B/G 联合对照中，103个净减少FP中67个来自 DJI_0030_2、35个来自 DJI_0169_3，其余28段合计减少1个FP。两个针对性问题样本已参与规则设计，收益集中，必须保留额外漏检和HOTA取舍；不能将该分解直接套用到有W条件。

R 属于组合风险控制，在正式论文建议放到整体方法的协同保护或集成小节，不包装成第四个主要创新，也不把 R 的103个FP收益算成独立 G 的贡献。

---

## 11. 完整算法流程与参数

### 11.1 G_core 逐帧伪代码

以下伪代码概括冻结源码，省略缓存与版本校验、日志和上游函数细节。第一帧无历史图像时沿用原生变换。

~~~python
for frame in video:
    # 原生 KF 预测；参与轨迹池及状态沿用原生/公共适配
    predicted_tracks = native_predict(tracks)
    M_sof = native_sof(curr_rgb, curr_detections)

    M_selected = M_sof
    M_backup = M_sof
    choice = "sof"

    curr_mask = foreground_free(curr_rgb, curr_detections)
    qualified = {}

    if prev_rgb is not None:
        P, Q = heldout_bidirectional_lk(
            prev_rgb, curr_rgb, prev_mask, curr_mask
        )

        if len(P) >= 12 and covered_cells(P) >= 4:
            E50, E80 = residual(M_sof, P, Q)

            if E50 > 1.0 or E80 > 2.0:
                candidates = {"identity": identity_matrix}
                # 只在触发时调用学习匹配器
                matches = superpoint_lightglue(prev_rgb, curr_rgb)
                M_lg = fit_and_check_geometry(
                    matches, prev_mask, curr_mask
                )
                if M_lg is not None:
                    candidates["lightglue"] = M_lg

                for name, M in candidates.items():
                    med, p80 = residual(M, P, Q)
                    if (E50 - med >= max(0.35, 0.20 * E50)
                            and p80 <= E80 + 0.25):
                        qualified[name] = (M, med, p80)

                if qualified:
                    choice = min(
                        qualified,
                        key=lambda k: (
                            qualified[k][1], qualified[k][2]
                        )
                    )
                    M_selected = qualified[choice][0]

                if "identity" in qualified:
                    M_backup = identity_matrix

    dual_active = (
        choice == "lightglue"
        and not array_equal(M_selected, M_backup)
    )

    # 同一补偿前状态；备用框只用于关联验证
    if dual_active:
        backup_boxes = project_backup_boxes(
            predicted_tracks, M_backup
        )

    native_multi_gmc(predicted_tracks, M_selected)

    # 启用B时在原生关联前缓存真实同帧预测
    # 组合R开启时，原生高分Lost找回额外执行保护
    native_high_association()

    low_cost = native_iou_cost_for_unmatched_tracked()
    if dual_active:
        mask_edges_failing_backup_iou(
            low_cost, backup_boxes, threshold=0.5
        )
    native_low_association(low_cost)
    unconfirmed_association()

    # 完整算法：B恢复（可含R）与正常起轨，然后W0
    finalize_and_output()

    prev_rgb, prev_mask = curr_rgb, curr_mask
~~~

实际调用链：`Selector.apply` → `WarpCamera.apply`（native, used, backup, record）→ 原生 GMC hook → `capture_priors`（仅适用时）→ `STrack.multi_gmc` → `LowMatchGuard._second_association` 或 B 集成的 `guard_low_cost`。B 路径中在原生匹配前记录补偿后的历史预测及投影协方差。W 位于正式输出前。仅在组合保护启用时通过 `LostCameraMargin` 限制 B 与原生高分重连。

### 11.2 冻结参数汇总

| 分类 | 参数 | 值 |
|---|---|---:|
| 背景 | box_padding | 2 px |
| 背景 | grid | 4×4 |
| 验证 | validation_scale | 0.5 |
| 验证 | corners_per_cell | 12 |
| 验证 | corner quality / minDistance | 0.015 / 4（缩放图） |
| 验证 | LK winSize / maxLevel | 15×15 / 2 |
| 验证 | fb_max | 1 px |
| 验证 | min_validation / min_cells | 12 / 4 |
| 触发 | median_trigger / p80_trigger | 1 / 2 px（严格大于） |
| 学习匹配 | max_keypoints | 512 |
| 拟合 | fit_min_matches / min_cells | 12 / 4 |
| 拟合 | min_inliers / min_inlier_fraction | 10 / 0.50 |
| 拟合 | 内点覆盖格数 | ≥4 |
| RANSAC | ransac_px | 2 px |
| RANSAC | maxIters / confidence / refineIters | 1000 / 0.99 / 10 |
| 几何 | scale_min / scale_max | 0.85 / 1.18 |
| 几何 | translation_diagonal | 0.25 |
| 选择 | min_gain_px / min_relative_gain | 0.35 px / 0.20 |
| 选择 | max_p80_regression | 0.25 px |
| Dual-low | 正式及备用IoU门限 | 0.50 |
| 组合R（另计） | B窗口 / 暴露间隔 | 5 / >5帧 |
| 组合R（另计） | B及原生高分收紧代价 | 0.55 / 0.70 |

来源为冻结 `POLICY`、源码实际函数参数、[reference.json](../modules/G/code/reference.json) 及公共配置；未重新调参。

---

## 12. 方法设计的实验证据

本节保留直接支撑设计的核心对照，后续03实验素材阶段再统一组织论文正式对比表。指标差值使用未取整原数值计算后保留4位小数，因此与表中已取整值直接相减偶尔相差末位。

### 12.1 GMC 第二轮：恒等与 LightGlue 候选的四组消融

固定YOLO11-M RGB-T检测缓存、RGB ReID、原生KF和关联设置。此处四组均无B/W/R，完整adaptive GMC尚未加入Dual-low。

| 方法 | HOTA | DetA | AssA | IDF1 | MOTA | FP | FN | IDSW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原始 BoT-SORT | 37.8608 | 25.1865 | 58.3658 | 42.4507 | 25.7593 | 13,397 | 119,645 | 422 |
| 仅允许跳过 | 37.8825 | 25.2027 | 58.3966 | 42.4877 | 25.7971 | 13,397 | 119,597 | 402 |
| 仅允许 LightGlue | 37.9483 | 25.1867 | 58.6179 | 42.5961 | 25.7626 | 13,405 | 119,649 | 404 |
| 完整 adaptive GMC | 37.9604 | 25.2033 | 58.6187 | 42.6211 | 25.7921 | 13,411 | 119,597 | 397 |

| 差值 | ΔHOTA | ΔIDF1 | ΔMOTA | ΔFP | ΔFN | ΔIDSW |
|---|---:|---:|---:|---:|---:|---:|
| 仅跳过 − 原始 | +0.0217 | +0.0370 | +0.0378 | 0 | −48 | −20 |
| 仅重估 − 原始 | +0.0874 | +0.1454 | +0.0033 | +8 | +4 | −18 |
| 完整 − 原始 | +0.0995 | +0.1704 | +0.0328 | +14 | −48 | −25 |
| 完整 − 仅跳过 | +0.0778 | +0.1334 | −0.0050 | +14 | 0 | −5 |
| 完整 − 仅重估 | +0.0121 | +0.0250 | +0.0295 | +6 | −52 | −7 |

仅允许恒等即减少20次换号与48个FN，FP持平；在此基础上引入LightGlue提高HOTA和IDF1并再减少5次换号，同时增加14个FP。两项机制收益并非简单相加，完整方案HOTA最高，而仅跳过方案MOTA更高。由此引出后续Dual-low设计。

### 12.2 典型序列的候选适用性

![两个序列候选消融](../figures/method_G/G20_sequence_ablation.svg)

**图 G-20　不同观测序列中的候选变换适用性（E04，真实实验数据重绘）。** DJI_0109_1 两种候选均能带来明显身份保持收益；DJI_0173_2 的 LightGlue 候选未通过完整选择条件，而恒等候选有效。

| 序列 | 方法 | HOTA | IDF1 | MOTA | FP | FN | IDSW |
|---|---|---:|---:|---:|---:|---:|---:|
| DJI_0109_1 | 原始 | 44.1836 | 63.6943 | 60.0000 | 0 | 23 | 13 |
| | 仅跳过 | 66.0108 | 92.2156 | 85.5556 | 0 | 13 | 0 |
| | 仅重估 | 66.5658 | 92.2156 | 85.5556 | 0 | 13 | 0 |
| | 完整 | 66.5658 | 92.2156 | 85.5556 | 0 | 13 | 0 |
| DJI_0173_2 | 原始 | 10.3235 | 7.0440 | 4.4444 | 147 | 252 | 31 |
| | 仅跳过 | 13.2633 | 11.6931 | 8.0000 | 155 | 234 | 25 |
| | 仅重估 | 10.3235 | 7.0440 | 4.4444 | 147 | 252 | 31 |
| | 完整 | 13.2633 | 11.6931 | 8.0000 | 155 | 234 | 25 |

DJI_0109_1 中三种改进均将13次换号降至0；仅重估与完整方法的八项指标一致，但逐帧轨迹仍可区分。DJI_0173_2 中学习匹配器调用446次，LightGlue变换通过全部采用条件的次数为0；恒等候选被采用61次，仅跳过与完整方案逐字节相同。因此不应无条件将原生SOF替换为学习式匹配器。

### 12.3 真实候选决策分布

![自适应选择统计](../figures/method_G/G18_selection_distribution.svg)

**图 G-18　历史完整 adaptive GMC 的真实选择分布（E04）。** 12,590帧中97%以上保留原生变换；选择次数与学习匹配器调用次数不同。

| 范围 | 帧数 | 触发 | 仅跳过采用 | 仅LightGlue采用 | 两候选均合格 | 完整选恒等 | 完整选LightGlue | 完整选SOF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DJI_0109_1 | 90 | 28 | 26 | 26 | 25 | 16 | 11 | 63 |
| DJI_0173_2 | 450 | 446 | 61 | 0 | 0 | 61 | 0 | 389 |
| 全量 | 12,590 | 1,692 | 314 | 108 | 85 | 285 | 52 | 12,253 |

全量85帧两个候选同时合格，完整组其中56帧选恒等、29帧选LightGlue。共触发1,692帧（约13.44%），实际采用替代337帧（约2.68%）。选择恒等285帧、LightGlue52帧、SOF12,253帧（约97.32%）。仅重估和完整组各调用学习匹配器1,692次，而不是52次。说明候选选择具有保守性；调用开销仍需如实评价。

证据：[E04 · 四组消融报告](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/gmc/02-factorial/实验报告.md)、[逐序列表](../modules/G/experiments/gmc_factorial_by_sequence.csv)。

### 12.4 最终 G 的独立有效性

采用 adaptive GMC + `dual_low`，保留原生滤波器、不启用历史输出中心修正：

| 指标 | N | G | 增量 |
|---|---:|---:|---:|
| HOTA ↑ | 37.8608 | 37.9603 | +0.0994 |
| DetA ↑ | 25.1865 | 25.2035 | +0.0170 |
| AssA ↑ | 58.3658 | 58.6180 | +0.2521 |
| IDF1 ↑ | 42.4507 | 42.6228 | +0.1721 |
| MOTA ↑ | 25.7593 | 25.7977 | +0.0384 |
| FP ↓ | 13,397 | 13,401 | +4 |
| FN ↓ | 119,645 | 119,597 | −48 |
| IDSW ↓ | 422 | 397 | −25 |

独立 G 的 HOTA、IDF1 增幅较小，AssA与换号改善更符合其空间关联定位。不能把局部序列明显的提升写成全量HOTA大幅提升。

### 12.5 R5-A：在不同组合中只切换 G

![G 条件增量](../figures/method_G/G19_factorial_effects.svg)

**图 G-19　R5-A 四组条件增量（E06，真实数据重绘）。** R关闭，其他模块固定，仅改变G。注意有B后HOTA增量明显缩小，IDF1并非四组均为正。

| 对照 | ΔHOTA | ΔDetA | ΔAssA | ΔIDF1 | ΔMOTA | ΔFP | ΔFN | ΔIDSW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G − N | +0.0994 | +0.0170 | +0.2521 | +0.1721 | +0.0384 | +4 | −48 | −25 |
| BG_core − B | +0.0205 | +0.0143 | +0.0359 | +0.0025 | −0.0278 | +105 | −39 | −16 |
| GW − W | +0.1037 | +0.0155 | +0.2658 | +0.1908 | +0.0523 | −21 | −49 | −24 |
| BG_core_W − BW | +0.0156 | +0.0206 | +0.0111 | −0.0013 | −0.0373 | +129 | −46 | −16 |

四种条件下FN、IDSW均减少，换号减少16～25次，是G较为一致的收益。B开启后总体增益较小且FP可能增加，说明两个模块收益部分重叠并存在交互。各组未估计统计显著性，不能把单次开发集对照解释为统计意义上的独立泛化证据。

证据：[E06 · R5-A](../../results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)、[conditional_effects_G.csv](../modules/G/experiments/conditional_effects_G.csv)。

### 12.6 T3：固定 B 的内部消融与 R 条件增量

| 组别 | HOTA | IDF1 | MOTA | FP | FN | IDSW |
|---|---:|---:|---:|---:|---:|---:|
| B | 38.8450 | 44.0596 | 25.6942 | 15,943 | 117,264 | 374 |
| B_skip_only | 38.8611 | 44.0725 | 25.7026 | 15,981 | 117,228 | 357 |
| B_adaptive_no_dual_low | 38.8654 | 44.0611 | 25.6631 | 16,054 | 117,225 | 358 |
| BG_core | 38.8654 | 44.0621 | 25.6664 | 16,048 | 117,225 | 358 |
| BG_R_low10 | 38.8596 | 44.0828 | 25.7220 | 15,945 | 117,234 | 352 |

| 逐项加入 | ΔHOTA | ΔIDF1 | ΔMOTA | ΔFP | ΔFN | ΔIDSW |
|---|---:|---:|---:|---:|---:|---:|
| B_skip_only − B | +0.0161 | +0.0129 | +0.0083 | +38 | −36 | −17 |
| B_adaptive_no_dual_low − B_skip_only | +0.0043 | −0.0114 | −0.0395 | +73 | −3 | +1 |
| BG_core − B_adaptive_no_dual_low | +0.0000 | +0.0010 | +0.0033 | −6 | 0 | 0 |
| BG_R_low10 − BG_core | −0.0058 | +0.0207 | +0.0556 | −103 | +9 | −6 |
| Final − BG_core_W | +0.0009 | +0.0161 | +0.0517 | −103 | +14 | −4 |

前三行为G内部机制的条件增量，最后两行只衡量B/G联合保护R。固定B时，允许LightGlue的增量很小甚至带来误报、IDF1负向变化；Dual-low起到定向FP抑制作用，而不是独立的大幅指标提升。不要忽略接近零和负向结果。

历史还对找回后KF重估、`dual_low_center`（额外高分输出中心修正）、更严格重估采用门限、`pending_guarded`（原ID暂存）进行了对照，最终均不纳入G_core或Final。保留原生KF和状态更新逻辑。

证据：[E07 · R5 T3/F5](../../results/vttiny/thesis-finalization/r5/t3-f5/README.md)、[t3_arms.csv](../modules/G/experiments/t3_arms.csv)、[t3_contrasts.csv](../modules/G/experiments/t3_contrasts.csv)。

### 12.7 运行效率与工程应用边界

![GMC历史耗时](../figures/method_G/G21_runtime.svg)

**图 G-21　历史GMC专项实验平均跟踪更新时间（真实服务器归档数据）。** 固定检测和RGB ReID缓存，包含关联、GMC、缓存特征处理与实验记录；不包含图像读取、检测推理、ReID提取、模型加载与TrackEval。

| 历史第二轮方法 | 全量累计更新/s | 平均每帧/ms |
|---|---:|---:|
| 原始 BoT-SORT | 31.40 | 2.49 |
| 仅允许跳过 | 59.59 | 4.73 |
| 仅允许 LightGlue | 88.50 | 7.03 |
| 完整 adaptive GMC | 88.51 | 7.03 |

背景验证本身也具有开销。按需触发有减少不必要重估的工程动机，但本表不是与“每帧强制LightGlue”同协议测速结果，不能由调用频率直接推算节省的端到端耗时。

R8 在同一服务器RTX PRO 6000 Blackwell上另行比较完整方法，每种方法在固定三段、300帧测量窗口中重复3次：

| 方法 | 在线端到端FPS | 在线P95/ms | 观测显存峰值/MiB |
|---|---:|---:|---:|
| N | 20.645 | 93.237 | 3,844 |
| B | 17.696 | 123.998 | 3,844 |
| BG_R_low10 | 15.202 | 126.139 | 3,944 |
| Final | 15.064 | 129.210 | 3,944 |

R8包含RGB/IR读取、固定检测、RGB ReID、在线GMC及关联等完整链路；并非G单模块独立FPS。缓存后端不计重估开销，不与在线结果混用。当前尚无Jetson Orin NX上的本轮实测结果。

证据：[E16 · R8 运行效率](../../results/vttiny/thesis-finalization/r8/README.md)、[E04 · 历史GMC耗时](../../results/vttiny/iterations/v0.4-motion-blur/gmc/02-factorial/实验报告.md)。

---

## 13. 与原始 BoT-SORT 的方法差异

| 维度 | 原始 BoT-SORT | G / 相关集成 |
|---|---|---|
| 相机运动估计 | 原生 SOF | 原生优先，条件触发恒等与学习匹配重估 |
| 补偿可靠性 | 原生估计及其原有检查 | 额外背景掩膜、留出LK点、分位残差评价 |
| 空间支持 | 原生匹配方式 | 4×4交错分区及拟合/验证覆盖约束 |
| 异常补偿 | 原生处理 | 充分改善时选择替代变换，否则保留 |
| 学习匹配器 | 无 | 仅触发时调用已有冻结SuperPoint/LightGlue |
| 正式轨迹状态 | 原生KF与GMC | 保留原生KF，单个选中变换 |
| 原生低分关联 | 单预测框IoU | 适用时用正式与备用预测框双重门控；合法成本不变 |
| B协同保护 | 无新增模块 | 完整Final另外使用R，不计入G_core |
| 红外GMC及三维估计 | 无 | 不引入；使用RGB二维背景及检测框 |

## 14. 建议的论文方法组织

### 14.1 三个递进技术组成

- **G1 基于背景留出验证的运动补偿可靠性评估。** 解决动态非稳定背景下原生补偿可靠性不足；前景屏蔽、棋盘格、双向LK、支持与分位残差。
- **G2 可靠性驱动的多候选相机运动变换选择。** 解决不同观测状态需要不同补偿策略；SOF、恒等、LightGlue部分仿射重估，统一留出点和改善门限。
- **G3 基于双重几何一致性的低分关联保护。** 解决背景对齐改善与局部目标关联质量不一致；同先验双预测、选择性屏蔽原生低分边。

可靠性评估 → 补偿策略选择 → 关联风险控制。这三部分是同一核心创新的内部机制，不将LightGlue、SuperPoint、RANSAC、恒等变换或KF作为各自独立的新算法。R建议在完整算法集成中单独说明。

中文名称建议：**基于可靠性评估的自适应相机运动补偿与关联保护模块**。

英文名称暂定：Reliability-guided Adaptive Motion Compensation and Association Guard（RAMC-AG）。待 W 方法素材完成后，再与 B 的 STIR 及整体算法命名统一，不作为已经确定的正式论文名称。

### 14.2 建议优先保留的数学公式

| 核心公式 | 体现机制 |
|---|---|
| 复合运动、相机补偿误差 | 现实问题的数学解释 |
| 前后向一致性误差及覆盖约束 | 验证点可信度与空间支持 |
| Median/P80 重投影残差 | 背景可靠性评价 |
| 自适应触发变量 | 何时值得重估 |
| 几何有效性与候选改善约束 | 如何选择适当变换 |
| 同先验双预测与双重IoU门控 | 目标级风险控制 |
| R的暴露条件及双阶段裕量 | 组合保护，建议在集成小节 |

### 14.3 论文贡献表述素材（非最终正文）

针对无人机动态观测与海面非稳定背景共同作用下，相机运动补偿易产生估计偏差并进一步影响弱小目标空间关联的问题，提出一种基于可靠性评估的自适应相机运动补偿与关联保护方法。首先，通过检测引导的前景屏蔽、空间交错划分及双向光流一致性验证构建背景留出验证点，基于多统计量重投影残差评估原生相机运动补偿的可靠性；其次，引入恒等变换与学习式局部特征匹配重估作为替代补偿候选，结合几何有效性约束及残差改善条件，自适应选择适合当前观测状态的运动变换；最后，针对替代变换可能诱发错误低分关联的问题，构建基于所选变换与备用变换的双重几何一致性约束，降低不可靠量测写入及错误轨迹持续传播的风险，从而改善动态观测条件下目标跟踪的空间一致性与身份保持能力。

实验结论建议明确为：在本开发评测协议下，G 在四种组合条件中均减少IDSW和FN，身份关联收益较为一致；在B开启后总体增益有限，并存在FP和时延代价。不能仅凭模块整体或组合消融声称G1内所有子规则各自独立有效。

---

## 15. 源码、实验与图表索引

### 15.1 真实实现及版本

以下六份G冻结源码的 Git blob 与 [manifest.json](../modules/G/manifest.json) 所记一致（前一轮对话读取结果）。阅读副本仅用于写作，真实复现按原路径及冻结运行协议。

| 文件 | Git blob / 对应内容 |
|---|---|
| [frozen_gmc.py](../modules/G/code/frozen_gmc.py) | `7a81b9aa94405a2e53f3f8469f431f9bca0bf403`；POLICY、掩膜、4×4分区、heldout、residual、Matcher |
| [gmc_variants.py](../modules/G/code/gmc_variants.py) | `9fc03bfff057d9da72b38ef70cced845b9f11af6`；fit_lightglue、qualified、Selector.apply |
| [camera.py](../modules/G/code/camera.py) | `ceb5088c307f4917c565542931a6bb6818c34fee`；变换缓存/在线、备用规则与输入版本核验 |
| [worker.py](../modules/G/code/worker.py) | `1611bb7f5527cd7ca9fd539b9535ab763325a416`；warp、guard_low_cost、R组合接入 |
| [reference.json](../modules/G/code/reference.json) | `bd3dd878692ad2fca2c4d1471f2b0eb331b6bfd0`；冻结权重、策略和源指纹 |
| [lost_camera_margin.py](../modules/G/code/lost_camera_margin.py) | `69c3291268d2437642f40a435485208a33ef675a`；暴露、B恢复与原生高分裕量 |
| [原 guard.py](../../experiments/vttiny_gmc/native_botsort_gmc_0030_fp_v1/guard.py) | `f6038c02e99fd3142d5cc2d9c1d2a2bbf12d8ffe`；projected_xyxy、capture_priors、LowMatchGuard |
| [r5_native_core.py](../modules/common/code/r5_native_core.py) | `c06bec915ebe339fd32824b8598b2bcf8e1f18fc`；无B条件下的G及W适配 |
| [公共集成](../modules/common/README.md) | 冻结调用顺序、实验设置、复现入口 |
| [adapter_v2.py](../../botsort_plus/adapter_v2.py) | 与B集成的预测、GMC、原生关联、B与起轨流程 |
| [G README](../modules/G/README.md) | G/R区分、精确条件增量与代码导航 |

### 15.2 既有证据编号与原始数据入口

| 引言证据 | 归档 | 对应内容 |
|---|---|---|
| E01 | [v0.4 D2](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)；[D2_frame_effect.csv](../modules/G/experiments/D2_frame_effect.csv) | 原生SOF同状态前后误差变化 |
| E04 | [GMC四组消融](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/gmc/02-factorial/实验报告.md)；[gmc_factorial_by_sequence.csv](../modules/G/experiments/gmc_factorial_by_sequence.csv) | 恒等、LightGlue、完整自适应候选的独立与条件增量、选择频率和耗时 |
| E05 | [GMC总览](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/gmc/README.md)；[第三轮报告](../../results/vttiny/iterations/v0.4-motion-blur/gmc/03-dji0030/实验报告.md)；[反事实原表](../modules/G/experiments/dji0030_single_frame_intervention.csv) | 398/409帧因果定位，Dual-low |
| E06 | [R5-A](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)；[conditional_effects_G.csv](../modules/G/experiments/conditional_effects_G.csv) | 四对条件增量，仅切换G、关闭R |
| E07 | [T3/F5](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/t3-f5/README.md)；[t3_arms.csv](../modules/G/experiments/t3_arms.csv)、[t3_contrasts.csv](../modules/G/experiments/t3_contrasts.csv) | 固定B后候选机制、Dual-low及R条件效果 |
| E11 | [R6困难分层](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r6/report/REPORT.md) | 等效边长实例帧统计 |
| E16 | [R8效率](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r8/README.md) | 缓存后端、在线端到端、硬件与测量范围 |
| E05补充联合诊断 | [GMC第4轮B/G](../../results/vttiny/iterations/v0.4-motion-blur/gmc/04-b-gmc-recovery/README.md)；[逐帧归因与修正](../../results/vttiny/iterations/v0.4-motion-blur/gmc/04-b-gmc-recovery/forensics/逐帧归因与修正实验.md) | R的来源、两段联合错因与干预，不新增引言编号 |

外部方法背景沿用引言已有文献入口：[BoT-SORT](https://arxiv.org/abs/2206.14651)、[LightGlue (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/html/Lindenberger_LightGlue_Local_Feature_Matching_at_Light_Speed_ICCV_2023_paper.html)。实际网络权重和运行版本依照项目冻结记录；本次不声称进行了新的文献综述。

### 15.3 配套 SVG 清单

| 编号 | 文件 | 性质及用途 |
|---|---|---|
| G-01 | [G01_module_position.svg](../figures/method_G/G01_module_position.svg) | 原理：三模块研究定位 |
| G-02 | [G02_compound_motion.svg](../figures/method_G/G02_compound_motion.svg) | 原理：无人机与落水目标复合运动 |
| G-03 | [G03_background_motion.svg](../figures/method_G/G03_background_motion.svg) | 原理：动态背景破坏统一运动假设 |
| G-04 | [G04_native_gmc.svg](../figures/method_G/G04_native_gmc.svg) | 原理：原生KF与GMC |
| G-05 | [G05_d2_frame_statistics.svg](../figures/method_G/G05_d2_frame_statistics.svg) | 实测：D2全量统计 |
| G-06 | [G06_d2_sequence_effect.svg](../figures/method_G/G06_d2_sequence_effect.svg) | 实测：D2典型序列差异 |
| G-07 | [G07_architecture.svg](../figures/method_G/G07_architecture.svg) | 原理：总体结构 |
| G-08 | [G08_foreground_mask.svg](../figures/method_G/G08_foreground_mask.svg) | 原理：前景掩膜 |
| G-09 | [G09_checkerboard_holdout.svg](../figures/method_G/G09_checkerboard_holdout.svg) | 原理：棋盘格拟合/留出划分 |
| G-10 | [G10_bidirectional_lk.svg](../figures/method_G/G10_bidirectional_lk.svg) | 原理：双向LK |
| G-11 | [G11_reprojection_residual.svg](../figures/method_G/G11_reprojection_residual.svg) | 原理：重投影残差 |
| G-12 | [G12_median_p80.svg](../figures/method_G/G12_median_p80.svg) | 数学示例：Median/P80 |
| G-13 | [G13_identity_candidate.svg](../figures/method_G/G13_identity_candidate.svg) | 原理：恒等候选 |
| G-14 | [G14_lightglue_reestimate.svg](../figures/method_G/G14_lightglue_reestimate.svg) | 原理：学习式重估 |
| G-15 | [G15_dual_geometry.svg](../figures/method_G/G15_dual_geometry.svg) | 原理：双重几何门 |
| G-16 | [G16_counterfactual_398_409.svg](../figures/method_G/G16_counterfactual_398_409.svg) | 实测：单帧反事实事件重绘 |
| G-17 | [G17_joint_long_gap.svg](../figures/method_G/G17_joint_long_gap.svg) | 实测：B/G联合错因及单轨迹反事实 |
| G-18 | [G18_selection_distribution.svg](../figures/method_G/G18_selection_distribution.svg) | 实测：自适应候选选择频率 |
| G-19 | [G19_factorial_effects.svg](../figures/method_G/G19_factorial_effects.svg) | 实测：R5-A条件增量 |
| G-20 | [G20_sequence_ablation.svg](../figures/method_G/G20_sequence_ablation.svg) | 实测：两序列四组消融 |
| G-21 | [G21_runtime.svg](../figures/method_G/G21_runtime.svg) | 实测：历史GMC耗时 |

正式论文的图号、配色及真实视频图卡选取仍需在04图表素材阶段统一。398/409关键帧建议优先作为答辩案例。SVG为静态矢量重绘，不将示意图当作真实海上图像。

---

## 16. 本轮整理结论与后续复用

G 的创新不是重新训练运动估计网络或大幅改变滤波器，而是在传统二维全局补偿中建立两个层次的可靠性判断：背景级留出验证决定是否替换原生变换，目标级双几何验证决定是否允许受新变换影响的低分边继续更新状态。

**研究闭环：** 无人机与动态背景复合运动、微小目标尺度敏感 → 原生SOF局部失效与门限穿越 → 可靠性及空间一致性科学问题 → G1留出验证、G2多候选选择、G3关联保护 → D2、四组消融、关键帧反事实与全因子增量支撑。完整算法额外通过R控制G/B联合长间隔重连风险。

| 研究价值 | 当前结论 |
|---|---|
| 场景针对性 | 明确；面向无人机动态观测、非稳定背景与微小目标 |
| 方法逻辑 | 评估、选择、风险控制形成完整链路 |
| 实证基础 | 同状态诊断、分支消融、真实单帧反事实 |
| 整体增量 | 小幅HOTA/IDF1收益；四种组合下FN、IDSW均减少 |
| 代价与不足 | 部分FP增加，时延开销，局部保护收益集中，真实海况及跨数据集泛化尚需验证 |

本轮依据已确认的对话解读整理并直接归档，未重新开展实验，不独立复核上游 SOF 全部内部参数，也不宣称SVG已完成最终论文排版校验。保留历史失败、接近零及负向结果。后续 W 素材可继续沿用问题诊断—机制—数学—实例—证据—源码索引的组织方式。
