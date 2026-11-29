# 模块 B：基于尺度感知与短轨迹时序证据的失联身份恢复

> **海上落水目标跟踪 · 毕业论文研究素材 02-B（复核稿）**  
> **用途**：方法理解、后续论文写作与答辩准备；不是论文正式初稿。  
> **依据**：`fushiqinghua/BOT-SORT-Plus` 的 `paper_writing` 分支、已完成的 `materials/01_introduction.md`、冻结源码与原始实验归档，并参考《BoT-SORT_模块B_详细解读_修订版(1).md》。  
> **最终实现**：`B_early_moderate`。本文件不改变算法，不开展新的实验，不同步仓库。  
> **整理日期**：2026-11-29。

## 00 阅读导览与版本口径

**核心思想：将失联目标的单帧检测关联问题，转化为具有尺度感知、时序一致性及身份竞争约束的短轨迹级身份恢复问题。**

原始 BoT-SORT 已具备高分检测重激活 Lost 轨迹的能力。B 并非新增一个完全独立的跟踪器，而是在原生高分、低分与未确认轨迹关联之后，利用尚未被消费的残余观测构建无公开 ID 的候选短轨迹；结合旧轨的真实同帧预测、RGB 外观记忆及失联时间，对候选进行多时刻一致性验证、证据成熟度确认及双向竞争判断，最终使用当前真实检测恢复原 ID。

| 阅读内容 | 对应章节 | 主要用途 |
|---|---|---|
| 研究定位、现实问题、基线失效 | §1–2 | 理解 B 为什么必要，形成研究动机 |
| 总体设计与几何度量 | §3–4 | 从直观问题过渡至核心公式 |
| 短轨迹构建与时序验证 | §5–6 | 理解候选证据和身份一致性度量 |
| 提前确认、竞争与状态更新 | §7–9 | 理解恢复时效性与身份安全约束 |
| 伪代码、计算实例、真实案例 | §10 | 复核算法的完整运行过程 |
| 专项消融与失败分析 | §11 | 将技术设计与实际实验相联系 |
| 论文组织、源码与证据索引 | §12–15 | 支撑后续正式写作、交接与复现 |

### 00.1 冻结版本与实验协议

- 写作分支：[`paper_writing`](https://github.com/fushiqinghua/BOT-SORT-Plus/tree/paper_writing)，由 `research/vttiny-thesis-finalization` 的 `c739cc84a37d9073219d6bebd0e2f8b0afb023d2` 冻结派生。
- 证据冻结提交：[`fb3f6967d010633af95fd3bf6ac14b86bc30e0fb`](https://github.com/fushiqinghua/BOT-SORT-Plus/commit/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb)；历史执行代码源提交 `6451312bf8c96d66291cf3a850d9f1770998331c`。
- 最终三模块：N = 原生 BoT-SORT + RGB ReID + SOF；B = `B_early_moderate`；G = adaptive GMC + `dual_low`；W = W0；R = B/G 组合下长间隔重连的额外保护；Final = B+G+R+W0。`BG_core` 与 `BG_core_W` 均关闭 R；历史 BG 即 `BG_R` 时不可混用。
- 固定输入：YOLO11-M RGB-T 融合检测、微调 RGB CLIP-VeRi ReID 特征；跟踪和评价采用 RGB 坐标。B、G、W 后端不直接使用独立热红外信息。
- 主要实验：VT-Tiny-MOT 官方测试划分（30 段、12,590 帧、179,772 有效 RGB GT 实例帧），全类别 pooled，TrackEval `COMBINED_SEQ`。HOTA、DetA、AssA、IDF1、MOTA 按百分制报告，差值为百分点；FP、FN、IDSW 为计数。
- 官方测试划分已参与算法开发与选模，不能解释为未见数据的独立盲测。海上落水目标是真实应用动机；公共无人机数据上的实验不能直接证明不同真实海况下的泛化能力。

### 00.2 本文图片与证据标识

- **原理示意**：解释算法问题或信息流，不是实拍海面图像。
- **数学示例**：由明示假设和公式计算，不是实测数据。
- **真实实验数据图**：从已归档的 D1、D3、R5-A 或历史 B 专项消融数据重绘，保留来源与样本范围。
- 文中的 E02、E03、E06、E11、E14 与 `01_introduction.md` 中既有证据编号一致，不新增或重编原引言索引。B-01 至 B-18 为本素材临时图号，不是毕业论文最终编号。

本目录所附 SVG 均为可编辑矢量图，按 `materials/02_method_B.md`、`figures/method_B/` 的相对路径组织；公式使用 Markdown LaTeX 数学块。仓库中原始图卡和完整 GT、MOT、检测缓存、权重仍以本地实验环境为准。

---

## 1. 模块 B 的研究定位

### 1.1 在三个创新模块中的作用

![三模块的研究定位](../figures/method_B/B01_module_position.svg)

**图 B-01　三模块的研究定位（原理示意）。** G 关注空间一致性，W 关注观测连续性，B 关注身份一致性；三者共同支撑可靠连续跟踪。图中关系为研究问题层次，不是代码执行顺序。

| 模块 | 核心问题 | 主要研究内容 |
|---|---|---|
| G | 预测位置是否可信？ | 相机运动补偿的可靠性与空间一致性 |
| W | 退化观测是否仍可利用？ | 弱观测准入及受约束的状态更新 |
| **B** | 重新出现的目标属于哪个历史身份？ | 多时刻证据联合验证及旧身份恢复 |

W 主要用于尽可能避免跟踪中断、限制弱量测对状态的错误反馈；B 则是在轨迹已经处于 Lost 状态时，尽可能恢复原有身份。两者分别对应观测连续性的维持和身份连续性的重建，具有互补性而非重复设计。W 也可能接回当前刚失联的合格旧轨，故上述区分是研究侧重点，不是对生命周期的绝对互斥划分。

实际执行顺序为：原生/G 预测与关联 → B 及原生正常起轨 → W 的受约束续接（正式输出前）→ 轨迹状态整理与输出记录。B 优先使用原生分数区间内未消费的高低分检测，W 处理符合自身资格的超低分弱框，二者均不应抢占已经接受的正常输出。R 为 B/G 联合条件下的保护策略，不单独算作 B 或纯 G 的创新。

## 2. 现实难题、基线失效机理与科学问题

### 2.1 海上落水目标为什么容易发生身份断裂？

在无人机海上搜救场景中，落水目标的可观测性随海面环境、目标姿态和无人机观测条件变化而呈现间歇性。

| 现实场景因素 | 对观测的影响 | 对跟踪算法的影响 |
|---|---|---|
| 海浪起伏、目标部分浸没 | 间歇性遮挡、消失与重现 | 缺少连续量测更新 |
| 浪花、泡沫、反光 | 检测分数波动，出现相似伪目标 | 漏关联、错误关联 |
| 无人机高空观测 | 目标像素少，外观判别信息不足 | IoU 对像素偏差敏感，ReID 可靠性受限 |
| 落水人员姿态变化 | 形状、尺度及外观变化 | 当前观测与历史身份特征不一致 |
| 无人机与目标的复合运动 | 失联后运动预测逐步偏离 | 重新出现的目标难以恢复原轨迹 |

![间歇观测导致身份断裂](../figures/method_B/B02_failure_timeline.svg)

**图 B-02　间歇性观测导致身份断裂（原理示意，非真实实验图像）。** 一种可能的失效链为：稳定跟踪 → 观测退化 → 关联失败 → 轨迹失联 → 低分重新出现 → 高分出现但原关联仍失败 → 新建身份。不是每次失联都会导致换号。

对于搜救任务，身份断裂不仅影响 IDF1 或 IDSW，还可能导致同一遇险目标被重复确认，或使下游连续定位和任务决策失去历史参考。这些是应用需求，并非本章已经完成的救援系统效果验证。

### 2.2 原始 BoT-SORT 的三方面局限

#### （1）低置信度观测的利用受轨迹生命周期限制

本项目采用固定的 BoxMOT v16.0.11 发行包（模块报告 16.0.10，源码哈希按 adapter pin）。基线具有 XYWH KF、SOF 相机运动补偿、几何与 RGB ReID 关联、高低分两阶段匹配及轨迹生命周期管理。

| 阶段 | 参与轨迹 | 参与检测及条件 |
|---|---|---|
| 原生高分关联 | Tracked + Lost | 高分检测，IoU/ReID 门控及一对一分配 |
| 原生低分关联 | 高分阶段后仍未匹配且为 Tracked 的轨迹 | 低分检测，IoU 成本上限 0.5 |
| 未确认轨迹关联 | Unconfirmed | 剩余高分检测 |
| 正常起轨 | 无 | 剩余且分数满足 `new_track_thresh=0.60` 的高分检测 |

冻结原生参数：`track_high_thresh=.50`、`track_low_thresh=.10`、`match_thresh=.80`、`proximity_thresh=.50`、`appearance_thresh=.40`、`fuse_first_associate=false`、`track_buffer=60`、`frame_rate=15`。分数拆分的严格边界以固定实现为准，通常高分 `s>0.50`、低分 `0.10<s<0.50`。

第一阶段的 Lost 并非完全无法恢复。通过高分匹配时，原生实现就会使用 `re_activate(new_id=False)` 恢复原 ID。但已经 Lost 的轨迹不参加第二阶段低分匹配。当目标重新浮出水面、只能产生低分框时，即使真实观测已重新出现，原生低分路径仍无法直接将其恢复为原身份。

![原生两阶段关联覆盖范围](../figures/method_B/B03_native_coverage.svg)

**图 B-03　原生两阶段关联的覆盖范围与 B 的切入点（原理示意）。** B 在原生关联之后补充残余观测的时序恢复，不取代原始关联。

#### （2）失联期间运动预测误差累积

原生 KF 的状态为：

$$
\mathbf x_t=[c_x,c_y,w,h,v_x,v_y,v_w,v_h]^\top.
$$

连续跟踪时，可用真实检测量测修正预测状态。简化的线性状态模型为：

$$
\hat{\mathbf x}_{t|t-1}=F\hat{\mathbf x}_{t-1|t-1},\qquad
P_{t|t-1}=FP_{t-1|t-1}F^\top+Q_t.
$$

设从最后一次量测起连续 $k$ 步没有更新，暂按固定 $F,Q$ 且不展开 GMC，可得到：

$$
\hat{\mathbf x}_{t+k|t}=F^k\hat{\mathbf x}_{t|t},
$$

$$
P_{t+k|t}=F^kP_{t|t}(F^k)^\top+
\sum_{\ell=0}^{k-1}F^\ell Q(F^\ell)^\top.
$$

海上目标真实运动可能不满足匀速假设，相机运动补偿也可能存在残余误差，因此长期缺少量测时，单次预测通常难以作为可靠的身份恢复依据。上述公式只用于说明失联后的不确定性传播，不是带尺度相关噪声、Lost 状态约束和逐帧 GMC 的完整运行方程，也不意味着每个实际样本的误差必定单调增大。B 不改变原生 KF 的状态模型或噪声矩阵。

#### （3）单帧几何和外观证据存在身份歧义

重新出现的某个检测框与旧轨预测框接近，并不意味着二者属于同一目标。极小框对数像素偏移敏感；弱纹理和部分遮挡可能使 ReID 判别性不足；持续出现的背景干扰也可能落入旧轨预测区域。单独放宽几何或外观门限容易提高误关联风险。

由此需要将多个时刻的真实候选观测共同作为身份判据，并允许不可靠的关联被拒绝。

### 2.3 实验证据：失联间隔与预测误差（D1，E02）

先前 v0.4 D1 诊断在冻结 `B_early_moderate` 配置下开展：共有 68,060 个具有历史身份锚点且当前有真值的预测轨迹帧，其中 61,301 个可以与同一 GT 的当前检测配对。计算预测框及检测框到对应真值框中心的欧氏距离，并按距离最近一次真实观测的帧数分组。

![D1 中心预测误差](../figures/method_B/B04_d1_prediction_error.svg)

**图 B-04　D1 真实诊断数据重绘。** 横轴为离散间隔桶，并非连续拟合曲线。各桶样本量不同，统计对象是可配对轨迹帧，不是全体 Lost 或独立的恢复事件。

| 距最近一次真实观测 | 可配对轨迹帧 | 预测误差中位数 / px | 检测误差中位数 / px | 预测比检测更偏的比例 |
|---|---:|---:|---:|---:|
| 1 帧 | 57,274 | 1.097 | 0.985 | 56.8% |
| 2–3 帧 | 1,070 | 1.625 | 0.879 | 70.5% |
| 4–10 帧 | 1,313 | 2.273 | 0.820 | 81.0% |
| 11–30 帧 | 1,511 | 14.157 | 0.818 | 92.0% |
| ≥31 帧 | 133 | 22.783 | 0.844 | 94.0% |

D1 的关键发现如下：

1. 正常连续跟踪时，运动预测与检测的中心误差差距较小，说明原生 KF 并非普遍失效，没有必要整体替换。
2. 距最近真实量测时间增长后，同一 GT 可配对样本的预测误差显著扩大，但对应的真实检测仍提供相对准确的位置观测。例如 11–30 帧组的中位数为 14.157 px 与 0.818 px，92.0% 的预测比对应检测更偏。
3. 重新出现的真实检测序列具有值得重新挖掘的信息价值。预测不确定性增大也不意味着应无条件放松关联，而需要在有限搜索范围内重新验证身份。

D1 同时报告：状态协方差 $P$ 的名义 95% 中心椭圆实际覆盖率总体 84.9%，11–30 帧组约 59.7%。这是辅助诊断，不应与 B 使用的投影协方差（包含量测噪声）混为同一个统计，也不能将 B 的几何搜索门解释成经过概率校准的置信区域。

**边界**：D1 在已经启用 B 的历史配置上诊断，并非纯原生算法独立因果对照；≥31 帧组只用于揭示退化现象，超过最终 B 的恢复年龄上限。不能由此认定所有预测偏差均由海浪引起。

证据：[E02 · v0.4 D1 完整诊断](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)；[D1_paired_by_group.csv](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/experiments/D1_paired_by_group.csv)。

### 2.4 凝练科学问题

> 在间断观测导致运动预测误差累积、弱小目标单帧身份表征不足的条件下，如何利用多时刻观测的时空一致性与身份判别信息，实现失联目标的可靠身份重关联？

| 科学子问题 | 对应机制 |
|---|---|
| 微小目标的空间关联度量不稳定 | 尺度感知几何关联 |
| 单帧观测不足以确认旧身份 | 残余检测短轨迹构建 |
| 失联后的预测和外观证据不确定 | 同帧预测及多时刻联合验证 |
| 恢复时效与错误关联风险存在矛盾 | 自适应证据成熟度、双向竞争及拒绝式匹配 |

---

## 3. 模块 B 的总体设计

### 3.1 从单帧检测级关联到候选短轨迹级关联

设第 $t$ 帧的检测为 $d_t^j=(b_t^j,s_t^j,f_t^j)$，分别表示检测框、置信度和 RGB 外观特征。轨迹 $\mathcal T_i$ 包含历史身份及运动、外观状态。原生失联重关联抽象为：

$$
C_{ij}^{\mathrm{native}}=D(\mathcal T_i,d_t^j).
$$

B 从原生残余检测构建最近若干帧的候选观测序列：

$$
\mathcal C_j^t=\{o_{t_1}^j,o_{t_2}^j,\ldots,o_{t_H}^j\},\qquad t_1<\cdots<t_H=t,
$$

进而形成短轨迹级恢复代价：

$$
C_{ij}^B=D_{\mathrm{temporal}}(\mathcal T_i,\mathcal C_j^t).
$$

![单帧与多时刻关联](../figures/method_B/B05_association_granularity.svg)

**图 B-05　恢复决策的粒度变化（原理示意）。** 原生关联主要针对当前检测及旧轨状态，B 额外将残余检测连接为候选短轨迹，并利用各时刻的历史预测和身份记忆进行联合验证。短轨迹有助于区分偶然检测与持续响应，但持续响应也可能是背景，因此时序存在本身不等于身份确认。

### 3.2 模块总体结构

![B 模块总体结构](../figures/method_B/B06_architecture.svg)

**图 B-06　B 模块总体结构（原理示意）。** 先保留原生已接受的关联结果，再由候选短轨迹和合法 Lost 轨迹形成两路证据，经联合代价、证据成熟度、双向竞争及一对一匹配后恢复原身份；不可靠候选暂缓或拒绝。

总体可分为五个实现单元：候选短轨迹构建、历史证据构建、多时刻联合验证、自适应时序确认、身份竞争与拒绝式匹配。成功匹配后利用当前检测重激活旧轨，未通过时允许有限预留或正常新生（具体见 §8.4）。

论文中建议把上述单元组织成三项相互递进的技术组成：B1 尺度感知短轨迹构建 → B2 多时刻联合身份度量 → B3 自适应确认与竞争约束恢复。历史预测缓存与状态交接属于支撑实现，不必各自包装成独立创新。

## 4. 尺度感知几何关联机制（B1 的基础）

几何代价同时用于残余检测之间的候选连接，以及候选历史观测与旧轨同帧预测的身份验证。

### 4.1 原始 IoU 对微小目标的尺度敏感性

对边长为 $l$ 的两个等尺寸正方形框，设水平偏移 $d$ 且 $0\le d<l$，则：

$$
S_{\mathrm{inter}}=l(l-d),\qquad S_{\mathrm{union}}=l(l+d),
$$

$$
\boxed{\operatorname{IoU}(l,d)=\frac{l-d}{l+d}}.
$$

当 $d\ge l$ 时，IoU 为 0。若要求 $\operatorname{IoU}\ge\tau$，其中 $0<\tau\le1$，则：

$$
\boxed{d\le l\frac{1-\tau}{1+\tau}}.
$$

当 $\tau=0.5$ 时，有 $d\le l/3$。同样的绝对位置偏移，对微小目标的影响明显更大。

| 目标大小 | 水平偏移 3 px 时 IoU | IoU≥0.5 |
|---|---:|---|
| 8×8 px | 0.455 | 否 |
| 16×16 px | 0.684 | 是 |
| 32×32 px | 0.829 | 是 |

R6 的真实尺度分层中，179,772 个有效 GT 实例帧中有 86,974 个等效边长小于 8 px，149,208 个小于 16 px，后者约为 83.0%。该统计对应 VT-Tiny-MOT 公共数据，而非海试落水人员专属统计。

证据：[E11 · R6/F8 困难目标分层](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r6/report/REPORT.md)。

### 4.2 联合几何代价的三个组成部分

![联合几何代价](../figures/method_B/B07_geometry_terms.svg)

**图 B-07　尺度感知几何代价的三项组成（原理示意）。** 综合重叠度、中心位置与相对尺度差异，而不是完全舍弃 IoU。

令预测框与检测框分别为 $b_i,b_j$，中心为 $\mathbf c_i,\mathbf c_j$，宽高为 $(w_i,h_i),(w_j,h_j)$。

**IoU 重叠代价：**

$$D_I=1-\operatorname{IoU}(b_i,b_j).$$

**尺度归一化中心距离：**

$$
\ell_{ij}=\min(\sqrt{w_ih_i},\sqrt{w_jh_j}),\qquad r_0=\max(4,2\ell_{ij}),
$$

$$\boxed{D_C=\frac{\|\mathbf c_i-\mathbf c_j\|_2}{r_0}}.$$

采用两框较小等效尺度，避免较大候选框放宽归一化标准；4 px 下限避免极小框的分母过小。

**尺度变化代价：**

$$
\boxed{D_S=\frac{|\log(w_i/w_j)|+|\log(h_i/h_j)|}{2\log 2.5}}.
$$

对数比值对于相同倍数的尺度放大和缩小对称。实际实现要求正面积框，并对宽、高分别检查：

$$
\max\left(\frac{w_i}{w_j},\frac{w_j}{w_i},\frac{h_i}{h_j},\frac{h_j}{h_i}\right)\le2.5.
$$

若尺度门失败，则几何配对代价为 $+\infty$（不可行）。输入非有限或格式不合法时实现会报错，而不是把非法观测当作正常匹配。

最终：

$$\boxed{D_g=\lambda_I D_I+\lambda_C D_C+\lambda_S D_S}.$$

### 4.3 基于目标尺度的权重分配

定义 $\eta_{ij}=\min(1,\ell_{ij}/16)$。实际 `geometry.py` 的权重为：

$$
\lambda_S=0.10,\quad \lambda_I=(0.20+0.40\eta_{ij})(1-\lambda_S),\quad \lambda_C=1-\lambda_S-\lambda_I.
$$

展开为：

$$
\boxed{\begin{aligned}
\lambda_I&=0.18+0.36\eta_{ij},\\
\lambda_C&=0.72-0.36\eta_{ij},\\
\lambda_S&=0.10.
\end{aligned}}
$$

![IoU 尺度敏感性与自适应权重](../figures/method_B/B08_scale_iou_weights.svg)

**图 B-08　不同尺度的 IoU 敏感性与几何权重函数（数学示例及实际规则）。** 上半部分展示等尺寸框水平偏移 3 px 的数学结果；下半部分为实际几何权重函数的六个尺度取值。图中两框为示意，非实测目标框。

| 较小等效尺度 / px | IoU 权重 | 中心距离权重 | 尺度权重 |
|---:|---:|---:|---:|
| 2 | 22.5% | 67.5% | 10.0% |
| 4 | 27.0% | 63.0% | 10.0% |
| 8 | 36.0% | 54.0% | 10.0% |
| 12 | 45.0% | 45.0% | 10.0% |
| 16 或更大 | 54.0% | 36.0% | 10.0% |

对微小目标，降低 IoU 权重、增加中心一致性贡献；目标较大时逐步提高 IoU 权重。这是依据几何尺度的确定性调节规则，不是由网络学习的权重，也不是概率校准结果。该设计的独立贡献不能仅凭整个 B 的消融结果证实。

### 4.4 考虑预测不确定性的有界搜索门控

对 Lost 轨迹，失联后运动预测不确定性可能增大。若始终只在固定范围内搜索，部分真实候选可能无法进入身份验证。

实际集成在原生 KF/GMC 之后获取量测空间投影协方差，概念表达为：

$$S_t=HP_{t|t-1}H^\top+R_t.$$

取其前两维对应的中心位置协方差子矩阵：

$$
\Sigma_c=\begin{bmatrix}\sigma_x^2&\sigma_{xy}\\\sigma_{xy}&\sigma_y^2\end{bmatrix}.
$$

令 $\lambda_{\max}(\Sigma_c)$ 为最大特征值。经过对称化和半正定校验后，用最大主轴标准差构造有界几何搜索半径：

$$\boxed{r_{\mathrm{gate}}=\min(48,\ r_0+2\sqrt{\max(0,\lambda_{\max}(\Sigma_c))})}.$$

候选必须满足：

$$\|\mathbf c_i-\mathbf c_j\|_2\le r_{\mathrm{gate}}.$$

当中心协方差不可用时，扩展项为零；例如候选—残余检测连接时不传入 KF 协方差，门控半径为 $\min(48,r_0)$。

![有界协方差门控](../figures/method_B/B09_covariance_gate.svg)

**图 B-09　协方差驱动的有界搜索门（原理示意）。** 扩大搜索半径可能使此前被拒绝的候选进入验证，但并不保证该配对最终被接受。

**关键约束：协方差只改变几何可行性门控，不改变有限代价的计算。** 中心距离仍归一化到原始 $r_0$，而非扩展后的 $r_{\mathrm{gate}}$。否则当轨迹不确定性增加时，相同绝对偏移会产生更小代价，可能使远离预测的错误候选反而更容易被接受。48 px 上界限制了搜索范围；这里不是标准马氏距离门，也不宣称“2σ”具有二维 95% 概率覆盖含义。

### 4.5 数学计算实例：小目标偏移

两个 4×4 像素框的水平和竖直中心偏移均为 1 px。

$$\operatorname{IoU}=\frac{9}{23}\approx0.3913.$$

若以原生低分关联 IoU 0.5 作为参照，则该配对不能通过该门限。对于 B 的尺度感知度量：

$$\ell_{ij}=4,\quad r_0=8,\quad \lambda_I=0.27,\quad \lambda_C=0.63,\quad \lambda_S=0.10.$$

由于宽高相同，$D_S=0$，中心距离为 $\sqrt2$，满足基础搜索门。于是：

$$
\begin{aligned}
D_g&=0.27(1-9/23)+0.63\frac{\sqrt2}{8}\\
&\approx0.2757.
\end{aligned}
$$

这说明即使小框 IoU 较低，B 的联合几何代价仍能体现二者中心和尺度上的一致性，使其有机会参与后续身份验证。需要注意，几何代价较低不等于身份已经确认；原生低分门仅用于解释尺度敏感性，不表示原生 Lost 恢复使用这一低分门。

**源码定位**：[M-B · geometry.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/geometry.py)，`GeometryConfig`、`geometry_cost()`、`warp_box()`。

---

## 5. 基于残余检测的候选短轨迹构建（B1）

### 5.1 为什么构建候选短轨迹？

尺度感知几何缓解小目标位置关联困难，但仅凭单帧残余观测仍容易发生偶然错误关联。B 需要将尚未被原生跟踪器接受的真实检测在时间上连接起来，形成可以反复验证的候选短轨迹。

### 5.2 残余检测集合与候选状态

定义原生已消费检测的集合：

$$\mathcal U_t=\mathcal U_t^{high}\cup\mathcal U_t^{low}\cup\mathcal U_t^{unc}.$$

设经过原生分数拆分的高低分检测集合为 $\mathcal D_t^{H,L}$，则 B 的候选输入为：

$$\boxed{\mathcal R_t=\mathcal D_t^{H,L}\setminus\mathcal U_t}.$$

实际 `adapter_v2.py` 中即 `unmatched_low + birth_high`。B 不抢占已接受的原生检测，也不直接处理低于原生 0.10 阈值的弱框。

每次真实候选观测记为：

$$o_k=(t_k,\mathrm{det\_index}_k,b_k,s_k,f_k,q_k),$$

其中 $q_k$ 为特征质量，可能包含在 `Feature` 数据结构中。`det_index` 保证观测对应冻结缓存中的同一检测行。候选工作状态可概括为：

$$\mathcal C_j=\{o_1,\ldots,o_H;\hat b_j,\mathbf v_j\},$$

其中 $\hat b_j$ 是当前工作预测框，$\mathbf v_j$ 是二维速度。实现另外维护内部编号、最近观测框、起始帧、状态帧、锚点框及累计证据值。

![残余检测的候选短轨迹](../figures/method_B/B10_candidate_tracklet.svg)

**图 B-10　私有候选短轨迹构建（原理示意）。** 候选在最近 5 帧中存在 4 次真实观测及 1 次缺测。缺测时可进行工作预测，但不会将预测框记为真实观测。候选内部编号不是正式 `track_id`，不能直接输出新身份。

### 5.3 相机运动补偿与候选速度传播

定义当前帧 GMC 的仿射变换：

$$\mathcal A_t(\mathbf p)=A_t\mathbf p+\mathbf b_t.$$

`warp_box` 对框四个角点做仿射变换，再取轴对齐包围框。当前候选速度变换为：

$$\mathbf v_t^-=A_t\mathbf v_{t-1}.$$

候选工作框进行一次坐标传播和一步速度外推（xyxy 表示）：

$$
\hat b_t^-=\operatorname{WarpBox}(\hat b_{t-1},\mathcal A_t)+[v_x^-,v_y^-,v_x^-,v_y^-]^\top.
$$

最近一次真实观测锚点框也随每帧 GMC 变换，但不额外加入速度外推。匹配当前观测时，根据已运输至当前坐标系的锚点估计速度：

$$
\tilde{\mathbf v}_t=\frac{\mathbf c(b_t^{obs})-\mathbf c(b_t^{anchor})}{t-t_{\mathrm{last}}}.
$$

速度用 EMA 更新：

$$\boxed{\mathbf v_t=\alpha\mathbf v_t^-+(1-\alpha)\tilde{\mathbf v}_t},\qquad \alpha=0.5.$$

成功匹配后，工作框与锚点重置为当前真实观测。该过程仅在图像坐标中近似分离相机变化和候选运动，不估计世界坐标下目标的物理漂移。

**重要实现细节**：工作预测框、锚点与速度随 GMC 变换，历史 `Observation.box` 不被改写，保持各自原始帧的图像坐标；这是后续同帧证据验证的前提。候选池每一帧（包括没有残余观测的空帧）均更新一次。

### 5.4 候选连接与生命周期

候选工作预测与当前残余检测之间采用同一尺度感知代价（不使用 KF 协方差扩展）：

$$C_{jk}^{link}=D_g(\hat b_j^-,b_k^{obs}).$$

通过带拒绝的线性分配完成一对一连接；候选连接成本严格小于 0.85，双向竞争间隔至少为 0.08。注意该候选连接边界与恢复阶段的 0.10 严格竞争边界略有不同。

具体维护逻辑：

1. 对现有候选进行 GMC 与速度传播；删除超龄、超缺测间隔或与已占用正式轨迹高度重叠的候选。
2. 对剩余观测按分数降序、检测索引稳定排序，抑制与已占用轨迹或已保留观测 IoU≥0.70 的重复观测。正式轨迹的当前输出框及已消费检测原框均参与占用保护。
3. 建立候选—残余检测代价矩阵，执行带拒绝的一对一关联；追加真实观测并更新候选速度。
4. 未匹配候选累计缺测；超过预算后删除。未匹配观测若仍存在可能的竞争链接（代码 seed 判据允许成本等于 0.85），推迟候选新建；否则才创建新的私有候选。
5. 当容量超过上限，依据累计证据值、最近观测帧、稳定 ID 顺序保留候选。

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `window` | 5 | 候选观测统计窗口 |
| `link_max_cost` | 0.85 | 候选连接成本上限，实际匹配严格小于 |
| `ambiguity_margin` | 0.08 | 候选连接竞争间隔 |
| `max_misses` | 2 | 最大连续未匹配帧数 |
| `max_age` | 20 | 自候选起始帧计的寿命上限，达到上限删除 |
| `duplicate_iou` | 0.70 | 重复观测及占用抑制 |
| `max_candidates` | 256 | 候选容量上限 |
| `velocity_alpha` | 0.50 | 候选速度平滑系数 |

候选还维护历史 A 研究使用的累计 evidence：以当前观测分数与几何一致性构成奖励，随时间衰减，缺测扣减，证据最低为零。默认参数 `decay=.8`、`score_weight=.5`、`miss_penalty=.4`、`evidence_threshold=1.2`。**最终 B 不要求 evidence≥1.2，也不调用 A 的起轨成熟度作为恢复必要条件。** 该证据值仍用于候选维护、容量排序和日志；最终恢复由独立的 `RecoveryMatcher` 判定。`birth.enabled=false` 时 B 的候选池仍正常运行。

**源码定位**：[M-B · candidates.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/candidates.py)，`BirthConfig`、`Candidate`、`CandidatePool.update()`；[assignment.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/assignment.py)。

---

## 6. 基于同帧预测的多时刻身份联合验证（B2）

前述机制解决的是如何构建可用短轨迹，本节解决的是如何判断该候选属于哪条历史 Lost 轨迹。

### 6.1 真实历史预测的构建与时间合法性

每帧，在原生 `STrack.multi_predict` 和 `multi_gmc` 完成之后、正式关联之前，保存该时刻的预测：

$$\mathcal P_i(t_k)=\{\hat b_i(t_k),\Sigma_{i,c}(t_k)\}.$$

保留最近窗口的真实预测字典，其键为实际帧号。最终配置窗口为 5 帧，当前帧 $t$ 的历史范围为：

$$\mathcal W_t=\{t-4,t-3,t-2,t-1,t\}.$$

`LostTrackView` 包含旧轨 `track_id`、最后一次真实观测帧 `last_seen`、历史预测字典及恢复记忆。候选与旧轨比较时，必须使用候选观测发生时的同帧预测；缺失该预测即拒绝 `missing_same_frame_prediction`。不能用当前预测向过去倒推或把不同帧坐标直接比较。

![同帧历史预测](../figures/method_B/B11_same_frame_verification.svg)

**图 B-11　同帧预测与真实候选观测的对应关系（原理示意）。** 每个几何成本在观测所在帧计算，然后联合多时刻证据，确保在线因果性。

此外，候选必须在当前帧存在真实观测，且最近恢复窗口内的所有观测均晚于旧轨最后真实观测帧，避免将与旧身份曾同时存在的窗口内候选观测作为恢复依据。判断范围是最近窗口，不是无条件扫描候选完整生命周期。

### 6.2 多时刻几何一致性

设候选 $j$ 最近窗口内有 $H$ 次真实观测。对旧轨 $i$ 的每次观测定义：

$$g_{ij}^{(k)}=D_g(\hat b_i(t_k),b_j(t_k);\Sigma_{i,c}(t_k)).$$

只要有一个时刻缺失预测或几何硬门控失败，该恢复配对即整体拒绝。所有时刻合法时，计算：

$$\boxed{\bar g_{ij}=\frac1H\sum_{k=1}^{H}g_{ij}^{(k)}}.$$

平均代价反映候选观测与旧轨预测历史的整体兼容程度。它不是把候选观测与历史轨迹的真实检测逐帧直接匹配，也不意味着 B 消除了失联后的运动预测误差；若预测严重偏离、无法通过所有硬门，仍无法恢复。

### 6.3 RGB 外观身份记忆

B 的恢复记忆与原生 `smooth_feat` 的用途有区别。最终 B 使用独立 `MemoryBank` 中的 RGB 身份原型（不是整个历史特征集合的最近邻，也不是 C2 的近期确认记忆）。通过原生关联、正常起轨或 B 恢复被接受且质量合格的真实观测，才允许写入该恢复记忆。

令 $\mathbf m_i$ 为历史归一化原型、$\mathbf f_t$ 为有效观测特征。首次可用特征直接初始化归一化原型；后续采用 EMA：

$$
\tilde{\mathbf m}_i=\beta\mathbf m_i+(1-\beta)\frac{\mathbf f_t}{\|\mathbf f_t\|_2},\qquad
\boxed{\mathbf m_i\leftarrow\frac{\tilde{\mathbf m}_i}{\|\tilde{\mathbf m}_i\|_2}},\qquad \beta=0.9.
$$

记忆质量也以相同 EMA 更新。缺失、零向量或低质量样本不写入；若 EMA 合成向量退化为近零，则保留旧记忆。实际恢复判定先读取已有记忆，完成匹配后再更新，避免候选未经确认就污染自己的身份参照。

对于可用 RGB 特征，外观距离为：

$$a_{ij}^{(k)}=1-\frac{\mathbf m_i^\top\mathbf f_j^{(k)}}{\|\mathbf m_i\|_2\|\mathbf f_j^{(k)}\|_2}.$$

实现将余弦距离裁剪到 $[0,2]$，RGB 距离缩放默认为 1。令 $\mathcal K_a$ 为通过外观可用性门控的观测索引集合，则：

$$\boxed{\bar a_{ij}=\frac{1}{|\mathcal K_a|}\sum_{k\in\mathcal K_a}a_{ij}^{(k)}}\quad (|\mathcal K_a|>0).$$

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `min_observation_quality` | 0.15 | 观测质量和记忆质量的较小值须达到此门槛，且均有效非零 |
| `min_update_quality` | 0.35 | 已接受的观测写入记忆需满足的质量门槛 |
| `ema` | 0.90 | 历史原型及质量的 EMA 系数 |
| `rgb_distance_scale` | 1.0 | RGB 余弦距离缩放 |
| `appearance.enabled` | false | 不启用额外 C 型多模态外观匹配；B 仍使用 RGB 恢复记忆 |

`appearance_distance()` 在单 RGB 模态下进行质量可用性检查；可用时质量权重归一化后退化为 RGB 余弦距离，而不是动态多模态融合。`appearance.max_distance=.6` 是通用外观细节的标记门，不是 B 最终使用的恢复外观冲突阈值（后者为 .65）。具体质量值取自实际输入特征包；若仅有有效 RGB 向量，adapter 可用质量 1.0 的默认包。不能未经输入协议核对便声称本轮 B 的特征均使用真实图块质量估计。

缺失或不可用外观用 `None` 表示，不设为零距离。有效但矛盾的外观不能当作缺失证据。最终 B 不直接使用 IR 特征，不等于已经训练了双模态 ReID；RGB-T 信息由固定检测前端提供。

### 6.4 失联年龄与时间代价

令 $t_i^{last}$ 为最后一次真实观测帧，当前恢复年龄：

$$\Delta t_i=t-t_i^{last}.$$

最终 B 要求：

$$2\le\Delta t_i\le30.$$

同时满足原生 `max_time_lost` 保留期，且轨迹当前状态为 Lost，不能恢复 Removed 轨迹。`track_buffer=60` 在 15 FPS 配置下按固定版本缩放：

$$\mathrm{max\_time\_lost}=\left\lfloor\frac{15}{30}\times60\right\rfloor=30\ \text{帧}.$$

最大年龄约为 2 秒。age=2 表示上一次真实观测与当前帧相隔两个帧号，中间存在一帧间隔，不是连续缺测两帧。

引入线性时间代价：

$$\boxed{D_T=\frac{\Delta t_i}{T_{\max}}},\qquad T_{\max}=30.$$

时间项对较久未见的身份施加额外成本，不能把它解释为从数据中估计的身份消失概率。

### 6.5 多时刻联合恢复代价

对于同时具有有效几何和外观证据的配对，令 $\delta_a=1$；没有任何有效外观时，令 $\delta_a=0$。定义：

$$
\boxed{C_{ij}^{B}=\frac{\lambda_g\bar g_{ij}+\delta_a\lambda_a\bar a_{ij}+\lambda_tD_T}{\lambda_g+\delta_a\lambda_a+\lambda_t}}
$$

其中 $\lambda_g=0.65,\ \lambda_a=0.25,\ \lambda_t=0.10$。外观缺失时整个外观项与对应权重均被省略（数学式中可按分段计算避免对未定义均值求乘积）：

$$
C_{ij}^{B}=\begin{cases}
0.65\bar g_{ij}+0.25\bar a_{ij}+0.10D_T,&|\mathcal K_a|>0,\\
(0.65\bar g_{ij}+0.10D_T)/0.75,&|\mathcal K_a|=0.
\end{cases}
$$

默认 `require_appearance=false`，因此常规三观测恢复允许缺失外观。但是，若有效平均外观距离或当前帧的有效外观距离超过 0.65，直接判定为外观冲突：

$$\bar a_{ij}>0.65\quad\lor\quad a_{ij}^{current}>0.65.$$

仅对存在相应有效外观的情况进行该项检查。尤其是当前有效的矛盾外观不能被前几帧较小的平均值或几何代价掩盖。

合法恢复配对还要求：

$$C_{ij}^B<0.65.$$

这一代价是确定性的联合关联成本，不是经过概率校准的后验概率或学习得到的身份置信度。

**源码定位**：[recovery.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/recovery.py) 的 `RecoveryMatcher._history()`、`_pair()`；[appearance.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/appearance.py) 的 `MemoryBank.update()` 与 `appearance_distance()`；[native_adapter.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/native_adapter.py) 的 `_write_memory()`、`_trusted_rgb()`；[adapter_v2.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/adapter_v2.py) 的同帧预测存储与恢复调用。

---

## 7. 自适应时序证据确认（B3 的第一部分）

### 7.1 固定观测次数的局限

历史 B_ref 要求最近 5 个视频帧内至少出现 3 次合法真实候选观测。该规则有助于抑制偶然响应，但如果连续两次观测已经充分兼容旧身份，仍必须等待第三次，会造成额外恢复延迟。

最终 B_early_moderate 采用根据证据质量选择恢复时机的规则。它不是将 `min_hits` 直接从 3 改为 2，而是保留常规路径、增加严格两观测提前恢复路径。

### 7.2 两种证据成熟度规则

对于最近窗口内的 $H$ 次真实观测，常规确认要求 $H\ge3$，不强制三次相邻，但要求最后一次为当前帧真实观测，并通过全部基础配对条件。

若 $H=2$，可在满足以下条件时提前恢复：两次观测属于相邻视频帧，均存在有效 RGB 外观，最差几何和最差外观距离均通过严格门限。

$$
\boxed{\mathcal E_{early}=\mathbb I\left[\begin{array}{l}
H=2,\quad t_1=t-1,\quad t_2=t,\\
|\mathcal K_a|=2,\\
\max(g_1,g_2)\le0.42,\\
\max(a_1,a_2)\le0.55
\end{array}\right]}.
$$

结合常规路径：

$$\boxed{\mathcal E_{ready}=\mathbb I(H\ge3)\lor\mathcal E_{early}}.$$

早恢复规则是逐观测最差值约束，而非仅检查平均值。两种路径还需通过年龄、几何合法性、外观冲突、总成本以及双向身份竞争和一对一分配。若提前恢复不满足，仍可后续累积三次观测走常规路径（候选也可能因竞争或生命周期限制被删除）。

![提前恢复的时序对比](../figures/method_B/B12_early_recovery_timeline.svg)

**图 B-12　固定三观测与自适应两观测恢复的区别（数学教学示例）。** 最后真实观测位于 100 帧，101 帧缺测，102–104 帧出现低分真实框；假设其余门控及竞争均通过，B_ref 在 104 帧恢复，最终 B 可在 103 帧恢复。此前缺失帧不回填。

| 历史配置 | 两次观测最差几何 | 两次观测最差外观 | 定位 |
|---|---:|---:|---|
| B_ref | 不启用 | 不启用 | 固定三观测恢复 |
| `early_strong` | ≤0.30 | ≤0.48 | 更保守的提前恢复对照 |
| **`early_moderate`** | **≤0.42** | **≤0.55** | 最终选用 |

这一机制的技术特点是根据几何和外观证据的充分程度自适应决定最低观测次数，在恢复时效性和身份可靠性之间进行有条件的权衡。“自适应”指确定性规则选择，不是可学习门控网络。

**源码定位**：[recovery.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/recovery.py) 的 `EARLY_EVIDENCE_LIMITS`、`_pair()` 与 `match()`；[B_early_moderate.json](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/configs/botsort_plus/B_early_moderate.json)。

## 8. 双向身份竞争、拒绝式匹配与有限预留（B3 的第二部分）

### 8.1 为什么仅选择最小代价不够？

如果某候选与旧轨 ID 7 的成本为 0.24，与旧轨 ID 8 的成本为 0.29，虽然 ID 7 更优，但两者差值只有 0.05，存在明显的身份歧义。反方向，一条旧轨也可能同时接近多个候选。恢复应当不仅成本较低，还具有足够的双向唯一性。

### 8.2 双向竞争间隔

构建 Lost 轨迹（$N$ 条）与候选（$M$ 条）之间的原始可行代价矩阵：

$$\mathbf C^B\in\mathbb R^{N\times M},$$

不通过基础时间、几何、外观与总成本约束的边记为 $+\infty$。成熟度筛选后的可分配矩阵只保留达到常规或提前确认资格的边，但竞争仍使用成熟度筛选之前的原始可行代价。

定义行、列两个方向的竞争间隔（无其他可行竞争者时视作 $+\infty$）：

$$
\Delta_{row}(i,j)=\min_{k\ne j}C_{ik}^B-C_{ij}^B,
$$

$$
\Delta_{col}(i,j)=\min_{\ell\ne i}C_{\ell j}^B-C_{ij}^B.
$$

实际 B 严格要求：

$$\boxed{\Delta_{row}(i,j)>\mu\quad\land\quad\Delta_{col}(i,j)>\mu},\qquad\mu=0.10.$$

等于门限也会拒绝，代码逻辑为只要有竞争者成本 `<= value + margin` 即将边标记为 `ambiguous`。

![双向身份竞争矩阵](../figures/method_B/B13_competition_matrix.svg)

**图 B-13　双向竞争间隔（数学示例）。** 对 ID 7—C1，行竞争间隔 0.50−0.24=0.26，通过；列竞争间隔 0.29−0.24=0.05，不通过，因此不立即恢复。该矩阵假设相关边均已满足基础合法性。

重要的是，尚未积累足够观测次数的候选仍可能是合理竞争者。`raw_costs` 在成熟度筛选前建立，避免先删除未成熟者或已被标记歧义的其他边，从而制造虚假唯一性。

### 8.3 带拒绝选项的一对一匹配

在通过证据成熟度及竞争筛选的边上进行一对一分配。为每条旧轨设置一个专属虚拟拒绝列，其成本为 $\tau_{reject}=0.65$。不可行边设置为大于合法匹配或拒绝成本的禁止代价。

令 $x_{ij}\in\{0,1\}$ 表示接受配对，$u_i\in\{0,1\}$ 表示拒绝该旧轨本轮恢复。则实际实现可抽象为：

$$
\boxed{\min_{x,u}\left(\sum_{i,j}C_{ij}^Bx_{ij}+\tau_{reject}\sum_i u_i\right)}
$$

约束为：

$$\sum_jx_{ij}+u_i=1,\quad \sum_ix_{ij}\le1,\quad x_{ij}=0\ \text{若该边不可行}.$$

这与 `assignment.py` 中扩展矩阵及 `linear_sum_assignment` 的实现相对应：允许轨迹不匹配，允许候选保持未匹配，不强制为每个候选分配身份。该式避免仅写“最小化已匹配成本”导致全不匹配成为平凡最优解的问题。

### 8.4 有限预留与正常起轨的协调

在积累证据期间，一次剩余观测的置信度可能突然升高，达到原生新建轨迹门槛。如果原生立即创建新 ID，可能使旧身份丧失恢复机会。

因此，只要候选存在基础合法的旧轨恢复配对（包括未成熟候选），记录其第一次合理关联时刻 $t_{reserve}$；预留条件为：

$$t-t_{reserve}<T_{reserve},\qquad T_{reserve}=5.$$

预留从首次存在合理配对的帧开始，预算不会因空帧、候选暂缺或竞争者变化而反复刷新。只有候选离开池时才清理相应时钟。候选成熟后若接受恢复则取消预留；若预留预算耗尽，则不再由该预留阻挡正常起轨。

预留只延迟原生新建，不影响已经接受的正式关联，不会输出未确认候选。实际集成还将被候选池判定为 `candidate_observation_suppressed` 或 `candidate_seed_deferred` 的残余高分框从当帧新生中排除，以防已占用重复或竞争链接引发并行身份。该抑制与有限预留是两个不同的保护条件，不能宣称所有高分候选在预留满 5 帧后一定创建新轨。

**源码定位**：[recovery.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/recovery.py) 的 `match()`、`_first_reserved`、`forget()`；[assignment.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/assignment.py) 的 `assign_with_rejection()`；[adapter_v2.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/adapter_v2.py) 的正常起轨筛选。

---

## 9. 身份恢复与正式状态更新

满足全部条件后，B 用候选当前真实检测重新激活正式 Lost 旧轨：

```python
track.re_activate(detection, frame, new_id=False)
```

其中 `new_id=False` 保证历史 ID 不变。集成模块随后写入合格 RGB 恢复记忆，将旧轨加入 `refound` 列表，清理本轮 `lost` 中对应项，标记当前检测已消费，删除候选及预留记录，并记录 `recovered` 事件。

$$\mathcal T_i^{Lost}\xrightarrow[\text{保留原 ID}]{\text{当前真实检测的 KF 更新}}\mathcal T_i^{Tracked}.$$

![旧身份重激活](../figures/method_B/B14_reactivation.svg)

**图 B-14　旧身份重激活与正式状态更新（原理示意）。** 这不是在输出层把新轨 ID 重命名为旧 ID，而是用当前量测更新旧轨的真实状态，使后续跟踪继承该状态。

以原生 KF 的量测更新解释该过程：

$$
K_t=P_{t|t-1}H^\top(HP_{t|t-1}H^\top+R_t)^{-1},
$$

$$\hat{\mathbf x}_{t|t}=\hat{\mathbf x}_{t|t-1}+K_t(\mathbf z_t-H\hat{\mathbf x}_{t|t-1}).$$

B 复用这一更新机制，并未重新设计 KF；此前用于验证的候选观测不逐帧回放到旧轨滤波器中，也不回填历史 MOT 输出。未验证候选不会写入正式身份记忆。最终关闭 `output_prediction_frames`（0），所以没有无当前真实检测支持的预测框输出扩展。

**源码定位**：[adapter_v2.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/adapter_v2.py)，`update_v2()`、`_consume()`；[B_early_moderate.json](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/configs/botsort_plus/B_early_moderate.json)。

## 10. 完整算法流程、计算实例与真实案例

### 10.1 完整算法伪代码

以下为基于 `update_v2()`、`CandidatePool.update()`、`RecoveryMatcher.match()` 的逻辑整理，不是独立可执行的源码。省略已经关闭的 A、C2、预测外推及其他历史试验分支。

```python
for frame in video:
    # 1. 原生运动预测与相机运动补偿（组合版本可由 G 提供变换）
    predict_tracks()
    warp = compensate_camera_motion()
    cache_predictions_after_kf_gmc(frame)

    # 2. 原生关联优先
    native_high_association()           # Tracked + Lost
    native_low_association()            # 仍为 Tracked 的未匹配旧轨
    unconfirmed_association()

    # 3. 从未消费检测构建私有候选
    residual = unmatched_low + remaining_high
    candidates = candidate_pool.update(
        frame, residual, warp, occupied_boxes
    )
    suppressed_births = candidate_duplicate_or_competing_seed_events()
    lost_views = eligible_lost_views_with_same_frame_predictions()

    # 4. 多时刻身份验证及带拒绝的分配
    # 内部执行：年龄/当前观测/历史时间检查、逐帧几何门、
    # 外观冲突、综合成本、有限预留、成熟度、双向竞争、一对一
    recovery = recovery_matcher.match(
        frame, lost_views, candidates, appearance_cost
    )

    # 5. 使用当前真实检测恢复原 ID
    for match in recovery.matches:
        track = get_lost_track(match.track_id)
        detection = get_detection(match.det_index, trusted_only=True)
        track.re_activate(detection, frame, new_id=False)
        update_trusted_memory(track, detection)
        register_refound_and_consume_detection(track, match.det_index)
        consume_candidate(match.candidate_id)
        log_recovered(match)

    # 6. 正常高分新建；B 无权撤回已接受的关联
    native_birth(exclude_consumed=True,
                 exclude_reserved=True,
                 exclude_suppressed=True)
    # 完整 Final 的 W 在正式输出前的 hook 接续处理
    finalize_track_states_and_output()
```

严格按实际实现理解：B 缓存的预测来自原生/GMC 预测阶段；恢复匹配只针对当前存在的候选；恢复对未被接受的历史身份不做重写；若启用 Final 的 W，则其受约束的弱观测反馈在 B 和正常新生之后、正式输出之前完成。

### 10.2 教学计算实例：两次观测提前恢复

设 ID 7 在第 100 帧最后一次得到真实检测；第 101 帧没有可用观测，轨迹变为 Lost；第 102、103 帧产生残余低分框并连接成候选。假设两次均通过几何硬门，拥有合法同帧预测和有效外观特征。

| 观测 | 102 帧 | 103 帧 |
|---|---:|---:|
| 检测置信度 | 0.22 | 0.28 |
| 与 ID 7 的几何代价 | 0.30 | 0.35 |
| 与 ID 7 的外观代价 | 0.28 | 0.32 |

$$\Delta t=103-100=3,\qquad D_T=3/30=0.10.$$

$$\bar g=(0.30+0.35)/2=0.325,\qquad \bar a=(0.28+0.32)/2=0.30.$$

$$
\begin{aligned}
C^B&=0.65(0.325)+0.25(0.30)+0.10(0.10)\\
&=0.29625.
\end{aligned}
$$

| 验证条件 | 本例取值 | 结果 |
|---|---|---|
| age 范围 2–30 | 3 | 通过 |
| 最近两次观测相邻且最新为当前帧 | 102、103 | 通过 |
| 两次均有有效外观 | 有 | 通过 |
| 最差几何 ≤0.42 | 0.35 | 通过 |
| 最差外观 ≤0.55 | 0.32 | 通过 |
| 综合成本 <0.65 | 0.29625 | 通过 |
| 行列竞争及一对一分配 | 假设均通过 | 具备提前恢复资格 |

在上述假设下，最终 B 可在 103 帧恢复 ID 7；B_ref 仍需第三次真实观测。若在 104 帧有第三次合法残余观测且全部条件满足，B_ref 才可能恢复。图 B-12 展示这一时间关系。

### 10.3 教学计算实例：身份竞争拒绝

设当前候选 C1 对 ID 7 的代价 0.24、对 ID 8 的代价 0.29。即使两条恢复边都满足成本和观测次数条件，也有 $\Delta_{col}=0.05\le0.10$，故 ID 7—C1 配对不能被接受。若后续证据使竞争成本差距严格大于 0.10、其他条件均通过，则可在后续当前帧重新判断（见图 B-13）。

### 10.4 真实恢复实例：DJI_0028_3

D3 原始事件表中记录一次两观测恢复，真实恢复事件如下：

| 字段 | 真实归档值 |
|---|---|
| 序列 | `DJI_0028_3` |
| 恢复帧 | 181 |
| 历史轨迹 ID / GT ID | 48 / 10 |
| 候选内部 ID / 当前检测索引 | 88 / 7 |
| 上次观测帧 / 恢复年龄 | 179 / 2 |
| 观测次数 | 2 |
| 平均几何代价 | 0.34980748792610716 |
| 平均外观代价 | 0.41566690413248925 |
| 综合代价 | 0.33795825985175865 |
| 端点身份 | `same_gt` |
| 后续 10 帧完整可观察窗口 | 10/10 帧均保持原 ID |

![真实恢复事件时间线](../figures/method_B/B15_real_recovery.svg)

**图 B-15　DJI_0028_3 真实恢复事件（原始事件数据重绘，不是原图）。** 根据最终两观测相邻规则和 `hits=2`、恢复帧 181，可以确定两次候选观测的时间为 180、181 帧。旧轨最后真实观测位于 179 帧，181 帧恢复 ID 48。GT 身份端点一致，后续完整 10 帧保持原 ID。

代入真实事件均值：

$$
\begin{aligned}
C^B&=0.65(0.34980748792610716)\\
&\quad+0.25(0.41566690413248925)+0.10(2/30)\\
&\approx0.33795825985175865.
\end{aligned}
$$

与归档综合代价一致（浮点精度内）。该案例既说明提前恢复实际发生，也说明恢复后确有身份延续的真实样本。公开事件表未给出两次观测分别的几何/外观距离、逐帧最差值或原始影像，因此不能虚构这些数值、真实海面背景、遮挡原因及精确位置。后续若绘制原图案例，需要从本地真实数据与逐帧日志提取。

证据：[D3_recovery_events.csv](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/D3_recovery_events.csv)（筛选 `sequence=DJI_0028_3,frame=181,track_id=48`）；[D3_recovery_windows.csv](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/experiments/D3_recovery_windows.csv)（相同序列、恢复帧与 ID，`horizon=10`）。

---

## 11. 方法设计的实验证据（完整实验素材后续单独整理）

本节仅保留与 B 的设计动机、关键机制及验证边界直接相关的证据。不重复 R5–R8 的全量总体结果，不将不同实验批次或不同输入协议的指标混用。

### 11.1 B 的独立有效性（R5-A，E06）

| 指标 | N：原生 BoT-SORT | B：B_early_moderate | 增量（B−N） |
|---|---:|---:|---:|
| HOTA ↑ | 37.8608 | 38.8450 | +0.9841 |
| DetA ↑ | 25.1865 | 26.0618 | +0.8753 |
| AssA ↑ | 58.3658 | 59.4095 | +1.0436 |
| IDF1 ↑ | 42.4507 | 44.0596 | +1.6089 |
| MOTA ↑ | 25.7593 | 25.6942 | −0.0651 |
| FP ↓ | 13,397 | 15,943 | +2,546 |
| FN ↓ | 119,645 | 117,264 | −2,381 |
| IDSW ↓ | 422 | 374 | −48 |

B 减少漏检与身份切换，改善了 HOTA、DetA、AssA 和 IDF1，说明新增的短轨迹级身份恢复路径对固定跟踪系统有实质增益。但增加了 FP，使 MOTA 略降。由 MOTA 定义：

$$\operatorname{MOTA}=1-\frac{FN+FP+IDSW}{N_{GT}}.$$

相对于 N，错误总数变化为 $-2381+2546-48=117$，因此 MOTA 下降约 $117/179772\times100=0.0651$ 个百分点。该结果揭示了恢复覆盖率和误报之间的权衡，不应只汇报正向指标。

HOTA 为多个 IoU 阈值下检测、关联准确性联合评价的平均值，不可直接将已经跨阈值平均的 DetA、AssA 开方相乘来复算 HOTA。

### 11.2 与其他模块组合时的有效性（四条件单因素增量）

![R5-A B 条件增量](../figures/method_B/B16_factorial_effects.svg)

**图 B-16　四种条件下开启 B 的 HOTA、IDF1 增量（真实实验）。** 每一对只改变 B 开关，R 关闭。

| R5-A 对照 | ΔHOTA | ΔIDF1 | ΔMOTA | ΔFN | ΔFP | ΔIDSW |
|---|---:|---:|---:|---:|---:|---:|
| B − N | +0.9841 | +1.6089 | −0.0651 | −2,381 | +2,546 | −48 |
| BG_core − G | +0.9051 | +1.4393 | −0.1313 | −2,372 | +2,647 | −39 |
| BW − W | +0.9163 | +1.5059 | −0.1263 | −2,151 | +2,436 | −58 |
| BG_core_W − GW | +0.8283 | +1.3138 | −0.2158 | −2,148 | +2,586 | −50 |

四个条件下 HOTA 和 IDF1 均提高，FN 和 IDSW 均减少；同时四个条件下 FP 均增加、MOTA 均下降。在既定开发集和模块组合内，B 是 HOTA、IDF1 的主要收益来源，具有稳定的条件增量。这不能直接等价于统计显著性检验、独立数据泛化或所有序列均获益。

证据：[E06 · R5-A 全因子报告](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)、[factorial.csv](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/a-factorial/report/factorial.csv)、[B 条件增量 CSV](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/experiments/conditional_effects_B.csv)。

### 11.3 自适应提前恢复的专项消融（E14）

| 方法 | HOTA ↑ | IDF1 ↑ | FN ↓ | FP ↓ | IDSW ↓ |
|---|---:|---:|---:|---:|---:|
| B_ref | 38.7270 | 43.8617 | 117,482 | 15,753 | 381 |
| Early_strong | 38.8371 | 44.0428 | 117,323 | 15,910 | 375 |
| **Early_moderate** | **38.8450** | **44.0596** | **117,264** | 15,943 | **374** |

最终 B_early_moderate 相对 B_ref：HOTA +0.1180、IDF1 +0.1979 个百分点，FN −218、IDSW −7、FP +190。说明“高质量证据下少等待一次观测”在冻结协议中具有进一步增益，但仍伴随额外误报。Early_strong 和 Early_moderate 的差异较小，不能据此宣称 moderate 门限具有普遍最优性。

![恢复事件观测次数统计](../figures/method_B/B17_early_counts.svg)

**图 B-17　恢复事件的观测次数分布（真实实验）。** 原始数据按 `hits` 统计显式 B 恢复，而非正确恢复次数。

| 配置 | 2 次 | 3 次 | 4 次 | 5 次 | 合计 |
|---|---:|---:|---:|---:|---:|
| B_ref | 0 | 721 | 63 | 56 | 840 |
| Early_strong | 210 | 578 | 61 | 58 | 907 |
| Early_moderate | 301 | 512 | 60 | 62 | 935 |

最终版本有 301 次两观测提前恢复，同时保留 634 次三次及以上观测的恢复路径。这表明算法并非无条件将门限改为两观测。由于状态变化会影响后续候选、事件和匹配，不能认为存在固定 301 次原 B_ref 事件被一一提前，也不能将事件次数直接解释为正确恢复次数。

证据：[E14 · 历史 B 专项消融](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.3-c2-identity/03-b-recovery/README.md)、[historical_all_methods.csv](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/experiments/historical_all_methods.csv)、[historical_early_counts.json](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/experiments/historical_early_counts.json)。

### 11.4 必须保留的失败分析与 B/W 互补性（D3，E03）

历史 D3 基于 `B_early_moderate` 的 935 次显式恢复事件（不是 Final 恢复次数）。

![D3 恢复端点及后续保持](../figures/method_B/B18_endpoint_diagnostics.svg)

**图 B-18　D3 恢复端点判定与后续保持（真实实验）。** 未知身份的事件不能直接计为正确或错误。

| 端点身份类型 | 事件数 |
|---|---:|
| 同 GT | 302 |
| 异 GT | 26 |
| 未知 | 607 |
| 合计 | 935 |

在 328 次端点可判定事件中，302 次端点同 GT（92.1%）。该比例不等于全部 935 次恢复事件的准确率，因为可判定样本存在筛选条件。仅针对端点同 GT 且完整可观察的后续窗口：

| 恢复后窗口 | 完整可观察事件数 | 全程保持原 ID | 比例 |
|---|---:|---:|---:|
| 3 帧 | 295 | 154 | 52.2% |
| 5 帧 | 292 | 122 | 41.8% |
| 10 帧 | 287 | 77 | 26.8% |

10 帧窗口的 210 个首次中断中，188 个（89.5%）缺少符合几何与分数要求的可用检测；其中 95 个有检测行但没有框与该目标达到 IoU 0.5，4 个当帧没有检测行，89 个有足够重叠框但分数不在跟踪可用区间。另外 22 个首次中断当帧存在可用检测。

因此，B 的价值与边界同时明确：它能利用重新出现的残余观测恢复身份，却无法凭空补出完全不存在的检测，也不能保证恢复后所有帧继续可见。对有真实弱框却不在原生可用分数区间的情况，W 进一步研究受约束弱观测续接。这是三模块之间的实证联系；不能把 188 个中断都解释为 W 可以解决。

证据：[E03 · v0.4 D3](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)、[D3_complete_first_failure_candidates.csv](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/D3_complete_first_failure_candidates.csv)。

### 11.5 设计与证据的对应关系

| 技术设计 | 问题依据 | 已有验证 | 不能据此声称 |
|---|---|---|---|
| 尺度感知几何 | 小框 IoU 敏感性的数学推导，R6 尺度分布 | B 整体方案的消融 | 各几何分项、协方差扩展各自独立有效或门限最优 |
| 短轨迹、多时刻联合 | D1 失联预测退化、原生 Lost 低分路径局限 | R5-A B 整体消融、D3 端点与案例 | 所有错误来源于海浪，所有恢复均正确 |
| 自适应提前恢复 | 固定三次观测的潜在延迟 | E14 B_ref 与 strong/moderate 对照、真实两次事件计数 | 每个事件的准确恢复延迟都减少一帧 |
| 竞争与有限预留 | 多候选/旧轨歧义、过早起轨 | 源码约束与 B 整体效果 | 已独立量化每个门控和预留规则的单项贡献 |
| 真实量测重激活 | 轨迹断裂与旧身份需求 | D3 真实恢复事件及后续窗口 | 已完成海上长时遮挡、所有海况及 NX 部署验证 |

---

## 12. B 相较于原始 BoT-SORT 的主要改进总结

| 对比维度 | 原始 BoT-SORT | 最终 B |
|---|---|---|
| Lost 恢复信息来源 | 当前高分检测 | 额外利用未消费高低分观测 |
| 恢复决策对象 | 当前检测与旧轨历史状态 | 候选短轨迹与旧轨 |
| 几何关联度量 | 原生 IoU 等 | IoU、归一化中心距离、尺度差异 |
| 尺度适配 | 原生度量 | 根据较小等效尺度调节权重 |
| 预测不确定性 | 原生 KF 状态估计 | 协方差仅扩展有界搜索门 |
| 时间证据 | 当前帧与历史状态 | 多时刻真实观测与对应同帧预测 |
| 外观验证 | 原生 RGB ReID | 独立 RGB 恢复原型及冲突拒绝 |
| 恢复时机 | 当前匹配成立即可恢复 | 两次严格或至少三次常规观测确认 |
| 歧义处理 | 原生分配 | 额外双向竞争与拒绝式分配 |
| 轨迹管理 | Lost 缓冲期及正常新建 | 有限候选预留、重激活原 ID |
| 状态更新 | 原生 KF / GMC | 恢复沿用原生 KF，不回填历史 |

### 12.1 最终选择与历史试验边界

| 历史机制或配置 | 是否属于最终 B | 说明 |
|---|---|---|
| B_ref | 基础机制 | 三观测短轨验证，作为提前恢复消融基线 |
| B_early_moderate | **是** | 保留三观测并增加严格两观测确认 |
| A / A2 弱起轨 | 否 | 共享候选池，但最终 `birth.enabled=false`，B 不产生新 ID |
| C2 / B_confirmed_early | 否 | 近期确认记忆及外观可信度改进是历史对照，非最终组成 |
| B_early_motion2 | 否 | 无当前检测的短时预测输出，最终 `output_prediction_frames=0` |
| 独立 IR 外观或定位机制 | 否 | 最终 B 使用 RGB 记忆，不声称双模态 ReID |
| R 长间隔重连保护 | 不归为单独 B | 组合条件下的额外保护，不与纯 B 消融混用 |

## 13. 建议的论文方法组织方式

### 13.1 三个内部组成：证据构建 → 证据度量 → 身份决策

| 推荐论文组织 | 内容 | 解决的具体问题 |
|---|---|---|
| **B1 尺度感知的残余观测短轨迹构建** | 三项几何代价、尺度调权、协方差门、候选连接与传播（§4–5） | 微小框 IoU 不稳定，残余观测难以稳定连接 |
| **B2 基于多时刻证据的身份一致性度量** | 同帧 KF/GMC 预测、RGB 恢复记忆、时序联合代价（§6） | 失联预测误差、单帧信息不足、外观缺失或冲突 |
| **B3 自适应证据确认与竞争约束恢复** | 两/三观测确认、双向竞争、拒绝、预留、旧身份重激活（§7–9） | 恢复时效与错误身份关联风险的矛盾 |

B1–B3 是组织论文素材的临时小节简称，不是另外三个经过独立消融验证的算法开关，也不是新提出的三个创新点。整体 B 才是跟踪部分三项核心改进之一。

### 13.2 模块名称建议（暂定）

中文：**基于尺度感知与短轨迹时序证据的失联身份恢复模块**。

英文备选：**Scale-aware Temporal Identity Recovery (STIR)**。目前仅为命名建议，建议待 G、W 方法素材均复核后再统一决定算法名称、三个模块的中英文名称及缩写。

### 13.3 正式论文应优先保留的数学表达与插图

| 核心表达 | 说明 |
|---|---|
| $D_g=\lambda_ID_I+\lambda_CD_C+\lambda_SD_S$ 及尺度权重 | 小目标几何度量及尺度自适应 |
| $r_{gate}=\min(48,r_0+2\sqrt{\lambda_{max}})$ | 有界不确定性搜索门，不改变有限代价 |
| $C_{ij}^B$（分段归一化） | 多时刻几何、外观与时间联合验证 |
| $\mathcal E_{ready}$ | 常规三观测与严格两观测的条件选择 |
| $\Delta_{row},\Delta_{col}$ 与拒绝式分配 | 双向身份竞争与一对一恢复 |

推荐核心方法图为 B-06（总体结构）、B-07/B-08（尺度感知几何）、B-11（同帧验证）、B-12（提前恢复）及 B-13/B-14（竞争与状态交接）；B-04（D1）和 B-15（真实事件）适合问题定位及机制实例。其余可按正式论文篇幅选择。图表最终编号、字体、配色与整章统一。

### 13.4 凝练贡献表述参考（非论文定稿）

> 针对海上落水弱小目标间歇性可见、失联期间运动预测误差累积以及单帧身份判别信息不足所导致的轨迹断裂问题，提出一种基于尺度感知与短轨迹时序证据的失联身份恢复方法。首先，构建融合重叠度、中心距离及尺度差异的自适应几何关联度量，并利用残余检测观测形成候选短轨迹；其次，结合历史轨迹的同帧运动预测与可信外观记忆，建立多时刻联合身份一致性度量；最后，通过自适应证据成熟度判断、双向身份竞争约束及拒绝式一对一匹配，实现失联轨迹的可靠重关联与旧身份重激活，从而改善间断观测条件下目标跟踪的连续性与身份一致性。

该段中“可靠”是方法设计目标，应在结果章节用 HOTA、AssA、IDF1、FN、IDSW 与 FP 权衡具体解释，不意味着每次恢复正确。低分利用、IoU、ReID、EMA、线性分配、KF 重激活均有既有方法基础；本研究的贡献定位为面向当前问题的时序证据组织、尺度适配与受约束恢复机制的组合设计，不宣称这些基础思想各自为首创。

---

## 14. 冻结参数、源码与实验证据索引

### 14.1 最终 B 核心恢复参数

| 参数 | 值 | 含义 |
|---|---:|---|
| `recovery.enabled` | true | 开启 B |
| `min_hits` | 3 | 常规观测次数 |
| `window` | 5 | 最近恢复历史窗口 |
| `min_age / max_age` | 2 / 30 | 最后观测到当前帧的年龄范围 |
| `geometry_weight` | 0.65 | 几何权重 |
| `appearance_weight` | 0.25 | 有效外观权重 |
| `time_weight` | 0.10 | 时间代价权重 |
| `max_cost` | 0.65 | 代价严格小于此值才合理 |
| `appearance_max_cost` | 0.65 | 平均或当前外观超限拒绝 |
| `require_appearance` | false | 常规恢复允许缺失外观 |
| `ambiguity_margin` | 0.10 | 行列竞争间隔须严格大于 |
| `reservation_frames` | 5 | 预留预算 |
| `early_evidence` | moderate | 严格两次相邻观测路径 |
| `early` 最差几何/外观 | 0.42 / 0.55 | 两次均不能超限 |
| `output_prediction_frames` | 0 | 不输出无检测预测框 |
| `birth.enabled` | false | 不启用 A 弱新生 |
| `appearance.enabled` | false | 不开启 C 型多模态外观匹配，B 仍有 RGB 记忆 |

几何默认值：`pixel_floor=4.0`、`center_gate_scale=2.0`、`max_center_pixels=48.0`、`max_scale_ratio=2.5`、`uncertainty_sigma=2.0`、`tiny_size=16.0`、`size_weight=0.10`。候选池及外观默认值见 §5、§6。

### 14.2 源码索引（M-B）

以下链接使用原证据冻结提交或写作分支的已校验阅读副本。副本用于阅读，不作为独立可运行代码包。四个核心实现与配置的冻结 blob SHA 均在本轮 GitHub 读取时与 B 模块 `manifest.json` 对照一致，另核对了外观实现。

| 文件 | 阅读重点 | 冻结副本 blob SHA |
|---|---|---|
| [B/README.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/README.md) | 最终 B 定义、边界、实验索引 | — |
| [geometry.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/code/geometry.py) | `GeometryConfig`、`geometry_cost`、`warp_box` | `816e2854f0476654455aebe1fbc40dc2d6845871` |
| [candidates.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/code/candidates.py) | `CandidatePool.update`、私有观测及生命周期 | `cd024f8a38a205a6b91509dfb3882214fe244b7e` |
| [appearance.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/code/appearance.py) | `MemoryBank`、`appearance_distance` | `b53d4f184ba93667e1c54e111f03d16d797132ea` |
| [recovery.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/code/recovery.py) | `RecoveryConfig`、`_pair`、`match` | `5afea3d4d901f7a946ed1771db9407f7c80def74` |
| [B_early_moderate.json](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/code/B_early_moderate.json) | 最终配置开关，其余参数从 dataclass 默认取得 | `fcedb6a738acd9aabc9113271e8da5bde2565731` |
| [assignment.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/assignment.py) | `assign_with_rejection`，扩展矩阵和竞争 | — |
| [native_adapter.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/native_adapter.py) | 原生适配、特征包、记忆写入 | — |
| [adapter_v2.py](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/botsort_plus/adapter_v2.py) | 实际调度、预测缓存、残余检测、恢复及新建 | — |
| [B/manifest.json](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/manifest.json) | 阅读副本来源与 Git blob 校验 | — |
| [common/README.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/common/README.md) | 最终 G/B/W/R 组合、实际执行顺序及复现入口 | — |

### 14.3 实验与引言证据索引

所有 E 编号沿用引言素材，不表示本轮新增实验。原始路径及冻结提交可用于复核精确数值、统计口径及复现。

| 证据 | 原始入口 | 使用位置 |
|---|---|---|
| 引言 | [01_introduction.md](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/materials/01_introduction.md) | §1–2，三模块定位及科学问题 |
| E02 | [v0.4 D1 报告](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)；[D1 CSV](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/experiments/D1_paired_by_group.csv) | §2.3，图 B-04 |
| E03 | [v0.4 D3 报告](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/README.md)；[事件表](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.4-motion-blur/D3_recovery_events.csv)；[后续窗口](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/experiments/D3_recovery_windows.csv) | §10.4、§11.4，图 B-15、B-18 |
| E06 | [R5-A 全因子报告](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r5/a-factorial/report/REPORT.md)；[条件增量](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/experiments/conditional_effects_B.csv) | §11.1–11.2，图 B-16 |
| E11 | [R6 实验与困难分层](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/thesis-finalization/r6/report/REPORT.md) | §4.1 尺度分布 |
| E14 | [历史 B 恢复消融](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/fb3f6967d010633af95fd3bf6ac14b86bc30e0fb/results/vttiny/iterations/v0.3-c2-identity/03-b-recovery/README.md)；[原表](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/experiments/historical_all_methods.csv)；[观测次数](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/B/experiments/historical_early_counts.json) | §7、§11.3，图 B-17 |

### 14.4 图表素材清单

| 图号 | 文件名（`figures/method_B/`） | 性质 |
|---|---|---|
| B-01 | `B01_module_position.svg` | 三模块研究定位示意 |
| B-02 | `B02_failure_timeline.svg` | 失联断裂问题示意 |
| B-03 | `B03_native_coverage.svg` | 基线关联覆盖范围示意 |
| B-04 | `B04_d1_prediction_error.svg` | D1 真实分组数据 |
| B-05 | `B05_association_granularity.svg` | 恢复粒度机制示意 |
| B-06 | `B06_architecture.svg` | 总体机制结构 |
| B-07 | `B07_geometry_terms.svg` | 三项几何度量机制 |
| B-08 | `B08_scale_iou_weights.svg` | 数学示例、实际权重规则 |
| B-09 | `B09_covariance_gate.svg` | 协方差门控机制 |
| B-10 | `B10_candidate_tracklet.svg` | 候选短轨迹示意 |
| B-11 | `B11_same_frame_verification.svg` | 同帧证据验证示意 |
| B-12 | `B12_early_recovery_timeline.svg` | 提前恢复教学案例 |
| B-13 | `B13_competition_matrix.svg` | 双向竞争数学示例 |
| B-14 | `B14_reactivation.svg` | 旧轨重激活机制 |
| B-15 | `B15_real_recovery.svg` | D3 真实事件与后续窗口重绘 |
| B-16 | `B16_factorial_effects.svg` | R5-A 真实条件增量 |
| B-17 | `B17_early_counts.svg` | 历史 B 真实观测次数分布 |
| B-18 | `B18_endpoint_diagnostics.svg` | D3 真实身份端点及后续保持 |

### 14.5 相关文献入口（沿用引言素材）

正式论文写作时应重新核对作者、版本、出处和参考文献编号，以下仅保留已确认的研究背景入口，不声称进行了新的系统综述或首创性检索。

- [BoT-SORT: Robust Associations Multi-Pedestrian Tracking](https://arxiv.org/abs/2206.14651)：基线运动、外观及相机补偿关联框架。
- [ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864)：既有低分检测利用思想。
- [Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking](https://openaccess.thecvf.com/content/CVPR2023/html/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.html)：间断观测、运动预测误差及恢复研究背景。
- [SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water](https://openaccess.thecvf.com/content/WACV2022/html/Varga_SeaDronesSee_A_Maritime_Benchmark_for_Detecting_Humans_in_Open_Water_WACV_2022_paper.html)：海上无人机弱小目标任务背景。
- [HGT-Track / VT-Tiny-MOT](https://arxiv.org/abs/2412.10861)：无人机可见光—热红外小目标跟踪基准。

---

## 15. 本轮整理结论与复核说明

B 的研究价值在于改变了失联身份恢复的证据组织方式与决策粒度，而不是简单放宽 IoU、ReID 或检测置信度门限。其逻辑主线为：

**海浪遮挡、间歇可见、弱小目标外观不足** → **失联运动预测误差累积、单帧关联不足、身份断裂** → **不确定观测下的可靠时序身份重关联** → **尺度感知短轨迹构建、多时刻联合验证、自适应确认与竞争约束恢复** → **改善跟踪身份一致性与观测覆盖**。

现有实验支持最终 B 在 VT-Tiny-MOT 固定开发协议下、四种 G/W 条件组合中持续提高 HOTA 和 IDF1、减少 FN 和 IDSW；同时增加 FP，MOTA 略降。提前恢复专项消融进一步支持采用严格的两观测路径，而非无条件降低观测次数。真实事件说明成功恢复及其后续保持确实存在，但 D3 的未知端点、错误端点与后续再次中断也明确界定了方法能力。

本次整理基于前一轮对话的已核对素材，将交互示意改为静态 SVG，修正了小目标计算示例的四舍五入，补充了拒绝式目标函数、候选去重与有限预留的实现边界，以及固定窗口、投影协方差和外观缺失的精确口径；未引入新算法、新训练或新实验数据。B1/B2/B3 与 STIR 均为暂定的论文组织或命名建议。原始真实图卡尚需本地数据生成，当前图片不得冒充海试或实拍结果；各几何子项的独立增益仍不能由 B 整体消融推出。本文未重新运行跟踪实验，未修改 `paper_writing` 或其他分支。

复核后建议将 `materials/02_method_B.md` 和 `figures/method_B/` 放入现有仓库 `paper_writing/` 下对应目录，保持相对引用；在用户确认正式同步后再更新素材库阅读入口。G、W 方法素材可沿用本文件的逻辑层次与图文组织方式。
