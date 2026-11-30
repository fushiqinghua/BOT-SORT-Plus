# 硕士学位论文 · 已复核初稿

本目录用于归档经研究者复核通过的正式论文初稿，与上一级的研究素材、冻结源码、原始实验数据及图件目录分开维护。当前范围为第五章「面向海上落水弱小目标的鲁棒在线跟踪方法研究」。

## 归档进度

| 章节 | 标题 | 状态 | 正文 |
| --- | --- | --- | --- |
| 5.1 | 引言 | 研究者复核通过，已归档 | [5.1_introduction.md](05_tracking/5.1_introduction.md) |
| 5.2 | RAC-MOT算法总体框架 | 研究者复核通过，已归档 | [5.2_overall_framework.md](05_tracking/5.2_overall_framework.md) |
| 5.3 | 基于可靠性评估的自适应相机运动补偿与关联保护 | 待撰写与复核 | — |
| 5.4 | 基于可靠历史锚点的受约束弱观测续接方法 | 待撰写与复核 | — |
| 5.5 | 基于尺度感知与短轨迹时序证据的失联身份恢复方法 | 待撰写与复核 | — |
| 5.6 | 多机制协同约束与完整跟踪算法构建 | 待撰写与复核 | — |
| 5.7 | 实验结果与分析 | 待撰写与复核 | — |
| 5.8 | 本章小结 | 待撰写与复核 | — |

## 维护约定

- 正式正文按章节独立保存为 UTF-8 Markdown，优先保留经研究者确认的完整文字、公式和段落结构。未经再次复核，不实质修改已批准正文。
- 论文初稿正文不混入研究交接、开发记录、历史实验批次及写作过程说明。
- 数学公式采用 LaTeX 语法；图表预留正式编号，引用文献在全文合稿时统一编号。图件说明、参考文献核验和待补证据独立于正文。
- 后续小节采用逐节撰写、研究者复核、归档的流程。尚未通过复核的内容不标记为已复核。
- 原始研究素材与证据仍以 [materials](../materials/)、[modules](../modules/)、[experiments](../experiments/) 和 [figures](../figures/) 为准。原始实验证据锁定 fb3f6967d010633af95fd3bf6ac14b86bc30e0fb，R6-Extended 扩展复评证据锁定 071da512186ef42ac9db990c9c74b95c4e820c3e，历史执行代码源提交 6451312bf8c96d66291cf3a850d9f1770998331c。

## 5.1 引言 · 配套写作说明（非论文正文）

### 版本与图件

- 归档内容为研究者在本次会话中复核通过的 5.1 完整正文，仅将标题转换为 Markdown 标题层级，未改动正文措辞。
- 正文提交： [8f8074ad](https://github.com/fushiqinghua/BOT-SORT-Plus/commit/8f8074ad89647c800d69c8615974471fda1b903e)。
- 主要研究素材：[01_introduction.md](../materials/01_introduction.md)。
- 图5-1：海上落水弱小目标跟踪的关键科学问题与研究方法。
- 英文图名候选：Fig. 5-1 Key scientific problems and proposed methods for tracking tiny man-overboard targets.
- 已有图件素材：[intro_problem_mapping.svg](../figures/intro_problem_mapping.svg)。正文保留图题占位，尚未重新绘制或定稿，不将科学问题的组织顺序 G→W→B 等同于真实算法执行顺序。
- 按已复核的新章节结构，取消原计划 5.2.1～5.2.3；D1、D2、D3 诊断分别融入对应创新模块的问题分析及 5.7 实验验证，完整性能及取舍留在 5.7。

### 参考文献候选及引用位置

以下条目沿用上一轮引言写作说明，编号为正文中的临时占位编号，不是全文最终参考文献编号。本次仅归档，不重新核验出版元数据；正式合稿前应以出版方原始记录核对作者、卷期、页码及 DOI。

| 临时编号 | 参考文献候选 | 论述用途 |
| --- | --- | --- |
| 文献1 | ZHANG Y, SUN P, JIANG Y, et al. ByteTrack: Multi-Object Tracking by Associating Every Detection Box[C]//European Conference on Computer Vision. 2022. [DOI](https://doi.org/10.1007/978-3-031-20047-2_1) | 低置信度检测利用与分阶段关联 |
| 文献2 | AHARON N, ORFAIG R, BOBROVSKY B Z. BoT-SORT: Robust Associations Multi-Pedestrian Tracking[EB/OL]. arXiv:2206.14651, 2022. [原文](https://arxiv.org/abs/2206.14651) | 运动状态、外观与相机运动补偿框架 |
| 文献3 | CAO J, PANG J, WENG X, et al. Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2023: 9686–9696. [原文](https://openaccess.thecvf.com/content/CVPR2023/html/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.html) | 间断观测与运动预测误差 |
| 文献4 | VARGA L A, KIEFER B, MESSMER M, et al. SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water[C]//Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision. 2022: 2260–2270. [原文](https://openaccess.thecvf.com/content/WACV2022/html/Varga_SeaDronesSee_A_Maritime_Benchmark_for_Detecting_Humans_in_Open_Water_WACV_2022_paper.html) | 海上无人机感知场景 |
| 文献5 | XU Q, WANG L, SHENG W, et al. Heterogeneous Graph Transformer for Multiple Tiny Object Tracking in RGB-T Videos[J]. IEEE Transactions on Multimedia, 2024, 26: 9383–9397. [DOI](https://doi.org/10.1109/TMM.2024.3401548) | RGB-T 弱小目标跟踪及数据集依据 |

### 全章需持续遵守的研究边界

VT-Tiny-MOT 官方测试划分曾用于开发、调参和选模，按同域开发评测解释；不是落水人员专用数据集，水域可视化未确认落水人员类别。前端固定 RGB-T 检测，后端采用 RGB ReID，G/W/B 不直接使用独立红外特征。最终配置为 B+G+R+W0，R 是组合保护，不单列第四项创新。完整保留误报、MOTA 及低阈值强对照等性能取舍。服务器速度不等于 Jetson Orin NX 板卡实测。相关详细口径参见 [写作素材库说明](../README.md) 和 [实验分析](../materials/03_experiments_analysis.md)。

## 5.2 RAC-MOT算法总体框架 · 配套写作说明（非论文正文）

### 版本与章节定位

- 正文为研究者确认的结合自绘总体框架图润色后的最终初稿，保持正文措辞及四组公式不变。
- 正文提交：[5a4758c](https://github.com/fushiqinghua/BOT-SORT-Plus/commit/5a4758c13e626e519af06582f360d5ede805097d)。
- 5.2 不再设置三级标题，不重复 5.1 引言的科学问题、通用基础理论或前期错因统计。通用跟踪理论归入第二章；三个创新模块的具体失效机理与数学推导分别归入 5.3～5.5，协同保护 R 归入 5.6，定量证据归入 5.7。
- 主要实现依据：[公共集成说明](../modules/common/README.md)、[native_adapter.py](../modules/common/code/native_adapter.py)、[adapter_v2.py](../modules/common/code/adapter_v2.py)。

### 图件

- 图5-2：RAC-MOT算法总体框架。英文图名候选：Fig. 5-2 Overall architecture of the proposed RAC-MOT framework.
- 正文与研究者本次上传的自绘图 RAC-MOT总体框架图.jpg 对应。本次仅同步正文与配套说明，未上传或替换图像文件，图题仍为占位。
- 图件中外观特征编码须明确为 RGB ReID，不是 RGB-T 融合外观特征；跟踪状态与评价统一采用 RGB 坐标系，RGB/IR 双图跟踪框及 ID 为方法示意而非独立双模态实测输出。
- 双重几何保护仅在对应启用条件满足时生效。STIR 先于正常起轨，AC-WOC 后于正常起轨；长间隔重连保护 R 不单列第四个创新模块，具体留在 5.6。

### 公式与符号衔接

| 公式编号 | 内容 |
| --- | --- |
| (5-1) | RGB-T 检测观测集合 |
| (5-2) | BoT-SORT 八维运动状态 |
| (5-3) | 正式轨迹的状态表示 |
| (5-4) | RAC-MOT 在线状态递推与输出 |

后续 5.3 从式（5-5）、图5-3 开始暂编，全文合稿时统一调整。主要符号沿用 5.2：t 为帧索引，i 为轨迹索引，j 为检测索引；检测框 b、置信度 s、运动状态 x、协方差 P、轨迹 ID、历史外观 f、生命周期 q、最近量测帧、检测集合、补偿后预测轨迹集合、已匹配轨迹集合、残余检测集合、失联轨迹集合、RGB 外观集合、内部状态 S 及输出 O 按正文定义。后续模块新增符号时注意区分尺度等效边长与置信度、量测矩阵与观测次数、量测噪声协方差与联合保护机制 R。

