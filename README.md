# Figure Design · 论文绘图经验与可复用规范

**分支：`figure_design` ｜ 当前绘图规范：[v1.2](figure_design/guidelines/CURRENT.md)**

本分支专门用于积累、版本化管理和跨任务复用论文绘图经验。它从 `paper_writing` 的 [262ab3a](https://github.com/fushiqinghua/BOT-SORT-Plus/commit/262ab3adf7eb4ef1599bada613de82b968c9a964) 派生，保留原算法与研究素材作为历史快照，不作为算法迭代、实验运行或正式论文撰写分支。

适用范围包括 RAC-MOT 的总体架构图、各创新模块结构图，以及目标检测、路径规划等其他研究任务的方法示意图。

> **第一原则：采用更接近 CVPR、ICCV、ECCV 及 IEEE Transactions 系列论文的学术方法图风格。**
>
> 学术风格优先，技术内容真实，保持必要的宏观抽象，以图形和信息关系代替文字堆砌。视觉参考不等于移植其他论文的具体算法，也不意味着遵循某个会议的强制绘图模板。

## 1. 从这里开始

| 入口 | 用途 |
|---|---|
| [当前绘图规范 CURRENT.md](figure_design/guidelines/CURRENT.md) | **新绘图任务首先阅读**；当前为 v1.2（中文优先） |
| [绘图经验库详细导航](figure_design/README.md) | 完整资料说明及管理规则 |
| [标准色板 palette.json](figure_design/palette.json) | 可供绘图脚本直接读取的统一颜色 |
| [通用绘图 Prompt](figure_design/templates/figure_prompt.md) | 可直接提供给 ChatGPT、Codex 或人工绘图者 |
| [定稿验收清单](figure_design/templates/review_checklist.md) | 交付前逐项检查 |
| [视觉参考索引](figure_design/references/README.md) | 参考来源、用途、文件指纹及使用边界 |
| [版本演进 CHANGELOG](figure_design/CHANGELOG.md) | 记录已经确认的绘图经验 |
| [资产清单 manifest.json](figure_design/manifest.json) | 绘图经验库的冻结文件及 Git blob 指纹 |

## 2. 目录结构

```text
figure_design/
├── README.md                    # 详细导航
├── CHANGELOG.md                 # 规范版本与复核状态
├── manifest.json                # 来源、资产及完整性记录
├── palette.json                 # 机器可读色板
├── guidelines/
│   ├── CURRENT.md               # 当前正式规范
│   ├── v1.0.md                  # 历史版本：基础绘图经验
│   ├── v1.1.md                  # 历史版本：强化CVPR/IEEE视觉目标
│   └── v1.2.md                  # 当前版本：中文硕士论文中文优先
├── references/
│   ├── README.md                # 参考图来源及归档状态
│   └── visual_grammar.svg       # 自主绘制的通用视觉语法
└── templates/
    ├── figure_prompt.md         # 通用任务指令
    └── review_checklist.md      # 定稿验收清单
```

## 3. 统一绘图原则

| 设计维度 | 当前要求 |
|---|---|
| 学术风格 | 紧凑、平面、开放式的论文方法图，避免研究报告和汇报PPT式卡片 |
| 空间组织 | 先明确真实信息流，再按分支、汇聚与输出分配空间；不机械等宽分栏 |
| 信息抽象 | 图中只保留主要操作、数据结构与必要变量；详细推导、阈值及示例留给正文 |
| 配色 | 白底、低饱和度平面色块、黑色细轮廓和箭头 |
| 图内语言 | 中文硕士论文默认简洁中文标签；仅保留必要算法缩写、专有名称、公式、符号和单位；不默认双语 |
| 字体 | 中文统一微软雅黑；英文缩写和数字采用 Times New Roman；数学变量采用衬线斜体及正确上下标 |
| 图形语法 | 按真实数据结构选择轨迹序列、特征块、变换网格、边界框或运算节点 |
| 画布 | 根据内容选择比例，不强制16:9；仅有独立表达需要时增加子图 |
| 技术真实性 | 不虚构算法、评分、矩阵、融合机制或实验结果；真实数据与示意明确区分 |
| 交付 | PPTX 原生可编辑元素、高清PNG预览；实际渲染检查后逐张人工复核 |

### 视觉语法参考

![自主绘制的通用视觉语法](figure_design/references/visual_grammar.svg)

上图只示意如何组织输入、并行计算、汇聚和输出，并不代表 RAC-MOT 或某个具体算法。

标准色板可由 [palette.json](figure_design/palette.json) 直接读取。颜色按信息功能使用，而非为每张图套用固定的单色大面板。

### 原始参考图归档边界

用户提供的第三方论文截图 `image(20261129-141056).png`（911×598）是本轮视觉规范的重要参考。原始论文出处与公开转载许可尚待确认；本仓库为公开仓库，且初始 GitHub 连接无法取得可提交的原始附件字节，因此**原始 PNG 尚未上传**。其原始文件及指纹已保留在本地补充包，仓库内已记录 [来源及指纹](figure_design/references/README.md)。确认授权并具备原始字节后再归档。不得将第三方参考图作为本研究成果图。

## 4. 如何在新 Session 中使用

不必在每次新对话重复说明全部绘图偏好，也不必切换当前算法研发分支。可以直接让 ChatGPT 或 Codex 读取本分支的规范文件及具体任务的最新真实方法素材。

复制以下任务指令，将方括号内容替换为实际任务：

```text
请通过 GitHub 读取 fushiqinghua/BOT-SORT-Plus 仓库的 figure_design 分支。
优先阅读：
- figure_design/guidelines/CURRENT.md
- figure_design/palette.json
- figure_design/templates/figure_prompt.md
- figure_design/templates/review_checklist.md
- figure_design/references/README.md

本次任务：[图号、模块名称和绘图目标]
真实方法素材：[最新论文素材分支中的具体文件或源码]
视觉参考：[已确认的参考图，可作为附件提供]

严格按当前规范组织正式论文级方法图，优先保证接近 CVPR/IEEE 的
学术风格、技术准确性、必要的宏观抽象和清晰的信息流。
本项目为中文硕士论文，默认使用中文标题、模块名称、操作、状态、图例和坐标轴；
保留必要的正式算法缩写、专有名称及数学符号，不重复中英文标签。
只绘制当前指定图，提供可编辑 PPTX 和实际渲染的高清预览；
用户复核通过后才定稿或归档，不自动绘制下一张图。
```

具体流程：读取规范 → 核对冻结方法 → 提炼主流程和数据依赖 → 设计开放式构图 → 制作可编辑源文件 → 渲染与验收 → 用户复核 → 定稿归档。

## 5. RAC-MOT 绘图任务与真实方法入口

本分支主要管理绘图经验。算法内容和实验事实仍以最新的 [paper_writing 分支](https://github.com/fushiqinghua/BOT-SORT-Plus/tree/paper_writing/paper_writing) 为准，不将本分支继承的旧快照当作最新实现。

| 图号 | 正式名称 | 方法素材 | 当前复核状态 |
|---|---|---|---|
| F1 | RAC-MOT 总体架构 | [总体方法与集成流程](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/modules/common/README.md) | 精修版已通过用户复核；不因规范更新自动重绘 |
| F2 | RA-GMC 模块结构 | [G 详细方法](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/materials/02_method_G.md) | 真实时序图版已通过用户复核；[归档记录](https://github.com/fushiqinghua/BOT-SORT-Plus/tree/paper_writing/paper_writing/figures/formal/F2_RA-GMC)，二进制待补交 |
| F3 | AC-WOC 模块结构 | [W 详细方法](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/materials/02_method_W.md) | 英文候选图已绘制，中文化及复核待完成 |
| F4 | STIR 模块结构 | [B 详细方法](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/materials/02_method_B.md) | 待绘制、复核 |

F1、F2 已通过用户复核，不表示源 PPT 已经上传本分支。F2 的复核记录和指纹已提交 paper_writing；原始二进制文件待补交，以实际归档核验为准。F3 英文候选图已绘制，需按 v1.2 中文化后复核；F4 待绘制。图件状态后续在 CHANGELOG 与资产清单同步维护。

其他研究入口：[引言](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/materials/01_introduction.md) · [实验分析](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/materials/03_experiments_analysis.md) · [图表素材](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/paper_writing/paper_writing/figures/README.md)。

## 6. 版本管理及维护约定

| 版本 | 主要变化 |
|---|---|
| [v1.0](figure_design/guidelines/v1.0.md) | 从参考图和多轮反馈提炼配色、布局、视觉语法、宏观抽象及交付规则 |
| [v1.1](figure_design/guidelines/v1.1.md) | 明确 CVPR/IEEE 学术方法图视觉目标，更新 Prompt 与验收清单 |
| [v1.2](figure_design/guidelines/v1.2.md) | 中文硕士论文图件默认中文优先，保留必要缩写、专有名称及数学符号；同步字体、Prompt 和验收清单 |
| 后续版本 | 仅在新经验得到复核后新增；暂不预设具体内容 |

- 已确认的新经验写入 `guidelines/vX.Y.md`，不覆盖旧版本。
- 同步更新 `CURRENT.md`、CHANGELOG、色板（若有变化）、Prompt、验收清单及 manifest。
- 新增视觉参考时记录出处、用途、授权状态及文件指纹。
- 图件按“候选—复核—定稿”管理，未复核版本不作为论文最终图；需要归档正式图时保存可编辑源与对应预览。
- 不将本分支整体合并至算法研发或论文写作分支。需要迁移规范时只复制 `figure_design/` 或挑选相关提交。

## 7. 本地获取

如需完整切换到绘图经验分支：

```bash
git fetch origin
git switch figure_design
git pull --ff-only origin figure_design
```

如只需在当前分支查看最新规范，无需切换：

```bash
git fetch origin
git show origin/figure_design:figure_design/guidelines/CURRENT.md
```

本分支根 README 负责快速导航，详细规则以 [CURRENT.md](figure_design/guidelines/CURRENT.md) 为准。原算法源码、冻结实验及原论文素材保持不变。
