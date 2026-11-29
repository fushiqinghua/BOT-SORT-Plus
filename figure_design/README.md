# 论文绘图经验库 · Figure Design

本目录独立维护在 `figure_design` 分支，基于 `paper_writing` 的 262ab3adf7eb4ef1599bada613de82b968c9a964 派生。创建日期：2026-11-29。本分支用于通用论文绘图经验、视觉参考和经复核的绘图规范，不用于修改算法、实验结果或论文正式正文。原 `paper_writing` 及其他研究分支保持不变。

## 当前使用入口

**先读取 [当前绘图规范 v1.2](guidelines/CURRENT.md)，再读取任务对应的真实方法素材，最后选择视觉参考。** 学术风格优先：接近 CVPR、ICCV、ECCV 与 IEEE Transactions 系列论文方法图的视觉表达，而非套用会议模板或照搬其他领域的算法。

| 资产 | 用途 |
|---|---|
| [guidelines/CURRENT.md](guidelines/CURRENT.md) | 当前已确认规则（与 v1.2 原文逐字节一致） |
| [guidelines/v1.0.md](guidelines/v1.0.md) | 首版历史规范 |
| [guidelines/v1.1.md](guidelines/v1.1.md) | 历史版本：CVPR/IEEE 总体视觉目标 |
| [guidelines/v1.2.md](guidelines/v1.2.md) | 当前版本：中文硕士论文图件默认中文优先 |
| [palette.json](palette.json) | 从 v1.1 提取且 v1.2 沿用的 JSON 色板 |
| [templates/figure_prompt.md](templates/figure_prompt.md) | 可直接复用的绘图任务指令 |
| [templates/review_checklist.md](templates/review_checklist.md) | 定稿验收清单 |
| [references/README.md](references/README.md) | 视觉参考图索引、来源与使用边界 |
| [references/visual_grammar.svg](references/visual_grammar.svg) | 本项目独立绘制的通用视觉语法参考（非原论文图） |
| [CHANGELOG.md](CHANGELOG.md) | 版本演进及复核记录 |
| [manifest.json](manifest.json) | 冻结源文件与资产指纹 |

## 如何复用

1. 切换到本分支读取 CURRENT、色板、Prompt 和验收清单；无需切换算法代码即可直接用 GitHub 文件链接读取。
2. 提供本任务的真实方法材料。RAC-MOT 的 F2/F3/F4 分别参照 `paper_writing/materials/02_method_G.md`、`02_method_W.md`、`02_method_B.md`（正式绘制时从最新定型分支核对，不以本分支的历史方法快照替代）。
3. 明确图的宏观抽象层次，按真实信息流安排非均匀空间。使用白底、低饱和度色块、黑色细线与箭头，简洁中文标签和可编辑变量；保留必要正式算法缩写、专有名称及数学符号，避免重复双语；不照搬参考图算法。
4. 提交可编辑 PPTX 与高清 PNG；实际渲染、缩小检查、逐张人工复核。未复核图不得标作最终论文图。

F1、F2 已通过用户复核；F2 最终采用 v1.1 规范及真实时序 RGB frame pair。[F2 归档记录](https://github.com/fushiqinghua/BOT-SORT-Plus/tree/paper_writing/paper_writing/figures/formal/F2_RA-GMC) 已提交 paper_writing；二进制原件待补交，以实际文件与指纹核验为准。F3 英文候选图已绘制，中文化与复核待完成；F4 待绘制。当前规范为 v1.2，中文优先；既有已复核图不自动重绘。

## 版本管理

- 规则修改时新增 `guidelines/vX.Y.md`，保留历史原文；同时更新 CURRENT、CHANGELOG、提取的色板/Prompt/清单和 manifest。
- 参考图放置于 references 下，逐项记录原始来源、用途、授权状态与 SHA-256，不将其他论文截图当作自己的成果图。
- 原始第三方截图尚未确认发表出处及转载授权；本仓库公开，初始提交仅归档指纹、分析与独立重绘的通用视觉语法。原 PNG 随本地补充包提供；确认可公开分发后再上传至 `references/image(20261129-141056).png`。
- 本分支不合并未复核的绘图版本到 paper_writing。未来若要同步规范或定稿图，仅挑选对应目录文件或提交，避免合并造成研究源码或冻结实验变化。

## 本地使用

```bash
git fetch origin
git switch figure_design
git pull --ff-only origin figure_design
```

本目录以相对路径组织，便于其他项目复用。需要迁移时只复制 `figure_design/`，无需复制本跟踪仓库全部实验文件。
