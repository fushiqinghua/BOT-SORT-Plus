# 海上落水目标跟踪 · 论文写作素材库

**分支：paper_writing｜阶段：研究素材已归档，第五章第二版正文已齐备，待合稿与最终复核。**

本分支由 `research/vttiny-thesis-finalization` 的 `c739cc84a37d9073219d6bebd0e2f8b0afb023d2` 冻结派生，完整继承已验证 B/G/W 原始实现、运行协议、R5–R8 原始归档及已复核数值底稿。实验证据锁定 `fb3f6967d010633af95fd3bf6ac14b86bc30e0fb`；历史执行代码源提交 `6451312bf8c96d66291cf3a850d9f1770998331c`。本分支用于后续论文写作上下文，不再开展算法搜索或直接改动生产代码；TCMO 仍在独立研究分支，未经验证不合并。

## 从这里开始（新会话优先读取）

**跨章节论文写作/重构复用入口：** [硕士学位论文核心创新点写作与重构指南](THESIS_WRITING_GUIDE.md)。从第五章实际重构经验提炼，适用于第三章路径规划、第四章多模态检测及其他研究章节；包含创新机制分级、图文协同、两类工作流、审查与复核模板。第五章[第二版正文](thesis_draft_v2/)已齐备。下方素材整理阶段的状态记录保留为历史过程说明，以新版目录及具体归档文件为当前进度依据。

| 素材 | 入口 | 当前状态 |
|---|---|---|
| 01 引言、研究意义与问题定位 | [01_introduction.md](materials/01_introduction.md) | 已完成 Word→Markdown，保留 E01–E16；第 02 节内嵌 [问题映射图 I-1](figures/intro_problem_mapping.svg) 及实证解释 |
| 02 方法素材 | [B 详细方法素材](materials/02_method_B.md)、[G 详细方法素材](materials/02_method_G.md)、[W 详细方法素材](materials/02_method_W.md)；[公共集成](modules/common/README.md)、[B](modules/B/README.md)、[G](modules/G/README.md)、[W](modules/W/README.md) 源码与实验索引 | 三模块详细方法全部完成归档（B 18张、G 21张、W 27张SVG），含问题、数学、机制、伪代码、实例与证据；B经用户复核，G/W按用户确认直接归档 |
| 03 实验素材 | [03_experiments_analysis.md](materials/03_experiments_analysis.md)、[实验总览](experiments/README.md)、[原数值底稿](../docs/botsort_plus/thesis_writing/EVIDENCE_TABLES.md) | 已完成详细实验素材；R6-Extended 12组统一复评，九组主表、消融、强对照、错因、分层、跨序列与效率；配套26张SVG和3份派生CSV |
| 04 可视化素材 | [图表入口](figures/README.md) | 已有 F5–F10 源图与数据保留；B/G/W 方法素材配套18/21/27张SVG、实验素材26张SVG已归档；F1、F2已通过用户复核；[F2真实时序图版索引](figures/formal/F2_RA-GMC/README.md) 已归档，二进制原件以清单实际核验为准；F3/F4候选图已在会话生成、源文件另行归档；[VIS-R1真实图卡专项](figures/real_visualization/README.md) 待执行（正向主图与局限性素材分开） |

## 文件组织
- `materials/03_experiments_analysis.md`、`figures/experiments_analysis/` 和 `experiments/analysis/`：2026-11-29 按用户确认归档16节实验分析（含R6-Extended九组主表、全部8项指标、原始协议与数值、B/G/W全因子及关键内部消融、阈值强对照、基线错因、R5-C/R6分层、R5-D敏感性、完整Final对N逐序列变化与R8效率），26张SVG（其中5张原blob复用）及3份全精度派生CSV；[manifest](experiments/analysis/manifest.json) 记录精确原始提交和来源。原R5–R8与R6-Extended结果均不修改。01/02/03素材已齐，04正式图卡和图表仍待整理。
- `experiments/r6_extended/` 收录 DeepSORT、在线 StrongSORT、Deep OC-SORT、ImprAsso 扩展复评的冻结协议和说明。12 组均复用历史轨迹，历史参数使用过官方测试集选择，结果按开发集比较解读。九组主表与阈值对照见[扩展复评归档](../results/vttiny/thesis-finalization/r6-extended/report/REPORT.md)。
- `materials/02_method_B.md` 与 `figures/method_B/`：2026-11-29 经用户复核的 B 方法详细素材及18张 SVG（正文相对引用）；保留原复核稿字节，非论文正式初稿。
- `materials/02_method_G.md` 与 `figures/method_G/`：2026-11-29 依据确认的G方法解读直接归档，含数学推导、机制、伪代码、真实398/409帧反事实案例、R组合保护边界及21张SVG。
- `materials/02_method_W.md` 与 `figures/method_W/`：2026-11-29 依据确认的W方法解读直接归档，含可靠历史锚点、弱量测准入、正式反馈、私有预演、R4.1/R4.2、阈值强对照、R5-C/R6归因与分层、真实正反案例及27张SVG。第19节统一B/G/W研究逻辑和实际调度。三个核心模块方法素材至此齐备；03实验分析亦已归档，下一阶段统一04正式图表和真实图卡，尚未开始论文初稿。
- `modules/G|W|B/code/`：实际源码及配置的冻结阅读副本；`experiments/`（每模块内）：实际历史与最终消融的原始 CSV/JSON 和本模块四个条件增量。
- `modules/common/code/`：原始集成、调用链、配置、评测、R5/R8 复现源码的阅读副本。
- 各目录 `manifest.json` 保留快照提交、原始路径、Git blob SHA、整理后的路径。原表及源码通过原 blob 引用，派生条件表另注明过滤规则，禁止把副本当作新的独立实现或另一次实验。
- 原仓库 `botsort_plus/`、`tools/`、`experiments/`、`configs/` 仍是实际执行代码；原 `results/vttiny/` 仍是完整原始结果。阅读副本中相对导入和短文件名可能不兼容，**只从原目录运行复现，不执行本目录副本**。
- [R5–R8 原始归档](../results/vttiny/thesis-finalization/README.md)、[继承时的原 README](https://github.com/fushiqinghua/BOT-SORT-Plus/blob/c739cc84a37d9073219d6bebd0e2f8b0afb023d2/README.md)。

## 必须保留的科学口径
N=原生 BoT-SORT+RGB ReID+SOF；G=adaptive GMC+dual_low，R=长间隔重连额外保护；B=B_early_moderate；W=W0；Final=B+G+R+W0（原生 low=.10）。历史 BG/evidence_both=BG_R，不等同无 R 的 BG_core。B/G/W 后端不直接使用独立 IR，前端固定 RGB-T 检测。实际顺序原生/G→B及正常起轨→W→最终整理，G→W→B 只表示问题层次。三模块最终质量比较以 30 段12590帧、179772有效 RGB GT实例、全类别 pooled 的 TrackEval COMBINED_SEQ 为准；官方测试划分已用于开发，不是盲测。
Final 相对 N：HOTA +1.1731、IDF1 +1.7864 pp、FN −2921、IDSW −70，FP +3126、MOTA −0.0751 pp。W0 对 .075/.05 降阈值并非全面占优，必须保留强对照。G 的独立与条件换号收益、B 的主要收益与 FP 代价、W 的状态反馈及边界见模块入口。R7 原图卡/完整 GT/MOT/权重/缓存不公开；R8 仅服务器测量，NX 未实测。
后续素材优先采用图文结合的组织方式：问题/机制示意图就近嵌入对应章节，图前给出问题和阅读动机，图后说明机制、对应证据和适用边界；精确组别、原始路径和数据表继续保留，避免仅堆叠表格或将示意图当作实测图。下一阶段为04正式论文图表和真实跟踪图卡；只在用户提出正式写作后开始论文正文。任何新增结论均应重新读取固定 commit 的原表与源码，不以历史口头总结替代证据。
