# R6-Extended｜主流跟踪器扩展横向比较与统一协议重评

**状态 `R6_EXTENDED_COMPLETE`（12 组统一复评已验收）**

**分支：`paper_writing`**  
**目标：** 为 03 实验分析补齐此前未纳入 R6 的 DeepSORT、在线 StrongSORT、Deep OC-SORT、ImprAsso 四种历史跟踪配置；在不改动 Final、检测器、ReID、原始轨迹或历史参数的前提下完成统一 TrackEval 复评，并生成正式横向对比的数值底稿。

## 1. 研究问题与范围

此前四种历史方法已经完成 30 段 RGB-T 全量跟踪，原 R6 则仅将四个公共基线配置与四个内部阈值/Final 组统一复评。R6 的 optional_exclusions 明确记录了四种方法使用官方 test 选择历史关联参数的原因。本次不消除或掩盖这一事实：**扩展横向比较属于同域开发集比较，不是独立盲测，不宣称 SOTA，不要求全指标最优。** StrongSORT 为在线版、不含 AFLink/GSI；DeepSORT 使用官方核心和报告适配器；ImprAsso 使用历史 legacy 适配器；所有外观方法沿用实际冻结 RGB CLIP-VeRi 缓存。不要将当前名称等同于原论文完整复现。

| 组别 | 方法 | 本轮任务 |
|---|---|---|
| 新补充（4） | deepsort, strongsort, deepocsort, imprassoc | 验证120份历史 MOT，再统一评价 |
| R6既有公共对照（4） | bytetrack, ocsort, botsort_no_reid, native | 校验原 R6 轨迹哈希，作为同次评价的控制组 |
| R6既有内部组（4） | BG_R_low10, BG_R_low075, BG_R_low05, Final | 校验原 R6 轨迹哈希，完整保留强对照和最终方法 |
| 正式横向主表（9） | 八种历史跟踪配置 + Final | 从统一评价自动筛选，不能把阈值组混入主排名 |
| 强对照辅助表（4） | BG_R三个阈值 + Final | 单独呈现 FP–FN 取舍；不删降阈值优于 Final 的指标 |

共12个唯一方法、30个序列、12,590个输入帧/方法、360份 MOT 轨迹；每方法30条逐序列指标及1条 COMBINED_SEQ，合计372条指标记录、2,976项指标核对。有效GT实例179,772，沿用原R6 RGB坐标、七类合并、TrackEval HOTA/CLEAR/Identity、DO_PREPROC=False、官方 test GT 与评价器源版本。CLEAR计数与输入帧数不能混用。

## 2. 锁定输入和历史资产

本轮冻结计划：[protocol.json](protocol.json)。计划状态为 PLANNED_NOT_RUN，不可改成 COMPLETE 来代替运行。它保存：
- 原 R6 执行代码提交 6451312bf8c96d66291cf3a850d9f1770998331c、TrackEval 提交 12c8791b303e0a0b50f753af204249e622d0281a；
- 本分支安排任务前的公开证据提交 bf2fd873f15fe7b39316aa18c655ab3dc606521a，R6 protocol/metrics、历史 RGB-T metrics、原始检测哈希、历史参数校准记录的 Git blob；
- 120份新增历史 MOT 的 Git blob 及字节长度，30个序列及帧数，四种历史参数的完整冻结值；
- 原始（未匿名化）私有 protocol SHA256 和 R5-B 官方评价审计 SHA256，沿用原 R6；
- 冻结评价适配器、检测指纹实现、TrackEval provenance 的 Git blob。

| 方法 | 历史参数主项 | 说明 |
|---|---|---|
| DeepSORT | min_conf=.5, max_cos_dist=.70 | 原始官方 core + adapter |
| StrongSORT | min_conf=.6, max_cos_dist=.70 | 在线版 |
| Deep OC-SORT | iou_threshold=.05 | cmc_off=false，原生行为 |
| ImprAsso | match_thresh=.85 | with_reid=true，legacy adapter |

以上不是新调参任务。完整参数以本计划和历史 selection.json 为准，不按当前指标再挑选配置。历史四种方法参数确实来自官方 test 校准（而非独立验证集），不同方法的搜索预算并非统一。

原始入口：
- [R6复现](../../../results/vttiny/thesis-finalization/r6/REPRODUCE.md)
- [R6冻结协议](../../../results/vttiny/thesis-finalization/r6/protocol.json)
- [历史RGB-T全精度结果](../../../results/vttiny/yolo11m_rgb_rgbt/rgbt/metrics/summary.json)
- [历史RGB-T轨迹](../../../results/vttiny/yolo11m_rgb_rgbt/rgbt/trackers/)
- [历史参数选择](../../../results/vttiny/rgb_reid_calibration/selection.json)
- [历史实际跟踪入口](../../../tools/evaluate_vttiny_m_pair.py)
- [R6-Extended执行入口](../../../tools/run_r6_extended.py)

## 3. 执行任务和验收

### R6E-0 环境恢复和只读预检

沿用原 R6 环境（Python3.11及已冻结的运行依赖）；不安装或升级 TrackEval、BoxMOT、NumPy/SciPy，除非恢复到历史版本。需要原实验环境的 integrations、原始RGB-T输出、官方RGB GT和冻结评价器；公开仓库中的匿名化协议和聚合报告不能取代私有原件。

主要检查：
1. 公开参考文件与冻结 Git blob 一致，原8组参考与历史共用四方法的逐序列和汇总指标一致；
2. 原 R5-B 评价审计及冻结 R6 源文件一致；TrackEval 包45份源文件按历史 provenance 核验；原 GT 30份文件 SHA256与R6一致；
3. 私有历史RGB-T原始 protocol SHA256、检测器/ReID身份、原始检测器配置、30段序列、15 FPS及实际跟踪参数与R6及历史选择一致；
4. 原检测 JSON 的原始文件SHA256及规范化 detection_fingerprint 均一致，验证1起始连续帧、空帧保留、类别及检测行顺序；RGB ReID 30份NPZ及元数据哈希、帧号、offset、特征行号与原始检测行一致。权重文件存在时检查SHA256，缺失权重文件不阻止纯复评（只使用已核验的缓存和归档）；缺失必要缓存、元数据或原始协议则阻止复评；
5. 新补充四组各30份MOT：原始 timing 元数据（tracker/sequence/frames/rows/prediction_sha256）、Git blob及MOT格式全部核验；
6. 原 R6 八组各30份MOT：原R6 protocol逐文件SHA256、MOT格式核验。无需先重新执行R6；可选择现有已核验的R6输出，否则从原历史RGB-T与R5-B归档直接读取。

MOT检查使用原R6的 _check_mot：10列有限数值、帧范围、正整数ID、框宽高、置信度、因果帧顺序及同帧ID唯一性。禁止删除空序列、修正框、补行、转坐标或重新NMS以强行通过。

### R6E-1 四组历史复用、失败分流

| 状态 | 动作 |
|---|---|
| 历史轨迹及输入全部通过 | 直接使用，不执行检测、ReID或跟踪推理 |
| 文件缺失/路径迁移 | 从原冻结实验归档恢复实际原件，或通过命令参数指定真实位置，再预检 |
| Git blob与原MOT只差CRLF/LF | 仅允许证明Git快照机械换行一致；原始 timing SHA256 和R6逐文件SHA256仍严格要求，不改写原MOT |
| 原检测指纹、ReID缓存或GT/评价器不一致 | BLOCKED，先恢复冻结资产；不能混用其他版本 |
| 某历史方法MOT或timing确实损坏且原件无法恢复 | 只为该方法安排选择性重放，另建工作目录与报告，不修改历史归档；复评完成标记保持阻塞，先汇报证据缺失原因 |

**选择性重放不是本轮默认自动步骤。** 如果确实有必要，使用原历史执行入口 evaluate_vttiny_m_pair.py 的 track(("rgbt", name)) 与 run_vttiny_rgb_tracking.py 的 track_method；在原运行环境中将历史入口的 OUT 指向独立临时工作根（该根下 rgbt 目录），仅提供经核验的原始 protocol、detections、embeddings、weights 和实际 RGB 图像路径，空的 trackers/timing 目录；按单个失败方法执行，保持历史参数及RGB外观缓存、不启用B/G/W/R、不做 detector/embeddings 阶段、预测进程禁止读GT。保留实际运行环境、源码及输出SHA256、逐序列timing和错误日志。不要将该新运行的轨迹或timing写回原始目录，也不要在本计划里随意改写原历史哈希。如果新重放逐字节恢复原件，可以恢复缺失资产后重新预检；若新输出不同，单列为 fresh_replay、说明差异，由研究者复核后再冻结新的评测计划，不自动把它标记为本轮历史轨迹等价复评。

### R6E-2 统一 TrackEval 重评

在新的隔离输出目录复制360份验证过的MOT，调用原 R6 同一个 evaluate_vttiny.evaluate("rgb", "test", ..., seqs=lengths, gt_folder=official_gt)；采用冻结的评价器和原始RGB GT，不再次运行跟踪器。所有12个方法同时纳入一次统一评价。校验372条指标记录完整、无重复、数值有限、FP/FN/IDSW为非负整数且逐序列计数可加至COMBINED_SEQ。禁止用逐序列百分比算术平均代替正式COMBINED_SEQ。

逐一比较原8组与冻结R6全精度指标、新4组与历史RGB-T全精度指标，5项百分制指标绝对误差≤1e-9 pp，FP/FN/IDSW严格相等。若有差异，保留实际结果与metric_audit差异表，判定BLOCKED，不合入论文主表；严禁修改门限、舍弃序列或采用更有利的旧值。评价完成后再次核对源MOT、复制MOT及GT字节未改变。

### R6E-3 汇总与交付

| 文件（输出根内） | 说明 |
|---|---|
| preflight.json | 资产核验回执（哈希、协议、逐方法逐序列MOT，权重是否存在） |
| metrics/summary.json | 12组原始TrackEval全精度指标，372条 |
| metric_audit.json | 历史指标逐项比对，PASS且无差异 |
| protocol.json | 实际复评协议、方法参数与来源、输入及轨迹哈希 |
| report/t4_extended_main9.csv | 八个基线+Final，主表；保留8项指标与相对native差值 |
| report/t4_extended_all12.csv | 全部12组，含R5-B强对照 |
| report/threshold_controls4.csv | 固定BG_R三阈值与Final |
| report/t4_extended_per_sequence.csv | 360条逐序列+12条联合指标 |
| report/final_pairwise.csv | Final相对八个基线的全部指标差值 |
| report/REPORT.md | 从本轮实际数值自动生成的主表与强对照 |
| complete.json | 唯一完成凭据：R6_EXTENDED_COMPLETE、结果文件SHA256、计数、新跟踪运行数=0 |

如果任意阶段失败，脚本保存同名 .preflight.json 或 .failure.json；评测中途失败时保留 .working.* 私有目录中的 metric_audit 等诊断。**只有所有12组核验和统一重评通过，才会原子发布新输出目录及 complete.json。** 不将旧结果或仅preflight成功认作复评完成。

## 4. 本地执行命令

先切换现有分支并拉取（不新建实验分支）：

~~~bash
git switch paper_writing
git pull --ff-only origin paper_writing
~~~

进入此前 R5–R6 的同一 Python3.11 实验环境。在仓库根目录运行：

~~~bash
# 将以下两个值替换成真实路径；OUT 是新建的独立输出根。
# OUT 不能位于 integrations、历史结果、GT 或 TrackEval 输入目录内。
INTEGRATIONS=/path/to/original/integrations
OUT=/path/to/new/r6-extended-20261129

# 标准库测试（不加载实际数据或模型）
python -m unittest discover -s tests -p test_r6_extended.py -v

# 先进行完整预检（不执行TrackEval，也不运行跟踪器）
python -u tools/run_r6_extended.py preflight \
  --integrations "$INTEGRATIONS" --output "$OUT"

# 预检成功后直接统一评价；内部再次执行完整预检
python -u tools/run_r6_extended.py score \
  --integrations "$INTEGRATIONS" --output "$OUT"
~~~

默认原始路径与R6 reproduction/runner.py相同：
- R5-B私有归档：integrations/vttiny_thesis_r5b_v1/6451312bf8c96d66291cf3a850d9f1770998331c/edc7f3bdb5c33e33
- source：上述归档的 source 子目录；
- 原历史：integrations的父目录/outputs/yolo11m_rgb_rgbt_mot_test_v1/rgbt；
- 既有四内部方法：R5-B归档/run/eval_input/trackers；
- GT/TrackEval：原R5-B审计记录中的实际路径。

若迁移了历史目录，可追加 `--original /actual/rgbt`、`--source /actual/frozen/source`、`--gt-root /actual/official/rgb/test`、`--trackeval-root /actual/TrackEval`；若已有通过R6的本地完整score输出，可追加 `--r6-run /actual/r6`，从中读取原八组，仍核验与发布版R6一致。不能仅通过指定其他目录绕过哈希核验。原R6私有审计仍必须存在。预检失败时先看同名 .preflight.json 和 .failure.json，不删除原始资产。若输出目录已存在，指定新的独立输出名；不会覆盖结果。

## 5. 结果回传与论文写作边界

完成后先上传上述聚合结果与校验凭据至新目录：
`results/vttiny/thesis-finalization/r6-extended/`。具体只提交 complete.json 中 publish_sha256 所列文件及 complete.json 本身；逐文件检查SHA256。不提交 trackers、原始GT、图像、检测/ReID缓存、权重、私有路径日志、工作目录或源环境。若BLOCKED，则仅回传经脱敏的错误原因和涉及方法/序列，不伪造成功或重新冻结未经复核的数据。

提交前后不要修改旧 R6、R5/R7/R8、B/G/W算法、历史横向数值及原README中的冻结证据。新结果经复核后再整理 03_experiments_analysis.md、扩展横向主表及图表，并将该批次在导航标为已完成。原R6的范围、历史test选模限制、阈值强对照的真实负向结果及当前独立海试验证不足继续保留。

## 6. 当前验收状态

服务器使用 `paper_writing` 提交 `4a7de2ec5f9b63fada566e8fea5c0897a3947505` 提供的入口完成复评。4 项单元测试和完整预检通过，12 组统一使用 30 段官方 RGB 真值评测。360 份轨迹均来自冻结历史归档，新增跟踪运行数为 0。372 条指标记录共 2,976 项校验通过，源轨迹与真值通过评测后的字节核对。历史参数使用过官方测试集选择，按同域开发集比较解读。`protocol.json` 中的 `PLANNED_NOT_RUN` 是冻结计划的发布时状态，实际运行状态见完成回执。

[复评报告](../../../results/vttiny/thesis-finalization/r6-extended/report/REPORT.md) · [核验清单](../../../results/vttiny/thesis-finalization/r6-extended/preflight.json) · [逐项差异审计](../../../results/vttiny/thesis-finalization/r6-extended/metric_audit.json) · [完成回执与文件哈希](../../../results/vttiny/thesis-finalization/r6-extended/complete.json)
