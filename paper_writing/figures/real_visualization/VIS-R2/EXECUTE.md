# VIS-R2 本地执行手册（交给 Codex）

## 1. 拉取与阅读

在已有仓库工作目录执行（PowerShell或bash均可）：

```bash
git status --short
git switch paper_writing
git pull --ff-only origin paper_writing
git rev-parse HEAD
```

若工作区有未提交文件，先由研究者妥善保存，禁止自动reset/clean。阅读本目录README、TASKS、seed_windows、task_plan、RETURN_CONTRACT、REPORT_TEMPLATE及上一轮 [EXECUTE](../EXECUTE.md)。检查task_plan固定来源文件：在仓库根目录可用 `git rev-parse "<base_commit>:<path>"` 比对blob SHA；读取当前对应路径如不一致使用固定commit。不要将阅读副本当生产实现。记下实际计划提交、运行环境、旧输出目录、私有包哈希。

本次提交是任务安排与执行合同，不包含已经实现的VIS-R2新CLI，也没有访问本机私有资产。以下步骤由本地Codex实际实现/运行并反馈；优先复用VIS-R1本地脚本和R7渲染工具，不假设R1私有脚本已上传。若本机确实缺少脚本，先在本任务专用scripts目录编写工具和测试，不动原生产代码。路径不硬编码；从实际历史配置和审计定位，OUT为新的独立输出根，不覆盖VIS-R1/R5–R8原结果。

## 2. 定位与核验输入

- 复用实际 R6-Extended 360份历史MOT清单、metric_audit、complete、检测指纹、官方RGB GT及TrackEval版本。[R6E说明](../../../experiments/r6_extended/README.md) 与 [R1执行](../EXECUTE.md) 给出实际既有入口。R1已核验360份及2976项指标；本轮再次核验实际读取的文件，不重跑全部评价。若根目录变更，按原配置重定位；缺非目标输入不假装全量验证。已有命令可选：`python -u tools/run_r6_extended.py preflight --integrations "<实际INTEGRATIONS>" --output "<新OUT/r6e-check>"`（仅预检，路径和参数按原说明确认；不要运行score）。
- 复用 VIS-R1 private_review_bundle 及原始R7输入；R1原包SHA256见complete.json；用实际本机包核验。原始RGB/IR JPEG按配对索引、MOT 1起始帧和source_filename映射读取；相同帧有无检测和缺文件要区分；不以文件名数字当MOT帧。
- G：历史GMC factorial、03-dji0030反事实和实际warps/逐帧日志；B：历史B恢复消融与D3原始日志；W：R4.2五组完整历史MOT及状态链、R5-B四组及R5-C逐事件归因。不要从聚合表重建虚构框或时序。见 [G](../../../modules/G/README.md)、[W](../../../modules/W/README.md)、[B](../../../modules/B/README.md)、[R5–R8原始入口](../../../../results/vttiny/thesis-finalization/README.md)。冻结配置、源文件和协议等价性必须记录。
- 若无法获得现有完整匹配记录，可使用冻结原TrackEval在目标完整序列上生成CLEAR匹配/焦点账本，仅作离线诊断；不做跟踪推理。官方GT读取与计算后处理分离，任何诊断跟踪不读GT。

## 3. 分阶段实施与检查点

建议构建可重复运行的独立辅助工具（命名可由本地Codex调整；不是声称已有命令）：
1. inventory：核对30段和所有实际源输入；生成scene_inventory与私有contact sheets。先产出场景普查报告，再继续自动筛选；图片语义标人工/模型辅助/未确认，目标语义不明不强判。
2. scan：以全序列CLEAR匹配/轨迹和专项事件记录生成候选。扫描所有已确认水域子段，额外核验seed_windows；同一事件去重。W优先输出7个W_measurement来源实例的定位状态；B提取真实失联年龄和前后ID；G联结变换和残差、实际匹配。
3. shortlist：每一候选输出场景优先级、机制证据等级、定量差异、选择原因、负面上下文及来源；优先P0/P1，不能靠效果得分遮盖缺证据。保存拒绝/未完成记录。
4. extract：按固定真实源字节复制必要原件，存原始/输出哈希、帧映射、GT/MOT/检测/内部日志的私有独立JSON或CSV。无授权不得公开完整GT/MOT。对完整时间窗口保留全部事件；对关键帧生成统一ROI和可编辑标注。
5. render：优先复用本地R1脚本与实际R7 renderer，按R2新布局确定性重排。原始图和叠框分离。可按一致最近邻插值放大；禁止生成式补图。若R7原件需恢复，使用已存在的R7 collect/render脚本（命令见R1 EXECUTE），不能以固定四窗口collector冒充通用新工具。
6. audit：实际查看所有新正向/局限预览、检查全部索引、对照公平、图件打印可读、真实源哈希不变、所有必要不利帧保留；确认P0/P1语义、主图唯一事件占比。未人工复核写model-assisted / PENDING_RESEARCHER_REVIEW，不标正式定稿。生成REPORT和回传清单。

最少软件测试：序列与配对帧映射（1起始与文件名区分）、场景缺失/未知、空输出与缺资产区别、官方GT忽略及全序列匹配、组内ID隔离、重叠事件去重、ROI一致与框坐标、W归因联结不重复、同底座核验失败拒绝、缺日志不造字段、源哈希拒绝、输出目录不覆盖。测试fixture可合成，但绝不当作论文真实素材。记录实际脚本、CLI、依赖及pytest/等价测试结果，不声称未执行检查已通过。

## 4. 回放边界与异常处理

默认0次新增跟踪、检测、ReID、训练、调参和全量重评。若找不到原始G/B内部记录，先把真实已经获得部分完成并写missing_assets和replay_requests；本地默认执行无需等待授权即继续其他任务。只有研究者明确授权某些诊断回放后，从序列首帧构建因果状态，使用固定检测/特征/GMC及实际历史版本和配置，在独立目录插入只记录诊断的观察逻辑。必须记录授权、方法、输入哈希、起止范围、输出与历史的逐文件或指定完整可比窗口等价性。未等价则标fresh_replay_non_equivalent，不能替代原证据，也不得凭空补内部坐标。若所有水域均不满足准入，交付真实失败/缺口而非虚构成功。

## 5. 回传与本地复核

按RETURN_CONTRACT生成私有包、脱敏公开结果及报告。先展示给研究者主图候选清单、每组真实帧和不足，保留R1原图，不自动公开新PNG/原图/GT/MOT。回传仅新增results/VIS-R2，先核对git diff/status；如本地独立辅助工具需要公开，先确认不含私有路径、数据、凭证且仅写新输出目录。不要git add整个仓库。计划文档保持PLANNED_NOT_RUN历史状态，实际状态在results/VIS-R2/complete.json。后续由研究者确认正式图片与额外公开权限。
