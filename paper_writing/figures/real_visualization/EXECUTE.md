# 本地执行手册

## 1. 预检
在已有仓库和原实验Python3.11环境执行：
```bash
git switch paper_writing
git pull --ff-only origin paper_writing
```
先读README、TASKS、task_plan、RETURN_CONTRACT。使用实际本机路径变量 INTEGRATIONS、OUT、R7_INPUT，OUT为独立新目录，不在原归档/数据集下。Windows使用等价PowerShell命令。核对冻结输入和已有R6-Extended complete/preflight/metric_audit凭据；优先直接使用已验证MOT，实际读取文件再次校验。

原R6E路径与命令见 [R6E执行说明](../../experiments/r6_extended/README.md)。典型路径为INTEGRATIONS父目录/outputs/yolo11m_rgb_rgbt_mot_test_v1/rgbt、INTEGRATIONS/vttiny_thesis_r5b_v1/6451312bf8c96d66291cf3a850d9f1770998331c/edc7f3bdb5c33e33/run/eval_input/trackers；真实根路径从原审计恢复。RGB/IR配对按R7原索引，通常project/data/raw/VT-Tiny-MOT/test2017/sequence/00及01，不以文件名直接当MOT帧。GT/缓存/评价器从原私有协议定位。
缺预检时可使用已存在的命令（非新跟踪运行）：
```bash
python -u tools/run_r6_extended.py preflight --integrations "$INTEGRATIONS" --output "$OUT/r6e-check"
```
路径迁移按原说明提供--original/--source/--gt-root/--trackeval-root/--r6-run。全量预检缺非目标组时，记录目标文件定向校验，不能标全量PASS。禁止执行score来代替素材提取。

## 2. 复用真实R7
已有图卡先按case_index的SHA-256核对，直接复用并找回分离源数据。原图卡不存在但私有已核验cases.json存在：
```bash
python -B results/vttiny/thesis-finalization/r7/repro/render_real_cards.py --manifest "$R7_INPUT/cases.json" --output "$OUT/r7-cards" --rows-per-page 3 --dpi 300
```
缺已核验输入且冻结私有原件齐全：
```bash
python -B results/vttiny/thesis-finalization/r7/repro/collect_real_cards.py --integrations "$INTEGRATIONS" --output "$OUT/r7-input"
python -B results/vttiny/thesis-finalization/r7/repro/render_real_cards.py --manifest "$OUT/r7-input/cases.json" --output "$OUT/r7-cards" --rows-per-page 3 --dpi 300
```
命令来自[R7原复现](../../../results/vttiny/thesis-finalization/r7/repro/README.md)。固定四案例collector不能自动覆盖V-01/02/G/B；不要改写原脚本。

## 3. 新素材提取实施任务
本地Codex在本专项新建 scripts/ 独立辅助工具和测试（本次提交为任务计划，不声称新工具已实现）。优先复用原解析/评价函数及核验机制。建议按 inventory → select → extract → render → audit 实施：
- inventory：定位被读的GT/MOT、检测行及特征、原图片配对、专项日志；校验原哈希/组别/帧/坐标/配置。
- select：用已保存完整序列CLEAR关联或冻结原evaluate_sequence对原MOT生成逐帧匹配，先完整关联再截ROI；不按裁剪后重新评测。记录被选/未选画面、差异及可辨性；先导出正向主图候选，再单列V-06。只做目标序列必要匹配，不再次全量跑分。
- extract：复制未经重编码的真实JPEG，保存源SHA-256及frame/source_frame/filename；保存原始MOT/GT/检测记录及已核验的中间状态，区分缺失与空输出。
- render：使用Pillow/Matplotlib等确定性叠框，保持同源同帧同ROI。原图、crop坐标、矢量/JSON标注分离。仅使用实际输出；GT/检测/预测/候选框独立标注；不得手工修框、换ID、合成点对或生成像素。显示放大可用相同最近邻插值并注明，不改变评测坐标。IR同步背景不叠未经映射的RGB框。
- audit：实际逐帧核对、完整窗口保留、查看小图可辨性、核对索引/文件/哈希，确认源资产字节不变。无正式GT匹配证据的案例只能显示实际输出或未匹配日志，不能臆定TP/FP/IDSW或实际物体。

测试覆盖帧映射、空输出与缺文件、xywh/xyxy裁剪、跨组ID隔离、GT忽略规则、同帧源图一致、错误哈希拒绝、缺日志不合成。单元测试可用小型合成fixture但绝不作为论文数据。保存实际CLI与依赖；新脚本只写独立工作目录。

## 4. 失败分流与回放
默认新增跟踪运行数0，不训练/检测/ReID/调参、不重跑全量。缺失先恢复原资产，再返回已核实部分与missing_assets.csv。必要的中间状态确实无法恢复时，提交选择性诊断回放建议（方法、序列、字段、原配置、版本与预计运行范围），经研究者确认再执行；从序列起点按冻结输入运行，不读GT、不改算法，单独目录，标fresh_replay并校验实际输出是否与历史一致。不等价时分开报告，不替换历史。禁止用生成的图片或示意框填补缺口。
