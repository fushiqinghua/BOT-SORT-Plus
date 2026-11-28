# R8 运行效率与端到端延迟

在同一服务器上比较原始 BoT-SORT、B、BG_R 0.10、BG_R＋W0（Final）和 BG_R 0.05。每种方法在缓存后端与在线端到端两个阶段各执行 3 次。每次测量固定三段序列 `DJI_0221_2`、`DJI_0327_3`、`DJI_0339_2` 的第 21–120 帧，共 300 帧。各序列从第 1 帧初始化，第 1–20 帧用作预热。完整 30 段用于另行验证历史轨迹等价性。

| 方法 | 缓存后端 FPS | 缓存 P95（ms） | 在线 FPS | 在线 P95（ms） | 在线观测显存峰值（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始 BoT-SORT | 645.451 | 4.250 | 20.645 | 93.237 | 3,844 |
| B | 104.880 | 34.035 | 17.696 | 123.998 | 3,844 |
| BG_R 0.10 | 104.438 | 34.693 | 15.202 | 126.139 | 3,944 |
| BG_R＋W0 | 93.998 | 37.686 | 15.064 | 129.210 | 3,944 |
| BG_R 0.05 | 74.985 | 47.325 | 14.178 | 138.588 | 3,944 |

Final 相对 BG_R 0.10 的在线平均时延增加 0.600 ms，P95 增加 3.071 ms，观测显存峰值持平。三次重复支持本次固定片段上的描述性比较。不同目标密度、GMC 重估次数、设备与输入读取成本均会影响时延。

## 计时与等价性

- 缓存后端以单线程 CPU 使用已准备好的检测、RGB ReID 和 GMC 缓存。计时包含从缓存应用补偿、预测、关联以及轨迹状态更新的时间。轨迹写盘、图像解码校验和计时窗口外准备单列于试验协议。
- 在线端到端记录 RGB／红外读入、单帧 YOLO11-M RGB-T 推理、RGB ReID、在线相机补偿及关联更新。原始输入为 640×512，FP32，禁用 TF32，batch=1。使用 NVIDIA RTX PRO 6000 Blackwell 与同一服务器 CPU。CUDA 同步包含在相应计时窗口。
- FPS 用计入的总帧数除以计时窗口的墙钟耗时之和。P50、P95 和 P99 按每方法每阶段的 900 帧合并计算。GPU 进程显存每 0.5 秒采样，表中为观测峰值。PyTorch 分配与保留峰值随逐次数据发布。RAM 采用独立进程 `ru_maxrss` 峰值。
- 五种方法关闭诊断后，历史缓存协议在完整 30 段、12,590 帧上的 150 份 MOT 文件均通过逐字节验证。15 次缓存测速使用同一方式核对片段前缀。在线阶段重新推理与估计相机运动，数据保留其 `UNVERIFIED` 历史 MOT 等价性状态。在线表的完成状态表示三次测速齐全。
- 最终收据使用同协议已完成的 15 次缓存测量及原始 BoT-SORT、B 的 6 次在线测量，并归档后续完成的 9 次在线测量。在线适应性 GMC 组保留各次匹配器调用计数用于复核。
- 上述区间代表固定三段的测量结果。部署侧帧率随硬件、配置和采集链路变化。Jetson NX 此轮未实测。

## 文件

| 文件 | 内容 |
| --- | --- |
| [T5 完整报告](report/REPORT.md) | FPS、平均/P50/P95/P99 时延、CPU 与 GPU 内存、各计时组件 |
| [T5 数据](report/t5_runtime.csv) | 10 个方法阶段组合的汇总 |
| [逐次重复](report/t5_repeats.csv) | 30 次实际计时与内存记录 |
| [阶段内分项](report/t5_stage_breakdown.csv) | 检测、RGB ReID、相机补偿及关联更新 |
| [方法差值](report/t5_method_deltas.csv) | 同阶段、同设备的差值 |
| [F10 PDF](report/f10_runtime_latency.pdf) · [SVG](report/f10_runtime_latency.svg) · [PNG](report/f10_runtime_latency.png) | 延迟图及 [数值和绘图凭据](report/figure_manifest.json) |
| [逐帧计时](data/frame_timing.csv.gz) | 9,000 行，带序列、帧号、计时阶段、方法和重复号 |
| [实测输入](data/measurements.json) · [轨迹一致性凭据](data/parity.json) | 原始耗时数组、分项数组、环境与轨迹 SHA-256 |
| [发布清单](archive_manifest.json) | 发布版本与原件 SHA-256、覆盖范围与隐私处理 |

## 复算图表

在本目录运行以下命令。`verify.py` 只需 Python 标准库。重绘需要 NumPy 和 Matplotlib。

```sh
python reproduction/verify.py
python reproduction/report.py --measurements data/measurements.json --output rebuilt_report
```

验证脚本独立从逐帧数据复算 T5 时间、FPS、P50、P95 和 P99，并复核完整集合的轨迹一致性凭据和全部归档 SHA-256。重绘输出目录可以自行指定。绘图字体、运行库版本和 PDF 文件元数据会影响重绘文件的二进制哈希。

## 在实验环境重新计时

`reproduction/runner.py`、`replay.py` 和 `live.py` 为实际测量脚本的公开副本。`runner.py` 改为从 `VTTINY_R8_GPU_SELECTOR` 选择 GPU，默认使用索引 `0`。环境摘要保留 CPU、GPU 型号、显存容量及驱动版本。原始与公开脚本的 SHA-256 均在发布清单中记录。

重新计时使用 Linux、`taskset`、`nvidia-smi` 和用于实验的 PyTorch/CUDA、OpenCV、BoxMOT 及 YOLOMM 环境。准备下列已冻结资产：

- 源代码固定在提交 `6451312bf8c96d66291cf3a850d9f1770998331c`，使用 `runner.py` 指定的 R5-B `source` 归档。`replay.py` 从该快照读取 BoT-SORT Plus、W、GMC、TrackEval 相关协定和适配代码。
- R4.2 预测 bundle、R4.1／R4.2 与原始 BoT-SORT 的参考协议及轨迹收据，使用 `runner.py` 固定的归档目录和 SHA-256。bundle 包含缓存和运行时资产路径，须使用其兼容的私有数据归档环境。
- 在线测量另需官方 RGB／红外图像与配对索引、固定 YOLOMM 检测框架、检测/ReID 权重及 GMC 匹配器资产。相应指纹由 `live.py`、原预测 bundle 与在线收据提供。完整资源和图表复算所需数据的发布范围不同。此目录仅含计时证据与复现代码。

```sh
R8_RESULT_DIR=/path/to/new-r8-run
R8_INTEGRATIONS_DIR=/path/to/inference-archive/integrations
mkdir -p "$R8_RESULT_DIR"
VTTINY_R8_GPU_SELECTOR=0 python -B reproduction/runner.py coordinate \
  --root "$R8_RESULT_DIR" --integrations "$R8_INTEGRATIONS_DIR"
python -B reproduction/report.py --measurements "$R8_RESULT_DIR/measurements.json" \
  --output "$R8_RESULT_DIR/report"
```

`coordinate` 先校验冻结资产和关闭诊断后的轨迹，再执行两种阶段的固定片段测速。GPU 测速需要所选卡独占。R8 计时仅消费推理输入，真值留在独立的跟踪评测环境。
