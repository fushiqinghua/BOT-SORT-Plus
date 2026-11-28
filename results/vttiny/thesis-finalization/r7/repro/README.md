# R7 复现

## 重绘公开时间线

在 `r7` 目录中运行。依赖为 Python 3.11 与 Matplotlib，发布图使用 Matplotlib 3.10.0。

```bash
python -m pip install -r repro/requirements.txt
python -B repro/public_case_artifacts.py render --root .
```

从同一批本地图卡凭据重新导出公开摘要及矢量图时，请指向原实验保留的 `input_verified/cases.json`、`results/cards/page_index.csv` 和 `results/cards/render_manifest.json`。脚本核对清单哈希，仅提取焦点轨迹的逐帧结果、图卡页码和校验值。

```bash
python -B repro/public_case_artifacts.py extract --root <新的发布输出目录> \
  --manifest <本地图卡输入>/cases.json \
  --page-index <本地图卡输出>/page_index.csv \
  --render-manifest <本地图卡输出>/render_manifest.json
```

## 从已授权的实验输入重建真实图卡

真实图卡渲染使用 Matplotlib 和 Pillow。将输出指向实验目录。`cases.json` 与其引用的原图需保持同一相对目录结构。渲染器核对图像 SHA-256，沿用固定 RGB 裁切和不叠框的红外全视野。公开页索引记录的是原运行产物的校验值，字体及依赖版本会影响跨机器 PDF、PNG 的字节。

```bash
python -B repro/render_real_cards.py --manifest <本地图卡输入>/cases.json \
  --output <实验目录>/cards --rows-per-page 3 --dpi 300
```

在原实验服务器上，也可根据此前冻结的 R4.2、R5-B、R6、原始 BoT-SORT 回放轨迹和官方评测资产重新采集图卡输入。该步骤需要现成的 `integrations` 目录结构、冻结源码与缓存、官方 RGB 真值和 RGB／IR 图像。使用原实验的 Python 3.11 环境与 NumPy、SciPy、OpenCV，TrackEval 固定为 `12c8791b303e0a0b50f753af204249e622d0281a`。`r5c_archive.py` 是该批实际使用的冻结核验辅助脚本。采集路径、源码版本和读入哈希均由入口校验。

```bash
python -B repro/collect_real_cards.py --integrations <实验目录>/integrations \
  --output <实验目录>/r7-input
```
