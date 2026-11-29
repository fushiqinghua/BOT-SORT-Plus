# TCMO R1、R2 与有条件写回复现

结果页按照服务器原实验 ID 归档。`r1/`、`r2/` 和 `conditional/` 分别保存完成评测所用的 Python 入口。官方原图、真值文件、检测与 ReID 缓存、权重和完整 MOT 轨迹由实验环境提供。表格中的框、行号、身份与 IoU 是诊断样本的派生证据。

使用原 `redetr` Python 3.11 环境、已归档的 BoxMOT 16.0.11、固定 TrackEval，以及 `SOURCE` 指向的原源码检出 `cb4ca8b92c73558e017f96ec1db8114b2c0eacab`。`ARCHIVE` 为本 `repro` 目录的绝对路径。`PROJECT`、`R0`、`R41`、`R42` 分别指向 VT-Tiny-MOT 项目、R0、R4.1 和 R4.2 的原运行根。`R1`、`R2` 指向独立运行目录，配合已有锁复核时保留原记录路径。`EVAL` 指向原 R4.2 `evaluation_inputs.json`。

```sh
export CUDA_VISIBLE_DEVICES="" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUSERBASE="$(python -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["settings"]["python_user_base"])' "$R41/prediction_bundle.json")"
mkdir -p "$R1/implementation" "$R2/implementation"
cp "$ARCHIVE"/r1/*.py "$R1/implementation/"
cp "$ARCHIVE"/r2/*.py "$R2/implementation/"

export PYTHONPATH="$R1/implementation:$SOURCE:$SOURCE/tools"
for phase in smoke full evaluate; do
  python -Bu "$R1/implementation/run.py" "$phase" --source "$SOURCE" \
    --r0 "$R0" --r41 "$R41" --r42 "$R42" --root "$R1"
done

export PYTHONPATH="$R2/implementation:$R1/implementation:$SOURCE:$SOURCE/tools"
python -Bu "$R2/implementation/fit_r2.py" --project "$PROJECT" --r0 "$R0" --output "$R2/fit"
for phase in smoke_m4 full_m4 smoke_m56 full_m56 evaluate; do
  python -Bu "$R2/implementation/run_r2.py" "$phase" --source "$SOURCE" \
    --r0 "$R0" --r1 "$R1" --r42 "$R42" --root "$R2"
done
```

`r1_forensics/analyze.py` 读取完成的 R1 运行、官方红外真值根目录 `IR_GT` 和 R0 冻结的双模态标签帧键回执 `IDENTITY`。`m5_forensics/analyze_m5.py` 还校验既有 R1 诊断回执与代码，使用当时的 `$R1/forensics/dea774402dad8def` 布局，并按原 R2 目录层级定位红外真值。两个离线分析脚本各自写入新的输出目录。

```sh
python -Bu "$ARCHIVE/r1_forensics/analyze.py" --run "$R1" --source "$SOURCE" \
  --r0 "$R0" --evaluation "$EVAL" --ir-root "$IR_GT" --identity "$IDENTITY" --output "$R1_REVIEW"
python -Bu "$ARCHIVE/m5_forensics/analyze_m5.py" --r1 "$R1" --r2 "$R2" \
  --evaluation "$EVAL" --output "$M5_REVIEW"
```

有条件写回使用完整 R2 的预测锁、训练参数及 A2、M5、M6 轨迹。本阶段的 `WORK` 用独立目录。`focus` 检验全部写回、全部仅出框能分别逐字节复现 M5 和 M6，并检查关键帧。`full` 读取通过验收的回执后才运行。

```sh
python -Bu "$ARCHIVE/conditional/experiment.py" focus --source "$SOURCE" \
  --work "$WORK" --r2 "$R2" --evaluation "$EVAL"
python -Bu "$ARCHIVE/conditional/experiment.py" full --source "$SOURCE" \
  --work "$WORK" --r2 "$R2" --evaluation "$EVAL"
```

原始回执记录完整实验产物的哈希。发布文件另由结果入口的 `archive_sha256.json` 逐项校验。
