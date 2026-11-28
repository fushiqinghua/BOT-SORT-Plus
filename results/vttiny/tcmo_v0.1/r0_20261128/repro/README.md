# TCMO R0 复现

本次 R0 的冻结源码为 `cb4ca8b92c73558e017f96ec1db8114b2c0eacab`。M0 使用已有 BG_R + W0，预测侧复用 R4.1 实验包，一致性比对 R4.2 的 `BG_W0` 归档。实验环境保留完整输入、权重、缓存、真值、MOT 输出及真实图卡。发布版保留结果、哈希与复现入口。

## 核验公开结果

从本归档的 `r0_20261128` 目录执行。此命令只依赖 Python 标准库。

```sh
python -B repro/verify_release.py
```

核验包括公开文件哈希、两套辅助导出清单、训练侧分数锁、M0 五类输出在 30 段及四段试跑的逐字节比较、逐序列和代理组总计，以及 18 例的页码和两个复核状态。

## 在原实验环境复跑

设置 `PROJECT` 为具备冻结资源的 VT-Tiny-MOT 项目根，`SOURCE` 为上述源码提交的检出，`RUN` 为新的专用输出目录。路径由实验环境提供。使用原 `redetr` Python 3.11 环境和 R4.1 预测包记录的 `python_user_base`，加载已归档的 tracking runtime。辅助检测使用项目已有 Ultralytics 框架。两套检测的训练参数、输入通道、权重和导出框架哈希见[资产清单](../assets/inventory.json)与[辅助缓存凭据](../assets/aux_manifest.json)。

```sh
I="$PROJECT/integrations"
R41="$I/vttiny_wem_r41_v1/3132e69fcca86ac5ce6d59271b2dff38454fc628/run/full"
R42="$I/vttiny_wem_r42_v1/eded63f9079734560966d3df59ba5c938c3e9ac4/run/full"
TRAIN_SPLIT="$I/botsort_plus_v0_4_motion_blur/tco_53faeccb/t23_v1/split/training_split.json"
export PYTHONUSERBASE="$(python -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["settings"]["python_user_base"])' "$R41/prediction_bundle.json")"
python -B repro/freeze.py --project "$PROJECT" --output "$RUN"
```

冻结脚本按 SHA-256 校验两套已训练权重与原预测包。红外训练目录的 `best.pt` 若已更新，先在新运行的 `assets/T/best.pt` 放入实验环境保存的第 86 轮副本，再执行冻结。RGB 对应 `assets/V/best.pt`。导出时每个进程只可见一张空闲 GPU，`GPU_V` 和 `GPU_T` 由实验环境指定。

```sh
CUDA_VISIBLE_DEVICES="$GPU_V" python -B repro/detectors/export_aux.py \
  --project "$PROJECT" --modality V --output "$RUN/aux_cache" \
  --split-file "$RUN/assets/split.json" --weight "$RUN/assets/V/best.pt" --scope all --batch 16
CUDA_VISIBLE_DEVICES="$GPU_T" python -B repro/detectors/export_aux.py \
  --project "$PROJECT" --modality T --output "$RUN/aux_cache" \
  --split-file "$RUN/assets/split.json" --weight "$RUN/assets/T/best.pt" --scope all --batch 16
CUDA_VISIBLE_DEVICES="" python -B repro/detectors/calibrate.py \
  --project "$PROJECT" --output "$RUN/calibration" --cache "$RUN/aux_cache" --split-file "$RUN/assets/split.json"
```

训练侧配准审计先对齐原生标注的确切帧键和轨迹 ID。拟合、校准、留出三组分别用于拟合、选择及验收。test ID 审计在映射锁定后读取两侧标签键，用于离线统计交集。下面将 JSON 规范化为 UTF-8 和固定缩进，便于重验哈希。

```sh
pretty_json() {
  python -B -c 'import json,sys; print(json.dumps(json.load(sys.stdin),ensure_ascii=False,allow_nan=False,indent=2))'
}
mkdir -p "$RUN/geometry"
python -B repro/geometry/audit_alignment.py \
  --annotations "$PROJECT/data/raw/VT-Tiny-MOT/annotations" --split "$TRAIN_SPLIT" \
  | pretty_json > "$RUN/geometry/training_alignment_audit.json"
python -B repro/geometry/freeze_r0_mapping.py \
  --audit "$RUN/geometry/training_alignment_audit.json" --output "$RUN/geometry"
cp "$RUN/geometry/mapping.json" "$RUN/assets/mapping.json"
python -B repro/geometry/audit_test_ids.py \
  --gt "$PROJECT/data/official_gt/GT" --test-pairs "$PROJECT/data/processed_v1/test_pairs.jsonl" \
  --mapping "$RUN/assets/mapping.json" | pretty_json > "$RUN/geometry/test_identity_keys.json"
```

先用固定的四段验收采样器，再在全量执行。预测侧使用同一 W0 流程旁路取样，离线核验读取原归档。M0 五项对账分别为 MOT、原生事件、正式状态链、W 事件和原生关联决策。

```sh
set -- DJI_0030_2 DJI_0061_2 DJI_0327_3 DJI_0339_2
CUDA_VISIBLE_DEVICES="" python -B repro/sampler/sampler.py predict \
  --source "$SOURCE" --bundle "$R41/prediction_bundle.json" --output "$RUN/m0_smoke_r41" --sequences "$@"
CUDA_VISIBLE_DEVICES="" python -B repro/sampler/sampler.py verify \
  --source "$SOURCE" --bundle "$R41/prediction_bundle.json" --output "$RUN/m0_smoke_r41" \
  --reference "$R42/BG_W0" --sequences "$@"
CUDA_VISIBLE_DEVICES="" python -B repro/sampler/sampler.py predict \
  --source "$SOURCE" --bundle "$R41/prediction_bundle.json" --output "$RUN/m0_full"
CUDA_VISIBLE_DEVICES="" python -B repro/sampler/sampler.py verify \
  --source "$SOURCE" --bundle "$R41/prediction_bundle.json" --output "$RUN/m0_full" --reference "$R42/BG_W0"
```

全量机会统计同时校验 R5-C 保存的 `Final` 官方 CLEAR 账本和 R4.2 参考 MOT 的哈希，区分全部漏检、严格身份已知的合格漏检与可离线分配候选。账本的既有路径由 `repro/opportunity.py` 固定。

```sh
CUDA_VISIBLE_DEVICES="" python -B repro/opportunity.py \
  --project "$PROJECT" --source "$SOURCE" --run "$RUN" --output "$RUN/opportunity_v2"
python -B repro/derive_private_index.py "$RUN/opportunity_v2/case_index.json" \
  --output "$RUN/opportunity_v2/priority_case_index.json"
```

## 在实验环境重建真实图卡

公开[图卡页码索引](../cases/card_index.csv)绑定原图册顺序。`REVIEW_RUN` 指本次已经锁定的原始 R0 归档。收集器校验原始汇总、私有优先索引和图像哈希。新跑的辅助清单含本次计时，字节哈希随运行变化。图卡对账使用原始归档，R0 复跑使用上节的 `RUN`。下列收集命令在可访问数据的实验主机运行。渲染需 Pillow、PyMuPDF 和 Microsoft YaHei 字体，`--fonts` 指包含 `msyh.ttc`、`msyhbd.ttc` 的字体目录。图卡复现产物继续存放在实验环境。

```sh
python -B repro/visual_review/collect.py --project "$PROJECT" --run "$REVIEW_RUN" \
  --gt-audit geometry/test_identity_keys.json --output "$RUN/review_inputs"
python -B repro/visual_review/render.py --input "$RUN/review_inputs" \
  --output "$RUN/review_cards" --fonts "$FONT_DIR"
```

收集器的公开入口直接接收实验环境路径，收集和对账规则沿用原图卡。生成位置和复核锁均为 R0。人工复核状态保持待确认。
