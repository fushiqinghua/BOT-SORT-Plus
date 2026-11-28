"""Freeze modality-specific score reliability from official training annotations."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path, PurePosixPath
import sys

import numpy as np

from export_aux import CLASSES, WEIGHTS, atomic_write, read, require, selected_scopes, sha


SCOPES = ("fit", "calibration", "holdout")
BUCKETS = ("all", "lt8", "8_to_lt16", "16_to_lt32", "ge32")
IOU_THRESHOLD = .5
ECE_BINS = 10
GT_FILES = {"00": "instances_00_train2017.json", "01": "instances_01_train2017.json"}
LABEL_POLICY = ("Class-agnostic target coverage across the seven valid category IDs. Sort detections by descending "
                "confidence and original row index. Match the highest-IoU unused valid GT at IoU >= 0.5. "
                "Unmatched detections overlapping ignored GT at IoU >= 0.5 or crowd at intersection/detector "
                "area >= 0.5 are excluded. GT boxes are clipped to native image bounds and identical valid "
                "category/box rows are deduplicated. Ignore/crowd never act as positive targets.")


def training_only(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes, Path)):
        return
    from os import fsdecode
    path = fsdecode(args[0]).replace("\\", "/").lower()
    if (("/annotations/" in path and PurePosixPath(path).name not in GT_FILES.values())
            or "/gt/" in path or "/labels/" in path or "/test2017/" in path or "/official_gt/" in path):
        raise PermissionError("Calibration may only use original COCO training annotations and selected training predictions")


def splits(lock):
    groups = {scope: selected_scopes(lock, scope) for scope in SCOPES}
    seen = [seq for value in groups.values() for seq in value]
    require(len(seen) == len(set(seen)), "Annotation calibration groups overlap")
    if "test" in lock.get("split", lock.get("splits", lock)):
        require(not set(seen) & selected_scopes(lock, "test").keys(), "Calibration groups overlap official development test")
    return groups


def gt_frames(path, sequences, plane):
    data = read(path)
    categories = dict((r["id"], r["name"]) for r in data["categories"])
    require(categories == dict(enumerate(CLASSES)), "Native COCO category IDs differ")
    by_image, frames = {}, {seq: {} for seq in sequences}
    for image in data["images"]:
        seq, modality, filename = image["file_name"].split("/")
        if seq not in sequences:
            continue
        t = int(image["frame_id"]) + 1
        require(modality == plane and t not in frames[seq] and image["id"] not in by_image
                and (image["height"], image["width"]) == (512, 640), f"Invalid native training GT frame {seq}/{t}")
        record = {"filename": filename, "valid": set(), "ignored": set(), "crowd": set(), "invalid_gt": 0}
        by_image[image["id"]] = record
        frames[seq][t] = record
    for label in data["annotations"]:
        frame = by_image.get(label["image_id"])
        if frame is None:
            continue
        category = label["category_id"]
        require(category in categories, "Unexpected training annotation class")
        x, y, w, h = map(float, label["bbox"])
        require(np.isfinite([x, y, w, h]).all(), "Nonfinite native GT box")
        box = tuple(map(float, np.clip([x, y, x + w, y + h], 0, [640, 512, 640, 512])))
        if box[0] >= box[2] or box[1] >= box[3]:
            frame["invalid_gt"] += 1
            continue
        kind = "crowd" if int(label.get("iscrowd", 0)) else "ignored" if int(label.get("ignore", 0)) else "valid"
        frame[kind].add((category, *box))
    for seq, values in frames.items():
        require(values and sorted(values) == list(range(1, len(values) + 1)), f"Incomplete official training sequence {seq}")
        for value in values.values():
            for kind in ("valid", "ignored", "crowd"):
                value[kind] = np.asarray([x[1:] for x in sorted(value[kind])], dtype=np.float64).reshape(-1, 4)
    return frames


def overlap(left, right, crowd=False):
    lo = np.maximum(left[:, None, :2], right[None, :, :2])
    hi = np.minimum(left[:, None, 2:], right[None, :, 2:])
    inter = np.maximum(hi - lo, 0).prod(axis=-1)
    left_area = (left[:, 2:] - left[:, :2]).prod(axis=1)[:, None]
    if crowd:
        return inter / left_area
    right_area = (right[:, 2:] - right[:, :2]).prod(axis=1)[None, :]
    return inter / (left_area + right_area - inter)


def outcomes(rows, gt):
    scores = np.asarray([r["score"] for r in rows], dtype=np.float64)
    boxes = np.asarray([r["xyxy"] for r in rows], dtype=np.float64).reshape(-1, 4)
    require(np.isfinite(scores).all() and np.isfinite(boxes).all() and np.all((scores >= .05) & (scores <= 1))
            and np.all(boxes[:, 2:] > boxes[:, :2]) and np.all(boxes >= 0) and np.all(boxes <= [640, 512, 640, 512]),
            "Invalid frozen auxiliary prediction rows")
    require(all(r["row_id"] == i and type(r["class_id"]) is int and r["class_id"] in range(len(CLASSES))
                for i, r in enumerate(rows)), "Auxiliary NMS row/class index differs")
    iou = overlap(boxes, gt["valid"])
    ignore = np.any(overlap(boxes, gt["ignored"]) >= IOU_THRESHOLD, axis=1)
    ignore |= np.any(overlap(boxes, gt["crowd"], crowd=True) >= IOU_THRESHOLD, axis=1)
    labels = np.zeros(len(scores), dtype=np.int8)
    unused = np.ones(len(gt["valid"]), dtype=bool)
    for index in np.argsort(-scores, kind="stable"):
        eligible = np.flatnonzero(unused & (iou[index] >= IOU_THRESHOLD))
        if len(eligible):
            j = eligible[np.argmax(iou[index, eligible])]
            unused[j] = False
            labels[index] = 1
        elif ignore[index]:
            labels[index] = -1
    active = labels >= 0
    radius = np.sqrt((boxes[:, 2:] - boxes[:, :2]).prod(axis=1))
    return np.column_stack((scores[active], labels[active], radius[active])), int((~active).sum())


def load_records(cache, modality, frames, partitions, split_sha):
    reference, weight, channels, _, plane = WEIGHTS[modality]
    base = cache / modality
    manifest = read(base / "manifest.json")
    contract = manifest["contract"]
    require(manifest["status"] == "COMPLETE" and manifest["split_sha256"] == split_sha
            and contract["schema"] == "tcmo_aux_det_v1" and contract["checkpoint_sha256"] == weight
            and contract["checkpoint_source"] == reference and contract["input_channels"] == channels
            and contract["modality"] == modality and contract["class_names"] == list(CLASSES)
            and contract["score_floor"] == .05, "Auxiliary cache checkpoint or split contract differs")
    records, receipts, population = {}, {}, {}
    for scope, sequences in partitions.items():
        stack = []
        receipts[scope] = {}
        totals = dict(frames=0, detections=0, excluded_ignored=0, valid_gt=0, invalid_gt=0)
        for seq, (_, locked_length) in sequences.items():
            entries = frames[seq]
            expected = manifest["sequences"][seq]
            path = base / (seq + ".jsonl.gz")
            receipt_path = base / (seq + ".manifest.json")
            receipt = read(receipt_path)
            identity = receipt["identity"]
            require(receipt["status"] == "COMPLETE" and identity["scope"] == expected["scope"] == scope
                    and identity["sequence"] == seq and locked_length in (None, len(entries))
                    and identity["frames"] == expected["frames"] == len(entries) and identity["contract"] == contract
                    and sha(path) == expected["data_sha256"] == receipt["data_sha256"]
                    and sha(receipt_path) == expected["manifest_sha256"], f"Auxiliary cache receipt differs for {modality}/{seq}")
            count, detections = 0, 0
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                for i, line in enumerate(stream, 1):
                    row = json.loads(line)
                    gt = entries.get(i)
                    require(gt is not None and row["sequence"] == seq and row["modality"] == modality and row["frame"] == i
                            and row["native_shape"] == [512, 640] and row.get("native_channels", channels) == channels
                            and row["source_image_relpath"] == f"data/raw/VT-Tiny-MOT/train2017/{seq}/{plane}/{gt['filename']}",
                            f"Native training data reference differs at {modality}/{seq}/{i}")
                    data, ignored = outcomes(row["detections"], gt)
                    stack.append(data)
                    count += 1
                    detections += len(row["detections"])
                    totals["excluded_ignored"] += ignored
                    totals["valid_gt"] += len(gt["valid"])
                    totals["invalid_gt"] += gt["invalid_gt"]
            require(count == len(entries) and detections == expected["detections"] == receipt["detections"],
                    f"Auxiliary cache row count differs for {modality}/{seq}")
            totals["frames"] += count
            totals["detections"] += detections
            receipts[scope][seq] = {"cache_sha256": expected["data_sha256"], "receipt_sha256": expected["manifest_sha256"]}
        records[scope] = np.concatenate(stack, axis=0)
        require(len(records[scope]) == totals["detections"] - totals["excluded_ignored"], f"Coverage mismatch in {scope}")
        population[scope] = totals
    return records, receipts, population, contract


def isotonic(data):
    scores, labels = data[:, :2].T
    require(len(scores) > 0 and {0., 1.} == set(np.unique(labels)), "Isotonic fit requires positive and negative rows")
    values, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=labels)
    blocks = []
    for end, (hits, n) in enumerate(zip(sums, counts, strict=True), 1):
        blocks.append((end, int(hits), int(n)))
        while len(blocks) > 1:
            right, left = blocks[-1], blocks[-2]
            if left[1] * right[2] <= right[1] * left[2]:
                break
            blocks[-2:] = [(right[0], left[1] + right[1], left[2] + right[2])]
    calibrated = np.empty(len(values), dtype=np.float64)
    start = 0
    for end, hits, n in blocks:
        calibrated[start:end] = hits / n
        start = end
    changed = np.diff(calibrated) != 0
    keep = np.r_[True, changed] | np.r_[changed, True]
    return values[keep], calibrated[keep]


def calibration_stats(y, prediction):
    if not len(y):
        return None, None, []
    bins = np.minimum(np.floor(prediction * ECE_BINS).astype(int), ECE_BINS - 1)
    details, ece = [], 0.
    for i in range(ECE_BINS):
        subset = bins == i
        n = int(subset.sum())
        p = float(prediction[subset].mean()) if n else None
        hit = float(y[subset].mean()) if n else None
        if n:
            ece += n * abs(p - hit) / len(y)
        details.append(dict(bin=i, left=i/ECE_BINS, right=(i+1)/ECE_BINS, n=n, mean_score=p, observed_tp_rate=hit))
    return float(np.mean((y - prediction)**2)), ece, details


def summarize(modality, scopes, knots, probabilities):
    for scope, data in scopes.items():
        sizes = np.digitize(data[:, 2], [8., 16., 32.])
        for i, bucket in enumerate(BUCKETS):
            values = data if i == 0 else data[sizes == i-1]
            scores, labels = values[:, :2].T
            estimated = np.interp(scores, knots, probabilities)
            raw_brier, raw_ece, raw_bins = calibration_stats(labels, scores)
            brier, ece, bins = calibration_stats(labels, estimated)
            yield (dict(modality=modality, scope=scope, box_size=bucket, support=len(labels), positives=int(labels.sum()),
                        raw_brier=raw_brier, raw_ece=raw_ece, isotonic_brier=brier, isotonic_ece=ece),
                   [(kind, item) for kind, data in (("raw", raw_bins), ("q", bins)) for item in data])


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def main(args):
    sys.addaudithook(training_only)
    split_sha = sha(args.split_file)
    partition = splits(read(args.split_file))
    selected = {seq for values in partition.values() for seq in values}
    metrics, bins, model, populations, inputs = [], [], {}, {}, {}
    for modality, (_, _, _, _, plane) in WEIGHTS.items():
        gt = args.project / "data/raw/VT-Tiny-MOT/annotations" / GT_FILES[plane]
        frames = gt_frames(gt, selected, plane)
        data, cache_digest, populations[modality], contract = load_records(args.cache, modality, frames, partition, split_sha)
        score, q = isotonic(data["fit"])
        model[modality] = dict(score_thresholds=score.tolist(), q_thresholds=q.tolist(),
                               interpolation="linear, clip to fitted score endpoint probabilities",
                               checkpoint_sha256=contract["checkpoint_sha256"], fit_rows=len(data["fit"]))
        inputs[modality] = dict(training_annotation_sha256=sha(gt), selected_cache=cache_digest)
        for record, records in summarize(modality, data, score, q):
            metrics.append(record)
            bins.extend({"modality": modality, "scope": record["scope"], "box_size": record["box_size"],
                         "estimator": kind, **row} for kind, row in records)
        print(f"{modality} frozen from {len(data['fit'])} fit rows / {len(score)} knots", flush=True)

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "calibration_metrics.csv", metrics)
    write_csv(out / "reliability_bins.csv", bins)
    report = ["# 辅助检测分数校准", "",
              "可见光与红外各自使用原生坐标下的官方训练标注。拟合组学习单调 isotonic 映射，校准组与留出组用于报告误差。历史分组沿用已冻结的训练代理来源组。", "",
              "每帧按置信度降序，将检测与全部有效类别的真值作一对一匹配，IoU 至少 0.5。忽略框与拥挤区域对未匹配检测的处理见锁文件。等效边长按检测框面积的平方根计算。ECE 使用 10 个固定等宽概率区间。", "",
              "| 模态 | 训练分区 | 样本 | 命中 | 原分数 Brier | 校准 Brier | 原分数 ECE | 校准 ECE |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in metrics:
        if row["box_size"] == "all":
            report.append(f"| {row['modality']} | {row['scope']} | {row['support']:,} | {row['positives']:,} | "
                          + " | ".join(f"{row[k]:.5f}" for k in ("raw_brier", "isotonic_brier", "raw_ece", "isotonic_ece")) + " |")
    report.extend(["", "[大小分层指标](calibration_metrics.csv) · [可靠性分箱](reliability_bins.csv) · [冻结映射与输入校验](calibration_lock.json)", ""])
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8", newline="\n")
    require(sha(args.split_file) == split_sha, "Calibration split changed during fitting")
    atomic_write(out / "calibration_lock.json", dict(schema="tcmo_r0_aux_calibration_v1", status="LOCKED", modalities=model,
                 fit_scope="fit", reporting_scopes=list(SCOPES), label_policy=LABEL_POLICY, iou_threshold=IOU_THRESHOLD,
                 ece_bins=ECE_BINS, detector_box_size_bins_px=[8, 16, 32], split_sha256=split_sha,
                 verified_training_inputs=inputs, population=populations,
                 output_sha256={name: sha(out / name) for name in ("calibration_metrics.csv", "reliability_bins.csv", "REPORT.md")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "output", "cache", "split-file"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
