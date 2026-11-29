"""Audit native training annotation pairs and fit a fixed T-to-V coarse map."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


FRAME_WH = (640, 512)
BIN_NAMES = ("lt8", "8_to_lt16", "16_to_lt32", "ge32")
MODELS = ("identity", "translation", "affine")
FIT_SAMPLE_PER_SEQUENCE = 600
FIT_SEED = 41
MEAN_IOU_MARGIN = 0.002
HGMT_DATA = "https://arxiv.org/html/2412.10861#S5.SS1"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return sha256(raw).hexdigest()


def clip(raw_box):
    x, y, width, height = (float(a) for a in raw_box)
    if not all(np.isfinite((x, y, width, height))) or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(FRAME_WH[0], x + width), min(FRAME_WH[1], y + height)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def read_modality(path, modality, permitted):
    raw = path.read_bytes()
    data = json.loads(raw)
    images = {}
    native_images = set()
    sequence_prefixes = set()
    counters = Counter()
    for image in data["images"]:
        parts = Path(image["file_name"]).parts
        sequence, folder, file = parts
        sequence_prefixes.add(sequence)
        if sequence not in permitted:
            continue
        require((image["width"], image["height"]) == FRAME_WH and folder == modality,
                f"Unexpected native image contract in {sequence}/{file}")
        key = sequence, image["frame_id"], image["mot_frame_id"], file
        require(key not in native_images and image["id"] not in images, f"Duplicate native frame {key}")
        native_images.add(key)
        images[image["id"]] = key
    rows, conflicting_keys, categories = {}, set(), defaultdict(set)
    for annotation in data["annotations"]:
        image = images.get(annotation["image_id"])
        if image is None:
            continue
        counters["rows"] += 1
        if annotation.get("ignore") or annotation.get("iscrowd"):
            counters["ignored_or_crowd"] += 1
            continue
        bbox = clip(annotation["bbox"])
        if bbox is None:
            counters["invalid_clipped_box"] += 1
            continue
        raw_id = annotation["track_id"]
        alias = annotation.get("tracking_id")
        cls = annotation["category_id"]
        categories[image[0], raw_id].add(cls)
        key = (*image, raw_id)
        observation = cls, alias, bbox
        if key in rows:
            counters["duplicate_annotations"] += 1
            if rows[key] != observation:
                conflicting_keys.add(key)
        else:
            rows[key] = observation
    unstable = {key for key, choices in categories.items() if len(choices) != 1}
    for key in tuple(rows):
        if key in conflicting_keys or (key[0], key[-1]) in unstable:
            del rows[key]
    counters["conflicting_duplicate_keys"] = len(conflicting_keys)
    counters["unstable_category_tracks"] = len(unstable)
    return rows, native_images, dict(counters, retained_keys=len(rows), image_frames=len(images),
                                     annotation_sha256=sha(raw), source_images=len(data["images"]),
                                     source_annotations=len(data["annotations"]), source_sequences=len(sequence_prefixes))


def audit_pairs(rgb, ir, clip_split):
    common_keys = rgb.keys() & ir.keys()
    pairs, rows = defaultdict(list), defaultdict(Counter)
    for key in rgb.keys() - ir.keys():
        rows[key[0]]["rgb_only_raw_keys"] += 1
    for key in ir.keys() - rgb.keys():
        rows[key[0]]["ir_only_raw_keys"] += 1
    for key in sorted(common_keys):
        sequence = key[0]
        rgb_cls, rgb_alias, rgb_box = rgb[key]
        ir_cls, ir_alias, ir_box = ir[key]
        rows[sequence]["same_raw_track_keys"] += 1
        if rgb_cls != ir_cls:
            rows[sequence]["class_disagreement"] += 1
            continue
        if rgb_alias != ir_alias:
            rows[sequence]["tracking_id_alias_disagreement"] += 1
        else:
            rows[sequence]["tracking_id_alias_agreement"] += 1
        if key[-1] == 0:
            rows[sequence]["track_id_zero_pairs"] += 1
        pairs[sequence].append((*ir_box, *rgb_box))
        rows[sequence]["eligible_shared_pairs"] += 1
    return {seq: np.asarray(values, dtype=np.float64) for seq, values in pairs.items()}, [
        dict(sequence=seq, partition=partition, **rows[seq]) for seq, partition in clip_split.items()]


def centers(box):
    return (box[:, :2] + box[:, 2:]) * 0.5


def fit(samples, kind):
    x = centers(samples[:, :4])
    y = centers(samples[:, 4:])
    matrix = np.eye(3)
    if kind == "translation":
        matrix[:2, 2] = np.median(y - x, axis=0)
    if kind == "affine":
        design = np.column_stack((x, np.ones(len(x))))
        weights = np.ones(len(x))
        for _ in range(8):
            solution, _, rank, _ = np.linalg.lstsq(design * weights[:, None], y * weights[:, None], rcond=None)
            require(rank == 3, "Cannot fit a full-rank affine mapping")
            error = np.linalg.norm(design @ solution - y, axis=1)
            weights = np.sqrt(np.minimum(1.0, 3.0 / np.maximum(error, 0.01)))
        matrix[:2] = solution.T
    require(np.isfinite(matrix).all() and np.linalg.det(matrix) > 0, f"Nonfinite or reflected coarse transform: {kind}")
    return matrix


def transform(boxes, matrix):
    xy1, xy2 = boxes[:, :2], boxes[:, 2:]
    corners = np.stack((xy1, np.column_stack((xy1[:, 0], xy2[:, 1])),
                        np.column_stack((xy2[:, 0], xy1[:, 1])), xy2), axis=1)
    mapped = corners @ matrix[:2, :2].T + matrix[:2, 2]
    envelope = np.column_stack((mapped.min(axis=1), mapped.max(axis=1)))
    return np.clip(envelope, 0, (*FRAME_WH, *FRAME_WH)), centers(boxes) @ matrix[:2, :2].T + matrix[:2, 2]


def iou(left, right):
    inter = np.maximum(0.0, np.minimum(left[:, 2:], right[:, 2:]) - np.maximum(left[:, :2], right[:, :2])).prod(axis=1)
    union = (left[:, 2:] - left[:, :2]).prod(axis=1) + (right[:, 2:] - right[:, :2]).prod(axis=1) - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def evidence(rows, matrix):
    source, target = rows[:, :4], rows[:, 4:]
    predicted, predicted_centers = transform(source, matrix)
    error = np.linalg.norm(predicted_centers - centers(target), axis=1)
    overlap = iou(predicted, target)
    native = iou(source, target)
    size = np.sqrt((target[:, 2:] - target[:, :2]).prod(axis=1))
    return np.column_stack((error, overlap, native, size))


def metrics(rows):
    if not len(rows):
        return {"pairs": 0}
    error, ious, identity, _ = rows.T
    return dict(pairs=len(rows), mean_iou=float(ious.mean()), iou50=float(np.mean(ious >= 0.5)),
                median_center_px=float(np.median(error)), p90_center_px=float(np.quantile(error, 0.90)),
                p95_center_px=float(np.quantile(error, 0.95)), iou50_up=int(np.sum((identity < 0.5) & (ious >= 0.5))),
                iou50_down=int(np.sum((identity >= 0.5) & (ious < 0.5))))


def summarize(pairs, eligible, mapping, matrix):
    values = {seq: evidence(pairs[seq], matrix) for seq in eligible if seq in pairs}
    per_sequence = {seq: metrics(rows) for seq, rows in values.items()}
    per_group = {group: metrics(np.vstack([rows for seq, rows in values.items() if mapping[seq] == group]))
                 for group in sorted({mapping[seq] for seq in values})}
    rows = np.vstack(list(values.values()))
    bins = np.digitize(rows[:, 3], [8, 16, 32])
    return dict(pooled=metrics(rows), sequences=len(per_sequence), groups=len(per_group),
                macro_group_mean_iou=float(np.mean([item["mean_iou"] for item in per_group.values()])),
                size={key: metrics(rows[bins == i]) for i, key in enumerate(BIN_NAMES)},
                by_sequence=per_sequence, by_proxy_group=per_group)


def audit(annotations, locked, split_sha):
    require(locked["status"] == "LOCKED" and locked["protocol_status"] == "EXPLORATORY_PROXY_GROUPING",
            "Use the original clean train-side grouping receipt")
    split = {part: info["sequences"] for part, info in locked["split"].items()}
    mapping = locked["training_sequence_to_source_video"]
    clip_split = {sequence: part for part, sequences in split.items() for sequence in sequences}
    require(set(clip_split) == set(mapping) and {part: len(sequences) for part, sequences in split.items()} ==
            {"fit": 51, "calibration": 11, "holdout": 12}, "Frozen scope does not reconcile to 74 segments")
    require(len({(part, mapping[seq]) for seq, part in clip_split.items()}) == len(set(mapping.values())),
            "Train-side proxy group crosses fitting and validation partitions")
    verified_test_overlap = set(locked["development_sequence_to_source_video"].values()) & set(mapping.values())
    require(not verified_test_overlap, "Train fitting groups overlap the official test proxy groups")
    x, rgb_images, rgb_stats = read_modality(annotations / "instances_00_train2017.json", "00", clip_split)
    y, ir_images, ir_stats = read_modality(annotations / "instances_01_train2017.json", "01", clip_split)
    require(rgb_images == ir_images, "RGB and IR synchronized native train frame sets differ")
    pairs, identity = audit_pairs(x, y, clip_split)
    rng = np.random.default_rng(FIT_SEED)
    training = [pairs[seq][rng.choice(len(pairs[seq]), min(FIT_SAMPLE_PER_SEQUENCE, len(pairs[seq])), replace=False)]
                for seq in sorted(split["fit"]) if seq in pairs]
    fit_n = sum(map(len, training))
    sample = np.vstack(training)
    matrices = {model: fit(sample, model) for model in MODELS}
    calibration = {model: summarize(pairs, split["calibration"], mapping, T) for model, T in matrices.items()}
    scores = {model: calibration[model]["macro_group_mean_iou"] for model in MODELS}
    chosen = next(model for model in MODELS if scores[model] >= max(scores.values()) - MEAN_IOU_MARGIN)
    # Holdout is only read for reporting once the production candidate is selected.
    holdout = {model: summarize(pairs, split["holdout"], mapping, matrices[model])
               for model in dict.fromkeys(("identity", chosen))}
    fit_stats = summarize(pairs, split["fit"], mapping, matrices[chosen])
    return dict(schema="tcmo_r0_training_alignment_audit_v1", status="COMPLETE_TRAIN_ONLY_DIAGNOSTIC",
                direction="IR_TO_RGB", source="T", target="V", frame_wh=FRAME_WH,
                frame_key="sequence, zero-based frame_id, mot_frame_id, filename", raw_id_key="track_id",
                pairing_policy="strict synchronized frame + raw track ID + native same class; overlapping boxes are not used to select a pair",
                split_sha256=split_sha, unlocked_source_video_truth=False,
                split={name: {"clips": names, "proxy_groups": len({mapping[seq] for seq in names})} for name, names in split.items()},
                excluded_indexed_training_sequences=locked["excluded_indexed_training_sequences"],
                excluded_unindexed_training_sequences=locked["excluded_unindexed_training_sequences"],
                development_gt_read=False, dataset_coarse_alignment_evidence=HGMT_DATA, modality_counts={"rgb": rgb_stats, "ir": ir_stats},
                pairing=identity, fit_n_after_cap=fit_n, per_sequence_fit_cap=FIT_SAMPLE_PER_SEQUENCE,
                candidate_models={name: value.tolist() for name, value in matrices.items()},
                selection=dict(chosen=chosen, metric="macro proxy-group mean bbox IoU", simple_within=MEAN_IOU_MARGIN,
                               scores=scores, heldout_used_for_choice=False), fit=fit_stats, calibration=calibration, holdout=holdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    args = parser.parse_args()
    content = args.split.read_bytes()
    print(json.dumps(audit(args.annotations, json.loads(content), sha(content)), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
