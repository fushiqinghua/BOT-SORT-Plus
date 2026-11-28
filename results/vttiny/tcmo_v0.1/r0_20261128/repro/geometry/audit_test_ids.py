"""Audit official RGB/IR GT keys after the R0 mapping has been frozen."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def paired_frames(index):
    groups = defaultdict(set)
    with index.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            seq, frame = row["sequence"], row["frame"]
            require(row["official_split"] == "test" and frame not in groups[seq], f"Bad test frame key {seq}/{frame}")
            groups[seq].add(frame)
    require(len(groups) == 30 and sum(map(len, groups.values())) == 12590, "Unexpected official test frame scope")
    require(all(frames == set(range(1, len(frames) + 1)) for frames in groups.values()), "Official test frame index has gaps")
    return dict(groups)


def label_keys(path, frames):
    raw = path.read_bytes()
    keys = {}
    invalid, duplicate = 0, 0
    for line in raw.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields = line.split(",")
        require(len(fields) >= 8, f"Unexpected official GT row format {path.parent.parent.name}")
        frame, gid, valid, category = (float(fields[i]) for i in (0, 1, 6, 7))
        require(all(v.is_integer() for v in (frame, gid, valid, category)) and frame in frames,
                f"Invalid official GT key {path.parent.parent.name}/{frame}/{gid}")
        if valid == 0:
            invalid += 1
            continue
        key = int(frame), int(gid)
        if key in keys:
            duplicate += 1
            require(keys[key] == category, f"Contradictory duplicate class key {path.parent.parent.name}/{key}")
        keys[key] = int(category)
    return keys, dict(gt_sha256=sha256(raw).hexdigest(), eligible_unique=len(keys), ignore_flag_zero=invalid,
                      duplicate_same_class=duplicate, categories=Counter(keys.values()))


def audit(gt, test_pairs, model_sha):
    frames = paired_frames(test_pairs)
    roots = {key: gt / folder / "test" for key, folder in (("rgb", "GT_00"), ("ir", "GT_01"))}
    for mode, root in roots.items():
        names = {p.name for p in root.iterdir() if p.is_dir()}
        require(names == set(frames), f"Official test GT sequence set differs for {mode}")
    results = []
    measures = Counter()
    for seq, group in sorted(frames.items()):
        labels, side = {}, {}
        for mode, root in roots.items():
            labels[mode], side[mode] = label_keys(root / seq / "gt/gt.txt", group)
        pair = labels["rgb"].keys() & labels["ir"].keys()
        row = dict(common_id_keys=len(pair), same_category_keys=sum(labels["rgb"][key] == labels["ir"][key] for key in pair),
                   rgb_gt_id_zero_keys=sum(key[-1] == 0 for key in labels["rgb"]),
                   ir_gt_id_zero_keys=sum(key[-1] == 0 for key in labels["ir"]),
                   common_gt_id_zero_keys=sum(key[-1] == 0 for key in pair),
                   rgb_only_keys=len(labels["rgb"]) - len(pair), ir_only_keys=len(labels["ir"]) - len(pair),
                   rgb_eligible=len(labels["rgb"]), ir_eligible=len(labels["ir"]))
        measures.update(row)
        results.append(dict(sequence=seq, frames=len(group), **row, per_modality=side))
    return dict(schema="tcmo_r0_official_test_gt_identity_audit_v1", status="COMPLETE_KEYS_ONLY", mapped_coordinates_used=False,
                used_for_mapping_selection_or_fit=False, frozen_mapping_sha256=model_sha, official_input_frames=12590,
                key="sequence, 1-based MOT frame, native tracking ID, category checked separately; flag-zero rows excluded",
                overall=measures, by_sequence=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--test-pairs", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    args = parser.parse_args()
    raw = args.mapping.read_bytes()
    require(json.loads(raw)["status"] == "COARSE_R0_ONLY", "Freeze the R0-only mapping first")
    print(json.dumps(audit(args.gt, args.test_pairs, sha256(raw).hexdigest()), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
