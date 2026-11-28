"""Recombine the fixed R5-B TrackEval sequence results and verify major exclusions."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time


COMMIT = "6451312bf8c96d66291cf3a850d9f1770998331c"
R5B_VERSION = "edc7f3bdb5c33e33"
ARMS = ("BG_R_low10", "BG_R_low075", "BG_R_low05", "Final")
SCORE_KEYS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "FP", "FN", "IDSW")
COUNTS = {"FP", "FN", "IDSW"}
LARGEST = "DJI_0327_3"
W_CASES = (LARGEST, "DJI_0339_2", "DJI_0181_3")
G_CASES = ("DJI_0109_1", "DJI_0173_2", "DJI_0030_2")
OFFICIAL_FILES = {
    "plan.json": "eabcf575bdc811896205a76da0461633fb3ecf4f08e4f4c189ba3f171e4484b6",
    "complete.json": "c2dcd7687ea7205adad62464320eb0f8311e790f527879a5e2aa9873e8937df3",
    "metrics/evaluation_audit.json": "105478b94df64e0c2f1efd57ac598bef28107d7a574e6bc60841505ea1aeac9c",
    "metrics/summary.json": "6fe207552e8d7b52d140489cd0035e3cd7562139c2eb3e7385aef5a6d5aaeec1",
    "metrics/BG_R_low10/object_detailed.csv": "bca9b430a68b28efeb568a2c8c889d10102e1027b1cb8ad8c3c92e61d830a0fa",
    "metrics/BG_R_low075/object_detailed.csv": "f25ddaf31372a5c81afb16fecbf7e03ccd4f5a93352a075ff9334e9fb9926958",
    "metrics/BG_R_low05/object_detailed.csv": "7a2f47e7333c8f4489b9a01a3d421eb308027f4f92a63043d9f395411785619c",
    "metrics/Final/object_detailed.csv": "19db23322489134b9fc0e932da6853533200f0141aa1949ac6bd968ebdb18b3d",
}
SOURCE_FILES = {
    "docs/botsort_plus/thesis_r5/EXPERIMENT_PLAN.md": "58403de69d683af65167c3f8310c86fbc6557790f1944be2e6b1eafadb3f4c38",
    "tools/evaluate_vttiny.py": "009c44531c4087e433a0a87c7ddc613c329ad37fd3c58cd3a4fae10f7b096de1",
    "tools/evaluate_botsort_plus.py": "bd4b03c8ca2218b81b046019c3442f5b439bd153aba2abd153b81ba8eb35755d",
    "tools/vttiny_tracking_common.py": "72d930d2718f5fbcceca4e5535d90424e48781082d4e8075dffb2894845b23e5",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assert_files(root, entries):
    for name, expected in entries.items():
        if digest(root / name) != expected:
            raise ValueError(f"Frozen input differs: {root / name}")


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_grouping(path, lengths):
    evidence = read(path)
    status, mapping = evidence["status"], evidence["mapping"]
    if status == "UNVERIFIED" and not mapping:
        return evidence
    if (status != "VERIFIED" or set(mapping) != set(lengths) or not evidence.get("evidence")
            or not all(isinstance(v, str) and v for v in mapping.values()) or len(set(mapping.values())) < 2):
        raise ValueError("A documented mother-video mapping must cover the official scope")
    return evidence


def subsets(lengths, grouping):
    yield "full", "reference", ()
    yield "exclude_largest_gt", "named_exclusion", (LARGEST,)
    yield "exclude_named_cases", "named_exclusion", (*W_CASES, *G_CASES)
    yield "exclude_w_cases", "named_exclusion", W_CASES
    for seq in lengths:
        yield f"leave_one_{seq}", "leave_one_sequence", (seq,)
    if grouping["status"] == "VERIFIED":
        for group in sorted(set(grouping["mapping"].values())):
            excluded = tuple(seq for seq, value in grouping["mapping"].items() if value == group)
            yield f"leave_one_source_{group}", "leave_one_source_video", excluded


def crosscheck(output, view, ground_truth, scenarios, lengths):
    import evaluate_vttiny

    checked = {}
    for subset in scenarios:
        if subset["kind"] != "named_exclusion":
            continue
        name = subset["name"]
        included = {s: lengths[s] for s in subset["included_sequences"]}
        scorer_output = output / "direct_trackeval" / name
        scorer_output.mkdir(parents=True)
        result = evaluate_vttiny.evaluate("rgb", "test", view / "trackers", list(ARMS), scorer_output,
                                          seqs=included, gt_folder=ground_truth)
        combined = {row["tracker"]: row for row in result["results"] if row["sequence"] == "COMBINED_SEQ"}
        if set(combined) != set(ARMS):
            raise ValueError(f"Direct TrackEval did not include every arm: {name}")
        for arm in ARMS:
            for metric in SCORE_KEYS:
                direct = combined[arm][metric]
                rebuilt = subset["metrics"][arm][metric]
                same = direct == rebuilt if metric in COUNTS else math.isclose(direct, rebuilt, rel_tol=0, abs_tol=1e-9)
                if not same:
                    raise ValueError(f"Direct and regrouped TrackEval differ: {name}/{arm}/{metric} {direct} != {rebuilt}")
        checked[name] = dict(arms=len(ARMS), sequences=len(included), metrics=list(SCORE_KEYS),
                             summary_sha256=digest(scorer_output / "summary.json"))
        print(f"DIRECT PARITY {name} {len(included)} sequences", flush=True)
    return checked


def run(args):
    r5b = args.integrations / "vttiny_thesis_r5b_v1" / COMMIT / R5B_VERSION
    source, run_root = r5b / "source", r5b / "run"
    assert_files(source, SOURCE_FILES)
    assert_files(run_root, OFFICIAL_FILES)
    sys.path.insert(0, str(source))
    sys.path.insert(1, str(source / "tools"))
    from aggregate import Aggregator
    from tools.evaluate_botsort_plus import validate_gt, validate_runs, verify_trackeval

    done = read(run_root / "complete.json")
    audit = read(run_root / "metrics/evaluation_audit.json")
    plan = read(run_root / "plan.json")
    lengths = plan["lengths"]
    grouping = load_grouping(args.grouping, lengths)
    if (done["status"] != "R5B_THRESHOLD_COMPLETE" or tuple(done["arms"]) != ARMS
            or done["metric_sha256"] != audit["summary_sha256"] or len(lengths) != 30
            or sum(lengths.values()) != 12590 or not set((*W_CASES, *G_CASES)) <= lengths.keys()):
        raise ValueError("Frozen R5-B metrics or scope differ")
    view = run_root / "eval_input"
    ground_truth = Path(audit["ground_truth"]["root"])
    trackeval = Path(audit["evaluator"]["root"])
    if validate_runs(view, list(ARMS)) != audit["validation"] or validate_gt(ground_truth, lengths) != audit["ground_truth"]:
        raise ValueError("Fixed predictions or RGB GT differ from R5-B validation")
    evaluator = verify_trackeval(trackeval, source)
    if evaluator != audit["evaluator"] or evaluator["commit"] != plan["trackeval_commit"]:
        raise ValueError("TrackEval verification differs from R5-B")
    os.environ["TRACKEVAL_ROOT"] = str(trackeval.resolve())
    engine = Aggregator(run_root / "metrics", trackeval, lengths, ARMS)
    gt_by_sequence = {seq: engine.combine(ARMS[0], [seq])["GT_Dets"] for seq in lengths}
    if sum(gt_by_sequence.values()) != 179772 or max(gt_by_sequence, key=gt_by_sequence.__getitem__) != LARGEST:
        raise ValueError("Largest GT sequence or official GT total differs")
    scenarios = []
    for name, kind, removed in subsets(lengths, grouping):
        excluded = set(removed)
        included = [seq for seq in lengths if seq not in excluded]
        pooled = engine.combine_all(included)
        frames = sum(lengths[s] for s in included)
        gts = sum(gt_by_sequence[s] for s in included)
        if any(row["input_frames"] != frames or row["GT_Dets"] != gts for row in pooled.values()):
            raise ValueError(f"Wrong pooled frame or GT count: {name}")
        scenarios.append(dict(name=name, kind=kind, excluded_sequences=list(removed), included_sequences=included,
                              input_frames=frames, gt_instances=gts, metrics=pooled))
    print(f"RECOMBINED {len(scenarios)} scenarios with pinned TrackEval", flush=True)
    if scenarios[1]["metrics"] != scenarios[4 + list(lengths).index(LARGEST)]["metrics"]:
        raise ValueError("Largest-GT exclusion and its leave-one result disagree")
    output = args.output.with_name(f"{args.output.name}.working.{time.time_ns()}")
    output.mkdir(parents=True)
    checked = crosscheck(output, view, ground_truth, scenarios, lengths)
    write(output / "sensitivity.json", dict(schema="r5d_sensitivity_v1", status="COMPLETE", source_commit=COMMIT,
          trackeval_commit=evaluator["commit"], reference=ARMS[0], sequences=lengths, gt_by_sequence=gt_by_sequence,
          grouping=grouping, named_case_scope=dict(W=W_CASES, G=G_CASES), scenarios=scenarios,
          predictions_reused=True, aggregation="Pinned TrackEval combine_sequences of full precision sequence records",
          direct_parity=checked))
    write(output / "complete.json", dict(status="R5D_SENSITIVITY_COMPLETE", source_commit=COMMIT,
          trackeval_commit=evaluator["commit"], sequences=len(lengths), scenarios=len(scenarios),
          mother_video_status=grouping["status"], sensitivity_sha256=digest(output / "sensitivity.json"),
          inputs_sha256=OFFICIAL_FILES, source_sha256=SOURCE_FILES, grouping_review_sha256=digest(args.grouping),
          direct_parity=checked))
    output.rename(args.output)
    print("R5D_SENSITIVITY_COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrations", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--grouping", required=True, type=Path)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
