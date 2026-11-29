"""R6-Extended: fail-closed, evaluation-only reuse of archived VT-Tiny-MOT tracks.

Run from the paper_writing checkout with the original private R5/R6 environment.
Never starts inference or rewrites any frozen evidence. Python >= 3.11.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "paper_writing/experiments/r6_extended/protocol.json"
R6 = "results/vttiny/thesis-finalization/r6/"
HIST = "results/vttiny/yolo11m_rgb_rgbt/rgbt/"
SELECTION = "results/vttiny/rgb_reid_calibration/selection.json"
METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "FP", "FN", "IDSW")
COUNTS = ("FP", "FN", "IDSW")
PUBLIC = ("bytetrack", "ocsort", "botsort_no_reid", "native")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sha(path, expected):
    require(sha(path) == expected, f"SHA256 mismatch: {path}")
    return expected


def blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def verify_blob(path, expected, expected_bytes=None):
    """Allow only mechanical CRLF/LF conversion when matching a Git snapshot.

    Raw-byte timing and R6 prediction SHA256 checks remain mandatory, even
    when the Git checkout itself has undergone line-ending conversion.
    """
    data = Path(path).read_bytes()
    if blob(data) == expected:
        require(expected_bytes is None or len(data) == expected_bytes,
                f"Git blob byte count mismatch: {path}")
        return "raw"
    lf = data.replace(b"\r\n", b"\n")
    for label, candidate in (("lf", lf), ("crlf", lf.replace(b"\n", b"\r\n"))):
        if blob(candidate) == expected:
            require(expected_bytes is None or len(candidate) == expected_bytes,
                    f"Git blob byte count mismatch: {path}")
            return label
    raise ValueError(f"Frozen Git blob mismatch: {path}")


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def index_summary(summary, arms, lengths, *, exact_arms=True):
    require(summary.get("status") == "PASS"
            and summary.get("modality_reference") == "rgb"
            and summary.get("split") == "test",
            "Expected PASS / RGB / official test summary")
    if exact_arms:
        require({r["tracker"] for r in summary["results"]} == set(arms),
                "Unexpected tracker set in summary")
    index = {}
    for row in summary["results"]:
        if row["tracker"] not in arms:
            continue
        key = (row["tracker"], row["sequence"])
        require(key not in index, f"Duplicate metric row: {key}")
        for field in METRICS:
            value = row.get(field)
            require(isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value), f"Missing/nonfinite {key}/{field}")
            if field in COUNTS:
                require(value >= 0 and int(value) == value, f"Noninteger count {key}/{field}")
        index[key] = {field: row[field] for field in METRICS}
    expected = {(arm, seq) for arm in arms for seq in (*lengths, "COMBINED_SEQ")}
    require(set(index) == expected, "Missing or extra tracker/sequence rows")
    for arm in arms:
        for field in COUNTS:
            require(sum(index[arm, seq][field] for seq in lengths)
                    == index[arm, "COMBINED_SEQ"][field], f"Nonadditive count {arm}/{field}")
    return index


def compare(actual, expected, tol):
    require(set(actual) == set(expected), "Metric keys differ")
    diffs = []
    for key, old in expected.items():
        for field in METRICS:
            new = actual[key][field]
            equal = (new == old[field] if field in COUNTS else
                     math.isclose(new, old[field], rel_tol=0.0, abs_tol=tol))
            if not equal:
                diffs.append(dict(arm=key[0], sequence=key[1], metric=field,
                                  expected=old[field], actual=new, delta=new-old[field]))
    return diffs


def safe_output(path, protected):
    """Never create an output inside an input archive, or overwrite one."""
    path = path.resolve()
    require(not path.exists(), f"Output already exists: {path}; use a fresh run name")
    for p in protected:
        p = p.resolve()
        require(not path.is_relative_to(p) and not p.is_relative_to(path),
                f"Output overlaps protected archive: {p}")
    return path


def reference(plan, relative):
    path = ROOT / relative
    verify_blob(path, plan["reference_blobs"][relative])
    return read(path)


def setup(args, plan):
    """Locate the same private frozen source and official audit as R6."""
    b = (args.integrations / "vttiny_thesis_r5b_v1" / plan["source_commit"]
         / "edc7f3bdb5c33e33")
    source = (args.source or b / "source").resolve()
    original = (args.original or args.integrations.parent
                / "outputs/yolo11m_rgb_rgbt_mot_test_v1/rgbt").resolve()
    audit_file = b / "run/metrics/evaluation_audit.json"
    verify_sha(audit_file, plan["r5b_audit_sha256"])
    audit = read(audit_file)
    gt = (args.gt_root or Path(audit["ground_truth"]["root"])).resolve()
    trackeval = (args.trackeval_root or Path(audit["evaluator"]["root"])).resolve()
    for rel, digest in plan["frozen_source_blobs"].items():
        verify_blob(source / rel, digest)
    # Set before importing the original evaluator; never let it auto-install.
    require((trackeval / "trackeval/__init__.py").is_file(), "Missing frozen TrackEval")
    os.environ["TRACKEVAL_ROOT"] = str(trackeval)
    os.environ.setdefault("VTTINY_ROOT", str(args.integrations.parent.resolve()))
    sys.path[:0] = [str(source), str(source / "tools")]
    return b, source, original, audit, gt, trackeval


def preflight(args, plan, receipt):
    from importlib import import_module

    r6 = reference(plan, R6 + "protocol.json")
    r6_summary = reference(plan, R6 + "metrics/summary.json")
    reference(plan, R6 + "score_complete.json")
    historical = reference(plan, HIST + "metrics/summary.json")
    raw_hashes = reference(plan, HIST + "original_detection_sha256.json")
    encoder = reference(plan, HIST + "reid_encoder.json")
    selection = reference(plan, SELECTION)
    lengths = plan["lengths"]
    arms = plan["r6_arms"] + plan["extra_arms"]
    require(len(arms) == 12 and len(set(arms)) == 12
            and len(lengths) == 30 and sum(lengths.values()) == 12590,
            "Frozen experiment scope differs")
    require(r6["lengths"] == lengths and r6["source_commit"] == plan["source_commit"]
            and r6["trackeval_commit"] == plan["trackeval_commit"]
            and set(r6["methods"]) == set(plan["r6_arms"]),
            "Published R6 protocol mismatch")
    require(selection["evaluation_status"] == "TEST_SET_SELECTED_AND_TEST_SET_THRESHOLD_TUNED_NOT_HELD_OUT",
            "Historical selection provenance missing")
    require(encoder["sha256"] == r6["rgb_encoder_sha256"], "Historical ReID identity differs")
    expected = index_summary(r6_summary, plan["r6_arms"], lengths)
    expected.update(index_summary(historical, plan["extra_arms"], lengths, exact_arms=False))
    # Additional 4 historical common arms must match original R6 as a cross-check.
    old_public = index_summary(historical, ["bytetrack", "ocsort", "botsort_no_reid",
                                            "botsort_reid"], lengths, exact_arms=False)
    common = {(("native" if a == "botsort_reid" else a), s): row
              for (a, s), row in old_public.items()}
    require(not compare({k: expected[k] for k in common}, common, plan["tolerance_pp"]),
            "Historical public control metrics differ from R6")
    receipt["checks"]["published_references"] = "PASS"
    b, source, original, audit, gt, trackeval = setup(args, plan)
    protected = [b, source, original, gt, trackeval, ROOT / "results"]
    if args.r6_run:
        protected.append(args.r6_run)
    safe_output(args.output, protected)
    checker = import_module("tools.evaluate_botsort_plus")
    io = import_module("botsort_plus.io")
    for module, rel in ((checker, "tools/evaluate_botsort_plus.py"),
                        (io, "botsort_plus/io.py")):
        require(Path(module.__file__).resolve() == (source / rel).resolve(),
                f"Unexpected import source: {module.__file__}")
    eval_proof = checker.verify_trackeval(trackeval, source)
    require(eval_proof["commit"] == plan["trackeval_commit"] == audit["evaluator"]["commit"],
            "TrackEval commit differs")
    # The approved source hash values must agree even after a machine relocation
    # or the permitted mechanical source line-ending conversion.
    recorded = audit["evaluator"]["source_files"]
    require({k: v["expected_sha256"] for k, v in eval_proof["source_files"].items()}
            == {k: v["expected_sha256"] for k, v in recorded.items()},
            "TrackEval source fingerprints differ from R5-B")
    gt_proof = checker.validate_gt(gt, lengths)
    require(gt_proof["sha256"] == r6["official_gt_sha256"]
            == audit["ground_truth"]["sha256"], "Official GT bytes differ")
    receipt["checks"]["official_gt"] = {"status": "PASS", "sha256": gt_proof["sha256"]}
    receipt["checks"]["evaluator"] = {k: v for k, v in eval_proof.items() if k != "root"}

    # Exact original protocol (not the path-redacted publication copy).
    protocol_path = original / "protocol.json"
    verify_sha(protocol_path, plan["original_protocol_sha256"])
    p = read(protocol_path)
    require(p["detector_mode"] == "rgbt" and p["reference"] == "RGB"
            and p["frames"] == 12590 and p["fps"] == 15
            and p["detector"] == r6["detector"]
            and p["weight_sha256"] == r6["detector_sha256"]
            and p["reid_sha256"] == r6["rgb_encoder_sha256"]
            and {s: len(v) for s, v in p["sequences"].items()} == lengths,
            "Historical protocol does not match R6")
    for arm in plan["extra_arms"]:
        require(p["trackers"][arm] == plan["extra_parameters"][arm]
                == selection["selected"][arm]["tracker_config"],
                f"Historical selected parameters differ: {arm}")
    for arm in PUBLIC:
        key = "botsort_reid" if arm == "native" else arm
        require(p["trackers"][key] == r6["methods"][arm]["parameters"],
                f"Public R6 control parameters differ: {arm}")
    receipt["checks"]["original_protocol"] = {"status": "PASS", "sha256": sha(protocol_path)}
    # Verify model files if still present; no checkpoint loading or inference.
    weights = {}
    for name, digest in (("rgb_best.pt", p["weight_sha256"]), ("clip_veri.pt", p["reid_sha256"])):
        path = original / "weights" / name
        weights[name] = ("verified" if path.is_file() and verify_sha(path, digest)
                         else "not present; archived protocol/cache identity used")
    receipt["checks"]["weight_files"] = weights
    # Raw and path-independent row fingerprints prove detector equivalence.
    # Feature metadata/bytes and cached row order prove archived RGB inputs.
    import numpy as np
    cache_proof = {}
    for seq, count in lengths.items():
        raw = original / "detections" / (seq + ".json")
        raw_sha = verify_sha(raw, raw_hashes[raw.name])
        cache = io.read_detection_cache(raw)
        fingerprint = io.detection_fingerprint(cache)
        require(fingerprint == r6["detection_fingerprints"][seq]
                and cache["model_sha256"] == p["weight_sha256"]
                and len(cache["frames"]) == count,
                f"Detector row identity differs: {seq}")
        require([row["frame"] for row in p["sequences"][seq]] == list(range(1, count+1)),
                f"Original protocol frame order differs: {seq}")
        feature = original / "embeddings" / (seq + ".npz")
        meta = read(feature.with_suffix(".json"))
        require(meta["detection_sha256"] == raw_sha and meta["reid_sha256"] == p["reid_sha256"],
                f"RGB embedding provenance differs: {seq}")
        feature_sha = verify_sha(feature, meta["features_sha256"])
        with np.load(feature, allow_pickle=False) as emb:
            require(np.array_equal(emb["frame_ids"], np.arange(1, count+1)),
                    f"Embedding frame IDs differ: {seq}")
            offsets, indices, features = emb["offsets"], emb["indices"], emb["features"]
            require(offsets.shape == (count+1,) and offsets[0] == 0
                    and np.all(offsets[1:] >= offsets[:-1])
                    and offsets[-1] == len(indices) == len(features)
                    and features.ndim == 2 and features.shape[1] == 1280
                    and np.isfinite(features).all(), f"Invalid embedding cache: {seq}")
            for i, row in enumerate(cache["frames"]):
                det = np.asarray(row["detections"], dtype=np.float32).reshape(-1, 6)
                require(np.array_equal(indices[offsets[i]:offsets[i+1]],
                                       np.flatnonzero(det[:, 4] > .5)),
                        f"Embedding/detector row alignment differs: {seq}/{i+1}")
        cache_proof[seq] = {"detection_sha256": raw_sha, "fingerprint": fingerprint,
                            "feature_sha256": feature_sha, "frames": count}
    receipt["checks"]["caches"] = cache_proof

    # R6 already pins the 8 existing groups' raw MOT hashes. No need to rerun
    # R6 first: take its local output if supplied, else the original archives.
    if args.r6_run:
        local = args.r6_run.resolve()
        marker = read(local / "score_complete.json")
        require(marker["status"] == "R6_TRACK_EVAL_COMPLETE"
                and set(marker["arms"]) == set(plan["r6_arms"])
                and marker["metric_rows"] == 248, "Local R6 marker differs")
        verify_sha(local / "protocol.json", marker["protocol_sha256"])
        verify_sha(local / "metrics/summary.json", marker["metrics_sha256"])
        require(read(local / "protocol.json") == r6, "Local R6 protocol differs from published R6")
        local_expected = index_summary(read(local / "metrics/summary.json"),
                                       plan["r6_arms"], lengths)
        require(not compare(local_expected, {k: expected[k] for k in local_expected},
                            plan["tolerance_pp"]), "Local R6 metrics differ")
    sources, predictions, issues = {}, {}, []
    for arm in arms:
        predictions[arm] = {}
        for seq, count in lengths.items():
            try:
                if arm in plan["extra_arms"]:
                    path = original / "trackers" / arm / "data" / (seq + ".txt")
                    timing = read(original / "timing" / arm / (seq + ".json"))
                    require(timing["tracker"] == arm and timing["sequence"] == seq
                            and timing["frames"] == count, f"Historical timing mismatch: {arm}/{seq}")
                    digest = verify_sha(path, timing["prediction_sha256"])
                    frozen = plan["historical_mot"][arm][seq]
                    eol = verify_blob(path, frozen["git_blob"], frozen["bytes"])
                    mot = checker._check_mot(path, count)
                    require(mot["rows"] == timing["rows"] == len(path.read_bytes().splitlines()),
                            f"Historical timing row count mismatch: {arm}/{seq}")
                    proof = {"sha256": digest, "git_blob": frozen["git_blob"],
                             "git_match": eol, "timing_sha256": sha(original / "timing" / arm / (seq + ".json")),
                             "rows": mot["rows"], "source": "verified historical RGB-T MOT"}
                else:
                    if args.r6_run:
                        path = args.r6_run / "trackers" / arm / "data" / (seq + ".txt")
                    elif arm in PUBLIC:
                        key = "botsort_reid" if arm == "native" else arm
                        path = original / "trackers" / key / "data" / (seq + ".txt")
                    else:
                        path = b / "run/eval_input/trackers" / arm / "data" / (seq + ".txt")
                    digest = verify_sha(path, r6["predictions"][arm][seq])
                    mot = checker._check_mot(path, count)
                    proof = {"sha256": digest, "rows": mot["rows"], "source": "R6 frozen MOT"}
                sources[arm, seq] = path
                predictions[arm][seq] = proof
            except Exception as exc:
                issues.append({"arm": arm, "sequence": seq, "error": str(exc)})
    receipt["checks"]["predictions"] = predictions
    receipt["issues"] = issues
    require(not issues, f"{len(issues)} prediction checks failed; see preflight receipt")
    require(len(sources) == plan["expected_mot_files"], "Wrong number of verified trajectories")
    receipt["status"] = "PREFLIGHT_PASS"
    receipt["scope"] = plan["scope"]
    receipt["counts"] = {"arms": len(arms), "sequences": len(lengths),
                         "input_frames_per_arm": sum(lengths.values()), "mot_files": len(sources),
                         "metric_rows_expected": len(expected)}
    receipt["historical_parameters"] = plan["extra_parameters"]
    receipt["prediction_provenance_note"] = (
        "Archived protocol/timing/MOT/cache identity verified; historical tracker binaries "
        "were not replayed. Prior official-test parameter selection is not undone.")
    return r6, expected, sources, predictions, gt, source


def table_rows(plan, r6, actual):
    ref = actual["native", "COMBINED_SEQ"]
    rows = []
    for arm in plan["r6_arms"] + plan["extra_arms"]:
        extra = arm in plan["extra_arms"]
        method = plan["extra_method_notes"][arm] if extra else r6["methods"][arm]
        metrics = actual[arm, "COMBINED_SEQ"]
        rows.append({
            "arm": arm, "display_name": method["label"] if extra else method["display_name"],
            "source": "historical RGB-T, unified re-evaluation" if extra else "R6 frozen control, re-evaluated",
            "status": "VERIFIED_REEVALUATED",
            "reid": "Frozen RGB CLIP-VeRi" if extra else method["reid"],
            "gmc": method["gmc"],
            "implementation": method["implementation"] if extra else method["version"],
            "parameters": json.dumps(plan["extra_parameters"][arm] if extra else method["parameters"],
                                     ensure_ascii=False, sort_keys=True),
            "test_selection_note": "historical official-test calibration; not held out" if extra
                                   else "official test used during development; not held out",
            "sequences": 30, "input_frames": 12590, **metrics,
            **{"delta_" + field: metrics[field] - ref[field] for field in METRICS},
        })
    return rows


def write_csv(path, rows):
    require(bool(rows), f"Empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(work, plan, r6, actual):
    rows = table_rows(plan, r6, actual)
    by_arm = {r["arm"]: r for r in rows}
    report_dir = work / "report"
    write_csv(report_dir / "t4_extended_all12.csv", rows)
    main = [by_arm[a] for a in plan["main_arms"]]
    threshold = [by_arm[a] for a in plan["threshold_arms"]]
    write_csv(report_dir / "t4_extended_main9.csv", main)
    write_csv(report_dir / "threshold_controls4.csv", threshold)
    write_csv(report_dir / "t4_extended_per_sequence.csv",
              [dict(arm=a, sequence=s, **row) for (a, s), row in sorted(actual.items())])
    pairwise = []
    for arm in plan["main_arms"]:
        if arm == "Final":
            continue
        base = actual[arm, "COMBINED_SEQ"]
        final = actual["Final", "COMBINED_SEQ"]
        pairwise.append(dict(reference=arm, method="Final",
                             **{"delta_" + k: final[k] - base[k] for k in METRICS}))
    write_csv(report_dir / "final_pairwise.csv", pairwise)
    def md_table(group):
        lines = ["| Method | " + " | ".join(METRICS) + " |",
                 "|---|" + "---:|" * len(METRICS)]
        for row in group:
            vals = [str(int(row[k])) if k in COUNTS else f"{row[k]:.4f}" for k in METRICS]
            lines.append("| " + str(row["display_name"]) + " | " + " | ".join(vals) + " |")
        return "\n".join(lines)
    (report_dir / "REPORT.md").write_text(
        "# R6-Extended: verified unified re-evaluation\n\n"
        "Twelve archived methods, 30 official RGB test sequences, 12590 input frames per arm. "
        "Same frozen RGB-T detector rows, RGB ReID contract, GT and TrackEval source as R6. "
        "All 372 full-precision rows checked against historical metrics. "
        "No tracking inference or retuning performed. The official test split was used "
        "for development and historical parameter selection; this is not a held-out or SOTA claim.\n\n"
        "## Main comparison: eight baseline configurations and Final\n\n" + md_table(main)
        + "\n\n## Threshold controls (separate from baseline ranking)\n\n" + md_table(threshold)
        + "\n\nSee CSVs for full precision, parameters, provenance and Final pairwise deltas. "
        "StrongSORT is online only; ImprAsso uses the archived legacy adapter. "
        "Interpret FP, FN, IDSW and MOTA as well as HOTA/IDF1. "
        "Do not combine threshold controls with the main ranking or infer statistical significance.\n",
        encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("preflight", "score"))
    ap.add_argument("--integrations", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--original", type=Path, help="Original private RGB-T benchmark root")
    ap.add_argument("--source", type=Path, help="Relocated frozen R5-B source")
    ap.add_argument("--gt-root", type=Path, help="Relocated official RGB GT root")
    ap.add_argument("--trackeval-root", type=Path, help="Relocated frozen TrackEval checkout")
    ap.add_argument("--r6-run", type=Path, help="Optional existing verified R6 score output")
    args = ap.parse_args()
    args.integrations = args.integrations.resolve()
    args.output = args.output.resolve()
    plan = read(PLAN)
    require(plan["schema"] == "r6_extended_plan_v1", "Wrong plan schema")
    # Check output before creating any receipt, and again after locating sources.
    protected = [ROOT / "results", args.integrations]
    for path in (args.original, args.source, args.gt_root, args.trackeval_root, args.r6_run):
        if path is not None:
            protected.append(path)
    # Output may be a sibling of integrations, not nested in the original evidence.
    safe_output(args.output, protected)
    receipt_path = args.output.with_name(args.output.name + ".preflight.json")
    failure_path = args.output.with_name(args.output.name + ".failure.json")
    receipt = {"schema": "r6_extended_preflight_v1", "status": "IN_PROGRESS",
               "plan_sha256": sha(PLAN), "checks": {}, "issues": []}
    work = None
    try:
        r6, expected, sources, predictions, gt, source = preflight(args, plan, receipt)
        write(receipt_path, receipt)
        print("R6-EXTENDED PREFLIGHT PASS: 12 arms, 360 MOT files", flush=True)
        if args.action == "preflight":
            return
        work = args.output.with_name(args.output.name + f".working.{time.time_ns()}")
        view = work / "trackers"
        metrics = work / "metrics"
        metrics.mkdir(parents=True)
        for (arm, seq), path in sources.items():
            dest = view / arm / "data" / (seq + ".txt")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
            verify_sha(dest, predictions[arm][seq]["sha256"])
        import evaluate_vttiny
        require(Path(evaluate_vttiny.__file__).resolve() == (source / "tools/evaluate_vttiny.py").resolve(),
                "Unexpected evaluator adapter source")
        # Reuse original evaluator and its exact pooled RGB/CLEAR/HOTA contract.
        arms = plan["r6_arms"] + plan["extra_arms"]
        result = evaluate_vttiny.evaluate("rgb", "test", view, arms, metrics,
                                          seqs=plan["lengths"], gt_folder=gt)
        actual = index_summary(result, arms, plan["lengths"])
        require(len(actual) == plan["expected_metric_rows"], "Incomplete unified evaluation")
        diffs = compare(actual, expected, plan["tolerance_pp"])
        write(work / "metric_audit.json", {"status": "PASS" if not diffs else "FAIL",
            "rows": len(actual), "metric_checks": len(actual)*len(METRICS),
            "absolute_tolerance_pp": plan["tolerance_pp"], "count_tolerance": 0,
            "differences": diffs})
        require(not diffs, "Re-evaluated metrics differ from frozen history; inspect metric_audit.json")
        for (arm, seq), path in sources.items():
            verify_sha(view / arm / "data" / (seq + ".txt"), predictions[arm][seq]["sha256"])
            verify_sha(path, predictions[arm][seq]["sha256"])
        for seq, digest in r6["official_gt_sha256"].items():
            verify_sha(gt / seq / "gt/gt.txt", digest)
        report(work, plan, r6, actual)
        write(work / "preflight.json", receipt)
        write(work / "protocol.json", {"schema": "r6_extended_result_v1",
              "status": "VERIFIED_REEVALUATED", "plan_sha256": sha(PLAN), "scope": plan["scope"],
              "source_commit": plan["source_commit"], "trackeval_commit": plan["trackeval_commit"],
              "lengths": plan["lengths"], "methods": table_rows(plan, r6, actual),
              "detector_sha256": r6["detector_sha256"], "rgb_encoder_sha256": r6["rgb_encoder_sha256"],
              "detection_fingerprints": r6["detection_fingerprints"],
              "official_gt_sha256": r6["official_gt_sha256"], "predictions": predictions})
        publish = ["protocol.json", "preflight.json", "metric_audit.json", "metrics/summary.json",
                   "report/REPORT.md", "report/t4_extended_all12.csv", "report/t4_extended_main9.csv",
                   "report/threshold_controls4.csv", "report/t4_extended_per_sequence.csv",
                   "report/final_pairwise.csv"]
        write(work / "complete.json", {"status": "R6_EXTENDED_COMPLETE", "arms": arms,
              "sequences": 30, "frames_per_arm": 12590, "mot_files": len(sources),
              "metric_rows": len(actual), "metric_checks": len(actual)*len(METRICS),
              "new_tracking_runs": 0, "publish_sha256": {p: sha(work / p) for p in publish}})
        require(not args.output.exists(), "Output appeared during execution")
        work.rename(args.output)
        print(f"R6_EXTENDED_COMPLETE: {args.output}", flush=True)
    except Exception as exc:
        if receipt["status"] != "PREFLIGHT_PASS":
            receipt["status"] = "PREFLIGHT_FAIL"
            receipt["error"] = str(exc)
            write(receipt_path, receipt)
        write(failure_path, {"status": "BLOCKED", "error": str(exc),
                            "stage": "score" if receipt["status"] == "PREFLIGHT_PASS" else "preflight",
                            "working": str(work) if work else None,
                            "preflight_receipt": str(receipt_path)})
        raise


if __name__ == "__main__":
    main()
