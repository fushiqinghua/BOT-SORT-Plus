"""Evaluate archived VT-Tiny-MOT trackers and audit difficulty strata with official CLEAR."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time


COMMIT = "6451312bf8c96d66291cf3a850d9f1770998331c"
R42 = "eded63f9079734560966d3df59ba5c938c3e9ac4"
PUBLIC = ("bytetrack", "ocsort", "botsort_no_reid", "native")
EXPERIMENTAL = ("BG_R_low10", "BG_R_low075", "BG_R_low05", "Final")
ARMS = (*PUBLIC, *EXPERIMENTAL)
BASE = "BG_R_low10"
SOURCE_PROTOCOL = "6f0fdff3b198315f8aac72972fcf5117c53b917e84f6c7b5f9814b9012ef2ff2"
R5A_METRICS = "0431d7d6bed9adecd2a7bc656ff4bac07b3fa05d39dff01752f258149d1d65cb"
R5B_METRICS = "6fe207552e8d7b52d140489cd0035e3cd7562139c2eb3e7385aef5a6d5aaeec1"
R5B_AUDIT = "105478b94df64e0c2f1efd57ac598bef28107d7a574e6bc60841505ea1aeac9c"
R42_BUNDLE = "6a5656c607ac1956ae5943476e6771f7e270907a691ff2c7ce10b148c67b14f9"
PUBLIC_METRICS = "f03d1107bda09ff24e0f012184b7ee30fa9077c89e203cc6abb05f645e229df6"
ORIGINAL_PROTOCOL = "9f89e3c08f9d0c8c9ce2dbd54302776f153900060846251cbba4fa9ee99d9d06"
PUBLIC_SOURCE = {
    "trackers/bytetrack/bytetrack.py": "728caceb5fc48c6bee357dd984011523e6e04d983f1fbe31b7118056314b2ed9",
    "trackers/ocsort/ocsort.py": "006ab16f44aa48851a6e223f98aa47573f45f5eec74371cd2c104db04e4a7006",
}
COUNT_KEYS = ("FP", "FN", "IDSW")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Frozen artifact differs: {path}")


def read(path, digest=None):
    if digest is not None:
        verify(path, digest)
    return json.loads(path.read_bytes())


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def locations(integrations):
    a = integrations / "vttiny_thesis_r5_v1" / COMMIT / "9f2eb95e2542fec5/run"
    b = integrations / "vttiny_thesis_r5b_v1" / COMMIT / "edc7f3bdb5c33e33"
    r42 = integrations / "vttiny_wem_r42_v1" / R42 / "run/full"
    return a, b, r42


def method_details(public, official, version):
    label = {"bytetrack": "ByteTrack", "ocsort": "OC-SORT", "botsort_no_reid": "BoT-SORT (no ReID)",
             "native": "BoT-SORT (RGB ReID)", BASE: "BG_R (0.10)", "BG_R_low075": "BG_R (0.075)",
             "BG_R_low05": "BG_R (0.05)", "Final": "BG_R + W0 (0.10)"}
    methods = {}
    for arm in ARMS:
        public_key = "botsort_reid" if arm == "native" else arm
        if arm in PUBLIC:
            methods[arm] = dict(display_name=label[arm], status="COMPLETE", source="Archived YOLO11-M RGB-T benchmark",
                                version=version, parameters=public["trackers"][public_key],
                                reid="Frozen RGB CLIP-VeRi" if arm == "native" else False,
                                gmc="Native SOF" if "botsort" in public_key else False)
        else:
            protocol = official[arm]
            parameters = dict(native_config=protocol["native_config"], B=protocol["config"]["recovery"], W0=arm == "Final",
                              adaptive_gmc=True, dual_low=True, long_gap_reconnect_protection=True)
            methods[arm] = dict(display_name=label[arm], status="COMPLETE", source="Verified R5-B frozen trajectory",
                                version=f"BoT-SORT {version} with fixed B+G_core+R", parameters=parameters,
                                reid="Frozen RGB CLIP-VeRi", gmc="Frozen adaptive GMC + dual_low")
    return methods


def score(args, source, a, b, r42):
    from botsort_plus.io import detection_fingerprint, read_detection_cache
    from tools.evaluate_botsort_plus import _check_mot, validate_gt, validate_runs, verify_trackeval

    import evaluate_vttiny

    audit = read(b / "run/metrics/evaluation_audit.json", R5B_AUDIT)
    plan = read(b / "run/plan.json")
    b_view = b / "run/eval_input"
    a_view = a / "eval_input"
    b_proof = validate_runs(b_view, list(EXPERIMENTAL))
    n_proof = validate_runs(a_view, ["N"])
    lengths = b_proof["sequences"]
    gt = Path(audit["ground_truth"]["root"])
    trackeval = Path(audit["evaluator"]["root"])
    if (b_proof != audit["validation"] or validate_gt(gt, lengths) != audit["ground_truth"]
            or verify_trackeval(trackeval, source) != audit["evaluator"] or lengths != plan["lengths"]
            or lengths != n_proof["sequences"] or len(lengths) != 30 or sum(lengths.values()) != 12590):
        raise ValueError("Official assets differ from R5")
    for field in ("source_protocol_sha256", "detector_sha256", "rgb_encoder_sha256", "detection_fingerprints"):
        if b_proof[field] != n_proof[field]:
            raise ValueError(f"Native and R5-B used different inputs: {field}")
    bundle = read(r42 / "prediction_bundle.json", R42_BUNDLE)
    base = Path(bundle["settings"]["baseline_root"])
    baseline = read(base / "protocol.json", SOURCE_PROTOCOL)
    if (baseline["weight_sha256"] != b_proof["detector_sha256"] or baseline["reid_sha256"] != b_proof["rgb_encoder_sha256"]
            or b_proof["source_protocol_sha256"] != SOURCE_PROTOCOL or baseline["frames"] != 12590
            or {s: len(v) for s, v in baseline["sequences"].items()} != lengths):
        raise ValueError("Archived public baselines lack the same frozen detector / ReID identity")
    original = args.integrations.parent / "outputs/yolo11m_rgb_rgbt_mot_test_v1/rgbt"
    original_protocol = read(original / "protocol.json", ORIGINAL_PROTOCOL)
    if any(original_protocol[key] != baseline[key] for key in ("weight_sha256", "reid_sha256", "trackers", "detector", "fps")):
        raise ValueError("Original baseline parameters or detector cache contract differs")
    source_cache_hashes = read(base / "original_detection_sha256.json")
    cache_fingerprints = {}
    for seq, length in lengths.items():
        raw = original / "detections" / (seq + ".json")
        verify(raw, source_cache_hashes[raw.name])
        cache = read_detection_cache(raw)
        value = detection_fingerprint(cache)
        if value != b_proof["detection_fingerprints"][seq] or len(cache["frames"]) != length:
            raise ValueError(f"Original detector rows differ: {seq}")
        cache_fingerprints[seq] = value
    expected, output_sources = {}, {}
    for path, digest, renames in (
        (base / "metrics/summary.json", PUBLIC_METRICS, {arm: arm for arm in PUBLIC if arm != "native"}),
        (a / "metrics/summary.json", R5A_METRICS, {"N": "native"}),
        (b / "run/metrics/summary.json", R5B_METRICS, {arm: arm for arm in EXPERIMENTAL}),
    ):
        for row in read(path, digest)["results"]:
            if row["tracker"] in renames:
                label = renames[row["tracker"]]
                expected[label, row["sequence"]] = {**row, "tracker": label}
    files = {}
    for arm in ARMS:
        files[arm] = {}
        for seq, count in lengths.items():
            if arm in PUBLIC:
                name = "botsort_reid" if arm == "native" else arm
                parent = original / "trackers" / name / "data"
                path = parent / (seq + ".txt")
                timing = read(original / "timing" / name / (seq + ".json"))
                if (timing["tracker"] != name or timing["sequence"] != seq or timing["frames"] != count
                        or timing["rows"] != len(path.read_bytes().splitlines())):
                    raise ValueError(f"Original predictions are incomplete: {arm}/{seq}")
                digest = timing["prediction_sha256"]
                verify(base / "trackers" / name / "data" / path.name, digest)
                if arm == "native" and n_proof["prediction_files"]["N"][seq]["sha256"] != digest:
                    raise ValueError(f"Native MOT differs between the historical benchmark and R5-A: {seq}")
                _check_mot(path, count)
            else:
                path = b_view / "trackers" / arm / "data" / (seq + ".txt")
                digest = b_proof["prediction_files"][arm][seq]["sha256"]
            verify(path, digest)
            files[arm][seq] = digest
            output_sources[arm, seq] = path
    print("PREFLIGHT PASS: identical detector rows, frozen MOT, official GT and TrackEval", flush=True)
    output = args.output.with_name(f"{args.output.name}.working.{time.time_ns()}")
    view, metrics = output / "trackers", output / "metrics"
    metrics.mkdir(parents=True)
    for (arm, seq), source_mot in output_sources.items():
        new_mot = view / arm / "data" / (seq + ".txt")
        new_mot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_mot, new_mot)
        verify(new_mot, files[arm][seq])
    evaluated = evaluate_vttiny.evaluate("rgb", "test", view, list(ARMS), metrics, seqs=lengths, gt_folder=gt)
    actual = {(row["tracker"], row["sequence"]): row for row in evaluated["results"]}
    if set(actual) != set(expected) or len(actual) != len(ARMS) * 31:
        raise ValueError("Official TrackEval coverage differs from the historical runs")
    for key, previous in expected.items():
        for field, value in previous.items():
            observed = actual[key][field]
            if isinstance(value, float):
                equal = math.isclose(observed, value, rel_tol=0, abs_tol=1e-9)
            else:
                equal = observed == value
            if not equal:
                raise ValueError(f"Fresh TrackEval differs: {key}/{field} {observed} != {value}")
    print("TRACK EVAL PASS: eight complete methods and 248 matching result rows", flush=True)
    runtime = Path(bundle["settings"]["runtime_root"]) / "tracking_runtime"
    for rel, expected_sha in PUBLIC_SOURCE.items():
        verify(runtime / "boxmot" / rel, expected_sha)
    methods = method_details(baseline, b_proof["protocols"], "BoxMOT 16.0.11 distribution, archived runtime")
    write(output / "protocol.json", dict(schema="r6_horizontal_protocol_v1", status="COMPLETE", source_commit=COMMIT,
          trackeval_commit=audit["evaluator"]["commit"], lengths=lengths, reference_arm="native", gap_reference=BASE,
          methods=methods, detector=baseline["detector"], detector_sha256=b_proof["detector_sha256"],
          rgb_encoder_sha256=b_proof["rgb_encoder_sha256"], detection_fingerprints=cache_fingerprints,
          public_distribution_metadata="BoxMOT 16.0.11; module reports 16.0.10",
          public_runtime_sha256=PUBLIC_SOURCE, native_runtime_sha256=n_proof["protocols"]["N"]["boxmot_source_hashes"],
          predictions=files, reused_all=True, official_gt_sha256=audit["ground_truth"]["sha256"],
          optional_exclusions={name:"Historical association settings selected on the official test sequences"
                               for name in ("Deep OC-SORT", "DeepSORT", "StrongSORT", "ImprAsso")}))
    write(output / "score_complete.json", dict(status="R6_TRACK_EVAL_COMPLETE", sequences=len(lengths),
          arms=list(ARMS), frames_per_arm=12590, metric_rows=len(actual), metrics_sha256=sha(metrics / "summary.json"),
          protocol_sha256=sha(output / "protocol.json")))
    output.rename(args.output)
    print("R6_TRACK_EVAL_COMPLETE", flush=True)


def stratify(args, b, r42):
    from experiments.vttiny_gmc.round3_joint.analysis import evaluate_sequence, load_trackeval
    from strata import Stratifier

    output = args.output
    marker = read(output / "score_complete.json")
    protocol = read(output / "protocol.json", marker["protocol_sha256"])
    official = read(output / "metrics/summary.json", marker["metrics_sha256"])
    audit = read(b / "run/metrics/evaluation_audit.json", R5B_AUDIT)
    bundle = read(r42 / "prediction_bundle.json", R42_BUNDLE)
    expected = {(row["tracker"], row["sequence"]): row for row in official["results"]}
    trackeval, checked = load_trackeval(Path(audit["evaluator"]["root"]))
    gt = Path(audit["ground_truth"]["root"])
    camera = bundle["settings"]["warp_sources"]["adaptive_gmc"]
    accumulator = Stratifier(ARMS, BASE, gap_reference=BASE)
    for seq, length in protocol["lengths"].items():
        verify(gt / seq / "gt/gt.txt", protocol["official_gt_sha256"][seq])
        warp = Path(camera["run_dir"]) / "warps" / camera["method"] / (seq + ".jsonl.gz")
        verify(warp, camera["sha256"][seq])
        ledgers = {}
        for arm in ARMS:
            root = output / "trackers"
            verify(root / arm / "data" / (seq + ".txt"), protocol["predictions"][arm][seq])
            detail = evaluate_sequence(trackeval, gt, root, arm, seq, length, output)
            if any(detail["counts"][k] != expected[arm, seq][k] for k in COUNT_KEYS):
                raise ValueError(f"Official CLEAR ledger differs: {seq}/{arm}")
            ledgers[arm] = detail
        accumulator.add_sequence(seq, ledgers, warp)
        print(f"STRATA {seq}", flush=True)
    strata_payload = accumulator.result()
    write(output / "strata.json", strata_payload)
    write(output / "complete.json", dict(status="R6_COMPLETE", sequences=len(protocol["lengths"]),
          arms=list(ARMS), score_sha256=sha(output / "score_complete.json"), strata_sha256=sha(output / "strata.json")))
    print("R6_COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score", "stratify"))
    parser.add_argument("--integrations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a, b, r42 = locations(args.integrations)
    source = b / "source"
    sys.path.insert(0, str(source))
    sys.path.insert(1, str(source / "tools"))
    audit = read(b / "run/metrics/evaluation_audit.json", R5B_AUDIT)
    os.environ["TRACKEVAL_ROOT"] = audit["evaluator"]["root"]
    if args.action == "score":
        score(args, source, a, b, r42)
    else:
        stratify(args, b, r42)


if __name__ == "__main__":
    main()
