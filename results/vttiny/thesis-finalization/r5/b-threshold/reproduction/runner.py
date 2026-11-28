"""Replay the predeclared native 0.075 arm, then score the four R5-B arms together."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


COMMIT = "6451312bf8c96d66291cf3a850d9f1770998331c"
R42 = "eded63f9079734560966d3df59ba5c938c3e9ac4"
METHOD = "evidence_both"
NEW = "BG_R_low075"
REFERENCE = "BG_R_low10"
THRESHOLD = .075
ARMS = (REFERENCE, NEW, "BG_R_low05", "Final")
SMOKE = ("DJI_0030_2", "DJI_0169_3", "DJI_0109_1", "DJI_0173_2", "DJI_0221_2", "DJI_0028_3", "DJI_0339_2")
BUNDLE_SHA = "6a5656c607ac1956ae5943476e6771f7e270907a691ff2c7ce10b148c67b14f9"
EVAL_SHA = "0169dd9f9536f548767a38cd32b9bc29da87715ff7155cc67e71d9917e1ce9b9"
VERIFIED_SHA = "4b83193798b5b2139a6bc05f81f5558ed4aa6993497fd494031b739f5fe222b5"
METRIC_SHA = "fb04797c2a662b1e2f9b16845e918046ca12316da9ad4a046c6eb986f1eba907"
HISTORY = {
    REFERENCE: ("BG_off", .10, "off", "2001e66109404d3a90def2e69153e298f82fdac704d93ed0773868e5d7a21f98"),
    "BG_R_low05": ("BG_lower_low", .05, "lower_low", "353b6c248809e7860d97308c3b6c5ef54e680a0e9bea15912bc3c62eede3b922"),
    "Final": ("BG_W0", .10, "W0", "60e2161caf3ac28fd66f31c558e2d4db7554e529ed37b7006f1c6cb29ba1ccdb"),
}


def archive(integrations):
    return integrations / "vttiny_wem_r42_v1" / R42 / "run/full"


def checked(path, expected):
    from tools.research.wem_r41.assets import read, sha
    if sha(path) != expected:
        raise ValueError(f"Frozen artifact differs: {path}")
    return read(path)


def tracks(folder):
    return folder / "trackers" / METHOD / "data"


def validate_arm(root, protocol, reference, bundle, lengths, threshold, mode, old=None):
    from tools.research.wem_r41.assets import read, sha
    from tools.evaluate_botsort_plus import _check_mot
    from experiments.vttiny_gmc.round3_joint.common import assert_same_inputs

    joint = protocol["joint_batch"]
    if (protocol["status"] != "COMPLETE" or protocol["name"] != METHOD or protocol["sequences"] != lengths
            or protocol["native_config"]["track_low_thresh"] != threshold or not joint["dual_low"]
            or not joint["evidence_both"] or joint["camera"] != "adaptive_gmc" or joint["gmc_mode"] != "cached"
            or protocol["config"] != reference["config"]):
        raise ValueError(f"Wrong BG_R profile: {root}")
    normal = deepcopy(protocol)
    normal["native_config"]["track_low_thresh"] = .10
    assert_same_inputs(reference, normal, lengths)
    if mode != NEW:
        stamp = protocol.get("wem_r42") or protocol["wem_r41"]
        if stamp["mode"] != mode or stamp["role"] != "BG" or stamp["online_ground_truth"]:
            raise ValueError(f"Wrong historical W configuration: {root}")
    frozen_warp = bundle["settings"]["warp_sources"]["adaptive_gmc"]["sha256"]
    rows = {}
    for seq, length in lengths.items():
        mot = tracks(root) / (seq + ".txt")
        _check_mot(mot, length)
        digest = sha(mot)
        camera = joint["camera_manifests"][seq]
        counts = read(root / "capture_receipts" / METHOD / (seq + ".json"))["counts"]
        commits = counts.get("committed", 0)
        if (camera["mode"] != "cached" or camera["frames"] != length
                or camera["source"]["sha256"] != frozen_warp[seq]
                or camera["source"]["decoded_image_sha256"] != protocol["decoded_image_hashes"][seq]
                or digest != protocol["output_prediction_hashes"][seq] or counts["frames"] != length
                or (mode != "W0" and commits) or (old and digest != old[seq]["mot"])):
            raise ValueError(f"Frozen camera or trajectory receipt failed: {root.name}/{seq}")
        rows[seq] = dict(frames=length, mot_sha256=digest, warp_sha256=frozen_warp[seq], w0_commits=commits)
    if mode == NEW:
        audit = protocol["r5b"]["threshold_by_sequence"]
        if set(audit) != set(lengths):
            raise ValueError("Missing runtime threshold receipts")
        for seq, entry in audit.items():
            if (entry["frames"] != lengths[seq] or entry["effective_low"] != THRESHOLD
                    or entry["high"] != reference["native_config"]["track_high_thresh"] or not entry["boundary_pass"]):
                raise ValueError(f"Effective threshold receipt differs: {seq}")
            rows[seq].update(entry)
    return rows


def prepare(source, previous):
    from tools.research.wem_r41.assets import sha
    from tools.evaluate_botsort_plus import verify_trackeval

    bundle = checked(previous / "prediction_bundle.json", BUNDLE_SHA)
    evaluation = checked(previous / "evaluation_inputs.json", EVAL_SHA)
    verified = checked(previous / "verified.json", VERIFIED_SHA)
    lengths = bundle["sequences"]
    if len(lengths) != 30 or sum(lengths.values()) != 12590 or lengths != evaluation["sequences"]:
        raise ValueError("Frozen full scope differs")
    if verified["status"] != "PASS" or set(verified["scope"]) != set(lengths) or verified["scope_frames"] != 12590:
        raise ValueError("Historical verification scope differs")
    for relative, expected in bundle["code_sha256"].items():
        if sha(source / relative) != expected:
            raise ValueError(f"Frozen R4.2 source changed: {relative}")
    scorer = verify_trackeval(evaluation["trackeval"]["root"], source)
    for seq in lengths:
        gt = Path(evaluation["ground_truth"]["root"]) / seq / "gt/gt.txt"
        if sha(gt) != evaluation["ground_truth"]["sha256"][seq]:
            raise ValueError(f"Official GT changed: {seq}")
        for ext, label in ((".npz", "features"), (".json", "metadata")):
            cache = Path(bundle["settings"]["features_dir"]) / (seq + ext)
            if sha(cache) != evaluation["features"][seq][label]:
                raise ValueError(f"Frozen ReID cache changed: {seq}/{label}")
        for name in ("native", "adaptive_gmc"):
            camera = bundle["settings"]["warp_sources"][name]
            warp = Path(camera["run_dir"]) / "warps" / camera["method"] / (seq + ".jsonl.gz")
            if sha(warp) != camera["sha256"][seq]:
                raise ValueError(f"Frozen camera cache changed: {seq}/{name}")
    references = {arm: (previous / old, checked(previous / old / "protocols" / (METHOD + ".json"), digest))
                  for arm, (old, _, _, digest) in HISTORY.items()}
    validation = {arm: validate_arm(root, protocol, references[REFERENCE][1], bundle, lengths, HISTORY[arm][1],
                                    HISTORY[arm][2], verified["arms"][HISTORY[arm][0]]["per_sequence"])
                  for arm, (root, protocol) in references.items()}
    expected = checked(previous / "metrics/summary.json", METRIC_SHA)["results"]
    rename = {info[0]: arm for arm, info in HISTORY.items()}
    metrics = {(rename[x["tracker"]], x["sequence"]): {**x, "tracker": rename[x["tracker"]]}
               for x in expected if x["tracker"] in rename}
    if len(metrics) != 3 * 31:
        raise ValueError("Incomplete historical metrics")
    return bundle, evaluation, references, validation, metrics, scorer


def install_native_threshold(tracker, receipts):
    import numpy as np

    if tracker.track_low_thresh != .10:
        raise ValueError("Tracker must start from the frozen native .10 configuration")
    tracker.track_low_thresh = THRESHOLD
    high = tracker.track_high_thresh
    split = tracker._split_detections
    for dtype, expected in ((np.float64, [2, 3]), (np.float32, [1, 2, 3])):
        low = dtype(THRESHOLD)
        scores = [np.nextafter(low, dtype(0)), low, np.nextafter(low, dtype(1)), .09, .01]
        test = np.zeros((len(scores), 6), dtype=dtype)
        test[:, 4] = scores
        if split(test, None)[3][:, -1].tolist() != expected:
            raise ValueError("Unexpected native strict low-score boundary")
    audit = receipts[tracker.seq] = dict(effective_low=tracker.track_low_thresh, high=high, boundary_pass=True,
                                        frames=0, native_low_rows=0, newly_admitted_low_rows=0)

    def audited_split(detections, embeddings):
        parts = split(detections, embeddings)
        scores = parts[0][:, 4]  # Actual native score dtype after appending detection indices.
        low_mask = (scores > THRESHOLD) & (scores < high)
        if (tracker.track_low_thresh != THRESHOLD or tracker.track_high_thresh != high
                or not np.array_equal(parts[3][:, -1], np.flatnonzero(low_mask))
                or not np.array_equal(parts[1][:, -1], np.flatnonzero(scores > high))):
            raise ValueError("Unexpected live detection split")
        audit["frames"] += 1
        audit["native_low_rows"] += len(parts[3])
        audit["newly_admitted_low_rows"] += int(np.count_nonzero(low_mask & (scores <= .10)))
        return parts

    tracker._split_detections = audited_split


def predict(args):
    from tools.research.wem_r41.assets import PREDICTION_KEYS, read, sha, write
    from tools.research.wem_r42 import batch

    bundle = checked(args.bundle, BUNDLE_SHA)
    settings = bundle["settings"]
    if (set(settings) - set(PREDICTION_KEYS) or not args.sequences or len(args.sequences) != len(set(args.sequences))
            or set(args.sequences) - set(bundle["sequences"])):
        raise ValueError("Only locked prediction inputs are allowed")
    batch.legacy_imports()
    from capture import replace_once
    from experiments.vttiny_gmc.round3_joint import worker

    receipts = {}
    worker._r5b_install_threshold = lambda tracker: install_native_threshold(tracker, receipts)
    prior = batch.worker_source

    def source_with_threshold(source, mode):
        return replace_once(prior(source, mode), "                self.track_low_thresh = .05\n",
                            "                _r5b_install_threshold(self)\n")

    batch.worker_source = source_with_threshold
    try:
        tracker_worker = batch.predictor("lower_low")
    finally:
        batch.worker_source = prior
    if tracker_worker.run(settings, METHOD, args.output, args.sequences, probe_mode="off"):
        raise RuntimeError("BG_R prediction failed")
    path = args.output / "protocols" / (METHOD + ".json")
    protocol = read(path)
    if protocol["native_config"]["track_low_thresh"] != .10 or set(receipts) != set(args.sequences):
        raise ValueError("Inherited .10 camera contract or runtime sequence receipts changed")
    protocol["native_config"]["track_low_thresh"] = THRESHOLD
    protocol["wem_low_control"] = dict(before=.10, effective=THRESHOLD, camera_fingerprints_use_original_settings=True)
    protocol["r5b"] = dict(mode=NEW, online_ground_truth=False, w0=False, prediction_bundle_sha256=sha(args.bundle),
                           threshold_by_sequence=receipts)
    write(path, protocol)


def evaluate(args, bundle, inputs, refs, expected, env):
    from tools.research.wem_r41.assets import read, sha, write
    output = args.output
    view, metrics, log = (output / name for name in ("eval_input", "metrics", "evaluate.log"))
    stale = [path for path in (view, metrics, log) if path.exists()]
    if stale:
        backup = output / "superseded" / str(time.time_ns())
        backup.mkdir(parents=True)
        for path in stale:
            path.rename(backup / path.name)
    for arm in ARMS:
        folder, protocol = refs[arm]
        dest = view / "trackers" / arm / "data"
        dest.mkdir(parents=True)
        for seq in bundle["sequences"]:
            filename = seq + ".txt"
            shutil.copyfile(tracks(folder) / filename, dest / filename)
            if sha(dest / filename) != protocol["output_prediction_hashes"][seq]:
                raise ValueError(f"Prediction changed before evaluation: {arm}/{seq}")
        protocol = deepcopy(protocol)
        protocol["name"] = protocol["config"]["name"] = arm
        write(view / "protocols" / (arm + ".json"), protocol)
    command = [sys.executable, "-B", str(args.source / "tools/evaluate_botsort_plus.py"), "--run-dir", str(view),
               "--trackers", *ARMS, "--reference-tracker", REFERENCE, "--gt-root", inputs["ground_truth"]["root"],
               "--trackeval-root", inputs["trackeval"]["root"], "--output-dir", str(metrics)]
    print("P3: TrackEval on the four complete arms", flush=True)
    with log.open("xb") as stream:
        subprocess.run(command, cwd=args.source, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    scores = metrics / "summary.json"
    evaluated = {(x["tracker"], x["sequence"]): x for x in read(scores)["results"]}
    if set(evaluated) != {(arm, s) for arm in ARMS for s in (*bundle["sequences"], "COMBINED_SEQ")}:
        raise ValueError("Scope differs after TrackEval")
    for key, row in expected.items():
        if evaluated[key] != row:
            raise ValueError(f"Historical scores changed under unified TrackEval: {key}")
    write(output / "complete.json", dict(status="R5B_THRESHOLD_COMPLETE", sequences=30, frames_per_arm=12590,
          source_commit=COMMIT, arms=ARMS, metric_sha256=sha(scores), checks_sha256=sha(output / "checks.json"),
          executed=[NEW], imported=list(HISTORY), equal_historical_trackeval_rows=len(expected)))
    print("R5B_THRESHOLD_COMPLETE", flush=True)


def run(args):
    from tools.research.wem_r41.assets import read, sha, write
    from tools.research.wem_r41.batch import run_lock
    from experiments.vttiny_gmc.round3_joint.common import child_environment
    from tools.research.wem_r42.batch import preserve_incomplete

    previous = archive(args.integrations)
    bundle, inputs, refs, validation, expected, scorer = prepare(args.source, previous)
    env = child_environment(bundle["settings"])
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1", PYTHONWARNINGS="ignore")
    output = args.output
    lengths = bundle["sequences"]
    plan = dict(source_commit=COMMIT, lengths=lengths, inference_bundle_sha256=BUNDLE_SHA,
                evaluation_inputs_sha256=EVAL_SHA, trackeval_commit=scorer["commit"], smoke=SMOKE,
                threshold={REFERENCE:.10, NEW:THRESHOLD, "BG_R_low05":.05, "Final":.10}, fixed_camera="adaptive_gmc",
                w0_enabled_only_for="Final", ground_truth_in_prediction=False,
                historical_protocol_sha256={arm: values[-1] for arm, values in HISTORY.items()})
    with run_lock(output):
        if (output / "plan.json").exists() and read(output / "plan.json") != json.loads(json.dumps(plan)):
            raise ValueError("Resume uses a different plan")
        write(output / "plan.json", plan)
        print("P0 PASS: frozen inputs and three archived arms", flush=True)
        stage_digests = {}
        for stage, scope in (("smoke", SMOKE), ("full", tuple(lengths))):
            parent = output / stage
            folder, log = parent / NEW, parent / "predict.log"
            protocol_path = folder / "protocols" / (METHOD + ".json")
            stage_check = parent / "verification.json"
            selected = {seq: lengths[seq] for seq in scope}
            if not stage_check.is_file():
                preserve_incomplete(parent, folder, log)
                cmd = [sys.executable, "-Bu", __file__, "predict", "--source", str(args.source), "--output", str(folder),
                       "--bundle", str(previous / "prediction_bundle.json"), "--sequences", *scope]
                log.parent.mkdir(parents=True, exist_ok=True)
                print(f"RUN {stage}: {len(scope)} sequences", flush=True)
                with log.open("xb") as stream:
                    subprocess.run(cmd, cwd=args.source, env=dict(env, YOLO_CONFIG_DIR=str(parent / "runtime")),
                                   stdout=stream, stderr=subprocess.STDOUT, check=True)
            protocol = read(protocol_path)
            rows = validate_arm(folder, protocol, refs[REFERENCE][1], bundle, selected, THRESHOLD, NEW)
            receipt = dict(status="PASS", frames=sum(selected.values()), protocol_sha256=sha(protocol_path), per_sequence=rows)
            if stage_check.is_file() and read(stage_check) != receipt:
                raise ValueError(f"Completed {stage} predictions changed")
            write(stage_check, receipt)
            stage_digests[stage + "_sha256"] = sha(stage_check)
            print(f"PASS {stage}: native threshold, frozen camera and W0 disabled", flush=True)
        refs[NEW] = folder, protocol
        write(output / "checks.json", dict(status="PASS", **stage_digests, historical=validation))
        evaluate(args, bundle, inputs, refs, expected, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "predict"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--integrations", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--sequences", nargs="+")
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    (run if args.action == "run" else predict)(args)


if __name__ == "__main__":
    main()
