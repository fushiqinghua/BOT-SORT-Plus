"""Replay one conditional M5 arm and compare with the frozen R2 controls."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
from inspect import getsource, getsourcefile
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from assets import EVALUATION_SHA, METHOD, checked, read, require, sha, write
from feedback import FEEDBACK_RULE, POLICIES, vote
from offline import METRICS, TRACK_EVAL_COMMIT, csv_table
from run import STREAMS, audit_path, audit_records, include_source, path_of
import run_r2


ARM = "M5_conditional"
FOCUS = "DJI_0061_2"
CASES = {"GT9": (9, (1, 0)), "GT101": (101, (104, 20))}
INPUT_HASHES = ("detection_fingerprints", "feature_hashes", "decoded_image_hashes", "output_prediction_hashes")


def predict(args):
    """Use the pinned GT-free R2 predictor and its existing output-only hook."""
    solver = run_r2.live_prediction
    source = getsource(solver)
    changes = {
        "from r2_online import make_r2_loop":
            "from r2_online import make_r2_loop\n    from feedback import make_conditional_loop",
        "worker._r41_closed=make_r2_loop(args.arm,bundle,model,manifests)":
            'worker._r41_closed=make_conditional_loop(make_r2_loop("M6",bundle,model,manifests),args.policy)',
        'if args.arm=="M6":': 'if args.policy in POLICIES:',
        'status="R2_REPLAY_COMPLETE",arm=args.arm,':
            'status="CONDITIONAL_REPLAY_COMPLETE",arm=ARM,policy=args.policy,rule=FEEDBACK_RULE,',
        'state_feedback=args.arm!="M6"': 'state_feedback=args.policy!="never"',
    }
    for original, revised in changes.items():
        require(source.count(original) == 1, "Unexpected source in pinned R2 predictor")
        source = source.replace(original, revised)
    scope = dict(solver.__globals__, ARM=ARM, POLICIES=POLICIES, FEEDBACK_RULE=FEEDBACK_RULE)
    exec(compile(source, getsourcefile(solver), "exec"), scope)
    return scope[solver.__name__](args)


def references(root, kit_sha):
    m4 = read(root / "full_m4/verification.json")
    m56 = read(root / "full_m56/verification.json")
    complete = read(root / "report/complete.json")
    report = read(root / "report/summary.json", complete["summary_sha256"])
    scope = report["scope"]
    require(m4["status"] == m56["status"] == "R2_FULL_REPLAY_PASS" and
            complete["status"] == report["status"] == "R2_COMPLETE" and
            m4["kit_sha256"] == m56["kit_sha256"] == kit_sha and
            scope == m4["lengths"] == m56["lengths"] and len(scope) == 30 and sum(scope.values()) == 12590 and
            report["chosen_M4_for_M5_M6"] == "M4_A2" and m56["checks"]["M6"]["parity_with"] == "M0",
            "Incomplete or inconsistent frozen R2 controls")
    controls = {
        "A2": (root / "full_m4/M4_A2", m4["checks"]["M4_A2"]),
        "M5": (root / "full_m56/M5", m56["checks"]["M5"]),
        "M6": (root / "full_m56/M6", m56["checks"]["M6"]),
    }
    summary = read(root / "report/trackeval/summary.json", complete["trackeval_summary_sha256"])
    return scope, controls, {(row["tracker"], row["sequence"]): row for row in summary["results"]}


def replay(args, folder, policy, scope, kit):
    print(f"Replaying {policy} on {len(scope)} sequences", flush=True)
    command = [sys.executable, "-Bu", str(Path(__file__).resolve()), "_predict", "--source", str(args.source),
               "--output", str(folder / policy), "--kit", str(kit), "--digest", sha(kit),
               "--policy", policy, "--sequences", *scope]
    log = folder / (policy + ".log")
    with log.open("xb") as stream:
        try:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError:
            print(log.read_bytes()[-5000:].decode(errors="replace"), flush=True)
            raise


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        yield from map(json.loads, stream)


def verify(root, scope, policy, kit_sha, control, parity=False):
    from experiments.vttiny_gmc.round3_joint.common import assert_same_inputs
    from tools.evaluate_botsort_plus import _check_mot

    folder, locked = control
    receipt = read(root / "run_receipt.json")
    protocol = read(root / "protocols" / (METHOD + ".json"), receipt["protocol_sha256"])
    reference = read(folder / "protocols" / (METHOD + ".json"), locked["protocol_sha256"])
    require(receipt["status"] == "CONDITIONAL_REPLAY_COMPLETE" and receipt["policy"] == policy and
            receipt["rule"] == FEEDBACK_RULE and receipt["ground_truth_read"] is False and
            receipt["state_feedback"] == (policy != "never") and receipt["kit_sha256"] == kit_sha and
            receipt["sequences"] == protocol["sequences"] == scope and protocol["config"] == reference["config"],
            "The conditional replay used different settings, cache lock or scope")
    assert_same_inputs(reference, protocol, scope)
    sequences, totals = {}, Counter()
    for seq, length in scope.items():
        hashes = {stream: sha(path_of(root, stream, seq)) for stream in STREAMS}
        camera = protocol["joint_batch"]["camera_manifests"][seq]
        frozen_camera = reference["joint_batch"]["camera_manifests"][seq]
        require(hashes["mot"] == protocol["output_prediction_hashes"][seq] and camera["mode"] == "cached" and
                {k: v for k, v in camera.items() if k != "warp_sha256"} ==
                {k: v for k, v in frozen_camera.items() if k != "warp_sha256"}, "MOT or cached GMC receipt mismatch")
        warp_rel = Path("warps") / METHOD / (seq + ".jsonl.gz")
        # WarpCamera writes a gzip header with the current time. Compare every
        # decoded record, after independently verifying both archive hashes.
        warps = gzip.decompress(checked(root / warp_rel, camera["warp_sha256"]).read_bytes())
        frozen_warps = gzip.decompress(checked(folder / warp_rel, frozen_camera["warp_sha256"]).read_bytes())
        require(warps == frozen_warps, "Cached camera replay matrices or frame choices changed")
        _check_mot(path_of(root, "mot", seq), length)
        if parity:
            require(hashes == locked["sequence"][seq]["hashes"], f"Technical parity failed: {seq}/{policy}")
        mot = run_r2.mot_map(path_of(root, "mot", seq))
        by_frame = {frame: set() for frame in range(1, length + 1)}
        for frame, tid in mot:
            by_frame[frame].add(tid)
        formal = {item["frame"]: {r["track_id"]: r["det_index"] for r in item["rows"]}
                  for item in records(path_of(root, "native_decisions", seq)) if item["event"] == "output_index"}
        require(set(formal) == set(by_frame), "Missing formal output-index frame")
        audit = receipt["sequence_audit"][seq]
        counts = Counter()
        for frame, item in enumerate(audit_records(checked(audit_path(root, seq), audit["sha256"])), 1):
            require(item["frame"] == frame and item["sequence"] == seq, "Invalid conditional audit clock")
            counts.update(item["counts"])
            emitted, used = set(), set()
            for event in item["events"]:
                tid = event["track_id"]
                keys = {tuple(key) for key in event["group_keys"]}
                require(not used & keys and tuple(event["source_key"]) in keys and
                        event["source_key"][:2] == [seq, frame] and event["primary_det_index"] is None and
                        event["noise_used_for_association"] is False, "Auxiliary ownership or R association changed")
                used.update(keys)
                if event["event"] == "rejected_finalization":
                    require(event["output_box"] is None and not event["state_committed"], "Invalid rejection")
                    continue
                decision = event["feedback_decision"]
                committed = decision == "write"
                expected_request = vote(event["q"], event["selected_iou"], event["anchor_iou"], policy)
                require(committed == event["state_committed"] == event["spent_after"] and
                        expected_request == (decision in ("write", "formal_reject")) and
                        (formal[frame].get(tid) == -1 if committed else tid not in formal[frame]),
                        "A publication-only row entered the formal tracker or the gate decision differs")
                if not committed:
                    emitted.add(tid)
                x, y, w, h = map(float, mot[frame, tid][2:6])
                require(np.allclose([x, y, x + w, y + h], event["output_box"], rtol=0, atol=1e-9),
                        "An adaptive output differs from its audit")
            require(by_frame[frame] == set(formal[frame]) | emitted, "Unexpected emitted output row")
        require(counts["frames"] == length and dict(counts) == audit["counts"], "Incomplete conditional audit")
        totals.update(counts)
        sequences[seq] = dict(hashes=hashes, tcmo_sha256=audit["sha256"], counts=dict(counts),
                              warp_payload_sha256=sha256(warps).hexdigest())
    return dict(protocol_sha256=receipt["protocol_sha256"], sequence=sequences, counts=dict(totals),
                policy=policy, parity=parity)


def score(args, scope, locations, frozen, out):
    view = out / "eval_input"
    (view / "protocols").mkdir(parents=True)
    inputs = read(args.evaluation, EVALUATION_SHA)
    require(all(inputs["sequences"][seq] == n for seq, n in scope.items()), "Official evaluation scope changed")
    gt = Path(inputs["ground_truth"]["root"])
    gt_hashes = {seq: inputs["ground_truth"]["sha256"][seq] for seq in scope}
    for seq, digest in gt_hashes.items():
        checked(gt / seq / "gt/gt.txt", digest)
    for arm, (folder, proof) in locations.items():
        original = read(folder / "protocols" / (METHOD + ".json"), proof["protocol_sha256"])
        original["config"]["name"] = original["name"] = arm
        original["sequences"] = scope
        original["subset"] = len(scope) < 30
        for field in INPUT_HASHES:
            original[field] = {seq: original[field][seq] for seq in scope}
        write(view / "protocols" / (arm + ".json"), original)
        dest = view / "trackers" / arm / "data"
        dest.mkdir(parents=True)
        for seq in scope:
            mot = checked(path_of(folder, "mot", seq), proof["sequence"][seq]["hashes"]["mot"])
            shutil.copyfile(mot, dest / mot.name)
    metrics = out / "trackeval"
    command = [sys.executable, "-Bu", str(args.source / "tools/evaluate_botsort_plus.py"),
               "--run-dir", str(view), "--trackers", *locations, "--reference-tracker", "A2", "--gt-root", str(gt),
               "--trackeval-root", inputs["trackeval"]["root"], "--output-dir", str(metrics)]
    log = out / "trackeval.log"
    with log.open("xb") as stream:
        try:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, cwd=args.source)
        except subprocess.CalledProcessError:
            print(log.read_bytes()[-5000:].decode(errors="replace"), flush=True)
            raise
    audit = read(metrics / "evaluation_audit.json")
    require(audit["status"] == "COMPLETE" and audit["evaluator"]["commit"] == TRACK_EVAL_COMMIT and
            audit["ground_truth"]["sha256"] == gt_hashes and audit["validation"]["sequences"] == scope,
            "Wrong official ground truth or evaluator")
    official = read(metrics / "summary.json", audit["summary_sha256"])
    rows = {(r["tracker"], r["sequence"]): {k: r[k] for k in METRICS} for r in official["results"]}
    require(official["status"] == "PASS" and set(rows) == {(arm, seq) for arm in locations
            for seq in (*scope, "COMBINED_SEQ")}, "Incomplete official metrics")
    for (arm, seq), values in rows.items():
        if arm != ARM and (seq != "COMBINED_SEQ" or len(scope) == 30):
            previous = frozen["M4_A2" if arm == "A2" else arm, seq]
            require(all(value == previous[key] for key, value in values.items()), "Frozen R2 scores changed")
    return rows, audit, view, inputs


def focus_review(scope, locations, rows, view, inputs, out):
    from evaluate_r2 import events
    from experiments.vttiny_gmc.round3_joint.analysis import evaluate_sequence, load_trackeval

    trackeval, _ = load_trackeval(Path(inputs["trackeval"]["root"]))
    gt = Path(inputs["ground_truth"]["root"])
    all_frames, per_arm = [], {}
    bad_native_rows = {}
    for arm in ("M5", "A2", "M6", ARM):
        folder, proof = locations[arm]
        proof = proof["sequence"][FOCUS]
        ledger = evaluate_sequence(trackeval, gt, view / "trackers", arm, FOCUS, scope[FOCUS], out)
        require(all(ledger["counts"][k] == rows[arm, FOCUS][k] for k in ("FP", "FN", "IDSW")),
                "Focus CLEAR audit differs from official metrics")
        native = checked(path_of(folder, "native_events", FOCUS), proof["hashes"]["native_events"])
        births = {(record["frame"], record["det_index"]): record["track_id"] for record in records(native)
                  if record["event"] == "native_birth"}
        indices = {item["frame"]: {r["track_id"]: r["det_index"] for r in item["rows"]}
                   for item in records(path_of(folder, "native_decisions", FOCUS)) if item["event"] == "output_index"}
        auxiliary, regular = events(folder, FOCUS, proof)
        stats = dict(harmful_track_fp=0, harmful_source_fp=0, window_all_fp=0, window_all_fn=0,
                     gt101_same_id_low_hits=0)
        for label, (gid, birth) in CASES.items():
            tid = births.get(birth)
            start, end = (101, 107) if label == "GT9" else (108, 112)
            for frame in range(start, end + 1):
                frame_record = ledger["frames"][frame - 1]
                output = frame_record["outputs"].get(tid)
                native_index = indices[frame].get(tid)
                event = auxiliary.get((frame, tid))
                is_fp = output is not None and output["matched_gt"] is None
                is_hit = output is not None and output["matched_gt"] == gid
                stage = ("aux_" + event["source_key"][2] if event else regular.get((frame, tid), (None,))[0])
                row = dict(arm=arm, label=label, frame=frame, track_id=tid,
                           assigned_gt=output["matched_gt"] if output else None,
                           target_owner=frame_record["coverage"].get(gid), stage=stage, fusion_row=native_index,
                           auxiliary_source=event["source_key"][2:] if event else None,
                           q=event["q"] if event else None, selected_iou=event["selected_iou"] if event else None,
                           anchor_iou=event["anchor_iou"] if event else None,
                           wrote_state=event["state_committed"] if event else None,
                           decision=event.get("feedback_decision") if event else None,
                           box=output["box_xywh"] if output else None,
                           gt_box=frame_record["gt_boxes"].get(gid),
                           iou=output["gt_ious"].get(gid) if output else None,
                           all_fp=frame_record["counts"]["FP"], all_fn=frame_record["counts"]["FN"],
                           result="hit" if is_hit else "FP" if is_fp else "other_hit" if output else "absent")
                all_frames.append(row)
                if label == "GT9" and frame >= 104:
                    stats["harmful_track_fp"] += int(is_fp)
                    if arm == "M5" and is_fp and native_index is not None and native_index >= 0:
                        bad_native_rows[frame] = native_index
                    stats["harmful_source_fp"] += sum(
                        det == bad_native_rows.get(frame, -2) and frame_record["outputs"][used]["matched_gt"] is None
                        for used, det in indices[frame].items())
                    stats["window_all_fp"] += row["all_fp"]
                    stats["window_all_fn"] += row["all_fn"]
                if label == "GT101" and frame in (110, 111):
                    stats["gt101_same_id_low_hits"] += int(is_hit and stage == "low")
        per_arm[arm] = stats
    selected = {(r["label"], r["frame"]): r for r in all_frames if r["arm"] == ARM}
    poor, good = selected["GT9", 102], selected["GT101", 109]
    require(per_arm["M5"]["harmful_track_fp"] == per_arm["M5"]["harmful_source_fp"] == 4 and
            per_arm["M5"]["gt101_same_id_low_hits"] == 2, "Frozen focus examples cannot be reproduced")
    acceptance = dict(
        lower_lineage_fp=per_arm[ARM]["harmful_track_fp"] < 4,
        lower_same_source_fp=per_arm[ARM]["harmful_source_fp"] < 4,
        keeps_gt9_output=poor["result"] == "hit" and poor["decision"] == "emit_only",
        keeps_gt101_id=selected["GT101", 108]["result"] == good["result"] == "hit" and
                       good["decision"] == "write" and per_arm[ARM]["gt101_same_id_low_hits"] == 2,
    )
    csv_table(out / "focus_frames.csv", all_frames, ("arm", "label", "frame"))
    return dict(status="FOCUS_PASS" if all(acceptance.values()) else "FOCUS_FAIL", gates=acceptance, arms=per_arm)


def run(args):
    kit = args.r2 / "r2_prediction_lock.json"
    kit_sha = sha(kit)
    include_source(args.source)
    scope, controls, frozen = references(args.r2, kit_sha)
    if args.action == "focus":
        scope = {FOCUS: scope[FOCUS]}
        policies = POLICIES
    else:
        focus = read(args.work / "focus/complete.json")
        require(focus["status"] == "FOCUS_PASS" and focus["kit_sha256"] == kit_sha and
                focus["rule"] == FEEDBACK_RULE, "Full replay needs a passing same-lock focus check")
        policies = ("conditional",)
    folder = args.work / args.action
    folder.mkdir()
    with ThreadPoolExecutor(max_workers=len(policies)) as pool:
        list(pool.map(lambda policy: replay(args, folder, policy, scope, kit), policies))
    control_names = {"always": "M5", "never": "M6", "conditional": "M5"}
    proofs = {policy: verify(folder / policy, scope, policy, kit_sha, controls[control_names[policy]],
                            parity=policy != "conditional") for policy in policies}
    if args.action == "full":
        previous = focus["proof"]["conditional"]["sequence"][FOCUS]
        require(proofs["conditional"]["sequence"][FOCUS] == previous, "Full replay changed the focus result")
    print("Verified frozen inputs, adaptive output and formal-state transaction", flush=True)
    locations = dict(controls, **{ARM: (folder / "conditional", proofs["conditional"])})
    evaluation = folder / "evaluation"
    rows, audit, view, inputs = score(args, scope, locations, frozen, evaluation)
    table = [dict(arm=arm, sequence=seq, **rows[arm, seq]) for arm in locations for seq in (*scope, "COMBINED_SEQ")]
    csv_table(evaluation / "per_sequence.csv", table, ("arm", "sequence", *METRICS))
    csv_table(evaluation / "comparison.csv", [r for r in table if r["sequence"] == "COMBINED_SEQ"], ("arm", *METRICS))
    detail = focus_review(scope, locations, rows, view, inputs, evaluation) if args.action == "focus" else dict(
        status="FULL_COMPLETE", focus_receipt_sha256=sha(args.work / "focus/complete.json"))
    names = ("per_sequence.csv", "comparison.csv", "focus_frames.csv") if args.action == "focus" else (
        "per_sequence.csv", "comparison.csv")
    output = dict(detail, kit_sha256=kit_sha, rule=FEEDBACK_RULE, scope=scope, proof=proofs,
                  trackeval_summary_sha256=audit["summary_sha256"],
                  table_sha256={name: sha(evaluation / name) for name in names})
    write(folder / "complete.json", output)
    print(output["status"], detail.get("gates", ""), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("focus", "full"):
        p = sub.add_parser(action)
        for name in ("source", "work", "r2", "evaluation"):
            p.add_argument("--" + name, type=Path, required=True)
    p = sub.add_parser("_predict")
    for name in ("source", "output", "kit"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--digest", required=True)
    p.add_argument("--sequences", nargs="+", required=True)
    p.add_argument("--policy", choices=POLICIES, required=True)
    args = parser.parse_args()
    return predict(args) if args.action == "_predict" else run(args)


if __name__ == "__main__":
    main()
