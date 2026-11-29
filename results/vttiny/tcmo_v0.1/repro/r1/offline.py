"""Evaluate completed R1 tracks and attribute direct original-ID recoveries."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from assets import EVALUATION_SHA, METHOD, PRIMARY, REFERENCE_SHA, checked, read, require, sha, write
from association import overlap
from run import MAIN_ARMS, audit_path, audit_records, path_of


METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "FP", "FN", "IDSW")
REFERENCE = dict(HOTA=39.03393195982692, IDF1=44.23716853741956, MOTA=25.68419998664976,
                 FP=16523, FN=116724, IDSW=352)
HORIZONS = (1, 3, 5, 10)
TRACK_EVAL_COMMIT = "12c8791b303e0a0b50f753af204249e622d0281a"


def csv_table(path, rows, identity):
    fields = list(identity) + sorted({k for row in rows for k in row} - set(identity))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def official_evaluation(args, bundle, checks, inputs):
    root, full = args.root, args.root / "full"
    view, metrics = root / "eval_input", root / "metrics"
    (view / "protocols").mkdir(parents=True)
    lengths = bundle["sequences"]
    (metrics).mkdir()
    for arm in MAIN_ARMS:
        folder = full / arm
        proof = checks[arm]
        protocol = read(folder / "protocols" / (METHOD + ".json"), proof["protocol_sha256"])
        protocol["name"] = protocol["config"]["name"] = arm
        write(view / "protocols" / (arm + ".json"), protocol)
        target = view / "trackers" / arm / "data"
        target.mkdir(parents=True)
        for seq in lengths:
            path = checked(path_of(folder, "mot", seq), proof["sequence"][seq]["hashes"]["mot"])
            shutil.copyfile(path, target / path.name)
    for seq in lengths:
        checked(Path(inputs["ground_truth"]["root"]) / seq / "gt/gt.txt", inputs["ground_truth"]["sha256"][seq])
    command = [sys.executable, "-Bu", str(args.source / "tools/evaluate_botsort_plus.py"), "--run-dir", str(view),
               "--trackers", *MAIN_ARMS, "--reference-tracker", "M0", "--gt-root", inputs["ground_truth"]["root"],
               "--trackeval-root", inputs["trackeval"]["root"], "--output-dir", str(metrics)]
    log = root / "trackeval.log"
    with log.open("xb") as stream:
        try:
            subprocess.run(command, cwd=args.source, stdout=stream, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError:
            print(log.read_bytes()[-8000:].decode(errors="replace"), flush=True)
            raise
    audit = read(metrics / "evaluation_audit.json")
    require(audit["status"] == "COMPLETE" and audit["ground_truth"]["sha256"] == inputs["ground_truth"]["sha256"]
            and audit["validation"]["sequences"] == lengths and audit["evaluator"]["commit"] == TRACK_EVAL_COMMIT,
            "Official GT/scope/evaluator differs from the frozen experiment")
    summary = read(metrics / "summary.json", audit["summary_sha256"])
    scores = {(row["tracker"], row["sequence"]): {key: row[key] for key in METRICS} for row in summary["results"]}
    require(summary["status"] == "PASS" and
            set(scores) == {(arm, seq) for arm in MAIN_ARMS for seq in (*lengths, "COMBINED_SEQ")},
            "Missing official TrackEval results")
    require(all(abs(scores["M0", "COMBINED_SEQ"][key] - value) <= 1e-10 for key, value in REFERENCE.items()),
            "Frozen M0 scoring does not reproduce the archived result")
    return view, metrics, scores


def read_event_maps(folder, seq, proof):
    native = checked(path_of(folder, "native_events", seq), proof["hashes"]["native_events"])
    weak = checked(path_of(folder, "weak_events", seq), proof["hashes"]["weak_events"])
    decisions = checked(path_of(folder, "native_decisions", seq), proof["hashes"]["native_decisions"])
    output = checked(audit_path(folder, seq), proof["tcmo_sha256"])
    stages = {}
    for path, fallback in ((native, ""), (weak, "W0")):
        with path.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                event = row["event"]
                if fallback and event == "committed":
                    stage = fallback
                elif not fallback and event in ("match", "recovered", "native_birth"):
                    stage = row["stage"] if event == "match" else event
                else:
                    continue
                stages[int(row["frame"]), int(row["track_id"])] = stage
    commits = {}
    for record in audit_records(output):
        for row in record["events"]:
            if row["state_committed"]:
                key = (record["frame"], row["track_id"])
                require(key not in stages and key not in commits, "Two current sources updated the same track")
                commits[key] = row
                stages[key] = "TCMO_" + row["source_key"][2]
    with decisions.open(encoding="utf-8") as stream:
        sentinel = {(row["frame"], item["track_id"]) for row in map(json.loads, stream)
                    if row["event"] == "output_index" for item in row["rows"] if item["det_index"] == -1}
    require(sentinel == set(commits), "Formal source-switch audit differs from TCMO events")
    return stages, commits


def box_xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def anchor_identity(frames, event, frame):
    """R0's strict two-prior-observation rule, using this arm's own CLEAR IDs."""
    support = Counter()
    tid = event["track_id"]
    for row in event["regular_history"]:
        prev = row["frame"]
        require(1 <= prev < frame and row["track_id"] == tid, "Invalid causal history on a TCMO commit")
        ledger = frames[prev - 1]
        gid = ledger["outputs"].get(tid, {}).get("matched_gt")
        if gid is not None and overlap(row["raw_xyxy"], box_xyxy(ledger["gt_boxes"][gid])) >= .5:
            support[gid] += 1
    if len(support) != 1:
        return None
    gid, count = support.most_common(1)[0]
    return gid if count >= 2 else None


def attribute_sequence(arm, seq, old, new, stages, commits):
    from experiments.vttiny_gmc.round3_joint.analysis import followup

    paired, uses = Counter(), {"V": Counter(), "T": Counter()}
    follow_counts = {(mod, n): Counter() for mod in "VT" for n in HORIZONS}
    direct, keys = [], set()
    paired["B_recovered_total"] = sum(stage == "recovered" for stage in stages.values())
    for a, b in zip(old, new, strict=True):
        frame = a["frame"]
        require(frame == b["frame"] and a["gt_ids"] == b["gt_ids"], "Arms disagree on official GT keys")
        before, after = set(a["coverage"]), set(b["coverage"])
        paired.update(added_hits=len(after - before), lost_hits=len(before - after), retained_hits=len(before & after))
        paired.update(FP_delta=b["counts"]["FP"] - a["counts"]["FP"],
                      FN_delta=b["counts"]["FN"] - a["counts"]["FN"], IDSW_delta=b["counts"]["IDSW"] - a["counts"]["IDSW"])
        for gid in after - before:
            tid = b["coverage"][gid]
            paired["added_" + stages.get((frame, tid), "unattributed")] += 1
            keys.add((frame, gid))
    for (frame, tid), event in sorted(commits.items()):
        present = new[frame - 1]["outputs"][tid]
        rgb = box_xyxy(present["box_xywh"])
        require(np.allclose(rgb, event["output_box"], rtol=0, atol=1e-9), "TCMO commit/output coordinates differ")
        matched = present["matched_gt"]
        baseline_covered = matched in old[frame - 1]["coverage"] if matched is not None else False
        anchored = anchor_identity(new, event, frame)
        mod = event["source_key"][2]
        use = uses[mod]
        original = anchored is not None and matched == anchored and not baseline_covered
        use.update(committed=1, immediate_tp=matched is not None, immediate_fp=matched is None,
                   immediate_added_hit=matched is not None and not baseline_covered,
                   anchored_original_m0_miss=original, history_unknown=anchored is None,
                   matched_other_than_anchor=anchored is not None and matched is not None and matched != anchored,
                   anchor_output_but_m0_already_matched=anchored is not None and matched == anchored and baseline_covered,
                   cross_modal_group=len({key[2] for key in event["group_keys"]}) > 1)
        if original:
            for horizon in HORIZONS:
                counts = followup(new, frame, tid, anchored, horizon)
                follow_counts[mod, horizon].update({k: v for k, v in counts.items() if v is not None})
                follow_counts[mod, horizon]["events"] += 1
        direct.append(dict(sequence=seq, arm=arm, frame=frame, track_id=tid, source=mod,
                           source_row=event["source_key"][3], score=event["original_score"], q=event["q"],
                           anchor_gt=anchored, matched_gt=matched, m0_already_matched=baseline_covered,
                           same_id_m0_fn=original, matched=matched is not None, matched_max_iou=present["max_iou"]))
    require(paired["added_hits"] - paired["lost_hits"] == -paired["FN_delta"], "Paired GT gain/loss does not explain FN change")
    return paired, uses, follow_counts, direct, keys


def summarize(args, bundle, checks, inputs, view, metrics, scores):
    from experiments.vttiny_gmc.round3_joint.analysis import evaluate_sequence, load_trackeval

    gt = Path(inputs["ground_truth"]["root"])
    trackeval, audit = load_trackeval(Path(inputs["trackeval"]["root"]))
    require(audit["commit"] == TRACK_EVAL_COMMIT, "Unexpected TrackEval checkout")
    out = args.root / "report"
    out.mkdir()
    usage = {(arm, mod): Counter() for arm in MAIN_ARMS for mod in "VT"}
    paired = {arm: Counter() for arm in MAIN_ARMS}
    followups = {(arm, mod, n): Counter() for arm in MAIN_ARMS for mod in "VT" for n in HORIZONS}
    per_sequence, sequence_use, event_rows, overlap_rows = [], [], [], []
    gt_instances = 0
    for seq, frames in bundle["sequences"].items():
        official = {}
        fresh = {}
        for arm in MAIN_ARMS:
            official[arm] = evaluate_sequence(trackeval, gt, view / "trackers", arm, seq, frames, out)
            counts = official[arm]["counts"]
            require(all(counts[name] == scores[arm, seq][name] for name in ("FP", "FN", "IDSW")),
                    f"CLEAR pairing differs from pooled scoring: {arm}/{seq}")
            stages, commits = read_event_maps(args.root / "full" / arm, seq, checks[arm]["sequence"][seq])
            values = attribute_sequence(arm, seq, official["M0"]["frames"], official[arm]["frames"], stages, commits)
            pair, uses, follow, direct, keys = values
            fresh[arm] = keys
            event_rows.extend(direct)
            for mod, count in uses.items():
                recorded = checks[arm]["sequence"][seq]["counts"].get("committed_" + mod, 0)
                require(count["committed"] == recorded, f"Different direct commit counts: {arm}/{seq}/{mod}")
                usage[arm, mod].update(count)
                sequence_use.append(dict(arm=arm, sequence=seq, source=mod, **count))
            for (mod, n), count in follow.items():
                followups[arm, mod, n].update(count)
            paired[arm].update(pair)
            per_sequence.append(dict(arm=arm, sequence=seq, frames=frames, **scores[arm, seq], **pair,
                                     original_id_recovered=sum(c["anchored_original_m0_miss"] for c in uses.values())))
        gt_instances += sum(len(r["gt_ids"]) for r in official["M0"]["frames"])
        both_seen = fresh["M1"] | fresh["M2"]
        overlap_rows.append(dict(sequence=seq, RGB_added=len(fresh["M1"]), IR_added=len(fresh["M2"]),
                                 both_single_arms=len(fresh["M1"] & fresh["M2"]),
                                 dual_modal_added=len(fresh["M3"]), dual_modal_only=len(fresh["M3"] - both_seen),
                                 single_arms_only=len(both_seen - fresh["M3"])))
        print(f"R1 CLEAR attribution {seq}: {frames} frames, 4 arms", flush=True)
    require(gt_instances == 179772, "Official GT positive instances differ")
    comparison = []
    for arm in MAIN_ARMS:
        count = usage[arm, "V"] + usage[arm, "T"]
        row = scores[arm, "COMBINED_SEQ"]
        require(-paired[arm]["FN_delta"] == scores["M0", "COMBINED_SEQ"]["FN"] - row["FN"]
                and all(sum(item[key] for item in per_sequence if item["arm"] == arm) == row[key]
                        for key in ("FP", "FN", "IDSW")), "Per-sequence totals differ from COMBINED_SEQ")
        comparison.append(dict(arm=arm, **row, **paired[arm], tcmo_commits=count["committed"],
                               tcmo_immediate_tp=count["immediate_tp"], tcmo_immediate_fp=count["immediate_fp"],
                               original_id_recovered=count["anchored_original_m0_miss"]))
    deltas = [dict(arm=a, reference=b, **{k: scores[a, "COMBINED_SEQ"][k] - scores[b, "COMBINED_SEQ"][k] for k in METRICS})
              for a, b in (("M1", "M0"), ("M2", "M0"), ("M3", "M0"), ("M3", "M1"), ("M3", "M2"))]
    csv_table(out / "comparison.csv", comparison, ("arm", *METRICS, "original_id_recovered"))
    csv_table(out / "deltas.csv", deltas, ("arm", "reference", *METRICS))
    csv_table(out / "per_sequence.csv", per_sequence, ("arm", "sequence", "frames", *METRICS))
    csv_table(out / "source_usage.csv", [dict(arm=a, source=m, **v) for (a, m), v in usage.items()], ("arm", "source"))
    csv_table(out / "source_usage_per_sequence.csv", sequence_use, ("arm", "sequence", "source"))
    csv_table(out / "followup.csv", [dict(arm=a, source=m, horizon=h, **v) for (a, m, h), v in followups.items()],
              ("arm", "source", "horizon"))
    csv_table(out / "coverage_overlap.csv", overlap_rows, ("sequence",))
    # This detailed ledger stays on the experiment server. It is not the evaluation input.
    csv_table(out / "private_direct_events.csv", event_rows, ("arm", "sequence", "frame", "track_id", "source"))
    write(out / "summary.json", dict(status="R1_REQUESTED_FOUR_ARMS_COMPLETE", scope=bundle["sequences"],
          input_frames_per_arm=sum(bundle["sequences"].values()), official_gt_instances=gt_instances,
          official_evaluation="VT-Tiny-MOT official test (development), RGB GT_00, pooled class, TrackEval COMBINED_SEQ",
          aggregation="unrounded percentages; paired FP/FN/IDSW are integer counts",
          original_id_definition="Actual TCMO commit matched by official CLEAR to a GT missed by M0 on that frame, with at least two strictly earlier regular raw+CLEAR matches to the same GT in the same arm and no conflicting history",
          controls_in_this_batch=["off", "shadow", "force_reject"], comparison=comparison, component_deltas=deltas,
          source_usage={f"{a}_{m}": dict(v) for (a, m), v in usage.items()},
          input_identity=PRIMARY, calibration_sha256=bundle["calibration_sha256"], mapping=bundle["mapping"],
          primary_source_commit=bundle["source_commit"], trackeval_commit=TRACK_EVAL_COMMIT,
          smoke_sha256=sha(args.root / "smoke/verification.json"), full_sha256=sha(args.root / "full/verification.json"),
          official_summary_sha256=sha(metrics / "summary.json"),
          official_evaluation_inputs_sha256=EVALUATION_SHA))
    table = ["| 组别 | HOTA | DetA | AssA | IDF1 | MOTA | FP | FN | IDSW | 原 ID 补回 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in comparison:
        parts = [row["arm"], *(f"{row[k]:.4f}" for k in METRICS[:5]),
                 *(f"{row[k]:,}" for k in (*METRICS[5:], "original_id_recovered"))]
        table.append("| " + " | ".join(parts) + " |")
    (out / "REPORT.md").write_text("# TCMO R1 四组闭环复跑\n\n"
        "VT-Tiny-MOT 官方 30 段开发评测，每组 12,590 帧。固定主融合检测、RGB ReID、GMC 变换、B、W0、"
        "R0 的 IR→RGB 粗配准和训练侧质量校准。使用同一官方 RGB 真值和 TrackEval 全量聚合。\n\n"
        + "\n".join(table) + "\n\n"
        "原 ID 补回按实际辅助提交的不同 GT 帧统计。当前由 CLEAR 命中，M0 同帧漏检，"
        "该臂同一轨迹至少两次此前常规观测的原框 IoU 和 CLEAR 均支持此 GT，且没有历史身份冲突。"
        "各臂独立回放，跨组按 GT 帧比较。\n", encoding="utf-8")
    print("R1_REQUESTED_FOUR_ARMS_COMPLETE", flush=True)


def evaluate(args, bundle):
    proof_path = args.root / "full/verification.json"
    verification = read(proof_path)
    require(verification["status"] == "R1_FOUR_ARM_REPLAY_PASS" and
            verification["bundle_sha256"] == sha(args.root / "prediction_bundle.json") and
            verification["lengths"] == bundle["sequences"] and set(verification["checks"]) == set(MAIN_ARMS),
            "Official evaluation requires all four complete fixed-input replays")
    inputs = read(args.r42 / "evaluation_inputs.json", EVALUATION_SHA)
    lengths = bundle["sequences"]
    require(inputs["sequences"] == lengths and inputs["frames"] == 12590 and all(inputs[k] == v for k, v in PRIMARY.items())
            and inputs["trackeval"]["commit"] == TRACK_EVAL_COMMIT, "Archived evaluator scope mismatch")
    checks = verification["checks"]
    expected = Path(args.r42 / "BG_W0/protocols" / (METHOD + ".json"))
    before = read(expected, REFERENCE_SHA)
    require(all(inputs["detection_fingerprints"][s] == before["detection_fingerprints"][s] for s in lengths),
            "Evaluation and prediction fusion detections differ")
    view, metrics, scores = official_evaluation(args, bundle, checks, inputs)
    summarize(args, bundle, checks, inputs, view, metrics, scores)
    folder = args.root / "report"
    write(args.root / "evaluation_complete.json", dict(status="R1_REQUESTED_FOUR_ARMS_COMPLETE",
          report_sha256={p.name: sha(p) for p in folder.iterdir() if p.is_file()},
          verification_sha256=sha(proof_path), prediction_bundle_sha256=verification["bundle_sha256"]))
