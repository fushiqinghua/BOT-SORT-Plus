"""Compare frozen R1 predictions with the original RGB and thermal GT."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np


ARMS = ("M0", "M1", "M3")
FOCUS = {"DJI_0061_2", "DJI_0327_3"}
FORWARD = 5


class Arm:
    """Join actual emitted MOT rows to their measurements and stable birth keys."""

    def __init__(self, label, seq, run, proof, scored):
        self.label, self.seq, self.frames = label, seq, scored["frames"]
        self.counts, self.switches = scored["counts"], scored["switches"]
        from assets import checked
        from run import path_of, audit_path, audit_records

        directory = run / "full" / label
        paths = {k: checked(path_of(directory, k, seq), proof["hashes"][k])
                 for k in ("native_events", "weak_events", "native_decisions")}
        audit = checked(audit_path(directory, seq), proof["tcmo_sha256"])
        self.native, self.weak, self.tcmo, self.births = {}, {}, {}, {}
        self.by_birth, self.by_source = defaultdict(dict), defaultdict(list)
        self.by_key, self.thermal_history, self.accepted = {}, defaultdict(list), {}
        self.checks = defaultdict(list)
        for event in lines(paths["native_events"]):
            kind = event["event"]
            if kind in {"match", "recovered", "native_birth"}:
                key = event["frame"], event["track_id"]
                if key in self.native and self.native[key]["det_index"] != event["det_index"]:
                    raise ValueError(f"Conflicting native association at {seq}/{label}/{key}")
                self.native[key] = event
                if kind == "native_birth":
                    prev = self.births.setdefault(event["track_id"], (event["frame"], event["det_index"]))
                    if prev != (event["frame"], event["det_index"]):
                        raise ValueError(f"Duplicate native birth for {seq}/{label}/{key}")
            elif kind == "recovery_check" and seq in FOCUS:
                self.checks[event["frame"], event["track_id"]].append(event)
        for row in lines(paths["weak_events"]):
            if row["event"] == "committed":
                self.weak[row["frame"], row["track_id"]] = row
        for row in audit_records(audit):
            for event in row["events"]:
                if event["state_committed"]:
                    self.tcmo[row["frame"], event["track_id"]] = event
        output_indices = {}
        for row in lines(paths["native_decisions"]):
            if row["event"] == "output_index":
                f = row["frame"]
                if f in output_indices:
                    raise ValueError("Duplicate native output-index frame")
                output_indices[f] = {elem["track_id"]: elem["det_index"] for elem in row["rows"]}
            elif row["event"] == "native_accepted":
                self.accepted[row["frame"], row["track_id"]] = row
        if set(output_indices) != set(range(1, len(self.frames) + 1)):
            raise ValueError("Output-index coverage differs from official frames")
        for value in self.frames:
            f = value["frame"]
            if set(value["outputs"]) != set(output_indices[f]):
                raise ValueError(f"Output-index IDs differ from TrackEval: {seq}/{label}/{f}")
            for tid, output in value["outputs"].items():
                key, di = (f, tid), output_indices[f][tid]
                t, w, n = self.tcmo.get(key), self.weak.get(key), self.native.get(key)
                if t is not None:
                    if di != -1 or w is not None or n is not None:
                        raise ValueError("Inconsistent TCMO source on a formal output")
                    modality = t["source_key"][2]
                    stage, source = "TCMO_" + modality, (modality, t["source_key"][3])
                else:
                    event = w or n
                    if di < 0 or (event and event["det_index"] != di):
                        raise ValueError("Archived native/W output references another row")
                    stage = "W0" if w else native_stage(n)
                    source = "F", di
                birth = self.births.get(tid)
                if birth is None or (f, birth) in self.by_birth:
                    raise ValueError("Missing or ambiguous stable native birth")
                box = xyxy(output["box_xywh"])
                if t is not None and not np.allclose(box, t["output_box"], rtol=0, atol=1e-9):
                    raise ValueError("TCMO and official trajectory coordinates differ")
                row = dict(f=f, tid=tid, birth=birth, source=source, stage=stage,
                           gid=output["matched_gt"], max_iou=output["max_iou"], box=box)
                self.by_key[key] = self.by_birth[f, birth] = row
                self.by_source[f, source].append(row)
                if stage == "TCMO_T":
                    self.thermal_history[tid].append(f)
        if not set(self.tcmo) <= set(self.by_key) or not set(self.weak) <= set(self.by_key):
            raise ValueError("Commit that did not reach official output")

    def current(self, f, gid):
        tid = self.frames[f - 1]["coverage"].get(gid)
        return self.by_key.get((f, tid))

    def before_ir(self, f, tid):
        frames = self.thermal_history[tid]
        at = bisect_left(frames, f)
        return frames[at - 1] if at else None


def lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        yield from map(json.loads, stream)


def native_stage(row):
    if row is None:
        return "unlogged"
    if row["event"] == "match":
        return "native_" + row["stage"]
    return "B_recovery" if row["event"] == "recovered" else row["event"]


def xyxy(box):
    x, y, width, height = map(float, box)
    return [x, y, x + width, y + height]


def center(box):
    return .5 * (np.array(box[:2]) + box[2:])


def box_state(mean):
    return np.r_[mean[:2] - mean[2:4] / 2, mean[:2] + mean[2:4] / 2].tolist()


def shifted(box, delta):
    return (np.asarray(box) + np.tile(delta, 2)).tolist()


def get_gt(path, proof):
    from assets import checked

    checked(path, proof["gt_sha256"])
    result = defaultdict(dict)
    for entry in csv.reader(path.open(encoding="utf-8-sig")):
        if not entry or float(entry[6]) == 0:
            continue
        frame, gid = (int(float(value)) for value in entry[:2])
        box = xyxy(entry[2:6])
        if not box[0] < box[2] or not box[1] < box[3] or gid in result[frame]:
            raise ValueError("Invalid or duplicate native GT box")
        result[frame][gid] = box
    if sum(map(len, result.values())) != proof["eligible_unique"]:
        raise ValueError("Thermal visible keys differ from audited GT")
    return result


def overlaps(box, targets):
    from association import iou

    keys = list(targets)
    return dict(zip(keys, iou([box], list(targets.values()))[0].tolist(), strict=True))


def unique_hit(values):
    if not values:
        return None, 0.
    top = max(values.values())
    ids = [gid for gid, value in values.items() if abs(value - top) <= 1e-12]
    return (ids[0] if top >= .5 and len(ids) == 1 else None), top


def check_original_ir(current, seq, bundle):
    from assets import checked

    entry = bundle["auxiliary"]["T"]
    receipt = entry["data"][seq]
    source = checked(receipt["path"], receipt["sha256"])
    per_frame = defaultdict(list)
    for (frame, _), event in current.tcmo.items():
        if event["source_key"][2] == "T":
            per_frame[frame].append(event)
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        count = 0
        for count, frame in enumerate(map(json.loads, stream), 1):
            if frame["frame"] != count or frame["sequence"] != seq or frame["modality"] != "T":
                raise ValueError("Cached IR frame key changed")
            for event in per_frame[count]:
                index = event["source_key"][3]
                row = frame["detections"][index]
                if (row["row_id"] != index or event["source_key"][:3] != [seq,count,"T"]
                        or event["native_box"] != row["xyxy"] or event["mapped_box"] != row["xyxy"]
                        or event["original_score"] != row["score"] or event["candidate_class"] != row["class_id"]):
                    raise ValueError("IR raw row and the archived A0 commitment are inconsistent")
        if count != len(current.frames):
            raise ValueError("Cached IR frame count changed")


def strict_events(current, base):
    from offline import anchor_identity

    result = {}
    for (f, tid), event in current.tcmo.items():
        out = current.by_key[f, tid]
        gid = anchor_identity(current.frames, event, f)
        if gid is not None and gid == out["gid"] and base.current(f, gid) is None:
            if (f, gid) in result:
                raise ValueError("Two strict recoveries for the same official GT frame")
            result[f, gid] = out
    return result


def ir_localization(current, seq, thermal, base, rgb, strict):
    """Classify an actual IR output using its independent native-box evidence."""
    from association import overlap
    from offline import anchor_identity

    rows = []
    for (f, tid), event in sorted(current.tcmo.items()):
        if event["source_key"][2] != "T":
            continue
        out = current.by_key[f, tid]
        g = current.frames[f - 1]
        vgt = {id_: xyxy(b) for id_, b in g["gt_boxes"].items()}
        t = thermal[f]
        ir_ious = overlaps(event["native_box"], t)
        ir_id, ir_max = unique_hit(ir_ious)
        anchored = anchor_identity(current.frames, event, f)
        subject = anchored if anchored is not None else ir_id
        tp = out["gid"] is not None
        target = vgt.get(subject)
        delta = None
        metrics = dict(native_anchor_iou=ir_ious.get(anchored), mapped_target_iou=None,
                       prior_target_iou=None, posterior_target_iou=None, same_shape_centered_iou=None,
                       shifted_raw_target_iou=None, shifted_posterior_target_iou=None,
                       same_gt_dx=None, same_gt_dy=None, same_gt_center_offset=None)
        adjusted = None
        if target is not None:
            metrics.update(mapped_target_iou=overlap(event["mapped_box"], target),
                           prior_target_iou=overlap(box_state(np.asarray(event["prior_mean"])), target),
                           posterior_target_iou=overlap(out["box"], target),
                           same_shape_centered_iou=overlap(shifted(out["box"], center(target) - center(out["box"])), target))
        if target is not None and subject in t:
            delta = center(target) - center(t[subject])
            prior = np.asarray(event["prior_covariance"])
            noise = np.asarray(event["noise"])
            gain = np.linalg.solve(prior[:2, :2] + noise, prior[:2, :]).T
            mean = np.asarray(event["posterior_mean"])
            adjusted = box_state(mean + gain @ delta)
            metrics.update(same_gt_dx=delta[0], same_gt_dy=delta[1], same_gt_center_offset=float(np.linalg.norm(delta)),
                           shifted_raw_target_iou=overlap(shifted(event["mapped_box"], delta), target),
                           shifted_posterior_target_iou=overlap(adjusted, target))
        if anchored is None:
            category = "history_unknown"
        elif tp:
            category = "CLEAR_anchor_TP" if out["gid"] == anchored else "CLEAR_other_gt_TP"
        elif ir_id is not None and ir_id != anchored and ir_ious.get(anchored, 0.) < .5:
            category = "native_ir_other_gt"
        elif ir_id != anchored:
            category = "native_identity_not_verified"
        elif target is None:
            category = "native_same_gt_no_rgb_label"
        elif metrics["posterior_target_iou"] >= .5:
            category = "anchor_iou_passed_CLEAR_unmatched"
        elif metrics["shifted_posterior_target_iou"] is not None and metrics["shifted_posterior_target_iou"] >= .5:
            category = "same_gt_offset_crosses_050"
        elif metrics["same_shape_centered_iou"] < .5:
            category = "same_gt_shape_below_050"
        else:
            category = "same_gt_localization_residual"
        row = dict(sequence=seq, frame=f, track_id=tid, birth_frame=out["birth"][0], birth_F_row=out["birth"][1],
                   IR_row=event["source_key"][3], score=event["original_score"], q=event["q"],
                   native_ir_best_id=ir_id, native_ir_max_iou=ir_max, trusted_anchor_gt=anchored, tested_gt=subject,
                   rgb_matched_gt=out["gid"], CLEAR_status="TP" if tp else "FP", evidence_class=category,
                   rgb_target_present=target is not None, native_target_present=subject in t,
                   rgb_target_covered_elsewhere=target is not None and current.current(f, subject) is not None and out["gid"] != subject,
                   original_ID_recovery=(f, out["gid"]) in strict, m0_target_track=tid_or_none(base.current(f, subject)),
                   m1_target_track=tid_or_none(rgb.current(f, subject)), overlap_best_rgb=out["max_iou"],
                   **metrics)
        if seq in FOCUS:
            row.update(evidence=dict(IR_box=event["native_box"], mapped_box=event["mapped_box"], rgb_target_box=target,
                                     ir_target_box=t.get(subject), prior=box_state(np.asarray(event["prior_mean"])),
                                     posterior=out["box"], offline_shifted_posterior=adjusted,
                                     group_keys=event["group_keys"], history=event["regular_history"]))
        rows.append(row)
    return rows


def tid_or_none(row):
    return row["tid"] if row else None


def row_fields(row, prefix):
    if row is None:
        return {}
    return {prefix + k: v for k, v in dict(track_id=row["tid"], birth_frame=row["birth"][0],
                                           birth_F_row=row["birth"][1], stage=row["stage"],
                                           source_mod=row["source"][0], src_row=row["source"][1],
                                           matched_gt=row["gid"], best_rgb_iou=row["max_iou"]).items()}


def strict_comparison(seq, baseline, rgb, dual, a, b):
    rows = []
    for f, gid in sorted(a.keys() | b.keys()):
        before, after = a.get((f, gid)), b.get((f, gid))
        any_before = rgb.current(f, gid)
        any_after = dual.current(f, gid)
        rows.append(dict(sequence=seq, frame=f, GT=gid, M0_track=tid_or_none(baseline.current(f, gid)),
                         change="shared" if before and after else "M3_only" if after else "M1_only",
                         M1_hit=any_before is not None, M3_hit=any_after is not None,
                         **row_fields(any_before, "M1_"), **row_fields(any_after, "M3_")))
    return rows


def match_fp_rows(a, b):
    """Cancel a common FP output at the same input row, then at the same birth."""
    aa = {key: row for key, row in a.by_key.items() if row["gid"] is None}
    bb = {key: row for key, row in b.by_key.items() if row["gid"] is None}
    pairs = Counter()
    for fields, name in ((("source", "birth"), "same_row_and_birth"),
                         (("source",), "same_row"), (("birth",), "same_birth_different_row")):
        right = defaultdict(list)
        for key, row in bb.items():
            right[tuple(row[f] for f in ("f", *fields))].append(key)
        matched = []
        for key, row in aa.items():
            possible = right[tuple(row[f] for f in ("f", *fields))]
            if possible:
                matched.append((key, possible.pop()))
        for x, y in matched:
            del aa[x]
            del bb[y]
            pairs[name] += 1
    return aa, bb, pairs


def propagation(row, m3, m1):
    f, tid = row["f"], row["tid"]
    at = m3.before_ir(f, tid)
    if at is None:
        return {}
    start = m3.by_key[at, tid]
    old = m1.by_birth.get((at, row["birth"]))
    visits = [m3.by_key.get((f2, tid)) for f2 in range(at + 1, f + 1)]
    return dict(previous_IR_frame=at, previous_IR_row=start["source"][1], gap_after_IR=f - at,
                prior_IR_in_M3_matched_GT=start["gid"], prior_IR_same_birth_M1_output=old is not None,
                continuous_M3_output_after_IR=all(v is not None for v in visits),
                M3_first_following_source=None if not visits or visits[0] is None else visits[0]["stage"])


def fp_delta_rows(seq, arms):
    a, b = arms["M1"], arms["M3"]
    old, new, pairs = match_fp_rows(a, b)
    counter = Counter(shared_fp=sum(pairs.values()), removed_fp=len(old), new_fp=len(new))
    rows = []
    for label, values, own, other in (("M3_only_FP", new, b, a), ("M1_only_FP", old, a, b)):
        for item in values.values():
            same_birth = other.by_birth.get((item["f"], item["birth"]))
            same_source = other.by_source.get((item["f"], item["source"]), [])
            source_tp = next((r for r in same_source if r["gid"] is not None), None)
            info = propagation(item, b, a) if label == "M3_only_FP" and item["stage"] != "TCMO_T" else {}
            if label == "M3_only_FP":
                counter["new_fp_" + item["stage"]] += 1
                if 0 < info.get("gap_after_IR", FORWARD + 1) <= FORWARD:
                    counter["new_nonIR_fp_with_prior_IR5"] += 1
                    if info["continuous_M3_output_after_IR"]:
                        counter["new_nonIR_fp_contiguous_after_IR5"] += 1
            if seq in FOCUS:
                rows.append(dict(sequence=seq, delta_kind=label, frame=item["f"], **row_fields(item, "FP_"),
                                 counterpart_same_source_output=bool(same_source),
                                 **row_fields(source_tp, "other_same_source_TP_"),
                                 **row_fields(same_birth, "other_same_birth_"), **info))
    if len(new) - len(old) != b.counts["FP"] - a.counts["FP"]:
        raise ValueError("Per-row FP delta does not reconcile to official CLEAR")
    return counter, rows, old, new


def switch_delta_rows(seq, arms):
    a, b = arms["M1"], arms["M3"]
    before = {(r["frame"], r["gt_id"]): r for r in a.switches}
    after = {(r["frame"], r["gt_id"]): r for r in b.switches}
    rows, exposure = [], Counter(M3_only_switch=len(after.keys() - before.keys()),
                                M1_only_switch=len(before.keys() - after.keys()), shared_switch=len(before.keys() & after.keys()))
    for f, gid in sorted(before.keys() ^ after.keys()):
        label = "M3" if (f, gid) in after else "M1"
        info = (after if label == "M3" else before)[f, gid]
        owner = arms[label]
        prev_f = info["previous_frame"]
        prev, curr = owner.current(prev_f, gid), owner.current(f, gid)
        if curr["tid"] != info["current_track_id"] or prev["tid"] != info["previous_track_id"]:
            raise ValueError("Switch ledger does not match official CLEAR")
        other = a if label == "M3" else b
        parent = propagation(curr, b, a) if label == "M3" and curr["stage"] != "TCMO_T" else {}
        earlier_track_ir = b.before_ir(f, prev["tid"]) if label == "M3" else None
        exposure[label + "_only_switch_" + curr["stage"]] += 1
        rows.append(dict(sequence=seq, frame=f, GT=gid, switch_only=label, previous_CLEAR_frame=prev_f,
                         **row_fields(prev, "prev_"), **row_fields(curr, "curr_"), **parent,
                         previous_id_latest_IR_frame=earlier_track_ir,
                         **row_fields(other.current(f, gid), "other_same_GT_"),
                         **row_fields(other.current(prev_f, gid), "other_prev_same_GT_"),
                         **row_fields(arms["M0"].current(f, gid), "M0_same_GT_")))
    if exposure["M3_only_switch"] - exposure["M1_only_switch"] != b.counts["IDSW"] - a.counts["IDSW"]:
        raise ValueError("Switch delta differs from official counts")
    return exposure, rows


def path_for(arm, from_frame, to_frame, birth, gid):
    result = []
    start = max(1, from_frame)
    for f in range(start, min(len(arm.frames), to_frame) + 1):
        current = arm.by_birth.get((f, birth))
        matched = arm.current(f, gid) if gid is not None else None
        tid = tid_or_none(current)
        accepted = arm.accepted.get((f, tid))
        recovery = arm.native.get((f, tid))
        if recovery is not None and recovery["event"] != "recovered":
            recovery = None
        result.append(dict(frame=f, same_birth=current, GT_owner=matched, native_in=accepted, recovered=recovery))
    return result


def focus_proof(rows, switches, ir, arms):
    result = dict(fp_chain=[], switches=[], IR_geometry=[])
    for row in rows:
        if row["delta_kind"] != "M3_only_FP" or not 0 < row.get("gap_after_IR", FORWARD + 1) <= FORWARD:
            continue
        f, t = row["frame"], row["previous_IR_frame"]
        birth = row["FP_birth_frame"], row["FP_birth_F_row"]
        gid = row["prior_IR_in_M3_matched_GT"]
        result["fp_chain"].append(dict(frame=f, first_IR_frame=t, track=row["FP_track_id"],
                                       prior_IR_GT=gid, context={k: path_for(arm, t - 1, f + 1, birth, gid) for k, arm in arms.items()}))
    for row in switches:
        f, pf, gid = row["frame"], row["previous_CLEAR_frame"], row["GT"]
        new = row["curr_birth_frame"], row["curr_birth_F_row"]
        old = row["prev_birth_frame"], row["prev_birth_F_row"]
        result["switches"].append(dict(frame=f, GT=gid, switch_only=row["switch_only"],
                                       context_new={k: path_for(arm, min(pf - 1, f - 3), f + 1, new, gid) for k, arm in arms.items()},
                                       context_old={k: path_for(arm, min(pf - 1, f - 3), f + 1, old, gid) for k, arm in arms.items()}))
    for row in ir:
        f, gid = row["frame"], row["tested_gt"]
        key = row["birth_frame"], row["birth_F_row"]
        result["IR_geometry"].append(dict(row, context={k: path_for(arm, f - 1, f + 2, key, gid) for k, arm in arms.items()}))
    return result


def count_stat(arm):
    return Counter(r["stage"] for r in arm.by_key.values() if r["gid"] is None)


def report_table(path, rows, leading):
    cols = list(leading) + sorted({k for row in rows for k in row} - set(leading))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, cols, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "output", "source", "r0", "evaluation", "ir-root", "identity"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.run / "implementation"), str(args.source), str(args.source / "tools")]
    from assets import EVALUATION_SHA, MAPPING_SHA, MODALITIES, read, require, sha, checked, write
    from experiments.vttiny_gmc.round3_joint.analysis import evaluate_sequence, load_trackeval

    rs = args.run
    complete = read(rs / "evaluation_complete.json")
    full = read(rs / "full/verification.json", complete["verification_sha256"])
    bundle = read(rs / "prediction_bundle.json", complete["prediction_bundle_sha256"])
    r1 = read(rs / "report/summary.json", complete["report_sha256"]["summary.json"])
    e = read(args.evaluation, EVALUATION_SHA)
    identity = read(args.identity)
    proof_by_seq = {row["sequence"]: row["per_modality"] for row in identity["by_sequence"]}
    verified = full["checks"]
    require(complete["status"] == "R1_REQUESTED_FOUR_ARMS_COMPLETE" and full["status"] == "R1_FOUR_ARM_REPLAY_PASS"
            and full["lengths"] == e["sequences"] == bundle["sequences"] and len(full["lengths"]) == 30
            and sum(full["lengths"].values()) == 12590 and identity["frozen_mapping_sha256"] == MAPPING_SHA
            and identity["status"] == "COMPLETE_KEYS_ONLY" and set(proof_by_seq) == set(full["lengths"]),
            "Existing official R1/paired native reference scope differs")
    require(read(args.r0 / "assets/mapping.json", MAPPING_SHA)["matrix"] == np.eye(3).tolist(),
            "Thermal residual geometry assumes the locked A0 identity")
    metrics = read(rs / "metrics/summary.json", r1["official_summary_sha256"])
    scores = {(row["sequence"], row["tracker"]): row for row in metrics["results"]}
    trackeval, scorer = load_trackeval(Path(e["trackeval"]["root"]))
    require(scorer["commit"] == e["trackeval"]["commit"] == r1["trackeval_commit"], "Wrong TrackEval")
    gt_root, trackers = Path(e["ground_truth"]["root"]), rs / "eval_input/trackers"
    args.output.mkdir(parents=True)
    seq_results, stage_rows, strict_focus, ir_results, switch_rows, fp_rows, per_frame = [], [], [], [], [], [], []
    focus_evidence = {}
    all_totals, two_totals = Counter(), Counter()
    for seq, length in full["lengths"].items():
        checked(gt_root / seq / "gt/gt.txt", e["ground_truth"]["sha256"][seq])
        require(e["ground_truth"]["sha256"][seq] == proof_by_seq[seq]["rgb"]["gt_sha256"], "R0/R1 RGB GT differs")
        ir = get_gt(args.ir_root / seq / "gt/gt.txt", proof_by_seq[seq]["ir"])
        arms = {}
        for label in ARMS:
            proof = verified[label]["sequence"][seq]
            checked(trackers / label / "data" / (seq + ".txt"), proof["hashes"]["mot"])
            official = evaluate_sequence(trackeval, gt_root, trackers, label, seq, length, args.output)
            require(all(official["counts"][key] == scores[seq, label][key] for key in ("FP", "FN", "IDSW")),
                    f"Official CLEAR counts differ at {seq}/{label}")
            arms[label] = Arm(label, seq, rs, proof, official)
        base, rgb, dual = (arms[label] for label in ARMS)
        check_original_ir(dual, seq, bundle)
        a, b = strict_events(rgb, base), strict_events(dual, base)
        strict = strict_comparison(seq, base, rgb, dual, a, b)
        fp_counts, errors, _, _ = fp_delta_rows(seq, arms)
        switch_counts, switches = switch_delta_rows(seq, arms)
        ts = ir_localization(dual, seq, ir, base, rgb, b)
        ir_results.extend({k: v for k, v in row.items() if k != "evidence"} for row in ts)
        a_stage, b_stage = count_stat(rgb), count_stat(dual)
        for stage in sorted(a_stage.keys() | b_stage.keys()):
            stage_rows.append(dict(sequence=seq, stage=stage, M1_FP=a_stage[stage], M3_FP=b_stage[stage],
                                   delta=b_stage[stage] - a_stage[stage]))
        switch_rows.extend(switches)
        info = Counter(FP_delta=dual.counts["FP"] - rgb.counts["FP"],
                       FN_delta=dual.counts["FN"] - rgb.counts["FN"], IDSW_delta=dual.counts["IDSW"] - rgb.counts["IDSW"],
                       M1_strict=len(a), M3_strict=len(b), strict_M3_not_M1=len(b.keys()-a.keys()),
                       strict_M1_not_M3=len(a.keys()-b.keys()), strict_both=len(a.keys()&b.keys()),
                       strict_M3_IR=sum(r["stage"] == "TCMO_T" for r in b.values()),
                       strict_M3_IR_and_M1_FN=sum(r["stage"] == "TCMO_T" and rgb.current(f, gid) is None
                                               for (f, gid), r in b.items()),
                       strict_M3_RGB_and_M1_FN=sum(r["stage"] == "TCMO_V" and rgb.current(f, gid) is None
                                                for (f, gid), r in b.items()))
        info.update(fp_counts)
        info.update(switch_counts)
        info.update(Counter("IR_commit_" + row["CLEAR_status"] for row in ts))
        if seq in FOCUS:
            strict_focus.extend(strict)
            fp_rows.extend(errors)
            focus_evidence[seq] = focus_proof(errors, switches, ts, arms)
            two_totals.update(info)
            for f in range(1, length + 1):
                row = dict(sequence=seq, frame=f, valid_rgb=len(base.frames[f - 1]["gt_ids"]), valid_ir=len(ir[f]))
                for name, arm in arms.items():
                    for key, count in arm.frames[f - 1]["counts"].items():
                        row[name + "_" + key] = count
                per_frame.append(row)
        all_totals.update(info)
        seq_results.append(dict(sequence=seq, frames=length, **{name + "_" + key: scores[seq, name][key]
                                         for name in ARMS for key in ("HOTA","IDF1","MOTA","FP","FN","IDSW")}, **info))
        print(f"{seq}: \u0394FP {info['FP_delta']:+d}, \u0394IDSW {info['IDSW_delta']:+d}, IR {len(ts)}", flush=True)
    require((all_totals["FP_delta"], all_totals["FN_delta"], all_totals["IDSW_delta"]) == (69,-40,9),
            "Forensics does not reconcile with the scientific comparison")
    official = {row["arm"]: row for row in r1["comparison"]}
    require(all(all_totals[name + "_strict"] == official[name]["original_id_recovered"] for name in ("M1","M3"))
            and sum(x["delta"] for x in stage_rows) == all_totals["FP_delta"]
            and len(ir_results) == r1["source_usage"]["M3_T"]["committed"], "Stage/source accounting differs from R1")
    classifications = {}
    for name, subset in (("all", ir_results), ("focus", [r for r in ir_results if r["sequence"] in FOCUS])):
        classifications[name] = {state: dict(Counter(r["evidence_class"] for r in subset if r["CLEAR_status"] == state))
                                 for state in ("TP", "FP")}
    stages = defaultdict(Counter)
    for r in stage_rows:
        for name in ("all", "focus") if r["sequence"] in FOCUS else ("all",):
            stages[name][r["stage"]] += r["delta"]
    for name, rows, cols in (
            ("per_sequence.csv", seq_results, ("sequence","frames")),
            ("fp_stage_deltas.csv", stage_rows, ("sequence","stage","M1_FP","M3_FP","delta")),
            ("ir_commits.csv", ir_results, ("sequence","frame","track_id","IR_row","evidence_class","CLEAR_status")),
            ("strict_id_focus.csv", strict_focus, ("sequence","frame","GT","change")),
            ("fp_changes_focus.csv", fp_rows, ("sequence","frame","delta_kind","FP_track_id","FP_stage")),
            ("switch_changes.csv", switch_rows, ("sequence","frame","GT","switch_only")),
            ("focus_frame_trace.csv", per_frame, ("sequence","frame"))):
        report_table(args.output / name, rows, cols)
    write(args.output / "focus_evidence.json", focus_evidence)
    write(args.output / "summary.json", dict(status="R1_FROZEN_FORENSICS_COMPLETE", full=all_totals,
          focus=two_totals, stages=stages, classification=classifications, prediction_rerun=False, R2_run=False,
          info=dict(FP_pairing="same observation row and birth, then same observation row, then same native birth",
                    track_birth_key="(native birth frame, frozen detector row) within a sequence",
                    IR_shift_diagnostic="frozen 2D Kalman gain times paired-GT center difference, using archived prior; offline diagnostic only",
                    after_IR_max=FORWARD, membership="CLEAR switch event key (sequence,frame,GT id)", trackeval=scorer["commit"],
                    auxiliary_ir_manifest_sha256=MODALITIES["T"]["manifest"])))
    write(args.output / "complete.json", dict(status="R1_FROZEN_FORENSICS_COMPLETE",
          source_sha256=sha(Path(__file__)), prediction_report_sha256=sha(rs / "report/summary.json"),
          full_verification_sha256=sha(rs / "full/verification.json"), paired_gt_receipt_sha256=sha(args.identity),
          files_sha256={p.name: sha(p) for p in sorted(args.output.iterdir())}))
    print("R1_FROZEN_FORENSICS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
