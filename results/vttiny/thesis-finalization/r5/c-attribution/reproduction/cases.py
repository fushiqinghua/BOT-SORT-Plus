"""Create focused case ledgers from the official CLEAR matches and exact detection rows."""

from collections import defaultdict
import csv
import json
from pathlib import Path


WINDOWS = {
    "DJI_0327_3": (("weak_state_feedback", 225, 239, 16, 55),),
    "DJI_0339_2": (("native_low_continuation", 46, 56, None, 2),
                   ("weak_anchor_constraint", 94, 100, None, 2)),
}
ACTIONS = {"recovered": "B_recovery", "native_birth": "native_birth", "motion_output": "motion_output"}
AUDIT_FIELDS = ("event", "source", "stage", "det_index", "raw_score", "state_committed", "output_only",
                "prior_gt", "prior_gt_frame", "previous_regular_observations", "history_frames", "native_iou",
                "anchor_not_ready", "anchor_box_mismatch", "anchor_prediction_mismatch", "anchor_support_bypassed")


def cache_frames(caches):
    if isinstance(caches, dict) and "frames" in caches:
        caches = caches["frames"]
    if isinstance(caches, dict):
        return {int(frame): detections for frame, detections in caches.items()}
    return {row["frame"]: row["detections"] for row in caches}


def group(events, seq):
    rows = defaultdict(list)
    for arm, entries in events.items():
        for row in entries:
            if row.get("sequence", seq) == seq and "track_id" in row and "frame" in row:
                rows[arm, row["frame"], row["track_id"]].append(row)
    return rows


def source(row):
    kind = row.get("event")
    if kind == "match":
        return ("native_" + row["stage"], row["stage"])
    if kind == "committed":
        stateful = row.get("state_committed", not row.get("output_only", False))
        return ("W_measurement" if stateful else "W_emit_only", "weak")
    if kind in ACTIONS:
        return ACTIONS[kind], ACTIONS[kind]
    if "source" in row:
        return row["source"], row.get("stage")
    return None, None


def output_indices(decisions_by_arm, seq):
    indices = {}
    for arm, rows in decisions_by_arm.items():
        for row in rows:
            if row.get("sequence", seq) != seq or row["event"] != "output_index":
                continue
            for item in row["rows"]:
                key = arm, row["frame"], item["track_id"]
                value = item["det_index"]
                if key in indices and indices[key] != value:
                    raise ValueError(f"Conflicting output source index for {key}")
                indices[key] = value
    return indices


def index(row):
    value = row.get("det_index")
    return None if value is None or value < 0 else value


def provenance(key, output, published, attribution, native, weak, raw_frames):
    candidate_rows = [*attribution[key], *weak[key], *native[key]]
    evidence = [{field: row[field] for field in AUDIT_FIELDS if field in row} for row in candidate_rows]
    if output is None:
        return {"source": None, "stage": None, "det_index": None, "raw_score": None,
                "det_box_xyxy": None, "det_lookup": "no_output", "state_committed": None,
                "event_evidence": evidence}

    actions = [row for row in candidate_rows if source(row)[0] is not None]
    det_id = published.get(key)
    if key in published:
        det_id = det_id if det_id >= 0 else None
        actions = [row for row in actions if index(row) == det_id]
        lookup = "published_output_index" if det_id is not None else "output_without_detection"
    else:
        options = {index(row) for row in actions}
        det_id = options.pop() if len(options) == 1 else None
        lookup = "unique_recorded_acceptance" if det_id is not None else "unresolved"
    accepted = actions[0] if actions and all(index(row) == det_id for row in actions) else {}
    kind, stage = source(accepted)
    if lookup == "unresolved" and kind == "motion_output":
        lookup = "recorded_motion_output"
    state_committed = accepted.get("state_committed", {"W_measurement": True, "W_emit_only": False}.get(kind))
    detection = None
    if det_id is not None:
        raw = raw_frames[key[1]]
        if det_id >= len(raw):
            raise ValueError(f"Output detector row outside the frozen cache: {key}/{det_id}")
        detection = raw[det_id]
    return {"source": kind, "stage": stage, "det_index": det_id,
            "raw_score": None if detection is None else float(detection[4]),
            "det_box_xyxy": None if detection is None else [float(v) for v in detection[:4]],
            "det_lookup": lookup, "state_committed": state_committed, "event_evidence": evidence}


def window_rows(seq, spec, results, attribution, native, weak, published, raw_frames):
    name, start, end, target, focus = spec
    for t in range(start, end + 1):
        for arm, result in results.items():
            frame = result["frames"][t - 1]
            if frame["frame"] != t:
                raise ValueError(f"Noncontiguous CLEAR frames at {seq}/{arm}/{t}")
            target_present = target is not None and target in frame["gt_ids"]
            target_track = frame["coverage"].get(target)
            track_ids = [focus]
            if target_track is not None and target_track != focus:
                track_ids.append(target_track)
            for tid in track_ids:
                out = frame["outputs"].get(tid)
                yield {"sequence": seq, "case": name, "frame": t, "arm": arm, "focus_track_id": focus,
                       "track_id": tid, "track_role": "focus_track" if tid == focus else "other_target_match",
                       "target_gt_id": target, "target_present": target_present if target is not None else None,
                       "target_matched_track_id": target_track,
                       "target_gt_box_xywh": frame["gt_boxes"].get(target),
                       "target_iou": None if out is None else out["gt_ious"].get(target),
                       "clear_status": out["status"] if out is not None else "no_output",
                       "matched_gt": out["matched_gt"] if out is not None else None,
                       "nearest_gt": out["nearest_gt"] if out is not None else None,
                       "max_iou": out["max_iou"] if out is not None else None,
                       "output_box_xywh": out["box_xywh"] if out is not None else None,
                       "frame_TP": frame["counts"]["TP"], "frame_FP": frame["counts"]["FP"],
                       "frame_FN": frame["counts"]["FN"], "frame_IDSW": frame["counts"]["IDSW"],
                       **provenance((arm, t, tid), out, published, attribution, native, weak, raw_frames)}


def switch_rows(seq, results, base, attribution, native, weak, published, raw_frames):
    switches = {arm: {(row["frame"], row["gt_id"]): row for row in result["switches"]}
                for arm, result in results.items()}
    for arm, result in results.items():
        if len(switches[arm]) != len(result["switches"]) or len(switches[arm]) != result["counts"]["IDSW"]:
            raise ValueError(f"Unreconciled official ID switches: {seq}/{arm}")
    universe = sorted(set().union(*switches.values()))
    for t, gt in universe:
        base_switch = (t, gt) in switches[base]
        base_track = results[base]["frames"][t - 1]["coverage"].get(gt)
        for arm, result in results.items():
            frame = result["frames"][t - 1]
            switch = switches[arm].get((t, gt))
            tid = frame["coverage"].get(gt)
            out = frame["outputs"].get(tid)
            if switch is not None and tid != switch["current_track_id"]:
                raise ValueError(f"Switch and CLEAR match disagree: {seq}/{arm}/{t}/{gt}")
            state = ("shared" if switch and base_switch else "arm_only" if switch else
                     "reference_only" if base_switch else "neither")
            yield {"sequence": seq, "arm": arm, "reference": base, "frame": t, "gt_id": gt,
                   "is_switch": switch is not None, "reference_switch": base_switch, "comparison": state,
                   "previous_track_id": switch["previous_track_id"] if switch is not None else None,
                   "previous_frame": switch["previous_frame"] if switch is not None else None,
                   "matched_track_id": tid, "reference_matched_track_id": base_track,
                   "gt_covered": tid is not None, "gt_box_xywh": frame["gt_boxes"].get(gt),
                   "match_iou": out["gt_ious"][gt] if out is not None else None,
                   **provenance((arm, t, tid), out, published, attribution, native, weak, raw_frames)}


def csv_value(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return value


def dump_csv(path, rows, fallback=()):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else fallback, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(value) for key, value in row.items()})


def write_cases(output, seq, results, event_rows, caches, base="BG_R_low10", *,
                native_by_arm=None, decisions_by_arm=None, weak_by_arm=None):
    """Write offline case and identity-switch tables. Raw images and GT files are never copied."""
    if seq not in WINDOWS:
        return None
    if base not in results:
        raise ValueError(f"Missing reference arm {base}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw_frames = cache_frames(caches)
    by_arm = defaultdict(list)
    for row in event_rows:
        by_arm[row["arm"]].append(row)
    attribution = group(by_arm, seq)
    native = group(native_by_arm or {}, seq)
    weak = group(weak_by_arm or {}, seq)
    published = output_indices(decisions_by_arm or {}, seq)
    windows = WINDOWS[seq]
    frames = [row for window in windows for row in window_rows(seq, window, results, attribution, native, weak,
                                                              published, raw_frames)]
    switches = list(switch_rows(seq, results, base, attribution, native, weak, published, raw_frames))
    frame_file, switch_file, receipt = (output / f"{seq}_{suffix}" for suffix in ("frames.csv", "switches.csv", "cases.json"))
    dump_csv(frame_file, frames)
    dump_csv(switch_file, switches, fallback=("sequence", "arm", "reference", "frame", "gt_id", "is_switch"))
    document = {"schema": "r5c_case_ledger_v1", "sequence": seq, "reference": base,
                "windows": [{"case": name, "start": low, "end": high, "gt_id": gt, "focus_track_id": tid}
                            for name, low, high, gt, tid in windows],
                "track_id_scope": "Track IDs apply within each arm. Switch comparison uses sequence/frame/GT ID.",
                "clear_status_scope": "FP records an unmatched official output. Object identity remains unverified.",
                "sequence_clear": {arm: result["counts"] for arm, result in results.items()},
                "frames": frames, "switches": switches}
    receipt.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8", newline="\n")
    return {"sequence": seq, "frame_rows": len(frames), "switch_comparison_rows": len(switches),
            "switch_counts": {arm: result["counts"]["IDSW"] for arm, result in results.items()},
            "files": [path.name for path in (frame_file, switch_file, receipt)]}
