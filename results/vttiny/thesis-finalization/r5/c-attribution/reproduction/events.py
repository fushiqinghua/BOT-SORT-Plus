"""Join replay provenance to the pinned CLEAR ledger after prediction."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np


HORIZONS = (1, 3, 5, 10)
LOW_STAGE = {"low", "native_low", "native_low_association"}


def _records(path):
    if path is None or not Path(path).is_file():
        return None
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _detections(cache, length):
    if cache is None:
        return None
    if not isinstance(cache, dict):
        from botsort_plus.io import read_detection_cache

        cache = read_detection_cache(cache)
    rows = ({row["frame"]: row["detections"] for row in cache["frames"]}
            if "frames" in cache else {int(frame): rows for frame, rows in cache.items()})
    if set(rows) != set(range(1, length + 1)):
        raise ValueError("Detection-cache frames differ from the CLEAR sequence")
    return {frame: np.asarray(data, dtype=np.float32).reshape(-1, 6) for frame, data in rows.items()}


def _receipt(path):
    if path is None or not Path(path).is_file():
        return {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream).get("counts", {})


def _register(table, row, description):
    key = (int(row["frame"]), int(row["track_id"]))
    if key in table and table[key]["det_index"] != row["det_index"]:
        raise ValueError(f"Conflicting {description} detector rows at {key}")
    table[key] = row


def _load_arm(seq, arm, result, paths, detections):
    frames = result["frames"]
    native = _records(paths.get("native"))
    decision = _records(paths.get("decisions"))
    weak = _records(paths.get("weak"))
    counts = _receipt(paths.get("receipt"))
    associations, commitments, indices = {}, {}, {}
    for source in (decision or [], native or []):
        for row in source:
            kind = row["event"]
            if row.get("sequence", seq) != seq:
                raise ValueError(f"Unexpected sequence in native log for {arm}/{seq}")
            if kind in ("native_accepted", "match", "native_birth", "recovered"):
                if not 1 <= row["frame"] <= len(frames):
                    raise ValueError(f"Association frame out of range for {arm}/{seq}")
                _register(associations, row, "association")
            elif kind == "output_index":
                frame = row["frame"]
                if frame in indices or not 1 <= frame <= len(frames):
                    raise ValueError(f"Invalid output-index frame for {arm}/{seq}/{frame}")
                index = {int(item["track_id"]): int(item["det_index"]) for item in row["rows"]}
                if len(index) != len(row["rows"]) or set(index) != set(frames[frame - 1]["outputs"]):
                    raise ValueError(f"Output-index IDs differ from official MOT for {arm}/{seq}/{frame}")
                indices[frame] = index
    for row in weak or []:
        if row["event"] != "committed":
            continue
        frame, tid = row["frame"], row["track_id"]
        if not 1 <= frame <= len(frames) or tid not in frames[frame - 1]["outputs"]:
            raise ValueError(f"W commitment lacks an actual output for {arm}/{seq}/{frame}/{tid}")
        if (frame, tid) in commitments:
            raise ValueError(f"Duplicate W commitment for {arm}/{seq}/{frame}/{tid}")
        _register(commitments, row, "W commitment")
    for label, count in (("frames", len(frames)), ("committed", len(commitments)),
                         ("weak_outputs_emitted", len(commitments)),
                         ("weak_state_updates", sum(row.get("state_committed", True) for row in commitments.values()))):
        if label in counts and count != counts[label]:
            raise ValueError(f"Receipt count differs for {arm}/{seq}/{label}")
    if indices and set(indices) != set(range(1, len(frames) + 1)):
        raise ValueError(f"Incomplete output-index log for {arm}/{seq}")

    sources, origins, by_detection = {}, {}, {}
    low_threshold = paths.get("low_threshold")
    if low_threshold is None:
        key = arm.lower()
        low_threshold = .075 if key.endswith("low075") else .05 if key.endswith(("low05", "lower_low")) else .1
    for value in frames:
        frame = value["frame"]
        by_detection[frame] = defaultdict(list)
        for tid in value["outputs"]:
            key = frame, tid
            event = commitments.get(key) or associations.get(key)
            idx = indices[frame][tid] if frame in indices else event.get("det_index") if event else None
            if frame in indices and event and event.get("det_index") != idx:
                raise ValueError(f"Output/association detector row differs for {arm}/{seq}/{frame}/{tid}")
            score = _score(detections, frame, idx, arm, seq)
            stage = _stage(event)
            evidence = "output_index" if frame in indices else "associated_event" if event else "unavailable"
            sources[key] = dict(det_index=idx, raw_score=score, stage=stage, row_evidence=evidence)
            if isinstance(idx, int) and idx >= 0:
                by_detection[frame][idx].append(tid)
            if key in commitments:
                state = event.get("state_committed", True)
                if type(state) is not bool or event.get("prediction", False) or (score is not None and score != event["raw_score"]):
                    raise ValueError(f"W event is not an exact cached measurement for {arm}/{seq}/{frame}/{tid}")
                origins[key] = ("W_measurement" if state else "W_emit_only", state)
            elif event and event["event"] == "recovered":
                origins[key] = ("B_recovery", True)
            elif stage in LOW_STAGE and low_threshold < .1 and score is not None and low_threshold < score <= .1:
                origins[key] = ("lower_low_admission", True)
    for (frame, tid), event in associations.items():
        key = frame, tid
        if event["event"] == "recovered" and key not in origins:
            idx = event.get("det_index")
            sources[key] = dict(det_index=idx, raw_score=_score(detections, frame, idx, arm, seq),
                                stage="B_recovery", row_evidence="accepted_event_without_output")
            origins[key] = ("B_recovery", True)
    return dict(sources=sources, origins=origins, by_detection=by_detection,
                weak_log=weak is not None, native_log=native is not None, decisions_log=decision is not None,
                full_output_indices=bool(indices), low_threshold=low_threshold)


def _stage(event):
    if event is None:
        return "unlogged"
    if event["event"] == "committed":
        return "W0" if event.get("state_committed", True) else "W0_emit_only"
    if event["event"] == "recovered":
        return "B_recovery"
    return event.get("stage", event["event"])


def _score(detections, frame, idx, arm, seq):
    if detections is None or idx is None or idx == -1:
        return None
    if type(idx) is not int or not 0 <= idx < len(detections[frame]):
        raise ValueError(f"Detector row outside the frozen cache for {arm}/{seq}/{frame}/{idx}")
    return float(detections[frame][idx, 4])


def _continuation(frames, frame, tid, anchor_gt):
    from experiments.vttiny_gmc.round3_joint.analysis import followup

    output = {}
    for horizon in HORIZONS:
        window = followup(frames, frame, tid, anchor_gt, horizon)
        output.update({f"next{horizon}_{key}": value for key, value in window.items()})
        if frame + horizon > len(frames):
            status = "right_censored"
        elif anchor_gt is None:
            status = "unknown_prior_identity"
        else:
            later = frames[frame + horizon - 1]
            hit = later["coverage"].get(anchor_gt)
            status = ("same_id_TP" if hit == tid else "other_id_TP" if hit is not None else
                      "GT_present_FN" if anchor_gt in later["gt_ids"] else "GT_absent")
        output[f"at_plus{horizon}"] = status
    return output


def _events(seq, arm, reference, result, ref_result, own):
    frames = result["frames"]
    rows, downstream = [], []
    last_gt, last_origin, last_weak, previous_output, contiguous = {}, {}, {}, {}, {}
    by_frame = defaultdict(dict)
    for (frame, tid), info in own["origins"].items():
        by_frame[frame][tid] = info
    for value, before in zip(frames, ref_result["frames"], strict=True):
        frame = value["frame"]
        for tid, (source, state) in by_frame[frame].items():
            track = value["outputs"].get(tid)
            gid = track["matched_gt"] if track else None
            prior_gt, prior_frame = last_gt.get(tid, (None, None))
            previous_w = last_weak.get(tid)
            history = [item["outputs"].get(tid, {}).get("matched_gt") for item in frames[max(0, frame - 6):frame - 1]]
            matches = [gid for gid in history if gid is not None]
            stable_gt = matches[0] if len(matches) >= 2 and len(set(matches)) == 1 else None
            stage = own["sources"][frame, tid]
            status = track["status"] if track else "not_emitted"
            outcome = (status if gid is None else "TP_prior_GT_unknown" if prior_gt is None else
                       "TP_same_prior_GT" if gid == prior_gt else "TP_different_prior_GT")
            rows.append(dict(arm=arm, sequence=seq, frame=frame, track_id=tid, source=source, **stage,
                             state_committed=state, matched_gt=gid, clear_status=status, clear_outcome=outcome,
                             prior_gt=prior_gt, prior_gt_frame=prior_frame,
                             stable_GT_in_previous_five_frames=stable_gt, recent_clear_hits=len(matches),
                             max_iou=track["max_iou"] if track else None,
                             matched_iou=track["gt_ious"].get(gid) if gid is not None else None,
                             reference_arm=reference, newly_covered=gid is not None and gid not in before["coverage"],
                             reference_track_id=before["coverage"].get(gid),
                             previous_weak_frame=previous_w, previous_weak_gap=frame - previous_w if previous_w else None,
                             **_continuation(frames, frame, tid, prior_gt)))
            last_origin[tid] = (frame, source, state)
            contiguous[tid] = True
            if source in ("W_measurement", "W_emit_only"):
                last_weak[tid] = frame
        for tid, track in value["outputs"].items():
            gid = track["matched_gt"]
            if tid in last_origin:
                origin_frame, source, origin_state = last_origin[tid]
                gap = frame - origin_frame
                connected = contiguous[tid] and previous_output.get(tid) == frame - 1
                within_window = 1 <= gap <= max(HORIZONS)
                if gid is None and gap > 0 and (within_window or connected):
                    downstream.append(dict(arm=arm, sequence=seq, frame=frame, track_id=tid,
                                           origin_frame=origin_frame, previous_origin=source, offset=gap,
                                           origin_state_committed=origin_state, within_next_10_frames=within_window,
                                           contiguous_FP_since_origin=connected,
                                           **own["sources"][frame, tid], max_iou=track["max_iou"],
                                           interpretation="same_run_ID_context_only"))
                if gap > 0:
                    contiguous[tid] = connected and gid is None
            if gid is not None:
                last_gt[tid] = (gid, frame)
            previous_output[tid] = frame
    return rows, downstream


def _fp_rows(seq, arm, reference, results, ledgers):
    for value, before in zip(results[arm]["frames"], results[reference]["frames"], strict=True):
        frame = value["frame"]
        own = ledgers[arm]["by_detection"][frame]
        other = ledgers[reference]["by_detection"][frame]
        full_reference_pairing = (len(other) == len(before["outputs"])
                                  and all(len(tids) == 1 for tids in other.values()))
        for tid, track in value["outputs"].items():
            if track["status"] != "FP":
                continue
            logged = ledgers[arm]["sources"][frame, tid]
            idx = logged["det_index"]
            alternate = other.get(idx, ())
            reference_tid = None
            if idx is None or idx < 0 or len(own.get(idx, ())) != 1 or len(alternate) > 1:
                category = "unpaired"
            elif len(alternate) == 1:
                reference_tid = alternate[0]
                category = "both_FP" if before["outputs"][reference_tid]["status"] == "FP" else "other_TP"
            elif full_reference_pairing:
                category = "other_no_output_for_detection"
            else:
                category = "unpaired"
            origin = ledgers[arm]["origins"].get((frame, tid), (None, None))[0]
            yield dict(sequence=seq, frame=frame, track_id=tid, arm=arm, reference_arm=reference,
                       paired_reference_tid=reference_tid, pairing=category, origin=origin,
                       max_iou=track["max_iou"], **logged)


def _switch_rows(seq, arm, reference, results, ledgers):
    names = (arm, reference)
    switches = {name: {(row["frame"], row["gt_id"]): row for row in results[name]["switches"]} for name in names}
    previous_matches = {name: {} for name in names}
    requested = set(switches[arm]) | set(switches[reference])
    snapshots = defaultdict(dict)
    for name in names:
        for value in results[name]["frames"]:
            frame = value["frame"]
            for gid in value["gt_ids"]:
                hit = value["coverage"].get(gid)
                if (frame, gid) in requested:
                    snapshots[frame, gid][name] = hit, previous_matches[name].get(gid, (None, None))
                if hit is not None:
                    previous_matches[name][gid] = hit, frame
    for frame, gid in sorted(requested):
        key = frame, gid
        current, previous = switches[arm].get(key), switches[reference].get(key)
        row = dict(arm=arm, reference_arm=reference, sequence=seq, frame=frame, gt_id=gid,
                   change="shared" if current and previous else "added" if current else "removed")
        for prefix, name, event in (("variant", arm, current), ("reference", reference, previous)):
            match, (last_id, last_frame) = snapshots[key][name]
            if event and (last_id, last_frame, match) != (event["previous_track_id"], event["previous_frame"], event["current_track_id"]):
                raise ValueError(f"Switch history differs from CLEAR for {name}/{seq}/{frame}/{gid}")
            annotated = ledgers[name]["sources"].get((frame, match), {})
            origin = ledgers[name]["origins"].get((frame, match), (None, None))[0]
            prior_w = sorted({old_frame for old_frame in range(max(1, frame - max(HORIZONS)), frame)
                              for tid in {match, last_id} if tid is not None
                              and ledgers[name]["origins"].get((old_frame, tid), (None, None))[0]
                              in ("W_measurement", "W_emit_only")})
            row.update({f"{prefix}_current_id": match, f"{prefix}_switch": bool(event),
                        f"{prefix}_previous_id": last_id, f"{prefix}_previous_frame": last_frame,
                        f"{prefix}_stage": annotated.get("stage"), f"{prefix}_det_index": annotated.get("det_index"),
                        f"{prefix}_origin": origin,
                        f"{prefix}_prior_weak_frames_on_own_ids": ",".join(map(str, prior_w))})
        yield row


def analyze_sequence(seq, results, inputs, output, baseline, *, detection_cache=None):
    """Return official pairwise coverage and descriptive event ledgers for one sequence.

    The caller writes aggregate tables to output. A baseline name compares every
    other arm with that name. A mapping selects the explicit paired contrasts.
    """
    length, = {len(result["frames"]) for result in results.values()}
    detections = _detections(detection_cache, length)
    ledgers = {arm: _load_arm(seq, arm, result, inputs.get(arm, {}), detections) for arm, result in results.items()}
    comparisons = baseline if isinstance(baseline, dict) else {arm: baseline for arm in results if arm != baseline}
    per_sequence, event_rows, downstream, fp_ledger, switch_ledger = [], [], [], [], []
    for arm, reference in comparisons.items():
        old, new = results[reference], results[arm]
        counts = Counter()
        for before, after in zip(old["frames"], new["frames"], strict=True):
            if set(before["gt_ids"]) != set(after["gt_ids"]):
                raise ValueError(f"Paired official GT differs for {arm}/{seq}")
            prior, current = set(before["coverage"]), set(after["coverage"])
            counts.update(gained=len(current - prior), lost=len(prior - current), retained=len(current & prior),
                          missed_both=len(set(before["gt_ids"]) - (prior | current)))
        variants, lineage = _events(seq, arm, reference, new, old, ledgers[arm])
        event_rows.extend(variants)
        downstream.extend(lineage)
        fp_after = list(_fp_rows(seq, arm, reference, results, ledgers))
        fp_before = list(_fp_rows(seq, reference, arm, results, ledgers))
        fp_ledger.extend(dict(row, contrast=arm, side="variant") for row in fp_after)
        fp_ledger.extend(dict(row, contrast=arm, side="reference") for row in fp_before)
        switches = list(_switch_rows(seq, arm, reference, results, ledgers))
        switch_ledger.extend(switches)
        switch_counts = Counter(row["change"] for row in switches)
        after_fp, before_fp = (Counter(row["pairing"] for row in rows) for rows in (fp_after, fp_before))
        added_fp, lost_fp = (counter["other_TP"] + counter["other_no_output_for_detection"]
                             for counter in (after_fp, before_fp))
        delta = {name: new["counts"][name] - old["counts"][name] for name in ("FP", "FN", "IDSW")}
        if (counts["gained"] - counts["lost"] != -delta["FN"] or
                switch_counts["added"] - switch_counts["removed"] != delta["IDSW"] or
                after_fp["both_FP"] != before_fp["both_FP"] or
                added_fp + after_fp["unpaired"] - lost_fp - before_fp["unpaired"] != delta["FP"] or
                len(fp_after) != new["counts"]["FP"] or len(fp_before) != old["counts"]["FP"]):
            raise ValueError(f"Event ledger does not reconcile official counts for {arm}/{seq}")
        totals = Counter(row["source"] for row in variants)
        per_sequence.append(dict(arm=arm, reference_arm=reference, sequence=seq, **counts,
                                 fp_delta=delta["FP"], fn_delta=delta["FN"], idsw_delta=delta["IDSW"],
                                 fp_gross_added=added_fp, fp_gross_removed=lost_fp, fp_paired_retained=after_fp["both_FP"],
                                 fp_unpaired_variant=after_fp["unpaired"], fp_unpaired_reference=before_fp["unpaired"],
                                 switches_added=switch_counts["added"], switches_removed=switch_counts["removed"],
                                 switches_shared=switch_counts["shared"], w_emitted=totals["W_measurement"] + totals["W_emit_only"],
                                 w_state_updates=totals["W_measurement"], b_recovered=totals["B_recovery"],
                                 lower_low_admissions=totals["lower_low_admission"], downstream_fp=len(lineage),
                                 native_log=ledgers[arm]["native_log"], weak_log=ledgers[arm]["weak_log"],
                                 decisions_log=ledgers[arm]["decisions_log"],
                                 full_output_indices=ledgers[arm]["full_output_indices"],
                                 effective_low_threshold=ledgers[arm]["low_threshold"]))
    return dict(per_sequence=per_sequence, events=event_rows, downstream_fp=downstream,
                fp_ledger=fp_ledger, switches=switch_ledger)
