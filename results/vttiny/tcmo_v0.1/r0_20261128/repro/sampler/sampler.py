"""Record GT-free residual risk on an unmodified, frozen BG_W0 replay."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


SCHEMA = "tcmo_r0_m0_risk_v1"
METHOD = "evidence_both"
SMOKE = ("DJI_0030_2", "DJI_0061_2", "DJI_0327_3", "DJI_0339_2")
PRIMARY_IDENTITY = {
    "detector_sha256": "59ecddb827adb8b6ed75d78b644cc09e8fcdc9c83870cd1f8a9446ad679dc3ec",
    "rgb_encoder_sha256": "27f110f2fa8ae3c619941c126699486771a42d252b4e675d1c077bb91e0bd2d1",
    "source_protocol_sha256": "6f0fdff3b198315f8aac72972fcf5117c53b917e84f6c7b5f9814b9012ef2ff2",
}
PARITY_STREAMS = {
    "mot": ("trackers", "data", ".txt"),
    "native_events": ("events", None, ".jsonl"),
    "state_chain": ("states", None, ".sha256"),
    "weak_events": ("wem_events", None, ".jsonl"),
    "native_decisions": ("decisions", None, ".jsonl"),
}
BUNDLE_FIELDS = {"schema", "settings", "rgb_weights", "rgb_device", "code_sha256", "sequences", "protocol"}


def _json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _lines(row):
    return (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _source_path(source):
    source = Path(source).resolve()
    sys.path[:0] = [str(source), str(source / "tools")]
    return source


def _choose(bundle, sequences):
    sequences = tuple(sequences)
    lengths = bundle["sequences"]
    if (len(lengths) != 30 or sum(lengths.values()) != 12590 or not sequences
            or len(sequences) != len(set(sequences)) or set(sequences) - set(lengths)):
        raise ValueError("Expected a distinct subset of the frozen official 30 sequences")
    return {sequence: lengths[sequence] for sequence in sequences}


def _anchor(anchor, box):
    if anchor is None:
        return None
    return dict(observed=int(anchor.observed), ready=bool(anchor.ready), spent=bool(anchor.spent),
                mean=anchor.mean.tolist(), covariance=anchor.covariance.tolist(), xyxy=box(anchor.mean).tolist())


def _priors(value):
    result = {key: dict(xyxy=list(value[key + "_xyxy"]), mean=list(value[key + "_mean"]),
                        covariance=[list(row) for row in value[key + "_covariance"]])
              for key in ("selected", "backup")}
    result["formal_prediction_count"] = int(value["formal_prediction_count"])
    return result


def _primary(detections, index):
    if not 0 <= index < len(detections):
        raise ValueError(f"Invalid original primary detection row: {index}")
    row = detections[index]
    if index != row["det_index"]:
        raise ValueError("Primary detection rows changed order")
    return dict(primary_det_index=index, xyxy=list(row["raw_xyxy"]), score=float(row["raw_score"]),
                band=row["band"], class_id=int(row["detector_class"]))


def read_boundary(observer, tracker, lost, reserved, consumed, assignments, box):
    """Freeze values that W0 may spend, finalize or remove from its anchor bank."""
    frame = observer.frame
    if frame != tracker.frame_count:
        raise ValueError("R0 capture did not reach the original W0 ownership boundary")
    active = {int(row["track_id"]): row for row in observer.start_tracks if row["collection"] == "active_tracks"
              and row["state"] == 1 and row["confirmed"]}
    pending = {int(track.id) for track in lost if int(track.state) == 2}
    remaining = {tid: active[tid] for tid in active if tid in pending}
    priors = {int(row["track_id"]): _priors(row) for row in observer.post_gmc if int(row["track_id"]) in remaining}
    ordinary = [dict(track_id=tid, stage=stage, **_primary(observer.detections, index))
                for tid, index, stage in assignments(tracker.last_events)]
    current_reserved = []
    for candidate_id in sorted(reserved):
        candidate = tracker.candidate_pool.candidates.get(candidate_id)
        if candidate is None:
            continue
        latest = candidate.latest
        if int(latest.frame) == frame:
            current_reserved.append(dict(candidate_id=int(candidate_id), **_primary(observer.detections, int(latest.det_index))))
    consumed_rows = [_primary(observer.detections, int(index)) for index in sorted(consumed)]
    observed = []
    for tid, state in sorted(remaining.items()):
        readout = priors.get(tid, {})
        observed.append(dict(track_id=tid, last_frame=int(state["last_frame"]), raw_history=deepcopy(state.get("raw_history", ())),
                             anchor=_anchor(observer.anchors.get(tid), box), selected=readout.get("selected"),
                             backup=readout.get("backup"), formal_prediction_count=readout.get("formal_prediction_count")))
    return dict(schema=SCHEMA, sequence=observer.seq, frame=int(frame),
                start_active=[{key: state[key] for key in ("track_id", "state", "confirmed", "last_frame", "start_frame")}
                              for _, state in sorted(active.items())],
                ordinary_accepted=ordinary, reserved_candidate_ids=[int(cid) for cid in sorted(reserved)],
                reserved_primary=current_reserved, consumed_primary=consumed_rows, risk=observed,
                gmc=deepcopy(observer.gmc), thresholds=dict(observer.thresholds))


def finish_boundary(record, observer, tracker, output, weak, overlap):
    published = {int(row[4]): dict(track_id=int(row[4]), primary_det_index=int(row[7]),
                                 xyxy=row[:4].tolist(), score=float(row[5]), tracker_class_id=int(row[6])) for row in output}
    if len(published) != len(output):
        raise ValueError("Duplicate tracker IDs at W0 finalization")
    end_lost = {int(track.id) for track in tracker.lost_stracks if int(track.state) == 2}
    ordinary = {row["track_id"] for row in record["ordinary_accepted"]}
    commits = []
    for event in weak:
        if event["event"] != "committed":
            continue
        tid, index = int(event["track_id"]), int(event["det_index"])
        if tid not in published or published[tid]["primary_det_index"] != index or event.get("prediction") is not False:
            raise ValueError("Frozen W0 commit did not resolve to its actual primary observation and output")
        commits.append(dict(track_id=tid, **_primary(observer.detections, index)))
    committed = {row["track_id"] for row in commits}
    protected = []
    for kind, rows in (("ordinary", record["ordinary_accepted"]), ("B_reserved", record["reserved_primary"]),
                       ("B_consumed", record["consumed_primary"]), ("W_raw", commits), ("formal_output", published.values())):
        protected.extend(dict(kind=kind, primary_det_index=row["primary_det_index"],
                              track_id=row.get("track_id"), xyxy=row["xyxy"]) for row in rows)
    for track in record["risk"]:
        tid, anchor, selected = (track[key] for key in ("track_id", "anchor", "selected"))
        anchor_iou = (overlap(np.asarray(anchor["xyxy"]), np.asarray(selected["xyxy"]))
                      if anchor is not None and selected is not None else None)
        reasons = [reason for condition, reason in (
            (tid not in end_lost, "not_in_final_lost"), (tid in ordinary, "owns_normal_observation"),
            (tid in committed, "W_already_committed"), (tid in published, "has_formal_output"),
            (anchor is None, "anchor_missing"),
            (anchor is not None and not anchor["ready"], "anchor_not_ready"),
            (anchor is not None and anchor["spent"], "weak_budget_spent"),
            (anchor is not None and anchor["observed"] != record["frame"] - 1, "anchor_not_previous_frame"),
            (selected is None or track["backup"] is None or track["formal_prediction_count"] != 1, "formal_prior_missing"),
            (anchor_iou is not None and anchor_iou < .5, "anchor_prior_iou_low"),
        ) if condition]
        track.update(eligible=not reasons, reasons=reasons, selected_anchor_iou=anchor_iou,
                     final_lost=tid in end_lost, W_committed=tid in committed,
                     weak_budget_spent_after_W=bool(tid in committed or anchor is not None and anchor["spent"]))
    record.update(w_events=weak, w_commits=commits, final_output=list(published.values()), protected_boxes=protected,
                  w_committed_track_ids=sorted(committed), final_lost_track_ids=sorted(end_lost))
    return record


class StateTap:
    """Forward the original state's actual byte stream without a second digest pass."""

    def __init__(self, stream):
        self.stream = stream
        self.frame = self.checksum = None

    def write(self, value):
        frame, checksum = value.decode("ascii").split()
        if len(checksum) != 64:
            raise ValueError("Unexpected checksum in the archived W0 state stream")
        self.frame, self.checksum = int(frame), checksum
        return self.stream.write(value)

    def close(self):
        self.stream.close()


def _observer_class(ClosedLoop, assignments, box, overlap, manifests):
    class SampledM0(ClosedLoop):
        def __init__(self, path, seq, method, output, protocol, mode, settings, encoder):
            if mode != "W0":
                raise ValueError("TCMO R0 must sample the actual enabled W0 M0")
            super().__init__(path, seq, method, output, protocol, mode, settings, encoder)
            directory = output / "risk"
            directory.mkdir(parents=True, exist_ok=True)
            self.risk_path = directory / (seq + ".jsonl.gz")
            self.risk_file = self.risk_path.open("xb")
            self.risk_stream = gzip.GzipFile(filename="", mode="wb", fileobj=self.risk_file, compresslevel=2, mtime=0)
            self.states = StateTap(self.states)
            self.risk_counts = Counter()
            self.risk_pending = self.risk_events = None

        def write_event(self, event, **fields):
            original = super().write_event(event, **fields)
            if self.risk_events is not None:
                self.risk_events.append(dict(event=event, **deepcopy(fields)))
            return original

        def finish_before_output(self, tracker, activated, refound, lost, removed, reserved, consumed, all_dets):
            before = read_boundary(self, tracker, lost, reserved, consumed, assignments, box)
            self.risk_events = []
            try:
                result = super().finish_before_output(tracker, activated, refound, lost, removed, reserved, consumed, all_dets)
                self.risk_pending = finish_boundary(before, self, tracker, result, self.risk_events, overlap)
                return result
            finally:
                self.risk_events = None

        def finish(self, tracker, output):
            super().finish(tracker, output)
            record = self.risk_pending
            if record is None or record["frame"] != self.states.frame or record["frame"] != tracker.frame_count:
                raise ValueError("Each exact M0 output must have one R0 risk record")
            record["formal_state_sha256"] = self.states.checksum
            self.risk_stream.write(_lines(record))
            self.risk_pending = None
            self.risk_counts.update(frames=1, confirmed_active=len(record["start_active"]), seen_after_native_B=len(record["risk"]),
                                    eligible=sum(row["eligible"] for row in record["risk"]), W_commits=len(record["w_commits"]))

        def close(self):
            try:
                super().close()
            finally:
                self.risk_stream.close()
                self.risk_file.close()
            if self.risk_pending is not None or self.risk_counts["frames"] != self.expected:
                raise ValueError("R0 sample retained an incomplete pending record")
            manifests[self.seq] = dict(frames=self.expected, sha256=_sha(self.risk_path), counts=dict(self.risk_counts))

    return SampledM0


def predict(source, bundle_path, output, sequences):
    """Run an isolated W0 prediction worker; no GT or reference predictions are accepted."""
    source, output = _source_path(source), Path(output).resolve()
    bundle = _json(bundle_path)
    chosen = _choose(bundle, sequences)
    from tools.research.wem_r41 import batch

    if (bundle["schema"] != "wem_r41_prediction_bundle_v1" or set(bundle) != BUNDLE_FIELDS
            or set(bundle["settings"]) - set(batch.PREDICTION_KEYS)):
        raise ValueError("Expected an inference-only frozen R4.1 prediction bundle")
    settings = bundle["settings"]
    if settings["gmc_mode"] != "cached" or any(bundle["protocol"]["input_identity"].get(k) != v for k, v in PRIMARY_IDENTITY.items()):
        raise ValueError("TCMO R0 requires fixed detector/ReID and cached camera transforms of M0")
    if any(_sha(source / relative) != expected for relative, expected in bundle["code_sha256"].items()):
        raise ValueError("Frozen R4.1 code differs from its prediction bundle")
    if output.exists():
        raise FileExistsError(f"Use a clean R0 replay directory: {output}")
    if settings.get("runtime_root"):
        sys.path.insert(0, str(Path(settings["runtime_root"]) / "tracking_runtime"))
    worker = batch.predictor("W0", bundle)
    from capture import current_assignments
    from score_features import overlap
    from tools.research.wem_r41.online import ClosedLoop
    from tools.research.vttiny_wem_r4.online import box
    from experiments.vttiny_gmc.round3_joint.common import write_json

    manifests = {}
    original = worker._r41_closed
    worker._r41_closed = _observer_class(ClosedLoop, current_assignments, box, overlap, manifests)
    try:
        status = worker.run(settings, METHOD, output, list(chosen), probe_mode="off")
    finally:
        worker._r41_closed = original
    if status or set(manifests) != set(chosen):
        raise ValueError("Incomplete TCMO R0 replay and sampler scope")
    protocol = _json(output / "protocols" / (METHOD + ".json"))
    if protocol["status"] != "COMPLETE" or protocol["sequences"] != chosen:
        raise ValueError("Sampler did not complete the expected M0 prediction scope")
    camera = protocol["joint_batch"]
    if not camera["evidence_both"] or not camera["dual_low"] or camera["camera"] != "adaptive_gmc" or camera["gmc_mode"] != "cached":
        raise ValueError("M0 replay did not use its fixed B/G/R camera and guard settings")
    receipt = dict(schema=SCHEMA, status="M0_RISK_CAPTURE_COMPLETE", sequences=chosen,
                   total_frames=sum(chosen.values()), method=METHOD, W0=True, tracker_modification=False,
                   ground_truth_read=False, auxiliary_cache_read=False, sampler_sha256=_sha(__file__),
                   prediction_bundle_sha256=_sha(bundle_path), prediction_protocol_sha256=_sha(output / "protocols" / (METHOD + ".json")),
                   risk=manifests)
    write_json(output / "risk_complete.json", receipt)
    return receipt


def _path(arm, stream, sequence):
    folder, subfolder, extension = PARITY_STREAMS[stream]
    folder = arm / folder / METHOD
    if subfolder:
        folder /= subfolder
    return folder / (sequence + extension)


def verify(source, bundle_path, output, reference, sequences):
    """Verify every requested sequence against independently archived M0 artifacts."""
    _source_path(source)
    output, reference = Path(output).resolve(), Path(reference).resolve()
    chosen = _choose(_json(bundle_path), sequences)
    from experiments.vttiny_gmc.round3_joint.common import assert_same_inputs, write_json

    result = _json(output / "risk_complete.json")
    protocol_path = output / "protocols" / (METHOD + ".json")
    old_protocol_path = reference / "protocols" / (METHOD + ".json")
    protocol, archived = _json(protocol_path), _json(old_protocol_path)
    if (result["status"] != "M0_RISK_CAPTURE_COMPLETE" or result["sequences"] != chosen
            or result["prediction_bundle_sha256"] != _sha(bundle_path) or result["prediction_protocol_sha256"] != _sha(protocol_path)
            or protocol["status"] != "COMPLETE" or archived["status"] != "COMPLETE" or protocol["sequences"] != chosen):
        raise ValueError("Incomplete or modified M0 capture or reference manifests")
    require_scope = archived.get("wem_r41") or archived.get("wem_r42")
    if not require_scope or require_scope.get("role") != "BG" or require_scope.get("mode") != "W0":
        raise ValueError("Archived arm did not declare BG with enabled strict W0")
    assert_same_inputs(archived, protocol, chosen)
    verified = {}
    for sequence, count in chosen.items():
        records = {}
        for stream in PARITY_STREAMS:
            now, old = (_path(root, stream, sequence) for root in (output, reference))
            if stream == "native_decisions" and not old.is_file():
                records[stream] = None
                continue
            records[stream] = _sha(now)
            if records[stream] != _sha(old):
                raise ValueError(f"Read-only capture changed {stream}: {sequence}")
        if archived["output_prediction_hashes"][sequence] != records["mot"] or protocol["output_prediction_hashes"][sequence] != records["mot"]:
            raise ValueError(f"Prediction metadata disagrees with stable MOT bytes: {sequence}")
        risk_path = output / "risk" / (sequence + ".jsonl.gz")
        if _sha(risk_path) != result["risk"][sequence]["sha256"]:
            raise ValueError(f"R0 risk bytes changed after completion: {sequence}")
        weak_commits = defaultdict(list)
        with _path(reference, "weak_events", sequence).open(encoding="utf-8") as stream:
            for event in map(json.loads, stream):
                if event["event"] == "committed":
                    weak_commits[event["frame"]].append((event["track_id"], event["det_index"]))
        counts = Counter()
        with gzip.open(risk_path, "rt", encoding="utf-8") as risks, _path(reference, "state_chain", sequence).open(encoding="ascii") as states:
            for number, (line, state) in enumerate(zip(risks, states, strict=True), 1):
                risk = json.loads(line)
                old_frame, digest = state.split()
                commits = [(row["track_id"], row["primary_det_index"]) for row in risk["w_commits"]]
                if (risk["schema"] != SCHEMA or risk["sequence"] != sequence or risk["frame"] != number
                        or int(old_frame) != number or risk["formal_state_sha256"] != digest or commits != weak_commits[number]):
                    raise ValueError(f"R0 record does not trace the archived formal W0 frame: {sequence}/{number}")
                counts.update(frames=1, confirmed_active=len(risk["start_active"]), seen_after_native_B=len(risk["risk"]),
                              eligible=sum(row["eligible"] for row in risk["risk"]), W_commits=len(commits))
        if counts["frames"] != count or dict(counts) != result["risk"][sequence]["counts"]:
            raise ValueError(f"Detailed R0 sample counts differ from receipt: {sequence}")
        verified[sequence] = dict(paired_streams_sha256=records, risk_sha256=_sha(risk_path), counts=dict(counts))
    scope = "full_30" if len(chosen) == 30 else "fixed_four_smoke" if set(chosen) == set(SMOKE) else "sequence_subset"
    receipt = dict(status="R0_M0_SAMPLER_PARITY_PASS", scope=scope, sequences=chosen, total_frames=sum(chosen.values()),
                   ground_truth_read=False, auxiliary_cache_read=False, old_protocol_sha256=_sha(old_protocol_path),
                   risk_capture_sha256=_sha(output / "risk_complete.json"), verified=verified)
    write_json(output / "sampler_parity.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "verify"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequences", nargs="+")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    sequences = args.sequences or tuple(_json(args.bundle)["sequences"])
    if args.action == "predict":
        if args.reference is not None:
            parser.error("Prediction may not receive a reference-trajectory path")
        receipt = predict(args.source, args.bundle, args.output, sequences)
    else:
        if args.reference is None:
            parser.error("Verification requires the archived BG_W0 arm")
        receipt = verify(args.source, args.bundle, args.output, args.reference, sequences)
    print(receipt["status"], receipt["total_frames"], "frames", flush=True)


if __name__ == "__main__":
    main()
