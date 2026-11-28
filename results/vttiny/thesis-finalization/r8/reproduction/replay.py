"""Track frozen VT-Tiny-MOT inputs without diagnostic streams and measure each frame."""

from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import inspect
import json
from pathlib import Path
import sys
import textwrap
import time

import numpy as np


ARMS = ("native", "B", "BG_R", "Final", "BG_R_low05")
METHODS = {"B": "B_early_moderate", "BG_R": "evidence_both", "Final": "evidence_both", "BG_R_low05": "evidence_both"}


class QuietCamera:
    """Keep the archived camera selection and validation without a second warp log."""

    def __init__(self, settings, camera, sequence, protocol, native_apply, matcher):
        from experiments.vttiny_gmc.round3_joint import camera as original

        self.original = original
        self.native_apply = native_apply
        self.camera = camera
        self.records = None
        self.selector = None
        self.source = None
        if settings["gmc_mode"] == "cached":
            entry = settings["warp_sources"][camera]
            root, method = Path(entry["run_dir"]), entry["method"]
            old_path = root / "protocols" / (method + ".json")
            old = original.read_json(old_path)
            if old.get("status") != "COMPLETE":
                raise ValueError(f"Incomplete frozen {camera} warp protocol")
            original._validate_cache_contract(old.get("gmc_factorial", {}), camera)
            original.assert_same_inputs(old, protocol, [sequence], decoded=False)
            path = root / "warps" / method / (sequence + ".jsonl.gz")
            digest = original.sha256(path)
            if entry["sha256"][sequence] != digest:
                raise ValueError(f"Frozen {camera} warp bytes changed: {sequence}")
            self.source = {"sha256": digest, "protocol_sha256": original.sha256(old_path),
                           "decoded_image_sha256": old["decoded_image_hashes"][sequence]}
            self.records = []
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                for frame, line in enumerate(stream, 1):
                    row = json.loads(line)
                    if row["frame"] != frame:
                        raise ValueError(f"Frozen {camera} frame order differs: {sequence}/{frame}")
                    native, used = (original.matrix(row[key], key) for key in ("native", "used"))
                    record = {k: v for k, v in row.items() if k not in ("frame", "native", "used", "backup")}
                    backup = original._validate_record(camera, native, used, record, row.get("backup"))
                    self.records.append((native, used, backup, record))
            if len(self.records) != protocol["sequences"][sequence]:
                raise ValueError(f"Frozen {camera} frame count differs: {sequence}")
        elif camera == "adaptive_gmc":
            if matcher is None:
                raise ValueError("Live adaptive GMC requires its fixed LightGlue matcher")
            from gmc_variants import Selector

            self.selector = Selector(True, matcher)

    def apply(self, image, detections, frame):
        if self.records is not None:
            return self.records[frame - 1]
        camera = self.original
        native = camera.matrix(self.native_apply(image, detections), "native")
        if self.selector is None:
            used, record = native.copy(), {"choice": "sof", "trigger": False, "model_called": False}
        else:
            used, record = self.selector.apply(image, detections, native)
            used = camera.matrix(used, "selected")
        backup = camera._validate_record(self.camera, native, used, record)
        return native, used, backup, record


def _quiet_w0(online):
    from capture import replace_once

    fn = online.ClosedLoop.finish_before_output
    code = textwrap.dedent(inspect.getsource(fn))
    code = replace_once(code, '    decisions = decision_bundle(scores, self.with_rgb)\n'
                        '    self._audit_frame(scores, decisions, exposure, histories)\n'
                        '    if any(row["motion"] is None for row in scores):\n'
                        '        raise ValueError("R4 anchor-qualified candidate lacks the required two-frame motion history")\n',
                        '    decisions = {"W0": evaluate_frame(scores, "W0")}\n')
    code = replace_once(code, '    eligible, histories = [], []\n'
                        '    start = {item["track_id"]: item for item in self.start_tracks}\n', '    eligible = []\n')
    code = replace_once(code, '        records = start[tid].get("raw_history", ())\n'
                        '        histories.append(dict(track_id=tid, observed=anchor.observed,\n'
                        '                              history_frames=[int(row["frame"]) for row in records],\n'
                        '                              ready=bool(anchor.ready), spent=bool(anchor.spent)))\n', '')
    code = replace_once(code, '    for row in selected:\n        self.write_event("proposed", **audit_row(row))\n'
                        '    if self.variant in ("shadow", "force_reject"):\n'
                        '        self.runtime_counts["policy_rejected"] += len(selected)\n'
                        '        selected = []\n', '')
    code = replace_once(code, '    for row in rejected:\n        self.write_event("rejected_finalization", **audit_row(row))\n', '')
    code = replace_once(code, '        emitted, = output[output[:, 4] == tid]\n'
                        '        self.write_event("committed", **audit_row(row), prediction=False,\n'
                        '                         output_box=emitted[:4].tolist())\n', '')
    code = ''.join(line for line in code.splitlines(keepends=True) if not line.strip().startswith(('exposure = ', 'exposure[')))
    functions = {}
    exec(compile(code, online.__file__, "exec"), vars(online), functions)
    return functions["finish_before_output"]


def _bind_w0():
    from capture import ADAPTER_BLOB, pinned_source
    from tools.research.wem_r41 import batch, online
    import botsort_plus.adapter_v2 as adapter

    code = batch._adapter_source(pinned_source(adapter, ADAPTER_BLOB).decode("utf-8"))
    functions = dict(vars(adapter))
    exec(compile(code, adapter.__file__, "exec"), functions)

    class QuietW0:
        finish_before_output = _quiet_w0(online)
        _update_anchors = online.ClosedLoop._update_anchors
        enabled = True
        policy = "W0"
        image = None

        def __init__(self, seq, method):
            self.seq, self.method = seq, method
            self.anchors, self.history = {}, {}

        def start(self, tracker, dets):
            self.frame = tracker.frame_count + 1
            low = tracker.track_low_thresh
            self.detections = [dict(det_index=idx, raw_xyxy=row[:4].tolist(), raw_score=float(row[4]),
                                    band="S0" if float(row[4]) <= low else "regular")
                               for idx, row in enumerate(dets)]
            self.start_tracks = [dict(track_id=int(track.id), confirmed=True, state=1, collection="active_tracks")
                                 for track in tracker.active_tracks if track.is_activated and int(track.state) == 1]
            self.tracked = {row["track_id"] for row in self.start_tracks}
            self.tracked_anchors = {tid for tid in self.tracked if tid in self.anchors and self.anchors[tid].ready
                                    and not self.anchors[tid].spent and self.anchors[tid].observed == self.frame - 1}

        def pre_gmc(self, pool, unconfirmed, high, low):
            self.pre_means = {int(track.id): track.mean.copy() for track in pool if int(track.id) in self.tracked_anchors}

        def compensated(self, tracker, pool, unconfirmed, warp):
            guard = tracker.joint_dual_low and tracker.matched_camera
            self.gmc = {"backup_guard_active": guard}
            backup = tracker.joint_backup_warp
            operation = np.kron(np.eye(4), backup[:, :2]) if guard and self.pre_means else None
            self.post_gmc = []
            for track in pool:
                tid = int(track.id)
                if tid not in self.tracked_anchors:
                    continue
                selected = track.xyxy.tolist()
                backup_box = selected
                if operation is not None:
                    mean = operation.dot(self.pre_means[tid])
                    mean[:2] += backup[:, 2]
                    box = mean[:4]
                    backup_box = np.hstack((box[:2] - box[2:] / 2, box[:2] + box[2:] / 2)).tolist()
                self.post_gmc.append(dict(track_id=tid, selected_xyxy=selected, backup_xyxy=backup_box))
            for anchor in self.anchors.values():
                anchor.advance(tracker.kalman_filter, warp)

        def _scores(self, shot):
            rows, by_track = [], defaultdict(list)
            for edge in shot["s0_edges"]:
                tid, idx = edge["track_id"], edge["det_index"]
                candidate = self.detections[idx]
                score = candidate["raw_score"]
                row = dict(sequence=self.seq, frame=self.frame, track_id=tid, det_index=idx,
                           raw_box_xyxy=candidate["raw_xyxy"], raw_score=score, native_iou=edge["selected_iou"],
                           normalized_score=float(np.clip((score - .05) / .05, 0., 1.)))
                rows.append(row)
                by_track[tid].append(row)
            for group in by_track.values():
                ranked = sorted(group, key=lambda row: (-row["native_iou"], -row["raw_score"], row["det_index"]))
                unique = dict.fromkeys(tuple(row["raw_box_xyxy"]) for row in ranked)
                ranks = {box: count for count, box in enumerate(unique, 1)}
                for row in group:
                    row["geometry_group_rank"] = ranks[tuple(row["raw_box_xyxy"])]
            return rows

    return QuietW0, adapter, functions["update_v2"]


def _tracker_class(policy, weak):
    from botsort_plus.native_adapter import BoTSORTPlus
    from experiments.vttiny_gmc.native_botsort_gmc_0030_fp_v1.guard import capture_priors, iou
    from experiments.vttiny_gmc.b_gmc_recovery.forensics.lost_camera_margin import LostCameraMargin

    class Tracker(BoTSORTPlus):
        def __init__(self, *, factory, sync, threshold, sequence, arm, **kwargs):
            super().__init__(**kwargs)
            self.track_low_thresh = threshold
            self.joint_dual_low = policy["dual_low"]
            self.joint_evidence_both = self.joint_evidence_gate = policy["evidence_both"]
            self.capture_trace = self.matched_camera = False
            self.camera = factory(self.cmc.apply)
            self.cmc.apply = self.warp
            self.sync = sync
            self.camera_ns, self.camera_records = 0, []
            self.margin = LostCameraMargin(self, require_observation=True) if self.joint_evidence_both else None
            if self.margin is not None:
                self.recovery_matcher._pair = self.margin.recovery_pair(self.recovery_matcher._pair)
            if weak is not None:
                self.wem = weak[0](sequence, arm)

        def _cost(self, tracks, detections, unconfirmed=False):
            result = super()._cost(tracks, detections, unconfirmed=unconfirmed)
            if self.margin is not None and not unconfirmed:
                self.margin.high_cost(result, tracks)
            return result

        def guard_low_cost(self, cost, tracks, detections):
            if self.joint_dual_low and self.matched_camera:
                for i, track in enumerate(tracks):
                    backup = self.backup_boxes[int(track.id)]
                    for j, detection in enumerate(detections):
                        if cost[i, j] <= .5 and iou(backup, detection[:4]) < .5:
                            cost[i, j] = 1.

        def warp(self, image, detections):
            start = time.perf_counter_ns()
            native, used, backup, record = self.camera.apply(image, detections, self.frame_count)
            if self.sync is not None:
                self.sync()
            self.camera_ns += time.perf_counter_ns() - start
            self.camera_records.append(record)
            self.joint_native_warp = native.copy()
            self.joint_selected_warp = used.copy()
            self.joint_backup_warp = backup.copy()
            self.matched_camera = record["choice"] == "lightglue" and not np.array_equal(used, backup)
            if self.margin is not None:
                self.margin.observe(self.frame_count, native, used)
            if self.matched_camera and self.joint_dual_low:
                capture_priors(self, used, backup)
            return used

        def update(self, detections, image, *args, **kwargs):
            if weak is None:
                return super().update(detections, image, *args, **kwargs)
            self.wem.start(self, detections)
            _, adapter, finalize = weak
            original = adapter.update_v2
            adapter.update_v2 = finalize
            try:
                return super().update(detections, image, *args, **kwargs)
            finally:
                adapter.update_v2 = original

    return Tracker


def _read(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def run(source, bundle_path, arm, sequences, output, *, expected_protocol=None, warmup=20, limit=None,
        frame_provider=None, camera_provider=None, gmc_mode="cached", synchronize=None, live_vendor_dir=None):
    """Run one isolated arm with a fresh tracker per sequence; no GT enters prediction."""
    sequences = tuple(sequences)
    if arm not in ARMS or gmc_mode not in ("cached", "live") or not sequences or len(set(sequences)) != len(sequences):
        raise ValueError("Invalid replay arm, camera mode or sequence selection")
    if type(warmup) is not int or warmup < 0 or (limit is not None and (type(limit) is not int or limit < 1)):
        raise ValueError("Invalid frame warmup or frame limit")
    if expected_protocol is not None and (limit is not None or frame_provider is not None or gmc_mode != "cached"):
        raise ValueError("Archived MOT parity needs a full cached-input replay")
    source, output = Path(source).resolve(), Path(output).resolve()
    bundle = _read(bundle_path)
    if bundle.get("schema") not in {"wem_r41_prediction_bundle_v1", "wem_r42_prediction_bundle_v1"} or set(sequences) - set(bundle["sequences"]):
        raise ValueError("R8 requires the archived R4 frozen sequence and input schema")
    settings = dict(bundle["settings"], gmc_mode=gmc_mode)
    if gmc_mode == "live" and live_vendor_dir is not None:
        settings["vendor_dir"] = str(live_vendor_dir)
    sys.path[:0] = [str(source), str(source / "tools")]
    if settings.get("runtime_root"):
        sys.path.insert(0, str(Path(settings["runtime_root"]) / "tracking_runtime"))
    from tools.research.wem_r41.assets import PREDICTION_KEYS
    from tools.research.wem_r41 import batch
    from experiments.vttiny_gmc.round3_joint.common import METHODS as POLICY, assert_same_inputs, frozen_config, sha256, write_json
    from experiments.vttiny_gmc.round3_joint.camera import setup_matcher
    from botsort_plus.io import FeatureCache, detection_fingerprint, read_detection_cache, resolve_image
    from botsort_plus.native_adapter import verify_upstream
    import cv2
    import torch
    import run_botsort_plus as original

    if set(settings) - set(PREDICTION_KEYS):
        raise ValueError("Prediction worker received non-inference inputs")
    for relative, expected in bundle["code_sha256"].items():
        if sha256(source / relative) != expected:
            raise ValueError(f"Frozen source differs: {relative}")
    verify_upstream()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if synchronize is None and gmc_mode == "live" and torch.cuda.is_available():
        synchronize = torch.cuda.synchronize
    method = METHODS.get(arm)
    policy = POLICY[method] if method else dict(camera="native", dual_low=False, evidence_both=False)
    config = frozen_config(method) if method else _read(source / "configs/botsort_plus/12_baseline_ref.json")
    config["name"] = arm
    threshold = .05 if arm == "BG_R_low05" else .10
    output.mkdir(parents=True, exist_ok=False)
    config_path = output / "configs" / (arm + ".json")
    write_json(config_path, config)
    args = original.parser().parse_args(["--config", str(config_path), "--baseline-root", settings["baseline_root"],
                                        "--features-dir", settings["features_dir"], "--images-root", settings["images_root"],
                                        "--output-dir", str(output), "--sequences", *sequences])
    plus, paths, protocol = original.prepare(args)
    if (protocol["status"] != "READY" or protocol["native_config"]["track_low_thresh"] != .1
            or not protocol["native_config"]["with_reid"] or protocol["native_config"]["cmc_method"] != "sof"
            or bool(plus.recovery.enabled) != (arm != "native") or plus.birth.enabled or plus.identity.enabled):
        raise ValueError("R8 needs the frozen native/B tracker configurations")
    expected = (_read(expected_protocol) if not isinstance(expected_protocol, dict) else expected_protocol) if expected_protocol is not None else None
    if expected is not None:
        if expected.get("status") != "COMPLETE":
            raise ValueError("Archived prediction protocol is incomplete")
        actual = dict(protocol, native_config=dict(protocol["native_config"], track_low_thresh=threshold))
        assert_same_inputs(expected, actual, sequences, decoded=False)
    if arm == "Final":
        batch.legacy_imports()
    Weak = _bind_w0() if arm == "Final" else None
    Tracker = _tracker_class(policy, Weak)
    matcher, model = setup_matcher(settings, policy["camera"]) if camera_provider is None else (None, None)
    if gmc_mode == "cached" and matcher is not None:
        raise ValueError("Cached replay may not instantiate a live matcher")
    measure_cuda = synchronize is not None and torch.cuda.is_available()
    if measure_cuda:
        torch.cuda.reset_peak_memory_stats()

    results = {}
    protocol.update(status="RUNNING", output_prediction_hashes={}, decoded_image_hashes={})
    for seq in sequences:
        cv2.setRNGSeed(0)
        cache = read_detection_cache(paths[seq])
        if detection_fingerprint(cache) != protocol["detection_fingerprints"][seq]:
            raise ValueError(f"Detector rows changed after preflight: {seq}")
        feature_path = args.features_dir / (seq + ".npz")
        if {"features": sha256(feature_path), "metadata": sha256(feature_path.with_suffix(".json"))} != protocol["feature_hashes"][seq]:
            raise ValueError(f"ReID cache changed after preflight: {seq}")
        features = FeatureCache(feature_path, cache, expected_rgb_sha=protocol["rgb_encoder_sha256"])

        def factory(native_apply):
            keywords = dict(settings=settings, camera=policy["camera"], sequence=seq, protocol=protocol, native_apply=native_apply)
            return camera_provider(**keywords) if camera_provider is not None else QuietCamera(**keywords, matcher=matcher)

        tracker = Tracker(plus_config=plus, reid_weights=Path("cache-only.pt"), device=torch.device("cpu"), half=False,
                          factory=factory, sync=synchronize, threshold=threshold, sequence=seq, arm=arm, **protocol["native_config"])
        final = output / "trackers" / arm / "data" / (seq + ".txt")
        final.parent.mkdir(parents=True, exist_ok=True)
        image_digest = hashlib.sha256()
        stage = defaultdict(list)
        rows = 0
        stream_start = time.perf_counter_ns()
        with final.open("x", encoding="ascii", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            for index, frozen in enumerate(cache["frames"][:limit]):
                frame = frozen["frame"]
                if synchronize is not None:
                    synchronize()
                start = time.perf_counter_ns()
                if frame_provider is not None:
                    detections, image, packets = frame_provider(seq, frozen)
                else:
                    path = resolve_image(frozen["image"], args.images_root)
                    image = cv2.imread(str(path))
                    detections = np.asarray(frozen["detections"], np.float32).reshape(-1, 6)
                    detections[:, 5] = 0
                    packets = features.frame(index)
                if synchronize is not None:
                    synchronize()
                provided = time.perf_counter_ns()
                if (image is None or image.shape != (512, 640, 3) or image.dtype != np.uint8
                        or detections.ndim != 2 or detections.shape[1] != 6 or np.any(detections[:, 5] != 0)
                        or len(packets) != len(detections)):
                    raise ValueError(f"Invalid replay frame/provided detector packets: {seq}/{frame}")
                tracker.camera_ns = 0
                prediction = tracker.update(detections, image, features=packets)
                if synchronize is not None:
                    synchronize()
                ended = time.perf_counter_ns()
                if frame > warmup:
                    stage["tracker"].append((ended - provided) / 1e6)
                    stage["camera"].append(tracker.camera_ns / 1e6)
                    stage["frame_provider"].append((provided - start) / 1e6)
                    stage["pipeline"].append((ended - start) / 1e6)
                pixel_digest = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
                image_digest.update((json.dumps(dict(frame=frame, shape=list(image.shape), dtype=str(image.dtype), sha256=pixel_digest),
                                                sort_keys=True, separators=(",", ":")) + "\n").encode())
                seen = set()
                for item in prediction:
                    x1, y1, x2, y2, tid, score, cls, _ = map(float, item)
                    if not np.isfinite(item).all() or tid != int(tid) or tid <= 0 or tid in seen or cls or x2 <= x1 or y2 <= y1:
                        raise ValueError(f"Invalid MOT output: {seq}/{frame}")
                    seen.add(tid)
                    writer.writerow([frame, int(tid), x1, y1, x2 - x1, y2 - y1, score, -1, -1, -1])
                    rows += 1
        wall_seconds = (time.perf_counter_ns() - stream_start) / 1e9
        frames_in = len(cache["frames"][:limit])
        if tracker.frame_count != frames_in or len(tracker.camera_records) != frames_in:
            raise ValueError(f"Tracker/camera frame coverage differs: {seq}")
        if hasattr(tracker.camera, "close"):
            tracker.camera.close()
        digest = sha256(final)
        decoded = image_digest.hexdigest()
        camera_ref = getattr(tracker.camera, "source", None)
        if limit is None and camera_ref is not None and camera_ref["decoded_image_sha256"] != decoded:
            raise ValueError(f"Cached camera was computed on different RGB pixels: {seq}")
        if expected is not None and (expected["output_prediction_hashes"][seq] != digest or expected["decoded_image_hashes"][seq] != decoded):
            raise ValueError(f"Diagnostic-off MOT bytes differ from frozen protocol: {arm}/{seq}")
        timed_camera_records = tracker.camera_records[warmup:]
        results[seq] = dict(frames_input=frames_in, frames_timed=len(stage["tracker"]), rows=rows,
                            latency_ms=stage["pipeline"] if frame_provider is not None else stage["tracker"],
                            tracker_latency_ms=stage["tracker"], camera_latency_ms=stage["camera"],
                            frame_provider_latency_ms=stage["frame_provider"], pipeline_latency_ms=stage["pipeline"],
                            camera_trigger_count=sum(bool(row.get("trigger", False)) for row in tracker.camera_records),
                            camera_model_called_count=sum(bool(row.get("model_called", False)) for row in tracker.camera_records),
                            timed_camera_trigger_count=sum(bool(row.get("trigger", False)) for row in timed_camera_records),
                            timed_camera_model_called_count=sum(bool(row.get("model_called", False)) for row in timed_camera_records),
                            live_camera_model_calls=sum(bool(row.get("model_called", False)) for row in tracker.camera_records) if gmc_mode == "live" else 0,
                            camera_choice_counts=dict(Counter(row["choice"] for row in tracker.camera_records)),
                            stream_wall_seconds_including_warmup_output_and_hashes=wall_seconds,
                            prediction_sha256=digest, decoded_image_sha256=decoded, camera_source=camera_ref)
        protocol["output_prediction_hashes"][seq] = digest
        protocol["decoded_image_hashes"][seq] = decoded

    protocol["native_config"]["track_low_thresh"] = threshold
    protocol["status"] = "COMPLETE" if limit is None else "TIMING_PREFIX_COMPLETE"
    protocol["r8_replay"] = dict(camera=policy["camera"], **{key: policy[key] for key in ("dual_low", "evidence_both")},
                                 gmc_mode=gmc_mode, W0=arm == "Final", trace=False, diagnostics=False,
                                 frozen_mot_byte_parity=expected is not None, frame_limit=limit,
                                 prediction_bundle_sha256=sha256(bundle_path), runtime=dict(python=sys.version,
                                 torch=str(torch.__version__), numpy=np.__version__, opencv=cv2.__version__), camera_model=model)
    write_json(output / "protocols" / (arm + ".json"), protocol)
    timings = dict(arm=arm, gmc_mode=gmc_mode, warmup_per_sequence=warmup, limit=limit,
                   frames_input=sum(row["frames_input"] for row in results.values()),
                   frames_timed=sum(row["frames_timed"] for row in results.values()),
                   wall_ms=sum(sum(row["latency_ms"]) for row in results.values()),
                   camera_trigger_count=sum(row["camera_trigger_count"] for row in results.values()),
                   camera_model_called_count=sum(row["camera_model_called_count"] for row in results.values()),
                   timed_camera_trigger_count=sum(row["timed_camera_trigger_count"] for row in results.values()),
                   timed_camera_model_called_count=sum(row["timed_camera_model_called_count"] for row in results.values()),
                   live_camera_model_calls=sum(row["live_camera_model_calls"] for row in results.values()),
                   latency_ms=[value for row in results.values() for value in row["latency_ms"]],
                   per_sequence=results, predicted_mot_byte_parity=expected is not None,
                   timing_basis="frame provider plus tracker" if frame_provider is not None else "tracker update including camera")
    timings["stream_wall_seconds"] = sum(row["stream_wall_seconds_including_warmup_output_and_hashes"] for row in results.values())
    timings["timed_seconds"] = timings["wall_ms"] / 1000
    timings["gpu_memory"] = (dict(device=torch.cuda.get_device_name(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                  peak_reserved_bytes=torch.cuda.max_memory_reserved()) if measure_cuda else None)
    write_json(output / "timing.json", timings)
    return timings
