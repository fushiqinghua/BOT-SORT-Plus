"""Shared W0 and TCMO pre-output transaction for the frozen BG replay."""

from collections import Counter
from copy import deepcopy
import hashlib
import inspect
from textwrap import dedent

import numpy as np

from capture import current_assignments, encode, fingerprint, replace_once, track_state
from tools.research.vttiny_wem_r4.online import box, native_preview
from tools.research.wem_r41.online import ClosedLoop as W0Loop
from boxmot.trackers.botsort.basetrack import TrackState
from boxmot.trackers.botsort.botsort_track import STrack

from assets import ARMS, CONTROL, RULES, require, sha
from association import AuxiliaryFrames, assign, candidates, overlap


LISTS = ("active_tracks", "lost_stracks", "removed_stracks")
NO_PRIMARY_ROW = RULES["auxiliary_det_ind"]


class FrameTransaction:
    """Run the pinned native finalizer only on private lists until commit."""

    def __init__(self, tracker, activated, refound, lost, removed):
        self.tracker = tracker
        self.activated, self.refound, self.lost, self.removed = activated, refound, lost, removed
        self.by_lost = {int(t.id): t for t in lost if t.state == TrackState.Lost}
        self.replacements, self.discarded = [], set()
        self.preview, self.output = native_preview(tracker, activated, refound, lost, removed)

    def offer(self, private):
        tid = int(private.id)
        require(tid in self.by_lost and tid not in self.discarded, "Attempted a duplicate or long-lost update")
        original = self.by_lost[tid]
        require(all(fingerprint(getattr(private, field)) == fingerprint(getattr(original, field))
                    for field in ("curr_feat", "smooth_feat")), "Weak observation changed appearance")
        trial, output = native_preview(self.tracker, self.activated,
                                       [*self.refound, *self.replacements, private],
                                       [t for t in self.lost if t.id not in self.discarded | {tid}], self.removed)
        kept = output[:, 4] == tid
        equal_output = np.array_equal(self.output[self.output[:, 4] != tid], output[~kept])
        equal_lists = all([t.id for t in getattr(self.preview, name) if t.id != tid] ==
                          [t.id for t in getattr(trial, name) if t.id != tid] for name in LISTS)
        if int(kept.sum()) != 1 or not equal_output or not equal_lists:
            return None
        self.replacements.append(private)
        self.discarded.add(tid)
        self.preview, self.output = trial, output
        return output[kept][0]

    def weak(self, proposed, all_dets):
        good, rejected = [], []
        for row in proposed:
            tid, det = row["track_id"], row["det_index"]
            require(0 <= det < len(all_dets), "W0 proposal lacks its original F row")
            private = deepcopy(self.by_lost[tid])
            weak = STrack(all_dets[det], max_obs=self.tracker.max_obs)
            private.re_activate(weak, self.tracker.frame_count, new_id=False)
            require(private.id == tid, "W0 reactivation changed track ID")
            (good if self.offer(private) is not None else rejected).append(row)
        return good, rejected

    def commit(self, snapshot):
        self.tracker.active_tracks, self.tracker.lost_stracks, self.tracker.removed_stracks = (
            getattr(snapshot, name) for name in LISTS)


def center_reactivate(original, frame, choice):
    # Pinned STrack.re_activate (BoxMOT 16.0.11), with one smaller
    # measurement, pooled class 0 as in the primary input, and no ReID row.
    mean, covariance, _ = choice["posterior"]
    track = choice["track"]
    require(np.array_equal(original.mean, track["mean"]) and
            np.array_equal(original.covariance, track["covariance"]),
            "Center update must start at the actual once-predicted GMC state")
    private = deepcopy(original)
    private.mean, private.covariance = mean, covariance
    private.tracklet_len = 0
    private.state = TrackState.Tracked
    private.is_activated = True
    private.frame_id = frame
    private.conf = choice["candidate"]["score"]
    require(private.cls == 0, "Frozen runner expects pooled class 0")
    private.update_cls(0, private.conf)
    private.det_ind = NO_PRIMARY_ROW
    return private


def _patched_boundary():
    original = W0Loop.finish_before_output
    source = replace_once(
        dedent(inspect.getsource(original)),
        "output, committed, rejected = transact(\n        tracker, activated, refound, lost, removed, selected, all_dets, measurement=True,\n    )",
        "output, committed, rejected = self._combined_finalize(\n        tracker, activated, refound, lost, removed, selected, all_dets, reserved, consumed,\n    )",
    )
    scope = dict(original.__globals__)
    exec(compile(source, inspect.getsourcefile(original), "exec"), scope)
    return scope[original.__name__]


def make_loop(arm, bundle, manifests):
    class R1Loop(W0Loop):
        """Use the exact archived W0 policy around the combined finalizer."""

        finish_before_output = _patched_boundary()

        def __init__(self, path, seq, method, output, protocol, mode, settings, encoder):
            require(mode == "W0" and encoder is None, "R1 requires frozen W0 and cached ReID")
            super().__init__(path, seq, method, output, protocol, mode, settings, encoder)
            self.aux = AuxiliaryFrames(seq, ARMS[arm], bundle)
            self.tcmo_log = self._audit_stream(output, "tcmo_events")
            self.tcmo_path = self.file(output, "tcmo_events", ".jsonl.gz")
            self.tcmo_counts = Counter()
            self.tcmo_totals = Counter()

        def start(self, tracker, detections, image, features):
            super().start(tracker, detections, image, features)
            require(not tracker.plus.recovery.output_prediction_frames and not tracker.plus.raw_ir.enabled,
                    "An existing output hook could interpret a non-primary sentinel as an F index")
            self.aux_rows = self.aux.advance(self.frame, self.image, image)
            self.tcmo_counts = Counter(frames=1, **{f"source_rows_{mod}": len(rows) for mod, rows in self.aux_rows.items()})
            self.tcmo_events = []
            self.tcmo_before = None
            self.committed_ids = set()

        def _eligible(self, transaction, ordinary, weak):
            output_ids = {int(row[4]) for row in transaction.output}
            validated_lost = {int(t.id) for t in transaction.preview.lost_stracks if t.state == TrackState.Lost}
            already_observed = {tid for tid, _, _ in ordinary} | {x["track_id"] for x in weak} | output_ids
            priors = {row["track_id"]: row for row in self.post_gmc}
            result = []
            for entry in self.start_tracks:
                tid = entry["track_id"]
                if (entry["collection"] != "active_tracks" or not entry["confirmed"] or entry["state"] != 1
                        or tid not in transaction.by_lost or tid not in validated_lost or tid in already_observed):
                    continue
                self.tcmo_counts["missing_confirmed_after_w0"] += 1
                anchor = self.anchors.get(tid)
                if anchor is None or not anchor.ready or anchor.spent or anchor.observed != self.frame - 1:
                    self.tcmo_counts["missing_ready_anchor"] += 1
                    continue
                prior = priors.get(tid)
                require(prior is not None and prior["formal_prediction_count"] == 1 and prior["formal_gmc_count"] == 1,
                        "Qualifying track lacks a single formal prediction")
                anchor_box = box(anchor.mean).tolist()
                if overlap(anchor_box, prior["selected_xyxy"]) < RULES["anchor_iou"]:
                    self.tcmo_counts["anchor_prior_reject"] += 1
                    continue
                result.append(dict(id=tid, mean=prior["selected_mean"], covariance=prior["selected_covariance"],
                                   selected=prior["selected_xyxy"], backup=prior["backup_xyxy"], anchor=anchor_box,
                                   last_frame=entry["last_frame"], history=entry["raw_history"]))
            self.tcmo_counts["eligible_tracks"] += len(result)
            return sorted(result, key=lambda row: row["id"])

        def _combined_finalize(self, tracker, activated, refound, lost, removed, proposed, all_dets, reserved, consumed):
            transaction = FrameTransaction(tracker, activated, refound, lost, removed)
            weak, rejected = transaction.weak(proposed, all_dets)
            self.tcmo_counts.update(W0_proposed=len(proposed), W0_committed=len(weak), W0_rejected=len(rejected))
            after_w, base_output = transaction.preview, transaction.output
            ordinary = list(current_assignments(tracker.last_events))
            tracks = self._eligible(transaction, ordinary, weak)
            if tracks:
                self.tcmo_before = hashlib.sha256(encode(track_state(after_w, base_output, self.gmc))).hexdigest()
            if tracks and ARMS[arm]:
                rows = ({di for _, di, _ in ordinary} | set(consumed) | {row["det_index"] for row in weak})
                for cid in reserved:
                    candidate = tracker.candidate_pool.candidates.get(cid)
                    if candidate is not None and int(candidate.latest.frame) == self.frame:
                        rows.add(int(candidate.latest.det_index))
                require(all(0 <= di < len(all_dets) for di in rows), "Non-primary row leaked into native ownership")
                owners = [self.detections[di]["raw_xyxy"] for di in sorted(rows)] + base_output[:, :4].tolist()
                obs = candidates(self.aux_rows, self.seq, self.frame, self.aux.entries)
                choices = assign(tracks, obs, owners, self.gmc["backup_guard_active"],
                                 tracker.kalman_filter, self.tcmo_counts)
                for choice in choices:
                    self._trial(transaction, choice)
            # No official assignment (including W0) has occurred until here.
            simulated = arm in CONTROL
            transaction.commit(after_w if simulated else transaction.preview)
            return (base_output if simulated else transaction.output), weak, rejected

        def _trial(self, transaction, choice):
            track, obs = choice["track"], choice["candidate"]
            tid, mod = track["id"], obs["modality"]
            self.tcmo_counts["proposed_" + mod] += 1
            private = center_reactivate(transaction.by_lost[tid], self.frame, choice)
            final = transaction.offer(private)
            event = "rejected_finalization" if final is None else "would_commit" if arm in CONTROL else "committed"
            self.tcmo_counts[event + "_" + mod] += 1
            if event == "committed":
                require(self.anchors[tid].ready and not self.anchors[tid].spent, "W0/TCMO episode budget changed")
                self.anchors[tid].spent = True
                self.committed_ids.add(tid)
            self.tcmo_events.append(dict(
                event=event, track_id=tid, source_key=obs["key"], group_keys=choice["group"], original_score=obs["score"],
                q=obs["q"], native_box=obs["native"], mapped_box=obs["mapped"], visible_fraction=obs["visible_fraction"],
                candidate_class=obs["class_id"], proxy=choice["proxy"], selected_iou=choice["selected_iou"],
                anchor_iou=choice["anchor_iou"], backup_iou=choice["backup_iou"], cost=choice["cost"], center=obs["center"],
                prior_mean=track["mean"], prior_covariance=track["covariance"],
                noise=choice["posterior"][2].tolist(), posterior_mean=private.mean.tolist(),
                posterior_covariance=private.covariance.tolist(), last_frame=track["last_frame"],
                regular_history=track["history"], output_box=None if final is None else final[:4].tolist(),
                source_observed=True, primary_det_index=None, state_committed=event == "committed",
                spent_before=False, spent_after=event == "committed",
            ))

        def finish(self, tracker, output):
            sentinels = {int(row[4]) for row in output if row[7] == NO_PRIMARY_ROW}
            require(sentinels == self.committed_ids and
                    all(0 <= idx < len(self.detections) for _, idx, _ in current_assignments(tracker.last_events)),
                    "Auxiliary output did not preserve primary index or native event semantics")
            for tid in sentinels:
                require(self.anchors[tid].spent and self.anchors[tid].observed == self.frame - 1
                        and all(row["frame"] < self.frame for row in self.history[tid]),
                        "An auxiliary measurement refreshed regular history")
            self.tcmo_totals.update(self.tcmo_counts)
            self.tcmo_log.write(encode(dict(sequence=self.seq, frame=self.frame, counts=dict(self.tcmo_counts),
                                            post_w0_pre_tcmo_sha256=self.tcmo_before, events=self.tcmo_events)) + b"\n")
            return super().finish(tracker, output)

        def close(self):
            self.aux.close()
            self.tcmo_log.close()
            super().close()
            manifests[self.seq] = dict(sha256=sha(self.tcmo_path), counts=dict(self.tcmo_totals))

    return R1Loop
