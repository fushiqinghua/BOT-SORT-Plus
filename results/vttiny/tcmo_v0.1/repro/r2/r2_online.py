"""Keep R1 ownership and association fixed while varying geometry, R, or feedback."""

from collections import Counter, defaultdict
from hashlib import sha256
from inspect import getsource, getsourcefile

import numpy as np

import association
from assets import RULES, require
from capture import current_assignments, encode, replace_once, track_state
from tcmo_online import FrameTransaction, make_loop
from tra_model import (HISTORY_WINDOW, SCALE_RATIO, append_history, center_noise, centers, good_pairs, historical_offset,
                       make_interpretation, offset_cells, sizes, update_with_noise)


ARMS = ("A0", "M4_A1", "M4_A2", "M5", "M6")


def assignment_with_history():
    """Make only the per-track candidate view extensible in the pinned R1 solver."""
    src = getsource(association.assign)
    src = replace_once(src, "protected, backup_guard, kf, counts):",
                       "protected, backup_guard, kf, counts, view):")
    src = replace_once(src, "        options = []\n", """        options = []
        projected = [view(track, obs) for obs in observations]
        indices = [i for i, obs in enumerate(projected) if obs is not None]
        projected_owned = set(i for i, hits in zip(
            indices, (iou([projected[i]["mapped"] for i in indices], protected) >= RULE["owner_iou"]).any(axis=1)
        ) if hits)
""")
    src = replace_once(src, "            if group in protected_groups:",
                       "            if group in protected_groups or any(i in projected_owned for i in members):")
    require(src.count("obs = observations[ci]") == 2, "Unexpected source in R1 assignment")
    src = src.replace("obs = observations[ci]", "obs = projected[ci]")
    src = replace_once(src, '                if obs["q"] < RULE["q_floor"]:',
                       '''                if obs is None:
                    counts["A2_invalid_view_reject"] += 1
                    continue
                if obs["q"] < RULE["q_floor"]:''')
    scope = dict(vars(association))
    exec(compile(src, getsourcefile(association.assign), "exec"), scope)
    return scope["assign"]


def ids(choices):
    return {(item["track"]["id"], tuple(item["candidate"]["key"])) for item in choices}


def make_r2_loop(arm, bundle, model, manifests):
    require(arm in ARMS, "Unknown R2 arm")
    alignment = {"A0":"A0","M4_A1":"A1","M4_A2":"A2"}.get(arm,model["alignment_for_M5_M6"])
    adaptive = arm in ("M5","M6")
    emit = arm == "M6"
    historical = assignment_with_history() if alignment == "A2" else None
    superclass = make_loop("shadow" if emit else "M3", bundle, manifests)

    class R2Loop(superclass):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.tra_history = defaultdict(list)

        def start(self,tracker,detections,image,features):
            super().start(tracker,detections,image,features)
            self._raw = self._mapped = None
            self._canonical = self._emission = None
            self._published = False

        def _observations(self):
            if self._raw is None:
                self._raw = association.candidates(self.aux_rows,self.seq,self.frame,self.aux.entries)
                self._mapped = self._raw if alignment == "A0" else self._map_fixed(self._raw)
            return self._raw,self._mapped

        def _map_fixed(self,observations):
            raw = [row for row in observations if row["modality"]=="T"]
            boxes = np.asarray([row["native"] for row in raw]).reshape(-1,4)
            delta = model["spatial"]["selected_strength"] * offset_cells(boxes,model["spatial"])
            by_key = {tuple(row["key"]): make_interpretation("A1",row,shift)
                      for row,shift in zip(raw,delta,strict=True)}
            self.tcmo_counts["A1_out_of_domain"] += sum(v is None for v in by_key.values())
            all_rows = [row if row["modality"]=="V" else by_key[tuple(row["key"])] for row in observations]
            return [row for row in all_rows if row is not None]

        def _history_view(self,tracks,observations):
            thermal = {tuple(row["key"]):float(sizes(np.asarray(row["native"]))) for row in observations if row["modality"]=="T"}
            values = {}
            for track in tracks:
                tid = track["id"]
                history = self.tra_history.get(tid, ())
                if len(history)<model["history"]["min_frames"]:
                    continue
                lo = self.frame - model["history"]["window"]
                if sum(f>=lo for f,_,_ in history) < model["history"]["min_frames"]:
                    continue
                self.tcmo_counts["A2_track_frames_with_recent_history"] += 1
                for key,side in thermal.items():
                    shift = historical_offset(history,self.frame,side)
                    if shift is not None:
                        support = [f for f,old_side,_ in history if 1<=self.frame-f<=HISTORY_WINDOW
                                   and max(old_side,side)<=SCALE_RATIO*min(old_side,side)]
                        values[tid,key] = shift,support
                self.tcmo_counts["A2_ir_views_considered"] += sum((tid,key) in values for key in thermal)
            def view(track,row):
                item = values.get((track["id"],tuple(row["key"])))
                if item is None:
                    return row
                shift,support=item
                candidate=make_interpretation("A2",row,np.asarray(row["alignment_offset"])+shift)
                if candidate is not None:
                    candidate["A2_history_frames"]=support
                return candidate
            return view

        def _record_history(self,ordinary):
            if alignment!="A2":
                return
            # Only a confirmed track with a current high-score F observation
            # can supply a history sample. W0/TCMO/B are excluded from pairing.
            active = {row["track_id"] for row in self.start_tracks if
                      row["collection"]=="active_tracks" and row["confirmed"] and row["state"]==1}
            regular = [(tid,idx) for tid,idx,stage in ordinary if tid in active and stage=="high"]
            if regular:
                _,rows = self._observations()
                visible = [row for row in rows if row["modality"]=="V"]
                thermal = [row for row in rows if row["modality"]=="T"]
                anchors = [self.detections[idx]["raw_xyxy"] for _,idx in regular]
                matches = good_pairs(
                    anchors, [row["mapped"] for row in visible], np.asarray([row["q"] for row in visible]),
                    [row["mapped"] for row in thermal], np.asarray([row["q"] for row in thermal]),
                )
                for key,(i,j) in matches.items():
                    target = thermal[j]
                    difference = np.asarray(visible[i]["center"]) - target["center"]
                    side = float(sizes(np.asarray(target["native"])))
                    append_history(self.tra_history[regular[key][0]],self.frame,side,difference)
                self.tcmo_counts["A2_history_pairs_observed"] += len(matches)
            self.tra_history = defaultdict(list, {k:v for k,v in self.tra_history.items() if
                                                  self.frame - v[-1][0] < HISTORY_WINDOW})

        def _choices(self,tracks,owners,tracker):
            raw, aligned = self._observations()
            guard = self.gmc["backup_guard_active"]
            kf = tracker.kalman_filter
            if alignment=="A0":
                return association.assign(tracks,aligned,owners,guard,kf,self.tcmo_counts)
            ref = association.assign(tracks,raw,owners,guard,kf,Counter())
            if historical is None:
                chosen = association.assign(tracks,aligned,owners,guard,kf,self.tcmo_counts)
            else:
                chosen = historical(tracks,aligned,owners,guard,kf,self.tcmo_counts,self._history_view(tracks,aligned))
            before,after=ids(ref),ids(chosen)
            self.tcmo_counts.update(A0_same_state_selected=len(before), aligned_added_selection=len(after-before),
                                    aligned_removed_selection=len(before-after))
            return chosen

        def _trial_r2(self,transaction,choice):
            selected = choice["candidate"]
            noise = choice["posterior"][2]
            fixed_mean = choice["posterior"][0]
            adjusted = None
            if adaptive:
                prior = choice["track"]
                side = float(sizes(np.asarray(selected["native"])))
                alternate = center_noise(model,selected["modality"],side,selected["q"],noise)
                adjusted = update_with_noise(np.asarray(prior["mean"]),np.asarray(prior["covariance"]),
                                             selected["center"],alternate)
                if adjusted is None:
                    self.tcmo_counts["adaptive_invalid_update"] += 1
                    return
                choice = dict(choice,posterior=adjusted)
                self.tcmo_counts["adaptive_updates_considered"] += 1
            super()._trial(transaction,choice)
            event = self.tcmo_events[-1]
            if alignment!="A0":
                event.update(alignment_scope=selected.get("alignment_scope","RGB"),
                             alignment_offset=selected.get("alignment_offset",[0.,0.]))
                if "A2_history_frames" in selected:
                    event["A2_history_frames"]=selected["A2_history_frames"]
                if selected.get("alignment_scope")=="A2" and event["output_box"] is not None:
                    self.tcmo_counts["A2_history_committed_or_emitted"] += 1
            if adjusted is not None:
                event.update(fixed_noise=noise.tolist(),fixed_posterior_mean=fixed_mean.tolist(),
                             noise_used_for_association=False)
            if emit and event["event"]=="would_commit":
                mod = selected["modality"]
                self.tcmo_counts["would_commit_"+mod] -= 1
                self.tcmo_counts["emitted_only_"+mod] += 1
                event.update(event="emitted_only",output_emitted=True)

        def _combined_finalize(self,tracker,activated,refound,lost,removed,proposed,all_dets,reserved,consumed):
            transaction = FrameTransaction(tracker,activated,refound,lost,removed)
            weak,rejected = transaction.weak(proposed,all_dets)
            self.tcmo_counts.update(W0_proposed=len(proposed),W0_committed=len(weak),W0_rejected=len(rejected))
            after_w,base = transaction.preview,transaction.output
            ordinary = list(current_assignments(tracker.last_events))
            tracks = self._eligible(transaction,ordinary,weak)
            if tracks:
                self.tcmo_before=sha256(encode(track_state(after_w,base,self.gmc))).hexdigest()
                owned = {idx for _,idx,_ in ordinary} | set(consumed) | {row["det_index"] for row in weak}
                for key in reserved:
                    row = tracker.candidate_pool.candidates.get(key)
                    if row is not None and int(row.latest.frame)==self.frame:
                        owned.add(int(row.latest.det_index))
                require(all(0<=i<len(all_dets) for i in owned),"Auxiliary row leaked into primary ownership")
                owners=[self.detections[i]["raw_xyxy"] for i in sorted(owned)] + base[:,:4].tolist()
                used = []
                for choice in self._choices(tracks,owners,tracker):
                    observation=choice["candidate"]
                    # With an individualized view, distinct physical groups
                    # can newly collide. Consume neither of a rejected pair.
                    if alignment=="A2" and any((scope=="A2" or observation.get("alignment_scope")=="A2")
                        and association.overlap(observation["mapped"],bbox)>=RULES["owner_iou"] for scope,bbox in used):
                        self.tcmo_counts["A2_projected_duplicate_reject"] += 1
                        continue
                    before=len(transaction.discarded)
                    self._trial_r2(transaction,choice)
                    if len(transaction.discarded)>before:
                        used.append((observation.get("alignment_scope"),observation["mapped"]))
            # Update candidate history after selection, so the current frame
            # can never supply its own residual.
            self._record_history(ordinary)
            transaction.commit(after_w if emit else transaction.preview)
            if emit:
                self._canonical,self._emission=base,transaction.output
            return (base if emit else transaction.output),weak,rejected

        def publish(self,formal):
            if not emit:
                return formal
            require(not self._published and self._canonical is not None and np.array_equal(formal,self._canonical),
                    "Formal state changed between M6 finalization and publishing")
            self._published=True
            expected={e["track_id"] for e in self.tcmo_events if e["event"]=="emitted_only"}
            actual={int(row[4]) for row in self._emission if row[7]==-1}
            require(expected==actual,"M6 cannot publish an unmatched auxiliary output")
            return self._emission

    return R2Loop
