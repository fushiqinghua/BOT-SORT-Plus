"""Exact output provenance from the frozen R2 audits and the pinned CLEAR matcher."""

from bisect import bisect_left
from collections import Counter, defaultdict
import json
import numpy as np
from scipy.optimize import linear_sum_assignment

from assets import require, checked
from association import iou, overlap
from evaluate_r2 import events, mean_box
from offline import anchor_identity, box_xyxy
from run import path_of, audit_path, audit_records
from tra_model import update_with_noise


def lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        yield from map(json.loads,stream)


class Replay:
    def __init__(self,label,seq,folder,proof,clear):
        self.frames,self.counts,self.switches=clear["frames"],clear["counts"],clear["switches"]
        self.aux,self.stages=events(folder,seq,proof)
        self.births={}
        self.recovered={}
        self.accepted={}
        self.boundary={}
        self.by_key={}
        self.by_birth={}
        self.by_source=defaultdict(list)
        self.aux_history=defaultdict(list)
        native=checked(path_of(folder,"native_events",seq),proof["hashes"]["native_events"])
        decisions=checked(path_of(folder,"native_decisions",seq),proof["hashes"]["native_decisions"])
        for row in lines(native):
            if row["event"]=="native_birth":
                tid=row["track_id"]
                birth=row["frame"],row["det_index"]
                require(self.births.setdefault(tid,birth)==birth,"Duplicate native birth")
            elif row["event"]=="recovered":
                self.recovered[row["frame"],row["track_id"]]=row
        index={}
        for row in lines(decisions):
            if row["event"]=="native_accepted":
                self.accepted[row["frame"],row["track_id"]]=row
            if row["event"]=="output_index":
                require(row["frame"] not in index,"Duplicate output-index frame")
                index[row["frame"]]={k["track_id"]:k["det_index"] for k in row["rows"]}
        require(set(index)==set(range(1,len(self.frames)+1)),"Incomplete output index")
        for saved in audit_records(checked(audit_path(folder,seq),proof["tcmo_sha256"])):
            self.boundary[saved["frame"]]=saved["post_w0_pre_tcmo_sha256"]
        require(set(index)==set(self.boundary),"Missing auxiliary boundary frame")
        emissions=defaultdict(set)
        for f,tid in self.aux:
            emissions[f].add(tid)
        for frame in self.frames:
            f=frame["frame"]
            expected=set(index[f])|emissions[f] if label=="M6" else set(index[f])
            require(set(frame["outputs"])==expected and (label!="M6" or not set(index[f])&emissions[f]),
                    f"Formal and emitted output sets differ against CLEAR: {label}/{seq}/{f}")
            for tid,row in frame["outputs"].items():
                event=self.aux.get((f,tid))
                if event is not None:
                    require((index[f].get(tid)==-1 if label!="M6" else tid not in index[f])
                            and event["state_committed"]==(label!="M6"),
                            "Auxiliary output has the wrong state semantics")
                    mode,ind=event["source_key"][2:]
                    stage="TCMO_"+mode
                    self.aux_history[tid].append(f)
                    require(np.allclose(box_xyxy(row["box_xywh"]),event["output_box"],rtol=0,atol=1e-9),
                            "Official box differs from audited auxiliary output")
                else:
                    mode,ind="F",index[f][tid]
                    record=self.stages.get((f,tid))
                    stage=record[0] if record else "unlogged_native"
                    require(ind>=0 and (record is None or record[1]==ind),"Unexpected native detection index")
                birth=self.births.get(tid)
                require(birth is not None and (f,birth) not in self.by_birth,"Ambiguous native birth key")
                record=dict(f=f,tid=tid,gid=row["matched_gt"],birth=birth,source=(mode,ind),stage=stage,
                            box=box_xyxy(row["box_xywh"]),max_iou=row["max_iou"])
                self.by_key[f,tid]=self.by_birth[f,birth]=record
                self.by_source[f,(mode,ind)].append(record)

    def current(self,f,gid):
        tid=self.frames[f-1]["coverage"].get(gid)
        return self.by_key.get((f,tid))

    def last_aux(self,f,tid):
        ordered=self.aux_history.get(tid,[])
        at=bisect_left(ordered,f)
        return ordered[at-1] if at else None


def clear_frame(gids,tids,similarity,prior):
    if not gids or not tids:
        return {}
    prev=np.array([prior.get(int(g),-1) for g in gids])
    score=1000*(np.array(tids)[None,:]==prev[:,None])+similarity
    eps=np.finfo(float).eps
    score[similarity<.5-eps]=0.
    chosen,selected=linear_sum_assignment(-score)
    return {gids[i]:tids[j] for i,j in zip(chosen,selected,strict=True) if score[i,j]>eps}


def fixed_boxes(replay,seq,arm,ir):
    """One-frame substitutions with actual inputs, output count and history held."""
    totals=Counter()
    rows,measurements=[],[]
    last_match={}
    previous={}
    for frame in replay.frames:
        f=frame["frame"]
        gids=frame["gt_ids"]
        tids=list(frame["outputs"])
        similarities=np.array([[frame["outputs"][tid]["gt_ious"][gid] for tid in tids] for gid in gids]).reshape(len(gids),len(tids))
        actual=clear_frame(gids,tids,similarities,previous)
        require(actual==frame["coverage"],f"One-frame matcher does not reconstruct TrackEval: {arm}/{seq}/{f}")
        alternate=similarities.copy()
        changes={}
        for idx,tid in enumerate(tids):
            event=replay.aux.get((f,tid))
            if event is None:
                continue
            require(event["noise_used_for_association"] is False and "fixed_posterior_mean" in event,
                    "Missing aligned fixed-R counterfactual")
            changes[tid]=event
            if gids:
                gboxes=[box_xyxy(frame["gt_boxes"][g]) for g in gids]
                alternate[:,idx]=iou(gboxes,[mean_box(event["fixed_posterior_mean"])])[:,0]
        if changes:
            fixed=clear_frame(gids,tids,alternate,previous)
            more=set(actual)-set(fixed)
            less=set(fixed)-set(actual)
            actual_switch=sum(g in last_match and last_match[g]!=tid for g,tid in actual.items())
            fixed_switch=sum(g in last_match and last_match[g]!=tid for g,tid in fixed.items())
            counts=dict(frames_with_aux=1,aux_rows=len(changes),direct_gains=len(more),direct_losses=len(less),
                        direct_TP_delta=len(actual)-len(fixed),direct_IDSW_delta=actual_switch-fixed_switch,
                        common_GT_changed_track=sum(actual[g]!=fixed[g] for g in actual.keys()&fixed.keys()))
            totals.update(counts)
            rows.append(dict(sequence=seq,arm=arm,frame=f,**counts,
                             actual_fp=len(tids)-len(actual),fixed_geometry_fp=len(tids)-len(fixed),
                             actual_IDSW=actual_switch,fixed_geometry_IDSW=fixed_switch))
            if ir is not None:
                by_tid_actual={tid:g for g,tid in actual.items()}
                by_tid_fixed={tid:g for g,tid in fixed.items()}
                for tid,event in changes.items():
                    anchor=anchor_identity(replay.frames,event,f)
                    present=anchor in frame["gt_boxes"]
                    true_box=box_xyxy(frame["gt_boxes"][anchor]) if present else None
                    source,ind=event["source_key"][2:]
                    original_gt_values={gid:overlap(event["native_box"],b) for gid,b in ir.get(f,{}).items()} if source=="T" else {}
                    value=max(original_gt_values.values(),default=0.)
                    natives=[gid for gid,n in original_gt_values.items() if value>=.5 and abs(n-value)<=1e-12]
                    variances=np.diag(np.asarray(event["noise"]))/np.diag(np.asarray(event["fixed_noise"]))
                    trial=update_with_noise(np.asarray(event["prior_mean"]),np.asarray(event["prior_covariance"]),
                                           event["center"],np.asarray(event["fixed_noise"]))
                    require(trial is not None and np.allclose(trial[0],event["fixed_posterior_mean"],rtol=0,atol=1e-12),
                            "Stored fixed-R posterior does not match current prior")
                    measurements.append(dict(sequence=seq,arm=arm,frame=f,track=tid,birth_frame=replay.births[tid][0],
                         birth_F_row=replay.births[tid][1],source=source,raw_row=ind,anchor_GT=anchor,
                         matched_adaptive_GT=by_tid_actual.get(tid),matched_fixed_GT=by_tid_fixed.get(tid),
                         adaptive_owner_anchor=actual.get(anchor),fixed_owner_anchor=fixed.get(anchor),
                         same_frame_unique_GT_gain=anchor in more,same_frame_unique_GT_loss=anchor in less,
                         target_iou_fixed=overlap(mean_box(event["fixed_posterior_mean"]),true_box) if present else None,
                         target_iou_adaptive=overlap(event["output_box"],true_box) if present else None,
                         prior_target_iou=overlap(mean_box(event["prior_mean"]),true_box) if present else None,
                         mapped_target_iou=overlap(event["mapped_box"],true_box) if present else None,
                         native_ir_GT=natives[0] if len(natives)==1 else None,native_ir_iou_max=value if source=="T" else None,
                         q=event["q"],score=event["original_score"],R_x_ratio=float(variances[0]),R_y_ratio=float(variances[1])))
        if gids and tids:
            previous=actual
        last_match.update(actual)
    return totals,rows,measurements


def same_prior(left,right):
    return all(left[k]==right[k] for k in ("prior_mean","prior_covariance","center","mapped_box"))


def aux_by_origin(replay):
    return {(f,replay.births[tid],tuple(ev["source_key"])):(tid,ev) for (f,tid),ev in replay.aux.items()}


def same_stage_difference(old,new):
    a=Counter((r["stage"],"TP" if r["gid"] is not None else "FP") for r in old.by_key.values())
    b=Counter((r["stage"],"TP" if r["gid"] is not None else "FP") for r in new.by_key.values())
    for stage in sorted({k[0] for k in (a.keys()|b.keys())}):
        yield dict(stage=stage,reference_FP=a[stage,"FP"],candidate_FP=b[stage,"FP"],
                   reference_TP=a[stage,"TP"],candidate_TP=b[stage,"TP"],
                   delta_FP=b[stage,"FP"]-a[stage,"FP"],delta_TP=b[stage,"TP"]-a[stage,"TP"])
