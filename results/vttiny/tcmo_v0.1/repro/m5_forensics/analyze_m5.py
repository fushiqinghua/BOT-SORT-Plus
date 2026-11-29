"""Read-only decomposition of the frozen M5 gains, errors and state feedback."""

import argparse
from collections import Counter, defaultdict
import importlib.util
from pathlib import Path

import numpy as np

from assets import EVALUATION_SHA, R41_SHA, checked, read, require, sha, write
from association import overlap
from evaluate_r2 import native_ir
from offline import anchor_identity, box_xyxy, csv_table
from run import path_of

from m5_ledger import Replay, aux_by_origin, fixed_boxes, same_prior, same_stage_difference


ARMS=("A2","M5","M6")
FIELDS=("TP","FP","FN","IDSW")
FOCUS="DJI_0061_2"


def load_prior_helpers(r1):
    folder=r1/"forensics/dea774402dad8def"
    proof=read(folder/"derived/complete.json")
    source=checked(folder/"code/analyze.py",proof["source_sha256"])
    spec=importlib.util.spec_from_file_location("r1_forensics_frozen",source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, read(folder/"code/gt_receipt.json",proof["paired_gt_receipt_sha256"])


def delta_hits(old,new):
    count=Counter()
    for l,r in zip(old.frames,new.frames,strict=True):
        require(l["gt_ids"]==r["gt_ids"] and l["frame"]==r["frame"],"Different official GT input")
        f=l["frame"]
        for kind,before,after,replay in (("new",l,r,new),("lost",r,l,old)):
            for gid in after["coverage"].keys()-before["coverage"].keys():
                row=replay.current(f,gid)
                count[kind+"_hit"]+=1
                count[kind+"_hit_"+row["stage"]]+=1
    require(count["new_hit"]-count["lost_hit"]==new.counts["TP"]-old.counts["TP"],
            "Paired coverage does not recover net FN")
    return count


def displaced_switches(seq,reference,old,new):
    # First compare events by GT and frame. Then match residual same directed
    # transitions using each track's native birth frame and frozen input row.
    a={(x["frame"],x["gt_id"]):x for x in old.switches}
    b={(x["frame"],x["gt_id"]):x for x in new.switches}
    gross=Counter(new_switch_time=len(b.keys()-a.keys()),removed_switch_time=len(a.keys()-b.keys()))
    saved=[]
    for f,gid in sorted(a.keys()^b.keys()):
        added=(f,gid) in b
        replay,other=(new,old) if added else (old,new)
        event=(b if added else a)[f,gid]
        prev,now=(event[k] for k in ("previous_track_id","current_track_id"))
        birth_prev,birth_now=(replay.births[k] for k in (prev,now))
        active=replay.current(f,gid)
        peer=other.current(f,gid)
        last_aux=replay.last_aux(f,now)
        old_aux=replay.last_aux(f,prev)
        phase=active["stage"]
        gross[("new" if added else "removed")+"_switch_"+phase]+=1
        saved.append(dict(sequence=seq,reference=reference,frame=f,GT=gid,side="M5" if added else reference,
                          previous_clear_frame=event["previous_frame"],prev_track=prev,track=now,
                          prev_birth_frame=birth_prev[0],prev_birth_F_row=birth_prev[1],
                          birth_frame=birth_now[0],birth_F_row=birth_now[1],stage=phase,measurement=active["source"][0],
                          row=active["source"][1],other_arm_current_track=peer["tid"] if peer else None,
                          prior_aux_frame=last_aux,previous_track_prior_aux_frame=old_aux))
    require(gross["new_switch_time"]-gross["removed_switch_time"]==new.counts["IDSW"]-old.counts["IDSW"],
            "Switch event delta does not recover official IDSW")
    groups=defaultdict(lambda:defaultdict(list))
    for obs in saved:
        key=tuple(obs[k] for k in ("GT","prev_birth_frame","prev_birth_F_row","birth_frame","birth_F_row"))
        groups[key][obs["side"]].append(obs)
    shifted=[]
    for key,tracks in groups.items():
        for l,r in zip(tracks[reference],tracks["M5"]):
            l["paired_transition_other_frame"]=r["frame"]
            r["paired_transition_other_frame"]=l["frame"]
            shifted.append(dict(sequence=seq,reference=reference,GT=key[0],prev_birth_frame=key[1],prev_birth_F_row=key[2],
                                birth_frame=key[3],birth_F_row=key[4],reference_frame=l["frame"],M5_frame=r["frame"]))
    gross["shifted_switch_pair"]=len(shifted)
    return gross,saved,shifted


def fp_attribution(seq,reference,old,new,prior_module):
    missing,added,shared=prior_module.match_fp_rows(old,new)
    count=Counter(added_FP_rows=len(added),removed_FP_rows=len(missing),paired_FP=sum(shared.values()))
    detail=[]
    for label,obs,arm,other in (("added",added,new,old),("removed",missing,old,new)):
        for item in obs.values():
            direct=item["stage"].startswith("TCMO_")
            count[label+("_auxiliar_FP" if direct else "_regular_FP")]+=1
            at=arm.last_aux(item["f"],item["tid"])
            recent=at is not None and 0<item["f"]-at<=5
            continuous=recent and all((f,item["tid"]) in arm.by_key for f in range(at+1,item["f"]+1))
            if label=="added" and not direct and recent:
                count["new_regular_FP_after_aux5"]+=1
                count["new_regular_FP_contiguous"]+=continuous
            if seq!=FOCUS:
                continue
            peer=other.by_birth.get((item["f"],item["birth"]))
            same_source=other.by_source[item["f"],item["source"]]
            known=next((x for x in same_source if x["gid"] is not None),None)
            detail.append(dict(sequence=seq,reference=reference,frame=item["f"],kind=label,track=item["tid"],
                               stage=item["stage"],modality=item["source"][0],row=item["source"][1],
                               birth_frame=item["birth"][0],birth_F_row=item["birth"][1],
                               other_same_source_TP_GT=known["gid"] if known else None,
                               other_same_birth_track=peer["tid"] if peer else None,
                               other_same_birth_GT=peer["gid"] if peer else None,
                               other_same_birth_stage=peer["stage"] if peer else None,
                               closest_GT_iou=item["max_iou"],last_aux_frame=at,
                               same_track_aux_within_5=recent,continuous_output_since_aux=bool(continuous),
                               preceding_aux_matched_gt=arm.by_key[at,item["tid"]]["gid"] if at is not None else None))
    require(count["added_FP_rows"]-count["removed_FP_rows"]==new.counts["FP"]-old.counts["FP"],
            "Paired FP ledger does not recover the official delta")
    return count,detail


def data_rows(args,seq):
    from botsort_plus.io import detection_fingerprint, read_detection_cache

    bundle=read(args.r1/"prediction_bundle.json")
    w0=read(bundle["w0_bundle"],R41_SHA)
    path=Path(w0["settings"]["baseline_root"])/"detections"/(seq+".json.gz")
    prot=read(args.r2/"full_m4/M4_A2/protocols/evidence_both.json")
    data=read_detection_cache(path)
    require(detection_fingerprint(data)==prot["detection_fingerprints"][seq],"Primary detector bytes no longer match R2")
    return {row["frame"]:np.asarray(row["detections"],dtype=np.float32).reshape(-1,6) for row in data["frames"]}


def short_output(replay,frame,row,target,primary):
    if row is None:
        return None
    tid=row["tid"]
    em=replay.aux.get((frame,tid))
    known=replay.accepted.get((frame,tid))
    r=replay.recovered.get((frame,tid))
    output=replay.frames[frame-1]["outputs"][tid]
    band,index=row["source"]
    parent=primary[frame][index] if band=="F" else None
    true_box=replay.frames[frame-1]["gt_boxes"].get(target)
    return dict(track=tid,GT=row["gid"],stage=row["stage"],source=[band,index],
                iou_target=output["gt_ious"].get(target),iou_to_assigned_GT=output["gt_ious"].get(row["gid"]),
                max_iou=row["max_iou"],nearest_gt=output["nearest_gt"],
                fusion_score=float(parent[4]) if parent is not None else None,
                raw_primary_iou_target=overlap(parent[:4],box_xyxy(true_box)) if parent is not None and true_box else None,
                aux_state_committed=em["state_committed"] if em else None,
                association={k:known[k] for k in ("state_before","gap","last_seen","cost")} if known else None,
                B_recovery={k:r[k] for k in ("age","candidate_id","cost")} if r else None)


def timeline(replays,birth,target,lo,hi,primary):
    result={}
    for label,replay in replays.items():
        out=[]
        for f in range(max(1,lo),min(hi,len(replay.frames))+1):
            a=replay.by_birth.get((f,birth))
            b=replay.current(f,target)
            out.append(dict(frame=f,same_birth=short_output(replay,f,a,target,primary),
                            gt_owner=short_output(replay,f,b,target,primary)))
        result[label]=out
    return result


def feedback_episodes(arms,primary):
    a5,a6=(arms[label] for label in ("M5","M6"))
    a2=arms["A2"]
    m5,m6,m4=map(aux_by_origin,(a5,a6,a2))
    every=Counter()
    records,timelines=[],[]
    earliest=None
    for key in sorted(m5.keys()&m4.keys()):
        f,birth,source=key
        tr5,e5=m5[key]
        tk,e0=m4[key]
        if (a5.boundary[f] is not None and a5.boundary[f]==a2.boundary[f] and same_prior(e5,e0)
                and e5["output_box"]!=e0["output_box"]):
            a_target=anchor_identity(a5.frames,e5,f)
            earliest=dict(frame=f,birth=list(birth),source=list(source),M5_track=tr5,A2_track=tk,
                          shared_boundary=True,anchor_gt=a_target,
                          context=timeline(arms,birth,a_target,f-1,f+5,primary))
            break
    for key in sorted(m5.keys()&m6.keys()):
        f,birth,source=key
        tr5,e5=m5[key]
        tr6,e6=m6[key]
        every["same_origin_and_observation"]+=1
        exact=(same_prior(e5,e6) and e5["noise"]==e6["noise"] and e5["output_box"]==e6["output_box"])
        if not exact:
            continue
        every["same_prior_and_posterior"]+=1
        boundary=(a5.boundary[f] is not None and a5.boundary[f]==a6.boundary[f])
        every["same_complete_boundary"]+=boundary
        target=anchor_identity(a5.frames,e5,f)
        stop=min(len(a5.frames),f+5)
        points=range(f+1,stop+1)
        def track_counts(arm,tid):
            sub=[arm.by_key.get((t,tid)) for t in points]
            return (sum(x is not None and x["gid"] is None for x in sub),
                    sum(x is not None and x["gid"] is not None and x["gid"]==target for x in sub),
                    sum(x is not None for x in sub))
        l=track_counts(a5,tr5)
        r=track_counts(a6,tr6)
        changed=None
        for t in points:
            p,q=(arm.by_birth.get((t,birth)) for arm in (a5,a6))
            if (p["source"] if p else None)!=(q["source"] if q else None) or (
                (p["gid"] if p else None)!=(q["gid"] if q else None)):
                changed=t
                break
        every["different_followup"]+=changed is not None
        records.append(dict(sequence=FOCUS,frame=f,anchor_GT=target,
                            same_complete_boundary=boundary,source=source[2],row=source[3],
                            birth_frame=birth[0],birth_F_row=birth[1],M5_track=tr5,M6_track=tr6,
                            current_M5_gt=a5.by_key[f,tr5]["gid"],current_M6_gt=a6.by_key[f,tr6]["gid"],
                            first_followup_change=changed,M5_FP_next5=l[0],M6_FP_next5=r[0],
                            M5_target_hits_next5=l[1],M6_target_hits_next5=r[1],
                            M5_outputs_next5=l[2],M6_outputs_next5=r[2],observed_window=stop-f))
        if changed is not None:
            timelines.append(dict(frame=f,anchor_GT=target,birth=birth,source=source[2:],same_complete_boundary=boundary,
                                 first_followup_change=changed,context=timeline(arms,birth,target,f-1,stop,primary)))
    return every,records,timelines,earliest


def focus_timelines(arms,observations,fp_rows,switches,earliest,feedback,primary):
    special={}
    for ev in observations:
        if ev["arm"]!="M5" or ev["target_iou_fixed"] is None:
            continue
        if (ev["target_iou_fixed"]>=.5)==(ev["target_iou_adaptive"]>=.5):
            continue
        f,gid=ev["frame"],ev["anchor_GT"]
        birth=ev["birth_frame"],ev["birth_F_row"]
        special[f"{f}:{ev['track']}"]=dict(measurement=ev,context=timeline(arms,birth,gid,f-2,f+5,primary))
    fp_threads=[]
    for row in fp_rows:
        if row["kind"]!="added" or row["stage"].startswith("TCMO_") or not row["same_track_aux_within_5"]:
            continue
        f,at=row["frame"],row["last_aux_frame"]
        gid=row["preceding_aux_matched_gt"]
        birth=row["birth_frame"],row["birth_F_row"]
        fp_threads.append(dict(event=row,context=timeline(arms,birth,gid,at-1,f+1,primary)))
    switch_threads=[]
    for row in switches:
        f,gid=row["frame"],row["GT"]
        new=row["birth_frame"],row["birth_F_row"]
        old=row["prev_birth_frame"],row["prev_birth_F_row"]
        switch_threads.append(dict(event=row,current=timeline(arms,new,gid,f-4,f+2,primary),
                                   previous=timeline(arms,old,gid,f-4,f+2,primary)))
    return dict(first_M5_vs_A2_geometry_only=earliest,threshold_crossings=special,
                linked_FP=fp_threads,identical_measurement_feedback=feedback,switch_changes=switch_threads)


def main():
    from experiments.vttiny_gmc.round3_joint.analysis import evaluate_sequence, load_trackeval

    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("r1","r2","evaluation","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    r2=args.r2
    c=read(r2/"report/complete.json")
    final=read(r2/"report/summary.json",c["summary_sha256"])
    scores=read(r2/"report/trackeval/summary.json",c["trackeval_summary_sha256"])
    source=read(args.evaluation,EVALUATION_SHA)
    scope=final["scope"]
    require(c["status"]==final["status"]=="R2_COMPLETE" and source["sequences"]==scope
            and len(scope)==30 and sum(scope.values())==12590,"Frozen R2 report scope changed")
    m4=read(r2/"full_m4/verification.json")
    m56=read(r2/"full_m56/verification.json")
    kit=sha(r2/"r2_prediction_lock.json")
    require(m4["status"]==m56["status"]=="R2_FULL_REPLAY_PASS" and m4["kit_sha256"]==m56["kit_sha256"]==kit
            and m4["lengths"]==m56["lengths"]==scope and m56["checks"]["M6"]["parity_with"]=="M0",
            "Original M6 no-feedback parity not available")
    names=dict(A2=("full_m4","M4_A2",m4["checks"]["M4_A2"]),
               M5=("full_m56","M5",m56["checks"]["M5"]),
               M6=("full_m56","M6",m56["checks"]["M6"]))
    refs={(x["tracker"],x["sequence"]):x for x in scores["results"]}
    old_module,ir_receipt=load_prior_helpers(args.r1)
    ir_sha=next(row["per_modality"]["ir"]["gt_sha256"] for row in ir_receipt["by_sequence"] if row["sequence"]==FOCUS)
    ir=native_ir(r2.parents[4]/"data/official_gt/GT/GT_01/test"/FOCUS/"gt/gt.txt",ir_sha)
    trackeval,te=load_trackeval(Path(source["trackeval"]["root"]))
    require(te["commit"]==final["trackeval"]==source["trackeval"]["commit"],"TrackEval changed from R2")
    gt=Path(source["ground_truth"]["root"])
    view=r2/"report/eval_input/trackers"
    primary=data_rows(args,FOCUS)
    args.output.mkdir(parents=True)
    per_sequence,stage_rows,frames,cf_rows,cases,fp_cases,switch_rows,shifted=[],[],[],[],[],[],[],[]
    totals=defaultdict(Counter)
    stages=defaultdict(Counter)
    fixed_rollup=defaultdict(Counter)
    focus_summary={}
    for seq,n in scope.items():
        checked(gt/seq/"gt/gt.txt",source["ground_truth"]["sha256"][seq])
        arms={}
        for name,(folder,arm,proof) in names.items():
            reference=proof["sequence"][seq]
            checked(view/arm/"data"/(seq+".txt"),reference["hashes"]["mot"])
            clear=evaluate_sequence(trackeval,gt,view,arm,seq,n,args.output)
            require(all(clear["counts"][k]==refs[arm,seq][k] for k in ("FP","FN","IDSW")),
                    f"CLEAR totals differ from completed R2: {name}/{seq}")
            arms[name]=Replay(name,seq,r2/folder/arm,reference,clear)
        current=dict(sequence=seq,length=n,**{label+"_"+f:a.counts[f] for label,a in arms.items() for f in FIELDS})
        current["delta_FP"]=arms["M5"].counts["FP"]-arms["A2"].counts["FP"]
        current["delta_FN"]=arms["M5"].counts["FN"]-arms["A2"].counts["FN"]
        current["delta_IDSW"]=arms["M5"].counts["IDSW"]-arms["A2"].counts["IDSW"]
        observations,errors,local_sw=[],[],[]
        for reference in ("A2","M6"):
            ref,a=arms[reference],arms["M5"]
            local_error,individual=fp_attribution(seq,reference,ref,a,old_module)
            switch,detailed,shifts=displaced_switches(seq,reference,ref,a)
            stats=Counter({key:a.counts[key]-ref.counts[key] for key in FIELDS})
            stats.update(local_error)
            stats.update(switch)
            stats.update(delta_hits(ref,a))
            totals[reference].update(stats)
            if seq==FOCUS:
                focus_summary[reference]=dict(stats)
            for row in same_stage_difference(ref,a):
                stage_rows.append(dict(sequence=seq,reference=reference,**row))
                stages[reference][row["stage"]+"_FP"]+=row["delta_FP"]
                stages[reference][row["stage"]+"_TP"]+=row["delta_TP"]
                if seq==FOCUS:
                    focus_summary[reference][row["stage"]+"_FP"]=row["delta_FP"]
                    focus_summary[reference][row["stage"]+"_TP"]=row["delta_TP"]
            switch_rows.extend(detailed)
            shifted.extend(shifts)
            errors.extend(individual)
            if seq==FOCUS:
                local_sw.extend(detailed)
            current.update({f"{reference}_{key}":int(v) for key,v in stats.items()})
        for label in ("M5","M6"):
            same,rows,details=fixed_boxes(arms[label],seq,label,ir if seq==FOCUS else None)
            fixed_rollup[label].update(same)
            current.update({f"{label}_{key}":v for key,v in same.items()})
            cf_rows.extend(rows)
            observations.extend(details)
            if seq==FOCUS:
                focus_summary["same_state_"+label]=dict(same)
        if seq==FOCUS:
            ep,ep_rows,pairs,first=feedback_episodes(arms,primary)
            focus_summary["shared_feedback"]=dict(ep)
            detail=focus_timelines(arms,observations,errors,local_sw,first,pairs,primary)
            fp_cases.extend(errors)
            cases.extend(observations)
            frames.extend(dict(sequence=seq,frame=i,**{label+"_"+f:arm.frames[i-1]["counts"][f]
                          for label,arm in arms.items() for f in FIELDS}) for i in range(1,n+1))
        per_sequence.append(current)
        print(f"{seq}: {current['delta_FP']:+d} FP, {current['delta_FN']:+d} FN, {current['delta_IDSW']:+d} IDSW",flush=True)
    require(tuple(totals["A2"][k] for k in ("FP","FN","IDSW"))==(77,-61,-10),
            "File totals no longer reproduce the confirmed M5 contrast")
    for ref,counter in stages.items():
        for f in ("TP","FP"):
            require(sum(n for k,n in counter.items() if k.endswith("_"+f))==totals[ref][f],"Stage attribution did not reconcile")
    for name,rows,lead in (
            ("per_sequence.csv",per_sequence,("sequence","length","delta_FP","delta_FN","delta_IDSW")),
            ("stage_deltas.csv",stage_rows,("sequence","reference","stage","delta_FP","delta_TP")),
            ("frame_counts_focus.csv",frames,("sequence","frame")),
            ("same_state_clear.csv",cf_rows,("sequence","arm","frame")),
            ("same_state_observations_focus.csv",cases,("sequence","arm","frame","track","source","raw_row","anchor_GT")),
            ("unpaired_fp_focus.csv",fp_cases,("sequence","reference","frame","kind","track","stage")),
            ("switches.csv",switch_rows,("sequence","reference","frame","GT","side")),
            ("relocated_switches.csv",shifted,("sequence","reference","GT","reference_frame","M5_frame")),
            ("shared_feedback_episodes.csv",ep_rows,("sequence","frame","anchor_GT","M5_track","M6_track"))):
        csv_table(args.output/name,rows,lead)
    write(args.output/"focus_timelines.json",detail)
    write(args.output/"summary.json",dict(status="M5_FORENSICS_COMPLETE",scope=scope,focus=FOCUS,
          totals=totals,stage_sums=stages,focus_summary=focus_summary,same_state_clear=fixed_rollup,
          protocol=dict(A2="M4_A2 with fixed R",M5="adaptive R with state feedback",M6="adaptive R with M0 canonical state",
                        stage_count="phase of the actual emitted FP/TP, not a causal attribution",
                        same_state="replace all emitted TCMO boxes in one frame with stored fixed-R boxes; keep actual prior CLEAR history and other rows",
                        lineage="native birth frame and original F row; no numerical ID comparison across arms",
                        predictions_replayed=False)))
    write(args.output/"complete.json",dict(status="M5_FORENSICS_COMPLETE",r2_summary_sha256=c["summary_sha256"],
          r2_prediction_kit_sha256=kit,analysis_code={p.name:sha(p) for p in Path(__file__).parent.glob("*.py")},
          files_sha256={p.name:sha(p) for p in args.output.iterdir()}))
    print("M5_FORENSICS_COMPLETE",flush=True)


if __name__=="__main__":
    main()
