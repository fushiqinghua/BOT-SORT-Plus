"""Paired R2 results and identity/measurement diagnostics on frozen official GT."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from assets import EVALUATION_SHA, METHOD, checked, read, require, sha, write
from association import overlap
from offline import METRICS, TRACK_EVAL_COMMIT, anchor_identity, box_xyxy, csv_table
from run import audit_path, audit_records, path_of


BASE=("M0","M1","A0")
ALIGN=("M4_A1","M4_A2")
FINAL=("M5","M6")
CASE_GT={
    "DJI_0061_2":{(52,20),(79,15),(115,22),(132,113),(133,113),(138,18),(219,119),
                  (219,139),(220,139),(221,139),(222,139),(223,139)},
    "DJI_0327_3":{(43,27),(70,27),(166,87),(169,78),(170,78),(171,78),(219,25),(332,176)},
}


def manifest(args,scope,ref,final):
    result={name:(args.r1/"full"/name,ref[name]) for name in ("M0","M1")}
    needed=(("full_m4",("A0",*ALIGN)),("full_m56",FINAL)) if final else (("full_m4",("A0",*ALIGN)),)
    for folder,names in needed:
        phase=read(args.root/folder/"verification.json")
        require(phase["status"]=="R2_FULL_REPLAY_PASS" and phase["lengths"]==scope and
                phase["kit_sha256"]==sha(args.root/"r2_prediction_lock.json") and set(phase["checks"])==set(names),
                "Evaluation requires verified complete full replay")
        result.update({name:(args.root/folder/name,phase["checks"][name]) for name in names})
    return result


def score(args,scope,locations,inputs,out):
    view=out/"eval_input"
    (view/"protocols").mkdir(parents=True)
    gt=Path(inputs["ground_truth"]["root"])
    for seq in scope:
        checked(gt/seq/"gt/gt.txt",inputs["ground_truth"]["sha256"][seq])
    for name,(root,proof) in locations.items():
        proto=read(root/"protocols"/(METHOD+".json"),proof["protocol_sha256"])
        proto["config"]["name"]=proto["name"]=name
        write(view/"protocols"/(name+".json"),proto)
        dest=view/"trackers"/name/"data"
        dest.mkdir(parents=True)
        for seq in scope:
            one=checked(path_of(root,"mot",seq),proof["sequence"][seq]["hashes"]["mot"])
            shutil.copyfile(one,dest/one.name)
    metrics=out/"trackeval"
    metrics.mkdir()
    command=[sys.executable,"-Bu",str(args.source/"tools/evaluate_botsort_plus.py"),
             "--run-dir",str(view),"--trackers",*locations,"--reference-tracker","A0",
             "--gt-root",str(gt),"--trackeval-root",inputs["trackeval"]["root"],"--output-dir",str(metrics)]
    with (out/"trackeval.log").open("xb") as stream:
        try:
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True,cwd=args.source)
        except subprocess.CalledProcessError:
            print((out/"trackeval.log").read_text()[-6200:],flush=True)
            raise
    audit=read(metrics/"evaluation_audit.json")
    require(audit["status"]=="COMPLETE" and audit["evaluator"]["commit"]==TRACK_EVAL_COMMIT and
            audit["ground_truth"]["sha256"]==inputs["ground_truth"]["sha256"] and
            audit["validation"]["sequences"]==scope,"TrackEval or official GT scope changed")
    data=read(metrics/"summary.json",audit["summary_sha256"])
    groups={(row["tracker"],row["sequence"]):{k:row[k] for k in METRICS} for row in data["results"]}
    require(data["status"]=="PASS" and set(groups)=={(arm,seq) for arm in locations for seq in (*scope,"COMBINED_SEQ")},
            "Missing official metrics")
    old=read(args.r1/"report/summary.json")
    before={row["arm"]:row for row in old["comparison"]}
    for a,b in (("M0","M0"),("M1","M1"),("A0","M3")):
        require(all(groups[a,"COMBINED_SEQ"][key]==before[b][key] for key in METRICS),
                f"Frozen reference scoring changed for {a}")
    return view,groups,audit


def native_ir(path,expected):
    checked(path,expected)
    gt=defaultdict(dict)
    with path.open(encoding="utf-8-sig") as stream:
        for row in csv.reader(stream):
            if not row or float(row[6])==0:
                continue
            f,gid=(int(float(v)) for v in row[:2])
            require(gid not in gt[f],"Duplicate audited native IR GT")
            gt[f][gid]=box_xyxy([float(v) for v in row[2:6]])
    return gt


def events(folder,seq,receipt):
    emitted,regular={},{}
    native=checked(path_of(folder,"native_events",seq),receipt["hashes"]["native_events"])
    weak=checked(path_of(folder,"weak_events",seq),receipt["hashes"]["weak_events"])
    for line in native.read_text(encoding="utf-8-sig").splitlines():
        row=json.loads(line)
        if row["event"] not in {"match","recovered","native_birth"}:
            continue
        regular[row["frame"],row["track_id"]]=(row.get("stage","B_recovery" if row["event"]=="recovered" else "native_birth"),
                                             row["det_index"])
    for line in weak.read_text(encoding="utf-8-sig").splitlines():
        row=json.loads(line)
        if row["event"]=="committed":
            regular[row["frame"],row["track_id"]]="W0",row["det_index"]
    for row in audit_records(checked(audit_path(folder,seq),receipt["tcmo_sha256"])):
        for ev in row["events"]:
            if ev["event"] in ("committed","emitted_only"):
                key=row["frame"],ev["track_id"]
                require(key not in emitted and key not in regular,"R2 duplicated a current observation")
                emitted[key]=ev
    return emitted,regular


def mean_box(mean):
    x=np.asarray(mean)
    return np.r_[x[:2]-x[2:4]/2,x[:2]+x[2:4]/2].tolist()


def choose_native_support(row,target,ir):
    sims={gid:overlap(row["native_box"],b) for gid,b in ir.items()}
    top=max(sims.values(),default=0.)
    best=[gid for gid,v in sims.items() if abs(v-top)<1e-12 and top>=.5]
    if len(best)!=1:
        return "unverified"
    if best[0]==target:
        return "same"
    return "other" if sims.get(target,0.)<.5 else "overlapping_targets"


def attribute(arm,seq,frames,base,ref,measurements,thermal_gt,regular):
    counts=Counter()
    cases={}
    raw=[]
    for f,(current,before,zero) in enumerate(zip(frames,base,ref,strict=True),1):
        require(current["frame"]==f and current["gt_ids"]==before["gt_ids"]==zero["gt_ids"],
                "Official CLEAR frame or GT keys differ across arms")
        for key,comparison in (("M0",before),("A0",zero)):
            now,then=set(current["coverage"]),set(comparison["coverage"])
            counts["new_hits_vs_"+key]+=len(now-then)
            counts["lost_hits_vs_"+key]+=len(then-now)
    for (f,tid),event in measurements.items():
        frame=frames[f-1]
        target=anchor_identity(frames,event,f)
        output=frame["outputs"][tid]
        mod=event["source_key"][2]
        matched=output["matched_gt"]
        final_box=box_xyxy(output["box_xywh"])
        require(np.allclose(final_box,event["output_box"],rtol=0,atol=1e-9),"Auxiliary audit output differs from CLEAR")
        counts["auxiliary_outputs"]+=1
        counts["aux_"+mod]+=1
        counts["aux_fp_"+mod]+=matched is None
        counts["aux_tp_"+mod]+=matched is not None
        counts["strict_original_id"]+=target is not None and matched==target and target not in base[f-1]["coverage"]
        counts["strict_original_id_"+mod]+=target is not None and matched==target and target not in base[f-1]["coverage"]
        counts["history_unknown_"+mod]+=target is None
        counts["aux_other_rgb_id_"+mod]+=target is not None and matched is not None and matched!=target
        if target is not None:
            if mod=="T":
                support=choose_native_support(event,target,thermal_gt[f])
                counts["T_native_"+support]+=1
                counts["T_native_"+support+"_fp"]+=matched is None
                counts["T_native_"+support+"_original_id"]+=matched==target and target not in base[f-1]["coverage"]
            rgb=frame["gt_boxes"].get(target)
            if rgb is not None:
                gt=box_xyxy(rgb)
                if mod=="T" and support=="same":
                    a,b=overlap(event["native_box"],gt),overlap(event["mapped_box"],gt)
                    counts["T_same_mapping_cross_up"]+=a<.5<=b
                    counts["T_same_mapping_cross_down"]+=b<.5<=a
                if "fixed_posterior_mean" in event:
                    fixed=mean_box(event["fixed_posterior_mean"])
                    iou0,iou1=overlap(fixed,gt),overlap(final_box,gt)
                    err0=np.linalg.norm((np.asarray(fixed[:2])+fixed[2:])*.5-(np.asarray(gt[:2])+gt[2:])*.5)
                    err1=np.linalg.norm((np.asarray(final_box[:2])+final_box[2:])*.5-(np.asarray(gt[:2])+gt[2:])*.5)
                    raw.append(dict(sequence=seq,arm=arm,frame=f,source=mod,native_identity=support if mod=="T" else "V",
                                    fixed_iou=iou0,adaptive_iou=iou1,fixed_center_px=float(err0),adaptive_center_px=float(err1)))
        for gr in CASE_GT.get(seq,()):
            if gr==(f,target):
                cases[gr]=(event,tid)
    out=[]
    for f,gid in sorted(CASE_GT.get(seq,())):
        value=frames[f-1]
        hit=value["coverage"].get(gid)
        row=value["outputs"].get(hit) if hit is not None else None
        source=measurements.get((f,hit)) if row else None
        native=regular.get((f,hit)) if row else None
        optional=cases.get((f,gid))
        candidate=optional[0] if optional else None
        out.append(dict(sequence=seq,frame=f,GT=gid,arm=arm,matched_track=hit,
                        matched_stage="TCMO_"+source["source_key"][2] if source else native[0] if native else None,
                        matched_input_row=source["source_key"][3] if source else native[1] if native else None,
                        matched_iou=row["gt_ious"][gid] if row else None,
                        anchored_aux_track=optional[1] if optional else None,
                        anchored_aux_source=candidate["source_key"][2] if candidate else None,
                        anchored_aux_row=candidate["source_key"][3] if candidate else None,
                        anchored_aux_alignment=candidate.get("alignment_scope","A0") if candidate else None,
                        anchored_aux_target_iou=overlap(candidate["output_box"],box_xyxy(value["gt_boxes"][gid]))
                                                if candidate and gid in value["gt_boxes"] else None))
    return counts,out,raw


def evaluate(args,scope,model,ref,stage):
    from experiments.vttiny_gmc.round3_joint.analysis import evaluate_sequence, load_trackeval

    final=stage=="report"
    locations=manifest(args,scope,ref,final)
    inputs=read(args.r42/"evaluation_inputs.json",EVALUATION_SHA)
    require(inputs["sequences"]==scope and inputs["frames"]==12590,"Official evaluation scope changed")
    out=args.root/stage
    out.mkdir()
    view,scores,audit=score(args,scope,locations,inputs,out)
    trackeval,_=load_trackeval(Path(inputs["trackeval"]["root"]))
    project=args.r0.parents[4]
    ir_root=project/"data/official_gt/GT/GT_01/test"
    receipt_path=args.r1/"forensics/dea774402dad8def/code/gt_receipt.json"
    old_proof=read(args.r1/"forensics/dea774402dad8def/derived/complete.json")
    receipt=read(receipt_path,old_proof["paired_gt_receipt_sha256"])
    ir_sha={row["sequence"]:row["per_modality"]["ir"]["gt_sha256"] for row in receipt["by_sequence"]}
    totals=defaultdict(Counter)
    paired,case_rows,noise_rows=[],[],[]
    for seq,n in scope.items():
        thermal=native_ir(ir_root/seq/"gt/gt.txt",ir_sha[seq])
        ledgers={}
        for arm in locations:
            clear=evaluate_sequence(trackeval,Path(inputs["ground_truth"]["root"]),view/"trackers",arm,seq,n,out)
            require(all(clear["counts"][key]==scores[arm,seq][key] for key in ("FP","FN","IDSW")),
                    f"Wrong official CLEAR counts {arm}/{seq}")
            ledgers[arm]=clear["frames"]
        for arm,(folder,proof) in locations.items():
            observations,primary=events(folder,seq,proof["sequence"][seq])
            counts,cases,noise=attribute(arm,seq,ledgers[arm],ledgers["M0"],ledgers["A0"],observations,thermal,primary)
            require(counts["new_hits_vs_A0"]-counts["lost_hits_vs_A0"]==scores["A0",seq]["FN"]-scores[arm,seq]["FN"] and
                    counts["new_hits_vs_M0"]-counts["lost_hits_vs_M0"]==scores["M0",seq]["FN"]-scores[arm,seq]["FN"],
                    "Paired coverage does not explain the FN change")
            totals[arm].update(counts)
            case_rows.extend(cases)
            noise_rows.extend(noise)
            paired.append(dict(arm=arm,sequence=seq,input_frames=n,**scores[arm,seq],**counts))
        print(f"R2 CLEAR {seq}: {len(locations)} arms",flush=True)
    compared=[dict(arm=arm,**scores[arm,"COMBINED_SEQ"],**totals[arm]) for arm in locations]
    chosen="M4_"+model["alignment_for_M5_M6"]
    comparisons=[("M4_A1","A0"),("M4_A2","A0"),("M4_A2","M4_A1")]
    if final:
        comparisons += [("M5",chosen),("M6","M5"),("M6","M0"),("M6","M1")]
    deltas=[dict(arm=a,reference=b,**{k:scores[a,"COMBINED_SEQ"][k]-scores[b,"COMBINED_SEQ"][k] for k in METRICS})
            for a,b in comparisons]
    noise_diag={}
    for arm in FINAL if final else ():
        rows=[r for r in noise_rows if r["arm"]==arm]
        noise_diag[arm]=dict(known_anchor_and_gt=len(rows),
              smoother_cross_up=sum(r["fixed_iou"]<.5<=r["adaptive_iou"] for r in rows),
              smoother_cross_down=sum(r["adaptive_iou"]<.5<=r["fixed_iou"] for r in rows),
              fixed_center_median_px=float(np.median([r["fixed_center_px"] for r in rows])) if rows else None,
              adaptive_center_median_px=float(np.median([r["adaptive_center_px"] for r in rows])) if rows else None)
    state="R2_COMPLETE" if final else "R2_M4_COMPLETE"
    csv_table(out/"comparison.csv",compared,("arm",*METRICS,"strict_original_id","strict_original_id_T"))
    csv_table(out/"deltas.csv",deltas,("arm","reference",*METRICS))
    csv_table(out/"per_sequence.csv",paired,("arm","sequence","input_frames",*METRICS))
    csv_table(out/"case_frames.csv",case_rows,("sequence","frame","GT","arm"))
    if final:
        csv_table(out/"noise_paired.csv",noise_rows,("sequence","frame","source","arm"))
    information=dict(status=state,scope=scope,frames_per_arm=12590,trackeval=TRACK_EVAL_COMMIT,
                     chosen_M4_for_M5_M6=chosen,comparison=compared,deltas=deltas,
                     same_state_noise_diagnostic=noise_diag,
                     technical={arm:entry[1]["totals"] for arm,entry in locations.items()},
                     protocol=dict(primary_M0_BG_R_W0=True,R1_primary_detection_ReID_GMC_frozen=True,
                                   M5_R="fixed R for association, adaptive R only on private center update",
                                   M6="same TCMO as M5 on canonical M0 state with auxiliary outputs only"))
    write(out/"summary.json",information)
    write(out/"complete.json",dict(status=state,summary_sha256=sha(out/"summary.json"),
                                    trackeval_summary_sha256=audit["summary_sha256"],
                                    table_sha256={p.name:sha(p) for p in out.glob("*.csv")}))
    print(state,flush=True)
