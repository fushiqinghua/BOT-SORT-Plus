"""Verify and run staged R2 replays under the immutable R1 prediction contract."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np

from assets import CALIBRATION_SHA, MAPPING_SHA, METHOD, PRIMARY, R41_SHA, SMOKE, checked, read, require, runtime_pins, sha, write
from run import STREAMS, audit_path, audit_records, include_source, path_of


MODES=("A0","M4_A1","M4_A2","M5","M6")
STAGES={"smoke_m4":MODES[:3],"full_m4":MODES[:3],"smoke_m56":MODES[3:],"full_m56":MODES[3:]}
CODE=("run_r2.py","r2_online.py","tra_model.py")


def live_prediction(args):
    source = include_source(args.source)
    kit = read(args.kit,args.digest)
    require(set(kit)=={"status","prediction_bundle","prediction_bundle_sha256","training_lock","training_lock_sha256","r2_code"}
            and kit["status"]=="R2_PREDICTION_LOCKED", "Expected a GT-free R2 run lock")
    bundle_file=Path(kit["prediction_bundle"])
    bundle = read(bundle_file,kit["prediction_bundle_sha256"])
    model = read(kit["training_lock"],kit["training_lock_sha256"])
    require(bundle["schema"]=="tcmo_r1_prediction_v1" and bundle["primary"]==PRIMARY and
            model["schema"]=="tcmo_r2_training_lock_v1" and model["mapping_sha256"]==MAPPING_SHA and
            model["calibration_sha256"]==CALIBRATION_SHA, "Prediction inputs changed")
    for folder,pins in ((Path(__file__).parent,kit["r2_code"]),(bundle_file.parent/"implementation",bundle["code"])):
        for file,digest in pins.items():
            checked(folder/file,digest)
    chosen={seq:bundle["sequences"][seq] for seq in args.sequences}
    require(chosen and len(chosen)==len(args.sequences), "Invalid R2 sequence selection")
    original=read(bundle["w0_bundle"],R41_SHA)
    from tools.research.wem_r41 import batch
    settings=original["settings"]
    require(set(settings)<=set(batch.PREDICTION_KEYS), "R1 bundle obtained nonprediction paths")
    sys.path.insert(0,str(Path(settings["runtime_root"])/"tracking_runtime"))
    import boxmot
    runtime_pins(boxmot,source,original)
    worker = batch.predictor("W0",original)
    from capture import WORKER_BLOB, pinned_source, replace_once
    from r2_online import make_r2_loop

    manifests={}
    worker._r41_closed=make_r2_loop(args.arm,bundle,model,manifests)
    if args.arm=="M6":
        original_worker=batch._worker_source(pinned_source(worker,WORKER_BLOB).decode("utf-8"))
        original_worker=replace_once(original_worker,
            '                                                   for r in result])\n                return result\n',
            '                                                   for r in result])\n                return self.wem.publish(result)\n')
        exec(compile(original_worker,worker.__file__,"exec"),worker.__dict__)
    require(not args.output.exists(),"R2 prediction needs a new output directory")
    status=worker.run(settings,METHOD,args.output,list(chosen),probe_mode="off")
    protocol_path=args.output/"protocols"/(METHOD+".json")
    protocol=read(protocol_path)
    require(status==0 and protocol["status"]=="COMPLETE" and protocol["sequences"]==chosen=={
        seq:manifests[seq]["counts"]["frames"] for seq in manifests},"Incomplete R2 replay")
    write(args.output/"run_receipt.json",dict(status="R2_REPLAY_COMPLETE",arm=args.arm,
          sequences=chosen,ground_truth_read=False,state_feedback=args.arm!="M6",kit_sha256=args.digest,
          protocol_sha256=sha(protocol_path),sequence_audit=manifests))


def launch(folder,arm,scope,args,kit):
    print(f"Starting {folder.name}/{arm} on {len(scope)} sequences",flush=True)
    log=folder/f"{arm}.log"
    command=[sys.executable,"-Bu",str(Path(__file__).resolve()),"_predict","--source",str(args.source),
             "--output",str(folder/arm),"--kit",str(kit),"--digest",sha(kit),"--arm",arm,"--sequences",*scope]
    with log.open("xb") as stream:
        try:
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
        except subprocess.CalledProcessError:
            print(log.read_bytes()[-6300:].decode(errors="replace"),flush=True)
            raise
    print(f"Finished {folder.name}/{arm}",flush=True)


def mot_map(path):
    result={}
    with path.open(encoding="utf-8-sig") as stream:
        for line in csv.reader(stream):
            key=int(line[0]),int(line[1])
            require(key not in result,"Duplicate MOT output")
            result[key]=line
    return result


def verify(folder,arm,scope,args,kit,reference):
    from experiments.vttiny_gmc.round3_joint.common import assert_same_inputs
    from tools.evaluate_botsort_plus import _check_mot

    out=folder/arm
    receipt=read(out/"run_receipt.json")
    original_arm="M0" if arm=="M6" else "M3"
    old_root=args.r1/"full"/original_arm
    old=read(old_root/"protocols"/(METHOD+".json"),reference[original_arm]["protocol_sha256"])
    protocol=read(out/"protocols"/(METHOD+".json"),receipt["protocol_sha256"])
    require(receipt["status"]=="R2_REPLAY_COMPLETE" and receipt["arm"]==arm
            and receipt["kit_sha256"]==sha(kit) and receipt["ground_truth_read"] is False
            and receipt["state_feedback"]==(arm!="M6") and receipt["sequences"]==scope==protocol["sequences"]
            and protocol["status"]=="COMPLETE" and protocol["config"]==old["config"],"Closed-loop protocol differs from R1")
    assert_same_inputs(old,protocol,scope)
    totals,seqs=Counter(),{}
    for seq,count in scope.items():
        cam=protocol["joint_batch"]["camera_manifests"][seq]
        require(cam["mode"]=="cached" and cam["frames"]==count and cam["source"]==old["joint_batch"]["camera_manifests"][seq]["source"],
                "Frozen GMC cache differs")
        ref=reference[original_arm]["sequence"][seq]
        hashes={stream:sha(path_of(out,stream,seq)) for stream in STREAMS}
        _check_mot(path_of(out,"mot",seq),count)
        require(hashes["mot"]==protocol["output_prediction_hashes"][seq],"MOT prediction receipt differs")
        scope_ref=receipt["sequence_audit"][seq]
        path=checked(audit_path(out,seq),scope_ref["sha256"])
        if arm=="A0":
            require(hashes==ref["hashes"] and scope_ref["sha256"]==ref["tcmo_sha256"],
                    f"New geometry hook changed locked R1 M3: {seq}")
        if arm=="M6":
            require(all(hashes[k]==ref["hashes"][k] for k in STREAMS if k!="mot"),
                    f"Output-only replay changed official M0 state or native events: {seq}")
            base=mot_map(checked(path_of(old_root,"mot",seq),ref["hashes"]["mot"]))
            emitted=mot_map(path_of(out,"mot",seq))
            require(all(emitted.get(k)==v for k,v in base.items()),"M6 changed an original M0 MOT row")
            delta={k:emitted[k] for k in emitted.keys()-base.keys()}
        counters,first=Counter(),None
        for time,item in enumerate(audit_records(path),1):
            require(item["frame"]==time and item["sequence"]==seq,"Invalid R2 replay clock")
            counters.update(item["counts"])
            physical=set()
            for event in item["events"]:
                names=[tuple(k) for k in event["group_keys"]]
                require(not (physical&set(names)) and tuple(event["source_key"]) in names and
                        event["source_key"][:2]==[seq,time] and event["primary_det_index"] is None,
                        "A physical candidate or its group was consumed twice")
                physical.update(names)
                past=event.get("A2_history_frames")
                if past is not None:
                    require(len(set(past))>=3 and min(past)>=time-5 and max(past)<time,"A2 used noncausal or insufficient history")
                if "fixed_noise" in event:
                    require(arm in ("M5","M6") and event["noise_used_for_association"] is False,
                            "Adaptive R affected association")
                if arm=="M6":
                    require(not event["state_committed"] and not event["spent_after"],"M6 wrote a canonical trajectory")
                    if event["event"]=="emitted_only":
                        require(event["output_emitted"],"M6 event lacks a published output")
                        row=delta.pop((time,int(event["track_id"])))
                        x,y,w,h=map(float,row[2:6])
                        require(np.allclose([x,y,x+w,y+h],event["output_box"],rtol=0,atol=1e-9),"M6 output box differs")
                if first is None and event["state_committed"]:
                    first=dict(frame=time,track=event["track_id"],source=event["source_key"],
                               stage_hash=item["post_w0_pre_tcmo_sha256"])
        require(counters["frames"]==count and dict(counters)==scope_ref["counts"] and (arm!="M6" or not delta),
                f"Replay audit and track output differ at {seq}/{arm}")
        totals.update(counters)
        seqs[seq]=dict(hashes=hashes,tcmo_sha256=scope_ref["sha256"],counts=dict(counters),first_commit=first)
    if arm in ("M5","M6"):
        require(totals["adaptive_updates_considered"]>0,"Adaptive-noise smoke did not reach the update path")
    return dict(sequences=len(scope),frames=sum(scope.values()),totals=dict(totals),sequence=seqs,
                protocol_sha256=receipt["protocol_sha256"],parity_with=original_arm if arm in ("A0","M6") else None)


def setup(args):
    include_source(args.source)
    lock=args.root/"fit/lock.json"
    training=read(args.root/"fit/training_summary.json")
    model=read(lock,training["frozen"])
    require(training["status"]=="R2_OFFLINE_COMPLETE" and
            model["alignment_for_M5_M6"]==training["M5_M6_alignment"],"Incomplete training-side release")
    for file,digest in model["fit_code"].items():
        checked(Path(__file__).parent/file,digest)
    r1done=read(args.r1/"evaluation_complete.json")
    require(r1done["status"]=="R1_REQUESTED_FOUR_ARMS_COMPLETE","R1 is incomplete")
    r1path=args.r1/"prediction_bundle.json"
    r1bundle=read(r1path,r1done["prediction_bundle_sha256"])
    full=read(args.r1/"full/verification.json",r1done["verification_sha256"])
    scope=full["lengths"]
    require(full["status"]=="R1_FOUR_ARM_REPLAY_PASS" and scope==r1bundle["sequences"]
            and len(scope)==30 and sum(scope.values())==12590,"R1 scope differs")
    kit=args.root/"r2_prediction_lock.json"
    write(kit,dict(status="R2_PREDICTION_LOCKED",prediction_bundle=str(r1path),prediction_bundle_sha256=sha(r1path),
                   training_lock=str(lock),training_lock_sha256=sha(lock),
                   r2_code={rel:sha(Path(__file__).parent/rel) for rel in CODE}))
    return kit,scope,model,full["checks"]


def replay(args):
    kit,scope,model,checks=setup(args)
    if args.action=="evaluate":
        from evaluate_r2 import evaluate
        return evaluate(args,scope,model,checks,"report")
    if args.action=="full_m4":
        read(args.root/"smoke_m4/verification.json")
    elif args.action=="smoke_m56":
        require(read(args.root/"m4_report/summary.json")["status"]=="R2_M4_COMPLETE","M4 requires its complete metrics before M5/M6")
    elif args.action=="full_m56":
        read(args.root/"smoke_m56/verification.json")
    if args.action.startswith("full"):
        smoke=args.root/args.action.replace("full","smoke")/"verification.json"
        proof=read(smoke)
        require(proof["status"]=="R2_TECHNICAL_PASS" and proof["kit_sha256"]==sha(kit)
                and proof["lengths"]=={seq:scope[seq] for seq in SMOKE},"Full replay requires completed same-lock smoke")
    else:
        scope={seq:scope[seq] for seq in SMOKE}
    modes=STAGES[args.action]
    folder=args.root/args.action
    folder.mkdir()
    results={}
    with ThreadPoolExecutor(max_workers=len(modes)) as pool:
        jobs={arm:pool.submit(launch,folder,arm,scope,args,kit) for arm in modes}
        for arm,task in jobs.items():
            task.result()
            results[arm]=verify(folder,arm,scope,args,kit,checks)
    state="R2_TECHNICAL_PASS" if args.action.startswith("smoke") else "R2_FULL_REPLAY_PASS"
    write(folder/"verification.json",dict(status=state,kit_sha256=sha(kit),lengths=scope,checks=results))
    print(state,args.action,flush=True)
    if args.action=="full_m4":
        from evaluate_r2 import evaluate
        evaluate(args,scope,model,checks,"m4_report")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for name in (*STAGES,"evaluate"):
        arg=sub.add_parser(name)
        for key in ("source","r0","r1","r42","root"):
            arg.add_argument("--"+key,type=Path,required=True)
    p=sub.add_parser("_predict")
    for key in ("source","kit","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--digest",required=True)
    p.add_argument("--arm",choices=MODES,required=True)
    p.add_argument("--sequences",nargs="+",required=True)
    args=parser.parse_args()
    return live_prediction(args) if args.action=="_predict" else replay(args)


if __name__=="__main__":
    main()
