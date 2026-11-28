"""Verify public TCMO evidence without using private images, annotations or caches."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root):
    def json_at(name):
        return json.loads((root/name).read_bytes())

    def csv_at(name):
        with (root/name).open(encoding="utf-8-sig",newline="") as stream:
            return list(csv.DictReader(stream))

    def digest(name):
        return hashlib.sha256((root/name).read_bytes()).hexdigest()

    manifest = json_at("manifest.json")
    public_files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
                    and "__pycache__" not in p.parts and p != root/"manifest.json"}
    require(public_files==set(manifest["files_sha256"]) and all(
        digest(k)==v for k,v in manifest["files_sha256"].items()), "Release file list or checksum changed")
    require(all(Path(p).suffix in {".md",".json",".csv",".py"} for p in public_files), "Unexpected media or binary in release")
    require(manifest["stage"]=="R0_COMPLETE" and manifest["r1"]=="NOT_RUN","Experiment status differs")
    require(manifest["review_status"]=={"model_auxiliary":"COMPLETE","human":"PENDING"},"Review state differs")

    data = json_at("opportunity/summary.json")
    counts = data["all_counts"]
    for name, expected in {
        "geometry/mapping.json":data["mapping_sha256"],
        "calibration/calibration_lock.json":data["calibration_sha256"],
        "m0/full/sampler_parity.json":data["sampler_parity_sha256"],
        **{f"assets/aux_{m}_manifest.json":x for m,x in data["aux_manifest_hashes"].items()},
    }.items():
        require(digest(name)==expected,"Frozen input receipt differs: "+name)
    mapping = json_at("geometry/mapping.json")
    diagnostics = json_at("geometry/training_alignment_audit.json")
    train = json_at("assets/split.json")
    require(mapping["validity"]["status"]=="COARSE_R0_ONLY" and mapping["validation"]["train_audit_sha256"]==
            digest("geometry/training_alignment_audit.json"),"Mapping receipt differs")
    require(diagnostics["development_gt_read"] is False and diagnostics["split_sha256"]==train["archive_sha256"],
            "Mapping training split differs")
    split_counts={k:len(v) for k,v in train["split"].items()}
    require(split_counts==dict(fit=51,calibration=11,holdout=12,test=30),"Split coverage differs")
    lock = json_at("calibration/calibration_lock.json")
    require(lock["fit_scope"]=="fit" and lock["split_sha256"]==digest("assets/split.json"),"Calibration scope differs")
    for mod in ("V","T"):
        aux=json_at(f"assets/aux_{mod}_manifest.json")
        knots=lock["modalities"][mod]
        p,q=knots["score_thresholds"],knots["q_thresholds"]
        require(len(p)==len(q)>=2 and all(x<y for x,y in zip(p,p[1:])) and
                all(0<=x<=y<=1 for x,y in zip(q,q[1:])),"Invalid monotone score calibration")
        require(aux["contract"]["checkpoint_sha256"]==knots["checkpoint_sha256"] and aux["frames"]==41521
                and aux["split_sha256"]==digest("assets/split.json"),"Auxiliary manifest differs")
        require(aux["contract"]["exporter_sha256"]==digest("repro/detectors/export_aux.py")
                and Counter(row["scope"] for row in aux["sequences"].values())==split_counts,
                "Auxiliary exporter or partition evidence differs")

    full=json_at("m0/full/sampler_parity.json")
    smoke=json_at("m0/smoke/sampler_parity.json")
    for kind,record,sequences,total in (("full",full,30,12590),("smoke",smoke,4,1820)):
        require(record["status"]=="R0_M0_SAMPLER_PARITY_PASS" and len(record["verified"])==sequences
                and record["total_frames"]==total and record["risk_capture_sha256"]==digest(f"m0/{kind}/risk_complete.json"),
                "M0 parity coverage or checksum differs")
        require(all(len(v["paired_streams_sha256"])==5 and all(re.fullmatch("[0-9a-f]{64}",h or "")
                for h in v["paired_streams_sha256"].values()) for v in record["verified"].values()),
                "A paired M0 stream lacks its checksum")
        require(record["auxiliary_cache_read"] is False and record["ground_truth_read"] is False,
                "The prediction child input scope differs")
    require(json_at("m0/full/risk_complete.json")["sampler_sha256"]==digest("repro/sampler/sampler.py"),"Sampler code differs")
    seq=csv_at("opportunity/per_sequence.csv")
    grouped=csv_at("opportunity/per_source_group.csv")
    require(len(seq)==len(grouped)==30 and {x["scope"] for x in seq}==set(full["sequences"]),
            "Official development sequences differ")
    for table in (seq,grouped):
        require(all(sum(int(x[k]) for x in table)==v for k,v in counts.items()),"Per-sequence or proxy totals differ")
    for filename in ("all_fn_opportunities.csv","eligible_fn_opportunities.csv"):
        table=csv_at("opportunity/"+filename)
        require(len(table)==1 and all(k=="scope" or int(value)==counts[k] for k,value in table[0].items()),
                "Derived opportunity table differs: "+filename)
    require(counts["all_m0_fn"]==data["m0_fn"]==116724 and counts["eligible_anchored_m0_fn"]==440 and
            counts["V_only"]+counts["T_only"]+counts["both"]==counts["any_aux"]==32096 and
            counts["assigned_native_supported_posterior_iou50"]==85,
            "Frozen R0 denominators or headline counts differ")

    index=csv_at("cases/card_index.csv")
    reviews=csv_at("cases/case_review.csv")
    public_receipt=json_at("cases/card_index_receipt.json")
    require(len(index)==len(reviews)==public_receipt["records"]==18 and len({r["sequence"] for r in index})==4,
            "Review coverage differs")
    require(public_receipt["review_status"]==manifest["review_status"],"Review receipt status differs")
    for number,(i,r) in enumerate(zip(index,reviews,strict=True),1):
        require(i["card"]==r["card"]==f"C{number:02d}" and int(i["page"])==number and i["frame"]==r["frame"]
                and i["sequence"]==r["sequence"] and i["human_review"]=="PENDING" and i["model_auxiliary_review"]=="COMPLETE"
                and r["human_review"]=="待人工复核" and r["model_auxiliary_review"]=="已核对图像和几何"
                and re.fullmatch("[0-9a-f]{64}",i["card_sha256"]) is not None and "/" not in i["card_basename"],
                "Case index ordering or review state differs")
    print("Verified R0: 30 sequences, 12,590 frames, 150 parity hashes, 116,724/440 opportunities, 18 review records.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    verify(parser.parse_args().root)
