"""Fit TRA and center-noise tables using only the frozen official training side."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from assets import CALIBRATION_SHA, MAPPING_SHA, MODALITIES, checked, read, require, sha, write
from association import iou
from tra_model import (HISTORY_IOU, HISTORY_MARGIN, HISTORY_MIN, HISTORY_Q, HISTORY_WINDOW, SIZE_CUTS, STRENGTHS,
                       append_history, centers, fit_spatial, good_pairs, historical_offset, iou_rows,
                       offset_cells, shift_boxes, size_bin, sizes)
from r0_labels import audit_pairs, read_modality


SCOPES = ("fit", "calibration", "holdout")
ALIGN = ("A0", "A1", "A2")


def allow_training(permitted):
    """Refuse any test annotations or prediction files outside the locked training set."""
    import os

    allowed = {str(item.resolve()) for item in permitted}

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            source = os.fsdecode(args[0])
            if ("/test2017/" in source or "/test/" in source or "/gt/" in source
                    or ("/annotations/" in source and str(Path(source).resolve()) not in allowed)):
                raise PermissionError("Calibration may read only the official training labels")
    sys.addaudithook(audit)


def gt_summary(pairs, model, multiplier):
    rows = []
    for seq, arr in pairs.items():
        ir, rgb = arr[:, :4], arr[:, 4:]
        offset = multiplier * offset_cells(ir, model)
        moved = shift_boxes(ir, offset)
        raw, new = iou_rows(ir, rgb), iou_rows(moved, rgb)
        err = np.linalg.norm(centers(ir) + offset - centers(rgb), axis=1)
        rows.append(dict(sequence=seq, samples=len(arr), hits=int((new >= .5).sum()),
                         iou50=float(np.mean(new >= .5)), mean_iou=float(np.mean(new)),
                         up=int(((raw < .5) & (new >= .5)).sum()), down=int(((raw >= .5) & (new < .5)).sum()),
                         p50_px=float(np.median(err)), p90_px=float(np.quantile(err, .9))))
    return dict(pairs=sum(row["samples"] for row in rows), hits=sum(row["hits"] for row in rows),
                macro_iou50=float(np.mean([row["iou50"] for row in rows])),
                macro_mean_iou=float(np.mean([row["mean_iou"] for row in rows])),
                up=sum(row["up"] for row in rows), down=sum(row["down"] for row in rows), per_sequence=rows)


def unpack(rows, calibration):
    data = np.asarray([(*det["xyxy"], det["score"]) for det in rows], dtype=float).reshape(-1, 5)
    q = np.interp(data[:, 4], calibration["score_thresholds"], calibration["q_thresholds"])
    return data[:, :4], data[:, 4], q


def native_match(boxes, scores, gids, gt):
    """Confidence-ordered, native IoU=.5 one-to-one training labels."""
    if not len(gt) or not len(boxes):
        return {}
    scores_iou = iou(boxes, gt)
    claimed, pairs = set(), {}
    for row in np.argsort(-scores, kind="stable"):
        fit = scores_iou[row]
        if claimed:
            fit = fit.copy()
            fit[list(claimed)] = -1
        j = int(fit.argmax())
        if fit[j] >= .5:
            pairs[int(row)] = gids[j]
            claimed.add(j)
    return pairs


def frames_by_clip(raw):
    result = defaultdict(lambda: defaultdict(dict))
    for (seq, f0, _, file, gid), value in raw.items():
        key = (seq, 1 + int(f0))
        if gid in result[seq][int(f0) + 1]:
            raise ValueError(f"Duplicate raw training key {key}/{gid}/{file}")
        result[seq][int(f0) + 1][gid] = (value[0], np.asarray(value[2], dtype=float))
    return result


def add_samples(pool, mode, boxes, q, target, delta, raw_box, supports):
    if not len(boxes):
        return
    error = centers(boxes) + delta - centers(target)
    pool[mode].append(np.column_stack((boxes[:, 2:] - boxes[:, :2], q, error,
                                      iou_rows(raw_box, target), iou_rows(shift_boxes(boxes, delta), target), supports)))


def accumulate(seq, count, v_stream, t_stream, v_gt, t_gt, locks, spatial, amplitude):
    pools, pairs = defaultdict(list), Counter()
    memory = defaultdict(list)
    for f, (v, t) in enumerate(zip(v_stream, t_stream, strict=True), 1):
        v, t = json.loads(v), json.loads(t)
        require(all(row["frame"] == f and row["sequence"] == seq and row["modality"] == mod
                    and row["native_shape"] == [512,640] for row, mod in ((v,"V"),(t,"T"))) and
                Path(v["source_image_relpath"]).name == Path(t["source_image_relpath"]).name,
                f"Training frame pairing differs: {seq}/{f}")
        v_box, v_score, v_q = unpack(v["detections"], locks["V"])
        t_box, t_score, t_q = unpack(t["detections"], locks["T"])
        vg, tg = v_gt.get(f, {}), t_gt.get(f, {})
        vd = native_match(v_box, v_score, list(vg), [b for _, b in vg.values()])
        td = native_match(t_box, t_score, list(tg), [b for _, b in tg.values()])
        iv = [row for row in vd if v_q[row] >= .25]
        it = [row for row, gid in td.items() if t_q[row] >= .25 and gid in vg and vg[gid][0] == tg[gid][0]]
        if iv:
            vm = v_box[iv]
            add_samples(pools, "V", vm, v_q[iv], np.asarray([vg[vd[k]][1] for k in iv]),
                        np.zeros((len(iv),2)), vm, np.zeros(len(iv)))
        fixed = amplitude * offset_cells(t_box, spatial)
        if it:
            tm = t_box[it]
            ref = np.asarray([vg[td[k]][1] for k in it])
            add_samples(pools, "A0", tm, t_q[it], ref, np.zeros((len(it),2)), tm, np.zeros(len(it)))
            add_samples(pools, "A1", tm, t_q[it], ref, fixed[it], tm, np.zeros(len(it)))
            delta, used = [], []
            for k, side in zip(it, sizes(tm), strict=True):
                learned = historical_offset(memory[td[k]], f, float(side))
                delta.append(fixed[k] + (learned if learned is not None else 0.))
                used.append(learned is not None)
            add_samples(pools, "A2", tm, t_q[it], ref, np.asarray(delta), tm, np.asarray(used))
        # A native-match RGB detection is the training proxy for a regular
        # tracker observation. Candidate assignment below uses boxes/q only.
        # The GT key indexes its training history and audits pair identity.
        if iv:
            previous = good_pairs(v_box[iv], v_box, v_q, shift_boxes(t_box, fixed), t_q)
            for anchor, (rv, rt) in previous.items():
                gid = vd[iv[anchor]]
                delta = centers(v_box[rv]) - centers(t_box[rt]) - fixed[rt]
                append_history(memory[gid], f, float(sizes(t_box[rt])), delta)
                pairs["qualified_pairs"] += 1
                pairs["native_label_known"] += rv in vd and rt in td
                pairs["same_native_identity"] += rv in vd and rt in td and vd[rv] == td[rt]
        pairs["frames"] += 1
    require(pairs["frames"] == count, f"Training cache failed frame coverage: {seq}")
    stacked = {mode: np.concatenate(pool) if pool else np.empty((0,8))
               for mode, pool in ((name, pools[name]) for name in ("V", *ALIGN))}
    return stacked, pairs


def metrics(box):
    if not len(box):
        return dict(n=0, iou50=None, center_p50_px=None, center_p90_px=None, up=0, down=0, history_used=0)
    error = np.linalg.norm(box[:,3:5], axis=1)
    return dict(n=len(box), iou50=float((box[:,6] >= .5).mean()),
                center_p50_px=float(np.median(error)), center_p90_px=float(np.quantile(error,.9)),
                up=int(((box[:,5]<.5)&(box[:,6]>=.5)).sum()), down=int(((box[:,5]>=.5)&(box[:,6]<.5)).sum()),
                history_used=int(box[:,7].sum()))


def fit_noise(rows):
    """Winsorized second moment of mapped detection center minus RGB truth."""
    bins = size_bin(np.sqrt(rows[:,0] * rows[:,1]))
    result = {}
    for scale in range(4):
        broad = rows[bins == scale]
        for high in (0,1):
            narrow = rows[(bins == scale) & ((rows[:,2] >= .75) == bool(high))]
            used = narrow if len(narrow) >= 200 else broad if len(broad) >= 200 else rows
            samples = np.abs(used[:,3:5])
            cap = np.quantile(samples,.95,axis=0)
            diagonal = np.maximum(.01, np.mean(np.square(np.minimum(samples, cap)), axis=0))
            result[f"{scale}:{high}"] = dict(center_variance=diagonal.tolist(), original_group_n=len(narrow),
                                            fitted_n=len(used), winsorization_abs_px=cap.tolist())
    return result


def noise_metrics(rows, table):
    sizes_b = size_bin(np.sqrt(rows[:,0] * rows[:,1]))
    keys = [f"{s}:{int(q>=.75)}" for s,q in zip(sizes_b,rows[:,2],strict=True)]
    calibrated = np.asarray([table[k]["center_variance"] for k in keys])
    native = np.square(.05 * rows[:,:2])
    adapted = np.minimum(np.maximum(calibrated, native), 16*native)
    def coverage(sigma):
        cost = (np.square(rows[:,3:5]) / sigma).sum(axis=1)
        return dict(coverage95=float(np.mean(cost <= 5.99146455)), median_chi2=float(np.median(cost)),
                    nll=float(np.mean(.5*(cost + np.log(sigma).sum(axis=1)))))
    return dict(n=len(rows), native=coverage(native), adaptive=coverage(adapted))


def prepare(args):
    r0 = args.r0
    split_file = r0 / "assets/split.json"
    split = read(split_file)
    partition = {seq: scope for scope in SCOPES for seq in split["split"][scope]}
    require(len(partition)==74 and not set(partition) & set(split["split"]["test"]), "Frozen training split differs")
    raw_inputs = {mod: args.project / "data/raw/VT-Tiny-MOT/annotations" / f"instances_{plane}_train2017.json"
                  for mod,plane in (("V","00"),("T","01"))}
    allow_training(raw_inputs.values())
    calibration = read(r0 / "calibration/calibration_lock.json", CALIBRATION_SHA)
    require(calibration["status"] == "LOCKED" and sha(split_file) == calibration["split_sha256"],
            "Frozen split does not match R0 calibration")
    read(r0 / "assets/mapping.json", MAPPING_SHA)
    records, manifests, image_sets = {}, {}, {}
    for mod, plane in (("V","00"),("T","01")):
        annotation = checked(raw_inputs[mod], calibration["verified_training_inputs"][mod]["training_annotation_sha256"])
        records[mod], image_sets[mod], _ = read_modality(annotation, plane, partition)
        manifests[mod] = read(r0 / "aux_cache" / mod / "manifest.json", MODALITIES[mod]["manifest"])
    require(image_sets["V"] == image_sets["T"], "Native training frame keys are not aligned")
    gt_pairs, used = audit_pairs(records["V"],records["T"],partition)
    require(set(gt_pairs) <= set(partition) and all(row.get("class_disagreement",0)==0 for row in used),
            "Training native ID correspondence changed from R0")
    fits = {scope: {seq: arr for seq, arr in gt_pairs.items() if partition[seq] == scope} for scope in SCOPES}
    require(all(fits.values()), "At least one paired sequence is required in each training partition")
    spatial = fit_spatial(fits["fit"])
    calib_models = {str(s): gt_summary(fits["calibration"],spatial,s) for s in (0.,*STRENGTHS)}
    best = max(STRENGTHS,key=lambda s:(calib_models[str(s)]["macro_mean_iou"],-s))
    gt_validation = {scope: {label: gt_summary(fits[scope],spatial,factor)
                             for label,factor in (("A0",0.),("A1",best))} for scope in SCOPES}
    training = {mod:frames_by_clip(raw) for mod, raw in records.items()}
    del records, gt_pairs, fits
    return split_file, calibration, partition, manifests, spatial, calib_models, best, gt_validation, training, used


def run(args):
    (split_file, calibration, partition, manifests, spatial, strength_results,
     strength, gt_validation, frames, pair_scope) = prepare(args)
    args.output.mkdir(parents=True,exist_ok=False)
    stacks, sensor_pairs = defaultdict(dict), {}
    for seq, scope in sorted(partition.items(), key=lambda kv:(SCOPES.index(kv[1]),kv[0])):
        sources = {}
        for mod, manifest in manifests.items():
            note = manifest["sequences"][seq]
            root = args.r0 / "aux_cache" / mod
            receipt = read(root / f"{seq}.manifest.json", note["manifest_sha256"])
            require(note["scope"]==scope and note["frames"]==receipt["identity"]["frames"]
                    and receipt["data_sha256"]==note["data_sha256"], f"Incorrect training receipt {seq}/{mod}")
            sources[mod] = checked(root / f"{seq}.jsonl.gz", note["data_sha256"])
        count = manifests["V"]["sequences"][seq]["frames"]
        require(count == manifests["T"]["sequences"][seq]["frames"], f"Aux training frame length differs: {seq}")
        with gzip.open(sources["V"],"rt",encoding="utf-8") as v, gzip.open(sources["T"],"rt",encoding="utf-8") as t:
            stacks[scope][seq], sensor_pairs[seq] = accumulate(
                seq,count,v,t,frames["V"][seq],frames["T"][seq],calibration["modalities"],spatial,strength)
        if len(stacks[scope]) % 10 == 0 or len(stacks[scope]) == sum(v == scope for v in partition.values()):
            print(f"{scope}: {len(stacks[scope])} clips validated",flush=True)
    pooled = {scope:{mode: np.concatenate([s[mode] for s in group.values()])
                     for mode in ("V",*ALIGN)} for scope,group in stacks.items()}
    per_sequence = {s:{seq:{mode:metrics(arr) for mode,arr in values.items()} for seq,values in group.items()}
                    for s,group in stacks.items()}
    grouped = {s:{mode: dict(metrics(arr), macro_iou50=float(np.mean(
                    [r[mode]["iou50"] for r in per_sequence[s].values() if r[mode]["n"]])))
                  for mode,arr in values.items()} for s,values in pooled.items()}
    # Choose only between the two preregistered alignment variants for M5/M6.
    selected = max(("A1","A2"), key=lambda mode:grouped["calibration"][mode]["macro_iou50"])
    noise = {"V":fit_noise(pooled["fit"]["V"]), "T":fit_noise(pooled["fit"][selected])}
    measured_noise = {scope: {mod:noise_metrics(pooled[scope][mode],noise[mod])
                              for mod,mode in (("V","V"),("T",selected))} for scope in SCOPES}
    history_metrics = {scope:dict(sum((sensor_pairs[name] for name in group),Counter())) for scope,group in stacks.items()}
    model = dict(schema="tcmo_r2_training_lock_v1",status="TRAIN_SIDE_LOCKED", alignment_for_M5_M6=selected,
                 split_sha256=sha(split_file), mapping_sha256=MAPPING_SHA, calibration_sha256=CALIBRATION_SHA,
                 spatial=dict(spatial, strengths=list(STRENGTHS), selected_strength=strength),noise=noise,
                 history=dict(window=HISTORY_WINDOW,min_frames=HISTORY_MIN,q=HISTORY_Q,
                              iou=HISTORY_IOU,uniqueness_margin=HISTORY_MARGIN,scale_cuts=SIZE_CUTS),
                 fit_scope="official training fit 51, calibration 11, holdout 12",
                 selection=dict(A1="native GT calibration macro mean box IoU, fixed 2x2 cells with shrinkage",
                                M5_M6="calibration macro sequence IoU>=.5 on native-matched IR detections, A1 vs A2 only",
                                development_test_labels_used=False),
                 fit_code={Path(__file__).name:sha(__file__), "tra_model.py":sha(Path(__file__).with_name("tra_model.py"))})
    write(args.output/"lock.json",model)
    write(args.output/"training_summary.json",dict(status="R2_OFFLINE_COMPLETE",
          frozen=sha(args.output/"lock.json"),A1_strength=strength,M5_M6_alignment=selected,
          scope_counts={scope:len(group) for scope,group in stacks.items()},
          method={"A2":"native-labeled RGB detections are proxy training anchors, pair gate uses boxes and q",
                  "R":"conditional winsorized second moments of mapped detection centers, native-to-16x clamp, train-side coverage is a detector residual check"},
          gt_pairs=gt_validation,gt_pair_scope=pair_scope,gt_strength_calibration=strength_results,detector_summary=grouped,
          detector_per_sequence=per_sequence,past_pair_audit=history_metrics,observation_noise=measured_noise))
    for scope in ("calibration","holdout"):
        print(scope,{m:{k:round(v,5) if type(v) is float else v for k,v in grouped[scope][m].items()}
                     for m in ALIGN},flush=True)
    print("R2_OFFLINE_COMPLETE",selected,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("project","r0","output"):
        parser.add_argument("--"+field,type=Path,required=True)
    run(parser.parse_args())


if __name__=="__main__":
    main()
