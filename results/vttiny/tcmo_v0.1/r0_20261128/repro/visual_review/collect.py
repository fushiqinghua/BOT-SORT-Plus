"""Collect image crops and verified case evidence for the 18 frozen R0 cases."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile


ORDER = (
    "IR_mapping_loss", "IR_only", "IR_native_but_no_feasible_posterior",
    "all_FN_IR_only", "all_FN_RGB_only", "RGB_only",
    "all_FN_both", "both", "unknown_identity",
)
RUN = "vttiny_tcmo_v01/cb4ca8b92c73558e017f96ec1db8114b2c0eacab/r0/rgb7229_ir2116"
R42 = "vttiny_wem_r42_v1/eded63f9079734560966d3df59ba5c938c3e9ac4/run/full"
CLEAR = "vttiny_thesis_r5c_v1/6451312bf8c96d66291cf3a850d9f1770998331c/63f966f950e56f30/run"
INDEX_SHA = "fa716a3078e43590e34111378fa663d62b74b5ebb72abf7dae38ffd5b49b269f"
SUMMARY_SHA = "aef611af94bc0ab302333dd5c4064256854c3b3cca57bfcd9c4e8171c4c0c4cc"
GT_AUDIT_SHA = "625b0f6819c6db1c169a90b68a664cf4da37653754200d92fb4fde4d834db40b"
M0_PROTOCOL_SHA = "60e2161caf3ac28fd66f31c558e2d4db7554e529ed37b7006f1c6cb29ba1ccdb"
MOT_METRIC = "Final"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Frozen checksum mismatch: {path.name}")
    return path


def read(path, checksum=None):
    if checksum:
        checked(path, checksum)
    return json.loads(path.read_bytes())


def take_lines(path, frames):
    opener = gzip.open if path.suffix == ".gz" else open
    selected = {}
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if number in frames:
                row = json.loads(line)
                if row["frame"] != number:
                    raise ValueError(f"Incorrect frame index: {path.name}/{number}")
                selected[number] = row
    if selected.keys() != frames:
        raise ValueError(f"Missing frame rows: {path.name}")
    return selected


def xyxy(xywh):
    x, y, w, h = xywh
    return [x, y, x + w, y + h]


def area(box):
    return max(0., box[2] - box[0]) * max(0., box[3] - box[1])


def iou(a, b):
    if a is None or b is None:
        return None
    shared = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    union = area(a) + area(b) - shared
    return shared / union if union > 0 else 0.


def center(box):
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]


def size(box):
    return [box[2] - box[0], box[3] - box[1]]


def minus(a, b):
    return [a[0] - b[0], a[1] - b[1]]


def translate(box, delta):
    return [box[0] + delta[0], box[1] + delta[1], box[2] + delta[0], box[3] + delta[1]]


def dist(a, b):
    x, y = minus(a, b)
    return (x*x + y*y) ** .5


def close_box(a, b):
    return a is not None and b is not None and all(abs(x-y) < 1e-6 for x, y in zip(a, b, strict=True))


def parse_gt(path, frames):
    result = {frame: {} for frame in frames}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            items = line.strip().split(",")
            if len(items) < 8:
                continue
            frame, gid = (int(float(x)) for x in items[:2])
            if frame not in result or float(items[6]) != 1 or float(items[7]) != 1:
                continue
            value = xyxy([float(x) for x in items[2:6]])
            if area(value) <= 0 or gid in result[frame]:
                raise ValueError(f"Invalid GT coordinates or duplicate key: {path}")
            result[frame][gid] = value
    return result


def native_trace(shot, frame, gt, clear):
    official = {int(g): xyxy(b) for g, b in clear["gt_boxes"].items()}
    if gt.keys() != official.keys() or any(not close_box(gt[g], official[g]) for g in gt):
        raise ValueError(f"Official GT and CLEAR disagree on frame {frame}")
    source = {row["track_id"]: row["stage"] for row in shot["ordinary_accepted"]}
    source.update({row["track_id"]: "W0" for row in shot["w_commits"]})
    rows = []
    for row in shot["final_output"]:
        tid = row["track_id"]
        entry = clear["outputs"].get(str(tid))
        if entry is None or not close_box(row["xyxy"], xyxy(entry["box_xywh"])):
            raise ValueError(f"M0 output and CLEAR disagree on frame {frame}/{tid}")
        rows.append(dict(track_id=tid, xyxy=row["xyxy"], score=row["score"],
                         det_index=row["primary_det_index"], stage=source.get(tid), gt=entry["matched_gt"],
                         status=entry["status"], nearest_gt=entry["nearest_gt"], nearest_gt_iou=entry["max_iou"]))
    if len(rows) != len(clear["outputs"]):
        raise ValueError(f"M0 output count differs on frame {frame}")
    return rows


def support(track, earlier):
    result = []
    for item in track["raw_history"]:
        frame = item["frame"]
        assignment = earlier[frame - 1]["outputs"].get(str(track["track_id"]), {})
        gid = assignment.get("matched_gt")
        raw_target_iou = iou(item["raw_xyxy"], xyxy(earlier[frame - 1]["gt_boxes"][str(gid)])) if gid is not None else None
        row = dict(frame=frame, gt=gid, raw_iou=raw_target_iou, det_index=item["det_index"], raw_box=item["raw_xyxy"])
        result.append(row)
    hits = Counter(x["gt"] for x in result if x["gt"] is not None and x["raw_iou"] >= .5)
    gid = next(iter(hits)) if len(hits) == 1 and next(iter(hits.values())) >= 2 else None
    return gid, result


def aux_row(cache, source, lock):
    import numpy as np

    if source is None:
        return None
    n = source["row_id"]
    row = cache["detections"][n]
    if (row["row_id"] != n or not close_box(row["xyxy"], source["native"])
            or not close_box(row["xyxy"], source["mapped"]) or abs(row["score"]-source["score"]) > 1e-8):
        raise ValueError("Review candidate differs from the corresponding frozen cache row")
    mode = cache["modality"]
    q = float(np.interp(row["score"], lock[mode]["score_thresholds"], lock[mode]["q_thresholds"]))
    if "q" in source and abs(q-source["q"]) > 1e-9:
        raise ValueError("Review candidate calibration differs from R0")
    return dict(modality=mode, row_id=n, score=row["score"], q=q, class_id=row["class_id"],
                native=row["xyxy"], mapped=source["mapped"], center=center(row["xyxy"]))


def find_near(cache, gt):
    if gt is None or not cache["detections"]:
        return None
    row = max(cache["detections"], key=lambda x: (iou(x["xyxy"], gt), -dist(center(x["xyxy"]), center(gt)), x["score"]))
    gap = dist(center(gt), center(row["xyxy"]))
    if iou(row["xyxy"], gt) <= 0 and gap > max(5., min(size(gt)) * 1.15):
        return None
    return dict(row, native=row["xyxy"], mapped=row["xyxy"])


def best_hits(box, annotations):
    if box is None:
        return []
    matches = [{"gt": gid, "iou": iou(box, target), "box": target} for gid, target in annotations.items()]
    return sorted((x for x in matches if x["iou"] > 0), key=lambda x: (-x["iou"], x["gt"]))[:3]


def dimensions(candidate, rgb_gt, ir_gt, rgb_all, ir_all, gid):
    result = dict(ir_hits=best_hits(candidate["native"], ir_all), rgb_hits=best_hits(candidate["mapped"], rgb_all),
                  native_target_iou=iou(candidate["native"], ir_gt), mapped_target_iou=iou(candidate["mapped"], rgb_gt))
    if rgb_gt is None:
        return result
    mapped = candidate["mapped"]
    recentered = translate(mapped, minus(center(rgb_gt), center(mapped)))
    ww, hh = (x/2 for x in size(rgb_gt))
    mx, my = center(mapped)
    equal_shape = [mx-ww, my-hh, mx+ww, my+hh]
    result.update(mapped_center_error=minus(center(mapped), center(rgb_gt)), mapped_size=size(mapped),
                  rgb_gt_size=size(rgb_gt), centered_iou=iou(recentered, rgb_gt), equal_shape_iou=iou(equal_shape, rgb_gt))
    if ir_gt is not None:
        offset = minus(center(rgb_gt), center(ir_gt))
        moved = translate(mapped, offset)
        nearby = sorted(((dist(center(b), center(rgb_gt)), k, b) for k, b in rgb_all.items() if k != gid and k in ir_all))[:5]
        local_pairs = [dict(gt=k, distance=d, shift=minus(center(b), center(ir_all[k]))) for d, k, b in nearby if d <= 120]
        result.update(gt_shift_rgb_minus_ir=offset, native_center_error=minus(center(mapped), center(ir_gt)), ir_gt_size=size(ir_gt),
                      sensor_shift_iou=iou(moved, rgb_gt), sensor_shift_box=moved, nearby_shared_gt_offsets=local_pairs)
    return result


def crop_for(boxes):
    import math

    boxes = [x for x in boxes if x is not None]
    x1, y1 = (min(row[j] for row in boxes) for j in (0, 1))
    x2, y2 = (max(row[j] for row in boxes) for j in (2, 3))
    span = max(1., math.ceil((x2 - x1 + 28) / 4), math.ceil((y2 - y1 + 24) / 3), 20.)
    w, h = min(int(span * 4), 640), min(int(span * 3), 512)
    left = min(max(0, round((x1+x2-w)/2)), 640-w)
    top = min(max(0, round((y1+y2-h)/2)), 512-h)
    return [left, top, left+w, top+h]


def visible(box, view):
    return bool(box and box[0] < view[2] and box[1] < view[3] and box[2] > view[0] and box[3] > view[1])


def locally_visible(items, field, focus, view, limit):
    items = [row for row in items if visible(row[field], view)]
    return sorted(items, key=lambda row: dist(center(row[field]), focus))[:limit]


def pack_pixels(project, cache, crop, path, archive, locator=False):
    import cv2
    import numpy as np

    relative = PurePosixPath(cache["source_image_relpath"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid archived image path")
    file = project / relative
    flag = cv2.IMREAD_GRAYSCALE if cache["modality"] == "T" else cv2.IMREAD_COLOR
    source = cv2.imread(str(file), flag)
    expected_shape = (512, 640) if flag == cv2.IMREAD_GRAYSCALE else (512, 640, 3)
    if source is None or source.shape != expected_shape or source.dtype != np.uint8:
        raise ValueError(f"Unexpected native image content: {file.name}")
    actual = hashlib.sha256(source.tobytes()).hexdigest()
    if actual != cache["decoded_sha256"]:
        raise ValueError(f"Image differs from frozen inference input: {file.name}")
    x, y, right, bottom = crop
    out = source[y:bottom, x:right]
    success, png = cv2.imencode(".png", out)
    if not success:
        raise OSError(f"Failed to encode verified crop: {file.name}")
    archive.writestr(path, png.tobytes())
    item = dict(name=path, source_filename=relative.name, decoded_sha256=actual)
    if locator:
        success, png = cv2.imencode(".png", cv2.resize(source, (160, 128), interpolation=cv2.INTER_AREA))
        if not success:
            raise OSError("Could not encode the whole-frame reference")
        digest_name = path.removesuffix(".png") + "_overview.png"
        archive.writestr(digest_name, png.tobytes())
        item["overview"] = digest_name
    return item


def case_evidence(item, risk, clear, gt, frames, aux, anchor_rows, outputs, lock):
    frame, gid, tid = item["frame"], item.get("gt_id"), item.get("track_id")
    modality_gt = {mode: gt[mode][frame] for mode in "VT"}
    target = {m: modality_gt[m].get(gid) for m in "VT"}
    for mode, field in (("V", "gt_rgb"), ("T", "gt_ir")):
        if item.get(field) is not None and not close_box(item[field], target[mode]):
            raise ValueError("The requested case does not match its official GT")
    if gid is not None and (target["V"] is None or str(gid) in clear[frame-1]["coverage"]):
        raise ValueError("The RGB target is not a current M0 miss")
    known = anchor_rows
    if tid is not None and len(known) != 1:
        raise ValueError("The indexed conditioned track has no unique frozen record")
    if len(known) == 1:
        track, history_id, history = known[0]
        if tid is not None and history_id != gid:
            raise ValueError("R0 history identity differed from its frozen sample")
        prior = dict(track_id=track["track_id"], box=track["selected"]["xyxy"] if track["selected"] else None,
                     history=history, history_gt=history_id, eligible=track["eligible"],
                     anchor=track["anchor"], reasons=track["reasons"],
                     backup_guard=bool(risk[frame]["gmc"].get("backup_guard_active", False)))
    else:
        prior = None
    primary = item.get("selected")
    for mode in "VT":
        if aux[mode][frame]["source_image_relpath"] != item["rgb_image" if mode == "V" else "ir_image"]:
            raise ValueError("Indexed review image differs from the frozen candidate image")
    conditioned = item.get("conditioned")
    if conditioned is not None and (conditioned["selected"] != primary or len(conditioned["edges"]) != item["gated_candidate_count"]):
        raise ValueError("Frozen gated edge ledger disagrees with the priority index")
    edges = conditioned["edges"] if conditioned is not None else []
    candidates = {}
    for mode in "VT":
        index = item.get(mode)
        if primary is not None and primary["aux"]["modality"] == mode:
            edge, reason, chosen = primary, "assigned", primary["aux"]
        elif any(row["aux"]["modality"] == mode for row in edges):
            options = [row for row in edges if row["aux"]["modality"] == mode]
            edge = min(options, key=lambda row: (row["identity_label"] != "same", row["gt_posterior_iou"] < .5, row["cost"]))
            reason, chosen = "eligible_edge", edge["aux"]
        elif index is not None:
            edge, reason, chosen = None, "indexed_box", index
        else:
            edge, reason, chosen = None, "native_context", find_near(aux[mode][frame], target[mode])
        base = aux_row(aux[mode][frame], chosen, lock)
        if base is None:
            candidates[mode] = None
        else:
            base.update(role=reason, edge=edge)
            if mode == "T":
                base["metrics"] = dimensions(base, target["V"], target["T"], modality_gt["V"], modality_gt["T"], gid)
            else:
                base["rgb_target_iou"] = iou(base["native"], target["V"])
                base["rgb_hits"] = best_hits(base["native"], modality_gt["V"])
            candidates[mode] = base
    if item["category"] == "IR_only":
        t = candidates["T"]
        if t["role"] != "assigned" or t["edge"]["identity_label"] != "same" or t["edge"]["gt_posterior_iou"] < .5:
            raise ValueError("IR-only priority case does not document its gated IR opportunity")
    if item["category"] == "IR_mapping_loss":
        g = candidates["T"]["metrics"]
        if g["native_target_iou"] < .5 or g["mapped_target_iou"] >= .5:
            raise ValueError("Frozen mapping-loss review did not cross IoU .50")
    competitor = next((e for e in edges if e.get("identity_label") == "other"), None)
    if competitor is not None:
        m = competitor["aux"]["modality"]
        base = aux_row(aux[m][frame], competitor["aux"], lock)
        competitor = dict(base, hits=best_hits(base["native"], modality_gt[m]), gate=competitor)
    point = target["V"] or (prior or {}).get("box") or candidates["T"]["mapped"]
    palette_boxes = [target["V"], target["T"], (prior or {}).get("box")]
    if competitor is not None:
        palette_boxes.append(competitor["mapped"])
    for candidate in candidates.values():
        if candidate is not None:
            palette_boxes += [candidate["native"], candidate["mapped"]]
            if candidate["edge"] is not None:
                palette_boxes.append(candidate["edge"]["posterior"])
    for f in frames:
        for mode in "VT":
            b = gt[mode][f].get(gid)
            if b and dist(center(b), center(point)) <= 110:
                palette_boxes.append(b)
    view = crop_for(palette_boxes)
    history = []
    for f in frames:
        anchor_tid = prior["track_id"] if prior is not None else None
        predicted = [v for v in outputs[f] if v["track_id"] == anchor_tid or (gid is not None and v["gt"] == gid)]
        others = [v for v in outputs[f] if v not in predicted]
        near = locally_visible(others, "xyxy", center(point), view, 4)
        gt_near = {}
        for mode in "VT":
            references = [dict(id=key, xyxy=value) for key, value in gt[mode][f].items() if key != gid]
            if mode == "T" and candidates["T"]:
                near_point = center(gt[mode][f].get(gid) or candidates["T"]["native"])
            else:
                near_point = center(point)
            gt_near[mode] = locally_visible(references, "xyxy", near_point, view, 5)
        # Strongest overlapping neighbor is always available separately, even in a dense crop.
        offsets = {m: gt[m][f].get(gid) for m in "VT"}
        ref_id = clear[f-1]["coverage"].get(str(gid)) if gid is not None else None
        history.append(dict(frame=f, rgb_gt=offsets["V"], ir_gt=offsets["T"], near_gt=gt_near, target_output_id=ref_id,
                            focus_outputs=predicted, near_outputs=near,
                            gt_shift=minus(center(offsets["V"]), center(offsets["T"])) if all(offsets.values()) else None))
    return dict(card=item["card"], category=item["category"], sequence=item["sequence"], frame=frame, gt_id=gid,
                original_track_id=tid, prior=prior, observations=candidates, competitor=competitor,
                view=view, frames=history, gated_candidate_count=item.get("gated_candidate_count"))


def collect(project, audit, run=None):
    import cv2
    cv2.setNumThreads(1)
    if hashlib.sha256(audit).hexdigest() != GT_AUDIT_SHA:
        raise ValueError("Test annotation audit bytes differ")
    audit = {x["sequence"]: x for x in json.loads(audit)["by_sequence"]}
    integrations = project / "integrations"
    run = integrations / RUN if run is None else run
    r42 = integrations / R42
    clear_root = integrations / CLEAR
    index = read(run/"opportunity_v2/priority_case_index.json", INDEX_SHA)
    checked(run/"opportunity_v2/case_index.json", index["full_index_sha256"])
    summary = read(run/"opportunity_v2/summary.json", SUMMARY_SHA)
    m0 = read(r42/"BG_W0/protocols/evidence_both.json", M0_PROTOCOL_SHA)
    parity = read(run/"m0_full/sampler_parity.json", summary["sampler_parity_sha256"])
    clear_receipt = read(clear_root/"clear_complete.json")
    lock = read(run/"calibration/calibration_lock.json", summary["calibration_sha256"])["modalities"]
    mapping = read(run/"assets/mapping.json", summary["mapping_sha256"])
    if (index["chosen"] != 18 or set(index["cases"]) != set(ORDER) or parity["total_frames"] != 12590
            or mapping["matrix"] != [[1,0,0],[0,1,0],[0,0,1]] or mapping["status"] != "COARSE_R0_ONLY"):
        raise ValueError("Review requires the exact verified M0 and R0 priority set")
    witnesses = {m: read(run/"aux_cache"/m/"manifest.json", summary["aux_manifest_hashes"][m]) for m in "VT"}
    cases = defaultdict(list)
    keys = set()
    for n, (category, item) in enumerate(((key, row) for key in ORDER for row in index["cases"][key]), 1):
        key = item["sequence"], item["frame"], item.get("gt_id"), item.get("track_id")
        if key in keys:
            raise ValueError("Duplicate priority case")
        keys.add(key)
        cases[item["sequence"]].append(dict(item, category=category, card=f"C{n:02d}"))
    result = []
    with io.BytesIO() as stream:
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
            for seq, work in cases.items():
                end = parity["sequences"][seq]
                requested = {n for x in work for n in range(max(1, x["frame"]-1), min(end, x["frame"]+1)+1)}
                target_gt = {}
                for mode, plane, path_key in (("V","00","rgb"),("T","01","ir")):
                    path = project/"data/official_gt/GT"/f"GT_{plane}"/"test"/seq/"gt/gt.txt"
                    target_gt[mode] = parse_gt(checked(path, audit[seq]["per_modality"][path_key]["gt_sha256"]), requested)
                shot = take_lines(checked(run/"m0_full/risk"/f"{seq}.jsonl.gz", parity["verified"][seq]["risk_sha256"]), requested)
                clear_info = read(clear_root/"clear"/f"{seq}.receipt.json", clear_receipt["clear_sha256"][seq]["receipt_sha256"])
                if clear_info["input_hashes"][MOT_METRIC]["mot"] != m0["output_prediction_hashes"][seq]:
                    raise ValueError(f"CLEAR uses a different M0 arm: {seq}")
                with gzip.open(checked(clear_root/"clear"/f"{seq}.json.gz", clear_info["ledger_sha256"]), "rt", encoding="utf-8") as f:
                    clear = json.load(f)[MOT_METRIC]["frames"]
                if len(clear) != end:
                    raise ValueError("M0 CLEAR frame count differs")
                output = {f: native_trace(shot[f], f, target_gt["V"][f], clear[f-1]) for f in requested}
                cache = {m: take_lines(checked(run/"aux_cache"/m/f"{seq}.jsonl.gz", witnesses[m]["sequences"][seq]["data_sha256"]), requested) for m in "VT"}
                matched = {(c["frame"], c.get("track_id")) for c in work if c.get("track_id") is not None and c.get("gt_id") is not None}
                traces = {}
                with gzip.open(run/"opportunity_v2/conditioned_labels"/f"{seq}.jsonl.gz", "rt", encoding="utf-8") as f:
                    for line in f:
                        row = json.loads(line)
                        k = row["frame"], row["track_id"]
                        if k in matched:
                            traces[k] = row
                if matched != traces.keys():
                    raise ValueError("A gated priority case is missing its conditioned ledger row")
                for case in work:
                    f = case["frame"]
                    frames = sorted(requested & {f-1,f,f+1})
                    selected = []
                    for track in shot[f]["risk"]:
                        if case.get("track_id") is not None and track["track_id"] != case["track_id"]:
                            continue
                        gid, history = support(track, clear)
                        if case.get("track_id") is not None or gid == case["gt_id"]:
                            selected.append((track, gid, history))
                    evidence = case_evidence(dict(case, conditioned=traces.get((f,case.get("track_id")))),
                                             shot, clear, target_gt, frames, cache, selected, output, lock)
                    for frame_row in evidence["frames"]:
                        now = frame_row["frame"]
                        names = [PurePosixPath(cache[m][now]["source_image_relpath"]).name for m in "VT"]
                        if names[0] != names[1] or any(cache[m][now]["sequence"] != seq or cache[m][now]["native_shape"] != [512,640] for m in "VT"):
                            raise ValueError(f"Paired frames disagree: {seq}/{now}")
                        frame_row["images"] = {m: pack_pixels(project, cache[m][now], evidence["view"],
                            f"crops/{case['card']}_f{now:04d}_{m}.png", archive, locator=now==f) for m in "VT"}
                    result.append(evidence)
            packet = dict(schema="tcmo_r0_review_v1", case_index_sha256=INDEX_SHA, r0_summary_sha256=SUMMARY_SHA,
                          mapping_sha256=summary["mapping_sha256"], mode="frozen_R0_evidence",
                          cases=sorted(result, key=lambda x: x["card"]))
            archive.writestr("evidence.json", json.dumps(packet, ensure_ascii=False, allow_nan=False, indent=2).encode())
        return stream.getvalue()



def main():
    parser = argparse.ArgumentParser(description="Collect R0 card inputs from the private experiment host.")
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--run", type=Path, help="Existing locked R0 run, defaults to the historical run under the project")
    parser.add_argument("--gt-audit", type=Path, required=True, help="Frozen official test identity audit JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = collect(args.project, args.gt_audit.read_bytes(), args.run)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if archive.testzip() is not None:
            raise ValueError("Incomplete evidence archive")
        args.output.mkdir(parents=True, exist_ok=False)
        for name in archive.namelist():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or ":" in name or "\\" in name:
                raise ValueError("Invalid generated artifact path")
            path = args.output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
