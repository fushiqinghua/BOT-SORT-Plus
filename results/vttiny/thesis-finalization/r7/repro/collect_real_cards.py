"""Collect verified RGB/IR pairs, CLEAR assignments and output provenance for F9."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time


COMMIT = "6451312bf8c96d66291cf3a850d9f1770998331c"
R6 = "7d4a71a4a20ebf8c"
R6_PROTOCOL = "d2d7a4cef3fd200f1c45b7ae48d1a086b2ff8be0032f04a706cc0f362ea5971f"
R6_METRICS = "41b09dea72279d02ce70a70a636c62274d45fd1930bc4bbbc251429f409b027f"
NATIVE = "native"
BASE, LOW, FINAL = "BG_R_low10", "BG_R_low05", "Final"
EMIT, RELAXED = "BG_W0_emit_only", "BG_W0_relaxed_anchor"
PRIMARY = (NATIVE, BASE, LOW, FINAL)
METHODS = {NATIVE: "Native BoT-SORT", BASE: "BG_R 0.10", LOW: "BG_R 0.05", FINAL: "W0 (0.10)",
           EMIT: "W0 emit-only", RELAXED: "Relaxed anchor"}
CASES = (
    dict(id="0327_recovery", sequence="DJI_0327_3", title="Original-ID recovery", first=227, last=237,
         gt=16, track=55, rgb_crop=[147, 440, 243, 512], auxiliary=(),
         description="GT16 remains ID55 in W0. The weak update at frame 228 is unmatched, then native low-score associations cover frames 230–236."),
    dict(id="0339_low_chain", sequence="DJI_0339_2", title="False-positive continuation after lowering the threshold",
         first=47, last=54, gt=None, track=2, rgb_crop=[176, 165, 272, 237], auxiliary=(),
         description="W0 and BG_R 0.05 admit the same weak row at frame 48. BG_R 0.05 keeps an unmatched ID2 output through frame 53."),
    dict(id="0339_anchor", sequence="DJI_0339_2", title="Anchor gating and a later B recovery",
         first=94, last=100, gt=None, track=2, rgb_crop=[176, 165, 272, 237], auxiliary=(RELAXED,),
         description="W0 leaves a break at 97–98. The auxiliary relaxed-anchor run accepts another weak row at 97; B recovery returns in W0 at 99."),
    dict(id="0181_feedback", sequence="DJI_0181_3", title="State feedback retains an unmatched output",
         first=57, last=61, gt=22, track=21, rgb_crop=[376, 288, 472, 360], auxiliary=(EMIT,),
         description="W0 and emit-only admit the same weak measurement at 58. At 60 W0 retains an unmatched output while emit-only has no ID21 output. BG_R 0.05 also emits this row."),
)
NOTES = {
    "0327_recovery": {227:"Prior low-score association", 228:"W0 weak update, CLEAR FP", 229:"W0 native low, CLEAR FP",
                      230:"Start of seven same-ID hits", 233:"BG_R 0.05 recovers via B", 236:"Seventh same-ID hit", 237:"High-score detection returns"},
    "0339_low_chain": {48:"Same weak detector row in W0 and 0.05", 49:"0.05 continues, W0 has no focus output",
                       53:"Continuation on a score above 0.10", 54:"B recovery occurs in BG_R 0.10 and W0"},
    "0339_anchor": {95:"Weak / low associations emit false positives", 97:"Relaxed anchor admits a second weak row",
                    98:"Relaxed anchor and 0.05 continue", 99:"Same detector row, distinct association stages"},
    "0181_feedback": {57:"W0 and emit-only use the same native association", 58:"Same weak detection, distinct state writes",
                      59:"W0 diverges from emit-only on ID21", 60:"W0 and 0.05 emit an FP while emit-only has no ID21",
                      61:"All main BG arms meet the same GT again"},
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path, expected=None):
    if expected and sha(path) != expected:
        raise ValueError(f"Frozen input changed: {path}")
    return json.loads(path.read_bytes())


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def ignored_gt(path):
    rows = defaultdict(list)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        frame, gid, x, y, w, h, valid, *_ = line.split(",")
        if float(valid) == 0:
            rows[int(float(frame))].append(dict(id=int(float(gid)), xyxy=xyxy(list(map(float,(x,y,w,h))))))
    return rows


def indexed_events(paths):
    associations = {}
    for kind in ("native", "weak"):
        if kind not in paths:
            continue
        for row in lines(paths[kind]):
            if row["event"] in ("match", "native_birth", "recovered", "committed"):
                key = row["frame"], row["track_id"]
                if key in associations and associations[key]["det_index"] != row["det_index"]:
                    raise ValueError(f"Conflicting detection row for {paths[kind]} {key}")
                associations[key] = row
    published, guards = {}, defaultdict(list)
    if "decisions" in paths:
        for row in lines(paths["decisions"]):
            frame = row["frame"]
            if row["event"] == "output_index":
                published[frame] = {item["track_id"]: item["det_index"] for item in row["rows"]}
            elif any(token in row["event"] for token in ("reject", "guard", "margin")):
                guards[frame].append(row)
    return associations, published, guards


def build_rows(seq, frame, result, events, cache_rows, detections):
    mapping, published, _ = events
    output = result["frames"][frame - 1]["outputs"]
    if published and set(published[frame]) != set(output):
        raise ValueError(f"Output-index receipt differs: {seq}/{frame}")
    rows = []
    for tid, row in output.items():
        event = mapping.get((frame, tid))
        index = published[frame][tid] if published else event["det_index"] if event else None
        if event and index != event["det_index"]:
            raise ValueError(f"Output and accepted row disagree: {seq}/{frame}/{tid}")
        score, original = None, None
        if index is not None and index >= 0:
            original = cache_rows[index][:4]
            score = float(detections[index, 4])
        kind = event["event"] if event else None
        label = {"native_birth":"birth", "recovered":"B recovery", "committed":"weak W0"}.get(kind)
        if kind == "match":
            label = {"high":"native high", "low":"native low", "unconfirmed":"unconfirmed"}.get(event["stage"], event["stage"])
        if kind == "committed" and event.get("state_committed") is False:
            label = "weak emit-only"
        if kind == "committed" and score != event["raw_score"]:
            raise ValueError(f"Weak event score differs from frozen detection: {seq}/{frame}/{tid}")
        gid = row["matched_gt"]
        rows.append(dict(id=tid, xyxy=xyxy(row["box_xywh"]), score=score, det_index=index, det_xyxy=original,
                         matched_gt=gid, status=row["status"].lower(), stage=label or "stage unlogged",
                         max_iou=row["max_iou"], match_iou=row["gt_ious"].get(gid), nearest_gt=row["nearest_gt"],
                         trace={k:v for k,v in (event or {}).items() if k not in ("track_id", "frame", "sequence")}))
    return rows


def asset(seq, frame, pair, cache_frame, project, output):
    from PIL import Image

    rgb, ir = Path(pair["rgb"]), Path(pair["ir"])
    raw = project / "data/raw/VT-Tiny-MOT/test2017" / seq
    if (rgb != raw / "00" / pair["source_filename"] or ir != raw / "01" / rgb.name
            or rgb.name != Path(cache_frame["image"]).name or int(rgb.stem) != pair["source_frame"]):
        raise ValueError(f"Official paired image index differs: {seq}/{frame}")
    normalized = {}
    for label, path in (("rgb", rgb), ("ir", ir)):
        with Image.open(path) as opened:
            opened.load()
            if opened.size != (640, 512):
                raise ValueError(f"Unexpected native image size: {seq}/{frame}/{label}")
        relative = Path("images") / seq / f"{frame:04d}_{label}.jpg"
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            shutil.copyfile(path, target)
        normalized[label] = relative.as_posix()
        normalized[label + "_sha256"] = sha(target)
        if normalized[label + "_sha256"] != sha(path):
            raise ValueError(f"Image bytes changed in collection: {seq}/{frame}/{label}")
    return normalized


def main(args):
    import numpy as np

    root = args.integrations
    b = root / "vttiny_thesis_r5b_v1" / COMMIT / "edc7f3bdb5c33e33"
    sys.path.insert(0, str(b / "source"))
    sys.path.insert(1, str(b / "source/tools"))
    from r5c_archive import preflight, verify_files, check_cache, stream_paths, read as read_checked, assert_hash
    from experiments.vttiny_gmc.round3_joint.analysis import evaluate_sequence, load_trackeval

    lengths, inputs, old_scores, references, cache_paths = preflight(root, b / "source")
    experiment = root / "vttiny_thesis_r6_v1" / COMMIT / R6 / "run"
    protocol = read(experiment / "protocol.json", R6_PROTOCOL)
    official = read(experiment / "metrics/summary.json", R6_METRICS)
    scores = {(row["tracker"], row["sequence"]): row for row in official["results"]}
    scores.update({key: row for key, row in old_scores.items() if key[0] in (EMIT, RELAXED)})
    if lengths != protocol["lengths"]:
        raise ValueError("R6 and R5C sequence lengths differ")
    native = root / "vttiny_wem_native_w0/980511f38e2934b1/run/full/native_off"
    native_proof = read(native / "protocols/native_botsort.json", "fbe726f6c381118c6b2f5aa468f78dde70788492adba36abb17c8ed8e55c6287")
    trackeval, receipt = load_trackeval(Path(inputs["trackeval"]["root"]))
    gt = Path(inputs["ground_truth"]["root"])
    project = root.parent
    pairs_path = project / "data/processed_v1/test_pairs.jsonl"
    pair_rows = lines(pairs_path)
    pairs = {(row["sequence"], row["frame"]):row for row in pair_rows}
    if len(pairs) != 12590 or len(pair_rows) != len(pairs) or any(row["official_split"] != "test" for row in pair_rows):
        raise ValueError("Expected the complete paired official test index")
    detection_settings = read_checked(root / "vttiny_wem_r42_v1/eded63f9079734560966d3df59ba5c938c3e9ac4/run/full/prediction_bundle.json",
                                      "6a5656c607ac1956ae5943476e6771f7e270907a691ff2c7ce10b148c67b14f9")
    output = args.output.with_name(f"{args.output.name}.working.{time.time_ns()}")
    output.mkdir(parents=True)
    prepared, windows = {}, []
    for item in CASES:
        seq, focus = item["sequence"], item["track"]
        if seq not in prepared:
            length = lengths[seq]
            assert_hash(gt / seq / "gt/gt.txt", inputs["ground_truth"]["sha256"][seq])
            cache = check_cache(cache_paths[seq], inputs, seq, length)["frames"]
            by_arm = tuple(dict.fromkeys(a for c in CASES if c["sequence"] == seq for a in (*PRIMARY, *c["auxiliary"])))
            results, traces, hashes = {}, {}, {}
            for arm in by_arm:
                if arm == NATIVE:
                    view = experiment / "trackers"
                    pred = view / NATIVE / "data" / (seq + ".txt")
                    expected = native_proof["output_prediction_hashes"][seq]
                    if expected != protocol["predictions"][NATIVE][seq]:
                        raise ValueError("Native observer source differs from R6 MOT")
                    assert_hash(pred, expected)
                    path = native / "events/native_botsort" / (seq + ".jsonl")
                    hashes[arm] = dict(mot=sha(pred), native=sha(path))
                    traces[arm] = indexed_events({"native":path})
                else:
                    ref = references[arm]
                    view = ref["trackers"]
                    hashes[arm] = verify_files(ref, arm, seq, length)
                    traces[arm] = indexed_events(stream_paths(ref, seq))
                    if arm in PRIMARY and hashes[arm]["mot"] != protocol["predictions"][arm][seq]:
                        raise ValueError(f"Archived trajectory differs from R6: {arm}/{seq}")
                result = evaluate_sequence(trackeval, gt, view, arm, seq, length, output)
                if any(result["counts"][k] != scores[arm,seq][k] for k in ("FP", "FN", "IDSW")):
                    raise ValueError(f"CLEAR outcome differs from official R6/R4.2: {arm}/{seq}")
                results[arm] = result
            if EMIT in results:
                off, emit = references[BASE], references[EMIT]
                if any(off["verified"][seq][field] != emit["verified"][seq][field] for field in ("native_events", "states")):
                    raise ValueError("Emit-only alters the canonical tracker state or native events")
                for ref in (off, emit):
                    assert_hash(ref["root"] / "states/evidence_both" / (seq + ".sha256"), ref["verified"][seq]["states"])
            camera = detection_settings["settings"]["warp_sources"]["adaptive_gmc"]
            warps = Path(camera["run_dir"]) / "warps" / camera["method"] / (seq + ".jsonl.gz")
            assert_hash(warps, camera["sha256"][seq])
            prepared[seq] = (cache, results, traces, hashes, {row["frame"]:row for row in lines(warps)}, ignored_gt(gt / seq / "gt/gt.txt"))
        cache, results, traces, hashes, warps, ignored = prepared[seq]
        methods = (*PRIMARY, *item["auxiliary"])
        frames = []
        for frame in range(item["first"], item["last"]+1):
            pair = pairs[seq, frame]
            raw = cache[frame - 1]["detections"]
            detections = np.asarray(raw, dtype=np.float32).reshape(-1, 6)
            frame_results = {arm:results[arm]["frames"][frame - 1] for arm in methods}
            boxes = frame_results[BASE]["gt_boxes"]
            if any(row["gt_boxes"] != boxes for row in frame_results.values()):
                raise ValueError(f"GT geometry differs by method: {seq}/{frame}")
            outputs = {arm:build_rows(seq, frame, results[arm], traces[arm], raw, detections) for arm in methods}
            events = [{"method":arm,"kind":r["stage"],"id":r["id"],"det_index":r["det_index"],
                       "xyxy":r["det_xyxy"],"score":r["score"],"status":r["status"],
                       "note":"same frozen detection row"}
                      for arm, rows in outputs.items() for r in rows
                      if ((arm != NATIVE and r["id"] == focus) or (item["gt"] is not None and r["matched_gt"] == item["gt"]))]
            frames.append(dict(frame=frame, source_frame=pair["source_frame"], source_filename=pair["source_filename"],
                          **asset(seq,frame,pair,cache[frame-1],project,output),
                          gt=[dict(id=gid,xyxy=xyxy(box)) for gid,box in boxes.items()], outputs=outputs, events=events,
                          ignored_rgb_gt=ignored.get(frame,[]),
                          fn_gt_ids={arm:sorted(boxes.keys() - row["coverage"].keys()) for arm,row in frame_results.items()},
                          camera=warps[frame], guard_events={arm:traces[arm][2].get(frame,[]) for arm in methods},
                          note=NOTES[item["id"]].get(frame,"")))
        windows.append(dict(**{k:v for k,v in item.items() if k not in ("gt","track","first","last","auxiliary")},
                       focus_gt_ids=[] if item["gt"] is None else [item["gt"]],
                       focus_track_ids={arm:[focus] for arm in methods if arm!=NATIVE},
                       methods=[dict(key=a,label=METHODS[a]) for a in methods], frames=frames,
                       sequence_clear={arm:results[arm]["counts"] for arm in methods}, evidence_sha256={arm:hashes[arm] for arm in methods}))
        print(f"COLLECTED {item['id']}: {len(frames)} paired frames", flush=True)
    write(output / "cases.json", dict(schema="r7_f9_cases_v1", status="COMPLETE", source_commit=COMMIT,
          trackeval_commit=receipt["commit"], coordinate_reference="RGB native 640x512", rgb_crop_size=[96,72],
          infrared="Synchronized native full frame; no RGB tracking boxes; cross-sensor mapping unverified",
          pair_index_sha256=sha(pairs_path), source_metrics_sha256=R6_METRICS,
          scope="Official test development split, qualitative cases", cases=windows))
    write(output / "complete.json", dict(status="R7_CARD_INPUT_COMPLETE", cases=len(windows),
          paired_frames=sum(len(c["frames"]) for c in windows), manifest_sha256=sha(output / "cases.json")))
    output.rename(args.output)
    print("R7_CARD_INPUT_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
