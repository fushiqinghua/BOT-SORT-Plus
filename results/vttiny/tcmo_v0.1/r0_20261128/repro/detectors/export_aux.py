"""Export independent visible or thermal observations from frozen YOLO11s weights."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time


WEIGHTS = {
    "V": ("formal_detection_s_mosaic_testval_v1/runs/rgb/weights/best.pt",
          "7229fd84d7888009afe35ca4cd5fb0d1873d06f7ee660da43040f32d125b2ff5", 3, "rgb", "00"),
    "T": ("formal_detection_ir_s_mosaic_testval_v1/runs/ir_yolo11s/weights/best.pt",
          "211617fa43b4f6aec964e9f8c2b334a0c1abd3084e945544400aa15782f4a39c", 1, "ir", "01"),
}
PAIR_FILES = {
    "train": "cceef5f603aa70d49f156a5801374b1d4f02076c37be2a91b39ab8a07d597cab",
    "val": "06f7b305b4dcf26fea4baafa1b86d4752b0e6314fbc27b3b7f2991decdd03c6d",
    "test": "8e0517b1fceef3db376bcbf913191c9f0f91193fd0a94e4facc297c69096084b",
}
SCOPES = ("fit", "calibration", "holdout", "test")
CLASSES = ("ship", "car", "cyclist", "pedestrian", "bus", "drone", "plane")
PREDICT = dict(imgsz=640, conf=0.05, iou=0.70, max_det=300, agnostic_nms=False, rect=True,
               half=False, augment=False, save=False, verbose=False)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0]).replace("\\", "/").lower()
        if ("/annotations/" in path or "/gt/" in path or "/labels/" in path or "/official_gt/" in path
                or path.endswith("/gt.txt")):
            raise PermissionError("Auxiliary detector export may only read image and inference metadata")


def read(path):
    return json.loads(path.read_bytes())


def atomic_write(path, data):
    temp = path.with_name(path.name + f".{os.getpid()}.pending")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def selected_scopes(lock, scope):
    selector = lock.get("splits", lock.get("split", lock))
    scopes = SCOPES if scope == "all" else (scope,)
    selected = {}
    for name in scopes:
        entries = selector.get(name, lock.get(name))
        require(entries is not None, f"Split manifest lacks {name}")
        if isinstance(entries, dict) and "sequences" in entries:
            entries = entries["sequences"]
        iterable = entries.items() if isinstance(entries, dict) else ((seq, None) for seq in entries)
        for seq, length in iterable:
            require(isinstance(seq, str) and re.fullmatch(r"DJI_[0-9]+_[0-9]+", seq) and seq not in selected,
                    f"Invalid or duplicate sequence in split: {seq}")
            if isinstance(length, dict):
                length = length.get("frames")
            require(length is None or type(length) is int and length > 0, f"Invalid frame count for {seq}")
            selected[seq] = name, length
    require(bool(selected), "No sequences selected")
    return selected


def paired_inputs(project, selected):
    rows = {seq: [] for seq in selected}
    for split, known in PAIR_FILES.items():
        path = project / "data/processed_v1" / (split + "_pairs.jsonl")
        require(sha(path) == known, f"Official frozen image-pair index differs: {path.name}")
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                pair = json.loads(line)
                seq = pair["sequence"]
                if seq not in selected:
                    continue
                official = "test" if selected[seq][0] == "test" else "train"
                require(pair["official_split"] == official, f"Training/test scope differs for {seq}")
                root = project / "data/raw/VT-Tiny-MOT" / (official + "2017") / seq
                rgb, ir = Path(pair["rgb"]), Path(pair["ir"])
                require(rgb == root / "00" / pair["source_filename"] and ir == root / "01" / rgb.name
                        and rgb.is_file() and ir.is_file(), f"Invalid RGB/IR pair for {seq}/{pair['frame']}")
                rows[seq].append(pair)
    for seq, values in rows.items():
        values.sort(key=lambda row: row["frame"])
        require(bool(values) and [row["frame"] for row in values] == list(range(1, len(values) + 1))
                and selected[seq][1] in (None, len(values)), f"Official frame count/order differs for {seq}")
    return rows


def input_fingerprint(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(bytes.fromhex(sha(path)))
    return digest.hexdigest()


def export_sequence(model, args, seq, pairs, sequence_scope, out, contract, device, channels, field, plane):
    import cv2
    import numpy as np
    import torch

    payload = out / (seq + ".jsonl.gz")
    record = out / (seq + ".manifest.json")
    locators = [Path(row[field]) for row in pairs]
    identity = {"sequence": seq, "scope": sequence_scope, "frames": len(pairs), "contract": contract,
                "image_stream_sha256": input_fingerprint(locators)}
    if payload.exists() or record.exists():
        require(payload.is_file() and record.is_file(), f"Incomplete export pair for {seq}")
        prior = read(record)
        require(prior.get("status") == "COMPLETE" and prior.get("identity") == identity
                and prior.get("data_sha256") == sha(payload), f"Existing export does not verify for {seq}")
        return prior
    detections = 0
    temp = payload.with_name(payload.name + f".{os.getpid()}.pending")
    flags = cv2.IMREAD_GRAYSCALE if channels == 1 else cv2.IMREAD_COLOR
    start = time.perf_counter()
    with temp.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
        for start_index in range(0, len(pairs), args.batch):
            rows = pairs[start_index:start_index + args.batch]
            paths = locators[start_index:start_index + args.batch]
            images = [cv2.imread(str(path), flags) for path in paths]
            expected = (512, 640) if channels == 1 else (512, 640, 3)
            require(all(im is not None and im.shape == expected and im.dtype == np.uint8 for im in images),
                    f"Unexpected native {args.modality} image shape for {seq}/{rows[0]['frame']}")
            with torch.inference_mode():
                results = model.predict(source=images, device=device, batch=args.batch, **PREDICT)
            require(len(results) == len(rows) and int(model.predictor.model.ch) == channels,
                    "Prediction changed batch length or native input channels")
            for pair, path, image, result in zip(rows, paths, images, results, strict=True):
                native_shape = (512, 640, 1) if channels == 1 else expected
                require(tuple(result.orig_shape) == (512, 640) and tuple(result.orig_img.shape) in (expected, native_shape)
                        and np.array_equal(result.orig_img.reshape(expected), image) and path.parent.name == plane,
                        f"Prediction changed image order, native pixels or coordinates in {seq}/{pair['frame']}")
                boxes = result.boxes
                require(boxes is not None and boxes.data.ndim == 2, "Expected detection Results/Boxes")
                coords = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
                scores = boxes.conf.detach().cpu().numpy().astype(np.float32)
                classes = boxes.cls.detach().cpu().numpy()
                require(coords.shape == (len(scores), 4) and len(classes) == len(scores)
                        and np.isfinite(coords).all() and np.isfinite(scores).all()
                        and np.all(coords[:, 2:] > coords[:, :2]) and np.all(coords >= 0)
                        and np.all(coords <= [640, 512, 640, 512]) and np.isin(classes, np.arange(len(CLASSES))).all()
                        and np.all((scores >= np.float32(PREDICT["conf"])) & (scores <= 1)),
                        f"Invalid native-pixel prediction rows for {seq}/{pair['frame']}")
                entries = [dict(row_id=i, xyxy=[float(v) for v in box], score=float(score), class_id=int(cls))
                           for i, (box, score, cls) in enumerate(zip(coords, scores, classes, strict=True))]
                result_row = dict(frame=pair["frame"], sequence=seq, modality=args.modality,
                                  source_image_relpath=path.relative_to(args.project).as_posix(),
                                  decoded_sha256=hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest(),
                                  native_shape=list(expected[:2]), native_channels=channels, detections=entries)
                stream.write((json.dumps(result_row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode())
                detections += len(entries)
    require(input_fingerprint(locators) == identity["image_stream_sha256"], f"Input image bytes changed for {seq}")
    data = {"status": "COMPLETE", "identity": identity, "detections": detections,
            "data_sha256": sha(temp), "wall_seconds": time.perf_counter() - start}
    temp.replace(payload)
    atomic_write(record, data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--modality", choices=tuple(WEIGHTS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--scope", choices=(*SCOPES, "all"), default="all")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--weight", type=Path, help="Read-only copy of the exact pinned checkpoint")
    args = parser.parse_args()
    require(args.batch > 0, "Batch size must be positive")
    args.project = args.project.resolve()
    sys.addaudithook(audit)
    relative_weight, expected_sha, channels, image_field, plane = WEIGHTS[args.modality]
    weight = (args.weight or args.project / relative_weight).resolve()
    require(sha(weight) == expected_sha, "Checkpoint bytes differ from the pinned snapshot")
    selected = selected_scopes(read(args.split_file), args.scope)
    inputs = paired_inputs(args.project, selected)
    out = args.output.resolve() / args.modality
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(out / ".runtime"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    framework = args.project / "formal_detection_v1/framework"
    sys.path.insert(0, str(framework))
    import cv2
    import numpy as np
    import torch
    import ultralytics

    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expose one CUDA GPU to the exporter")
    require(Path(ultralytics.__file__).resolve().is_relative_to(framework.resolve()), "Unpinned Ultralytics import")
    device = torch.device("cuda:0")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = ultralytics.YOLO(str(weight), task="detect")
    native = model.model
    require(native.yaml.get("scale") == "s" and native.model[0].conv.in_channels == channels
            and tuple(model.names[i] for i in range(len(CLASSES))) == CLASSES and len(model.names) == len(CLASSES),
            "Loaded checkpoint is not the pinned seven-class native-channel YOLO11s")
    require(sha(weight) == expected_sha, "Checkpoint changed while loading")
    contract = dict(schema="tcmo_aux_det_v1", modality=args.modality, checkpoint_sha256=expected_sha,
                    checkpoint_source=relative_weight, input_channels=channels, image_base="project",
                    box_reference="native sensor pixel xyxy after inverse letterbox", score_floor=.05,
                    class_names=list(CLASSES), batch=args.batch, prediction=PREDICT, exporter_sha256=sha(Path(__file__)),
                    runtime=dict(torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__,
                                 opencv=cv2.__version__, ultralytics=ultralytics.__version__, fp32_no_tf32=True),
                    source_sha256={name: sha(framework / name) for name in
                                   ("ultralytics/engine/predictor.py", "ultralytics/data/loaders.py",
                                    "ultralytics/models/yolo/detect/predict.py")})
    results = {}
    for seq, rows in inputs.items():
        rec = export_sequence(model, args, seq, rows, selected[seq][0], out, contract, device, channels, image_field, plane)
        results[seq] = dict(frames=len(rows), detections=rec["detections"], scope=selected[seq][0],
                            data_sha256=rec["data_sha256"], manifest_sha256=sha(out / (seq + ".manifest.json")))
        print(f"{args.modality} {seq}: {len(rows)} frames, {rec['detections']} detections", flush=True)
    require(sha(weight) == expected_sha, "Source checkpoint changed during export; use a verified snapshot")
    atomic_write(out / "manifest.json", dict(status="COMPLETE", scope=args.scope, split_sha256=sha(args.split_file),
                                              pair_index_sha256=PAIR_FILES, contract=contract, sequences=results,
                                              frames=sum(r["frames"] for r in results.values())))


if __name__ == "__main__":
    main()
