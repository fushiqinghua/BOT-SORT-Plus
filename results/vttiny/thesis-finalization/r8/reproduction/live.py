"""Single-frame RGB-T inference and RGB feature extraction for R8."""

import hashlib
import json
from pathlib import Path
import sys
import time


DETECTOR_SHA = "59ecddb827adb8b6ed75d78b644cc09e8fcdc9c83870cd1f8a9446ad679dc3ec"
REID_SHA = "27f110f2fa8ae3c619941c126699486771a42d252b4e675d1c077bb91e0bd2d1"
CLIP_SHA = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
YOLOMM_SHA = "fae413df4f4c600e66118febcd6e44cec65fb93c1b038ef6756c923dcb6141c9"
DETECTOR = dict(imgsz=640, conf=.05, iou=.7, max_det=300, half=False, batch=1, agnostic_nms=False, rect=True)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Frozen inference asset differs: {path}")
    return path


def forbid_gt(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, Path)):
        from os import fsdecode
        path = fsdecode(args[0]).lower().replace("\\", "/")
        if path.endswith("/gt.txt") or "/annotations/" in path or "/official_gt/" in path:
            raise PermissionError("Tracking and timing do not receive ground truth")


class LiveInputs:
    def __init__(self, project, settings, sequences, limit):
        import cv2
        import numpy as np
        import torch

        self.torch, self.np = torch, np
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("Expose exactly one fixed GPU to the R8 process")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        cv2.setNumThreads(1)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        source = project / "formal_detection_v1/framework"
        sys.path.insert(0, str(source))
        from ultralytics import YOLOMM
        import ultralytics
        from botsort_plus.feature_export import load_rgb_encoder

        if not Path(ultralytics.__file__).resolve().is_relative_to(source.resolve()):
            raise ValueError("YOLOMM resolved outside the frozen detector framework")
        checked(source / "ultralytics/models/yolo/model.py", YOLOMM_SHA)
        weights = project / "outputs/yolo11m_rgb_rgbt_mot_test_v1/rgbt/weights"
        runtime = Path(settings["runtime_root"])
        checked(runtime / "reid_weights/ViT-B-16.pt", CLIP_SHA)
        sys.addaudithook(forbid_gt)
        self.detector = YOLOMM(str(checked(weights / "rgb_best.pt", DETECTOR_SHA)))
        if self.detector.model.yaml["scale"] != "m":
            raise ValueError("Frozen detector must be YOLO11-M")
        self.reid, reid_meta = load_rgb_encoder(checked(weights / "clip_veri.pt", REID_SHA), "cuda:0", runtime)
        self.pairs = {}
        pair_file = project / "data/processed_v1/test_pairs.jsonl"
        for text in pair_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(text)
            if row["sequence"] not in sequences or row["frame"] > limit:
                continue
            key = row["sequence"], row["frame"]
            rgb, ir = Path(row["rgb"]), Path(row["ir"])
            frame_root = project / "data/raw/VT-Tiny-MOT/test2017" / row["sequence"]
            if (row["official_split"] != "test" or key in self.pairs or not rgb.is_file() or not ir.is_file()
                    or rgb != frame_root / "00" / row["source_filename"] or ir != frame_root / "01" / rgb.name):
                raise ValueError(f"Invalid RGB/IR timing pair: {key}")
            self.pairs[key] = rgb, ir
        if set(self.pairs) != {(seq, frame) for seq in sequences for frame in range(1, limit + 1)}:
            raise ValueError("Live RGB/IR inputs differ from fixed timing clip selection")
        self.timings = {}
        self.meta = dict(detector_sha256=DETECTOR_SHA, reid_sha256=REID_SHA, clip_backbone_sha256=CLIP_SHA,
                         pair_index_sha256=sha(pair_file), detector_parameters=DETECTOR, reid=reid_meta,
                         torch=torch.__version__, cuda=torch.version.cuda, fp32_no_tf32=True,
                         detector_framework_sha256=sha(Path(ultralytics.__file__)))

    def sync(self):
        self.torch.cuda.synchronize()

    def __call__(self, sequence, frozen_row):
        from botsort_plus.appearance import estimate_quality
        from botsort_plus.feature_export import _encode_batches, _valid_rgb_crop
        from botsort_plus.types import Feature

        np, torch = self.np, self.torch
        key = sequence, frozen_row["frame"]
        rgb, ir = self.pairs[key]
        if Path(frozen_row["image"]).name != rgb.name or Path(frozen_row["thermal"]).name != ir.name:
            raise ValueError(f"Live source files disagree with frozen sequence: {key}")
        start = time.perf_counter_ns()
        with torch.inference_mode():
            result, = self.detector.predict(sources={"A":[str(rgb)], "B":[str(ir)]}, device=torch.device("cuda:0"), verbose=False,
                                            save=False, **DETECTOR)
        image = result.orig_imgs["A"]
        if (Path(result.paths["A"]) != rgb or Path(result.paths["B"]) != ir or image.shape != (512,640,3)
                or result.orig_imgs["B"].shape[:2] != (512,640) or image.dtype != np.uint8):
            raise ValueError(f"Detector changed the paired native input contract: {key}")
        detections = np.asarray(result.boxes, dtype=np.float32).reshape(-1, 6).copy()
        if not np.isfinite(detections).all() or np.any(detections[:, 2:4] <= detections[:, :2]):
            raise ValueError(f"Detector output is not valid MOT input: {key}")
        self.sync()
        detection_done = time.perf_counter_ns()
        boxes = detections[:, :4]
        high = detections[:, 4] > .5
        eligible = (detections[:, 4] > .1) & _valid_rgb_crop(boxes, image)
        indices = np.flatnonzero(eligible)
        output = [{} for _ in detections]
        reid_valid = np.zeros(len(detections), dtype=bool)
        if len(indices):
            with torch.inference_mode():
                vectors, valid, _ = _encode_batches(self.reid, boxes[indices], image, "rgb", 64)
            reid_valid[indices] = valid
            for i, v in zip(indices[valid], vectors[valid], strict=True):
                quality = float(np.float32(estimate_quality(image, boxes[i], "rgb")))
                output[i] = {"rgb":Feature(v, quality)}
        if np.any(high & ~reid_valid):
            raise ValueError(f"High-score detector rows lack real RGB embeddings: {key}")
        self.sync()
        reid_done = time.perf_counter_ns()
        self.timings[key] = dict(detector_ms=(detection_done-start)/1e6, reid_ms=(reid_done-detection_done)/1e6,
                                 detector_rows=len(detections), reid_rows=int(reid_valid.sum()))
        detections[:, 5] = 0
        return detections, image, output

    def memory(self):
        stats = self.torch.cuda
        return dict(gpu_torch_peak_allocated_mib=stats.max_memory_allocated()/2**20,
                    gpu_torch_peak_reserved_mib=stats.max_memory_reserved()/2**20)
