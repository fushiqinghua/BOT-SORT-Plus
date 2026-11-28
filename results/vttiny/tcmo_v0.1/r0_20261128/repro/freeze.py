"""Record the two frozen detector checkpoints, historical split, and M0 reference."""

import argparse
import hashlib
import json
from pathlib import Path


SOURCE = {
    "V": ("formal_detection_s_mosaic_testval_v1/runs/rgb", "7229fd84d7888009afe35ca4cd5fb0d1873d06f7ee660da43040f32d125b2ff5"),
    "T": ("formal_detection_ir_s_mosaic_testval_v1/runs/ir_yolo11s", "211617fa43b4f6aec964e9f8c2b334a0c1abd3084e945544400aa15782f4a39c"),
}
R42 = "vttiny_wem_r42_v1/eded63f9079734560966d3df59ba5c938c3e9ac4/run/full"
SPLIT = "botsort_plus_v0_4_motion_blur/tco_53faeccb/t23_v1/split/training_split.json"
PREDICTION_SHA = "6a5656c607ac1956ae5943476e6771f7e270907a691ff2c7ce10b148c67b14f9"
M0_SHA = "60e2161caf3ac28fd66f31c558e2d4db7554e529ed37b7006f1c6cb29ba1ccdb"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_read(path):
    return json.loads(path.read_bytes())


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Frozen input differs: {path}")
    return path


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError(f"Existing immutable artifact differs: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def write_json(path, value):
    write_once(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())


def freeze(project, out):
    integrations = project / "integrations"
    references = {}
    for modality, (name, expected) in SOURCE.items():
        dest = out / "assets" / modality / "best.pt"
        if not dest.is_file():
            raw = (project / name / "weights/best.pt").read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"{modality}: reviewed checkpoint no longer available")
            write_once(dest, raw)
        checked(dest, expected)
        files = {}
        for filename in ("args.yaml", "results.csv"):
            path = dest.with_name(filename)
            if not path.is_file():
                write_once(path, (project / name / filename).read_bytes())
            files[filename] = sha(path)
        references[modality] = dict(original_run=name, sha256=expected,
                                    relative_weights=f"assets/{modality}/best.pt", metadata_sha256=files)
    archive = integrations / R42
    bundle = checked(archive / "prediction_bundle.json", PREDICTION_SHA)
    reference = archive / "BG_W0"
    protocol = checked(reference / "protocols/evidence_both.json", M0_SHA)
    proof = json_read(protocol)
    seqs = proof["sequences"]
    if len(seqs) != 30 or sum(seqs.values()) != 12590:
        raise ValueError("M0 sequence scope changed")
    for seq, expected in proof["output_prediction_hashes"].items():
        checked(reference / "trackers/evidence_both/data" / f"{seq}.txt", expected)
    split = integrations / SPLIT
    original = json_read(split)
    partitions = {key: item["sequences"] for key, item in original["split"].items()}
    partitions["test"] = sorted(seqs)
    if {k: len(v) for k, v in partitions.items()} != dict(fit=51, calibration=11, holdout=12, test=30):
        raise ValueError("Frozen source grouping differs")
    all_sequences = [s for seqs_in_partition in partitions.values() for s in seqs_in_partition]
    if len(set(all_sequences)) != len(all_sequences):
        raise ValueError("Calibration and development sequences overlap")
    split_bundle = dict(schema="tcmo_r0_aux_split_v1", split=partitions, archive_sha256=sha(split),
                        source_groups=original["training_sequence_to_source_video"],
                        source_video_provenance_verified=original["source_video_provenance_verified"],
                        excluded=list(original["excluded_indexed_training_sequences"]) + list(original["excluded_unindexed_training_sequences"]))
    write_json(out / "assets/split.json", split_bundle)
    receipt = dict(status="TCMO_R0_REFERENCE_AND_WEIGHTS_FROZEN", source_split_sha256=sha(split),
                   checkpoints=references, m0_prediction_bundle_sha256=sha(bundle), m0_protocol_sha256=sha(protocol),
                   m0_trajectory_files_checked=30, m0_frames=12590, test_as_detector_validation=True)
    write_json(out / "assets/frozen.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    freeze(args.project, args.output)
