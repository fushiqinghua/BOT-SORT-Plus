"""Verify the historical replay and assemble a prediction-only R1 bundle."""

import hashlib
import json
from pathlib import Path

import numpy as np


METHOD = "evidence_both"
SMOKE = ("DJI_0030_2", "DJI_0061_2", "DJI_0327_3", "DJI_0339_2")
ARMS = {"M0": (), "M1": ("V",), "M2": ("T",), "M3": ("V", "T"),
        "shadow": ("V", "T"), "force_reject": ("V", "T")}
CONTROL = {"M0", "shadow", "force_reject"}
RELEASE = "7c3d5158a9b41a573ca4650bc7fb73c8fe43a5eb"
R41_SHA = "557ce26799793b80666d62533ae4ad4b7d37695a131dab9ecbb90612e7009ce0"
R42_SHA = "6a5656c607ac1956ae5943476e6771f7e270907a691ff2c7ce10b148c67b14f9"
REFERENCE_SHA = "60e2161caf3ac28fd66f31c558e2d4db7554e529ed37b7006f1c6cb29ba1ccdb"
EVALUATION_SHA = "0169dd9f9536f548767a38cd32b9bc29da87715ff7155cc67e71d9917e1ce9b9"
MAPPING_SHA = "7cec1931c1fa5805f45de8bafbfb5aab201aba61c2021985a61cb14d14647da0"
CALIBRATION_SHA = "c7c39c337bd7ba1e9d3bf209d40f228be09ae22a21025f790f2490913c820cd2"
R0_PARITY_SHA = "96e2219da288714935983b746ec39d51514b059dc3bd01cdb12362c1f6cc56a3"
MODALITIES = {
    "V": {"manifest": "0afe61a936416c3a738dae7a8d62bd67efb58f5553d876706f3cc593c59ec820",
          "weights": "7229fd84d7888009afe35ca4cd5fb0d1873d06f7ee660da43040f32d125b2ff5", "channels": 3},
    "T": {"manifest": "3fe5c7d0742e5eb2d9b3ecd84937e909617c6cf2a3f2a91103e37dcabb2de21f",
          "weights": "211617fa43b4f6aec964e9f8c2b334a0c1abd3084e945544400aa15782f4a39c", "channels": 1},
}
PRIMARY = {
    "detector_sha256": "59ecddb827adb8b6ed75d78b644cc09e8fcdc9c83870cd1f8a9446ad679dc3ec",
    "rgb_encoder_sha256": "27f110f2fa8ae3c619941c126699486771a42d252b4e675d1c077bb91e0bd2d1",
    "source_protocol_sha256": "6f0fdff3b198315f8aac72972fcf5117c53b917e84f6c7b5f9814b9012ef2ff2",
}
BOXMOT = {
    "trackers/botsort/botsort_track.py": "bcd42eaa3e9d06716fa71749b8983bf7c16d2a96b5829bb97f5c549e0f0cb0bc",
    "trackers/botsort/botsort.py": "d8b69ec680b59e915b079994756c27b4bdf81ecd214a2866b97b31122fcdc93d",
    "motion/kalman_filters/aabb/xywh_kf.py": "a12ea28981ac7044bd1c7a60d3701b54754bc88fbd7770eda3fecd4a02a735a2",
}
RULES = dict(q_floor=.25, proxy_iou=.5, anchor_iou=.5, backup_iou=.5, owner_iou=.9,
             group_iou=.9, group_center_short_side_fraction=.1, top_groups=5, dummy_cost=.5,
             cost="0.5*(1-IoU_proxy)+0.5*(1-q)", tie_atol=1e-12, weak_budget=1,
             auxiliary_det_ind=-1, measurement="native KF center R block, Joseph update")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    require(sha(path) == expected, f"Frozen bytes differ: {path}")
    return Path(path)


def read(path, expected=None):
    if expected is not None:
        checked(path, expected)
    return json.loads(Path(path).read_bytes())


def write(path, payload):
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path = Path(path)
    if path.is_file():
        require(path.read_bytes() == raw, f"Attempt to overwrite frozen artifact: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".pending")
    with temporary.open("xb") as stream:
        stream.write(raw)
    temporary.replace(path)


def runtime_pins(boxmot, source, bundle):
    require(all(sha(Path(boxmot.__file__).resolve().parent / name) == digest
                for name, digest in BOXMOT.items()), "BoxMOT track or KF source changed")
    for name, digest in bundle["code_sha256"].items():
        checked(source / name, digest)


def make_prediction_bundle(source, r0, r41, r42):
    r41_file = r41 / "prediction_bundle.json"
    original = read(r41_file, R41_SHA)
    require(original["schema"] == "wem_r41_prediction_bundle_v1", "Wrong R4.1 replay schema")
    history = read(r42 / "prediction_bundle.json", R42_SHA)
    reference = read(r42 / "BG_W0/protocols/evidence_both.json", REFERENCE_SHA)
    lengths = original["sequences"]
    require(lengths == history["sequences"] == reference["sequences"] and
            len(lengths) == 30 and sum(lengths.values()) == 12590, "Wrong benchmark scope")
    require(reference["status"] == "COMPLETE" and not reference["config"]["recovery"]["output_prediction_frames"],
            "R1 requires the existing M0 and no pre-existing sentinel-output path")
    require(all(reference[k] == value and original["protocol"]["input_identity"][k] == value
                for k, value in PRIMARY.items()) and original["settings"]["gmc_mode"] == "cached",
            "Primary F/ReID/GMC contract differs")
    parity = read(r0 / "m0_full/sampler_parity.json", R0_PARITY_SHA)
    require(parity["status"] == "R0_M0_SAMPLER_PARITY_PASS" and parity["sequences"] == lengths and
            parity["old_protocol_sha256"] == REFERENCE_SHA, "Missing original R0 parity")
    for relative, digest in original["code_sha256"].items():
        checked(source / relative, digest)
    mapping = read(r0 / "assets/mapping.json", MAPPING_SHA)
    require(mapping["direction"] == "IR_TO_RGB" and mapping["model"] == "identity"
            and mapping["status"] == "COARSE_R0_ONLY" and mapping["coarse_pre_registered"]
            and mapping["matrix"] == np.eye(3).tolist() and mapping["frame_wh"] == [640, 512]
            and mapping["native_shapes"] == {"T": [512, 640], "V": [512, 640]},
            "Unexpected R0 mapping matrix or coordinate domain")
    calibration = read(r0 / "calibration/calibration_lock.json", CALIBRATION_SHA)
    require(calibration["status"] == "LOCKED", "R0 calibration is not locked")
    auxiliary = {}
    for mod, pin in MODALITIES.items():
        folder = r0 / "aux_cache" / mod
        manifest = read(folder / "manifest.json", pin["manifest"])
        contract = manifest["contract"]
        require(manifest["status"] == "COMPLETE" and manifest["scope"] == "all"
                and contract["checkpoint_sha256"] == pin["weights"] and contract["input_channels"] == pin["channels"]
                and contract["score_floor"] == .05 and contract["modality"] == mod, f"Changed auxiliary contract: {mod}")
        knots = {key: calibration["modalities"][mod][key] for key in ("score_thresholds", "q_thresholds")}
        scores, q = map(np.asarray, knots.values())
        require(len(scores) == len(q) and len(q) > 1 and np.isfinite(scores).all() and np.isfinite(q).all()
                and np.all(np.diff(scores) > 0) and np.all(np.diff(q) >= 0) and 0 <= q[0] <= q[-1] <= 1,
                f"Invalid calibration knots: {mod}")
        sequences = {}
        for seq, frames in lengths.items():
            meta = manifest["sequences"][seq]
            require(meta["scope"] == "test" and meta["frames"] == frames, f"Auxiliary scope differs: {mod}/{seq}")
            identity = read(folder / f"{seq}.manifest.json", meta["manifest_sha256"])
            require(identity["status"] == "COMPLETE" and identity["identity"]["sequence"] == seq
                    and identity["identity"]["frames"] == frames and identity["data_sha256"] == meta["data_sha256"]
                    and identity["detections"] == meta["detections"], f"Auxiliary receipt differs: {mod}/{seq}")
            file = checked(folder / f"{seq}.jsonl.gz", meta["data_sha256"])
            sequences[seq] = dict(path=str(file), sha256=meta["data_sha256"], frames=frames, detections=meta["detections"])
        auxiliary[mod] = dict(data=sequences, calibration=knots, **pin)
    return dict(schema="tcmo_r1_prediction_v1", w0_bundle=str(r41_file), w0_bundle_sha256=R41_SHA,
                sequences=lengths, source_commit=RELEASE, primary=PRIMARY, auxiliary=auxiliary,
                mapping=dict(sha256=MAPPING_SHA, matrix=mapping["matrix"], frame_wh=mapping["frame_wh"],
                             declared_r0_status=mapping["status"], scope="requested R1 exploratory A0 replay"),
                calibration_sha256=CALIBRATION_SHA, rules=RULES,
                code={p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))
                      if p.name != "offline.py"})
