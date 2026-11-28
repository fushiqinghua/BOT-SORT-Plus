"""Freeze the nominal R0-only IR-to-RGB map from training-only evidence."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
RELEASE = "https://github.com/xuqingyu26/HGTMT"
PAPER = "https://arxiv.org/html/2412.10861#S5.SS1"
FIELDS = ("pairs", "mean_iou", "iou50", "median_center_px", "p90_center_px", "p95_center_px", "iou50_up", "iou50_down")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def freeze(audit_path, output):
    audit = json.loads(audit_path.read_bytes())
    assert audit["status"] == "COMPLETE_TRAIN_ONLY_DIAGNOSTIC" and audit["development_gt_read"] is False
    assert audit["direction"] == "IR_TO_RGB" and audit["candidate_models"]["identity"] == IDENTITY and audit["frame_wh"] == [640, 512]
    selected = audit["selection"]["chosen"]
    assert selected == "translation" and audit["selection"]["heldout_used_for_choice"] is False
    ref, fitted = (audit["holdout"][model]["pooled"] for model in ("identity", selected))
    assert fitted["iou50"] < ref["iou50"] and fitted["mean_iou"] < ref["mean_iou"]
    output.mkdir(parents=True, exist_ok=True)
    evidence_sha256 = digest(audit_path)
    mapping = dict(schema="tcmo_mapping_v1", status="COARSE_R0_ONLY", source="T", target="V", direction="IR_TO_RGB",
                   model="identity", matrix=IDENTITY, frame_wh=[640, 512], native_shapes={"T": [512, 640], "V": [512, 640]},
                   coordinate_convention="zero-origin native pixel xy; apply homogeneous 3x3 to each corner and the center; no rescaling, letterbox, or extra crop",
                   valid_input_domain=dict(x=[0, 640], y=[0, 512], clipping="clip mapped envelope to RGB frame; report clipped visible fraction"),
                   coarse_pre_registered=True, coarse_registration_evidence=dict(paper=PAPER, dataset_release=RELEASE,
                       description="Authors applied per-video homographies before releasing paired video frames and documented residual disparity."),
                   validity=dict(status="COARSE_R0_ONLY", individual_box_alignment_certified=False, official_residual_matrix_available=False,
                                 allowed_use="offline R0 mapping opportunity diagnostic", online_state_update_authorized=False,
                                 split_status="EXPLORATORY_PROXY_GROUPING", development_gt_used_for_selection=False),
                   validation=dict(train_audit_sha256=evidence_sha256, split_sha256=audit["split_sha256"],
                                   holdout_eligible_pairs=ref["pairs"], holdout_identity_iou50=ref["iou50"],
                                   holdout_identity_median_center_px=ref["median_center_px"], holdout_identity_p90_center_px=ref["p90_center_px"],
                                   prototype_selected_on_calibration=selected, prototype_matrix=audit["candidate_models"][selected],
                                   prototype_holdout_iou50=fitted["iou50"], prototype_holdout_iou50_up=fitted["iou50_up"],
                                   prototype_holdout_iou50_down=fitted["iou50_down"]))
    model_path = output / "mapping.json"
    save(model_path, mapping)
    receipt = dict(schema="tcmo_mapping_receipt_v1", status=mapping["status"], direction=mapping["direction"],
                   mapping_sha256=digest(model_path), training_alignment_audit_sha256=evidence_sha256,
                   locked_train_split_sha256=audit["split_sha256"],
                   raw_training_annotation_sha256={mode: row["annotation_sha256"] for mode, row in audit["modality_counts"].items()},
                   source_video_provenance_verified=False, development_gt_read=False,
                   supports={part: {"clips": len(value["clips"]), "groups": value["proxy_groups"]}
                             for part, value in audit["split"].items()},
                   selected_candidate=audit["selection"], diagnostics_only=True)
    save(output / "mapping_receipt.json", receipt)
    with (output / "mapping_quality.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["partition", "model", "role", "stratum", *FIELDS], lineterminator="\n")
        writer.writeheader()
        summaries = {"calibration": audit["calibration"], "holdout": audit["holdout"]}
        for partition, models in summaries.items():
            for model, row in models.items():
                strata = {"overall": {"all": row["pooled"]}, "rgb_size": row["size"],
                          "sequence": row["by_sequence"], "proxy_group": row["by_proxy_group"]}
                for role, items in strata.items():
                    for key, values in items.items():
                        writer.writerow(dict(partition=partition, model=model, role=role, stratum=key, **values))
    print(f"{receipt['status']} {receipt['mapping_sha256']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.audit, args.output)


if __name__ == "__main__":
    main()
