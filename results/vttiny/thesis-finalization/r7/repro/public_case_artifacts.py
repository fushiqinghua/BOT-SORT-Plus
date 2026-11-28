"""Export focused R7 evidence and render image-free case timelines."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path, PurePath


CASES = {
    "0327_recovery": ("DJI_0327_3", "GT16 recovery", 227, 237),
    "0339_low_chain": ("DJI_0339_2", "ID2 after lowering the threshold", 47, 54),
    "0339_anchor": ("DJI_0339_2", "ID2 with relaxed anchor gating", 94, 100),
    "0181_feedback": ("DJI_0181_3", "GT22 under weak state feedback", 57, 61),
}
STAGES = {"native low": "L", "native high": "H", "B recovery": "B", "weak W0": "W", "weak emit-only": "E",
          "native unconfirmed": "U", "native birth": "N", "not observed": "—", "not indexed": "·"}
COLORS = {"tp": ("#C8EFE5", "#124F47"), "fp": ("#F7D5D6", "#862934"),
          "no_output": ("#EDF1F5", "#57687A"), "not_indexed": ("#FFFFFF", "#758598")}
METHOD_NAMES = {"native": "Native", "BG_R_low10": "BG_R 0.10", "BG_R_low05": "BG_R 0.05", "Final": "W0",
                "BG_W0_relaxed_anchor": "Relaxed anchor", "BG_W0_emit_only": "Emit-only"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def box_iou(left, right):
    if left is None or right is None:
        return None
    lx, ly, lu, lv = left
    rx, ry, ru, rv = right
    intersection = max(0, min(lu, ru) - max(lx, rx)) * max(0, min(lv, rv) - max(ly, ry))
    return intersection / ((lu - lx) * (lv - ly) + (ru - rx) * (rv - ry) - intersection)


def event_rows(cases):
    for case in cases:
        sequence, _, first, last = CASES[case["id"]]
        require(case["sequence"] == sequence and [f["frame"] for f in case["frames"]] == list(range(first, last + 1)),
                f"Unexpected case window {case['id']}")
        targets = case["focus_gt_ids"]
        require(len(targets) <= 1, "This published protocol expects at most one selected GT per window")
        gt = next(iter(targets), None)
        for frame in case["frames"]:
            target_box = next((item["xyxy"] for item in frame["gt"] if item["id"] == gt), None)
            for label in case["methods"]:
                method = label["key"]
                focus = case["focus_track_ids"].get(method, [])
                output = [r for r in frame["outputs"][method] if r["id"] in focus or (gt is not None and r["matched_gt"] == gt)]
                require(len(output) <= 1, f"Ambiguous focus for {case['id']}/{frame['frame']}/{method}")
                row = next(iter(output), {})
                trace = row.get("trace", {})
                indexed = bool(focus) or gt is not None
                flag = row.get("status", "no_output" if indexed else "not_indexed")
                stage = row.get("stage", "not observed" if indexed else "not indexed")
                require(flag in COLORS and stage in STAGES, f"Unrecognized case outcome {flag}/{stage}")
                if trace.get("event") == "committed":
                    state = str(int(trace.get("state_committed", not trace.get("output_only", False))))
                else:
                    state = ""
                if target_box is not None:
                    target_coverage = "miss" if gt in frame["fn_gt_ids"][method] else "hit"
                else:
                    target_coverage = ""
                yield dict(sequence=sequence, case=case["id"], frame=frame["frame"], arm=method,
                           target_gt=gt, reference_track_id=focus[0] if focus else None,
                           track_id=row.get("id"), matched_gt=row.get("matched_gt"),
                           clear_status=flag, target_coverage=target_coverage, stage=stage,
                           det_index=row.get("det_index"), detector_score=row.get("score"),
                           max_output_iou=row.get("max_iou"), matched_output_iou=row.get("match_iou"),
                           target_output_iou=box_iou(row.get("xyxy"), target_box),
                           target_detector_iou=box_iou(row.get("det_xyxy"), target_box),
                           nearest_gt=row.get("nearest_gt"), weak_state_write=state,
                           regular_history_frames=trace.get("previous_regular_observations"),
                           weak_prior_iou=trace.get("native_iou"),
                           anchor_not_ready=trace.get("anchor_not_ready"),
                           adaptive_camera_choice=frame["camera"]["choice"])


def case_index(rows, renderer):
    seen = defaultdict(list)
    for row in rows:
        keys = ("sequence", "case", "title", "pdf", "pdf_page", "png", "frames", "rgb_crop_xyxy")
        require(all(row[key] for key in keys), "Incomplete figure index record")
        names = [row[key] for key in ("pdf", "png")]
        require(all(PurePath(name).name == name and "/" not in name and "\\" not in name for name in names),
                "Non-public pathname in figure index")
        sequence, _, _, _ = CASES[row["case"]]
        require(sequence == row["sequence"], "Figure index disagrees with its case")
        seen[row["case"]].extend(int(value.strip()) for value in row["frames"].split(","))
        yield {**{key: row[key] for key in keys}, "release_location": "local experiment only",
               "local_pdf_sha256": renderer["output_sha256"][names[0]],
               "local_png_sha256": renderer["output_sha256"][names[1]]}
    require(dict(seen) == {name: list(range(start, end + 1)) for name, (_, _, start, end) in CASES.items()},
            "Figure index does not cover the exact case windows")


def render(root):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    rows = read_csv(root / "case_events.csv")
    items = defaultdict(list)
    for row in rows:
        items[row["case"]].append(row)
    require(set(items) == set(CASES), "Missing timeline row cases")
    output = root / "figures"
    output.mkdir(exist_ok=True)
    rc = {"svg.fonttype": "none", "svg.hashsalt": "vttiny-r7", "pdf.fonttype": 42, "font.family": "DejaVu Sans",
          "axes.spines.top": False, "axes.spines.left": False, "axes.spines.right": False, "axes.spines.bottom": False}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(11.8, 6.3))
        fig.subplots_adjust(left=.135, right=.975, top=.825, bottom=.245, wspace=.40, hspace=.55)
        fig.text(.04, .95, "VT-Tiny-MOT | Three sequences, four case windows", fontsize=15, fontweight="bold", color="#173149")
        fig.text(.04, .903, "Official RGB CLEAR outcomes for the indexed target or track", fontsize=9.5, color="#526980")
        for ax, (case, (sequence, title, first, last)) in zip(axes.flat, CASES.items(), strict=True):
            data = items[case]
            methods = tuple(dict.fromkeys(row["arm"] for row in data))
            y_axis = {method: len(methods) - i - 1 for i, method in enumerate(methods)}
            require(len(data) == len(methods) * (last - first + 1), f"Incomplete timeline for {case}")
            for row in data:
                x, y = int(row["frame"]), y_axis[row["arm"]]
                fill, ink = COLORS[row["clear_status"]]
                ax.add_patch(Rectangle((x - .43, y - .37), .86, .74, facecolor=fill, edgecolor="#E0E7ED", linewidth=.65))
                ax.text(x, y, STAGES[row["stage"]], ha="center", va="center", fontsize=8.5, color=ink, fontweight="bold")
            for marker in {"0327_recovery": (228, 230), "0339_low_chain": (48, 53),
                           "0339_anchor": (97, 99), "0181_feedback": (58, 60)}[case]:
                ax.plot([marker - .42, marker + .42], [len(methods) - .40] * 2, color="#4A6482", linewidth=1.2)
            ax.set_title(f"{sequence}  /  {title}", loc="left", fontsize=9.4, color="#263E55", pad=9)
            ax.set(xlim=(first - .52, last + .52), ylim=(-.50, len(methods) - .29),
                   xticks=list(range(first, last + 1)), yticks=list(y_axis.values()),
                   yticklabels=[METHOD_NAMES[method] for method in methods])
            ax.tick_params(axis="both", length=0, labelsize=8, pad=5, labelcolor="#41566C")
            ax.set_xlabel("MOT frame", fontsize=8.5, color="#526980")
        legend = [("tp", "Matched output (TP)"), ("fp", "Unmatched output (FP)"),
                  ("no_output", "No indexed output"), ("not_indexed", "No cross-arm track key")]
        fig.legend(handles=[Patch(facecolor=COLORS[key][0], edgecolor="#D3DCE5", label=value) for key, value in legend],
                   loc="lower center", bbox_to_anchor=(.5, .10), ncol=4, frameon=False, fontsize=8.5)
        fig.text(.5, .062, "W weak state update  ·  E emit only   ·  H/L native high/low association   ·  B identity recovery",
                 ha="center", color="#4A6176", fontsize=8.5)
        fig.savefig(output / "F9_case_timelines.svg", metadata={"Date": None, "Creator": "R7 public_case_artifacts.py"})
        fig.savefig(output / "F9_case_timelines.pdf", metadata={"CreationDate": None, "Creator": "R7 public_case_artifacts.py"})
        plt.close(fig)


def extract(root, manifest, local_index, render_manifest):
    payload = read_json(manifest)
    renderer = read_json(render_manifest)
    require(payload["schema"] == "r7_f9_cases_v1" and payload["status"] == "COMPLETE" and len(payload["cases"]) == 4,
            "Expected the verified R7 private case index")
    require(digest(manifest) == renderer["source_manifest_sha256"] and renderer["pages"] == 12 and not renderer["ir_overlay"],
            "Local case cards do not derive from the same validated inputs")
    require(renderer["output_sha256"]["page_index.csv"] == digest(local_index), "Case index differs from local render receipt")
    ordinary = list(event_rows(payload["cases"]))
    index = list(case_index(read_csv(local_index), renderer))
    require(len(ordinary) == 136 and len(index) == 12, "Unexpected public event or page scope")
    write_csv(root / "case_events.csv", ordinary)
    write_csv(root / "case_index.csv", index)
    return {"source_commit": payload["source_commit"], "trackeval_commit": payload["trackeval_commit"],
            "source_metrics_sha256": payload["source_metrics_sha256"], "pair_index_sha256": payload["pair_index_sha256"],
            "private_case_manifest_sha256": digest(manifest), "private_render_manifest_sha256": digest(render_manifest),
            "private_card_renderer_sha256": renderer["renderer_sha256"], "local_cards": 12, "paired_frames": 31,
            "public_event_rows": len(ordinary), "coordinate_reference": payload["coordinate_reference"],
            "scope": payload["scope"], "case_sequence_CLEAR": {c["id"]: c["sequence_clear"] for c in payload["cases"]},
            "case_evidence_sha256": {c["id"]: c["evidence_sha256"] for c in payload["cases"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="action", required=True)
    figures = cli.add_parser("render", help="Rebuild the public vector figures from the public CSV")
    generate = cli.add_parser("extract", help="Re-export public evidence from the authorized local receipts")
    for child in (figures, generate):
        child.add_argument("--root", type=Path, required=True)
    generate.add_argument("--manifest", type=Path, required=True)
    generate.add_argument("--page-index", type=Path, required=True)
    generate.add_argument("--render-manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "extract":
        args.root.mkdir(parents=True, exist_ok=True)
        info = extract(args.root, args.manifest, args.page_index, args.render_manifest)
    render(args.root)
    if args.action == "extract":
        files = ("case_events.csv", "case_index.csv", "figures/F9_case_timelines.svg", "figures/F9_case_timelines.pdf")
        manifest = {"schema": "r7_public_case_release_v1", **info, "artifact_sha256": {f: digest(args.root / f) for f in files}}
        (args.root / "provenance.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
