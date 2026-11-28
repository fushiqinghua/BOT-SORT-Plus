"""Render true RGB/IR tracking frames as local F9 case cards."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image


COLORS = {"gt": "#FFC252", "tp": "#31EDCE", "fp": "#FF577B", "fn": "#FF9C5B", "unknown": "#CDD7E2",
          "candidate": "#CDB5FF"}
PALETTE = {"ink": "#142C41", "muted": "#4E6478", "highlight": "#078474", "edge": "#C2CFD9", "canvas": "#FAFCFE"}
METHOD_LABELS = {"native": "Native BoT-SORT", "BG_R_low10": "BG_R 0.10", "BG_R_low05": "BG_R 0.05",
                 "Final": "BG_R + W0", "BG_W0_emit_only": "W0 emit-only"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def slug(value):
    require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value)), f"Invalid case or sequence name {value!r}")
    return value


def xyxy(values):
    require(isinstance(values, (list, tuple)) and len(values) == 4, f"Invalid xyxy coordinates {values!r}")
    box = tuple(float(value) for value in values)
    require(all(map(math.isfinite, box)) and box[0] < box[2] and box[1] < box[3], f"Invalid xyxy extent {values!r}")
    return box


def image_path(root, value):
    path = (root / value).resolve()
    require(path.is_file(), f"Frame image missing: {path}")
    return path


def focus_id(record, ids):
    return str(record["id"]) in ids


def parse_status(track):
    status = str(track.get("status", "")).lower()
    if status in {"tp", "matched", "true_positive"} or track.get("matched_gt") is not None:
        return "tp"
    if status in {"fp", "unmatched", "false_positive"} or ("matched_gt" in track and not status):
        return "fp"
    return "unknown"


def bounds(candidates, width, height):
    if not candidates:
        return 0, 0, width, height
    xmin, ymin = min(box[0] for box in candidates), min(box[1] for box in candidates)
    xmax, ymax = max(box[2] for box in candidates), max(box[3] for box in candidates)
    xcenter, ycenter = (xmin + xmax) / 2, (ymin + ymax) / 2
    margin = max(15, 0.2 * max(xmax - xmin, ymax - ymin))
    span_x, span_y = max(xmax - xmin + 2 * margin, 78), max(ymax - ymin + 2 * margin, 60)
    if span_x / span_y > 1.7:
        span_y = span_x / 1.7
    if span_y > span_x:
        span_x = span_y
    xmin = max(0, min(width - span_x, math.floor(xcenter - span_x / 2)))
    ymin = max(0, min(height - span_y, math.floor(ycenter - span_y / 2)))
    return xmin, ymin, min(width, math.ceil(xmin + span_x)), min(height, math.ceil(ymin + span_y))


def prepare_case(case, source):
    case_id = slug(case["id"])
    slug(case["sequence"])
    methods = [(method["key"], method.get("label") or METHOD_LABELS.get(method["key"], method["key"]))
               for method in case["methods"] if method["key"] != "gt"]
    require(methods and len(methods) == len({key for key, _ in methods}), f"Expected distinct tracker columns in {case_id}")
    tracks, images, sizes, seen = [], {}, set(), set()
    focus_gt = {str(value) for value in case.get("focus_gt_ids", [])}
    focus_tracks = {key: {str(value) for value in ids} for key, ids in case.get("focus_track_ids", {}).items()}
    for entry in case["frames"]:
        frame = entry["frame"]
        require(type(frame) is int and frame > 0 and frame not in seen, f"Unexpected frame number {frame} in {case_id}")
        seen.add(frame)
        rgb = image_path(source, entry["rgb"])
        ir = image_path(source, entry["ir"]) if entry.get("ir") else None
        for label, path in (("rgb", rgb), ("ir", ir)):
            expected_hash = entry.get(f"{label}_sha256")
            require(not expected_hash or (path and sha256_file(path) == expected_hash),
                    f"Frame hash differs at {case_id}/{frame}/{label}")
        with Image.open(rgb) as image:
            sizes.add(image.size)
        images[frame] = (rgb, ir)
        require(set(entry["outputs"]) >= {key for key, _ in methods}, f"Missing tracker output at {case_id}/{frame}")
        targets = entry["gt"]
        for row in targets:
            box = xyxy(row["xyxy"])
            if not focus_gt or focus_id(row, focus_gt):
                tracks.append(box)
        for key, _ in methods:
            for row in entry["outputs"][key]:
                box = xyxy(row["xyxy"])
                if focus_id(row, focus_tracks.get(key, set())):
                    tracks.append(box)
    require(bool(seen) and len(sizes) == 1, f"Expected same-size RGB frames within {case_id}")
    width, height = sizes.pop()
    crop = case.get("rgb_crop")
    frame_crops = {xyxy(entry["crop_rgb"]) for entry in case["frames"] if entry.get("crop_rgb") is not None}
    require(len(frame_crops) <= 1 and (crop is None or not frame_crops or xyxy(crop) in frame_crops),
            f"RGB views must use one fixed crop within {case_id}")
    raw = xyxy(crop) if crop is not None else next(iter(frame_crops)) if frame_crops else bounds(tracks, width, height)
    xmin, ymin, xmax, ymax = raw
    crop = (max(0, math.floor(xmin)), max(0, math.floor(ymin)), min(width, math.ceil(xmax)), min(height, math.ceil(ymax)))
    xyxy(crop)
    return methods, images, crop, focus_gt, focus_tracks


def collides(box, crop):
    return box[0] < crop[2] and box[1] < crop[3] and box[2] > crop[0] and box[3] > crop[1]


def read_pixels(path, crop=None):
    with Image.open(path) as source:
        image = source.convert("RGB")
    return image.crop(crop) if crop else image


def panel(axis, image, extent=None):
    axis.set_facecolor("#E7EDF2")
    if image is not None:
        axis.imshow(image, extent=extent, interpolation="nearest")
        if extent is not None:
            axis.set_xlim(extent[0], extent[1])
            axis.set_ylim(extent[2], extent[3])
    else:
        axis.text(0.5, 0.5, "IR unavailable", color=PALETTE["muted"], transform=axis.transAxes,
                  fontsize=8, ha="center", va="center")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color(PALETTE["edge"])
        spine.set_linewidth(0.55)


def line_style(status):
    return ":" if status == "candidate" else "--" if status in {"gt", "fn"} else "-"


def draw_box(axis, box, status, focused):
    x1, y1, x2, y2 = box
    color = COLORS[status]
    line = line_style(status)
    width = 1.4 if focused else 0.65
    patch = Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=width, linestyle=line,
                      edgecolor=color, facecolor="none", alpha=1.0 if focused else 0.58, zorder=3 if focused else 2)
    if focused:
        patch.set_path_effects([patheffects.Stroke(linewidth=width + 0.95, foreground="#18252E", alpha=0.82), patheffects.Normal()])
    axis.add_patch(patch)


def panel_caption(axis, first, second=""):
    axis.annotate(first, xy=(0.025, 0), xycoords="axes fraction", xytext=(0, -3), textcoords="offset points",
                  fontsize=7.3, weight="semibold", color=PALETTE["ink"], va="top")
    if second:
        axis.annotate(second, xy=(0.025, 0), xycoords="axes fraction", xytext=(0, -13), textcoords="offset points",
                      fontsize=6.8, color=PALETTE["muted"], va="top")


def missed_ids(entry, key, targets, predictions):
    explicit = entry.get("fn_gt_ids", {}).get(key)
    if explicit is not None:
        return {str(value) for value in explicit}
    if all("matched_gt" in prediction for prediction in predictions):
        accepted = {str(row["matched_gt"]) for row in predictions if row["matched_gt"] is not None}
        return {str(row["id"]) for row in targets} - accepted
    return set()


def plot_truth(axis, targets, crop, focus):
    visible, captions = [], []
    for row in sorted(targets, key=lambda row: focus_id(row, focus)):
        box = xyxy(row["xyxy"])
        if collides(box, crop):
            visible.append(row["id"])
            selected = not focus or focus_id(row, focus)
            draw_box(axis, box, "gt", selected)
            if selected:
                captions.append(str(row["id"]))
    if captions:
        panel_caption(axis, "GT " + ", ".join(captions[:4]))
    elif not visible:
        panel_caption(axis, "No valid GT in crop")


def display_track(row, status):
    score = row.get("score")
    parts = [f"ID {row['id']}"]
    if score is not None:
        parts.append(f"{float(score):.4f}")
    if status == "fp":
        parts.append("FP")
    elif status == "tp" and row.get("matched_gt") is not None:
        parts.append(f"GT {row['matched_gt']}")
    return " · ".join(parts)


def plot_tracks(axis, entry, key, crop, focus_gt, focus_tracks):
    targets, predictions = entry["gt"], entry["outputs"][key]
    missing = missed_ids(entry, key, targets, predictions)
    missed_in_crop = []
    for row in targets:
        box = xyxy(row["xyxy"])
        if collides(box, crop) and focus_id(row, missing) and (not focus_gt or focus_id(row, focus_gt)):
            draw_box(axis, box, "fn", True)
            missed_in_crop.append(str(row["id"]))
    selected_ids = focus_tracks.get(key, set())
    visible = []
    for row in predictions:
        box = xyxy(row["xyxy"])
        if not collides(box, crop):
            continue
        is_focus = (focus_id(row, selected_ids) or str(row.get("matched_gt")) in focus_gt or
                    not (focus_tracks or focus_gt) or (key == "native" and not focus_gt))
        visible.append((is_focus, box, row))
    track_notes, stages = [], []
    for selected, box, row in sorted(visible, key=lambda value: value[0]):
        status = parse_status(row)
        draw_box(axis, box, status, selected)
        if selected:
            track_notes.append(display_track(row, status))
            if row.get("stage"):
                stages.append(row["stage"])
    for event in entry.get("events", []):
        if not isinstance(event, dict) or event.get("method") != key or not event.get("xyxy"):
            continue
        box = xyxy(event["xyxy"])
        if collides(box, crop):
            draw_box(axis, box, "candidate", True)
    if missed_in_crop:
        stages.append("FN GT " + ", ".join(missed_in_crop[:4]))
    if not track_notes:
        track_notes.append("No focus output" if visible else "No output in crop")
    panel_caption(axis, " / ".join(track_notes), " · ".join(dict.fromkeys(stages)))


def find_font():
    names = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DengXian", "WenQuanYi Zen Hei", "Arial Unicode MS"):
        if name in names:
            return ["DejaVu Sans", name]
    return ["DejaVu Sans"]


def display_text(value, width, max_lines):
    lines = textwrap.wrap(str(value or ""), width=width, break_long_words=True, break_on_hyphens=False)
    return "\n".join(lines[:max_lines]) + ("…" if len(lines) > max_lines else "")


def event_text(entry, method_labels):
    lines = [entry["note"]] if entry.get("note") else []
    for event in entry.get("events", []):
        if not isinstance(event, dict):
            continue
        label = str(event.get("kind") or event.get("note") or "")
        method = method_labels.get(event.get("method"), event.get("method", ""))
        if label:
            lines.append(" ".join(value for value in (method, label) if value))
    return " · ".join(dict.fromkeys(lines))


def page_plot(case, entries, prepared, number, total):
    methods, images, crop, focus_gt, focus_tracks = prepared
    ncols, nrows = len(methods) + 2, len(entries)
    fig_width = 2.15 * ncols + 1.05
    fig_height = 2.33 * nrows + 1.85
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor=PALETTE["canvas"])
    top = 1 - 1.46 / fig_height
    bottom = 0.57 / fig_height
    layout = fig.add_gridspec(nrows, ncols, left=0.071, right=0.982, top=top, bottom=bottom,
                             wspace=0.10, hspace=0.31, width_ratios=[*[1] * (ncols - 1), 1.10])
    heading = f"{case['sequence']}  ·  {case.get('title') or case['id']}"
    fig.text(0.051, 1 - 0.25 / fig_height, display_text(heading, int(fig_width * 8), 1),
             fontsize=15, weight="bold", color=PALETTE["ink"], va="top")
    page_name = f"{number}/{total}"
    fig.text(0.982, 1 - 0.30 / fig_height, page_name, ha="right", va="top", color=PALETTE["muted"], fontsize=8)
    subheading = case.get("description", "")
    fig.text(0.051, 1 - 0.59 / fig_height, display_text(subheading, int(fig_width * 13.3), 2),
             fontsize=8.4, color=PALETTE["muted"], va="top", linespacing=1.25)
    labels = ("Ground truth", *(label for _, label in methods), "IR full frame\nIndependent sensor view")
    x1, y1, x2, y2 = crop
    extent = x1, x2, y2, y1
    for row_index, entry in enumerate(entries):
        rgb_path, ir_path = images[entry["frame"]]
        rgb, ir = read_pixels(rgb_path, crop), read_pixels(ir_path) if ir_path else None
        axes = [fig.add_subplot(layout[row_index, col]) for col in range(ncols)]
        for i, axis in enumerate(axes):
            panel(axis, ir if i == ncols - 1 else rgb, None if i == ncols - 1 else extent)
            if row_index == 0:
                axis.set_title(labels[i], fontsize=9, color=PALETTE["ink"], weight="bold", pad=7)
        plot_truth(axes[0], entry["gt"], crop, focus_gt)
        for axis, (key, _) in zip(axes[1:-1], methods):
            plot_tracks(axis, entry, key, crop, focus_gt, focus_tracks)
        event = event_text(entry, dict(methods))
        first = axes[0].get_position()
        fig.text(0.019, 0.5 * (first.y0 + first.y1), f"FRAME\n{entry['frame']:04d}", va="center",
                 fontsize=8.5, weight="bold", color=PALETTE["ink"], linespacing=1.35)
        if event:
            fig.text(first.x0, min(axis.get_position().y0 for axis in axes) - 0.35 / fig_height,
                     display_text(event, int(fig_width * 13.1), 1), fontsize=7, va="top", color=PALETTE["muted"])
    footer = (f"RGB crop {x2 - x1} × {y2 - y1} px. Track IDs are local to each method. "
              "Numbers beside track IDs are detector scores. FP/FN follow the supplied CLEAR assignments.")
    fig.text(0.051, 0.105 / fig_height, footer, fontsize=7, color=PALETTE["muted"], va="bottom")
    names = {"gt": "GT", "tp": "Matched track", "fp": "False positive", "fn": "Missed GT"}
    if any(isinstance(event, dict) and event.get("xyxy") for entry in entries for event in entry.get("events", [])):
        names["candidate"] = "Candidate observation"
    handles = [Line2D([0], [0], color=COLORS[status], linewidth=2, linestyle=line_style(status),
                      label=label, path_effects=[patheffects.Stroke(linewidth=2.8, foreground="#566471"), patheffects.Normal()])
               for status, label in names.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.045, 1 - 1.00 / fig_height),
               ncols=len(handles), fontsize=7.4, frameon=False, handlelength=1.6, columnspacing=1.6)
    return fig


def render(manifest_path, output, rows_per_page, dpi):
    data = json.loads(manifest_path.read_bytes())
    cases = data["cases"]
    require(cases and len({case["id"] for case in cases}) == len(cases), "Expected distinct case IDs")
    prepared = {case["id"]: prepare_case(case, manifest_path.parent) for case in cases}
    output.mkdir(parents=True, exist_ok=True)
    index, files = [], []
    groups = {}
    for case in cases:
        groups.setdefault(case["sequence"], []).append(case)
    options = {"font.family": find_font(), "pdf.fonttype": 42, "savefig.dpi": dpi}
    with plt.rc_context(options):
        for sequence, group in groups.items():
            pdf_name = f"{sequence}_case_cards.pdf"
            files.append(pdf_name)
            page_in_pdf = 0
            with PdfPages(output / pdf_name, metadata={"Title": f"{sequence} RGB and IR tracking cases"}) as pdf:
                for case in group:
                    frames = sorted(case["frames"], key=lambda entry: entry["frame"])
                    pages = [frames[start:start + rows_per_page] for start in range(0, len(frames), rows_per_page)]
                    for number, entries in enumerate(pages, 1):
                        page_in_pdf += 1
                        png_name = f"{case['id']}_p{number:02d}.png"
                        fig = page_plot(case, entries, prepared[case["id"]], number, len(pages))
                        pdf.savefig(fig, dpi=dpi)
                        fig.savefig(output / png_name, dpi=dpi)
                        plt.close(fig)
                        files.append(png_name)
                        frame_list = ", ".join(str(entry["frame"]) for entry in entries)
                        index.append({"sequence": sequence, "case": case["id"], "title": case.get("title", case["id"]),
                                      "pdf": pdf_name, "pdf_page": page_in_pdf, "png": png_name, "frames": frame_list,
                                      "rgb_crop_xyxy": ",".join(map(str, prepared[case["id"]][2]))})
    with (output / "page_index.csv").open("w", encoding="utf-8", newline="") as stream:
        names = list(index[0])
        writer = csv.DictWriter(stream, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(index)
    lines = ["# R7 逐帧图卡索引", "", "每行使用同一 RGB 裁剪区域对照全部方法。IR 保留对应帧的完整传感器视野。", "",
             "| 序列 | 案例 | 帧号 | PDF 页 | PNG |", "| --- | --- | --- | --- | --- |"]
    for row in index:
        title = str(row["title"]).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {row['sequence']} | {title} | {row['frames']} | [{row['pdf_page']}]({row['pdf']}#page={row['pdf_page']}) "
                     f"| [查看图卡]({row['png']}) |")
    (output / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    files.extend(("INDEX.md", "page_index.csv"))
    provenance = {"schema": "r7_f9_renderer_v1", "source_manifest_sha256": sha256_file(manifest_path),
                  "renderer_sha256": sha256_file(Path(__file__)), "rows_per_page": rows_per_page, "dpi": dpi,
                  "pages": len(index), "sequences": len(groups), "rgb_reference": True, "ir_overlay": False,
                  "output_sha256": {name: sha256_file(output / name) for name in files}}
    (output / "render_manifest.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8", newline="\n")
    return output / "INDEX.md"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, required=True, help="Local R7 case evidence JSON")
    cli.add_argument("--output", type=Path, required=True, help="Local PDF, PNG, and case index directory")
    cli.add_argument("--rows-per-page", type=int, choices=range(1, 6), default=3)
    cli.add_argument("--dpi", type=int, choices=range(150, 601), default=300, metavar="150-600")
    args = cli.parse_args()
    print(render(args.manifest.resolve(), args.output.resolve(), args.rows_per_page, args.dpi))


if __name__ == "__main__":
    main()
