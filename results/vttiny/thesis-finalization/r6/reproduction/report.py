"""Build thesis table T4 and the optional CLEAR strata figure F8."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path


GT_INSTANCES = 179772
COMBINED = "COMBINED_SEQ"
METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "FP", "FN", "IDSW")
COUNTS = {"FP", "FN", "IDSW"}
REQUIRED_ARMS = {"native", "BG_R_low10", "BG_R_low075", "BG_R_low05", "Final", "bytetrack", "ocsort", "botsort_no_reid"}
VERIFIED_STATUSES = {"PASS", "COMPLETE", "EVALUATED", "REUSED_REEVALUATED"}
DIMENSION_LABELS = {"gt_size": "Equivalent ground-truth box side (px)", "reference_gap": "Reference match age (frames)",
                    "camera_reliability": "Camera reliability", "camera_motion": "Estimated camera displacement (px)"}
DIMENSION_LABELS_ZH = {"gt_size": "真值框等效边长", "reference_gap": "距参考组上次命中的帧数",
                      "camera_reliability": "相机补偿可靠性", "camera_motion": "相机位移代理"}
BUCKET_LABELS = {"lt8": "<8", "8_to_lt16": "8–<16", "16_to_lt32": "16–<32", "ge32": "≥32", "1_2": "1–2",
                 "3_5": "3–5", "6_10": "6–10", "11_30": "11–30", "gt30": ">30", "no_prior_hit": "No prior\nhit",
                 "annotation_interrupted": "GT\ninterrupted", "reliable": "Reliable", "unreliable": "Unreliable",
                 "insufficient_validation": "Low support", "first_frame": "First frame", "le1": "≤1",
                 "gt1_to4": ">1–4", "gt4": ">4", "unavailable": "Unavailable"}
F8_CAPTION = (
    "F8. Ground-truth support, CLEAR coverage and identity switches by target size, gap, and camera difficulty. "
    "Coverage is the fraction of eligible ground-truth instances matched under the archived CLEAR protocol. "
    "The figure reports CLEAR diagnostics and the exact sample supports. "
    "The report and figure source record the fixed bucket definitions."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def show(value):
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "是" if value else "否"
    return json.dumps(value, ensure_ascii=False, separators=(",", ": "))


def read(path):
    return json.loads(path.read_bytes())


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def load_benchmark(metrics_path, protocol_path):
    protocol = read(protocol_path)
    lengths, methods = protocol["lengths"], protocol["methods"]
    reference = protocol["reference_arm"]
    require(len(lengths) == 30 and all(type(count) is int and count > 0 for count in lengths.values())
            and sum(lengths.values()) == 12590 and COMBINED not in lengths, "Expected the official 30-sequence protocol")
    require(reference == "native" and REQUIRED_ARMS <= set(methods), "R6 benchmark method declarations are incomplete")
    require(bool(protocol["source_commit"]) and bool(protocol["trackeval_commit"]), "Missing source and TrackEval versions")
    for arm, meta in methods.items():
        missing = {"display_name", "source", "version", "parameters", "reid", "gmc", "status"} - set(meta)
        require(not missing, f"Missing method provenance for {arm}: {sorted(missing)}")
        if meta["status"] not in VERIFIED_STATUSES:
            require(bool(meta.get("reason")), f"Document the unresolved method {arm}")
    data = read(metrics_path)
    require((data["status"], data["modality_reference"], data["split"]) == ("PASS", "rgb", "test"),
            "Expected PASS TrackEval on the official test split in RGB coordinates")
    expected = {arm for arm, meta in methods.items() if meta["status"] in VERIFIED_STATUSES}
    rows = {}
    for result in data["results"]:
        key = (result["tracker"], result["sequence"])
        require(key not in rows and key[0] in expected, f"Unverified or duplicate official score row {key}")
        for metric in METRICS:
            value = result[metric]
            valid = type(value) is int and value >= 0 if metric in COUNTS else type(value) in (float, int) and math.isfinite(value)
            require(valid, f"Invalid {metric} value for {key}")
        rows[key] = result
    require(reference in expected and set(rows) == {(arm, seq) for arm in expected for seq in {*lengths, COMBINED}},
            "Expected all 30 sequences and COMBINED_SEQ for each evaluated arm")
    for arm in expected:
        pooled = rows[arm, COMBINED]
        for count in COUNTS:
            require(pooled[count] == sum(rows[arm, seq][count] for seq in lengths), f"Unreconciled {arm} {count}")
        expected_mota = (1 - sum(pooled[metric] for metric in COUNTS) / GT_INSTANCES) * 100
        require(math.isclose(pooled["MOTA"], expected_mota, rel_tol=0, abs_tol=1e-8),
                f"COMBINED_SEQ MOTA and frozen GT count disagree for {arm}")
    return protocol, rows


def comparison_table(protocol, rows):
    lengths, methods = protocol["lengths"], protocol["methods"]
    reference = protocol["reference_arm"]
    replay, detailed = [], []
    for arm, meta in methods.items():
        compared = (arm, COMBINED) in rows
        fields = {"arm": arm, "display_name": meta["display_name"], "source": show(meta["source"]),
                  "version": show(meta["version"]), "parameters": show(meta["parameters"]),
                  "reid": show(meta["reid"]), "gmc": show(meta["gmc"]), "status": meta["status"],
                  "reason": meta.get("reason", ""), "sequences": len(lengths) if compared else "",
                  "input_frames": sum(lengths.values()) if compared else ""}
        values = {metric: rows[arm, COMBINED][metric] if compared else "" for metric in METRICS}
        deltas = {f"delta_{metric}": values[metric] - rows[reference, COMBINED][metric] if compared else ""
                  for metric in METRICS}
        replay.append({**fields, **values, **deltas})
        if compared:
            for sequence, frame_count in lengths.items():
                current, baseline = rows[arm, sequence], rows[reference, sequence]
                detailed.append({"arm": arm, "sequence": sequence, "input_frames": frame_count,
                                 **{metric: current[metric] for metric in METRICS},
                                 **{f"delta_{metric}": current[metric] - baseline[metric] for metric in METRICS}})
    return replay, detailed


def load_strata(path, rows, lengths):
    data = read(path)
    definitions, buckets = data["definitions"], data["dimension_bucket_order"]
    metadata = data["metadata"]
    require(set(buckets) == DIMENSION_LABELS.keys() and set(definitions) >= set(buckets), "Missing F8 bucket definitions")
    require(metadata["sequences"] == lengths and metadata["gt_instances"] == GT_INSTANCES and
            metadata["input_frames"] == sum(lengths.values()), "F8 input scope differs from T4")
    for name, order in buckets.items():
        require(order and len(set(order)) == len(order), f"Duplicate or empty F8 bucket order: {name}")
    axes, arms = {}, set()
    for row in data["rows"]:
        arm, dimension, bucket = (row[field] for field in ("arm", "dimension", "bucket"))
        key = arm, dimension, bucket
        require((arm, COMBINED) in rows and dimension in buckets and bucket in buckets[dimension] and key not in axes,
                f"Unscored arm, unknown bucket, or duplicate strata row {key}")
        require(all(type(row[field]) is int and row[field] >= 0 for field in ("gt_support", "tp", "fn", "idsw")),
                f"Invalid CLEAR counts at {key}")
        require(row["tp"] + row["fn"] == row["gt_support"] and row["idsw"] <= row["tp"],
                f"Unreconciled F8 support at {key}")
        coverage = row["tp"] / row["gt_support"] if row["gt_support"] else None
        given = row.get("coverage", coverage)
        equals = given is None if coverage is None else type(given) in (float, int) and math.isclose(given, coverage, abs_tol=1e-10)
        require(equals, f"F8 coverage does not equal tp/gt_support (fractional units) at {key}")
        axes[key] = dict(row, coverage=coverage)
        arms.add(arm)
    require(bool(arms) and set(axes) == {(arm, dimension, bucket) for arm in arms for dimension, order in buckets.items()
                                         for bucket in order}, "Missing arm/bucket data in the F8 input")
    require(metadata["reference"] in arms and metadata["gap_reference"] in arms, "F8 reference arm missing")
    for dimension in buckets:
        for bucket in buckets[dimension]:
            support = {axes[arm, dimension, bucket]["gt_support"] for arm in arms}
            require(len(support) == 1, f"Unpaired GT support in F8 {dimension}/{bucket}")
        for arm in arms:
            results = [axes[arm, dimension, bucket] for bucket in buckets[dimension]]
            summary = rows[arm, COMBINED]
            require(sum(row["gt_support"] for row in results) == GT_INSTANCES and
                    sum(row["fn"] for row in results) == summary["FN"] and sum(row["idsw"] for row in results) == summary["IDSW"],
                    f"Strata do not reconcile to official CLEAR {arm}/{dimension}")
    details = data["per_sequence"]
    detail_index = {(r["sequence"], r["arm"], r["dimension"], r["bucket"]): r for r in details}
    require(len(detail_index) == len(details) and detail_index.keys() == {(s, *key) for s in lengths for key in axes},
            "Incomplete per-sequence F8 support")
    for key, pooled in axes.items():
        for counter in (name for name, value in pooled.items() if type(value) is int):
            require(sum(detail_index[seq, *key][counter] for seq in lengths) == pooled[counter],
                    f"Per-sequence F8 totals differ from aggregate for {key}/{counter}")
    return axes, arms, buckets, definitions, metadata, details


def render_f8(axes, arms, dimensions, methods, output, dpi):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    options = {"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42}
    color = {"native": "#545B68", "BG_R_low05": "#008268", "Final": "#A0386A"}
    fallback = ("#0072B2", "#A75618", "#3B7590", "#8C7105", "#6F46A0", "#34A5B7", "#876B5E")
    markers = ("s", "o", "^", "D", "P", "X", "v", "<", ">", "h")
    with plt.rc_context(options):
        fig, charts = plt.subplots(len(dimensions), 2, figsize=(11.5, 2.7 * len(dimensions) + 1.8), squeeze=False)
        legend = []
        for axis_number, (dimension, buckets) in enumerate(dimensions.items()):
            labels = []
            for bucket in buckets:
                support = axes[arms[0], dimension, bucket]["gt_support"]
                label = BUCKET_LABELS.get(bucket, bucket)
                gap_padding = "\n" if dimension == "reference_gap" and "\n" not in label else ""
                labels.append(f"{label}{gap_padding}\nn={support:,}")
            covered, switched = charts[axis_number]
            for i, arm in enumerate(arms):
                values = [axes[arm, dimension, bucket] for bucket in buckets]
                c, marker = color.get(arm, fallback[i % len(fallback)]), markers[i % len(markers)]
                x = [j + 0.65 * ((i + 0.5) / len(arms) - 0.5) for j in range(len(buckets))]
                for chart, ys in ((covered, [None if r["coverage"] is None else r["coverage"] * 100 for r in values]),
                                  (switched, [r["idsw"] for r in values])):
                    observed = [(pos, val) for pos, val in zip(x, ys) if val is not None]
                    if observed:
                        chart.scatter(*zip(*observed), color=c, marker=marker, s=24, edgecolor="white", linewidth=0.4, zorder=2)
                if axis_number == 0:
                    label = methods[arm].get("figure_name", methods[arm]["display_name"])
                    if any(ord(ch) > 127 for ch in label):
                        label = arm
                    legend.append(Line2D([0], [0], color=c, marker=marker, linestyle="none", label=label))
            covered.set_ylabel("CLEAR coverage (%)")
            covered.set_ylim(-1, 101)
            switched.set_ylabel("CLEAR identity switches")
            switched.set_ylim(bottom=-0.5)
            for chart in (covered, switched):
                chart.set_xticks(range(len(buckets)), labels)
                chart.set_xlim(-0.53, len(buckets) - 0.47)
                chart.set_title(DIMENSION_LABELS.get(dimension, dimension.replace("_", " ").capitalize()))
                chart.spines[["top", "right"]].set_visible(False)
                chart.grid(axis="y", color="#D9DEE6", linewidth=0.65, zorder=0)
        fig.suptitle("CLEAR coverage and identity switches by tracking difficulty", fontsize=15, weight="bold", y=0.98)
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncols=min(6, len(arms)), frameon=False)
        fig.subplots_adjust(top=0.87, bottom=0.095, left=0.075, right=0.975, hspace=0.58, wspace=0.25)
        fig.text(0.075, 0.025, "n denotes the ground-truth support shared by all methods. Empty coverage is undefined.",
                 color="#273444")
        for extension in ("svg", "pdf", "png"):
            fig.savefig(output / f"f8_difficulty_strata.{extension}", dpi=dpi)
        plt.close(fig)


def markdown_cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def f8_focus(axes, reference, methods):
    lines = ["| 方法 | 分层 | 有效 GT | Δ覆盖率（百分点） | 新增命中 | 丢失命中 | Δ换号 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm in ("BG_R_low05", "Final"):
        for dimension, bucket in (("gt_size", "lt8"), ("reference_gap", "11_30"),
                                  ("camera_reliability", "unreliable"), ("camera_motion", "gt4")):
            if (arm, dimension, bucket) not in axes:
                continue
            row, ref = axes[arm, dimension, bucket], axes[reference, dimension, bucket]
            scope = DIMENSION_LABELS_ZH[dimension] + " " + BUCKET_LABELS[bucket]
            delta = "—" if row["coverage"] is None else f"{100 * (row['coverage'] - ref['coverage']):+.3f}"
            values = [methods[arm]["display_name"], scope, f"{row['gt_support']:,d}", delta,
                      str(row["gained"]), str(row["lost"]), f"{row['idsw'] - ref['idsw']:+d}"]
            lines.append("| " + " | ".join(markdown_cell(value) for value in values) + " |")
    return lines


def markdown(protocol, combined, strata=None):
    lines = ["# R6 VT-Tiny-MOT 横向比较", "",
             "各方法共用固定 RGB-T 检测导出、RGB 坐标、官方真值与 TrackEval。外观编码和相机补偿按各方法声明执行。"
             "官方测试集的 30 段、12,590 输入帧和 179,772 个有效 GT 已用于项目开发，表中结果沿用开发集评测口径。"]
    if protocol.get("reused_all"):
        lines.append("各组使用通过同协议核验的历史轨迹，由本轮 TrackEval 统一重新计分。")
    lines.extend(["",
             "## T4 全量跟踪指标", "",
             "所有分数均来自 `COMBINED_SEQ`。HOTA、DetA、AssA、IDF1、MOTA 为百分制，FP、FN、IDSW 为计数。", "",
             "| 方法 | ReID | GMC | HOTA | DetA | AssA | IDF1 | MOTA | FP | FN | IDSW |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    evaluated = {row["arm"]: row for row in combined if row["status"] in VERIFIED_STATUSES}
    for row in evaluated.values():
        values = [f"{row[metric]:,d}" if metric in COUNTS else f"{row[metric]:.3f}" for metric in METRICS]
        lines.append("| " + " | ".join([*(markdown_cell(row[k]) for k in ("display_name", "reid", "gmc")), *values]) + " |")
    best = []
    for metric in ("HOTA", "IDF1", "MOTA", "FP", "FN", "IDSW"):
        extreme = (min if metric in COUNTS else max)(row[metric] for row in evaluated.values())
        names = "、".join(row["display_name"] for row in evaluated.values() if math.isclose(row[metric], extreme, rel_tol=0, abs_tol=1e-9))
        value = f"{extreme:,d}" if metric in COUNTS else f"{extreme:.3f}"
        best.append(f"{metric} {names}（{value}）")
    lines.extend(["", "各指标表现最佳的已完成方法依次为 " + "、".join(best) + "。"])
    if "Final" in evaluated:
        final = evaluated["Final"]
        for peer in (protocol["reference_arm"], "BG_R_low05"):
            if peer not in evaluated:
                continue
            ref = evaluated[peer]
            values = [f"{metric} {final[metric] - ref[metric]:+d}" if metric in COUNTS else
                      f"{metric} {final[metric] - ref[metric]:+.3f} 个百分点" for metric in ("HOTA", "IDF1", "MOTA", "FP", "FN", "IDSW")]
            lines.append(f"Final 相对 {ref['display_name']} 的变化为 " + "、".join(values) + "。")
    lines.extend(["", "## 实现与参数来源", "",
                  "| 方法 | 实现来源 | 版本 | 参数来源或实际参数 | 状态 |", "| --- | --- | --- | --- | --- |"])
    for row in combined:
        status = row["status"] if not row["reason"] else f"{row['status']}（{row['reason']}）"
        lines.append("| " + " | ".join([*(markdown_cell(row[k]) for k in ("display_name", "source", "version", "parameters")),
                                       markdown_cell(status)]) + " |")
    if protocol.get("public_distribution_metadata"):
        lines.extend(["", f"归档的公开跟踪器运行时为 `{protocol['public_distribution_metadata']}`。"])
    lines.extend(["", "完整的 T4 数据与相对原始 BoT-SORT 的差值见 `t4_comparison.csv` 和 `t4_per_sequence.csv`。"])
    exclusions = protocol.get("optional_exclusions")
    if exclusions:
        lines.extend(["", "## 历史方法的评测范围", ""])
        for arm, reason in (exclusions.items() if isinstance(exclusions, dict) else
                            ((item["arm"], item["reason"]) for item in exclusions)):
            lines.append(f"- {arm}。{show(reason)}")
    if strata is None:
        lines.extend(["", "F8 分层统计尚待完成。"])
    else:
        axes, _, _, definitions, metadata, _ = strata
        lines.extend(["", "## F8 难度分层", "",
                      "图中覆盖率为 CLEAR 匹配命中数 / 有效 GT 支持数，身份事件为 CLEAR 换号计数。"
                      "每个分桶共用相同的 GT 帧和全量匹配口径。换号按同一方法内上一次成功匹配的 ID 判定。", ""])
        for dimension, definition in definitions.items():
            lines.append(f"- {DIMENSION_LABELS_ZH.get(dimension, dimension)}。{show(definition)}")
        reference = metadata["reference"]
        methods = protocol["methods"]
        lines.extend(["", f"下表以 {methods[reference]['display_name']} 为参考，比较代表性困难分桶。", ""])
        lines.extend(f8_focus(axes, reference, methods))
        lines.extend(["", "F8 数值源见 `f8_difficulty_strata.csv`，逐序列支持和计数见 `f8_per_sequence.csv`。"])
    return "\n".join(lines) + "\n"


def write(metrics_path, protocol_path, strata_path, output, dpi):
    protocol, rows = load_benchmark(metrics_path, protocol_path)
    combined, detailed = comparison_table(protocol, rows)
    strata = load_strata(strata_path, rows, protocol["lengths"]) if strata_path else None
    output.mkdir(parents=True, exist_ok=True)
    tables = {"t4_comparison.csv": combined, "t4_per_sequence.csv": detailed}
    outputs = [*tables, "REPORT.md"]
    for name, data in tables.items():
        write_csv(output / name, data)
    inputs = {"metrics": digest(metrics_path), "protocol": digest(protocol_path)}
    manifest = {"schema": "r6_report_v1", "inputs_sha256": inputs, "generator_sha256": digest(Path(__file__)),
                "source_commit": protocol["source_commit"], "trackeval_commit": protocol["trackeval_commit"]}
    if strata is not None:
        axes, available, dimensions, definitions, metadata, details = strata
        arms = tuple(arm for arm in protocol["methods"] if arm in available)
        figure_data = "f8_difficulty_strata.csv"
        source = [axes[arm, dimension, bucket] for dimension, buckets in dimensions.items()
                  for bucket in buckets for arm in arms]
        write_csv(output / figure_data, source)
        write_csv(output / "f8_per_sequence.csv", details)
        render_f8(axes, arms, dimensions, protocol["methods"], output, dpi)
        figures = [f"f8_difficulty_strata.{extension}" for extension in ("svg", "pdf", "png")]
        inputs["strata"] = digest(strata_path)
        write_json(output / "figure_manifest.json", {**manifest, "figure": "F8", "caption": F8_CAPTION, "dpi": dpi,
                   "figure_data": figure_data, "figure_data_sha256": digest(output / figure_data),
                   "definition": definitions, "metadata": metadata, "figure_sha256": {name: digest(output / name) for name in figures}})
        outputs.extend([figure_data, "f8_per_sequence.csv", "figure_manifest.json", *figures])
    (output / "REPORT.md").write_text(markdown(protocol, combined, strata), encoding="utf-8", newline="\n")
    write_json(output / "manifest.json", {**manifest, "output_sha256": {name: digest(output / name) for name in outputs}})
    return output / "REPORT.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True, help="Official R6 TrackEval summary.json")
    parser.add_argument("--protocol", type=Path, required=True, help="Frozen R6 benchmark and method provenance")
    parser.add_argument("--strata", type=Path, help="Optional F8 CLEAR statistics")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for T4, F8, and REPORT.md")
    parser.add_argument("--dpi", type=int, choices=range(300, 601), default=300, metavar="300-600", help="PNG resolution")
    args = parser.parse_args()
    print(write(args.metrics, args.protocol, args.strata, args.output, args.dpi))


if __name__ == "__main__":
    main()
