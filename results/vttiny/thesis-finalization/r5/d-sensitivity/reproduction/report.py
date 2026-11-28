"""Summarize paired R5-D deltas and render F7 from official TrackEval results."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path


BASE = "BG_R_low10"
ARMS = (BASE, "BG_R_low075", "BG_R_low05", "Final")
ARMS_LABELS = dict(zip(ARMS, ("0.10", "0.075", "0.05", "W0（0.10）")))
COMBINED = "COMBINED_SEQ"
METRICS = ("HOTA", "IDF1", "FP", "FN", "IDSW")
COUNTS = ("FP", "FN", "IDSW")
PERCENT = ("HOTA", "IDF1", "MOTA")
SUMMARY_METRICS = (*METRICS, "MOTA")
LARGEST = "DJI_0327_3"
W_CASES = {LARGEST, "DJI_0339_2", "DJI_0181_3"}
NAMED_CASES = W_CASES | {"DJI_0109_1", "DJI_0173_2", "DJI_0030_2"}
SCOPES = {
    "full": ("完整 30 段", set()),
    "exclude_largest_gt": ("剔除 DJI_0327_3", {LARGEST}),
    "exclude_named_cases": ("剔除 6 段具名案例", NAMED_CASES),
    "exclude_w_cases": ("剔除 3 段 W 案例", W_CASES),
}
TOLERANCE = 1e-9
SOURCE_KINDS = ("leave_one_source_video", "leave_one_group", "leave_one_source")
CAPTION = (
    "F7. Paired per-sequence differences against BG_R with a low-score threshold of 0.10. "
    "W0 uses the same native threshold. The cells show raw arm minus baseline values. "
    "Teal indicates improvements and purple indicates regressions. "
    "Positive HOTA or IDF1 and negative FP, FN or IDSW are improvements. "
    "HOTA and IDF1 share one percentage-point color scale. Each count metric uses its own "
    "symmetric count scale, shared across all three arms, with an explicit zero midpoint."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def json_write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_values(row, where):
    for metric in SUMMARY_METRICS:
        value = row[metric]
        if metric in COUNTS:
            require(type(value) is int and value >= 0, f"Invalid {metric} count at {where}")
        else:
            require(type(value) in (int, float) and math.isfinite(value), f"Invalid {metric} at {where}")


def load_metrics(path):
    record = json.loads(path.read_bytes())
    require(record["status"] == "PASS" and record["modality_reference"] == "rgb" and record["split"] == "test",
            "Expected the validated RGB-reference official test R5-B results")
    rows = {}
    for row in record["results"]:
        key = row["tracker"], row["sequence"]
        require(key not in rows, f"Duplicate metric row {key}")
        validate_values(row, key)
        rows[key] = row
    sequences = {sequence for arm, sequence in rows if arm == BASE and sequence != COMBINED}
    require(len(sequences) == 30 and NAMED_CASES <= sequences, "Unexpected R5-D sequences")
    require(set(rows) == {(arm, seq) for arm in ARMS for seq in sequences | {COMBINED}},
            "Expected the same 30 sequences and one COMBINED_SEQ in each of the four arms")
    return rows, sequences


def load_sensitivity(path, rows, sequences):
    record = json.loads(path.read_bytes())
    require(record["schema"] == "r5d_sensitivity_v1" and record["status"] == "COMPLETE"
            and record["reference"] == BASE and record["predictions_reused"] is True,
            "Expected a completed R5-D receipt from the frozen R5-B predictions")
    require(set(record["direct_parity"]) == set(SCOPES) - {"full"}, "Missing independent TrackEval checks for exclusions")
    gt_counts = record["gt_by_sequence"]
    require(set(gt_counts) == sequences and all(type(count) is int and count >= 0 for count in gt_counts.values())
            and sum(gt_counts.values()) == 179772 and max(gt_counts, key=gt_counts.get) == LARGEST,
            "Invalid official GT counts in R5-D receipt")
    grouping = record["grouping"]
    mapping = grouping.get("mapping", {}) if grouping["status"] == "VERIFIED" else {}
    if grouping["status"] == "VERIFIED":
        require(set(mapping) == sequences and all(isinstance(value, str) and value for value in mapping.values()),
                "Verified grouping must map every evaluated sequence")
    else:
        require(grouping["status"] == "UNVERIFIED", "Invalid source grouping status")
    expected = {name: excluded for name, (_, excluded) in SCOPES.items()}
    expected.update({f"leave_one_{seq}": {seq} for seq in sequences})
    scenarios = {}
    group_exclusions = []
    for scenario in record["scenarios"]:
        name = scenario["name"]
        excluded = set(scenario["excluded_sequences"])
        retained = set(scenario["included_sequences"])
        require(name not in scenarios and excluded <= sequences and retained == sequences - excluded,
                f"Unexpected scenario coverage or duplicate {name}")
        require(len(scenario["included_sequences"]) == len(retained)
                and len(scenario["excluded_sequences"]) == len(excluded), f"Duplicate sequence in {name}")
        require(type(scenario["input_frames"]) is int and scenario["input_frames"] > 0,
                f"Missing frame coverage for {name}")
        if name in expected:
            require(expected[name] == excluded, f"Wrong excluded sequence(s) for {name}")
            if name.startswith("leave_one_"):
                require(scenario["kind"] == "leave_one_sequence", f"Invalid leave-one-sequence kind at {name}")
        else:
            require(bool(mapping) and scenario["kind"] in SOURCE_KINDS,
                    f"Unexpected scenario {name}")
            group_exclusions.append(frozenset(excluded))
        require(set(scenario["metrics"]) == set(ARMS), f"Unexpected tracker arms in {name}")
        require(scenario["gt_instances"] == sum(gt_counts[seq] for seq in retained), f"GT count does not reconcile for {name}")
        for arm, values in scenario["metrics"].items():
            validate_values(values, (name, arm))
            require(values["GT_Dets"] == scenario["gt_instances"] and values["input_frames"] == scenario["input_frames"],
                    f"Arm coverage disagrees with scenario coverage ({name}/{arm})")
            for metric in COUNTS:
                require(values[metric] == sum(rows[arm, seq][metric] for seq in retained),
                        f"Count does not reconcile to the same sequence subset ({name}/{arm}/{metric})")
            if name == "full":
                for metric in PERCENT:
                    require(math.isclose(values[metric], rows[arm, COMBINED][metric], rel_tol=0, abs_tol=TOLERANCE),
                            f"Full official aggregation disagrees with R5-B COMBINED_SEQ ({arm}/{metric})")
        scenarios[name] = scenario
    require(set(expected) <= set(scenarios), "Missing predefined sensitivity scenarios")
    if mapping:
        groups = {frozenset(seq for seq in sequences if mapping[seq] == group) for group in set(mapping.values())}
        require(set(group_exclusions) == groups and len(group_exclusions) == len(groups),
                "Verified source groups must each have exactly one leave-one-source scenario")
    full_frames = scenarios["full"]["input_frames"]
    require(full_frames == 12590, "Unexpected full input frame count")
    lengths = {seq: full_frames - scenarios[f"leave_one_{seq}"]["input_frames"] for seq in sequences}
    require(lengths == record["sequences"] and all(length > 0 for length in lengths.values()) and sum(lengths.values()) == full_frames,
            "Leave-one input frame counts do not reconcile")
    for name, scenario in scenarios.items():
        require(scenario["input_frames"] == sum(lengths[seq] for seq in scenario["included_sequences"]),
                f"Input frames do not reconcile for {name}")
    return scenarios, mapping, record["source_commit"], record["trackeval_commit"]


def difference(value, reference, metric):
    delta = value - reference
    return 0.0 if metric not in COUNTS and abs(delta) <= TOLERANCE else delta


def direction(delta, metric):
    if delta == 0:
        return "unchanged"
    return "beneficial" if (delta < 0) == (metric in COUNTS) else "unfavorable"


def paired_table(rows, sequences, mapping):
    pairs = []
    for seq in sorted(sequences, key=lambda seq: (mapping.get(seq, ""), seq)):
        for arm in ARMS[1:]:
            for metric in METRICS:
                value, reference = rows[arm, seq][metric], rows[BASE, seq][metric]
                delta = difference(value, reference, metric)
                pairs.append({"sequence": seq, "verified_source_group": mapping.get(seq, ""),
                              "arm": arm, "reference_arm": BASE, "metric": metric,
                              "unit": "count" if metric in COUNTS else "percentage_point",
                              "value": value, "reference": reference, "delta": delta,
                              "direction": direction(delta, metric)})
    return pairs


def sensitivity_table(scenarios):
    rows = []
    for scenario in scenarios.values():
        for arm in ARMS:
            reference = scenario["metrics"][BASE]
            values = scenario["metrics"][arm]
            rows.append({"scenario": scenario["name"], "kind": scenario["kind"], "arm": arm,
                         "reference_arm": BASE, "sequence_count": len(scenario["included_sequences"]),
                         "input_frames": scenario["input_frames"],
                         "gt_instances": scenario["gt_instances"],
                         "included_sequences": "|".join(sorted(scenario["included_sequences"])),
                         "excluded_sequences": "|".join(sorted(scenario["excluded_sequences"])),
                         **{metric: values[metric] for metric in SUMMARY_METRICS},
                         **{f"delta_{metric}": difference(values[metric], reference[metric], metric)
                            for metric in SUMMARY_METRICS}})
    return rows


def distribution_tables(pairs, pooled):
    signs, ranks = [], []
    for arm in ARMS[1:]:
        for metric in METRICS:
            relevant = [row for row in pairs if row["arm"] == arm and row["metric"] == metric]
            combined = pooled[arm, f"delta_{metric}"]
            frequencies = {}
            for label in ("beneficial", "unfavorable", "unchanged"):
                subset = [row for row in relevant if row["direction"] == label]
                frequencies[label] = len(subset)
                if label == "unchanged":
                    continue
                ordered = sorted(subset, key=lambda row: (-abs(row["delta"]), row["sequence"]))
                for rank, row in enumerate(ordered[:3], start=1):
                    fraction = row["delta"] / combined if metric in COUNTS and combined else ""
                    ranks.append({**row, "rank_within_direction": rank,
                                  "pooled_delta": combined, "fraction_of_pooled_count_delta": fraction})
            signs.append({"arm": arm, "reference_arm": BASE, "metric": metric, **frequencies,
                          "pooled_delta": combined})
    return signs, ranks


def render_figure(source, output, dpi):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    with source.open(encoding="utf-8", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    sequence_groups = {row["sequence"]: row["verified_source_group"] for row in pairs}
    sequences = list(sequence_groups)
    groups = list(dict.fromkeys(sequence_groups.values()))
    group_labels = {group: f"S{i}" for i, group in enumerate(groups, 1) if group}
    values = {(row["sequence"], row["arm"], row["metric"]): float(row["delta"]) for row in pairs}
    max_abs = {metric: max(abs(value) for (*_, key), value in values.items() if key == metric) for metric in METRICS}
    shared_percent = max(1, math.ceil(max(max_abs[metric] for metric in METRICS if metric not in COUNTS)))
    limits = {metric: max(1, math.ceil(max_abs[metric])) if metric in COUNTS else shared_percent
              for metric in METRICS}
    norm = {metric: TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit) for metric, limit in limits.items()}
    cmap = LinearSegmentedColormap.from_list("paired", ["#A0386A", "#F3F5F8", "#007D67"])
    backgrounds = {"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#D9DEE6",
                   "svg.fonttype": "none", "pdf.fonttype": 42}
    with plt.rc_context(backgrounds):
        fig, axes = plt.subplots(1, 15, figsize=(13.6, 12.4), sharey=True,
                                 gridspec_kw={"wspace": 0.12})
        fig.subplots_adjust(left=0.13, right=0.98, top=0.87, bottom=0.085)
        title_labels = ("Native threshold 0.075", "Native threshold 0.05", "W0 with native threshold 0.10")
        for index, arm in enumerate(ARMS[1:]):
            for j, metric in enumerate(METRICS):
                axis = axes[index * len(METRICS) + j]
                raw = [values[seq, arm, metric] for seq in sequences]
                improvement = [-value if metric in COUNTS else value for value in raw]
                edges = [y - 0.5 for y in range(len(sequences) + 1)]
                axis.pcolormesh([-0.5, 0.5], edges, [[value] for value in improvement], cmap=cmap, norm=norm[metric])
                axis.set_ylim(edges[-1], edges[0])
                axis.set_xticks([])
                axis.tick_params(axis="y", left=False, labelleft=axis is axes[0], pad=6)
                unit = "counts" if metric in COUNTS else "pp"
                axis.set_title(f"{metric}\n±{limits[metric]} {unit}", fontsize=8.3, pad=7)
                for y, value in enumerate(raw):
                    label = "0" if not value else f"{value:+.0f}" if metric in COUNTS else f"{value:+.2f}"
                    if value and label in {"+0.00", "-0.00"}:
                        label = f"{value:+.3f}"
                    color = "white" if abs(improvement[y]) >= limits[metric] * 0.72 else "#273444"
                    axis.text(0, y, label, ha="center", va="center", fontsize=6.6, color=color)
                    if y and sequence_groups[sequences[y - 1]] != sequence_groups[sequences[y]]:
                        axis.axhline(y - 0.5, color="#273444", linewidth=0.75)
            left = axes[index * len(METRICS)].get_position().x0
            right = axes[(index + 1) * len(METRICS) - 1].get_position().x1
            fig.text((left + right) / 2, 0.917, title_labels[index], ha="center", va="center",
                     fontsize=11, weight="bold", color="#273444")
        ylabels = [f"{group_labels[sequence_groups[seq]]}  {seq}" if group_labels else seq for seq in sequences]
        axes[0].set_yticks(range(len(sequences)), ylabels)
        fig.suptitle("Paired changes by sequence on VT-Tiny-MOT", fontsize=16, y=0.975, weight="bold")
        group_note = "Source groups use independently verified mappings." if group_labels else "Sequences shown individually."
        fig.text(0.13, 0.055, "Reference: BG_R at native low-score threshold 0.10. " + group_note,
                 fontsize=8.4, color="#273444")
        fig.text(0.13, 0.036, "Purple = worse     Gray = zero     Teal = better     pp = percentage points",
                 fontsize=8.4, color="#273444")
        for extension in ("svg", "pdf", "png"):
            fig.savefig(output / f"f7_paired_delta_heatmap.{extension}", dpi=dpi)
        plt.close(fig)
    return limits


def pretty(delta, metric):
    if not delta:
        return "0"
    if metric in COUNTS:
        return f"{delta:+d}"
    return f"{delta:+.3f}" if abs(delta) >= 0.0005 else f"{delta:+.3g}"


def spread_lines(pairs, pooled):
    lines = []
    for arm in ARMS[1:]:
        focus = {row["metric"]: row["delta"] for row in pairs if row["sequence"] == LARGEST and row["arm"] == arm}
        net = pooled[arm, "delta_FN"]
        if net:
            lines.append(f"- {ARMS_LABELS[arm]} 在 {LARGEST} 上的 ΔFN 为 {focus['FN']:+d}，"
                         f"占该组全量净 ΔFN 的 {focus['FN'] / net:.1%}。"
                         f"同段 ΔFP 为 {focus['FP']:+d}，ΔIDSW 为 {focus['IDSW']:+d}。")
    final_reductions = sorted((row["delta"] for row in pairs if row["arm"] == "Final"
                               and row["metric"] == "FN" and row["delta"] < 0))
    if len(final_reductions) >= 3 and pooled["Final", "delta_FN"] < 0:
        top_three = sum(final_reductions[:3])
        lines.append(f"- W0 的前三段合计少 {abs(top_three):,d} 个漏检，占全量净少漏检的 "
                     f"{top_three / pooled['Final', 'delta_FN']:.1%}。")
    for metric in ("HOTA", "IDF1", "FP", "FN", "IDSW"):
        changed = [row for row in pairs if row["arm"] == "Final" and row["metric"] == metric and row["delta"]]
        if metric == "IDSW":
            lines.append("- W0 的换号变化为 " + "、".join(
                f"{r['sequence']} {pretty(r['delta'], metric)}" for r in changed) + "。")
        else:
            improved = sorted((row for row in changed if row["direction"] == "beneficial"),
                              key=lambda row: (-abs(row["delta"]), row["sequence"]))
            worsened = sorted((row for row in changed if row["direction"] == "unfavorable"),
                              key=lambda row: (-abs(row["delta"]), row["sequence"]))
            text = []
            for label, selection in (("改善", improved), ("回退", worsened)):
                if selection:
                    text.append(label + "较大的序列为 " + "、".join(
                        f"{r['sequence']} {pretty(r['delta'], metric)}" for r in selection[:3]))
            lines.append(f"- W0 的 {metric} " + "，".join(text) + "。")
    return lines


def scope_lines(by_scenario):
    lines = ["| 范围 | 序列 | 有效 GT | 方法 | HOTA | IDF1 | FP | FN | IDSW |",
             "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, (label, _) in SCOPES.items():
        for arm in ARMS:
            row = by_scenario[name, arm]
            values = [f"{row[m]:,d}" if m in COUNTS else f"{row[m]:.3f}" for m in METRICS]
            lines.append("| " + " | ".join([label, str(row["sequence_count"]), f"{row['gt_instances']:,d}",
                                            ARMS_LABELS[arm], *values]) + " |")
    lines.extend(["", "| 范围 | 三组 HOTA 从高到低 | 三组 IDF1 从高到低 | W0 减 0.075 的 FP / FN / IDSW | W0 减 0.05 的 FP / FN / IDSW |",
                  "| --- | --- | --- | --- | --- |"])
    for name, (label, _) in SCOPES.items():
        ranking = []
        for metric in ("HOTA", "IDF1"):
            order = sorted(ARMS[1:], key=lambda arm: -by_scenario[name, arm][metric])
            parts = [ARMS_LABELS[order[0]]]
            for previous, arm in zip(order, order[1:]):
                equal = abs(by_scenario[name, previous][metric] - by_scenario[name, arm][metric]) <= TOLERANCE
                parts.append((" = " if equal else " > ") + ARMS_LABELS[arm])
            ranking.append("".join(parts))
        deltas = []
        for arm in ARMS[1:3]:
            deltas.append(" / ".join(pretty(by_scenario[name, "Final"][metric] - by_scenario[name, arm][metric], metric)
                                      for metric in COUNTS))
        lines.append("| " + " | ".join([label, *ranking, *deltas]) + " |")
    return lines


def leave_one_lines(sensitivity, labels):
    lines = ["| 留一范围 | 方法 | 指标 | Δ最小值（排除项） | Δ最大值（排除项） | 有利 / 不利 / 不变 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for kind, title in labels.items():
        relevant = [row for row in sensitivity if row["kind"] in kind]
        if not relevant:
            continue
        for arm in ARMS[1:]:
            trials = [row for row in relevant if row["arm"] == arm]
            for metric in METRICS:
                key = f"delta_{metric}"
                low = min(trials, key=lambda row: (row[key], row["excluded_sequences"]))
                high = min(trials, key=lambda row: (-row[key], row["excluded_sequences"]))
                signs = [direction(row[key], metric) for row in trials]
                counts = " / ".join(str(signs.count(label)) for label in ("beneficial", "unfavorable", "unchanged"))
                ranges = [f"{pretty(row[key], metric)}（{row['excluded_sequences'].replace('|', '、')}）" for row in (low, high)]
                lines.append("| " + " | ".join([title, ARMS_LABELS[arm], metric, *ranges, counts]) + " |")
    return lines


def relative_leave_one_lines(sensitivity):
    index = {(row["scenario"], row["arm"]): row for row in sensitivity}
    names = [row["scenario"] for row in sensitivity if row["arm"] == "Final" and row["kind"] == "leave_one_sequence"]
    lines = ["| W0 对照 | HOTA | IDF1 | FP | FN | IDSW |", "| --- | --- | --- | --- | --- | --- |"]
    for arm in ARMS[1:3]:
        counts = []
        for metric in METRICS:
            signs = [direction(difference(index[name, "Final"][metric], index[name, arm][metric], metric), metric)
                     for name in names]
            counts.append(" / ".join(str(signs.count(label)) for label in ("beneficial", "unfavorable", "unchanged")))
        lines.append("| " + " | ".join([ARMS_LABELS[arm], *counts]) + " |")
    return lines


def markdown(pairs, signs, sensitivity, mapping):
    index = {(row["scenario"], row["arm"]): row for row in sensitivity}
    pooled = {(arm, f"delta_{metric}"): index["full", arm][f"delta_{metric}"]
              for arm in ARMS for metric in SUMMARY_METRICS}
    lines = ["# R5-D VT-Tiny-MOT 跨序列敏感性", "",
             "四组均沿用 R5-B 的固定检测和 RGB ReID 缓存。参考组为 `BG_R_low10`，比较 0.075、0.05，以及在原生阈值 0.10 启用 W0 的 `Final`。",
             "官方 30 段沿用本项目的开发集口径。删段和留一结果用于量化对序列构成的敏感性，无法支持独立测试和统计显著性结论。",
             ("母视频分组使用经独立核验的映射。" if mapping else
              "母视频映射尚未通过独立核验。本轮以单条序列留一检验敏感性。"),
             "", "## 逐序列增量与分布", "",
             "Δ 为比较组减参考组。HOTA、IDF1、MOTA 的 Δ 以百分点计，FP、FN、IDSW 的 Δ 以个数计。"
             "有利表示 HOTA 或 IDF1 增加，或 FP、FN、IDSW 减少。绝对差不超过 1e-9 个百分点记为零。",
             "", "| 方法 | ΔHOTA | ΔIDF1 | ΔMOTA | ΔFP | ΔFN | ΔIDSW |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in ARMS[1:]:
        lines.append("| " + " | ".join([ARMS_LABELS[arm], *(pretty(pooled[arm, f"delta_{metric}"], metric)
                      for metric in ("HOTA", "IDF1", "MOTA", *COUNTS))]) + " |")
    lines.extend(["", "| 方法 | HOTA | IDF1 | FP | FN | IDSW |", "| --- | --- | --- | --- | --- | --- |"])
    lookup = {(row["arm"], row["metric"]): row for row in signs}
    for arm in ARMS[1:]:
        frequencies = [" / ".join(str(lookup[arm, metric][label]) for label in ("beneficial", "unfavorable", "unchanged"))
                       for metric in METRICS]
        lines.append("| " + " | ".join([ARMS_LABELS[arm], *frequencies]) + " |")
    lines.extend(["", "表中序列数依次为有利、不利和不变。", "", "## 主要序列与计数贡献", ""])
    lines.extend(spread_lines(pairs, pooled))
    full_gt = index["full", BASE]["gt_instances"]
    largest_gt = full_gt - index["exclude_largest_gt", BASE]["gt_instances"]
    lines.extend(["", f"DJI_0327_3 有 {largest_gt:,d} 个有效 GT，占全量 {full_gt:,d} 个 GT 的 {largest_gt / full_gt:.1%}。",
                  "FP、FN、IDSW 可按序列加和复核。HOTA 和 IDF1 的序列变化只用于定位波动，整体指标须按官方协议重聚合。",
                  "具名案例集合包含 W 的 DJI_0327_3、DJI_0339_2、DJI_0181_3，以及 G 的 DJI_0109_1、DJI_0173_2、DJI_0030_2。", "",
                  "## 按评测范围重算", "",
                  "各子集使用 TrackEval COMBINED_SEQ 口径。HOTA 按各匹配阈值聚合检测和关联统计后计算，"
                  "IDF1 按身份计数汇总，MOTA 按 CLEAR 计数与 GT 总量汇总。三项具名排除均另用原轨迹和真值直接运行 TrackEval 复核。"
                  "完整四组和子集的绝对值、差值及组成见 `grouped_sensitivity.csv`。", ""])
    lines.extend(scope_lines(index))
    lines.extend(["", "## 留一敏感性", "",
                  "正向次数表示当前删段范围内相对参考组有利。同值极端列出按名称排序的第一项，完整结果见 CSV。", ""])
    lines.extend(leave_one_lines(sensitivity, {("leave_one_sequence",): "序列留一", SOURCE_KINDS: "母视频留一"}))
    lines.extend(["", "下表以两档低阈值分别作为对照，统计 W0 在 30 次序列留一中的有利、不利和不变次数。", ""])
    lines.extend(relative_leave_one_lines(sensitivity))
    lines.extend(["", "## F7 逐序列配对变化", "",
                  "各格显示比较组减参考组。蓝绿色表示有利，紫红色表示不利，浅灰表示零。HOTA、IDF1 共用百分点色标，"
                  "各计数指标使用零点居中的计数色标，同一列指标在三组间共用色标。图中显示值有取整，完整精度保留在 `paired_per_sequence.csv`。", "",
                  "图和数值源见 `f7_paired_delta_heatmap.{svg,pdf,png}` 与 `paired_per_sequence.csv`。", ""])
    return "\n".join(lines)


def write(metrics, sensitivity, output, dpi, source_commit=None):
    rows, sequences = load_metrics(metrics)
    scenarios, mapping, commit, trackeval_commit = load_sensitivity(sensitivity, rows, sequences)
    require(source_commit is None or source_commit == commit, "Source commit disagrees with the sensitivity receipt")
    pairs = paired_table(rows, sequences, mapping)
    sensitivities = sensitivity_table(scenarios)
    pooled = {(row["arm"], f"delta_{metric}"): row[f"delta_{metric}"]
              for row in sensitivities if row["scenario"] == "full" for metric in SUMMARY_METRICS}
    signs, ranks = distribution_tables(pairs, pooled)
    output.mkdir(parents=True, exist_ok=True)
    tables = {"paired_per_sequence.csv": pairs, "sign_distribution.csv": signs,
              "dominant_sequences.csv": ranks, "grouped_sensitivity.csv": sensitivities}
    for name, table in tables.items():
        csv_write(output / name, table)
    scales = render_figure(output / "paired_per_sequence.csv", output, dpi)
    report = output / "REPORT.md"
    report.write_text(markdown(pairs, signs, sensitivities, mapping), encoding="utf-8", newline="\n")
    figure_names = [f"f7_paired_delta_heatmap.{extension}" for extension in ("svg", "pdf", "png")]
    json_write(output / "figure_manifest.json", {
        "figure": "F7", "caption": CAPTION, "picture_hashes_sha256": {name: digest(output / name) for name in figure_names},
        "figure_data": "paired_per_sequence.csv", "figure_data_sha256": digest(output / "paired_per_sequence.csv"),
        "plot_parameters": {"dpi": dpi, "symmetric_limits": scales, "color_directions": {m: -1 if m in COUNTS else 1 for m in METRICS}},
        "generator_sha256": digest(Path(__file__)), "source_commit": commit, "trackeval_commit": trackeval_commit,
        "source_grouping": "VERIFIED" if mapping else "UNVERIFIED",
    })
    json_write(output / "manifest.json", {
        "schema": "r5d_paired_sequence_report_v1", "inputs_sha256": {"metrics": digest(metrics), "sensitivity": digest(sensitivity)},
        "outputs_sha256": {name: digest(output / name) for name in (*tables, "REPORT.md", "figure_manifest.json", *figure_names)},
        "generator_sha256": digest(Path(__file__)), "source_commit": commit, "trackeval_commit": trackeval_commit,
        "scenarios": list(scenarios), "sequences": len(sequences),
    })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True, help="Validated R5-B metrics/summary.json")
    parser.add_argument("--sensitivity", type=Path, required=True, help="Official R5-D sensitivity JSON")
    parser.add_argument("--output", type=Path, required=True, help="Directory for tables, report, and F7")
    parser.add_argument("--dpi", type=int, choices=range(300, 601), default=300, metavar="300-600", help="PNG resolution")
    parser.add_argument("--source-commit", help="Tracked experiment source commit to record in the manifests")
    args = parser.parse_args()
    print(write(args.metrics, args.sensitivity, args.output, args.dpi, args.source_commit))


if __name__ == "__main__":
    main()
