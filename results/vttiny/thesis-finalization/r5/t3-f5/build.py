"""Build thesis table T3 and figure F5 from verified combined TrackEval rows."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path


METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "FP", "FN", "IDSW")
COUNTS = ("FP", "FN", "IDSW")
HISTORY = (
    ("native", "原始 BoT-SORT", 0, "SOF", 0, 0, 0, 0),
    ("B_early_moderate", "仅 B", 1, "SOF", 0, 0, 0, 0),
    ("dual_low", "仅自适应 GMC＋低分双重确认", 0, "SOF/identity/LightGlue", 1, 1, 0, 0),
    ("B_skip_only", "B＋仅跳过不可靠补偿", 1, "SOF/identity", 0, 0, 0, 0),
    ("B_adaptive_no_dual_low", "B＋完整自适应 GMC，关闭低分双重确认", 1, "SOF/identity/LightGlue", 1, 0, 0, 0),
    ("B_early_moderate_dual_low", "B＋完整自适应 GMC＋低分双重确认", 1, "SOF/identity/LightGlue", 1, 1, 0, 0),
    ("evidence_both", "B＋G 加长间隔重连保护 R", 1, "SOF/identity/LightGlue", 1, 1, 1, 0),
)
R_PAIRS = (("BG_core", "BG_R_low10", 0), ("BG_core_W", "Final", 1))
TRANSITIONS = (
    ("skip_unreliable", "允许跳过不可靠补偿", "B_early_moderate", "B_skip_only"),
    ("allow_lightglue", "在跳过对照上允许 LightGlue 重估", "B_skip_only", "B_adaptive_no_dual_low"),
    ("dual_low", "在完整自适应 GMC 上加入低分双重确认", "B_adaptive_no_dual_low", "B_early_moderate_dual_low"),
)
FACTOR_SETTINGS = {
    "N": (0, 0, 0), "B": (1, 0, 0), "G": (0, 1, 0), "W": (0, 0, 1),
    "BG_core": (1, 1, 0), "BW": (1, 0, 1), "GW": (0, 1, 1), "BG_core_W": (1, 1, 1),
}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, field):
    result = {row[field]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Repeated {field} in comparison source")
    return result


def metric_row(row):
    result = {key: int(row[key]) if key in COUNTS else float(row[key]) for key in METRICS}
    if any(not math.isfinite(value) for value in result.values()):
        raise ValueError("Nonfinite official metric")
    return result


def delta(first, second):
    return {f"delta_{key}": second[key] - first[key] for key in METRICS}


def csv_output(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_inputs(args):
    history = {key: metric_row(row) for key, row in index(read_rows(args.round3), "tracker").items()}
    factor_rows = index(read_rows(args.factorial), "arm")
    threshold_rows = index(read_rows(args.threshold), "arm")
    if set(history) != {row[0] for row in HISTORY} or set(factor_rows) != set(FACTOR_SETTINGS):
        raise ValueError("Expected the frozen seven round3 arms and eight R5-A arms")
    for name, row in factor_rows.items():
        if row["sequence"] != "COMBINED_SEQ" or tuple(int(row[key]) for key in "BGW") != FACTOR_SETTINGS[name]:
            raise ValueError(f"R5-A factor definition differs: {name}")
    for name, enabled in (("BG_R_low10", 0), ("Final", 1)):
        row = threshold_rows[name]
        if row["sequence"] != "COMBINED_SEQ" or float(row["track_low_thresh"]) != .1 or int(row["W0"]) != enabled:
            raise ValueError(f"R5-B R contrast does not keep its native threshold and W setting: {name}")
    factorial = {key: metric_row(row) for key, row in factor_rows.items()}
    threshold = {key: metric_row(row) for key, row in threshold_rows.items()}
    parity = ((history, "native", factorial, "N"), (history, "B_early_moderate", factorial, "B"),
              (history, "dual_low", factorial, "G"), (history, "B_early_moderate_dual_low", factorial, "BG_core"),
              (history, "evidence_both", threshold, "BG_R_low10"))
    if any(before[key] != after[alias] for before, key, after, alias in parity):
        raise ValueError("Common historical and R5 COMBINED_SEQ results differ")
    conditional = []
    for row in read_rows(args.conditional):
        factor, first, second = (row[key] for key in ("factor", "reference", "arm"))
        if row["sequence"] != "COMBINED_SEQ" or factor not in "BGW":
            raise ValueError("Unexpected R5-A conditional comparison")
        position = "BGW".index(factor)
        old, new = FACTOR_SETTINGS[first], FACTOR_SETTINGS[second]
        changes = tuple(b - a for a, b in zip(old, new, strict=True))
        condition = " ".join(f"{name}={old[i]}" for i, name in enumerate("BGW") if i != position)
        if changes != tuple(int(i == position) for i in range(3)) or row["condition"] != condition:
            raise ValueError(f"R5-A comparison does not toggle only {factor}: {first}/{second}")
        measured = delta(factorial[first], factorial[second])
        if any(float(row[key]) != value for key, value in measured.items()):
            raise ValueError(f"R5-A comparison differs from official rows: {first}/{second}")
        conditional.append(dict(factor=factor, condition=condition, reference=first, arm=second, **measured))
    if len(conditional) != 12 or len({(row["factor"], row["condition"]) for row in conditional}) != 12:
        raise ValueError("Expected twelve distinct factorial effect rows")
    recovery = [dict(factor="R", condition=f"B=1 G=1 W={enabled}", reference=first, arm=second,
                     **delta(factorial[first], threshold[second])) for first, second, enabled in R_PAIRS]
    return history, factorial, threshold, conditional, recovery


def make_figure(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["svg.hashsalt"] = "vttiny-r5-f5-v1"
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MultipleLocator

    groups = ("B", "G", "W", "R")
    titles = {"B": "B  Lost-track recovery", "G": "G  Adaptive GMC + dual-low guard",
              "W": "W0  Weak-box continuation", "R": "R  Long-gap protection (separate)"}
    fields = (("HOTA", "#126985", "o", -.135), ("IDF1", "#975120", "D", .135))
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 7.6), gridspec_kw={"width_ratios": (3.7, 5.0, 3.0), "wspace": .08})
    fig.subplots_adjust(left=.067, right=.966, top=.89, bottom=.115)
    label, dot, numbers = axs
    fig.text(.066, .953, "Conditional effect of each tracker component", fontsize=18, weight="bold", color="#17212B")
    fig.text(.067, .917, "VT-Tiny-MOT · 30 sequences · paired differences from TrackEval COMBINED_SEQ", fontsize=10.5, color="#405265")
    for ax in axs:
        ax.set_ylim(17.3, -.9)
        ax.margins(y=0)
    label.axis("off")
    numbers.axis("off")
    dot.set_xlim(-.1, 1.72)
    dot.set_yticks([])
    dot.xaxis.set_major_locator(MultipleLocator(.25))
    dot.grid(axis="x", color="#DDE4EA", linewidth=.65)
    dot.axvline(0, color="#536477", linewidth=1, zorder=2)
    dot.spines[["top", "left", "right"]].set_visible(False)
    dot.spines["bottom"].set_color("#94A2AE")
    dot.tick_params(axis="x", labelsize=9, color="#94A2AE", pad=5)
    dot.set_xlabel("Change (percentage points)", fontsize=10.5)
    for i, field in enumerate(COUNTS):
        numbers.text(.16 + i * .34, -.44, f"Δ{field}", fontsize=10, weight="bold", ha="center", color="#283645")

    number = 0
    for factor in groups:
        if factor == "R":
            for ax in axs:
                ax.axhspan(number - .45, 17.3, color="#EDF1F5", zorder=0)
        for ax in axs:
            ax.axhline(number + .45, color="#A6B5C1", linewidth=.65, zorder=1)
        label.text(0, number, titles[factor], fontsize=10.3, weight="bold", color="#17212B")
        number += 1
        for row in (row for row in rows if row["factor"] == factor):
            condition = row["condition"].replace("W=", "W0=")
            first, second = (str(row[key]).replace("BG_core_W", "BG core + W0").replace("BG_core", "BG core")
                             .replace("BG_R_low10", "BG_R") for key in ("reference", "arm"))
            label.text(.01, number, condition, fontsize=9.2, color="#34475A", va="center")
            label.text(.51, number, f"{second} − {first}", fontsize=8.7, color="#17212B", va="center")
            for metric, color, marker, shift in fields:
                amount = row[f"delta_{metric}"]
                dot.plot([0, amount], [number + shift] * 2, color=color, linewidth=.85, alpha=.75, solid_capstyle="round")
                dot.plot(amount, number + shift, marker=marker, color=color, markeredgecolor="white", markeredgewidth=.4,
                         markersize=5.1, zorder=4)
            for i, field in enumerate(COUNTS):
                amount = row[f"delta_{field}"]
                numbers.text(.16 + i * .34, number, f"{amount:+,}" if amount else "0", fontsize=9.2,
                             color="#253747", ha="center", va="center")
            number += 1
    if number != 18:
        raise ValueError("F5 layout requires 12 factorial and 2 separate protection rows")
    for metric, color, marker, _ in fields:
        dot.plot([], [], color=color, marker=marker, linewidth=1, markersize=5.5, label=f"Δ{metric}")
    dot.legend(loc="upper right", frameon=False, ncol=2, bbox_to_anchor=(1.025, 1.077), fontsize=9, handlelength=1.3)
    fig.text(.067, .037, "Counts are comparison minus reference. Negative FP, FN and IDSW indicate fewer events.",
             fontsize=9, color="#405265")
    fig.savefig(output / "f5_conditional_effects.svg", metadata={"Date": None})
    fig.savefig(output / "f5_conditional_effects.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def display(value, metric, signed=False):
    return f"{value:+,}" if metric in COUNTS and signed else f"{value:,}" if metric in COUNTS else f"{value:+.4f}" if signed else f"{value:.4f}"


def render_readme(arms, contrasts):
    lines = ["# T3 相机补偿与长间隔保护消融", "",
             "Round 3 的七组均使用固定 YOLO11-M RGB–T 检测、RGB ReID、原生 KF 和原生低分阈值 0.10。官方 30 段共 12,590 个输入帧，按已用于开发的 RGB 真值协议评测。下表数值来自 TrackEval `COMBINED_SEQ`。", "",
             "| 历史组别 | " + " | ".join(METRICS) + " |", "| --- | " + " | ".join(("---:",) * len(METRICS)) + " |"]
    for row in arms:
        lines.append("| " + " | ".join([row["label"], *(display(row[key], key) for key in METRICS)]) + " |")
    primary = ("HOTA", "IDF1", "MOTA", *COUNTS)
    lines += ["", "## 固定其他组件后的增量", "", "百分制指标差值单位为百分点。误报、漏检、换号使用差值计数。", "",
              "| 条件 | 增量 | " + " | ".join(f"Δ{key}" for key in primary) + " |", "| --- | --- | " + " | ".join(("---:",) * len(primary)) + " |"]
    for row in contrasts:
        lines.append("| " + " | ".join([f'{row["label"]}（W0={row["W0"]}）', f'`{row["arm"]}` − `{row["reference"]}`',
                                          *(display(row[f"delta_{key}"], key, signed=True) for key in primary)]) + " |")
    lines += ["", "在仅 B 上允许跳过不可靠补偿，换号减少 17 次。再允许 LightGlue 重估，漏检少 3 个，同时误报多 73 个。最后加入低分双重确认减少 6 个误报，漏检与换号持平。两种固定 W0 条件下，长间隔保护 R 均减少 103 个误报，漏检分别增加 9 和 14 个。", "",
              "# F5 模块的条件增量", "",
              "B、G、W0 各有四对，只切换当前模块。G 包含自适应 GMC 与低分双重确认。R 的两对固定 B 和 G，单列于图底。F5 展示 HOTA、IDF1 的增量和 FP、FN、IDSW 计数差，未估计统计显著性。", "",
              "![F5 模块的条件增量](f5_conditional_effects.svg)", "",
              "[T3 七组数值](t3_arms.csv) · [T3 五组配对增量](t3_contrasts.csv) · [F5 数值源](f5_data.csv) · [F5 PDF](f5_conditional_effects.pdf) · [来源指纹](manifest.json)", "",
              "## 复现", "",
              "使用历史 round3 J2 的 `j2_evaluation/metrics/comparison.csv`、R5-A 的 `factorial.csv` 与 `conditional_effects.csv`、R5-B 的 `threshold_tradeoff.csv` 运行同目录 `build.py`。脚本先比对重复组的全精度 TrackEval 数值，再计算配对差值，无需输入图像、真值、缓存或轨迹。", "",
              "```bash", "python build.py --round3 ROUND3_METRICS_CSV --factorial R5A_FACTORIAL_CSV --conditional R5A_CONDITIONAL_CSV \\",
              "  --threshold R5B_THRESHOLD_CSV --output NEW_OUTPUT_DIR", "```", "",
              "仅重绘 F5 可直接使用随附数值源。", "", "```bash",
              "python build.py --f5-data f5_data.csv --output NEW_OUTPUT_DIR", "```", ""]
    return "\n".join(lines)


def contrast_row(effect, label, w0, before, after, source, first, second):
    return dict(effect=effect, label=label, W0=w0, reference=before, arm=after, source=source,
                **{f"reference_{key}": first[key] for key in METRICS},
                **{f"arm_{key}": second[key] for key in METRICS}, **delta(first, second))


def build(args):
    history, factorial, threshold, conditional, recovery = load_inputs(args)
    args.output.mkdir(parents=True, exist_ok=True)
    arms = [dict(arm=name, label=label, B=b, camera=camera, allows_lightglue=lg, dual_low=dual, R=r, W0=w, **history[name])
            for name, label, b, camera, lg, dual, r, w in HISTORY]
    contrasts = [contrast_row(effect, label, 0, before, after, "round3_J2", history[before], history[after])
                 for effect, label, before, after in TRANSITIONS]
    contrasts.extend(contrast_row("R", "加入长间隔重连保护", enabled, before, after, "R5-A_R5-B", factorial[before], threshold[after])
                     for before, after, enabled in R_PAIRS)
    csv_output(args.output / "t3_arms.csv", arms)
    csv_output(args.output / "t3_contrasts.csv", contrasts)
    csv_output(args.output / "f5_data.csv", [*conditional, *recovery])
    make_figure([*conditional, *recovery], args.output)
    (args.output / "README.md").write_text(render_readme(arms, contrasts), encoding="utf-8")
    names = ("README.md", "t3_arms.csv", "t3_contrasts.csv", "f5_data.csv", "f5_conditional_effects.svg", "f5_conditional_effects.pdf")
    source_paths = {key: getattr(args, key) for key in ("round3", "factorial", "conditional", "threshold")}
    checksum = lambda path: sha256(path.read_bytes()).hexdigest()
    manifest = dict(schema="thesis_t3_f5_v1", source_commits={"round3_J2": "e62bb9b8b4a95528b7eaba2538d7d2f80f07d592",
                        "R5": "6451312bf8c96d66291cf3a850d9f1770998331c"}, scope="COMBINED_SEQ official RGB development evaluation",
                    sequence_count=30, input_frames_per_arm=12590, round3_arm_count=len(arms), factorial_contrasts=len(conditional),
                    separate_protection_contrasts=len(recovery),
                    inputs={key: dict(name=path.name, sha256=checksum(path)) for key, path in source_paths.items()},
                    output_sha256={name: checksum(args.output / name) for name in names})
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_options = ("round3", "factorial", "conditional", "threshold")
    for key in source_options:
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--f5-data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.f5_data is not None:
        if any(getattr(args, key) is not None for key in source_options):
            parser.error("Use --f5-data alone to render F5 from its exported values")
        rows = read_rows(args.f5_data)
        if [sum(row["factor"] == factor for row in rows) for factor in "BGWR"] != [4, 4, 4, 2] or len(rows) != 14:
            raise ValueError("Expected twelve factorial and two protection contrasts")
        for row in rows:
            for key in ("HOTA", "IDF1", *COUNTS):
                name = f"delta_{key}"
                row[name] = int(row[name]) if key in COUNTS else float(row[name])
        args.output.mkdir(parents=True, exist_ok=True)
        make_figure(rows, args.output)
        return
    if any(getattr(args, key) is None for key in source_options):
        parser.error("Pass all four source tables when building T3 and F5 together")
    build(args)


if __name__ == "__main__":
    main()
