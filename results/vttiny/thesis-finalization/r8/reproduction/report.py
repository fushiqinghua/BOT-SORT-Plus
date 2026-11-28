"""Summarize repeated R8 timing measurements and render the T5 and F10 evidence."""

import argparse
import csv
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path
import statistics

import numpy as np


QUANTILES = {"p50": 0.50, "p95": 0.95, "p99": 0.99}
LATENCY = ("mean", *QUANTILES)
MEMORY = ("gpu_peak_mib", "ram_peak_mib")
COMPONENT_LABELS = {"detect": "目标检测", "detector": "目标检测", "reid": "RGB ReID", "gmc": "相机补偿",
                    "camera": "相机补偿", "association": "轨迹关联与更新", "tracker": "跟踪器（含相机补偿）",
                    "tracker_including_gmc": "跟踪器（含相机补偿）", "frame_provider": "图像、检测与外观输入"}
MIN_REPEATS = 3
DISPLAY_STATE = {"COMPLETE": "完成", "PARTIAL": "部分完成", "NOT_RUN": "待测", "BLOCKED": "受阻",
                 "UNVERIFIED": "等价性待核验", "FAILED": "失败"}
COLORS = {"native": "#545B68", "B": "#0072B2", "BG_R": "#5489A1", "Final": "#A0386A",
          "BG_R_low05": "#008268"}
F10_CAPTION = ("F10. Frame-latency distribution by measured stage, device, and method. Lines join p50 to p95, "
               "and open circles mark p99. Each panel uses its own millisecond scale. Per-stage scope and the "
               "source of the latency quantiles are recorded with the numerical evidence.")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as handle:
        return sha256(handle.read()).hexdigest()


def positive(value, *, allow_zero=False):
    return type(value) in (int, float) and math.isfinite(value) and (value >= 0 if allow_zero else value > 0)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def output_label(protocol, arm):
    method = protocol["methods"][arm]
    return method.get("label", method.get("display_name", arm))


def array_from_path(path):
    name = path.name.removesuffix(".gz")
    if name.endswith(".npy") and path.suffix != ".gz":
        return np.load(path, allow_pickle=False)
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, mode="rt", encoding="utf-8-sig") as handle:
        if name.endswith(".json"):
            data = json.load(handle)
            return data["latency_ms"] if isinstance(data, dict) else data
        if name.endswith(".csv"):
            return [float(row["latency_ms"]) for row in csv.DictReader(handle)]
    raise ValueError(f"Unknown latency sample file format: {path}")


def load_latency(run, root):
    samples = run.get("latency_ms")
    path = run.get("latency_path")
    if path is not None:
        require(samples is None, "Choose inline latency samples or a separate path")
        source = (root / path).resolve()
        expected = run.get("latency_sha256")
        require(not expected or digest(source) == expected, f"Latency sample hash differs: {path}")
        samples = array_from_path(source)
    stated = run.get("latency_summary_ms")
    if samples is not None:
        data = np.asarray(samples, dtype=np.float64)
        require(data.shape == (run["frames"],) and np.isfinite(data).all() and (data >= 0).all(),
                f"Invalid frame-latency data for {run['stage']}/{run['arm']}/{run['repeat']}")
        stats = {"mean": float(data.mean()),
                 **{key: float(value) for key, value in zip(QUANTILES, np.quantile(data, tuple(QUANTILES.values()), method="linear"))}}
        if stated is not None:
            require(all(math.isclose(stated[key], value, rel_tol=1e-6, abs_tol=0.001) for key, value in stats.items()),
                    f"Run latency summary does not match frame measurements: {run['stage']}/{run['arm']}/{run['repeat']}")
        return data, stats
    if stated is not None:
        stats = {key: stated[key] for key in LATENCY}
        require(all(positive(value, allow_zero=True) for value in stats.values())
                and stats["p50"] <= stats["p95"] <= stats["p99"], "Invalid run latency quantiles")
        return None, stats
    return None, {}


def load(path):
    protocol = json.loads(path.read_bytes())
    require(protocol["schema"] == "r8_measurements_v1" and protocol["source_commit"], "Expected R8 timing protocol")
    env, stages, methods = (protocol[key] for key in ("environment", "stages", "methods"))
    require(stages and methods and env.get("device"), "Expected stage, method, and default device declarations")
    for stage, plan in stages.items():
        require(plan["status"] in DISPLAY_STATE and plan.get("label"), f"Unrecognized timing status for {stage}")
        require(len(set(plan["arms"])) == len(plan["arms"]) and set(plan["arms"]) <= set(methods),
                f"Unknown or duplicate methods in {stage}")
        require(type(plan.get("repeats_requested", MIN_REPEATS)) is int and plan.get("repeats_requested", MIN_REPEATS) >= MIN_REPEATS,
                f"Minimum repeat count not planned at {stage}")
        if plan["status"] != "COMPLETE":
            require(bool(plan.get("reason")), f"Record the reason {stage} is incomplete")
    groups = {}
    for run in protocol["runs"]:
        stage, arm, repeat = (run[key] for key in ("stage", "arm", "repeat"))
        plan = stages[stage]
        device = run.get("device", plan.get("device", env["device"]))
        require(arm in plan["arms"] and isinstance(device, str) and bool(device), f"Run outside the protocol: {stage}/{arm}")
        require(type(repeat) is int and repeat >= 1 and type(run["frames"]) is int and run["frames"] > 0
                and positive(run["elapsed_s"]), f"Invalid repeat, frame count, or wall time: {stage}/{arm}/{repeat}")
        require(plan.get("frames_per_repeat", run["frames"]) == run["frames"], f"Unexpected timed frame count for {stage}/{arm}")
        require(all(run.get(key) is None or positive(run[key], allow_zero=True) for key in MEMORY), "Invalid peak memory")
        group = groups.setdefault((device, stage, arm), {})
        require(repeat not in group, f"Duplicate measurement of {device}/{stage}/{arm}/{repeat}")
        data, timing = load_latency(run, path.parent)
        group[repeat] = (run, data, timing)
    for key, results in groups.items():
        require(len({run["frames"] for run, _, _ in results.values()}) == 1,
                f"Repeat scope differs for {key}")
    return protocol, groups


def measure_rows(protocol, groups):
    repeats, summary = [], []
    for stage, plan in protocol["stages"].items():
        default = plan.get("device", protocol["environment"]["device"])
        devices = list(dict.fromkeys([default, *(device for device, name, _ in groups if name == stage)]))
        for device in devices:
            for arm in plan["arms"]:
                current = groups.get((device, stage, arm), {})
                selected = []
                label = output_label(protocol, arm)
                for repeat, (run, data, timing) in sorted(current.items()):
                    parity = run.get("parity_status", plan.get("parity_status", "UNVERIFIED"))
                    parity = "PASS" if parity is True else "FAILED" if parity is False else parity
                    row = {"device": device, "stage": stage, "stage_label": plan["label"], "arm": arm,
                           "method": label, "repeat": repeat, "timed_frames": run["frames"], "wall_seconds": run["elapsed_s"],
                           "fps": run["frames"] / run["elapsed_s"], "latency_source": "frame_samples" if data is not None else
                           "run_summary" if timing else "not_measured", **{f"{metric}_ms": timing.get(metric) for metric in LATENCY},
                           **{key: run.get(key) for key in MEMORY}, "parity_status": parity}
                    repeats.append(row)
                    selected.append(row)
                requested = plan.get("repeats_requested", MIN_REPEATS)
                phase_status, reason = plan["status"], plan.get("reason", "")
                if selected and any(row["parity_status"] in {"FAILED", "FAIL", "MISMATCH"} for row in selected):
                    status, reason = "FAILED", "轨迹或输出等价性校验失败。"
                elif phase_status in {"FAILED", "BLOCKED", "UNVERIFIED"}:
                    status = phase_status
                elif selected and plan.get("requires_parity") and any(row["parity_status"] != "PASS" for row in selected):
                    status, reason = "UNVERIFIED", "当前测量缺少所需的输出等价性通过凭据。"
                elif len(selected) >= requested and any(row["mean_ms"] is None for row in selected):
                    status, reason = "PARTIAL", "当前阶段已测墙钟吞吐，部分重复缺少帧时延。"
                elif len(selected) >= requested and phase_status == "COMPLETE":
                    status = "COMPLETE"
                elif selected:
                    status = "PARTIAL"
                    reason = reason or f"已完成 {len(selected)} 次，计划 {requested} 次。"
                else:
                    status = phase_status if phase_status in {"NOT_RUN", "BLOCKED", "FAILED", "UNVERIFIED"} else "NOT_RUN"
                    reason = reason or "尚无该方法的测量行。"
                summary.append({"device": device, "stage": stage, "stage_label": plan["label"], "arm": arm,
                                "method": label, "status": status, "reason": reason, "repeats": len(selected),
                                "repeats_requested": requested,
                                "frames_per_repeat": selected[0]["timed_frames"] if selected else plan.get("frames_per_repeat"),
                                **aggregate(selected, current)})
    return repeats, summary


def aggregate_latency(observed, samples):
    timed = [row for row in observed if row["mean_ms"] is not None]
    stats = {f"{metric}_ms": None for metric in LATENCY}
    basis = "not_measured"
    if timed:
        basis = "median_of_run_quantiles"
        frame_arrays = [array for array in samples if array is not None]
        if len(frame_arrays) == len(observed):
            merged = np.concatenate(frame_arrays)
            basis = "pooled_frame_quantiles"
            quantiles = np.quantile(merged, tuple(QUANTILES.values()), method="linear")
            stats = {f"{metric}_ms": float(value) for metric, value in zip(QUANTILES, quantiles)}
        else:
            stats = {f"{metric}_ms": statistics.median(row[f"{metric}_ms"] for row in timed) for metric in QUANTILES}
        stats["mean_ms"] = math.fsum(row["mean_ms"] * row["timed_frames"] for row in timed) / sum(row["timed_frames"] for row in timed)
    return {"latency_basis": basis, "latency_repeats": len(timed), **stats}


def aggregate(observed, group):
    frames = sum(row["timed_frames"] for row in observed)
    elapsed = math.fsum(row["wall_seconds"] for row in observed)
    fps = [row["fps"] for row in observed]
    return {"timed_frames": frames, "wall_seconds": elapsed if frames else None, "fps": frames / elapsed if elapsed else None,
            "fps_min": min(fps) if fps else None, "fps_max": max(fps) if fps else None,
            **aggregate_latency(observed, [array for _, array, _ in group.values()]),
            **{key: max((row[key] for row in observed if row[key] is not None), default=None) for key in MEMORY}}


def breakdown_rows(protocol, groups, summary, root):
    observed = {(row["device"], row["stage"], row["arm"]): row for row in summary}
    result = []
    for key, group in groups.items():
        device, stage, arm = key
        components = {}
        for repeat, (run, _, _) in sorted(group.items()):
            for name, value in run.get("breakdown_latency_ms", {}).items():
                raw = value if isinstance(value, dict) else {"latency_ms": value}
                latency, stats = load_latency({**raw, "stage": stage, "arm": arm, "frames": run["frames"], "repeat": repeat}, root)
                if stats:
                    records = components.setdefault(name, [])
                    records.append((dict(timed_frames=run["frames"], **{f"{metric}_ms": stats[metric] for metric in LATENCY}), latency))
        for name, values in components.items():
            summary_row = observed[key]
            complete = len(values) == len(group) and summary_row["status"] == "COMPLETE"
            result.append({"device": device, "stage": stage, "stage_label": summary_row["stage_label"],
                           "arm": arm, "method": output_label(protocol, arm), "component": name,
                           "component_label": COMPONENT_LABELS.get(name, name), "status": "COMPLETE" if complete else "PARTIAL",
                           "repeats": len(values), "frames": sum(row["timed_frames"] for row, _ in values),
                           **aggregate_latency([row for row, _ in values], [latency for _, latency in values])})
    return result


def differences(protocol, rows):
    index = {(row["device"], row["stage"], row["arm"]): row for row in rows}
    fields = ("fps", "mean_ms", "p50_ms", "p95_ms", "p99_ms", *MEMORY)
    selected = []
    for row in rows:
        plan = protocol["stages"][row["stage"]]
        reference = plan.get("reference_arm") or ("native" if "native" in plan["arms"] else None)
        default_refs = [reference] if reference else []
        if row["arm"] == "Final" and "BG_R" in plan["arms"] and "BG_R" not in default_refs:
            default_refs.append("BG_R")
        refs = plan.get("comparisons", {}).get(row["arm"], default_refs)
        for base in refs:
            if base == row["arm"]:
                continue
            ref = index.get((row["device"], row["stage"], base))
            if not ref or row["status"] != "COMPLETE" or ref["status"] != "COMPLETE":
                continue
            units_match = row["latency_basis"] == ref["latency_basis"]
            deltas = {f"delta_{field}": row[field] - ref[field] if row[field] is not None and ref[field] is not None and
                      (units_match or not field.endswith("_ms")) else None for field in fields}
            selected.append({"device": row["device"], "stage": row["stage"], "arm": row["arm"], "reference_arm": base,
                             "timed_frames": row["timed_frames"], "reference_timed_frames": ref["timed_frames"], **deltas})
    return selected


def render_f10(rows, output, dpi):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    groups = {}
    for row in rows:
        if row["p50_ms"] is not None and row["status"] in {"COMPLETE", "PARTIAL"}:
            groups.setdefault((row["device"], row["stage"], row["stage_label"]), []).append(row)
    if not groups:
        return []
    fig_height = 1.7 + sum(max(1.55, 0.33 * len(group) + 1.15) for group in groups.values())
    names = [f"f10_runtime_latency.{fmt}" for fmt in ("svg", "pdf", "png")]
    options = {"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42}
    with plt.rc_context(options):
        fig, axes = plt.subplots(len(groups), 1, figsize=(9.7, fig_height), squeeze=False,
                                 gridspec_kw={"height_ratios": [max(4, len(group) + 2) for group in groups.values()]})
        for axis, ((device, stage, stage_label), group) in zip(axes[:, 0], groups.items()):
            title = stage_label if device.isascii() and stage_label.isascii() else stage.replace("_", " ")
            title += f" / {device}" if device.isascii() else ""
            tick_labels = []
            for y, row in enumerate(group):
                name = row["method"] if row["method"].isascii() else row["arm"]
                color = COLORS.get(row["arm"], "#497FAB")
                p50, p95, p99 = (row[f"{key}_ms"] for key in QUANTILES)
                axis.hlines(y, p50, p95, color=color, linewidth=1.3)
                axis.scatter([p50, p95], [y, y], marker="o", c=color, s=[24, 13], zorder=3)
                axis.scatter(p99, y, marker="o", facecolors="white", edgecolors=color, s=25, zorder=3)
                scope = "" if row["status"] == "COMPLETE" else "*"
                tick_labels.append(f"{name}{scope}  (n={row['repeats']})")
            axis.set_yticks(range(len(group)), tick_labels)
            axis.set_ylim(len(group) - 0.38, -0.62)
            axis.set_xlim(left=0)
            axis.set_title(title, loc="left", fontsize=10, weight="bold")
            axis.grid(axis="x", color="#D9DEE6", linewidth=0.7, zorder=0)
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.tick_params(axis="y", length=0, pad=5)
        fig.suptitle("Frame latency by measured stage", fontsize=15, weight="bold", y=1 - 0.19 / fig_height)
        legend = [Line2D([], [], color="#497FAB", marker="o", linestyle="none", label=label,
                         markerfacecolor="white" if label == "p99" else "#497FAB", markersize=size)
                  for label, size in (("p50", 5), ("p95", 3.5), ("p99", 5))]
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.44 / fig_height),
                   frameon=False, ncols=len(legend))
        axes[-1, 0].set_xlabel("Milliseconds per frame")
        fig.subplots_adjust(left=0.25, right=0.97, top=1 - 0.93 / fig_height, bottom=0.69 / fig_height, hspace=0.64)
        note = "Each panel uses its own scale."
        if any(row["status"] == "PARTIAL" for group in groups.values() for row in group):
            note += " * Partial measurements."
        fig.text(0.25, 0.10 / fig_height, note, color="#4E6478", fontsize=7.5)
        for name in names:
            fig.savefig(output / name, dpi=dpi)
        plt.close(fig)
    return names


def cell(value):
    if value is None or value == "":
        return "—"
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)
    if type(value) is float:
        return f"{value:,.3f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown(protocol, summary, deltas, breakdown, has_repeats, plotted, parity=None):
    lines = ["# R8 跟踪效率与运行时延迟", "", "## 测量条件", ""]
    if parity:
        counts = [len(row["sequences"]) for row in parity["arms"]]
        lines.extend([f"关闭诊断后，{len(counts)} 组在完整 {counts[0]} 段上的 "
                      f"{sum(counts)} 个 MOT 文件均与归档逐字节一致。完整集合用于等价性校验，"
                      "延迟基于下方三段固定片段。", ""])
    for item, value in protocol["environment"].items():
        lines.append(f"- `{item}` 为 {cell(value)}。")
    for stage, plan in protocol["stages"].items():
        scope = plan.get("measurement_scope")
        if scope:
            lines.append(f"- {plan['label']}。{scope}")
        memory = plan.get("memory_measurement", {})
        if memory:
            memory_labels = {"gpu": "显存", "ram": "主存"}
            memory_details = "，".join(f"{memory_labels[name]}按{description}统计" for name, description in memory.items())
            lines.append(f"- {plan['label']}的{memory_details}。")
    lines.extend(["", "## T5 分阶段测量", "",
                  "FPS 以各次计入帧数之和除以计入的实测墙钟时间之和。内存为重复测量中观测到的最大峰值。"
                  "帧延迟以毫秒计。原始帧样本齐全时计算合并分位数，其余情况下取各次分位数的中位数并注明。"
                  "跟踪后端、在线相机补偿、检测、外观编码和端到端按各自计时边界解释。", "",
                  "| 平台 | 阶段 | 方法 | 完成 / 计划 | 帧/次 | 总帧数 | 秒 | FPS | 平均 ms | P50 ms | P95 ms | P99 ms | GPU MiB | RAM MiB | 状态 |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
    for row in summary:
        values = [row["device"], row["stage_label"], row["method"], f"{row['repeats']} / {row['repeats_requested']}",
                  row["frames_per_repeat"], row["timed_frames"], row["wall_seconds"], row["fps"], *(row[f"{metric}_ms"] for metric in LATENCY),
                  *(row[key] for key in MEMORY), DISPLAY_STATE[row["status"]]]
        lines.append("| " + " | ".join(cell(value) for value in values) + " |")
    unavailable = [row for row in summary if row["status"] != "COMPLETE"]
    stage_only = [(plan.get("device", protocol["environment"]["device"]), plan["label"], plan.get("reason", ""))
                  for plan in protocol["stages"].values() if not plan["arms"] and plan["status"] != "COMPLETE"]
    if unavailable or stage_only:
        lines.extend(["", "## 待完成项目", ""])
        issues = dict.fromkeys([*((row["device"], row["stage_label"], row["reason"]) for row in unavailable), *stage_only])
        for device, stage, reason in issues:
            lines.append(f"- {device} 的 {stage}。{reason}")
    if breakdown:
        lines.extend(["", "## 阶段内分项", "", "分项延迟以各自计时窗口汇总，端到端分位数直接由整帧时延计算。", "",
                      "| 阶段 | 方法 | 分项 | 重复 | 帧数 | 平均 ms | P50 ms | P95 ms | P99 ms | 状态 |",
                      "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
        for row in breakdown:
            values = [row["stage_label"], row["method"], row["component_label"], row["repeats"], row["frames"],
                      *(row[f"{metric}_ms"] for metric in LATENCY), DISPLAY_STATE[row["status"]]]
            lines.append("| " + " | ".join(cell(value) for value in values) + " |")
    lines.extend(["", "## 复核文件", "", "- `t5_runtime.csv` 记录分位数来源、重复覆盖和峰值内存。"])
    if has_repeats:
        lines.append("- `t5_repeats.csv` 记录各次重复的实测值和等价性状态。")
    if breakdown:
        lines.append("- `t5_stage_breakdown.csv` 记录阶段内各计时窗口的统计量和分位数来源。")
    if deltas:
        lines.append("- `t5_method_deltas.csv` 记录同设备、同阶段的各方法间差值。")
    if plotted:
        lines.append("- `f10_runtime_latency.pdf`、SVG 和 PNG 显示各实测阶段的延迟分布。")
    return "\n".join(lines) + "\n"


def write(measurements, output, dpi):
    protocol, groups = load(measurements)
    parity_file = measurements.with_name("parity.json")
    parity = None
    if parity_file.is_file():
        parity = json.loads(parity_file.read_bytes())
        require(parity["status"] == "PASS" and set(protocol["methods"]) == {row["arm"] for row in parity["arms"]}
                and all(row["status"] == "PASS" and len(row["sequences"]) == 30
                        and all(item["bytes_equal"] and item["archived_sha256"] == item["actual_sha256"]
                                for item in row["sequences"].values()) for row in parity["arms"]),
                "Full-test parity receipt is incomplete")
    repeats, summary = measure_rows(protocol, groups)
    require(summary, "No methods planned for T5")
    deltas = differences(protocol, summary)
    breakdown = breakdown_rows(protocol, groups, summary, measurements.parent)
    output.mkdir(parents=True, exist_ok=True)
    tables = {"t5_runtime.csv": summary}
    if repeats:
        tables["t5_repeats.csv"] = repeats
    if deltas:
        tables["t5_method_deltas.csv"] = deltas
    if breakdown:
        tables["t5_stage_breakdown.csv"] = breakdown
    for name, rows in tables.items():
        write_csv(output / name, rows)
    plots = render_f10(summary, output, dpi)
    report = output / "REPORT.md"
    report.write_text(markdown(protocol, summary, deltas, breakdown, bool(repeats), plots, parity), encoding="utf-8", newline="\n")
    manifest = {"schema": "r8_runtime_report_v1", "source_commit": protocol["source_commit"],
                "measurements_sha256": digest(measurements), "generator_sha256": digest(Path(__file__))}
    if parity is not None:
        manifest["parity_sha256"] = digest(parity_file)
    if plots:
        write_json(output / "figure_manifest.json", {**manifest, "figure": "F10", "figure_data": "t5_runtime.csv",
                   "figure_data_sha256": digest(output / "t5_runtime.csv"), "caption": F10_CAPTION, "dpi": dpi,
                   "plot_sha256": {name: digest(output / name) for name in plots}})
    files = (*tables, "REPORT.md", *plots, *(["figure_manifest.json"] if plots else []))
    write_json(output / "manifest.json", {**manifest, "output_sha256": {name: digest(output / name) for name in files}})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True, help="Official R8 stage and repeat measurements")
    parser.add_argument("--output", type=Path, required=True, help="T5 and F10 output directory")
    parser.add_argument("--dpi", type=int, choices=range(300, 601), default=300, metavar="300-600")
    args = parser.parse_args()
    print(write(args.measurements.resolve(), args.output.resolve(), args.dpi))


if __name__ == "__main__":
    main()
