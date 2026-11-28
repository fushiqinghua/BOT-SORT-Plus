"""Verify the complete R5-B calculation and render the measured FP–FN trade-off."""

import argparse
import csv
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path


ARMS = {"BG_R_low10": (0.10, False), "BG_R_low075": (0.075, False),
        "BG_R_low05": (0.05, False), "Final": (0.10, True)}
BASELINE, FINAL = "BG_R_low10", "Final"
METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "FP", "FN", "IDSW")
COUNTS = ("FP", "FN", "IDSW")
COMBINED = "COMBINED_SEQ"
GT_INSTANCES = 179772


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(condition, error):
    if not condition:
        raise ValueError(error)


def load(root):
    paths = {name: root / rel for name, rel in (
        ("plan", "plan.json"), ("complete", "complete.json"), ("checks", "checks.json"),
        ("metrics", "metrics/summary.json"), ("audit", "metrics/evaluation_audit.json"),
        ("smoke", "smoke/verification.json"), ("full", "full/verification.json"))}
    records = {name: json.loads(path.read_bytes()) for name, path in paths.items()
               if name in ("plan", "complete", "checks", "metrics") or path.is_file()}
    plan, complete, checks, metrics = (records[name] for name in ("plan", "complete", "checks", "metrics"))
    lengths = plan["lengths"]
    check(isinstance(lengths, dict) and len(lengths) == 30
          and all(type(length) is int and length > 0 for length in lengths.values())
          and sum(lengths.values()) == 12590, "R5-B requires all 30 sequences and 12,590 input frames")
    check(complete["status"] == "R5B_THRESHOLD_COMPLETE" and complete["frames_per_arm"] == 12590,
          "Incomplete R5-B replay or evaluation")
    check(complete["sequences"] == len(lengths) or complete["sequences"] == lengths
          or (isinstance(complete["sequences"], list) and len(complete["sequences"]) == 30
              and set(complete["sequences"]) == set(lengths)), "Unexpected completion sequence coverage")
    if "arms" in complete:
        check(set(complete["arms"]) == set(ARMS) and len(complete["arms"]) == len(ARMS), "Wrong four-arm configuration")
    if "threshold" in plan:
        check(plan["threshold"] == {arm: threshold for arm, (threshold, _) in ARMS.items()}
              and plan["w0_enabled_only_for"] == FINAL, "R5-B threshold or W0 plan differs")
    check(checks["status"] == "PASS", "Technical R5-B checks did not pass")
    check(digest(paths["metrics"]) == complete["metric_sha256"], "TrackEval summary checksum differs")
    for key in ("checks_sha256", "full_verification_sha256"):
        if key in complete:
            check(digest(paths["checks"]) == complete[key], "Technical checks checksum differs")
    for stage in ("smoke", "full"):
        if stage in records:
            receipt = records[stage]
            scope = plan["smoke"] if stage == "smoke" else lengths
            check(receipt["status"] == "PASS" and receipt["frames"] == sum(lengths[seq] for seq in scope)
                  and set(receipt["per_sequence"]) == set(scope)
                  and digest(paths[stage]) == checks[f"{stage}_sha256"], f"{stage} verification does not match")
    if "audit" in records:
        check(records["audit"]["status"] == "COMPLETE"
              and records["audit"]["summary_sha256"] == complete["metric_sha256"], "TrackEval audit does not match")
    check((metrics["status"], metrics["modality_reference"], metrics["split"]) == ("PASS", "rgb", "test"),
          "Expected RGB official test TrackEval results")

    keys = {(arm, seq) for arm in ARMS for seq in (*lengths, COMBINED)}
    data = {}
    for row in metrics["results"]:
        key = row["tracker"], row["sequence"]
        check(key in keys and key not in data, f"Unexpected or duplicate TrackEval row {key}")
        for field in METRICS:
            value = row[field]
            check((type(value) is int and value >= 0) if field in COUNTS
                  else (type(value) in (int, float) and math.isfinite(value)), f"Invalid {field} at {key}")
        data[key] = row
    check(data.keys() == keys, "TrackEval results are missing one or more arms or sequences")
    for arm in ARMS:
        pooled = data[arm, COMBINED]
        for field in COUNTS:
            check(pooled[field] == sum(data[arm, seq][field] for seq in lengths), f"Unreconciled {arm}/{field}")
        mota = (1 - sum(pooled[field] for field in COUNTS) / GT_INSTANCES) * 100
        check(math.isclose(mota, pooled["MOTA"], abs_tol=1e-9), f"{arm} MOTA disagrees with the frozen GT count")
    hashes = {paths[name].relative_to(root).as_posix(): digest(paths[name]) for name in records}
    clear = {}
    columns = {"FP": "CLR_FP", "FN": "CLR_FN", "IDSW": "IDSW"}
    for arm in ARMS:
        detail = root / "metrics" / arm / "object_detailed.csv"
        with detail.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        by_sequence = {COMBINED if r["seq"] == "COMBINED" else r["seq"]: r for r in rows}
        check(len(rows) == len(by_sequence) and set(by_sequence) == {*lengths, COMBINED}, f"Wrong detailed scope for {arm}")
        for seq, row in by_sequence.items():
            check(all(int(row[column]) == data[arm, seq][metric] for metric, column in columns.items()),
                  f"Detailed CLEAR counts differ at {arm}/{seq}")
            clear[arm, seq] = int(row["CLR_Frames"])
        check(int(by_sequence[COMBINED]["GT_Dets"]) == GT_INSTANCES
              and clear[arm, COMBINED] == sum(clear[arm, seq] for seq in lengths), f"Unreconciled detailed scope for {arm}")
        hashes[detail.relative_to(root).as_posix()] = digest(detail)
    return lengths, data, hashes, clear


def delta(data, arm, reference, seq):
    return {f"delta_{field}": data[arm, seq][field] - data[reference, seq][field] for field in METRICS}


def metrics_rows(data, seq, lengths, clear):
    frames = sum(lengths.values()) if seq == COMBINED else lengths[seq]
    for arm, (threshold, weak) in ARMS.items():
        yield {"arm": arm, "sequence": seq, "input_frames": frames, "clear_frames": clear[arm, seq], "track_low_thresh": threshold,
               "W0": int(weak), **{field: data[arm, seq][field] for field in METRICS},
               **delta(data, arm, BASELINE, seq)}


def pairwise_rows(data, sequences):
    for reference, arm in combinations(ARMS, 2):
        for seq in sequences:
            yield {"arm": arm, "reference": reference, "sequence": seq, **delta(data, arm, reference, seq)}


def plot_rows(points):
    for point in points:
        dominators = [other["arm"] for other in points
                      if other["FP"] <= point["FP"] and other["FN"] <= point["FN"]
                      and (other["FP"], other["FN"]) != (point["FP"], point["FN"])]
        yield {field: point[field] for field in ("arm", "track_low_thresh", "W0", "FN", "FP", "HOTA", "IDF1")} | {
            "pareto_optimal": int(not dominators), "dominated_by": " ".join(dominators)}


def plot(points_file, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    with points_file.open(encoding="utf-8-sig", newline="") as stream:
        points = list(csv.DictReader(stream))
    check({row["arm"] for row in points} == set(ARMS) and len(points) == len(ARMS), "Expected four plot points")
    names = {"BG_R_low10": "BG_R 0.10", "BG_R_low075": "BG_R 0.075", "BG_R_low05": "BG_R 0.05",
             "Final": "BG_R 0.10 + W0"}
    marker = {"BG_R_low10": ("#545B68", "s"), "BG_R_low075": ("#0072B2", "o"),
              "BG_R_low05": ("#008268", "^"), "Final": ("#A0386A", "D")}
    rc = {"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "vttiny-r5b",
          "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(rc):
        fig, axis = plt.subplots(figsize=(8.4, 4.2), layout="constrained")
        for point in points:
            arm = point["arm"]
            color, shape = marker[arm]
            label = f"{names[arm]}\nHOTA {float(point['HOTA']):.2f}   IDF1 {float(point['IDF1']):.2f}"
            axis.scatter(int(point["FN"]), int(point["FP"]), color=color, marker=shape, s=85,
                         edgecolors="white", linewidths=0.8, label=label, zorder=3)
        axis.set_title("VT-Tiny-MOT | False negatives vs. false positives", loc="left", fontweight="bold", pad=14)
        axis.set(xlabel="False negatives (FN) ↓", ylabel="False positives (FP) ↓")
        for ticks in (axis.xaxis, axis.yaxis):
            ticks.set_major_locator(MaxNLocator(nbins=6, integer=True, min_n_ticks=3))
            ticks.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.margins(x=0.12, y=0.12)
        axis.grid(color="#D9DEE6", linewidth=0.7, zorder=0)
        axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0, frameon=False,
                    labelspacing=1.25, handletextpad=0.6, fontsize=9.2)
        fig.savefig(output / "fn_fp_tradeoff.svg", metadata={"Date": None, "Creator": "R5-B report.py"})
        fig.savefig(output / "fn_fp_tradeoff.pdf", metadata={"CreationDate": None, "Creator": "R5-B report.py"})
        fig.savefig(output / "fn_fp_tradeoff.png", dpi=360, metadata={"Software": "R5-B report.py"})
        plt.close(fig)


def csv_write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fmt(field, value, signed=False):
    if field in COUNTS:
        return f"{value:+,d}" if signed else f"{value:,d}"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def table(header, rows):
    return ["| " + " | ".join(line) + " |" for line in (header, ["---"] * len(header), *rows)]


def markdown(pooled, contrasts, points):
    effective = {r["clear_frames"] for r in pooled}
    clear_scope = (f"TrackEval CLEAR 每组计 {effective.pop():,d} 帧，纳入 {GT_INSTANCES:,d} 个真值实例。"
                   if len(effective) == 1 else "各组的 TrackEval CLEAR 帧数见四组完整指标 CSV。")
    text = ["# R5-B 原生低分阈值与 W0 对照", "",
            "四组在 VT-Tiny-MOT 官方测试集全部 30 段统一评测，每组输入 12,590 帧。" + clear_scope + "各组使用同一检测缓存、RGB ReID 缓存、相机变换缓存与 RGB 真值。历史结果通过轨迹协议校验后纳入同一 TrackEval 评测。官方测试集曾参与选模与机制调整，本轮按开发集对照解读。",
            "", "底座为 `BG_R = B + G_core + R`。三个阈值组关闭 W0，仅改变原生低分阈值。`Final` 保持原生阈值 0.10 并开启 W0。百分制指标来自 TrackEval `COMBINED_SEQ`，括号内为相对 `BG_R_low10` 的百分点或计数差。", ""]
    text.extend(table(["组别", "原生低分阈值", "W0", *METRICS], [
        [r["arm"], f"{r['track_low_thresh']:.3f}", "开" if r["W0"] else "关",
         *(f"{fmt(k, r[k])} ({fmt(k, r[f'delta_{k}'], True)})" for k in METRICS)] for r in pooled]))
    focus = ("HOTA", "IDF1", "MOTA", *COUNTS)
    text.extend(["", "## 组间差值", ""])
    text.extend(table(["比较", *(f"Δ{k}" for k in focus)], [
        [f"{r['arm']} − {r['reference']}", *(fmt(k, r[f"delta_{k}"], True) for k in focus)] for r in contrasts]))
    frontier = "、".join(f"`{p['arm']}`" for p in points if p["pareto_optimal"])
    midpoint = next(r for r in contrasts if r["arm"] == FINAL and r["reference"] == "BG_R_low075")
    text.extend(["", "## 误报与漏检取舍", "",
                 f"对照原生 0.075，W0 的 HOTA {fmt('HOTA', midpoint['delta_HOTA'], True)} 个百分点，"
                 f"误报 {fmt('FP', midpoint['delta_FP'], True)}，漏检 {fmt('FN', midpoint['delta_FN'], True)}。",
                 "", f"四个实测点按 FP 和 FN 两项判断，Pareto 前沿包括 {frontier}。",
                 "", "各点独立评测。横轴为漏检，纵轴为误报，左下方向更好。图例同时标记 HOTA 与 IDF1。",
                 "", "[FN–FP 散点图（SVG）](fn_fp_tradeoff.svg) · [矢量 PDF](fn_fp_tradeoff.pdf) · [360 dpi PNG](fn_fp_tradeoff.png)",
                 "", "[四组完整指标](threshold_tradeoff.csv) · [组间差值](pairwise.csv) · [逐序列指标](paired_per_sequence.csv) · [逐序列组间差值](pairwise_per_sequence.csv) · [散点图数据](figure_data.csv) · [文件校验清单](manifest.json)", ""])
    return "\n".join(text)


def write(root, output):
    lengths, data, hashes, clear = load(root)
    output.mkdir(parents=True, exist_ok=True)
    pooled = list(metrics_rows(data, COMBINED, lengths, clear))
    contrasts = list(pairwise_rows(data, [COMBINED]))
    points = list(plot_rows(pooled))
    tables = {"threshold_tradeoff.csv": pooled, "pairwise.csv": contrasts, "figure_data.csv": points,
              "paired_per_sequence.csv": [r for seq in lengths for r in metrics_rows(data, seq, lengths, clear)],
              "pairwise_per_sequence.csv": list(pairwise_rows(data, lengths))}
    for name, rows in tables.items():
        csv_write(output / name, rows)
    plot(output / "figure_data.csv", output)
    (output / "REPORT.md").write_text(markdown(pooled, contrasts, points), encoding="utf-8", newline="\n")
    outputs = (*tables, "REPORT.md", *(f"fn_fp_tradeoff.{extension}" for extension in ("svg", "pdf", "png")))
    manifest = {"schema": "r5b_threshold_report_v1", "inputs_sha256": hashes,
                "output_sha256": {name: digest(output / name) for name in outputs},
                "generator_sha256": digest(Path(__file__)), "sequence_lengths": lengths}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    return output / "REPORT.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Downloaded R5-B result root")
    parser.add_argument("--output", type=Path, help="Output directory, defaults to RESULT/report")
    args = parser.parse_args()
    root = args.result.resolve()
    print(write(root, (args.output or root / "report").resolve()))


if __name__ == "__main__":
    main()
