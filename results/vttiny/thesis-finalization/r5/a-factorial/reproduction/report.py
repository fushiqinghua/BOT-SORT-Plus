"""Verify an R5 full evaluation and render paired factorial tables."""

import argparse
import csv
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path


FACTORS = ("B", "G", "W")
ARMS = {
    (0, 0, 0): "N",
    (1, 0, 0): "B",
    (0, 1, 0): "G",
    (0, 0, 1): "W",
    (1, 1, 0): "BG_core",
    (1, 0, 1): "BW",
    (0, 1, 1): "GW",
    (1, 1, 1): "BG_core_W",
}
METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "FP", "FN", "IDSW")
COUNTS = frozenset(("FP", "FN", "IDSW"))
COMBINED = "COMBINED_SEQ"
EPSILON = 1e-9


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check(test, description):
    if not test:
        raise ValueError(description)


def verify(root):
    plan_path = root / "plan.json"
    done_path = root / "complete.json"
    metric_path = root / "metrics/summary.json"
    checks_path = root / "checks.json"
    plan, complete, checks, official = map(read, (plan_path, done_path, checks_path, metric_path))
    lengths = plan["lengths"]
    check(isinstance(lengths, dict) and len(lengths) == 30 and sum(lengths.values()) == 12590
          and all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in lengths.values()),
          "Expected the complete 30-sequence, 12,590-frame R5 cohort")
    check(complete["status"] == "R5_FACTORIAL_COMPLETE" and complete["frames_per_arm"] == 12590,
          "R5 replay/TrackEval completion marker does not match the frozen scope")
    scope = complete.get("sequences")
    if isinstance(scope, (dict, list)):
        check(set(scope) == set(lengths) and len(scope) == len(lengths), "R5 completion sequences differ")
        if isinstance(scope, dict):
            check(scope == lengths, "R5 completion frame lengths differ")
    elif scope is not None:
        check(scope == len(lengths), "R5 completion sequence count differs")
    check(complete["metric_sha256"] == digest(metric_path), "Official TrackEval artifact digest differs")
    check(isinstance(checks, dict) and bool(checks), "Missing R5 technical comparison evidence")
    if "full_verification_sha256" in complete:
        check(complete["full_verification_sha256"] == digest(checks_path), "Technical verification digest differs")
    if "status" in checks:
        check(checks["status"] == "PASS", "R5 technical comparisons did not pass")
    for key, expected in (("status", "PASS"), ("modality_reference", "rgb"), ("split", "test")):
        if key in official:
            check(official[key] == expected, f"Unexpected official TrackEval contract {key}")

    expected = {(arm, seq) for arm in ARMS.values() for seq in (*lengths, COMBINED)}
    data = {}
    for row in official["results"]:
        key = row["tracker"], row["sequence"]
        check(key not in data and key in expected, f"Unexpected or duplicate TrackEval row {key}")
        for metric in METRICS:
            value = row[metric]
            if metric in COUNTS:
                check(type(value) is int and value >= 0, f"Invalid count at {key}/{metric}")
            else:
                check(type(value) in (int, float) and math.isfinite(value), f"Invalid percentage at {key}/{metric}")
        data[key] = row
    check(set(data) == expected, "Missing TrackEval rows for the full eight-arm matrix")
    for arm in ARMS.values():
        for metric in COUNTS:
            check(sum(data[arm, seq][metric] for seq in lengths) == data[arm, COMBINED][metric],
                  f"{arm}/{metric} COMBINED does not reconcile with sequence counts")
    paths = [plan_path, done_path, checks_path, metric_path]
    for stage in ("smoke", "full"):
        receipt = root / stage / "verification.json"
        if receipt.is_file():
            if f"{stage}_sha256" in checks:
                check(digest(receipt) == checks[f"{stage}_sha256"], f"{stage} verification digest differs")
            paths.append(receipt)
    inputs = {path.relative_to(root).as_posix(): digest(path) for path in paths}
    return lengths, data, inputs


def diff(data, arm, reference, seq):
    return {metric: data[arm, seq][metric] - data[reference, seq][metric] for metric in METRICS}


def metrics_rows(data, sequences):
    for seq in sequences:
        for code, arm in ARMS.items():
            yield {"sequence": seq, "arm": arm, **dict(zip(FACTORS, code)),
                   **{key: data[arm, seq][key] for key in METRICS},
                   **{f"delta_{key}_from_N": val for key, val in diff(data, arm, "N", seq).items()}}


def conditional_specs():
    for index, name in enumerate(FACTORS):
        others = [i for i in range(3) if i != index]
        for first, second in ((0, 0), (1, 0), (0, 1), (1, 1)):
            off = [0, 0, 0]
            off[others[0]], off[others[1]] = first, second
            on = off.copy()
            on[index] = 1
            conditions = dict(zip((FACTORS[i] for i in others), (first, second)))
            yield {"factor": name, "condition": " ".join(f"{k}={v}" for k, v in conditions.items()),
                   "reference": ARMS[tuple(off)], "arm": ARMS[tuple(on)]}


def conditional_rows(data, sequences):
    for spec in conditional_specs():
        for seq in sequences:
            yield {**spec, "sequence": seq,
                   **{f"delta_{key}": value for key, value in diff(data, spec["arm"], spec["reference"], seq).items()}}


def factorial_rows(data, increments):
    by_factor = {(r["arm"], r["factor"]): r for r in increments}
    for row in metrics_rows(data, [COMBINED]):
        for factor in FACTORS:
            comparison = by_factor.get((row["arm"], factor), {})
            row[f"reference_for_{factor}"] = comparison.get("reference")
            row.update({f"delta_{key}_for_{factor}": comparison.get(f"delta_{key}") for key in METRICS})
        yield row


def direction_rows(data, lengths):
    for spec in conditional_specs():
        for metric in METRICS:
            values = [diff(data, spec["arm"], spec["reference"], seq)[metric] for seq in lengths]
            if metric in COUNTS:
                values = [-value for value in values]
            better, worse = (sum(value > EPSILON for value in values), sum(value < -EPSILON for value in values))
            yield {**spec, "metric": metric, "improved": better, "tied": len(values) - better - worse, "worse": worse}


def interaction_rows(data):
    for size in (2, 3):
        for varied in combinations(range(3), size):
            fixed = [i for i in range(3) if i not in varied]
            for condition in product((0, 1), repeat=len(fixed)):
                code = [0, 0, 0]
                for i, val in zip(fixed, condition):
                    code[i] = val
                terms = []
                for levels in product((0, 1), repeat=size):
                    for i, val in zip(varied, levels):
                        code[i] = val
                    terms.append(((-1) ** (size - sum(levels)), ARMS[tuple(code)]))
                values = {key: sum(sign * data[arm, COMBINED][key] for sign, arm in terms) for key in METRICS}
                yield {"order": size, "factors": "×".join(FACTORS[i] for i in varied),
                       "condition": " ".join(f"{FACTORS[i]}={val}" for i, val in zip(fixed, condition)) or "all arms",
                       "expression": " ".join(f"{'+' if sign > 0 else '-'}{arm}" for sign, arm in terms), **values}


def csv_write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def as_value(key, value, delta=False):
    if key in COUNTS:
        return f"{value:+,d}" if delta else f"{value:,d}"
    return f"{value:+.4f}" if delta else f"{value:.4f}"


def row(values):
    return "| " + " | ".join(map(str, values)) + " |"


def table(headers, values):
    return [row(headers), row(["---"] * len(headers)), *[row(line) for line in values]]


def markdown(pooled, increments, interaction, direction, native):
    text = ["# R5-A 三因子完整消融", "",
            "八组覆盖 VT-Tiny-MOT 官方测试集的 30 段，每组 12,590 输入帧。检测、RGB ReID 和评测口径按冻结协议统一。HOTA、DetA、AssA、IDF1、MOTA 使用 TrackEval COMBINED_SEQ，差值为百分点。官方测试集先前参与过选模与机制调整，本轮结果按开发集对照解读。",
            "", "N 使用原始 BoT-SORT、RGB ReID 及原生 SOF。G 为自适应 GMC 加低分双重确认。R 关闭，因此 BG_core 及 BG_core_W 只包含表中对应的三因子。",
            "", "## 主表", "", "括号内为相对 N 的差值。最后三列分别给出仅打开 B、G 或 W0 时的 HOTA 增量，其余因子固定。", ""]
    text.extend(table(("组别", *FACTORS, *METRICS, *(f"{k} 的 ΔHOTA" for k in FACTORS)),
                      [[r["arm"], *(r[k] for k in FACTORS),
                        *(f"{as_value(k, r[k])} ({as_value(k, r[f'delta_{k}_from_N'], True)})" for k in METRICS),
                        *(as_value("HOTA", r[f"delta_HOTA_for_{k}"], True) if r[k] else "—" for k in FACTORS)]
                       for r in pooled]))
    text.extend(["", "## 四个条件下的模块增量", "",
                 "各行在另外两个因子固定的同一条件下开启对应模块。所有比较均使用同一序列范围。",
                 ""])
    by_direction = {(r["arm"], r["reference"]): r for r in direction if r["metric"] == "HOTA"}
    delta_keys = ("HOTA", "IDF1", "MOTA", "FP", "FN", "IDSW")
    numeric = []
    for r in increments:
        counts = by_direction[r["arm"], r["reference"]]
        numeric.append([r["factor"], r["condition"], f"{r['arm']} − {r['reference']}",
                        *(as_value(k, r[f"delta_{k}"], True) for k in delta_keys),
                        f"{counts['improved']}／{counts['tied']}／{counts['worse']}"])
    text.extend(table(("因子", "条件", "比较", *(f"Δ{k}" for k in delta_keys), "HOTA 升／平／降"), numeric))
    text.extend(["", "## 因子交互", "",
                 "二阶交互为一个因子的开启增量在另一因子开关下的差值，第三因子固定。三阶交互为二阶交互在第三因子开关下的差值。表中差值来自完整回放，描述本开发集上的增量。",
                 ""])
    text.extend(table(("阶数", "因子", "条件", *delta_keys),
                      [[r["order"], r["factors"], r["condition"], *(as_value(k, r[k], True) for k in delta_keys)]
                       for r in interaction]))
    text.extend(["", "## 复核", "",
                 f"原始 BoT-SORT 直接加 W0 后，HOTA {native['delta_HOTA']:+.4f}，漏检 {native['delta_FN']:+,d}，误报 {native['delta_FP']:+,d}，换号 {native['delta_IDSW']:+,d}。背景的自适应 GMC 关闭时，原生 SOF 仍在运行。",
                 "", "新跑 GW 和 BG_core_W，复用 N、B、G、W、BG_core、BW 的既有轨迹。G 和 BG_core 的 30 段关闭回放与既有轨迹逐字节一致。新接入的七段影子和强制拒绝模式保持轨迹、原生事件和正式状态一致。八组用同一次 TrackEval 复评。",
                 "", "[实验计划与固定输入指纹](../plan.json) · [运行确认](../complete.json) · [七段一致性凭据](../smoke/verification.json) · [全量一致性凭据](../full/verification.json)",
                 "", "[八组完整合表](factorial.csv) · [模块条件增量](conditional_effects.csv) · [逐序列配对](paired_per_sequence.csv) · [逐序列条件差值](conditional_per_sequence.csv) · [分布统计](sequence_directions.csv) · [交互统计](interactions.csv)", ""])
    return "\n".join(text)


def write(root, dest):
    lengths, data, inputs = verify(root)
    paired = list(metrics_rows(data, lengths))
    conditional = list(conditional_rows(data, [COMBINED]))
    pooled = list(factorial_rows(data, conditional))
    per_seq = list(conditional_rows(data, lengths))
    direction = list(direction_rows(data, lengths))
    interaction = list(interaction_rows(data))
    dest.mkdir(parents=True, exist_ok=True)
    tables = {"factorial.csv": pooled, "paired_per_sequence.csv": paired,
              "conditional_effects.csv": conditional, "conditional_per_sequence.csv": per_seq,
              "sequence_directions.csv": direction, "interactions.csv": interaction}
    for name, rows in tables.items():
        csv_write(dest / name, rows)
    native = next(r for r in conditional if r["arm"] == "W")
    (dest / "REPORT.md").write_text(markdown(pooled, conditional, interaction, direction, native),
                                    encoding="utf-8", newline="\n")
    manifest = {"schema": "r5_factorial_report_v1", "input_sha256": inputs,
                "output_sha256": {name: digest(dest / name) for name in (*tables, "REPORT.md")},
                "sequence_lengths": lengths}
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8", newline="\n")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Downloaded R5 run root")
    parser.add_argument("--output", type=Path, help="Analysis output directory (defaults to RESULT/report)")
    args = parser.parse_args()
    root = args.result.resolve()
    destination = write(root, (args.output or root / "report").resolve())
    print(f"Verified 8 TrackEval arms / 30 sequences, 12 conditional effects, 7 interactions: {destination / 'REPORT.md'}")


if __name__ == "__main__":
    main()
