"""Verify the released R8 files, raw measurements, and cached parity receipts."""

import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path


PHASES = ("detect", "reid", "gmc", "association")
ARMS = {"native", "B", "BG_R", "Final", "BG_R_low05"}


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unmarshal(path):
    return json.loads(path.read_bytes())


def close(actual, expected, description):
    require(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-10), f"Numeric mismatch for {description}")


def quantile(values, fraction):
    left = math.floor((len(values) - 1) * fraction)
    right = min(left + 1, len(values) - 1)
    weight = (len(values) - 1) * fraction - left
    return values[left] * (1 - weight) + values[right] * weight


def verify(root):
    manifest = unmarshal(root / "archive_manifest.json")
    for name, expected in manifest["files_sha256"].items():
        require(digest(root / name) == expected, f"Release file hash differs: {name}")
    expected_sources = manifest["source_artifacts_sha256"]
    require(digest(root / "data/parity.json") == expected_sources["parity.json"], "Cached parity bytes differ from source")
    receipt = unmarshal(root / "data/complete.json")
    for name in ("measurements", "parity"):
        require(digest(root / f"data/{name}.json") == receipt[f"{name}_sha256"], f"Completion receipt differs: {name}")

    parity = unmarshal(root / "data/parity.json")
    require(parity["status"] == "PASS" and len(parity["arms"]) == 5 and
            {row["arm"] for row in parity["arms"]} == ARMS, "Cached full-test parity coverage differs")
    for arm in parity["arms"]:
        files = arm["sequences"]
        require(arm["status"] == "PASS" and len(files) == 30 and
                arm["frames"] == sum(row["frames"] for row in files.values()) == 12590,
                f"Cached full-test scope differs: {arm['arm']}")
        for sequence, item in files.items():
            require(item["bytes_equal"] is True and item["archived_sha256"] == item["actual_sha256"],
                    f"Cached predictions differ: {arm['arm']}/{sequence}")

    measurements = unmarshal(root / "data/measurements.json")
    runs = measurements["runs"]
    actual_runs = {(row["stage"], row["arm"], row["repeat"]): row for row in runs}
    expected_runs = {(stage, arm, repeat) for stage in ("cached", "end_to_end") for arm in ARMS for repeat in range(1, 4)}
    require(actual_runs.keys() == expected_runs and len(runs) == receipt["runs"] == 30, "Timing repeat scope differs")
    selection = measurements["environment"]["selection"]
    sequences = selection["sequences"]
    warmup = measurements["environment"]["warmup_frames"]
    limit = selection["frames_per_sequence"]
    frame_keys = [(sequence, frame) for sequence in sequences for frame in range(warmup + 1, limit + 1)]
    grouped = defaultdict(list)
    consumed = set()
    with gzip.open(root / "data/frame_timing.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["stage"], row["arm"], int(row["repeat"])
            frame_key = row["sequence"], int(row["frame"])
            pos = len(grouped[key])
            require(pos < len(frame_keys) and frame_keys[pos] == frame_key and (key, frame_key) not in consumed,
                    f"Duplicate or out-of-order frame row: {key}/{frame_key}")
            item = actual_runs[key]
            close(float(row["latency_ms"]), item["latency_ms"][pos], (key, frame_key))
            for phase in PHASES:
                values = item["breakdown_latency_ms"].get(phase)
                if values is None:
                    require(row[f"{phase}_ms"] == "", f"Unexpected sample for {key}/{phase}")
                else:
                    close(float(row[f"{phase}_ms"]), values[pos], (key, frame_key, phase))
            grouped[key].append(float(row["latency_ms"]))
            consumed.add((key, frame_key))
    require(grouped.keys() == expected_runs and len(consumed) == 9000 and
            all(len(items) == len(frame_keys) == 300 for items in grouped.values()), "Frame timing coverage differs")
    with (root / "report/t5_runtime.csv").open(encoding="utf-8", newline="") as stream:
        t5 = list(csv.DictReader(stream))
    require(len(t5) == 10 and {(row["stage"], row["arm"]) for row in t5} == {(s, a) for s, a, _ in expected_runs},
            "T5 method scope differs")
    for row in t5:
        keys = [(row["stage"], row["arm"], repeat) for repeat in range(1, 4)]
        values = sorted(value for key in keys for value in grouped[key])
        run_time = math.fsum(actual_runs[key]["elapsed_s"] for key in keys)
        require(int(row["timed_frames"]) == len(values) == 900, f"T5 frames differ: {row['stage']}/{row['arm']}")
        close(float(row["wall_seconds"]), run_time, (*keys[0][:2], "wall_seconds"))
        close(float(row["fps"]), len(values) / run_time, (*keys[0][:2], "fps"))
        for percentile in (50, 95, 99):
            column = f"p{percentile}_ms"
            close(float(row[column]), quantile(values, percentile / 100), (*keys[0][:2], column))
    print("Verified archive hashes, 30 timing repeats, 9,000 frame measurements, 10 T5 rows and 150 cached parity receipts.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(__file__).resolve().parents[1])
    verify(parser.parse_args().archive)


if __name__ == "__main__":
    main()
