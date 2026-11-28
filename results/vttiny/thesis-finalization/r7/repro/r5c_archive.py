"""Capture the official CLEAR assignments and analyze the fixed R5-B replays."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys


COMMIT = "6451312bf8c96d66291cf3a850d9f1770998331c"
R5B_VERSION = "edc7f3bdb5c33e33"
R42 = "eded63f9079734560966d3df59ba5c938c3e9ac4"
BASE = "BG_R_low10"
METHOD = "evidence_both"
ARMS = {BASE: "BG_off", "BG_R_low075": None, "BG_R_low05": "BG_lower_low", "Final": "BG_W0"}
CASES = {"DJI_0327_3": ("BG_W0_emit_only",), "DJI_0339_2": ("BG_W0_relaxed_anchor",)}
PROTOCOLS = {BASE: "2001e66109404d3a90def2e69153e298f82fdac704d93ed0773868e5d7a21f98",
             "BG_R_low075": "6f4a4f63b5147d18251d8d2f4f2d8d4f934b7c9a03dfa2149a369412b4570ed1",
             "BG_R_low05": "353b6c248809e7860d97308c3b6c5ef54e680a0e9bea15912bc3c62eede3b922",
             "Final": "60e2161caf3ac28fd66f31c558e2d4db7554e529ed37b7006f1c6cb29ba1ccdb",
             "BG_W0_emit_only": "1202edb1de88cefdd4f38ce8db72b2e267c1c4b65180eadd7b15ca984bcd7247",
             "BG_W0_relaxed_anchor": "ab46f63ded21d264e91bc308cad939c03c2c45d3c87dcfbeae93d3c1204e2746"}
R5B_DONE = "c2dcd7687ea7205adad62464320eb0f8311e790f527879a5e2aa9873e8937df3"
R5B_SCOPE = "eabcf575bdc811896205a76da0461633fb3ecf4f08e4f4c189ba3f171e4484b6"
R42_VERIFIED = "4b83193798b5b2139a6bc05f81f5558ed4aa6993497fd494031b739f5fe222b5"
R42_METRICS = "fb04797c2a662b1e2f9b16845e918046ca12316da9ad4a046c6eb986f1eba907"
EVAL = "0169dd9f9536f548767a38cd32b9bc29da87715ff7155cc67e71d9917e1ce9b9"
INFERENCE = "6a5656c607ac1956ae5943476e6771f7e270907a691ff2c7ce10b148c67b14f9"
COUNT_FIELDS = {"TP": "CLR_TP", "FP": "CLR_FP", "FN": "CLR_FN", "IDSW": "IDSW"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assert_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Frozen archive hash changed: {path}")


def read(path, sha=None):
    if sha is not None:
        assert_hash(path, sha)
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def score_rows(path, expected):
    summary = read(path, expected)
    if (summary["status"], summary["modality_reference"], summary["split"]) != ("PASS", "rgb", "test"):
        raise ValueError("Wrong official evaluation protocol")
    table = {(row["tracker"], row["sequence"]): row for row in summary["results"]}
    if len(table) != len(summary["results"]):
        raise ValueError("Duplicate official metrics row")
    return table


def clear_detail(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["seq"]: {**{k: int(row[v]) for k, v in COUNT_FIELDS.items()},
                             "GT": int(row["GT_Dets"]), "CLEAR_frames": int(row["CLR_Frames"])}
                for row in csv.DictReader(stream)}


def preflight(integrations, source):
    from botsort_plus.io import detection_files, sequence_name

    r5b = integrations / "vttiny_thesis_r5b_v1" / COMMIT / R5B_VERSION / "run"
    r42 = integrations / "vttiny_wem_r42_v1" / R42 / "run/full"
    done = read(r5b / "complete.json", R5B_DONE)
    plan = read(r5b / "plan.json", R5B_SCOPE)
    if (done["status"] != "R5B_THRESHOLD_COMPLETE" or set(done["arms"]) != set(ARMS)
            or done["source_commit"] != COMMIT or done["frames_per_arm"] != 12590):
        raise ValueError("R5-B is not complete")
    stages = read(r5b / "checks.json", done["checks_sha256"])
    new = read(r5b / "full/verification.json", stages["full_sha256"])
    prior = read(r42 / "verified.json", R42_VERIFIED)
    evaluation = read(r42 / "evaluation_inputs.json", EVAL)
    bundle = read(r42 / "prediction_bundle.json", INFERENCE)
    lengths = plan["lengths"]
    if lengths != evaluation["sequences"] or lengths != bundle["sequences"] or len(lengths) != 30 or sum(lengths.values()) != 12590:
        raise ValueError("R5-C requires the same 30 sequences and 12,590 frames")
    for rel, expected in bundle["code_sha256"].items():
        assert_hash(source / rel, expected)
    audit = read(r5b / "metrics/evaluation_audit.json")
    if (audit["summary_sha256"] != done["metric_sha256"] or audit["validation"]["sequences"] != lengths
            or audit["ground_truth"]["sha256"] != evaluation["ground_truth"]["sha256"]):
        raise ValueError("R5-B official evaluation scope differs")
    scores = score_rows(r5b / "metrics/summary.json", done["metric_sha256"])
    scores.update(score_rows(r42 / "metrics/summary.json", R42_METRICS))
    aux = {arm for groups in CASES.values() for arm in groups}
    arms = {}
    for arm, old in (ARMS | {arm: arm for arm in sorted(aux)}).items():
        root = r42 / old if old else r5b / "full" / arm
        protocol = read(root / "protocols" / (METHOD + ".json"), PROTOCOLS[arm])
        if protocol["sequences"] != lengths or not protocol["joint_batch"]["evidence_both"]:
            raise ValueError(f"Invalid BG_R reference: {arm}")
        ledgers = prior["arms"][old]["per_sequence"] if old else new["per_sequence"]
        if arm in ARMS:
            view_root = r5b / "eval_input/trackers"
        else:
            view_root = r42 / "eval_input/trackers"
        metrics = (r5b if arm in ARMS else r42) / "metrics" / arm / "object_detailed.csv"
        details = clear_detail(metrics)
        if set(details) != {*lengths, "COMBINED"} or details["COMBINED"]["GT"] != 179772:
            raise ValueError(f"Invalid official CLEAR detail: {arm}")
        arms[arm] = dict(root=root, protocol=protocol, verified=ledgers, trackers=view_root, official=details,
                         threshold=protocol["native_config"]["track_low_thresh"], archived=bool(old))
    paths = {sequence_name(p): p for p in detection_files(Path(bundle["settings"]["baseline_root"]) / "detections")}
    return lengths, evaluation, scores, arms, paths


def stream_paths(arm, seq):
    path = arm["root"]
    base = (METHOD, seq + ".jsonl")
    return {"native": path.joinpath("events", *base), "weak": path.joinpath("wem_events", *base),
            "decisions": path.joinpath("decisions", *base), "receipt": path / "capture_receipts" / METHOD / (seq + ".json"),
            "low_threshold": arm["threshold"]}


def verify_files(arm, label, seq, frames):
    paths = stream_paths(arm, seq)
    ref = arm["verified"][seq]
    proto = arm["protocol"]
    mot = arm["trackers"] / label / "data" / (seq + ".txt")
    assert_hash(mot, proto["output_prediction_hashes"][seq])
    dec = proto["joint_batch"]["decision_manifests"][seq]
    if dec["frames"] != frames or read(paths["receipt"])["counts"]["frames"] != frames:
        raise ValueError(f"Incomplete decision/event scope: {label}/{seq}")
    assert_hash(paths["decisions"], dec["data_sha256"])
    if arm["archived"]:
        assert_hash(mot, ref["mot"])
        for key, field in (("native", "native_events"), ("weak", "weak_events")):
            assert_hash(paths[key], ref[field])
    else:
        assert_hash(mot, ref["mot_sha256"])
    return {key: digest(value) for key, value in paths.items() if isinstance(value, Path)} | {"mot": digest(mot)}


def labels(seq):
    return (*ARMS, *CASES.get(seq, ()))


def save_ledger(path, value):
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8") as stream:
        json.dump(value, stream, separators=(",", ":"), allow_nan=False)
    temp.replace(path)


def load_ledger(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        result = json.load(stream)
    for arm in result.values():
        for frame in arm["frames"]:
            for field in ("gt_boxes", "coverage", "outputs"):
                frame[field] = {int(k): v for k, v in frame[field].items()}
            for row in frame["outputs"].values():
                row["gt_ious"] = {int(k): v for k, v in row["gt_ious"].items()}
    return result


def check_cache(path, evaluation, seq, length):
    from botsort_plus.io import detection_fingerprint, read_detection_cache

    cache = read_detection_cache(path)
    if len(cache["frames"]) != length or detection_fingerprint(cache) != evaluation["detection_fingerprints"][seq]:
        raise ValueError(f"Frozen detection cache differs: {seq}")
    return cache


def extract(args, workspace):
    from experiments.vttiny_gmc.round3_joint.analysis import evaluate_sequence, load_trackeval

    lengths, inputs, scores, arms, caches = workspace
    trackeval, scorer = load_trackeval(Path(inputs["trackeval"]["root"]))
    root = Path(inputs["ground_truth"]["root"])
    output = args.output
    ledger = output / "clear"
    ledger.mkdir(parents=True, exist_ok=True)
    records, pooled = {}, defaultdict(Counter)
    for seq, length in lengths.items():
        gt = root / seq / "gt/gt.txt"
        assert_hash(gt, inputs["ground_truth"]["sha256"][seq])
        check_cache(caches[seq], inputs, seq, length)
        fingerprints = {label: verify_files(arms[label], label, seq, length) for label in labels(seq)}
        path, receipt_path = ledger / (seq + ".json.gz"), ledger / (seq + ".receipt.json")
        if receipt_path.is_file():
            receipt = read(receipt_path)
            if receipt["input_hashes"] != fingerprints:
                raise ValueError(f"CLEAR replay inputs changed: {seq}")
            assert_hash(path, receipt["ledger_sha256"])
            results = load_ledger(path)
        else:
            results = {label: evaluate_sequence(trackeval, root, arms[label]["trackers"], label, seq, length, ledger)
                       for label in labels(seq)}
            save_ledger(path, results)
        for label, result in results.items():
            count = result["counts"]
            official = arms[label]["official"][seq]
            if (any(count[k] != official[k] for k in COUNT_FIELDS)
                    or any(count[k] != scores[label, seq][k] for k in ("FP", "FN", "IDSW"))
                    or sum(len(row["gt_ids"]) for row in result["frames"]) != official["GT"]):
                raise ValueError(f"Official CLEAR mismatch: {label}/{seq}")
            pooled[label].update(count)
        receipt = dict(input_hashes=fingerprints, ledger_sha256=digest(path), lengths=length,
                       counts={label: result["counts"] for label, result in results.items()})
        write(receipt_path, receipt)
        records[seq] = dict(receipt_sha256=digest(receipt_path), **receipt["counts"])
        print(f"CLEAR {seq}: {len(results)} arms, {length} frames", flush=True)
    for label in ARMS:
        if any(pooled[label][k] != arms[label]["official"]["COMBINED"][k] for k in COUNT_FIELDS):
            raise ValueError(f"Pooled CLEAR totals differ: {label}")
    write(output / "clear_complete.json", dict(status="R5C_CLEAR_COMPLETE", clear_sha256=records,
          sequences=lengths, frames_per_arm=sum(lengths.values()), source_commit=COMMIT,
          trackeval_commit=scorer["commit"], core_arms=list(ARMS), auxiliary_case_arms=CASES, pooled=pooled))
    print("R5C_CLEAR_COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "analyze"))
    parser.add_argument("--integrations", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--analysis-output", type=Path)
    args = parser.parse_args()
    source = args.integrations / "vttiny_thesis_r5b_v1" / COMMIT / R5B_VERSION / "source"
    sys.path.insert(0, str(source))
    sys.path.insert(1, str(source / "tools"))
    from tools.research.wem_r41.batch import run_lock

    workspace = preflight(args.integrations, source)
    with run_lock(args.output):
        if args.action == "extract":
            extract(args, workspace)
        else:
            from analyze import analyze
            analyze(args, workspace)


if __name__ == "__main__":
    main()
