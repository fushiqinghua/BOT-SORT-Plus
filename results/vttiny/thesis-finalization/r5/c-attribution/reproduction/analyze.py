"""Summarize official GT coverage, event stages and descriptive track continuation."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import gzip
from pathlib import Path
import time

from cases import write_cases
from coverage import CoverageAudit
from events import analyze_sequence
from runner import (ARMS, BASE, CASES, METHOD, assert_hash, check_cache, digest, jsonl,
                    labels, load_ledger, read, stream_paths, verify_files, write)


class Ledger:
    def __init__(self, path, stack):
        self.stream = stack.enter_context(gzip.open(path, "wt", encoding="utf-8", newline=""))
        self.writer = None

    def append(self, rows):
        if not rows:
            return
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream, list(rows[0]), lineterminator="\n")
            self.writer.writeheader()
        self.writer.writerows(rows)


def table(path, rows):
    if not rows:
        raise ValueError(f"Missing R5-C result rows: {path}")
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def count_rows(counter, fields):
    return [dict(zip(fields, key), count=value) for key, value in sorted(counter.items(), key=lambda x: str(x[0]))]


def aggregate(bundle, counters):
    event, continuation, fp, switch, followup, gained = counters
    for row in bundle["events"]:
        origin = row["arm"], row["source"]
        event[*origin, row["clear_status"], row["clear_outcome"], bool(row["newly_covered"])] += 1
        for k in (1, 3, 5, 10):
            followup[*origin, k, row[f"at_plus{k}"]] += 1
    for row in bundle["downstream_fp"]:
        continuation[row["arm"], row["previous_origin"], row["stage"], row["contiguous_FP_since_origin"]] += 1
    for row in bundle["fp_ledger"]:
        if row["contrast"] != BASE:
            fp[row["contrast"], row["side"], row["pairing"], row["stage"], row["origin"]] += 1
    for row in bundle["switches"]:
        switch[row["arm"], row["change"], row["variant_stage"], row["reference_stage"]] += 1


def gained_by_origin(counters, seq, results, bundle):
    gained = counters[-1]
    stages = {(row["arm"], row["frame"], row["track_id"]): row["source"] for row in bundle["events"]}
    for arm in ARMS:
        if arm == BASE:
            continue
        for old, value in zip(results[BASE]["frames"], results[arm]["frames"], strict=True):
            frame = value["frame"]
            for gid in value["coverage"].keys() - old["coverage"].keys():
                tid = value["coverage"][gid]
                source = stages.get((arm, frame, tid), "regular_or_other_output")
                for scope in (seq, "COMBINED_SEQ"):
                    gained[arm, scope, source] += 1


def case_only_checks(seq, all_arms):
    if seq != "DJI_0327_3":
        return {}
    baseline, emit = all_arms[BASE], all_arms["BG_W0_emit_only"]
    for name in ("native_events", "states"):
        if baseline["verified"][seq][name] != emit["verified"][seq][name]:
            raise ValueError("Emit-only control did not preserve baseline native states/events")
    for arm in (baseline, emit):
        assert_hash(arm["root"] / "states" / METHOD / (seq + ".sha256"), arm["verified"][seq]["states"])
    return {"emit_only_native_events_and_canonical_state_equal_baseline": True,
            "interpretation": "Independent replay. W0/emit-only compares formal state feedback; no single-event rerun."}


def analyze(args, workspace):
    lengths, inputs, _, all_arms, caches = workspace
    extracted = args.output / "clear_complete.json"
    clear = read(extracted)
    if clear["status"] != "R5C_CLEAR_COMPLETE" or clear["sequences"] != lengths or clear["core_arms"] != list(ARMS):
        raise ValueError("Official CLEAR extraction is incomplete")
    dest = args.analysis_output
    output = dest.with_name(f"{dest.name}.working.{time.time_ns()}")
    output.mkdir(parents=True)
    summaries, cases, totals = [], {}, defaultdict(Counter)
    counters = tuple(Counter() for _ in range(6))
    with ExitStack() as stack:
        names = {"events": "event_ledger", "downstream_fp": "continuation_fp", "fp_ledger": "fp_detection_ledger",
                 "switches": "switch_ledger"}
        streams = {key: Ledger(output / (name + ".csv.gz"), stack) for key, name in names.items()}
        coverage = stack.enter_context(CoverageAudit(output, reference=BASE, arms=tuple(arm for arm in ARMS if arm != BASE)))
        for seq, length in lengths.items():
            receipt = read(args.output / "clear" / (seq + ".receipt.json"), clear["clear_sha256"][seq]["receipt_sha256"])
            matches = args.output / "clear" / (seq + ".json.gz")
            assert_hash(matches, receipt["ledger_sha256"])
            results = load_ledger(matches)
            for arm in labels(seq):
                if verify_files(all_arms[arm], arm, seq, length) != receipt["input_hashes"][arm]:
                    raise ValueError(f"Evidence changed after CLEAR extraction: {arm}/{seq}")
            coverage.sequence(seq, {arm: results[arm] for arm in ARMS})
            cache = check_cache(caches[seq], inputs, seq, length)
            paths = {arm: stream_paths(all_arms[arm], seq) for arm in labels(seq)}
            events = analyze_sequence(seq, {arm: results[arm] for arm in ARMS}, paths, output,
                                      {arm: BASE for arm in ARMS}, detection_cache=cache)
            for row in events["per_sequence"]:
                summaries.append(row)
                totals[row["arm"]].update({key: value for key, value in row.items() if type(value) is int})
            events["fp_ledger"] = [row for row in events["fp_ledger"] if row["contrast"] != BASE]
            events["switches"] = [row for row in events["switches"] if row["arm"] != BASE]
            aggregate(events, counters)
            gained_by_origin(counters, seq, results, events)
            for key, ledger in streams.items():
                ledger.append(events[key])
            if seq in CASES:
                case_rows = events["events"]
                aux = analyze_sequence(seq, results, paths, output, {arm: BASE for arm in CASES[seq]}, detection_cache=cache)
                case_rows.extend(aux["events"])
                cases[seq] = {**write_cases(output / "cases", seq, results, case_rows, cache, base=BASE,
                                            native_by_arm={a: jsonl(p["native"]) for a, p in paths.items()},
                                            decisions_by_arm={a: jsonl(p["decisions"]) for a, p in paths.items()},
                                            weak_by_arm={a: jsonl(p["weak"]) for a, p in paths.items()}),
                              **case_only_checks(seq, all_arms)}
                table(output / "cases" / (seq + "_fp_deltas.csv"),
                      [row for row in events["fp_ledger"] if row["pairing"] != "both_FP"])
                table(output / "cases" / (seq + "_continuation.csv"), events["downstream_fp"])
            print(f"ANALYZED {seq}", flush=True)

    table(output / "event_per_sequence.csv", summaries)
    tables = {
        "origin_counts.csv": ("arm", "source", "clear_status", "identity_outcome", "newly_covered"),
        "continuation_counts.csv": ("arm", "previous_origin", "current_stage", "contiguous_FP_since_origin"),
        "fp_stage_counts.csv": ("arm", "side", "pairing", "current_stage", "current_origin"),
        "switch_stage_counts.csv": ("arm", "change", "variant_stage", "reference_stage"),
        "id_followup_counts.csv": ("arm", "source", "horizon", "outcome"),
        "gains_by_origin.csv": ("arm", "sequence", "source"),
    }
    for (name, fields), counter in zip(tables.items(), counters, strict=True):
        table(output / name, count_rows(counter, fields))
    write(output / "analysis_summary.json", dict(status="PASS", scope="official test development set", frames_per_arm=12590,
          gt_instances=179772, base=BASE, totals=totals, cases=cases,
          attribution="Event origin is the current logged output stage. Same-run continuation does not establish causality."))
    write(output / "complete.json", dict(status="R5C_ANALYSIS_COMPLETE", sequences=len(lengths), frames_per_arm=12590,
          source_commit=clear["source_commit"], trackeval_commit=clear["trackeval_commit"], clear_sha256=digest(extracted),
          files_sha256={path.relative_to(output).as_posix(): digest(path) for path in sorted(output.rglob("*")) if path.is_file()}))
    output.rename(dest)
    print("R5C_ANALYSIS_COMPLETE", flush=True)
