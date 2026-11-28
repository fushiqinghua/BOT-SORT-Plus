"""R5-C paired GT coverage and within-run CLEAR identity continuity."""

from collections import Counter
import csv
import gzip
import json
from numbers import Integral
from pathlib import Path


REFERENCE = "BG_R_low10"
ARMS = ("BG_R_low075", "BG_R_low05", "Final")
OUTCOMES = {(False, True): "gain", (True, False): "loss",
            (True, True): "match_kept", (False, False): "miss_kept"}
IDENTITY_STATES = ("same_id", "changed_id", "first_match")
METRICS = ("TP", "FN", "IDSW")
CONTINUITY_BUCKETS = ("gain", "loss_ref", "match_kept_arm", "match_kept_ref")
SUM_FIELDS = (
    "frames", "gt_present_frames", "gt_keys", "ref_tp", "ref_fn", "ref_idsw", "arm_tp", "arm_fn", "arm_idsw",
    *OUTCOMES.values(), "net_gain", "fn_reduction",
    *(f"{bucket}_{state}" for bucket in CONTINUITY_BUCKETS for state in IDENTITY_STATES),
)
SUMMARY_FIELDS = ("sequence", "reference", "arm", *SUM_FIELDS)
FRAME_FIELDS = ("sequence", "frame", "gt_id", "reference", "arm", "coverage_change",
                "ref_track_id", "arm_track_id", "ref_previous_frame", "ref_previous_track_id",
                "ref_continuity", "arm_previous_frame", "arm_previous_track_id", "arm_continuity")


def integer(value):
    """Normalize integer IDs including JSON mapping keys and valid GT ID zero."""
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        result = int(value)
        if value == str(result):
            return result
    raise ValueError(f"Expected an integer GT/track ID, got {value!r}")


def frame_matches(frame, number):
    if frame["frame"] != number:
        raise ValueError(f"CLEAR frames must include every frame in input order: expected {number}")
    ids = tuple(map(integer, frame["gt_ids"]))
    valid = frozenset(ids)
    original = frame["coverage"]
    matched = {integer(gid): integer(tid) for gid, tid in original.items()}
    if (len(valid) != len(ids) or len(matched) != len(original) or not matched.keys() <= valid
            or len(set(matched.values())) != len(matched)):
        raise ValueError(f"Invalid official GT keys or non-one-to-one CLEAR matches in frame {number}")
    counts = frame["counts"]
    if counts["TP"] != len(matched) or counts["FN"] != len(valid) - len(matched):
        raise ValueError(f"GT coverage disagrees with frame-level CLEAR counts in frame {number}")
    return valid, matched


def frame_history(matches, previous, number):
    """Assign continuation against the last successful match for each GT in this arm."""
    info = {}
    for gid, track in matches.items():
        before = previous.get(gid)
        state = "first_match" if before is None else "same_id" if before[1] == track else "changed_id"
        info[gid] = track, before, state
        previous[gid] = number, track
    return info


def verify_row(row):
    get = row.__getitem__
    valid = sum(get(name) for name in OUTCOMES.values())
    if (valid != get("gt_keys") or get("gain") + get("match_kept") != get("arm_tp")
            or get("loss") + get("match_kept") != get("ref_tp")
            or get("gt_keys") != get("ref_tp") + get("ref_fn")
            or get("gt_keys") != get("arm_tp") + get("arm_fn")
            or get("net_gain") != get("gain") - get("loss")
            or get("net_gain") != get("fn_reduction")
            or get("fn_reduction") != get("ref_fn") - get("arm_fn")):
        raise ValueError(f"Coverage partition and CLEAR counts disagree: {get('sequence')}/{get('arm')}")
    for bucket, outcome in zip(CONTINUITY_BUCKETS, ("gain", "loss", "match_kept", "match_kept")):
        if sum(get(f"{bucket}_{state}") for state in IDENTITY_STATES) != get(outcome):
            raise ValueError(f"Identity continuity partition disagrees: {get('sequence')}/{get('arm')}/{bucket}")


class CoverageAudit:
    """Consume each sequence once and stream geometry-free, paired frame rows to disk."""

    def __init__(self, output_dir, reference=REFERENCE, arms=ARMS):
        self.directory = Path(output_dir)
        self.reference = reference
        self.arms = tuple(arms)
        if not self.arms or len(set((reference, *self.arms))) != len(self.arms) + 1:
            raise ValueError("Coverage audit needs distinct reference and comparison arms")
        self.partial = self.directory / "coverage_frames.partial.csv.gz"
        self.rows = []
        self.seen = set()

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        for name in ("coverage.csv", "coverage_frames.csv.gz", "coverage_summary.json"):
            if (self.directory / name).exists():
                raise FileExistsError(f"Will not overwrite existing coverage audit output: {name}")
        self.stream = gzip.open(self.partial, "xt", encoding="utf-8", newline="", compresslevel=3)
        self.writer = csv.writer(self.stream, lineterminator="\n")
        self.writer.writerow(FRAME_FIELDS)
        return self

    def sequence(self, sequence, ledgers):
        if not sequence or sequence == "COMBINED_SEQ" or sequence in self.seen:
            raise ValueError(f"Duplicate or invalid sequence name: {sequence!r}")
        names = (self.reference, *self.arms)
        lengths = {len(ledgers[name]["frames"]) for name in names}
        if len(lengths) != 1 or not next(iter(lengths)):
            raise ValueError(f"CLEAR arms disagree on sequence frame scope: {sequence}")
        length = lengths.pop()
        history = {name: {} for name in names}
        switches = {name: set() for name in names}
        count = {name: Counter() for name in names}
        paired = {arm: Counter() for arm in self.arms}
        gt_present_frames = 0
        gt_keys = 0
        for number in range(1, length + 1):
            try:
                common_gt = None
                current = {}
                for name in names:
                    frame = ledgers[name]["frames"][number - 1]
                    valid, matches = frame_matches(frame, number)
                    if common_gt is None:
                        common_gt = valid
                    elif common_gt != valid:
                        raise ValueError(f"GT keys differ between reference and {name}")
                    current[name] = frame_history(matches, history[name], number)
                    changed = {(number, gid) for gid, (_, _, state) in current[name].items() if state == "changed_id"}
                    if len(changed) != frame["counts"]["IDSW"]:
                        raise ValueError(f"Prior successful-match continuity disagrees with CLEAR IDSW in {name}")
                    switches[name].update(changed)
                    count[name].update({m: frame["counts"][m] for m in METRICS})
            except ValueError as error:
                raise ValueError(f"{sequence}/frame {number}: {error}") from error
            gt_present_frames += int(bool(common_gt))
            gt_keys += len(common_gt)
            self.write_frame(sequence, number, common_gt, current, history, paired)

        for name in names:
            stored = ledgers[name]
            recorded = {(entry["frame"], integer(entry["gt_id"])) for entry in stored["switches"]}
            if (recorded != switches[name] or len(stored["switches"]) != count[name]["IDSW"]
                    or any(count[name][m] != stored["counts"][m] for m in METRICS)):
                raise ValueError(f"Recomputed frame counts and switch keys differ from official CLEAR: {sequence}/{name}")

        sequence_rows = []
        for arm in self.arms:
            values = paired[arm]
            values.update(frames=length, gt_present_frames=gt_present_frames, gt_keys=gt_keys,
                          net_gain=values["gain"] - values["loss"],
                          fn_reduction=count[self.reference]["FN"] - count[arm]["FN"])
            values.update({f"{label}_{m.lower()}": count[name][m]
                           for label, name in (("ref", self.reference), ("arm", arm)) for m in METRICS})
            row = self.row(sequence, arm, values)
            sequence_rows.append(row)
        self.rows.extend(sequence_rows)
        self.seen.add(sequence)
        return sequence_rows

    def write_frame(self, sequence, number, valid, current, history, paired):
        for gid in sorted(valid):
            ref_track, ref_previous, ref_state = current[self.reference].get(
                gid, (None, history[self.reference].get(gid), "miss"))
            for arm in self.arms:
                arm_track, arm_previous, arm_state = current[arm].get(gid, (None, history[arm].get(gid), "miss"))
                change = OUTCOMES[(ref_track is not None, arm_track is not None)]
                stats = paired[arm]
                stats[change] += 1
                if change == "gain":
                    stats[f"gain_{arm_state}"] += 1
                elif change == "loss":
                    stats[f"loss_ref_{ref_state}"] += 1
                elif change == "match_kept":
                    stats[f"match_kept_ref_{ref_state}"] += 1
                    stats[f"match_kept_arm_{arm_state}"] += 1
                self.writer.writerow((sequence, number, gid, self.reference, arm, change, ref_track, arm_track,
                                      *(ref_previous or (None, None)), ref_state,
                                      *(arm_previous or (None, None)), arm_state))

    def row(self, sequence, arm, values):
        row = dict(sequence=sequence, reference=self.reference, arm=arm,
                   **{name: values[name] for name in SUM_FIELDS})
        verify_row(row)
        return row

    def __exit__(self, exc_type, exc, traceback):
        self.stream.close()
        if exc_type is not None:
            return False
        if not self.seen:
            raise ValueError("No CLEAR sequences were audited")
        totals = {arm: Counter() for arm in self.arms}
        for row in self.rows:
            totals[row["arm"]].update({field: row[field] for field in SUM_FIELDS})
        combined = {arm: self.row("COMBINED_SEQ", arm, values) for arm, values in totals.items()}
        with (self.directory / "coverage.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, SUMMARY_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.rows)
            writer.writerows(combined.values())
        self.partial.rename(self.directory / "coverage_frames.csv.gz")
        summary = dict(
            schema="vt_tiny_r5c_clear_coverage_v1",
            reference=self.reference,
            sequences=sorted(self.seen),
            key=["sequence", "frame", "gt_id"],
            gain="arm matched; reference missed", loss="reference matched; arm missed",
            match_kept="both matched", miss_kept="both missed",
            identity_rule=("Only compare tracker IDs within an arm against its own previous successful CLEAR match "
                           "for that GT, including across gaps. No identity correspondence across independent runs."),
            gain_identity_partition="comparison arm's continuity on gain keys",
            match_kept_identity_partitions="reference and comparison arm each on the same shared GT keys",
            comparisons=combined,
            files={"summary_csv": "coverage.csv", "frame_ledger_gzip": "coverage_frames.csv.gz"},
        )
        with (self.directory / "coverage_summary.json").open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        return False
