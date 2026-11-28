"""Stratify complete official CLEAR assignments without changing GT or matching."""

from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path

import numpy as np


BUCKETS = {
    "gt_size": ("lt8", "8_to_lt16", "16_to_lt32", "ge32"),
    "reference_gap": ("1_2", "3_5", "6_10", "11_30", "gt30", "no_prior_hit", "annotation_interrupted"),
    "camera_reliability": ("reliable", "unreliable", "insufficient_validation", "first_frame"),
    "camera_motion": ("le1", "gt1_to4", "gt4", "unavailable"),
}
LABELS = {
    "gt_size": dict(zip(BUCKETS["gt_size"], ("<8", "8–<16", "16–<32", "≥32"))),
    "reference_gap": dict(zip(BUCKETS["reference_gap"], ("1–2", "3–5", "6–10", "11–30", ">30", "No prior hit", "GT interrupted"))),
    "camera_reliability": dict(zip(BUCKETS["camera_reliability"], ("Reliable", "Unreliable", "Insufficient support", "First frame"))),
    "camera_motion": dict(zip(BUCKETS["camera_motion"], ("≤1", ">1–4", ">4", "Unavailable"))),
}
COUNTERS = ("gt_support", "tp", "fn", "idsw", "same_id", "first_match", "reference_tp", "reference_fn",
            "reference_idsw", "gained", "lost", "idsw_added", "idsw_removed", "idsw_shared")
DEFINITIONS = {
    "gt_size": "Official valid RGB GT equivalent pixel side sqrt(width × height), evaluated at the current frame.",
    "reference_gap": "Frames since the preceding successful CLEAR match of this GT in the fixed reference; use the D1 1–2/3–5/6–10/11–30 boundaries. A previous-frame match has age 1. Separate no-prior-hit, >30 and interrupted valid-GT episodes. This is offline reference match age.",
    "camera_reliability": "Frozen adaptive-GMC log's background validation of the native warp: >=12 pairs across >=4 cells. Median residual >1 px or p80 >2 px marks unreliable. Inadequate support and initialization have separate bins.",
    "camera_motion": "Displacement in RGB pixels between the current GT center and its inverse projection through the same frozen native affine warp. The fixed bands are <=1, (1,4], >4 px. This is an estimated camera-motion proxy, not target motion or ground-truth optical flow.",
}


def _warp_rows(source, length):
    if isinstance(source, (str, Path)):
        path = Path(source)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
    else:
        records = list(source)
    if [row["frame"] for row in records] != list(range(1, length + 1)):
        raise ValueError("Frozen camera records must cover each frame exactly once")
    return records


def _camera(frame, warp):
    if frame == 1:
        return "first_frame", None
    points, cells = warp.get("validation", 0), warp.get("validation_cells", 0)
    errors = warp.get("native_error")
    if points >= 12 and cells >= 4:
        if errors is None or len(errors) != 2 or any(not math.isfinite(v) or v < 0 for v in errors):
            raise ValueError(f"Validated native camera lacks held-out residuals at frame {frame}")
        unreliable = errors[0] > 1 or errors[1] > 2
        if "trigger" in warp and bool(warp["trigger"]) != unreliable:
            raise ValueError(f"Frozen GMC trigger differs from its validation thresholds at frame {frame}")
        reliability = "unreliable" if unreliable else "reliable"
    else:
        if errors is not None or warp.get("trigger", False):
            raise ValueError(f"Unexpected native camera validation at frame {frame}")
        reliability = "insufficient_validation"
    affine = np.asarray(warp["native"], dtype=np.float64)
    if affine.shape != (2, 3) or not np.isfinite(affine).all():
        raise ValueError(f"Invalid frozen native camera transform at frame {frame}")
    linear, translation = affine[:, :2], affine[:, 2]
    if abs(np.linalg.det(linear)) <= 1e-12:
        return reliability, None
    inverse = np.linalg.inv(linear)
    return reliability, inverse - np.eye(2), -(inverse @ translation)


def _motion(camera, x, y):
    if len(camera) == 2:
        return "unavailable"
    _, delta, shift = camera
    dx = delta[0, 0] * x + delta[0, 1] * y + shift[0]
    dy = delta[1, 0] * x + delta[1, 1] * y + shift[1]
    value = math.hypot(dx, dy)
    return "le1" if value <= 1 else "gt1_to4" if value <= 4 else "gt4"


def _size(width, height):
    if not math.isfinite(width) or not math.isfinite(height) or width <= 0 or height <= 0:
        raise ValueError("Valid official GT requires finite positive box size for stratification")
    value = math.sqrt(width * height)
    return "lt8" if value < 8 else "8_to_lt16" if value < 16 else "16_to_lt32" if value < 32 else "ge32"


def _gap(frame, last_hit, episode_start):
    if last_hit is None:
        return "no_prior_hit"
    if last_hit < episode_start:
        return "annotation_interrupted"
    age = frame - last_hit
    return "1_2" if age <= 2 else "3_5" if age <= 5 else "6_10" if age <= 10 else "11_30" if age <= 30 else "gt30"


def _matches(value, number, valid):
    if value["frame"] != number or set(value["gt_ids"]) != valid or set(value["gt_boxes"]) != valid:
        raise ValueError(f"CLEAR arms disagree on valid official GT at frame {number}")
    matches = value["coverage"]
    if (not set(matches) <= valid or len(set(matches.values())) != len(matches)
            or len(matches) != value["counts"]["TP"] or len(valid) - len(matches) != value["counts"]["FN"]):
        raise ValueError(f"Invalid official CLEAR coverage at frame {number}")
    return matches


def _summary(arm, dimension, bucket, counts):
    support = counts["gt_support"]
    if (support != counts["tp"] + counts["fn"] or support != counts["reference_tp"] + counts["reference_fn"]
            or counts["tp"] != counts["same_id"] + counts["idsw"] + counts["first_match"]
            or counts["idsw"] != counts["idsw_added"] + counts["idsw_shared"]
            or counts["reference_idsw"] != counts["idsw_removed"] + counts["idsw_shared"]
            or counts["tp"] - counts["reference_tp"] != counts["gained"] - counts["lost"]):
        raise ValueError(f"Invalid CLEAR stratification sums for {arm}/{dimension}/{bucket}")
    return dict(arm=arm, dimension=dimension, bucket=bucket, **{key: counts[key] for key in COUNTERS},
                coverage=counts["tp"] / support if support else None,
                reference_coverage=counts["reference_tp"] / support if support else None,
                coverage_delta=(counts["tp"] - counts["reference_tp"]) / support if support else None)


class Stratifier:
    """Use identical stratum membership across prediction arms, including the gap cohort."""

    def __init__(self, arms, reference, gap_reference=None):
        self.arms = tuple(arms)
        self.reference = reference
        self.gap_reference = gap_reference if gap_reference is not None else reference
        if (not self.arms or len(self.arms) != len(set(self.arms)) or reference not in self.arms
                or self.gap_reference not in self.arms):
            raise ValueError("Stratification needs distinct output arms and common comparison references")
        self.sequences = {}
        self.aggregate = defaultdict(Counter)
        self.by_sequence = []
        self.camera_frame_counts = Counter()
        self.ground_truth_count = 0

    def add_sequence(self, sequence, ledgers, adaptive_warps):
        if sequence in self.sequences:
            raise ValueError(f"Sequence already stratified: {sequence}")
        length, = {len(ledgers[arm]["frames"]) for arm in self.arms}
        if length < 1:
            raise ValueError(f"No official frames for {sequence}")
        records = _warp_rows(adaptive_warps, length)
        seen, episodes, gap_hits = {}, {}, {}
        last_assignment = {arm: {} for arm in self.arms}
        official_switches = {arm: {(row["frame"], row["gt_id"]): row for row in ledgers[arm]["switches"]}
                             for arm in self.arms}
        frame_counts, support = Counter(), 0
        per_sequence = defaultdict(Counter)
        for number, warp in enumerate(records, 1):
            camera = _camera(number, warp)
            frame_counts[camera[0], warp.get("choice", "unspecified")] += 1
            base = ledgers[self.reference]["frames"][number - 1]
            valid = set(base["gt_ids"])
            if len(valid) != len(base["gt_ids"]):
                raise ValueError(f"Duplicate valid GT ID for {sequence}/{number}")
            boxes = base["gt_boxes"]
            support += len(valid)
            matches = {}
            for arm in self.arms:
                value = ledgers[arm]["frames"][number - 1]
                matches[arm] = _matches(value, number, valid)
                if value["gt_boxes"] != boxes:
                    raise ValueError(f"Valid official GT geometry differs for {sequence}/{arm}/{number}")
            for gid in valid:
                if seen.get(gid) != number - 1:
                    episodes[gid] = number
                seen[gid] = number
                x, y, width, height = boxes[gid]
                bins = {"gt_size": _size(width, height),
                        "reference_gap": _gap(number, gap_hits.get(gid), episodes[gid]),
                        "camera_reliability": camera[0],
                        "camera_motion": _motion(camera, x + width / 2, y + height / 2)}
                if gid in matches[self.gap_reference]:
                    gap_hits[gid] = number
                reference_hit = gid in matches[self.reference]
                ref_switch = (number, gid) in official_switches[self.reference]
                for arm, pairs in matches.items():
                    tid = pairs.get(gid)
                    hit = tid is not None
                    prior = last_assignment[arm].get(gid)
                    event = official_switches[arm].get((number, gid))
                    switched = event is not None
                    if switched != (hit and prior is not None and prior[1] != tid):
                        raise ValueError(f"Official ID switch differs from its last-match history for {sequence}/{arm}/{number}/{gid}")
                    if switched and (prior[0], prior[1], tid) != (event["previous_frame"], event["previous_track_id"], event["current_track_id"]):
                        raise ValueError(f"Official ID switch payload differs for {sequence}/{arm}/{number}/{gid}")
                    if hit:
                        last_assignment[arm][gid] = number, tid
                    fields = dict(gt_support=1, tp=int(hit), fn=int(not hit), idsw=int(switched),
                                  same_id=int(hit and prior is not None and not switched), first_match=int(hit and prior is None),
                                  reference_tp=int(reference_hit), reference_fn=int(not reference_hit), reference_idsw=int(ref_switch),
                                  gained=int(hit and not reference_hit), lost=int(reference_hit and not hit),
                                  idsw_added=int(switched and not ref_switch), idsw_removed=int(ref_switch and not switched),
                                  idsw_shared=int(switched and ref_switch))
                    for dimension, bucket in bins.items():
                        per_sequence[arm, dimension, bucket].update(fields)

        rows = []
        for arm in self.arms:
            official = ledgers[arm]["counts"]
            for dimension, buckets in BUCKETS.items():
                counts = Counter()
                for bucket in buckets:
                    item = per_sequence[arm, dimension, bucket]
                    counts.update(item)
                    rows.append(dict(sequence=sequence, **_summary(arm, dimension, bucket, item)))
                if (counts["gt_support"] != support or (counts["tp"], counts["fn"], counts["idsw"]) !=
                        (official["TP"], official["FN"], official["IDSW"])):
                    raise ValueError(f"Stratum counts do not reproduce official CLEAR for {sequence}/{arm}/{dimension}")
        for key, value in per_sequence.items():
            self.aggregate[key].update(value)
        self.by_sequence.extend(rows)
        self.sequences[sequence] = length
        self.camera_frame_counts.update(frame_counts)
        self.ground_truth_count += support

    def result(self):
        if not self.sequences:
            raise ValueError("No completed sequence strata")
        rows = [_summary(arm, dimension, bucket, self.aggregate[arm, dimension, bucket]) for arm in self.arms
                for dimension, buckets in BUCKETS.items() for bucket in buckets]
        return dict(rows=rows, per_sequence=self.by_sequence, definitions=DEFINITIONS, dimension_bucket_order=BUCKETS,
                    full_support_dimensions=list(BUCKETS), bucket_labels=LABELS,
                    metadata=dict(scope="full-sequence official RGB CLEAR assignments; descriptive GT-frame strata",
                                  reference=self.reference, gap_reference=self.gap_reference,
                                  sequences=self.sequences, input_frames=sum(self.sequences.values()),
                                  gt_instances=self.ground_truth_count,
                                  camera_frames=[dict(reliability=key[0], choice=key[1], frames=count)
                                                 for key, count in sorted(self.camera_frame_counts.items())],
                                  identity="previous successful raw tracker ID within the same arm; switch paired by GT and frame",
                                  fp="GT-level strata do not assign unmatched output to a target-size or gap bucket",
                                  hota="no stratified HOTA computed"))
