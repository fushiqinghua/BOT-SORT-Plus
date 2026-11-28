"""Recombine complete per-sequence TrackEval statistics for defined subsets."""

import csv
import json
import math
from pathlib import Path

import numpy as np


PERCENT_FIELDS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA")
COUNT_FIELDS = ("FP", "FN", "IDSW")
COMBINED = "COMBINED_SEQ"


def _number(value, field):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite TrackEval detail {field}")
    return result


def _integer(value, field):
    result = _number(value, field)
    if result != int(result) or result < 0 or result >= 2**53:
        raise ValueError(f"Invalid TrackEval counter {field}: {value}")
    return int(result)


def _close(actual, expected, context):
    if np.shape(actual) != np.shape(expected) or not np.allclose(actual, expected, rtol=1e-12, atol=1e-12):
        raise ValueError(f"Official TrackEval parity differs for {context}")


def _metric_input(row, scorer):
    values = {field: _number(row[field], field) for field in scorer.float_fields}
    values.update({field: _integer(row[field], field) for field in scorer.integer_fields})
    labels = [int(100 * alpha) for alpha in scorer.array_labels]
    if len(labels) != len(set(labels)):
        raise ValueError("Ambiguous TrackEval threshold labels")
    for fields, parser in ((scorer.float_array_fields, _number), (scorer.integer_array_fields, _integer)):
        for field in fields:
            parts = [f"{field}___{label}" for label in labels]
            array = np.asarray([parser(row[part], part) for part in parts])
            _close(float(array.mean()), _number(row[f"{field}___AUC"], field), field + " AUC")
            values[field] = array
    return values


def _read_detail(path, scorers, scope):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not fields or fields[0] != "seq" or len(fields) != len(set(fields)):
            raise ValueError(f"Invalid TrackEval detailed CSV header: {path}")
        rows = {}
        for raw in reader:
            if None in raw or any(value is None for value in raw.values()):
                raise ValueError(f"Malformed TrackEval detailed CSV row: {path}")
            sequence = COMBINED if raw["seq"] == "COMBINED" else raw["seq"]
            if sequence in rows:
                raise ValueError(f"Duplicate TrackEval detail {sequence}: {path}")
            rows[sequence] = [_metric_input(raw, scorer) for scorer in scorers]
    if set(rows) != set(scope) | {COMBINED}:
        raise ValueError(f"Detailed CSV sequence scope differs: {path}")
    for sequence, values in rows.items():
        hota, clear, identity, count = values
        gt_count, tracker_count = count["GT_Dets"], count["Dets"]
        if (clear["CLR_TP"] + clear["CLR_FN"] != gt_count or clear["CLR_TP"] + clear["CLR_FP"] != tracker_count
                or identity["IDTP"] + identity["IDFN"] != gt_count or identity["IDTP"] + identity["IDFP"] != tracker_count
                or not np.all(hota["HOTA_TP"] + hota["HOTA_FN"] == gt_count)
                or not np.all(hota["HOTA_TP"] + hota["HOTA_FP"] == tracker_count)):
            raise ValueError(f"TrackEval counters differ across metrics: {path}/{sequence}")
        expected_length = sum(scope.values()) if sequence == COMBINED else scope[sequence]
        if clear["CLR_Frames"] > expected_length:
            raise ValueError(f"TrackEval CLEAR frame count exceeds input scope: {path}/{sequence}")
    return rows


def _flatten(sufficient, frames):
    hota, clear, identity, count = sufficient
    return dict(HOTA=100.0 * float(hota["HOTA"].mean()), DetA=100.0 * float(hota["DetA"].mean()),
                AssA=100.0 * float(hota["AssA"].mean()), IDF1=100.0 * float(identity["IDF1"]),
                MOTA=100.0 * float(clear["MOTA"]), FP=int(clear["CLR_FP"]), FN=int(clear["CLR_FN"]),
                IDSW=int(clear["IDSW"]), GT_Dets=int(count["GT_Dets"]), CLR_Frames=int(clear["CLR_Frames"]),
                input_frames=frames)


class Aggregator:
    """Load one official result archive and combine sequences using its pinned evaluator."""

    def __init__(self, metrics_dir, trackeval_root, sequence_lengths, arms=None):
        from experiments.vttiny_gmc.round3_joint.analysis import load_trackeval

        root = Path(metrics_dir)
        self.lengths = dict(sequence_lengths)
        if (not self.lengths or COMBINED in self.lengths or
                any(type(length) is not int or length < 1 for length in self.lengths.values())):
            raise ValueError("Expected nonempty sequence lengths from the frozen input protocol")
        with (root / "summary.json").open(encoding="utf-8-sig") as stream:
            summary = json.load(stream)
        if (summary.get("status"), summary.get("modality_reference"), summary.get("split")) != ("PASS", "rgb", "test"):
            raise ValueError("Expected a PASS RGB official-test evaluator archive")
        summary_rows = summary["results"]
        self.arms = tuple(arms) if arms is not None else tuple(dict.fromkeys(row["tracker"] for row in summary_rows))
        if (not self.arms or len(self.arms) != len(set(self.arms)) or
                any(Path(arm).name != arm or arm in (".", "..") for arm in self.arms)):
            raise ValueError("Expected unique, plain tracker names")
        trackeval, self.trackeval_audit = load_trackeval(Path(trackeval_root))
        self.scorers = (trackeval.metrics.HOTA(), trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
                        trackeval.metrics.Identity({"PRINT_CONFIG": False}), trackeval.metrics.Count())
        self._rows = {}
        for arm in self.arms:
            path = root / arm / "object_detailed.csv"
            rows = _read_detail(path, self.scorers, self.lengths)
            official = {row["sequence"]: row for row in summary_rows if row["tracker"] == arm}
            if set(official) != set(rows) or sum(row["tracker"] == arm for row in summary_rows) != len(rows):
                raise ValueError(f"Official summary scope differs for {arm}")
            self._rows[arm] = rows
            input_frames = sum(self.lengths.values())
            for sequence, sufficient in rows.items():
                actual = _flatten(sufficient, input_frames if sequence == COMBINED else self.lengths[sequence])
                for field in PERCENT_FIELDS:
                    _close(actual[field], official[sequence][field], f"{arm}/{sequence}/{field}")
                for field in COUNT_FIELDS:
                    if actual[field] != official[sequence][field]:
                        raise ValueError(f"Official summary count differs for {arm}/{sequence}/{field}")
            combined = self._combine(arm, tuple(rows.keys() - {COMBINED}))
            for scorer, calculated, archived in zip(self.scorers, combined, rows[COMBINED], strict=True):
                int_fields = set(scorer.integer_fields) | set(scorer.integer_array_fields)
                for field, actual in calculated.items():
                    context = f"{arm}/{COMBINED}/{field}"
                    if field in int_fields:
                        if not np.array_equal(actual, archived[field]):
                            raise ValueError(f"Official TrackEval count parity differs for {context}")
                    else:
                        _close(actual, archived[field], context)

    def _combine(self, arm, names):
        rows = self._rows[arm]
        names = sorted(names)
        return [scorer.combine_sequences({name: rows[name][index] for name in names})
                for index, scorer in enumerate(self.scorers)]

    def combine(self, arm, names):
        """Official sequence pooling, including explicit one-sequence subsets."""
        names = tuple(names)
        if not names or len(names) != len(set(names)) or set(names) - set(self.lengths):
            raise ValueError("Subset must contain known unique sequences")
        return _flatten(self._combine(arm, names), sum(self.lengths[name] for name in names))

    def combine_all(self, names):
        names = tuple(names)
        return {arm: self.combine(arm, names) for arm in self.arms}

    def sequence(self, arm, name):
        """The archived per-sequence row, preserving CLEAR's empty-case rules."""
        return _flatten(self._rows[arm][name], self.lengths[name])
