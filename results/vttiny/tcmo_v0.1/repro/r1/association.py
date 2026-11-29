"""R0 A0 geometry, duplicate groups and dummy-aware assignment."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import PurePosixPath
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from assets import RULES as RULE, checked, require


WH = np.array([640., 512.])
TOL = RULE["tie_atol"]
ROW_KEYS = {"frame", "sequence", "modality", "source_image_relpath", "decoded_sha256",
            "native_shape", "native_channels", "detections"}
DETECTION_KEYS = {"row_id", "xyxy", "score", "class_id"}


def iou(first, second):
    a = np.asarray(first, dtype=float).reshape(-1, 4)
    b = np.asarray(second, dtype=float).reshape(-1, 4)
    joint = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]))
    cross = np.prod(joint, axis=2)
    union = np.prod(a[:, 2:] - a[:, :2], axis=1)[:, None] + np.prod(b[:, 2:] - b[:, :2], axis=1)[None, :] - cross
    return np.divide(cross, union, out=np.zeros_like(cross), where=union > 0)


def overlap(a, b):
    return float(iou([a], [b])[0, 0])


class AuxiliaryFrames:
    """Read only the current paired frame from immutable R0 prediction caches."""

    def __init__(self, seq, modalities, bundle):
        self.seq, self.entries, self.streams = seq, {}, {}
        self.counts = Counter()
        for mod in modalities:
            info = bundle["auxiliary"][mod]
            meta = info["data"][seq]
            self.entries[mod] = info
            self.streams[mod] = gzip.open(checked(meta["path"], meta["sha256"]), "rt", encoding="utf-8")

    def advance(self, frame, primary_image_path, image):
        result = {}
        for mod, stream in self.streams.items():
            raw = stream.readline()
            require(bool(raw), f"Missing auxiliary frame: {self.seq}/{frame}/{mod}")
            row = json.loads(raw)
            source = PurePosixPath(row["source_image_relpath"])
            require(set(row) == ROW_KEYS and row["frame"] == frame and row["sequence"] == self.seq
                    and row["modality"] == mod and row["native_shape"] == [512, 640]
                    and row["native_channels"] == self.entries[mod]["channels"]
                    and not source.is_absolute() and ".." not in source.parts
                    and source.parent.name == ("00" if mod == "V" else "01")
                    and source.parent.parent.name == self.seq
                    and source.name == PurePosixPath(primary_image_path).name
                    and re.fullmatch("[0-9a-f]{64}", row["decoded_sha256"]) is not None,
                    f"Auxiliary image/row registration differs: {self.seq}/{frame}/{mod}")
            if mod == "V":
                require(sha256(np.ascontiguousarray(image)).hexdigest() == row["decoded_sha256"],
                        f"Auxiliary RGB decode differs from M0: {self.seq}/{frame}")
            result[mod] = row["detections"]
            self.counts[mod] += len(row["detections"])
        return result

    def close(self):
        for mod, stream in self.streams.items():
            try:
                require(not stream.readline() and self.counts[mod] == self.entries[mod]["data"][self.seq]["detections"],
                        f"Incomplete auxiliary stream: {self.seq}/{mod}")
            finally:
                stream.close()


def candidates(rows, sequence, frame, entries):
    result = []
    for mod, detections in rows.items():
        knots = entries[mod]["calibration"]
        for index, det in enumerate(detections):
            native = np.asarray(det["xyxy"], dtype=float)
            score = float(det["score"])
            require(set(det) == DETECTION_KEYS and det["row_id"] == index and
                    type(det["class_id"]) is int and 0 <= det["class_id"] < 7
                    and float(np.float32(.05)) <= score <= 1 and native.shape == (4,)
                    and np.isfinite(native).all() and np.all(native[2:] > native[:2])
                    and np.all(native >= 0) and np.all(native <= np.tile(WH, 2)),
                    f"Invalid frozen auxiliary row: {sequence}/{frame}/{mod}/{index}")
            # Assets verify the exact original identity matrix and both native
            # pixel domains. The bounds test above makes A0 clipping a no-op.
            result.append(dict(key=[sequence, frame, mod, index], modality=mod, row_id=index,
                               score=score, q=float(np.interp(score, knots["score_thresholds"], knots["q_thresholds"])),
                               class_id=det["class_id"], native=native.tolist(), mapped=native.tolist(),
                               center=((native[:2] + native[2:]) / 2).tolist(), visible_fraction=1.))
    return result


def duplicate_groups(observations):
    if not observations:
        return [], set()
    mapped = np.asarray([row["mapped"] for row in observations], dtype=float)
    centers = np.asarray([row["center"] for row in observations], dtype=float)
    sides = np.min(mapped[:, 2:] - mapped[:, :2], axis=1)
    distance = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    adjacency = (iou(mapped, mapped) >= RULE["group_iou"]) & (
        distance <= RULE["group_center_short_side_fraction"] * np.minimum(sides[:, None], sides[None, :]))
    pending = set(range(len(observations)))
    groups, ambiguous = [], set()
    while pending:
        seed = min(pending)
        component, frontier = {seed}, [seed]
        while frontier:
            new = set(np.flatnonzero(adjacency[frontier.pop()])) - component
            component.update(new)
            frontier.extend(sorted(new))
        pending.difference_update(component)
        members = sorted(component)
        if adjacency[np.ix_(members, members)].all():
            groups.append(members)
        else:
            ambiguous.update(members)
    return groups, ambiguous


def center_update(kf, mean, covariance, center):
    """One two-dimensional measurement using the original projected noise."""
    mean, covariance, center = (np.asarray(value, dtype=float) for value in (mean, covariance, center))
    if (mean.shape != (8,) or covariance.shape != (8, 8) or center.shape != (2,)
            or not all(np.isfinite(value).all() for value in (mean, covariance, center))
            or np.any(mean[2:4] <= 0)):
        return None
    _, projected_noise = kf.project(mean, np.zeros_like(covariance))
    noise = projected_noise[:2, :2]
    try:
        gain = np.linalg.solve(covariance[:2, :2] + noise, covariance[:2, :]).T
    except np.linalg.LinAlgError:
        return None
    update = mean + gain @ (center - mean[:2])
    residual = np.eye(8)
    residual[:, :2] -= gain
    post = residual @ covariance @ residual.T + gain @ noise @ gain.T
    post = (post + post.T) / 2
    if (not np.isfinite(update).all() or not np.isfinite(post).all() or np.any(update[2:4] <= 0)
            or np.any(update[:2] < 0) or np.any(update[:2] > WH) or np.linalg.eigvalsh(post)[0] < -1e-7):
        return None
    return update, post, noise


def assign(tracks, observations, protected, backup_guard, kf, counts):
    if not tracks or not observations:
        return []
    groups, ambiguous = duplicate_groups(observations)
    counts["groups"] += len(groups)
    counts["mixed_groups"] += sum(len({observations[c]["modality"] for c in members}) > 1 for members in groups)
    counts["ambiguous_candidates"] += len(ambiguous)
    owned = (iou([row["mapped"] for row in observations], protected) >= RULE["owner_iou"]).any(axis=1)
    protected_groups = {group for group, rows in enumerate(groups) if any(owned[c] for c in rows)}
    matrix = np.full((len(tracks), len(groups) + len(tracks)), 1000.)
    edges = {}
    for ti, track in enumerate(tracks):
        matrix[ti, len(groups) + ti] = RULE["dummy_cost"]
        half = np.asarray(track["mean"][2:4]) / 2
        options = []
        for group, members in enumerate(groups):
            if group in protected_groups:
                counts["near_owner_reject"] += len(members)
                continue
            for ci in members:
                obs = observations[ci]
                if obs["q"] < RULE["q_floor"]:
                    counts["q_reject"] += 1
                    continue
                pos = np.asarray(obs["center"])
                proxy = np.r_[pos - half, pos + half]
                selected, anchor, backup = iou([proxy], [track[key] for key in ("selected", "anchor", "backup")])[0]
                cost = .5 * (1 - selected) + .5 * (1 - obs["q"])
                if min(selected, anchor, backup if backup_guard else 1.) < RULE["proxy_iou"]:
                    counts["geometry_reject"] += 1
                elif cost >= RULE["dummy_cost"]:
                    counts["cost_reject"] += 1
                else:
                    options.append((float(cost), group, ci, proxy.tolist(), float(selected), float(anchor), float(backup)))
        shortlist = {}
        for option in sorted(options, key=lambda item: item[:3]):
            shortlist.setdefault(option[1], []).append(option)
        counts["top5_excluded"] += max(0, len(shortlist) - RULE["top_groups"])
        for group, options in list(shortlist.items())[:RULE["top_groups"]]:
            if len(options) > 1 and abs(options[0][0] - options[1][0]) <= TOL:
                counts["same_group_tie"] += 1
                continue
            for cost, _, ci, proxy, selected, anchor, backup in options:
                obs = observations[ci]
                posterior = center_update(kf, track["mean"], track["covariance"], obs["center"])
                if posterior is None:
                    counts["invalid_posterior"] += 1
                    continue
                matrix[ti, group] = cost
                edges[ti, group] = dict(track=track, candidate=obs, cost=cost, proxy=proxy,
                                       selected_iou=selected, anchor_iou=anchor, backup_iou=backup,
                                       group=[observations[c]["key"] for c in groups[group]], posterior=posterior)
                break
    real = matrix[:, :len(groups)]
    ties = [(ti, gi) for ti, gi in edges
            if np.count_nonzero(np.isclose(real[ti], real[ti, gi], atol=TOL, rtol=0)) > 1
            or np.count_nonzero(np.isclose(real[:, gi], real[ti, gi], atol=TOL, rtol=0)) > 1]
    for key in ties:
        matrix[key] = 1000.
    counts["assignment_tie"] += len(ties)
    counts["feasible_edges"] += len(edges) - len(ties)
    ii, jj = linear_sum_assignment(matrix)
    return [edges[int(ti), int(gi)] for ti, gi in zip(ii, jj, strict=True) if matrix[ti, gi] < RULE["dummy_cost"]]
