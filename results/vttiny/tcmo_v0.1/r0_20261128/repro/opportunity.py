"""Analyze auxiliary observations against hash-verified, frozen M0 states and CLEAR."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment


R42 = "vttiny_wem_r42_v1/eded63f9079734560966d3df59ba5c938c3e9ac4/run/full"
CLEAR = "vttiny_thesis_r5c_v1/6451312bf8c96d66291cf3a850d9f1770998331c/63f966f950e56f30/run"
PREDICTION_SHA = "6a5656c607ac1956ae5943476e6771f7e270907a691ff2c7ce10b148c67b14f9"
MAPPING_SHA = "7cec1931c1fa5805f45de8bafbfb5aab201aba61c2021985a61cb14d14647da0"
SIZE_LIMITS = (8, 16, 32)
SIZE_LABELS = ("<8", "8–16", "16–32", ">=32")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Frozen file differs: {path}")
    return path


def load(path):
    return json.loads(path.read_bytes())


def load_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def boxes(rows):
    return np.asarray(rows, dtype=float).reshape(-1, 4)


def xywh(values):
    result = boxes(values).copy()
    result[:, 2:] += result[:, :2]
    return result


def iou(first, second):
    a, b = boxes(first), boxes(second)
    joint = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]))
    cross = np.prod(joint, axis=2)
    union = np.prod(a[:, 2:] - a[:, :2], axis=1)[:, None] + np.prod(b[:, 2:] - b[:, :2], axis=1)[None, :] - cross
    return np.divide(cross, union, out=np.zeros_like(cross), where=union > 0)


def overlap(first, second):
    return float(iou([first], [second])[0, 0])


def size_bucket(box):
    side = np.sqrt((box[2] - box[0]) * (box[3] - box[1]))
    return SIZE_LABELS[int(np.searchsorted(SIZE_LIMITS, side, side="right"))]


def manifest_cache(root, modality, seq, manifest, frame_count):
    entry = manifest["sequences"][seq]
    if entry["frames"] != frame_count or entry["scope"] != "test":
        raise ValueError(f"Auxiliary frame coverage differs: {seq}/{modality}")
    folder = root / modality
    checked(folder / f"{seq}.manifest.json", entry["manifest_sha256"])
    return checked(folder / f"{seq}.jsonl.gz", entry["data_sha256"])


def native_ir_gt(path):
    frames = defaultdict(dict)
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if not row:
                continue
            frame, gid = int(float(row[0])), int(float(row[1]))
            xy = xywh([[float(x) for x in row[2:6]]])[0]
            if int(float(row[6])) != 1 or int(float(row[7])) != 1 or np.any(xy[2:] <= xy[:2]):
                continue
            if gid in frames[frame]:
                raise ValueError(f"Duplicate valid IR key: {path.name}/{frame}/{gid}")
            frames[frame][gid] = xy.tolist()
    return frames


def anchor_gt(track, frame, clear):
    history = Counter()
    for row in track["raw_history"]:
        at = row["frame"]
        if not 1 <= at < frame or row["track_id"] != track["track_id"]:
            raise ValueError("Invalid causal regular history")
        previous = clear[at - 1]
        match = previous["outputs"].get(str(track["track_id"]), {})
        gid = match.get("matched_gt")
        if gid is not None and overlap(row["raw_xyxy"], xywh([previous["gt_boxes"][str(gid)]])[0]) >= .5:
            history[gid] += 1
    # A single stable identity requires two regular raw+CLEAR supporting frames.
    return next(iter(history)) if len(history) == 1 and next(iter(history.values())) >= 2 else None


def label_identity(obs, target, gt):
    if target not in gt:
        return "unknown"
    ids = list(gt)
    scores = iou([obs["native"]], [gt[k] for k in ids])[0]
    maximum = float(scores.max())
    support = [k for k, score in zip(ids, scores, strict=True) if maximum >= .5 and abs(float(score) - maximum) <= 1e-12]
    if len(support) != 1:
        return "unknown"
    return "same" if support[0] == target else "other"


def auxiliary(row, calibration):
    modality = row["modality"]
    calibration = calibration[modality]
    currents = []
    for n, det in enumerate(row["detections"]):
        if det["row_id"] != n:
            raise ValueError("Auxiliary source row did not preserve ordering")
        native = np.asarray(det["xyxy"], dtype=float)
        if native.shape != (4,) or not np.isfinite(native).all() or np.any(native[2:] <= native[:2]):
            raise ValueError("Invalid auxiliary native box")
        clipped = np.minimum(np.maximum(native, 0), [640, 512, 640, 512])
        if np.any(clipped[2:] <= clipped[:2]):
            continue
        q = float(np.interp(det["score"], calibration["score_thresholds"], calibration["q_thresholds"]))
        center = (native[:2] + native[2:]) / 2
        currents.append(dict(modality=modality, row_id=n, score=det["score"], q=q, native=native.tolist(),
                             mapped=clipped.tolist(), center=center.tolist()))
    return currents


def groups(candidates):
    if not candidates:
        return [], set()
    mapped = boxes([c["mapped"] for c in candidates])
    centers = np.asarray([row["center"] for row in candidates])
    sides = np.min(mapped[:, 2:] - mapped[:, :2], axis=1)
    distance = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    adjacency = (iou(mapped, mapped) >= .9) & (distance <= .1 * np.minimum(sides[:, None], sides[None, :]))
    pending = set(range(len(candidates)))
    groups, ambiguous = [], set()
    while pending:
        seed = min(pending)
        component, frontier = {seed}, [seed]
        while frontier:
            node = frontier.pop()
            new = set(np.flatnonzero(adjacency[node])) - component
            component.update(new)
            frontier.extend(sorted(new))
        pending.difference_update(component)
        members = sorted(component)
        if not adjacency[np.ix_(members, members)].all():
            ambiguous.update(members)
        else:
            groups.append(members)
    return groups, ambiguous


def posterior(track, center, kf):
    mean = np.asarray(track["selected"]["mean"], dtype=float)
    cov = np.asarray(track["selected"]["covariance"], dtype=float)
    # Projecting zero prior covariance isolates the pinned KF observation noise R.
    _, projected_noise = kf.project(mean, np.zeros_like(cov))
    r = projected_noise[:2, :2]
    gain = np.linalg.solve(cov[:2, :2] + r, cov[:2, :]).T
    update = mean + gain @ (np.asarray(center) - mean[:2])
    residual = np.eye(8)
    residual[:, :2] -= gain
    post_cov = residual @ cov @ residual.T + gain @ r @ gain.T
    if (not np.isfinite(update).all() or not np.isfinite(post_cov).all()
            or np.any(update[2:4] <= 0) or np.linalg.eigvalsh((post_cov + post_cov.T) / 2)[0] < -1e-7):
        return None
    half = update[2:4] / 2
    return np.r_[update[:2] - half, update[:2] + half].tolist()


def candidates_for(tracks, all_aux, owner, backup_guard, kf):
    aux_groups, ambiguous = groups(all_aux)
    aux_owner = (iou([r["mapped"] for r in all_aux], owner) >= .9).any(axis=1)
    edges = {}
    rejected = Counter()
    for ti, track in enumerate(tracks):
        selected = track["selected"]["xyxy"]
        half = np.asarray(track["selected"]["mean"][2:4]) / 2
        scores = []
        rejected["ambiguous_group"] += len(ambiguous)
        for gi, members in enumerate(aux_groups):
            # Protect the entire physical group when any member is already owned.
            if any(aux_owner[ci] for ci in members):
                rejected["near_owned_group"] += len(members)
                continue
            for ci in members:
                obs = all_aux[ci]
                if obs["q"] < .25:
                    rejected["q_floor"] += 1
                    continue
                center = np.asarray(obs["center"])
                proxy = np.r_[center - half, center + half].tolist()
                similarity = overlap(proxy, selected)
                anchor = overlap(proxy, track["anchor"]["xyxy"])
                backup = overlap(proxy, track["backup"]["xyxy"])
                cost = .5 * (1 - similarity) + .5 * (1 - obs["q"])
                if min(similarity, anchor, backup if backup_guard else 1.) < .5:
                    rejected["geometry"] += 1
                elif cost >= .5:
                    rejected["dummy_cost"] += 1
                else:
                    scores.append((cost, gi, ci, proxy, similarity, anchor, backup))
        ordered_groups = {}
        for item in sorted(scores, key=lambda x: x[:3]):
            ordered_groups.setdefault(item[1], []).append(item)
        for gi, options in list(ordered_groups.items())[:5]:
            # Preserve competing sources; do not choose a within-group exact tie.
            if len(options) > 1 and abs(options[0][0] - options[1][0]) <= 1e-12:
                rejected["same_group_tie"] += 1
                continue
            for cost, _, ci, proxy, selected_iou, anchor_iou, backup_iou in options:
                pred = posterior(track, all_aux[ci]["center"], kf)
                if pred is not None:
                    edges.setdefault((ti, gi), []).append(
                        dict(aux=all_aux[ci], cost=cost, proxy=proxy, posterior=pred,
                             selected_iou=selected_iou, anchor_iou=anchor_iou, backup_iou=backup_iou))
                else:
                    rejected["posterior_invalid"] += 1
        rejected["top5"] += max(0, len(ordered_groups) - 5)
    matrix = np.full((len(tracks), len(aux_groups) + len(tracks)), 1000.)
    for i in range(len(tracks)):
        matrix[i, len(aux_groups) + i] = .5
    for key, choices in edges.items():
        matrix[key] = choices[0]["cost"]
    # Reject exact tied competing edges before assignment, independent of row ordering.
    for ti, gi in edges:
        val = matrix[ti, gi]
        equal_row = np.count_nonzero(np.isclose(matrix[ti, :len(aux_groups)], val, atol=1e-12, rtol=0))
        equal_col = np.count_nonzero(np.isclose(matrix[:, gi], val, atol=1e-12, rtol=0))
        if equal_row > 1 or equal_col > 1:
            rejected["assignment_tie"] += 1
    tied = [(ti, gi) for ti, gi in edges if
            np.count_nonzero(np.isclose(matrix[ti, :len(aux_groups)], matrix[ti, gi], atol=1e-12, rtol=0)) > 1 or
            np.count_nonzero(np.isclose(matrix[:, gi], matrix[ti, gi], atol=1e-12, rtol=0)) > 1]
    for key in tied:
        matrix[key] = 1000.
    selected = {}
    if tracks:
        ii, jj = linear_sum_assignment(matrix)
        for i, j in zip(ii, jj, strict=True):
            if matrix[i, j] < .5:
                selected[int(i)] = edges[int(i), int(j)][0]
    return edges, selected, rejected


def counters_to_csv(path, rows):
    fields = sorted({key for row in rows for key in row if key != "scope"})
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, ["scope", *fields])
        writer.writeheader()
        writer.writerows({"scope": row["scope"], **{key: row.get(key, 0) for key in fields}} for row in rows)


def run(args):
    root = args.run
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    project = args.project
    integrations = project / "integrations"
    m0 = integrations / R42
    bundle = load(checked(m0 / "prediction_bundle.json", PREDICTION_SHA))
    settings = bundle["settings"]
    sys.path[:0] = [str(args.source), str(Path(settings["runtime_root"]) / "tracking_runtime")]
    from botsort_plus.io import detection_fingerprint, read_detection_cache
    from boxmot.motion.kalman_filters.aabb.xywh_kf import KalmanFilterXYWH

    kf = KalmanFilterXYWH()
    risk = root / "m0_full"
    parity = load(risk / "sampler_parity.json")
    lengths = bundle["sequences"]
    if parity["status"] != "R0_M0_SAMPLER_PARITY_PASS" or parity["sequences"] != lengths or parity["total_frames"] != 12590:
        raise ValueError("Full M0 output parity is required")
    mapping = load(checked(root / "assets/mapping.json", MAPPING_SHA))
    if mapping["matrix"] != np.eye(3).tolist() or mapping["status"] != "COARSE_R0_ONLY":
        raise ValueError("This offline audit uses the locked nominal identity coordinates")
    aux_cache = root / "aux_cache"
    manifests = {mod: load(aux_cache / mod / "manifest.json") for mod in "VT"}
    if any(row["status"] != "COMPLETE" or row["scope"] != "all" for row in manifests.values()):
        raise ValueError("Full auxiliary detection coverage is required")
    calibration_path = root / "calibration/calibration_lock.json"
    lock = load(calibration_path)
    calibration = lock["modalities"]
    if lock["status"] != "LOCKED":
        raise ValueError("Training-side calibration is incomplete")
    for mod in "VT":
        scores, q = [np.asarray(calibration[mod][key]) for key in ("score_thresholds", "q_thresholds")]
        if len(scores) < 2 or len(scores) != len(q) or np.any(np.diff(scores) <= 0) or np.any(np.diff(q) < 0):
            raise ValueError("Invalid frozen calibration model")
    clear_root = integrations / CLEAR
    clear_receipt = load(clear_root / "clear_complete.json")
    if clear_receipt["sequences"] != lengths or clear_receipt["pooled"]["Final"]["FN"] != 116724:
        raise ValueError("Exact baseline CLEAR evidence is required")
    frozen = load(m0 / "BG_W0/protocols/evidence_both.json")
    combined, rejected = Counter(), Counter()
    per_size = defaultdict(Counter)
    per_sequence, cases = [], defaultdict(list)
    labels = out / "conditioned_labels"
    labels.mkdir()
    for seq, nframes in lengths.items():
        risk_receipt = parity["verified"][seq]
        f_path = Path(settings["baseline_root"]) / "detections" / (seq + ".json.gz")
        f_cache = read_detection_cache(f_path)
        if detection_fingerprint(f_cache) != frozen["detection_fingerprints"][seq]:
            raise ValueError(f"Primary detector cache changed: {seq}")
        clear_proof = load(checked(clear_root / "clear" / f"{seq}.receipt.json",
                                   clear_receipt["clear_sha256"][seq]["receipt_sha256"]))
        if clear_proof["input_hashes"]["Final"]["mot"] != frozen["output_prediction_hashes"][seq]:
            raise ValueError(f"CLEAR ledger has a different M0 trajectory: {seq}")
        clear_pack = load_gz(checked(clear_root / "clear" / f"{seq}.json.gz", clear_proof["ledger_sha256"]))["Final"]
        clear = clear_pack["frames"]
        ir_native = native_ir_gt(project / "data/official_gt/GT/GT_01/test" / seq / "gt/gt.txt")
        risk_path = checked(risk / "risk" / f"{seq}.jsonl.gz", risk_receipt["risk_sha256"])
        paths = [manifest_cache(aux_cache, mod, seq, manifests[mod], nframes) for mod in "VT"]
        ctr = Counter()
        with (
            gzip.open(risk_path, "rt") as states,
            gzip.open(paths[0], "rt") as rgb,
            gzip.open(paths[1], "rt") as ir,
            gzip.open(labels / f"{seq}.jsonl.gz", "wt", encoding="utf-8") as ledger,
        ):
            for index, (f, risk_json, rgb_json, ir_json, match) in enumerate(zip(
                    f_cache["frames"], states, rgb, ir, clear, strict=True), 1):
                shot, v, t = map(json.loads, (risk_json, rgb_json, ir_json))
                if any(row["frame"] != index for row in (f, shot, v, t, match)) or len(clear) != nframes:
                    raise ValueError("Frame clocks differ")
                if any(row["sequence"] != seq or row["native_shape"] != [512, 640] for row in (v, t)):
                    raise ValueError("Auxiliary frame pairing differs")
                ctr["input_frames"] += 1
                obs = auxiliary(v, calibration) + auxiliary(t, calibration)
                misses = sorted(set(map(int, match["gt_ids"])) - set(map(int, match["coverage"])))
                gt = {gid: xywh([match["gt_boxes"][str(gid)]])[0].tolist() for gid in map(int, match["gt_ids"])}
                miss_boxes = [gt[g] for g in misses]
                primary = np.asarray(f["detections"], dtype=np.float32).astype(float).reshape(-1, 6)
                f_match = iou(miss_boxes, primary[:, :4]) >= .5
                v_obs, t_obs = ([row for row in obs if row["modality"] == mod] for mod in "VT")
                v_sim = iou(miss_boxes, [x["mapped"] for x in v_obs])
                t_sim = iou(miss_boxes, [x["mapped"] for x in t_obs])
                has_v, has_t = (v_sim >= .5).any(axis=1), (t_sim >= .5).any(axis=1)
                current_ir = ir_native.get(index, {})
                ir_keys = list(current_ir)
                native_sim = iou([current_ir[g] for g in ir_keys], [x["native"] for x in t_obs])
                native_hit_matrix = native_sim >= .5
                ir_offset = {gid: off for off, gid in enumerate(ir_keys)}
                native_hit_keys = {g for g, hit in zip(ir_keys, native_hit_matrix.any(axis=1), strict=True) if hit}
                for j, gid in enumerate(misses):
                    available_f = f_match[j]
                    group = per_size[size_bucket(gt[gid])]
                    t_native = gid in native_hit_keys
                    same_row_mapped = t_native and (native_hit_matrix[ir_offset[gid]] & (t_sim[j] >= .5)).any()
                    flags = dict(all_m0_fn=True, F_any=available_f.any(), F_regular=(available_f & (primary[:, 4] > .1)).any(),
                                 F_S0=(available_f & (primary[:, 4] <= .1)).any(), V_mapped=has_v[j], T_mapped=has_t[j],
                                 V_only=has_v[j] and not has_t[j], T_only=has_t[j] and not has_v[j], both=has_v[j] and has_t[j],
                                 any_aux=has_v[j] or has_t[j], neither=not has_v[j] and not has_t[j],
                                 aux_when_F_absent=(has_v[j] or has_t[j]) and not available_f.any(),
                                 IR_same_id_native=t_native, IR_native_no_RGB_mapped=t_native and not has_t[j],
                                 IR_native_no_same_row_mapped=t_native and not same_row_mapped,
                                 IR_mapped_without_paired_gt=has_t[j] and gid not in current_ir)
                    for key, present in flags.items():
                        if present:
                            ctr[key] += 1
                            group[key] += 1
                    key = ("IR_mapping_loss" if t_native and not same_row_mapped else
                           "all_FN_both" if has_v[j] and has_t[j] else
                           "all_FN_IR_only" if has_t[j] else "all_FN_RGB_only" if has_v[j] else None)
                    if key and len(cases[key]) < 2 and not any(item["sequence"] == seq for item in cases[key]):
                        v_idx = int(v_sim[j].argmax()) if has_v[j] else None
                        t_idx = (int(native_sim[ir_offset[gid]].argmax()) if key == "IR_mapping_loss" else
                                 int(t_sim[j].argmax()) if has_t[j] else None)
                        cases[key].append(dict(sequence=seq, frame=index, gt_id=gid, gt_rgb=gt[gid],
                            gt_ir=current_ir.get(gid), rgb_image=v["source_image_relpath"], ir_image=t["source_image_relpath"],
                            V=v_obs[v_idx] if v_idx is not None else None, T=t_obs[t_idx] if t_idx is not None else None,
                            V_rgb_iou=float(v_sim[j, v_idx]) if v_idx is not None else None,
                            T_rgb_iou=float(t_sim[j, t_idx]) if t_idx is not None else None))
                ir_only = set(current_ir) - gt.keys()
                ctr["IR_label_without_RGB_gt"] += len(ir_only)
                ctr["IR_detected_without_RGB_gt"] += len(ir_only & native_hit_keys)
                tracks = [track for track in shot["risk"] if track["eligible"]]
                ctr["eligible_track_frames"] += len(tracks)
                identities = [anchor_gt(track, index, clear) for track in tracks]
                gs = {g for g in identities if g in misses}
                ctr["eligible_anchored_m0_fn"] += len(gs)
                ctr["eligible_unknown_identity"] += sum(g is None for g in identities)
                ctr["eligible_track_anchor_not_current_miss"] += sum(g is not None and g not in misses for g in identities)
                if not tracks:
                    continue
                guard = bool(shot["gmc"].get("backup_guard_active", False))
                owner = [r["xyxy"] for r in shot["protected_boxes"]]
                edges, selection, refuses = candidates_for(tracks, obs, owner, guard, kf)
                rejected.update(refuses)
                matrix_by_track = defaultdict(list)
                for (ti, group_id), rows in edges.items():
                    matrix_by_track[ti].extend(dict(row, group_id=group_id) for row in rows)
                got = defaultdict(set)
                for i, (track, gid) in enumerate(zip(tracks, identities, strict=True)):
                    own_rows = matrix_by_track[i]
                    selected = selection.get(i)
                    ctr["eligible_rows_with_geometry_assignment"] += bool(own_rows)
                    if selected:
                        ctr[f"selected_{selected['aux']['modality']}"] += 1
                    if gid not in gs:
                        if gid is None and selected is not None:
                            ctr["assigned_unknown_identity"] += 1
                            if len(cases["unknown_identity"]) < 2:
                                cases["unknown_identity"].append(dict(sequence=seq, frame=index, track_id=track["track_id"],
                                    gt_id=None, selected=selected, rgb_image=v["source_image_relpath"],
                                    ir_image=t["source_image_relpath"]))
                        continue
                    target = gt[gid]
                    strict_opportunities = set()
                    def mark(row):
                        m = row["aux"]["modality"]
                        identity = label_identity(row["aux"], gid, gt if m == "V" else current_ir)
                        raw = overlap(row["aux"]["mapped"], target)
                        proxy = overlap(row["proxy"], target)
                        post = overlap(row["posterior"], target)
                        if identity == "same" and post >= .5:
                            strict_opportunities.add(m)
                        return dict(row, gt_raw_iou=raw, gt_proxy_iou=proxy, gt_posterior_iou=post,
                                    identity_label=identity, native_identity_supported=identity == "same")
                    evaluated = [mark(x) for x in own_rows]
                    choice = mark(selected) if selected is not None else None
                    for row in evaluated:
                        mod = row["aux"]["modality"]
                        for metric in ("raw", "proxy", "posterior"):
                            if row[f"gt_{metric}_iou"] >= .5:
                                got[f"eligible_{mod}_{metric}_iou50"].add(gid)
                        if row["native_identity_supported"] and row["gt_posterior_iou"] >= .5:
                            got[f"eligible_{mod}_native_and_post_iou50"].add(gid)
                    if choice is not None:
                        got["eligible_any_gt_assigned"].add(gid)
                        got["assigned_identity_" + choice["identity_label"]].add(gid)
                        if choice["gt_posterior_iou"] >= .5:
                            got["assigned_posterior_iou50"].add(gid)
                            if choice["native_identity_supported"]:
                                got["assigned_native_supported_posterior_iou50"].add(gid)
                                got[f"assigned_{choice['aux']['modality']}_native_supported_posterior_iou50"].add(gid)
                        else:
                            got["assigned_posterior_below50"].add(gid)
                    category = {frozenset(("T",)): "IR_only", frozenset(("V",)): "RGB_only",
                                frozenset(("V", "T")): "both"}.get(frozenset(strict_opportunities))
                    if category is None and gid in native_hit_keys:
                        category = "IR_native_but_no_feasible_posterior"
                    row = dict(sequence=seq, frame=index, track_id=track["track_id"], gt_id=gid, gt_rgb=target,
                               gt_ir=current_ir.get(gid), category=category, selected=choice,
                               rgb_image=v["source_image_relpath"], ir_image=t["source_image_relpath"],
                               gated_candidate_count=len(evaluated), edges=evaluated)
                    if category and len(cases[category]) < 3 and not any(
                            item["sequence"] == seq and item["gt_id"] == gid for item in cases[category]):
                        cases[category].append({k: val for k, val in row.items() if k != "edges"})
                    ledger.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                v_keys = got["eligible_V_native_and_post_iou50"]
                t_keys = got["eligible_T_native_and_post_iou50"]
                got["eligible_V_only_native_and_post_iou50"] = v_keys - t_keys
                got["eligible_T_only_native_and_post_iou50"] = t_keys - v_keys
                got["eligible_both_native_and_post_iou50"] = t_keys & v_keys
                got["eligible_either_native_and_post_iou50"] = t_keys | v_keys
                for key, hits in got.items():
                    ctr[key] += len(hits)
                for gid in gs:
                    group = per_size[size_bucket(gt[gid])]
                    group["eligible_anchored_m0_fn"] += 1
                    for key, hits in got.items():
                        group[key] += gid in hits
        if ctr["all_m0_fn"] != clear_pack["counts"]["FN"] or ctr["input_frames"] != nframes:
            raise ValueError(f"Denominator differs from archived CLEAR at {seq}")
        combined.update(ctr)
        per_sequence.append(dict(scope=seq, **ctr))
        print(f"{seq} {nframes} frames, FN={ctr['all_m0_fn']}, eligible={ctr['eligible_anchored_m0_fn']}", flush=True)
    if combined["all_m0_fn"] != 116724 or combined["input_frames"] != 12590:
        raise ValueError("M0 total denominator differs")
    counters_to_csv(out / "per_sequence.csv", per_sequence)
    counters_to_csv(out / "by_size.csv", [dict(scope=label, **per_size[label]) for label in SIZE_LABELS])
    write(out / "case_index.json", dict(status="OFFLINE_CASE_INDEX", model_review="PENDING", manual_review="PENDING",
                                        cases={key: rows for key, rows in cases.items()}))
    report = dict(status="R0_OFFLINE_COMPLETE", m0_frames=12590, m0_fn=116724,
                  mapping_validity=mapping["status"], base_trackeval_commit=clear_receipt["trackeval_commit"],
                  sampler_parity_sha256=sha(risk / "sampler_parity.json"), mapping_sha256=MAPPING_SHA,
                  calibration_sha256=sha(calibration_path), aux_manifest_hashes={
                      mod: sha(aux_cache / mod / "manifest.json") for mod in "VT"},
                  all_counts=dict(combined), edge_rejections=dict(rejected),
                  case_groups={key: len(val) for key, val in cases.items()},
                  protocol=dict(geometry_proxy_iou_floor=.5, quality_floor=.25, owner_iou=.9,
                                cluster_iou=.9, cluster_relative_center_limit=.1,
                                max_groups=5, assignment="one-to-one with row dummies and exact tie rejection",
                                geometry_scope="nominal identity in the pre-registered pixel coordinates",
                                candidate_ops="offline private Joseph update only, original M0 untouched"))
    write(out / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
