"""Run the requested R1 four-arm replay on the fixed VT-Tiny-MOT inputs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from assets import (ARMS, CONTROL, METHOD, PRIMARY, REFERENCE_SHA, R41_SHA, R0_PARITY_SHA, SMOKE,
                    checked, make_prediction_bundle, read, require, runtime_pins, sha, write)


MAIN_ARMS = ("M0", "M1", "M2", "M3")
STREAMS = dict(mot=("trackers", "data", ".txt"), native_events=("events", "", ".jsonl"),
               state_chain=("states", "", ".sha256"), weak_events=("wem_events", "", ".jsonl"),
               native_decisions=("decisions", "", ".jsonl"))


def path_of(root, stream, seq):
    directory, subdir, suffix = STREAMS[stream]
    return root / directory / METHOD / subdir / (seq + suffix)


def audit_path(root, seq):
    return root / "tcmo_events" / METHOD / (seq + ".jsonl.gz")


def include_source(path):
    path = Path(path).resolve()
    sys.path[:0] = [str(path), str(path / "tools")]
    return path


def prediction(args):
    source = include_source(args.source)
    chosen = args.sequences
    bundle = read(args.bundle, args.digest)
    require(set(bundle) == {"schema", "w0_bundle", "w0_bundle_sha256", "sequences", "source_commit", "primary",
                            "auxiliary", "mapping", "calibration_sha256", "rules", "code"}
            and bundle["schema"] == "tcmo_r1_prediction_v1"
            and bundle["primary"] == PRIMARY and bundle["w0_bundle_sha256"] == R41_SHA,
            "Expected the prediction-only R1 bundle")
    require(chosen and len(chosen) == len(set(chosen)) and set(chosen) <= set(bundle["sequences"]), "Invalid arm scope")
    for rel, digest in bundle["code"].items():
        checked(Path(__file__).parent / rel, digest)
    original = read(bundle["w0_bundle"], R41_SHA)
    from tools.research.wem_r41 import batch

    settings = original["settings"]
    require(set(settings) <= set(batch.PREDICTION_KEYS), "Unexpected evaluation inputs in W0 prediction settings")
    sys.path.insert(0, str(Path(settings["runtime_root"]) / "tracking_runtime"))
    import boxmot
    runtime_pins(boxmot, source, original)
    worker = batch.predictor("W0", original)
    from tcmo_online import make_loop

    require(not args.output.exists(), f"Use a clean arm directory: {args.output}")
    manifests = {}
    worker._r41_closed = make_loop(args.arm, bundle, manifests)
    status = worker.run(settings, METHOD, args.output, chosen, probe_mode="off")
    protocol_path = args.output / "protocols" / (METHOD + ".json")
    protocol = read(protocol_path)
    scope = {seq: bundle["sequences"][seq] for seq in chosen}
    require(status == 0 and protocol["status"] == "COMPLETE" and protocol["sequences"] == scope
            and set(manifests) == set(scope), "R1 replay ended before all requested sequences")
    write(args.output / "run_receipt.json", dict(
        status="R1_REPLAY_COMPLETE", scope=scope, arm=args.arm, source_modalities=ARMS[args.arm],
        ground_truth_read=False, state_feedback=args.arm not in CONTROL, bundle_sha256=args.digest,
        protocol_sha256=sha(protocol_path), sequence_audit=manifests,
    ))


def probe_math():
    from association import assign, center_update
    from boxmot.motion.kalman_filters.aabb.xywh_kf import KalmanFilterXYWH

    kf = KalmanFilterXYWH()
    mean = np.array([40., 60., 10., 20., 3., -1., 0., 0.])
    cov = np.eye(8)
    cov[0, 4] = cov[4, 0] = .4
    cov[1, 5] = cov[5, 1] = .25
    updated, post, noise = center_update(kf, mean, cov, [41, 59])
    expected_noise = np.diag(np.square(kf._get_measurement_noise_std(mean, 1.)[:2]))
    require(np.array_equal(noise, expected_noise) and np.linalg.eigvalsh(post).min() >= 0
            and np.allclose(updated, mean + cov[:, :2] @ np.linalg.solve(cov[:2, :2] + noise, [1., -1.]))
            and np.array_equal(center_update(kf, mean, cov, mean[:2])[0], mean)
            and center_update(kf, mean, cov, [float("nan"), 0]) is None, "Center KF test failed")
    box = [35, 50, 45, 70]
    track = dict(id=1, selected=box, anchor=box, backup=box, mean=mean, covariance=cov)
    v = dict(key=["synthetic", 1, "V", 0], modality="V", mapped=box, center=[40, 60], q=.75)
    t = dict(v, key=["synthetic", 1, "T", 0], modality="T", q=.8)
    picked, = assign([track], [v, t], [], False, kf, Counter())
    require(picked["candidate"] == t and len(picked["group"]) == 2
            and not assign([track], [v, dict(t, q=.75)], [], False, kf, Counter())
            and not assign([track], [v, t], [box], False, kf, Counter())
            and not assign([dict(track, backup=[5, 5, 8, 8])], [t], [], True, kf, Counter())
            and not assign([track, dict(track, id=2)], [v], [], False, kf, Counter()),
            "Ownership, duplicate grouping, dummy, or tie test failed")
    print("R1 synthetic center KF and assignment checks passed", flush=True)


def prefix_digest(path, stream, boundary):
    digest = hashlib.sha256()
    with path.open("rb") as lines:
        for line in lines:
            if stream == "mot":
                frame = int(line.split(b",", 1)[0])
            elif stream == "state_chain":
                frame = int(line.split(b" ", 1)[0])
            else:
                frame = json.loads(line).get("frame")
            if frame is not None and frame < boundary:
                digest.update(line)
    return digest.hexdigest()


def audit_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def verify_arm(out, arm, chosen, bundle, reference_root, parity, baseline):
    from experiments.vttiny_gmc.round3_joint.common import assert_same_inputs
    from tools.evaluate_botsort_plus import _check_mot

    folder = out / arm
    old = read(reference_root / "protocols" / (METHOD + ".json"), REFERENCE_SHA)
    receipt = read(folder / "run_receipt.json")
    protocol_path = folder / "protocols" / (METHOD + ".json")
    protocol = read(protocol_path, receipt["protocol_sha256"])
    lengths = {seq: bundle["sequences"][seq] for seq in chosen}
    require(receipt["status"] == "R1_REPLAY_COMPLETE" and receipt["arm"] == arm
            and receipt["scope"] == lengths == protocol["sequences"] and protocol["status"] == "COMPLETE"
            and tuple(receipt["source_modalities"]) == ARMS[arm] and not receipt["ground_truth_read"]
            and receipt["state_feedback"] == (arm not in CONTROL) and old["config"] == protocol["config"],
            f"R1 replay contract differs: {arm}")
    assert_same_inputs(old, protocol, chosen)
    records, totals = {}, Counter()
    for seq, frames in lengths.items():
        _check_mot(path_of(folder, "mot", seq), frames)
        camera = protocol["joint_batch"]["camera_manifests"][seq]
        old_camera = old["joint_batch"]["camera_manifests"][seq]
        require(camera["mode"] == "cached" and camera["frames"] == frames and camera["source"] == old_camera["source"],
                f"Different cached GMC: {arm}/{seq}")
        hashes = {kind: sha(path_of(folder, kind, seq)) for kind in STREAMS}
        require(hashes["mot"] == protocol["output_prediction_hashes"][seq], f"Changed MOT output: {arm}/{seq}")
        if arm in CONTROL:
            for kind, actual in hashes.items():
                expected = parity["verified"][seq]["paired_streams_sha256"][kind]
                require(actual == expected == sha(path_of(reference_root, kind, seq)),
                        f"TCMO no-commit parity failure: {arm}/{seq}/{kind}")
        audit = receipt["sequence_audit"][seq]
        current = checked(audit_path(folder, seq), audit["sha256"])
        counts = Counter()
        first_commit = first_state = None
        for frame, row in enumerate(audit_records(current), 1):
            require(row["sequence"] == seq and row["frame"] == frame, "Wrong TCMO run audit clock")
            counts.update(row["counts"])
            commits = [ev for ev in row["events"] if ev["state_committed"]]
            source_keys = [tuple(key) for ev in row["events"] for key in ev["group_keys"]]
            require(len(set(source_keys)) == len(source_keys), "Duplicated physical candidate group")
            require(all(ev["source_key"][2] in ARMS[arm] and ev["source_key"][:2] == [seq, frame]
                        and ev["primary_det_index"] is None for ev in row["events"]), "Unexpected selected source key")
            if commits and first_commit is None:
                first_commit, first_state = frame, row["post_w0_pre_tcmo_sha256"]
        require(counts["frames"] == frames and dict(counts) == audit["counts"], f"Incomplete audit: {arm}/{seq}")
        require(arm not in CONTROL or first_commit is None, "Technical control committed an auxiliary observation")
        if first_commit is not None:
            old_snapshot = next(row for row in audit_records(audit_path(baseline, seq)) if row["frame"] == first_commit)
            require(first_state == old_snapshot["post_w0_pre_tcmo_sha256"] and first_state is not None,
                    f"State differs before the first auxiliary commit: {arm}/{seq}")
            for kind in STREAMS:
                require(prefix_digest(path_of(folder, kind, seq), kind, first_commit) ==
                        prefix_digest(path_of(baseline, kind, seq), kind, first_commit),
                        f"Prediction changed before an auxiliary commit: {arm}/{seq}/{kind}")
        elif arm not in CONTROL:
            require(hashes == {kind: sha(path_of(baseline, kind, seq)) for kind in STREAMS},
                    f"An arm with no auxiliary commit changed baseline output: {arm}/{seq}")
        totals.update(counts)
        records[seq] = dict(hashes=hashes, tcmo_sha256=audit["sha256"], counts=dict(counts), first_commit=first_commit)
    return dict(sequences=len(chosen), frames=sum(lengths.values()), totals=dict(totals), sequence=records,
                five_stream_parity=arm in CONTROL, protocol_sha256=receipt["protocol_sha256"])


def launch(root, out, arm, seqs, source, bundle_path, bundle_sha):
    folder = out / arm
    if (folder / "run_receipt.json").is_file():
        require(read(folder / "run_receipt.json")["bundle_sha256"] == bundle_sha, "Existing arm has another input lock")
        return
    print(f"Starting {out.name}/{arm} with {len(seqs)} sequences", flush=True)
    command = [sys.executable, "-Bu", str(Path(__file__).resolve()), "_predict",
               "--source", str(source), "--bundle", str(bundle_path), "--digest", bundle_sha,
               "--output", str(folder), "--arm", arm, "--sequences", *seqs]
    log = out / f"{arm}.log"
    with log.open("xb") as stream:
        try:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError:
            print(log.read_bytes()[-5500:].decode(errors="replace"), flush=True)
            raise
    print(f"Finished {out.name}/{arm}", flush=True)


def stage(args):
    source, root = include_source(args.source), args.root
    parent = root / "prediction_bundle.json"
    bundle = make_prediction_bundle(source, args.r0, args.r41, args.r42)
    write(parent, bundle)
    digest = sha(parent)
    reference = args.r42 / "BG_W0"
    parity = read(args.r0 / "m0_full/sampler_parity.json", R0_PARITY_SHA)
    sys.path.insert(0, str(Path(read(bundle["w0_bundle"], R41_SHA)["settings"]["runtime_root"]) / "tracking_runtime"))
    if args.action == "evaluate":
        from offline import evaluate
        return evaluate(args, bundle)
    probe_math()
    out = root / args.action
    out.mkdir(exist_ok=True)
    chosen = SMOKE if args.action == "smoke" else tuple(bundle["sequences"])
    arms = ("shadow", "force_reject", "M1", "M2", "M3") if args.action == "smoke" else ("M1", "M2", "M3")
    if args.action == "full":
        smoke = read(root / "smoke/verification.json")
        require(smoke["status"] == "R1_SMOKE_PASS" and smoke["bundle_sha256"] == digest
                and smoke["lengths"] == {seq: bundle["sequences"][seq] for seq in SMOKE},
                "All full replays require the four-sequence technical gate")
    launch(root, out, "M0", chosen, source, parent, digest)
    checks = {"M0": verify_arm(out, "M0", chosen, bundle, reference, parity, out / "M0")}
    if args.action == "full":
        require(checks["M0"]["totals"]["eligible_tracks"] == sum(
            row["counts"]["eligible"] for row in parity["verified"].values()), "R1 off eligibility differs from R0")
    print(f"{out.name} M0 PASS, {len(chosen) * len(STREAMS)} frozen streams", flush=True)
    with ThreadPoolExecutor(max_workers=min(len(arms), 4)) as pool:
        jobs = {arm: pool.submit(launch, root, out, arm, chosen, source, parent, digest) for arm in arms}
        for arm, future in jobs.items():
            future.result()
            checks[arm] = verify_arm(out, arm, chosen, bundle, reference, parity, out / "M0")
    if args.action == "smoke":
        for seq in chosen:
            require(sha(audit_path(out / "shadow", seq)) == sha(audit_path(out / "force_reject", seq)),
                    f"Read-only controls disagree: {seq}")
        require(sum(checks["force_reject"]["totals"].get("would_commit_" + mod, 0) for mod in "VT") > 0,
                "Technical smoke did not exercise a rejected state-update transaction")
    status = "R1_SMOKE_PASS" if args.action == "smoke" else "R1_FOUR_ARM_REPLAY_PASS"
    write(out / "verification.json", dict(status=status, bundle_sha256=digest,
          lengths={seq: bundle["sequences"][seq] for seq in chosen}, streams=list(STREAMS), checks=checks))
    print(status, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for stage_name in ("smoke", "full", "evaluate"):
        command = sub.add_parser(stage_name)
        for key in ("source", "r0", "r41", "r42", "root"):
            command.add_argument("--" + key, type=Path, required=True)
    child = sub.add_parser("_predict")
    for key in ("source", "bundle", "output"):
        child.add_argument("--" + key, type=Path, required=True)
    child.add_argument("--digest", required=True)
    child.add_argument("--arm", choices=ARMS, required=True)
    child.add_argument("--sequences", nargs="+", required=True)
    args = parser.parse_args()
    return prediction(args) if args.action == "_predict" else stage(args)


if __name__ == "__main__":
    main()
