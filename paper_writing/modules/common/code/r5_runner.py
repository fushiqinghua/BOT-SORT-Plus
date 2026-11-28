"""Run the frozen 2×2×2 B, G_core, W0 thesis comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


COMMIT = "6451312bf8c96d66291cf3a850d9f1770998331c"
R41 = "3132e69fcca86ac5ce6d59271b2dff38454fc628"
SMOKE = ("DJI_0030_2", "DJI_0169_3", "DJI_0109_1", "DJI_0173_2", "DJI_0221_2", "DJI_0028_3", "DJI_0339_2")
BITS = {"N": (0, 0, 0), "B": (1, 0, 0), "G": (0, 1, 0), "W": (0, 0, 1), "BG_core": (1, 1, 0),
        "BW": (1, 0, 1), "GW": (0, 1, 1), "BG_core_W": (1, 1, 1)}
ROLES = {"N": "native_botsort", "G": "native_botsort", "BG_core": "B_early_moderate_dual_low"}
MODES = ("off", "shadow", "force_reject", "W0")
PROTOCOL_SHAS = {
    "N": "fbe726f6c381118c6b2f5aa468f78dde70788492adba36abb17c8ed8e55c6287",
    "W": "ba9add6dc3eb1698a9fba646a2f309abe2a6b8dc7770c969e1a4b1cb3e8a9450",
    "B": "77a5472a2d90b63f95d6147f0711b38cff465015dfac3fe276d68aec755d2499",
    "BW": "b2560193bc1f65ee1ccbd89830bd60f7a390e3763068c3013ef056e54c2e79b2",
    "G": "984578ffea2db8977ba41797b7a544fdc694971b71089765e51ff16cb3416869",
    "BG_core": "99b3ccbb75ee49bdcfc7b54620926d02e9e8d67eef12f7b0c4c9257412b4894c",
}
BUNDLE_SHA = "557ce26799793b80666d62533ae4ad4b7d37695a131dab9ecbb90612e7009ce0"
EVAL_SHA = "0169dd9f9536f548767a38cd32b9bc29da87715ff7155cc67e71d9917e1ce9b9"


def paths(integrations):
    old = integrations / "vttiny_wem_r41_v1" / R41 / "run/full"
    native = integrations / "vttiny_wem_native_w0/980511f38e2934b1"
    joint = integrations / "b_gmc_joint_r1/full"
    refs = {"N": (native / "run/full/native_off", "native_botsort"),
            "W": (native / "run/full/native_W0", "native_botsort"),
            "B": (old / "B_off", "B_early_moderate"), "BW": (old / "B_W0", "B_early_moderate"),
            "G": (joint, "dual_low"), "BG_core": (joint, "B_early_moderate_dual_low")}
    metrics = ((native / "run/metrics/summary.json", "84041e7a507c857d8461871abf006bd93074060344225648fcc9eee6e7c11e88", {"N":"native_off", "W":"native_W0"}),
               (old / "metrics/summary.json", "a7966bcfc67fea3d7e387084ff7db2d9715f4f3be38cccbc37c670ac67b31a2b", {"B":"B_off", "BW":"B_W0"}),
               (joint / "metrics/summary.json", "aa5e5d2dccaadbddf370b3886934809b908b1ce619b73190e8e8635cce726f3d", {"G":"dual_low", "BG_core":"B_early_moderate_dual_low"}))
    return old, native, refs, metrics


def checked(path, digest):
    from tools.research.wem_r41.assets import read, sha
    if sha(path) != digest:
        raise ValueError(f"Frozen artifact differs: {path}")
    return read(path)


def preflight(source, integrations):
    from tools.research.wem_r41.assets import sha
    from tools.evaluate_botsort_plus import verify_trackeval
    from experiments.vttiny_gmc.round3_joint.common import assert_same_inputs

    archive, native, specs, metric_sources = paths(integrations)
    bundle = checked(archive / "prediction_bundle.json", BUNDLE_SHA)
    inputs = checked(archive / "evaluation_inputs.json", EVAL_SHA)
    lengths = bundle["sequences"]
    if len(lengths) != 30 or sum(lengths.values()) != 12590 or inputs["sequences"] != lengths:
        raise ValueError("Frozen sequence scope differs")
    for rel, expected in bundle["code_sha256"].items():
        if sha(source / rel) != expected:
            raise ValueError(f"Strict W0 source changed since R4.1: {rel}")
    evaluate_sources = verify_trackeval(inputs["trackeval"]["root"], source)
    settings = bundle["settings"]
    for seq in lengths:
        gt = Path(inputs["ground_truth"]["root"]) / seq / "gt/gt.txt"
        if sha(gt) != inputs["ground_truth"]["sha256"][seq]:
            raise ValueError(f"Official GT changed: {seq}")
        for suffix, kind in ((".npz", "features"), (".json", "metadata")):
            if sha(Path(settings["features_dir"]) / (seq + suffix)) != inputs["features"][seq][kind]:
                raise ValueError(f"Original RGB cache changed: {seq}")
        for name in ("native", "adaptive_gmc"):
            camera = settings["warp_sources"][name]
            path = Path(camera["run_dir"]) / "warps" / camera["method"] / (seq + ".jsonl.gz")
            if sha(path) != camera["sha256"][seq]:
                raise ValueError(f"Frozen camera cache changed: {name}/{seq}")
    refs = {}
    for arm, (root, method) in specs.items():
        protocol = checked(root / "protocols" / (method + ".json"), PROTOCOL_SHAS[arm])
        if (protocol["status"] != "COMPLETE" or protocol["sequences"] != lengths
                or bool(protocol["config"]["recovery"]["enabled"]) != bool(BITS[arm][0])):
            raise ValueError(f"Reference does not match its factorial definition: {arm}")
        if arm in ("G", "BG_core"):
            # The frozen historical live run predates the joint worker's schema.
            case = protocol["case_fix"]
            if (protocol["name"] != method or case["method"] != "dual_low" or not case["dual_geometry"]
                    or case["kalman"] != "original" or case["high_center_frames"] != 0):
                raise ValueError(f"Historical core GMC profile differs: {arm}")
        for seq in lengths:
            if sha(root / "trackers" / method / "data" / (seq + ".txt")) != protocol["output_prediction_hashes"][seq]:
                raise ValueError(f"Archived MOT changed: {arm}/{seq}")
        refs[arm] = (root, method, protocol)
    for _, _, protocol in refs.values():
        assert_same_inputs(refs["N"][2], protocol, lengths)
    metrics = {}
    for path, digest, mapping in metric_sources:
        rows = checked(path, digest)["results"]
        metrics.update({(arm, x["sequence"]): {**x, "tracker": arm} for arm, original in mapping.items()
                        for x in rows if x["tracker"] == original})
    return bundle, inputs, refs, metrics, archive, native, evaluate_sources


def predict(args):
    from tools.research.wem_r41 import batch
    from tools.research.wem_r41.assets import read, sha, write

    bundle = checked(args.bundle, BUNDLE_SHA)
    settings = bundle["settings"]
    if set(settings) - set(batch.PREDICTION_KEYS) or set(args.sequences) - set(bundle["sequences"]):
        raise ValueError("Predictor may only receive locked inference inputs and sequences")
    if args.role in ("N", "G"):
        from native_core import predict as run_native
        return run_native(args.source, args.bundle, args.role, args.mode, args.sequences, args.output, args.native_runner)
    if settings.get("runtime_root"):
        sys.path.insert(0, str(Path(settings["runtime_root"]) / "tracking_runtime"))
    batch.legacy_imports()
    from native_core import strict_w0
    with strict_w0():
        status = batch.predictor(args.mode, bundle).run(settings, ROLES[args.role], args.output, args.sequences, probe_mode="off")
    if status:
        raise RuntimeError("BG_core native worker failed")
    p = args.output / "protocols" / (ROLES[args.role] + ".json")
    protocol = read(p)
    joint = protocol["joint_batch"]
    if joint["camera"] != "adaptive_gmc" or not joint["dual_low"] or joint["evidence_both"]:
        raise ValueError("BG_core enabled an unexpected camera policy or R")
    protocol["thesis_r5"] = dict(role=args.role, mode=args.mode, B=True, G=True, R=False,
                                input_bundle_sha256=sha(args.bundle), ground_truth_in_prediction=False)
    write(p, protocol)
    return 0


def completed_replay(folder, role, mode, scope):
    from tools.research.wem_r41.assets import read, sha
    marker = folder / "replay_complete.json"
    if not marker.is_file():
        return False
    record = read(marker)
    if (record["role"], record["mode"], record["scope"]) != (role, mode, list(scope)):
        raise ValueError(f"Resume scope changed: {folder}")
    current = {str(path.relative_to(folder)): sha(path) for path in folder.rglob("*")
               if path.is_file() and path != marker}
    if current != record["files"]:
        raise ValueError(f"Completed prediction receipt changed: {folder}")
    return True


def replay(args, archive, native, batch, env, role, mode, scope):
    from tools.research.wem_r41.assets import sha, write

    arm = f"{role}_{mode}"
    folder, log = batch / arm, batch / (arm + ".log")
    if completed_replay(folder, role, mode, scope):
        print(f"REUSE {batch.name}/{arm}", flush=True)
        return
    if folder.exists() or log.exists():
        backup = batch / "superseded" / str(time.time_ns())
        backup.mkdir(parents=True)
        for old in (folder, log):
            if old.exists():
                old.rename(backup / old.name)
    command = [sys.executable, "-B", "-u", __file__, "predict", "--source", str(args.source),
               "--bundle", str(archive / "prediction_bundle.json"), "--output", str(folder),
               "--native-runner", str(native / "runner.py"), "--role", role, "--mode", mode, "--sequences", *scope]
    print(f"RUN {batch.name}/{arm}: {len(scope)} sequences", flush=True)
    with log.open("xb") as stream:
        subprocess.run(command, cwd=args.source, env=dict(env, YOLO_CONFIG_DIR=str(batch / "runtime" / arm)),
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    write(folder / "replay_complete.json", dict(role=role, mode=mode, scope=list(scope),
          files={str(p.relative_to(folder)): sha(p) for p in folder.rglob("*") if p.is_file()}))
    print(f"DONE {batch.name}/{arm}", flush=True)


def inspect(batch, role, modes, refs, bundle, scope):
    from tools.research.wem_r41.assets import read, sha
    from tools.evaluate_botsort_plus import _check_mot
    from experiments.vttiny_gmc.round3_joint.common import assert_same_inputs

    method = ROLES[role]
    lengths = {seq: bundle["sequences"][seq] for seq in scope}
    camera_name = "native" if role == "N" else "adaptive_gmc"
    summaries = {}
    for mode in modes:
        key = f"{role}_{mode}"
        root = batch / key
        protocol = read(root / "protocols" / (method + ".json"))
        if protocol["status"] != "COMPLETE" or protocol["sequences"] != lengths:
            raise ValueError(f"Wrong completed replay scope: {key}")
        assert_same_inputs(refs[role][2], protocol, scope)
        details = summaries[mode] = {}
        config = protocol["config"]
        if (bool(config["recovery"]["enabled"]) != (role == "BG_core")
                or config["birth"]["enabled"] or config["appearance"]["enabled"] or config["identity"]["enabled"]):
            raise ValueError(f"Mixed intervention configuration: {key}")
        cameras = protocol["joint_batch" if role == "BG_core" else "native_w0"]["camera_manifests"]
        for seq, length in lengths.items():
            mot = root / "trackers" / method / "data" / (seq + ".txt")
            _check_mot(mot, length)
            mot_hash = sha(mot)
            events = root / "events" / method / (seq + ".jsonl")
            state_file = root / "states" / method / (seq + ".sha256")
            weak_file = root / "wem_events" / method / (seq + ".jsonl")
            receipt = read(root / "capture_receipts" / method / (seq + ".json"))["counts"]
            hashes = (mot_hash, sha(events), sha(state_file))
            camera = cameras[seq]
            if (len(state_file.read_bytes().splitlines()) != length or receipt["frames"] != length
                    or camera["mode"] != "cached" or camera["frames"] != length
                    or camera["source"]["sha256"] != bundle["settings"]["warp_sources"][camera_name]["sha256"][seq]
                    or protocol["output_prediction_hashes"][seq] != mot_hash):
                raise ValueError(f"Replay input or output certificate mismatch: {key}/{seq}")
            if mode == "off" and mot_hash != refs[role][2]["output_prediction_hashes"][seq]:
                raise ValueError(f"Archived MOT parity failed: {key}/{seq}")
            if mode in ("shadow", "force_reject") and hashes != tuple(summaries["off"][seq]["hashes"]):
                raise ValueError(f"Read-only W0 changed original outputs, events or state: {key}/{seq}")
            known = {(x["frame"], x["track_id"]) for x in map(json.loads, events.read_bytes().splitlines())
                     if x["event"] in ("match", "native_birth", "recovered")}
            if role != "BG_core" and any(x["event"] in ("recovered", "recovery_check", "candidate_seed")
                    for x in map(json.loads, events.read_bytes().splitlines())):
                raise ValueError(f"B activity on a B-disabled role: {key}/{seq}")
            committed = [x for x in map(json.loads, weak_file.read_bytes().splitlines()) if x["event"] == "committed"]
            if any((x["frame"], x["track_id"]) in known or not .05 <= x["raw_score"] <= .1
                   or x["previous_regular_observations"] < 2 or x["native_iou"] < .5
                   or not 1 <= x["geometry_group_rank"] <= 5 or x["decision_policy"] != "W0"
                   or x["prediction"] or any(f >= x["frame"] for f in x["history_frames"]) for x in committed):
                raise ValueError(f"W0 commitment invariants fail: {key}/{seq}")
            if len(committed) != receipt.get("committed", 0) or (committed and mode != "W0"):
                raise ValueError(f"Weak commit receipt mismatch: {key}/{seq}")
            if mode == "W0":
                # Same online state up to and excluding the first W0 commitment.
                limit = min((x["frame"] for x in committed), default=length+1) - 1
                native_states = batch / f"{role}_off" / "states" / method / (seq + ".sha256")
                if state_file.read_bytes().splitlines()[:limit] != native_states.read_bytes().splitlines()[:limit]:
                    raise ValueError(f"Formal state diverged before the first W0 update: {key}/{seq}")
            details[seq] = dict(frames=length, hashes=hashes, weak_event_sha256=sha(weak_file), commits=len(committed),
                               warp_sha256=camera["source"]["sha256"])
    return summaries


def evaluate(args, refs, receipts, inputs, imported_metrics, env):
    from tools.research.wem_r41.assets import read, sha, write
    from experiments.vttiny_gmc.round3_joint.common import assert_same_inputs

    output = args.output
    view = output / "eval_input"
    archived = dict(refs)
    for arm, role in (("GW", "G"), ("BG_core_W", "BG_core")):
        root, method = output / "full" / f"{role}_W0", ROLES[role]
        archived[arm] = root, method, read(root / "protocols" / (method + ".json"))
    sequences = inputs["sequences"]
    if view.exists() or (output / "metrics").exists() or (output / "evaluate.log").exists():
        backup = output / "superseded" / str(time.time_ns())
        backup.mkdir(parents=True)
        for old in (view, output / "metrics", output / "evaluate.log"):
            if old.exists():
                old.rename(backup / old.name)
    for arm in BITS:
        root, method, protocol = archived[arm]
        assert_same_inputs(refs["N"][2], protocol, sequences)
        destination = view / "trackers" / arm / "data"
        destination.mkdir(parents=True)
        for seq in sequences:
            old = root / "trackers" / method / "data" / (seq + ".txt")
            if sha(old) != protocol["output_prediction_hashes"][seq]:
                raise ValueError(f"MOT changed after verification: {arm}/{seq}")
            shutil.copyfile(old, destination / (seq + ".txt"))
        protocol["name"] = protocol["config"]["name"] = arm
        write(view / "protocols" / (arm + ".json"), protocol)
    command = [sys.executable, "-B", str(args.source / "tools/evaluate_botsort_plus.py"), "--run-dir", str(view),
               "--trackers", *BITS, "--reference-tracker", "N", "--gt-root", inputs["ground_truth"]["root"],
               "--trackeval-root", inputs["trackeval"]["root"], "--output-dir", str(output / "metrics")]
    print("EVALUATE 8 arms on the frozen 30 sequences", flush=True)
    with (output / "evaluate.log").open("xb") as log:
        subprocess.run(command, cwd=args.source, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    source = output / "metrics/summary.json"
    rows = {(x["tracker"], x["sequence"]): x for x in read(source)["results"]}
    if set(rows) != {(arm, seq) for arm in BITS for seq in (*sequences, "COMBINED_SEQ")}:
        raise ValueError("Evaluated scope incomplete")
    for key, previous in imported_metrics.items():
        if rows[key] != previous:
            raise ValueError(f"Imported historical metrics did not reproduce: {key}")
    write(output / "complete.json", dict(status="R5_FACTORIAL_COMPLETE", sequences=len(sequences), frames_per_arm=sum(sequences.values()),
          metric_sha256=sha(source), full_verification_sha256=sha(output / "checks.json"), arms=list(BITS),
          imported=list(refs), executed_factorial=["GW","BG_core_W"], technical_full_replays=["G_off","BG_core_off"],
          source_commit=COMMIT, r_in_factorial=False))
    print("R5_FACTORIAL_COMPLETE", flush=True)


def run(args):
    from tools.research.wem_r41.assets import read, sha, write
    from tools.research.wem_r41.batch import run_lock
    from experiments.vttiny_gmc.round3_joint.common import child_environment

    bundle, inputs, refs, metrics, archive, native, scorer = preflight(args.source, args.integrations)
    output = args.output
    plan = dict(source_commit=COMMIT, lengths=bundle["sequences"], factors=BITS, smoke=SMOKE,
                smoke_frames=sum(bundle["sequences"][seq] for seq in SMOKE), prediction_bundle_sha256=BUNDLE_SHA,
                evaluation_inputs_sha256=EVAL_SHA, reused_protocol_sha256=PROTOCOL_SHAS,
                trackeval_commit=scorer["commit"], trackeval_source_manifest_sha256=scorer["manifest_sha256"],
                only_core_factorial=True, r_in_factorial=False, worker_limit=args.workers)
    env = child_environment(bundle["settings"])
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1", PYTHONWARNINGS="ignore")
    with run_lock(output):
        if (output / "plan.json").exists() and read(output / "plan.json") != json.loads(json.dumps(plan)):
            raise ValueError("Resume plan or sources differ")
        write(output / "plan.json", plan)
        print("P0 PASS: frozen inputs and six historical arms", flush=True)
        checks = {}
        for stage, roles, modes, scope in (("smoke", ROLES, MODES, SMOKE),
                                           ("full", ("G", "BG_core"), ("off", "W0"), tuple(bundle["sequences"]))):
            batch = output / stage
            batch.mkdir(exist_ok=True)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                jobs = [pool.submit(replay, args, archive, native, batch, env, role, mode, scope)
                        for role in roles for mode in modes]
                for job in jobs:
                    job.result()
            verified = {role: inspect(batch, role, modes, refs, bundle, scope) for role in roles}
            write(batch / "verification.json", dict(status="PASS", frames_per_arm=sum(bundle["sequences"][s] for s in scope), results=verified))
            checks[stage + "_sha256"] = sha(batch / "verification.json")
            print(f"PASS {stage}: archived off parity and strict W0 invariants", flush=True)
        write(output / "checks.json", dict(status="PASS", **checks, original_native_off_reused=True,
              original_native_w_reused=True, frozen_inputs=True, full_off_mot_parity=["G", "BG_core"],
              shadow_force_reject_state_and_events_parity=["N", "G", "BG_core"]))
        evaluate(args, refs, checks, inputs, metrics, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "predict"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--integrations", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--sequences", nargs="+")
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--native-runner", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    if args.action == "predict":
        return predict(args)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
