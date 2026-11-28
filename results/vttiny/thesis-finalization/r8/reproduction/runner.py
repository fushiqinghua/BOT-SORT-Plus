"""Run R8 on the frozen VT-Tiny-MOT inference archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
from statistics import fmean
import subprocess
import sys
import time


COMMIT = "6451312bf8c96d66291cf3a850d9f1770998331c"
R41 = "vttiny_wem_r41_v1/3132e69fcca86ac5ce6d59271b2dff38454fc628/run/full"
R42 = "vttiny_wem_r42_v1/eded63f9079734560966d3df59ba5c938c3e9ac4/run/full"
ARMS = {
    "native": ("原版 BoT-SORT", "vttiny_wem_native_w0/980511f38e2934b1/run/full/native_off",
               "native_botsort", "fbe726f6c381118c6b2f5aa468f78dde70788492adba36abb17c8ed8e55c6287"),
    "B": ("B", R41 + "/B_off", "B_early_moderate",
          "77a5472a2d90b63f95d6147f0711b38cff465015dfac3fe276d68aec755d2499"),
    "BG_R": ("BG_R 0.10", R42 + "/BG_off", "evidence_both",
             "2001e66109404d3a90def2e69153e298f82fdac704d93ed0773868e5d7a21f98"),
    "Final": ("BG_R + W0", R42 + "/BG_W0", "evidence_both",
              "60e2161caf3ac28fd66f31c558e2d4db7554e529ed37b7006f1c6cb29ba1ccdb"),
    "BG_R_low05": ("BG_R 0.05", R42 + "/BG_lower_low", "evidence_both",
                    "353b6c248809e7860d97308c3b6c5ef54e680a0e9bea15912bc3c62eede3b922"),
}
CLIPS = ("DJI_0221_2", "DJI_0327_3", "DJI_0339_2")
LIMIT = 120
WARMUP = 20
REPEATS = 3
GPU = os.environ.get("VTTINY_R8_GPU_SELECTOR", "0")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def assets(integrations):
    source = integrations / "vttiny_thesis_r5b_v1" / COMMIT / "edc7f3bdb5c33e33" / "source"
    bundle_path = integrations / R42 / "prediction_bundle.json"
    raw = bundle_path.read_bytes()
    if digest(raw) != "6a5656c607ac1956ae5943476e6771f7e270907a691ff2c7ce10b148c67b14f9":
        raise ValueError("Archived prediction bundle changed")
    bundle = json.loads(raw)
    if len(bundle["sequences"]) != 30 or not set(CLIPS) <= set(bundle["sequences"]):
        raise ValueError("Official test sequence coverage changed")
    return source, bundle_path, bundle


def worker(args, source, bundle_path, bundle):
    from replay import run

    base = args.root / args.stage / f"{args.arm}_{args.repeat}"
    label, reference_root, method, expected_sha = ARMS[args.arm]
    reference = args.integrations / reference_root
    frozen = reference / "protocols" / (method + ".json")
    raw = frozen.read_bytes()
    if digest(raw) != expected_sha:
        raise ValueError(f"Archived protocol changed: {args.arm}")
    parity = args.stage == "parity"
    online = args.stage == "end_to_end"
    sequences = tuple(sorted(bundle["sequences"])) if parity else CLIPS
    provider = None
    if online:
        from live import LiveInputs

        sys.path[:0] = [str(source), str(source / "tools"),
                       str(Path(bundle["settings"]["runtime_root"]) / "tracking_runtime")]
        provider = LiveInputs(args.integrations.parent, bundle["settings"], sequences, LIMIT)
    result = run(source, bundle_path, args.arm, sequences, base, expected_protocol=frozen if parity else None,
                 warmup=0 if parity else WARMUP, limit=None if parity else LIMIT, frame_provider=provider,
                 gmc_mode="live" if online else "cached", synchronize=provider.sync if online else None,
                 live_vendor_dir=args.integrations / "native_botsort_gmc_oru_v1" / "vendor" if online else None)
    receipt = {}
    expected = json.loads(raw)["output_prediction_hashes"]
    for seq, measured in result["per_sequence"].items():
        archived = (reference / "trackers" / method / "data" / (seq + ".txt")).read_bytes()
        if digest(archived) != expected[seq]:
            raise ValueError(f"Archived MOT bytes changed: {args.arm}/{seq}")
        predicted = (base / "trackers" / args.arm / "data" / (seq + ".txt")).read_bytes()
        if predicted != archived and parity:
            raise ValueError(f"Archived MOT byte parity failed: {args.arm}/{seq}")
        if args.stage == "cached":
            prefix = b"".join(line for line in archived.splitlines(keepends=True)
                              if int(line.split(b",", 1)[0]) <= LIMIT)
            if predicted != prefix:
                raise ValueError(f"Cached timed prefix MOT bytes changed: {args.arm}/{seq}")
        receipt[seq] = dict(archived_sha256=expected[seq], actual_sha256=measured["prediction_sha256"],
                            frames=measured["frames_input"], bytes_equal=predicted == archived if parity else None)
    if parity:
        save(base / "receipt.json", dict(arm=args.arm, status="PASS", reference_protocol_sha256=expected_sha,
                                         frames=result["frames_input"], sequences=receipt))
        print(f"PASS {label}: {len(receipt)} files, {result['frames_input']} frames", flush=True)
        return

    breakdown = {key: [] for key in ("gmc", "association")}
    if online:
        breakdown.update(detect=[], reid=[])
    for seq, row in result["per_sequence"].items():
        breakdown["gmc"].extend(row["camera_latency_ms"])
        breakdown["association"].extend(max(track - gmc, 0) for track, gmc in
                                        zip(row["tracker_latency_ms"], row["camera_latency_ms"], strict=True))
        if online:
            for frame in range(WARMUP + 1, LIMIT + 1):
                values = provider.timings[seq, frame]
                breakdown["detect"].append(values["detector_ms"])
                breakdown["reid"].append(values["reid_ms"])
    measured = (LIMIT - WARMUP) * len(CLIPS)
    if result["frames_timed"] != measured or any(len(samples) != measured for samples in breakdown.values()):
        raise ValueError("Timed frame coverage differs across methods")
    record = dict(stage=args.stage, arm=args.arm, repeat=args.repeat, frames=measured,
                  elapsed_s=result["wall_ms"] / 1000, latency_ms=result["latency_ms"],
                  ram_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  parity_status="PASS" if not online else "UNVERIFIED", breakdown_latency_ms=breakdown,
                  sequences=receipt, live_camera_model_calls=result["live_camera_model_calls"],
                  camera_trigger_count=result["camera_trigger_count"],
                  camera_choice_counts={seq: row["camera_choice_counts"]
                                        for seq, row in result["per_sequence"].items()})
    if online:
        camera_model = load(base / "protocols" / (args.arm + ".json"))["r8_replay"]["camera_model"]
        record.update(provider.memory(), online_assets=provider.meta,
                      camera_model=camera_model,
                      camera_vendor="integrations/native_botsort_gmc_oru_v1/vendor" if camera_model else None,
                      live_camera_calls_timed=sum(row["timed_camera_model_called_count"]
                                                  for row in result["per_sequence"].values()),
                      detector_rows_timed=sum(provider.timings[s, f]["detector_rows"]
                                              for s in CLIPS for f in range(WARMUP + 1, LIMIT + 1)))
    save(base / "receipt.json", record)


def nvidia(*args):
    return subprocess.check_output(["nvidia-smi", "-i", GPU, *args], text=True).strip()


def contexts():
    entries = nvidia("--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits")
    return {int(pid): int(mib) for pid, mib in (line.split(",") for line in entries.splitlines() if line.strip())}


def launch(args, bundle, stage, arm, repeat, core):
    online = stage == "end_to_end"
    if online and contexts():
        raise RuntimeError("Dedicated benchmark GPU has another compute context")
    log = args.root / f"{stage}_{arm}_{repeat}.log"
    command = ["taskset", "-c", str(core), sys.executable, "-Bu", __file__, "worker",
               "--integrations", str(args.integrations), "--root", str(args.root), "--stage", stage,
               "--arm", arm, "--repeat", str(repeat)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=nvidia("--query-gpu=uuid", "--format=csv,noheader") if online else "", CUDA_DEVICE_ORDER="PCI_BUS_ID",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               PYTHONUSERBASE=bundle["settings"]["python_user_base"], PYTHONHASHSEED="0",
               YOLO_CONFIG_DIR=str(args.root / "yolo_config"))
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
        peak = 0
        count = 0
        contaminated = False
        while process.poll() is None:
            if online:
                memory = contexts()
                contaminated |= bool(set(memory) - {process.pid})
                if process.pid in memory:
                    count += 1
                    peak = max(peak, memory[process.pid])
            time.sleep(.5)
    if process.returncode:
        raise RuntimeError(f"{stage}/{arm}/{repeat} failed\n{log.read_text(errors='replace')[-5500:]}")
    if online and (contaminated or not count):
        raise RuntimeError(f"GPU isolation or process memory sampling failed: {stage}/{arm}/{repeat}")
    receipt = load(args.root / stage / f"{arm}_{repeat}" / "receipt.json")
    if stage != "parity":
        receipt.update(gpu_peak_mib=peak, gpu_process_samples=count)
        fps = receipt["frames"] / receipt["elapsed_s"]
        print(f"{stage} {arm} {repeat}/{REPEATS}: {fps:.3f} FPS, {peak} MiB VRAM, "
              f"mean {fmean(receipt['latency_ms']):.3f} ms", flush=True)
    return receipt


def coordinate(args, bundle):
    cores = sorted(os.sched_getaffinity(0))
    core = cores[8] if len(cores) > 8 else cores[0]
    gpu_description = nvidia("--query-gpu=name,memory.total,driver_version", "--format=csv,noheader")
    cpu_info = Path("/proc/cpuinfo").read_text()
    cpu = next(line.split(":", 1)[1].strip() for line in cpu_info.splitlines() if line.startswith("model name"))
    names = list(ARMS)
    selection = dict(sequences=list(CLIPS), frames_per_sequence=LIMIT, measuring=f"{WARMUP+1}–{LIMIT}")
    plans = {}
    for stage, label in (("cached", "缓存回放"), ("end_to_end", "在线端到端")):
        online = stage == "end_to_end"
        plans[stage] = dict(label=label, device="GPU 0 + CPU" if online else "CPU",
                            arms=names, status="NOT_RUN", reason="等待关闭诊断后的轨迹核验。",
                            frames_per_repeat=(LIMIT - WARMUP) * len(CLIPS), repeats_requested=REPEATS,
                            requires_parity=not online,
                            measurement_scope=("RGB／IR 读入、YOLOMM、RGB ReID、实时 GMC 和轨迹关联"
                                               if online else "冻结检测与 ReID 输入就绪后的缓存 GMC、KF 和轨迹关联"),
                            memory_measurement=dict(gpu="nvidia-smi 每 0.5 秒采样进程显存峰值" if online else "无 CUDA 上下文",
                                                    ram="独立进程 ru_maxrss 峰值"))
    data = dict(schema="r8_measurements_v1", source_commit=COMMIT,
                environment=dict(device="GPU 0 + CPU", gpu_model=", driver ".join(gpu_description.rsplit(", ", 1)), cpu=cpu, cpu_core=core,
                                 platform=platform.platform(), threads=1,
                                 resolution="640 × 512", precision="FP32，禁用 TF32", batch=1,
                                 warmup_frames=WARMUP, selection=selection,
                                 time_scope="逐帧计时区间之和，含 CUDA 同步，轨迹写盘和像素校验在区间外"),
                stages=plans, methods={arm: dict(label=ARMS[arm][0]) for arm in names}, runs=[])
    print(f"CPU {core} ({cpu}), GPU {gpu_description}", flush=True)
    print(f"Input selections: {selection}", flush=True)
    if args.reuse is not None:
        old = load(args.reuse / "measurements.json")
        parity = load(args.reuse / "parity.json")["arms"]
        if any(old[key] != data[key] for key in ("schema", "source_commit", "environment", "methods")):
            raise ValueError("Existing measurements use a different protocol")
        if any({k: v for k, v in old["stages"][name].items() if k not in {"status", "reason"}} !=
               {k: v for k, v in plan.items() if k not in {"status", "reason"}} for name, plan in plans.items()):
            raise ValueError("Existing timing stages use a different protocol")
        data["environment"]["reuse_run"] = args.reuse.name
        data["runs"] = [run for run in old["runs"] if run["stage"] == "cached" or run["arm"] in {"native", "B"}]
        print(f"Reused {len(data['runs'])} completed timing receipts from {args.reuse.name}", flush=True)
    else:
        save(args.root / "measurements.json", data)
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            jobs = [pool.submit(launch, args, bundle, "parity", arm, 0, cores[(8 + i) % len(cores)])
                    for i, arm in enumerate(names)]
            parity = [job.result() for job in jobs]
    for receipt in parity:
        print(f"PARITY {receipt['arm']}: {len(receipt['sequences'])} sequences, {receipt['frames']} frames", flush=True)
    if ({row["arm"] for row in parity} != set(ARMS)
            or any(len(row["sequences"]) != 30 or row["frames"] != 12590 or row["status"] != "PASS"
                   or row["reference_protocol_sha256"] != ARMS[row["arm"]][3]
                   or not all(item["bytes_equal"] for item in row["sequences"].values()) for row in parity)):
        raise ValueError("Official full-test parity coverage differs")
    save(args.root / "parity.json", dict(status="PASS", arms=parity))
    already = {(row["stage"], row["arm"], row["repeat"]) for row in data["runs"]}
    for stage, plan in plans.items():
        plan.update(status="PARTIAL", reason="重复测速进行中。")
        save(args.root / "measurements.json", data)
        for repeat in range(1, REPEATS + 1):
            shift = (repeat - 1) * 2
            order = names[shift:] + names[:shift]
            for arm in order:
                if (stage, arm, repeat) not in already:
                    data["runs"].append(launch(args, bundle, stage, arm, repeat, core))
                    save(args.root / "measurements.json", data)
        plan.update(status="COMPLETE", reason="")
        save(args.root / "measurements.json", data)
    raw = (args.root / "measurements.json").read_bytes()
    save(args.root / "complete.json", dict(status="R8_COMPLETE", measurements_sha256=digest(raw),
                                           parity_sha256=digest((args.root / "parity.json").read_bytes()), runs=len(data["runs"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("coordinate", "worker"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--integrations", type=Path, required=True)
    parser.add_argument("--stage", choices=("parity", "cached", "end_to_end"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    source, bundle_path, bundle = assets(args.integrations)
    if args.action == "worker":
        worker(args, source, bundle_path, bundle)
    else:
        coordinate(args, bundle)


if __name__ == "__main__":
    main()
