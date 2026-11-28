"""bench latency on the Jetson Nano (Python 3.6): time one TensorRT engine with trtexec, or export its outputs for the accuracy check.

  time_engine.py time <engine> <case> [--shapes NAME:DIMS] [--plugin LIB]  -> one JSON line on stdout
  time_engine.py out  <engine> <case> <out.json> [--shapes ...] [--plugin LIB]

The inputs are <case>.json's (names, shapes and dtypes) with their raw files <case>.in.<name>.bin beside it. Timing follows bench
latency on the RTX 5090: the GPU's time at batch 1 (trtexec's GPU compute time: each call is captured once as a CUDA graph and
replayed, inputs stay on the GPU, the host spins on the stream), after 2 s of warm-up calls, the median of at least ITERATIONS calls
and MIN_SECONDS of them. The GPU clock (sysfs, every 0.1 s) and the GPU temperature are sampled through the timed run, so a run whose
clock fell below the locked clock (jetson_clocks) shows it."""
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

TRTEXEC = "/usr/src/tensorrt/bin/trtexec"
CLOCK = "/sys/devices/57000000.gpu/devfreq/57000000.gpu/cur_freq"
WARMUP_MS = 2000
ITERATIONS = 50
MIN_SECONDS = 3


def gpu_temperature():
    for zone in Path("/sys/devices/virtual/thermal").glob("thermal_zone*"):
        try:
            if (zone / "type").read_text().strip() == "GPU-therm":
                return int((zone / "temp").read_text()) / 1000.0
        except OSError:
            pass
    return None


def inputs_of(case):
    rec = json.loads(Path(case + ".json").read_text())
    return ",".join("%s:%s.in.%s.bin" % (name, case, name) for name in rec["inputs"])


def evict(path):
    """Drops a file's pages from the page cache (posix_fadvise): the GPU allocates from the same memory (build_engine.py)."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def main():
    args = sys.argv[1:]
    mode, engine, case = args[0], args[1], args[2]
    rest = args[3:]
    out = rest.pop(0) if mode == "out" else None
    shapes = plugin = None
    while rest:
        flag = rest.pop(0)
        if flag == "--shapes":
            shapes = rest.pop(0)
        elif flag == "--plugin":
            plugin = rest.pop(0)
    for other in glob.glob("*.onnx") + glob.glob("engines/*.plan"):
        evict(other)
    command = [TRTEXEC, "--loadEngine=" + engine, "--loadInputs=" + inputs_of(case)]
    if plugin:
        command.append("--plugins=" + plugin)
    if shapes:
        command.append("--shapes=" + shapes)
    if mode == "out":
        command += ["--iterations=1", "--warmUp=0", "--duration=0", "--exportOutput=" + out]
        done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        print(json.dumps({"engine": engine, "case": case, "ok": done.returncode == 0, "tail": done.stdout.splitlines()[-5:] if done.returncode else []}))
        return 0 if done.returncode == 0 else 1
    command += ["--useCudaGraph", "--noDataTransfers", "--useSpinWait", "--warmUp=%d" % WARMUP_MS, "--iterations=%d" % ITERATIONS,
                "--duration=%d" % MIN_SECONDS]
    samples, temps, stop = [], [], threading.Event()

    def sample():
        while not stop.is_set():
            try:
                samples.append((time.time(), int(open(CLOCK).read())))
            except (OSError, ValueError):
                pass
            t = gpu_temperature()
            if t is not None:
                temps.append(t)
            time.sleep(0.1)

    sampler = threading.Thread(target=sample)
    sampler.start()
    began = time.time()
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    stop.set()
    sampler.join()
    text = done.stdout
    found = re.search(r"GPU Compute Time: min = ([0-9.]+) ms, max = ([0-9.]+) ms, mean = ([0-9.]+) ms, median = ([0-9.]+) ms", text)
    if done.returncode != 0 or not found:
        print(json.dumps({"engine": engine, "case": case, "ok": False, "tail": text.splitlines()[-8:]}))
        return 1
    loaded = re.search(r"Engine loaded in ([0-9.]+) sec", text)
    iterations = re.search(r"(\d+) iterations? (?:with|in)", text) or re.search(r"Iterations: (\d+)", text)
    walltime = re.search(r"Total Host Walltime: ([0-9.]+) s", text)
    # the timed part is the last Walltime seconds of the run (after loading and warm-up)
    span = float(walltime.group(1)) if walltime else None
    end = time.time()
    clocks = sorted(c for t, c in samples if span is None or t >= end - span - 0.5)
    result = {"engine": engine, "case": case, "ok": True, "median_ms": float(found.group(4)), "mean_ms": float(found.group(3)),
              "min_ms": float(found.group(1)), "max_ms": float(found.group(2)), "timed_s": span,
              "iterations": int(iterations.group(1)) if iterations else None, "engine_load_s": float(loaded.group(1)) if loaded else None,
              "gpu_clock_mhz": {"min": clocks[0] / 1e6, "median": clocks[len(clocks) // 2] / 1e6, "max": clocks[-1] / 1e6, "samples": len(clocks)} if clocks else None,
              "gpu_temp_c_max": max(temps) if temps else None, "run_s": round(end - began, 1)}
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
