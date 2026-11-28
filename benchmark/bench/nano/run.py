"""bench latency on the Jetson Nano, part 2, driven from this machine over ssh: an exported model's engines built and timed on the Nano
(device/), their outputs checked against the PyTorch references, and the model's latency_nano.json (or latency_nano_still.json) made
in the shape of the RTX 5090's latency.json (job/latency.py).

A look of a model that computes only the tokens inside the scene is timed once per token count its timed looks take (export.py's
plan): one engine per count, built from the one look graph, timed with a real look of exactly that many tokens. Per look policy, a
sequence's per look is the mean of its looks' times, and the policy's per look the mean over its sequences: the same as the 5090's
(mean total - read) / looks, as a sequence's total there is its looks one after another and one read. The read is its own engine.
Engines are built a batch at a time (the graph parsed once per batch) and deleted once timed, as the Nano's disk holds a few only."""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np

from .. import policies

DEVICE_FILES = ("field_plugin.cu", "build_engine.py", "time_engine.py")
REMOTE = "bench_nano"          # under the Nano user's home
PLUGIN = "libfieldintegral.so"
BATCH = 6                      # engines built per parse of the look graph
BUILD = "--workspace 256 --tactics CUBLAS"      # every engine of every model built alike: cuBLAS kernels only, as cuDNN's take memory the
                                                # larger engines need to build (the same times where both build: 84.36 and 84.42 ms)
BUILD_WITH_CUDNN = "--workspace 256"            # an engine with a layer cuBLAS alone does not implement (a probe's lone LayerNorm), recorded
BUILD_WIDE = "--workspace 768 --tactics CUBLAS"  # an engine whose fused attention needs more scratch than 256 MB (DINOv3-B at 512 x 512),
                                                 # recorded (the same times where both build: 388.70 and 388.54 ms at 256 x 256)


class Nano:
    def __init__(self, host: str):
        self.host = host
        # one connection kept open and shared by every call: opening one takes the Nano several seconds, and a model's run makes
        # hundreds of calls
        self.ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "ControlMaster=auto",
                    "-o", f"ControlPath=/tmp/bench-nano-%r@%h:%p", "-o", "ControlPersist=30m"]

    def sh(self, command: str, timeout: int = 7200, check: bool = True) -> str:
        for attempt in range(3):
            done = subprocess.run([*self.ssh, self.host, command], capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
            if done.returncode != 255:        # 255: ssh itself failed (the connection), try again
                break
            time.sleep(10)
        if check and done.returncode != 0:
            raise RuntimeError(f"on the Nano: {command[:200]}\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
        return done.stdout

    def job(self, folder: str, command: str, tag: str, timeout: int = 4 * 3600) -> int:
        """command run on the Nano in the background (nohup), so that a dropped connection neither stops it nor starts it twice; waits
        for it and returns its exit code."""
        marker = f"done_{tag}"
        self.sh(f"cd ~/{folder} && rm -f {marker} && nohup bash -c {shlex.quote(command + f'; echo $? > {marker}')} > /dev/null 2>&1 &")
        began = time.time()
        while time.time() - began < timeout:
            time.sleep(15)
            code = self.sh(f"cat ~/{folder}/{marker} 2>/dev/null || true").strip()
            if code:
                return int(code)
        raise RuntimeError(f"on the Nano: {command[:200]} did not finish in {timeout} s")

    def exists(self, path: str) -> bool:
        return self.sh(f"[ -s ~/{path} ] && echo yes || echo no").strip() == "yes"

    def put(self, sources: list, target: str) -> None:
        """rsync to the Nano; a source given as a string ending in / copies the folder's contents (a Path drops the slash)."""
        subprocess.run(["rsync", "-a", "-e", " ".join(self.ssh), *[str(s) for s in sources], f"{self.host}:{target}"], check=True, timeout=3600)

    def get(self, source: str, target: Path) -> None:
        subprocess.run(["rsync", "-a", "-e", " ".join(self.ssh), f"{self.host}:{source}", str(target)], check=True, timeout=3600)


def prepare(nano: Nano) -> dict:
    """The device files and the plugin on the Nano, and its state: clocks locked (jetson_clocks: the GPU's minimum clock equal to its
    maximum), nothing else computing on its GPU. Returns the device description."""
    here = Path(__file__).resolve().parent / "device"
    nano.sh(f"mkdir -p ~/{REMOTE}")
    nano.put([here / name for name in DEVICE_FILES], f"{REMOTE}/")
    nano.sh(f"cd ~/{REMOTE} && ([ -s {PLUGIN} ] && [ {PLUGIN} -nt field_plugin.cu ] || /usr/local/cuda/bin/nvcc -O3 -arch=sm_53 -shared -Xcompiler -fPIC "
            f"-I/usr/include/aarch64-linux-gnu -o {PLUGIN} field_plugin.cu -lnvinfer > /dev/null 2>&1) && ls {PLUGIN}")
    state = nano.sh("G=/sys/devices/57000000.gpu/devfreq/57000000.gpu; echo $(cat $G/min_freq) $(cat $G/max_freq) $(cat $G/cur_freq); "
                    "head -1 /etc/nv_tegra_release; python3 -c 'import tensorrt; print(tensorrt.__version__)'; "
                    "cat /sys/devices/pwm-fan/target_pwm 2>/dev/null || echo -; "
                    "ps -eo pid,args | grep -E 'trtexec|build_engine|time_engine' | grep -v grep | wc -l").splitlines()
    low, high, now = (int(v) for v in state[0].split())
    if low != high:
        raise SystemExit(f"the Nano's GPU clock is not locked (min {low / 1e6:.1f} MHz, max {high / 1e6:.1f} MHz): run sudo jetson_clocks on it first")
    if int(state[4]) > 0:
        raise SystemExit("an engine is being built or timed on the Nano already: its GPU must be the timing's alone")
    release = re.search(r"R(\d+).*REVISION: ([0-9.]+)", state[1])
    return {"device": "Jetson Nano", "l4t": f"R{release.group(1)}.{release.group(2)}" if release else state[1].strip(), "tensorrt": state[2].strip(),
            "gpu_clock_mhz": high / 1e6, "fan_pwm": state[3].strip(), "batch": 1}


def timed(nano: Nano, folder: str, engine: str, case: str) -> dict:
    line = nano.sh(f"cd ~/{folder} && python3 ../time_engine.py time {engine} cases/{case} --plugin ../{PLUGIN}", timeout=1800, check=False).strip().splitlines()
    found = json.loads(line[-1]) if line else {"ok": False}
    if not found.get("ok"):
        raise RuntimeError(f"timing {engine} on the Nano failed: {found}")
    return found


def compared(nano: Nano, folder: str, engine: str, case: str, references: Path, work: Path) -> dict:
    """The engine's outputs on a case against the PyTorch float32 references saved at export: relative RMS and the least row cosine."""
    nano.sh(f"cd ~/{folder} && python3 ../time_engine.py out {engine} cases/{case} out_{case}.json --plugin ../{PLUGIN}", timeout=1800)
    nano.get(f"{folder}/out_{case}.json", work / f"out_{case}.json")
    rec = json.loads((references / f"{case}.json").read_text())
    text = (work / f"out_{case}.json").read_text()
    text = re.sub(r"-inf\b", "-Infinity", re.sub(r"\binf\b", "Infinity", re.sub(r"\bnan\b", "NaN", text)))
    got = {o["name"]: o for o in json.loads(text)}
    found = {}
    for name, (shape, dtype) in rec["outputs"].items():
        ref = np.fromfile(references / f"{case}.out.{name}.bin", dtype=np.dtype(dtype)).reshape(shape).astype(np.float64)
        out = np.asarray(got[name]["values"], dtype=np.float64).reshape(shape)
        o2, r2 = out.reshape(-1, shape[-1]), ref.reshape(-1, shape[-1])
        cos = (o2 * r2).sum(-1) / (np.linalg.norm(o2, axis=-1) * np.linalg.norm(r2, axis=-1) + 1e-30)
        found[name] = {"rel_rms": float(np.sqrt(((out - ref) ** 2).mean() / max((ref ** 2).mean(), 1e-30))), "cos_min": float(cos.min()), "finite": bool(np.isfinite(out).all())}
    return found


def build_once(nano: Nano, folder: str, command: str, engine: str, tag: str) -> str:
    """Builds engine with BUILD (command holds {build} for it), retried; an engine whose layers cuBLAS alone cannot implement ("Could not
    find any implementation") is built with BUILD_WITH_CUDNN. Returns the options it was built with."""
    for attempt in range(3):
        if nano.exists(f"{folder}/{engine}"):
            return BUILD
        nano.job(folder, f"{command.format(build=BUILD)} > build_{tag}_{attempt}.log 2>&1", f"build_{tag}_{attempt}")
        missing = nano.sh(f"grep 'Could not find any implementation for node' ~/{folder}/build_{tag}_{attempt}.log || true", check=False)
        if not nano.exists(f"{folder}/{engine}") and missing.strip():
            for fallback, label in ((BUILD_WIDE, "wide"), (BUILD_WITH_CUDNN, "cudnn")) if "ForeignNode" in missing else ((BUILD_WITH_CUDNN, "cudnn"),):
                nano.job(folder, f"{command.format(build=fallback)} > build_{tag}_{label}.log 2>&1", f"build_{tag}_{label}")
                if nano.exists(f"{folder}/{engine}"):
                    return fallback
    if not nano.exists(f"{folder}/{engine}"):
        raise RuntimeError(f"{engine} was not built on the Nano:\n{nano.sh(f'tail -5 ~/{folder}/build_{tag}_2.log', check=False)}")
    return BUILD


def measure_multi(nano: Nano, plan: dict, progress: dict, export: Path, folder: str, name: str, work: Path, save) -> None:
    """Every token-set policy of the plan (plan["multis"]): the encode, whose graph takes the look's layout as input (export.BoxesEncode),
    and the canvas update, each one engine per case and number of fixations at its fixed size (export.ENGINE_TOKENS: the most tokens
    such a look can hold), built once and serving every layout of that strategy and number of fixations, as a deployed model builds its
    engines once; each layout is padded to it (its padding masked) and timed on it."""
    progress.setdefault("multi", {})
    encode, update = plan["multi_encode"], plan["multi_update"]
    todo = [(multi, m) for multi in plan["multis"] for m in multi["looks"] if m["name"] not in progress["multi"]]
    if not todo:
        return
    encode_graphs = encode.get("graphs")      # one fixed-size encode graph per engine size, when the exporter could not keep the axis dynamic
    nano.put([export / g for g in (encode_graphs.values() if encode_graphs else [encode["graph"]])] + [export / update["graph"]], f"{folder}/")
    nano.put([f"{export / 'cases'}/"], f"{folder}/cases/")
    counts = sorted({m["engine_tokens"] for _, m in todo})      # the engines' fixed sizes
    parts = (("encode", encode, "multi_encode"), ("update", update, "multi_update"))
    for start in range(0, len(counts), BATCH):
        batch = counts[start:start + BATCH]
        for part, spec_of, prefix in parts:
            if part == "encode" and encode_graphs:
                for n in batch:
                    engine = f"engines/{prefix}_n{n}.plan"
                    build_once(nano, folder, f"python3 ../build_engine.py {encode_graphs[str(n)]} {engine} {{build}} --plugin ../{PLUGIN}", engine, f"{prefix}_{n}")
                continue
            spec = ";".join(f"{k}:{v}" for k, v in spec_of["shapes"].items())
            for attempt in range(3):      # a build fails now and then on the Nano, and succeeds when run again
                missing = [n for n in batch if not nano.exists(f"{folder}/engines/{prefix}_n{n}.plan")]
                if not missing:
                    break
                nano.job(folder, f"python3 ../build_engine.py {spec_of['graph']} engines/{prefix}_n{{}}.plan --each {shlex.quote(spec)} "
                                 f"--values {','.join(map(str, missing))} {BUILD} --plugin ../{PLUGIN} > build_{prefix}_{missing[0]}_{attempt}.log 2>&1",
                         f"build_{prefix}_{missing[0]}_{attempt}")
        for n in batch:
            engines = {part: f"engines/{prefix}_n{n}.plan" for part, _, prefix in parts}
            for part, engine in engines.items():
                if not nano.exists(f"{folder}/{engine}"):
                    log = nano.sh(f"tail -5 ~/{folder}/build_multi_{part}_*.log", check=False)
                    raise RuntimeError(f"the token-set {part} engine at {n} tokens was not built on the Nano:\n{log}")
            for multi, m in [x for x in todo if x[1]["engine_tokens"] == n]:
                cases = {"encode": m["case"], "update": f"multi_update_{m['name']}"}
                found = {part: timed(nano, folder, engines[part], cases[part]) for part in engines}
                if m["index"] == 0:
                    for part in engines:
                        progress["accuracy"][cases[part] if part == "update" else f"multi_encode_{m['name']}"] = \
                            compared(nano, folder, engines[part], cases[part], export / "cases", work)
                progress["multi"][m["name"]] = {"median_ms": round(found["encode"]["median_ms"] + found["update"]["median_ms"], 4), "parts": found,
                                                "fixations": m["fixations"], "tokens": m["tokens"], "engine_tokens": n, "policy": multi["policy"]}
                save()
                print(f"  {name}: {m['name']} ({m['tokens']} tokens on the {n}-token engines) {progress['multi'][m['name']]['median_ms']:.2f} ms", flush=True)
            nano.sh(f"rm -f ~/{folder}/{engines['encode']} ~/{folder}/{engines['update']}")


def measure(nano: Nano, export: Path, name: str, progress_file: Path) -> dict:
    """Every engine of one exported model (export.py's folder) built, timed and checked on the Nano; progress kept in progress_file so
    that a run stopped half way goes on from where it was."""
    plan = json.loads((export / "plan.json").read_text())
    progress = json.loads(progress_file.read_text()) if progress_file.exists() else {"looks": {}, "read": None, "fixed": {}, "accuracy": {}}
    progress.setdefault("fixed", {})
    save = lambda: progress_file.write_text(json.dumps(progress, indent=1))
    folder = f"{REMOTE}/{name}"
    nano.sh(f"mkdir -p ~/{folder}/engines ~/{folder}/cases")
    graphs = [plan["read_graph"]] + ([p["graph"] for p in plan["parts"]] if plan.get("parts") else [plan["look_graph"]] if plan.get("look_graph") else []) \
        + [e["graph"] for e in plan.get("fixed_engines") or []]
    if progress["read"] is None or len(progress["looks"]) < len(plan["counts"]) or len(progress["fixed"]) < len(plan.get("fixed_engines") or []):
        nano.put([export / g for g in graphs], f"{folder}/")
        nano.put([f"{export / 'cases'}/"], f"{folder}/cases/")
    work = progress_file.parent
    parts = plan["parts"] if "parts" in plan else [{"name": "look", "graph": plan["look_graph"], "shapes": {"nsel": "{}"}}]
    todo = [n for n in plan["counts"] if str(n) not in progress["looks"]]
    for start in range(0, len(todo), BATCH):
        batch = todo[start:start + BATCH]
        for part in parts:
            spec = ";".join(f"{k}:{v}" for k, v in part["shapes"].items())
            for attempt in range(3):      # a build fails now and then on the Nano, and succeeds when run again
                missing = [n for n in batch if not nano.exists(f"{folder}/engines/{part['name']}_n{n}.plan")]
                if not missing:
                    break
                nano.job(folder, f"python3 ../build_engine.py {part['graph']} engines/{part['name']}_n{{}}.plan --each {shlex.quote(spec)} "
                                 f"--values {','.join(map(str, missing))} {BUILD} --plugin ../{PLUGIN} > build_{part['name']}_{missing[0]}_{attempt}.log 2>&1",
                         f"build_{part['name']}_{missing[0]}_{attempt}")
        for n in batch:
            found = {}
            for part in parts:
                engine = f"engines/{part['name']}_n{n}.plan"
                if not nano.exists(f"{folder}/{engine}"):
                    log = nano.sh(f"tail -5 ~/{folder}/build_{part['name']}_*.log", check=False)
                    raise RuntimeError(f"the {part['name']} engine at {n} tokens was not built on the Nano:\n{log}")
                found[part["name"]] = timed(nano, folder, engine, f"{part['name']}_n{n}")
                if n in plan["checked_counts"]:
                    progress["accuracy"][f"{part['name']}_n{n}"] = compared(nano, folder, engine, f"{part['name']}_n{n}", export / "cases", work)
                nano.sh(f"rm -f ~/{folder}/{engine}")
            clocks = [v["gpu_clock_mhz"]["min"] for v in found.values() if v.get("gpu_clock_mhz")]
            temps = [v["gpu_temp_c_max"] for v in found.values() if v.get("gpu_temp_c_max") is not None]
            progress["looks"][str(n)] = {"median_ms": round(sum(v["median_ms"] for v in found.values()), 4), "parts": found,
                                         "gpu_clock_mhz": {"min": min(clocks)} if clocks else None, "gpu_temp_c_max": max(temps) if temps else None}
            save()
            print(f"  {name}: look at {n} tokens {progress['looks'][str(n)]['median_ms']:.2f} ms "
                  f"({', '.join(f'{k} {v['median_ms']:.2f}' for k, v in found.items())})", flush=True)
    for spec in plan.get("fixed_engines") or []:       # engines of fixed shapes: a CanViT look, its scene preparation, a probe
        if spec["name"] in progress["fixed"]:
            continue
        engine = f"engines/{spec['name']}.plan"
        built = build_once(nano, folder, f"python3 ../build_engine.py {spec['graph']} {engine} {{build}} --plugin ../{PLUGIN}", engine, spec["name"])
        progress["fixed"][spec["name"]] = {**timed(nano, folder, engine, spec["case"]), "built_with": built}
        progress["accuracy"][spec["name"]] = compared(nano, folder, engine, spec["case"], export / "cases", work)
        nano.sh(f"rm -f ~/{folder}/{engine}")
        save()
        print(f"  {name}: {spec['name']} {progress['fixed'][spec['name']]['median_ms']:.2f} ms", flush=True)
    if progress["read"] is None:
        built = build_once(nano, folder, f"python3 ../build_engine.py {plan['read_graph']} engines/read.plan {{build}} --plugin ../{PLUGIN}", "engines/read.plan", "read")
        progress["read"] = {**timed(nano, folder, "engines/read.plan", "read"), "built_with": built}
        progress["accuracy"]["read"] = compared(nano, folder, "engines/read.plan", "read", export / "cases", work)
        save()
    multi = plan.get("multi")
    if multi:                     # the token-set policies: engines per token count, the layout an input (measure_multi); a part
        try:                      # apart: if it fails the other policies are kept and Obj-MF-Overlap is noted as not timed
            measure_multi(nano, plan, progress, export, folder, name, work, save)
            progress.pop("multi_error", None)
        except (RuntimeError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            progress["multi_error"] = str(error).splitlines()[0][:300]
            print(f"  {name}: Obj-MF-Overlap not timed: {progress['multi_error']}", flush=True)
        save()
    nano.sh(f"rm -rf ~/{folder}")
    return progress


def latency_record(plan: dict, progress: dict, device: dict, tracker_ms: float | None) -> dict:
    """latency_nano.json in the shape of job/latency.py's latency.json."""
    looks = {int(n): v["median_ms"] for n, v in progress["looks"].items()}
    fixed = {k: v["median_ms"] for k, v in progress.get("fixed", {}).items()}
    read = progress["read"]["median_ms"]
    first = next(iter(plan["policies"].values()), None)      # none for a file of token-set policies alone
    looks_per_sequence = len(first[0]) if first else 17
    sequences = len(first) if first else 8
    by_policy, without_tracker = {}, []
    for policy, sequences in plan["policies"].items():
        if "look" in fixed:      # one look engine (CanViT); the scene's preparation, once a run(), over the sequence's looks
            per = [fixed["look"] + fixed.get("prepare", 0.0) / looks_per_sequence for _ in sequences]
        elif plan.get("single_engine_tokens"):      # one look engine at a fixed size for every look
            per = [looks[int(plan["single_engine_tokens"])] for _ in sequences]
        else:
            per = [float(np.mean([looks[n] for n in seq])) for seq in sequences]
        entry = {"per_look_ms": round(float(np.mean(per)), 4), "read_ms": round(read, 4), "per_sequence_ms": [round(v, 4) for v in per]}
        if policy in policies.BOXED + policies.MULTI:     # a box policy's frame also runs the tracker's detector, on the read
            if tracker_ms is None:
                without_tracker.append(policy)
                continue
            entry.update({"read_ms": round(read + tracker_ms, 4), "tracker": tracker_ms})
        by_policy[policy] = entry
    for multi in (plan.get("multis") or ([plan["multi"]] if plan.get("multi") else [])) if progress.get("multi") else []:
        policy = (multi.get("policies") or ["Obj-MF-Overlap"])[0]      # as flops.multi_costs: per fixation, a look of F fixations over F
        names = {m["name"] for m in multi["looks"]}
        per_f = {}
        for key, m in progress["multi"].items():
            if key in names:
                per_f.setdefault(m["fixations"], []).append(m["median_ms"] / m["fixations"])
        if not per_f:
            continue
        look = max(float(np.mean(v)) for v in per_f.values())
        entry = {"per_look_ms": round(look, 4), "read_ms": round(read, 4), "per_fixation_by_count": {str(f): round(float(np.mean(v)), 4) for f, v in sorted(per_f.items())},
                 "method": f"a look of F fixations ({multi['case']}) over F, F in {sorted(per_f)}; each of a frame's looks charged at its own F (record.cost_of); "
                           "the layout an input, one engine of the encode and one of the canvas update per strategy and number of fixations, "
                           "at the most tokens such a look can hold, every layout padded to it (its padding masked), as a deployed model runs",
                 "engines": "fixed size per strategy and number of fixations", "engine_tokens": multi.get("engine_tokens")}
        if tracker_ms is None:
            without_tracker.append(policy)
            continue
        entry.update({"read_ms": round(read + tracker_ms, 4), "tracker": tracker_ms})
        by_policy[policy] = entry
    guided = plan.get("guided")
    if guided and "probe" in fixed:      # as flops.guided_costs: the base policy's look plus one probe read, the read less one
        base = by_policy[guided["base"]]
        by_policy[guided["policy"]] = {"per_look_ms": round(base["per_look_ms"] + fixed["probe"], 4), "read_ms": round(read - fixed["probe"], 4),
                                       "guide_probe_ms": round(fixed["probe"], 4), "per_sequence_ms": base["per_sequence_ms"]}
    runs = [*progress["looks"].values(), *progress.get("fixed", {}).values(), progress["read"],
            *[part for m in progress.get("multi", {}).values() for part in m["parts"].values()]]
    clocks = [v["gpu_clock_mhz"]["min"] for v in runs if v.get("gpu_clock_mhz")]
    temps = [v["gpu_temp_c_max"] for v in runs if v.get("gpu_temp_c_max") is not None]
    top = by_policy.get("R-IID") or {"per_look_ms": None}      # R-IID's at the top, as latency.json; none for a file of other policies alone
    found = {"model_id": plan["model_id"], "per_look_ms": top["per_look_ms"], "read_ms": round(read, 4), "policies": by_policy,
             "look_ms_by_tokens": {str(n): round(looks[n], 4) for n in sorted(looks)}, "fixed_engines_ms": {k: round(v, 4) for k, v in fixed.items()},
             "method": "Jetson Nano, TensorRT float32 engines timed with trtexec: GPU compute time at batch 1, each call a replayed CUDA graph, "
                       "median of at least 50 calls after 2 s of warm-up; "
                       + ("one look engine (the same tokens wherever a look falls), plus the scene's preparation, once a run(), over the "
                          f"{looks_per_sequence} looks of a sequence; " if "look" in fixed else
                          f"one look engine at {plan['single_engine_tokens']} tokens (the most a look keeps inside the scene) for every look, "
                          "each look's tokens up to that number with the rest masked; " if plan.get("single_engine_tokens") else
                          f"a look per token count its looks take (one engine per count), per look policy the mean over its {sequences} "
                          "fixed sequences of the mean of their looks; ") + "the read its own engine",
             "device": f"Jetson Nano ({device['l4t']}, TensorRT {device['tensorrt']}), MAXN, jetson_clocks", "batch": 1,
             "gpu_clock_mhz_min": min(clocks) if clocks else None, "gpu_temp_c_max": max(temps) if temps else None,
             "engines_built_with_cudnn": sorted(k for k, v in [*progress.get("fixed", {}).items(), ("read", progress["read"])] if v.get("built_with") == BUILD_WITH_CUDNN),
             "engines_built_with_768_mb": sorted(k for k, v in [*progress.get("fixed", {}).items(), ("read", progress["read"])] if v.get("built_with") == BUILD_WIDE),
             "accuracy": progress["accuracy"], "export_accuracy": plan["accuracy"], "cut": plan["cut"], "tokens": plan["tokens"],
             "passes": plan["passes"], "scene_wh": plan["scene_wh"]}
    if without_tracker:
        found["box_policies_waiting_for_the_tracker"] = without_tracker
    if progress.get("multi_error"):
        multis = plan.get("multis") or ([plan["multi"]] if plan.get("multi") else [])
        found["policies_not_timed"] = {policy: progress["multi_error"] for multi in multis for policy in multi.get("policies", ["Obj-MF-Overlap"]) if policy not in by_policy}
    return found
