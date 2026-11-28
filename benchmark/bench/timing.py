"""bench latency: a model's latency on this machine's GPU (job/latency.py), the time axis of the task graphs, or with --device nano on the
Jetson Nano (bench/nano). The model's folder is copied
from the cluster for the measurement and removed after it; a reference model runs from its wrapper here. With baselines, DINOv3-B's one forward
is timed at the sizes the baseline rows name, once for the machine (results/latency_baselines.json)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import config, paths
from .dispatch import RSYNC_SSH, copy, find_record


def baseline_file() -> Path:
    return config.results_dir() / "latency_baselines.json"


def others_on_gpu() -> list[str]:
    """Processes computing on this machine's GPU (nvidia-smi), which would share it with the timing."""
    try:
        listed = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    found = []
    for line in filter(None, (part.strip() for part in listed.splitlines())):
        pid = line.split(",")[0].strip()
        command = subprocess.run(["ps", "-o", "args=", "-p", pid], capture_output=True, text=True).stdout.strip()
        found.append(f"{line} {command[:120]}")
    return found


def model_folder(rec: dict, folder: str = "") -> tuple[Path, Path | None]:
    """The model's folder to time it from: --folder, a reference model's wrapper here, or a temporary copy of its folder on the cluster
    (code/ and model/), which the caller removes. Returns (folder, the copy or None)."""
    if folder:      # a copy of the model's folder on this machine, its code and model/ as on the cluster
        return Path(folder), None
    if rec.get("role") == "reference":
        return config.CODE_ROOT / rec["wrapper"], None
    if rec.get("source", "").startswith(f"{config.CLUSTER_HOST}:"):
        paths.need(cluster_host=config.CLUSTER_HOST)
        fetched = Path(tempfile.mkdtemp(prefix=f"latency_{rec['model_key']}_", dir=config.work_dir()))
        source = rec["source"].split(":", 1)[1]
        for part in ("code", "model"):
            copy(["-a", "-e", RSYNC_SSH, f"{config.CLUSTER_HOST}:{source}/{part}/", f"{fetched / part}/"])
        return fetched, fetched
    raise SystemExit("bench latency needs the model's folder on the cluster (bench add <cluster>:<path>) or a reference model")


FILES = {"rtx5090": ("latency.json", "latency_still.json"), "nano": ("latency_nano.json", "latency_nano_still.json")}


def same_as(model_id: str, source_id: str, only: str = "") -> int:
    """The latency of a model whose runs are the source's to the operation (the same code, the same FLOPs for each policy; a fine-tune
    of it, say), taken from the source's files on every device, for only (comma-separated policies; all the source has when empty).
    Each file says where its times come from (timed_on). Refuses when the code or the FLOPs differ."""
    rec, src = find_record(model_id), find_record(source_id)
    if rec.get("code_sha256") != src.get("code_sha256") or rec.get("entry") != src.get("entry"):
        raise SystemExit(f"{model_id} and {source_id} do not run the same code: time {model_id} itself")
    wanted = {p for p in only.split(",") if p}
    flops = [json.loads((config.results_dir() / m / "flops" / "flops.json").read_text()).get("policies", {}) for m in (model_id, source_id)]
    for policy in wanted or set(flops[1]):
        if policy in flops[0] and policy in flops[1] and flops[0][policy] != {**flops[1][policy]}:
            mine, theirs = flops[0][policy], flops[1][policy]
            if (mine.get("per_look"), mine.get("per_fixation_by_count")) != (theirs.get("per_look"), theirs.get("per_fixation_by_count")):
                raise SystemExit(f"{policy}: {model_id}'s FLOPs differ from {source_id}'s: time {model_id} itself")
    out_dir = config.results_dir() / model_id / "latency"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for device, names in FILES.items():
        for name in names:
            path = config.results_dir() / source_id / "latency" / name
            if not path.exists():
                continue
            found = json.loads(path.read_text())
            policies = {p: v for p, v in (found.get("policies") or {}).items() if not wanted or p in wanted}
            if not policies:
                continue
            found.update({"model_id": model_id, "policies": policies, "timed_on": source_id})
            if wanted and "R-IID" not in policies:      # the top look is R-IID's: none when it is not taken
                found["per_look_ms"] = None
            found.pop("policies_added_alone", None)
            (out_dir / name).write_text(json.dumps(found, indent=1))
            written.append(f"{name} ({', '.join(policies)})")
    print(f"latency {model_id}: taken from {source_id}: {'; '.join(written) or 'nothing (the source has no latency for those policies)'}", flush=True)
    return 0


def measure(model_id: str | None, baselines: bool, folder: str = "", device: str = "rtx5090", only: str = "", still_only: str = "") -> int:
    if device == "nano":
        from .nano import latency as nano_latency

        return nano_latency.measure(model_id, baselines, folder, only, still_only)
    paths.need(local_gpu_python=config.LOCAL_GPU_PYTHON)
    busy = others_on_gpu()
    if busy:        # the times are only comparable on a GPU the timing has to itself
        raise SystemExit("bench latency needs this machine's GPU to itself; computing on it now:\n  " + "\n  ".join(busy))
    python = str(Path(config.LOCAL_GPU_PYTHON) / "python")
    environment = {**os.environ, "PYTHONPATH": str(config.CODE_ROOT), "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    command = [python, "-m", "bench.job.latency"]
    fetched = None
    if model_id:
        rec = find_record(model_id)
        folder, fetched = model_folder(rec, folder)
        record_file = config.work_dir() / f"latency_{rec['model_key']}.json"
        record_file.parent.mkdir(parents=True, exist_ok=True)
        record_file.write_text(json.dumps(rec))
        command += ["--record", str(record_file), "--model-folder", str(folder), "--out", str(config.results_dir() / model_id / "latency" / "latency.json")]
        if only:
            command += ["--policies", only]
        if still_only:
            command += ["--still-policies", still_only]
    if baselines:
        names = list(json.loads((config.CODE_ROOT / "flops.json").read_text())["one_pass"])
        command += ["--teacher", ",".join(names), "--teacher-out", str(baseline_file())]
    try:
        return subprocess.run(command, env=environment, cwd=config.CODE_ROOT).returncode
    finally:
        if fetched is not None:
            shutil.rmtree(fetched, ignore_errors=True)
