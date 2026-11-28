"""bench run sends work to the cluster and bench open collects it. The system itself stays on this machine: the cluster gets a code copy
and a batch job, and only result files come back. Without --go nothing leaves this machine."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import uuid
import shutil
import subprocess
import time

from . import config, paths, record, teachers

DATA = config.DATA       # task -> dataset folder on the cluster ($BENCH_ROOT/paths.json, PATHS.md)
ROOT_VARIABLE = {"davis": "DAVIS_ROOT", "ytvos": "YTVOS_ROOT", "mose": "MOSE_ROOT", "ade": "ADE20K_ROOT", "imagenet": "IMAGENET_VAL", "nyu": "NYU_ROOT", "ssv2": "SSV2_ROOT",
                 "tapvid": "DAVIS_ROOT", "navi": "NAVI_ROOT", "spair": "SPAIR_ROOT"}
# A task name of this system -> the job's task and flags. ssv2_own: SSv2 read through the model's own probe; ade_square: ADE20K on each
# image's centre square instead of the paper's 512 x 512 squash.
JOB_TASK = {"ssv2_own": ("ssv2", ["--own-probe"]), "ade_square": ("ade", ["--square"]),
            # "their preferable": the whole frame, squashed to the model's square scene
            "davis_whole": ("davis", ["--whole"]), "ytvos_whole": ("ytvos", ["--whole"]), "mose_whole": ("mose", ["--whole"]),
            "ssv2_whole": ("ssv2", ["--whole"]), "ssv2_own_whole": ("ssv2", ["--own-probe", "--whole"]), "imagenet_whole": ("imagenet", ["--whole"]),
            "nyu_whole": ("nyu", ["--whole"]), "tapvid_whole": ("tapvid", ["--whole"]),
            "navi_square": ("navi", ["--square"]), "spair_square": ("spair", ["--square"])}
# GPU-hours per full job, measured on GH200 with a 40-GFLOP foveated model on a 1,280 px scene (tracking in worker processes; ADE and
# NYU with their standard heads on 16-glimpse episodes, 3.6 and 3.7 hours) and, for the whole-frame tracking and ImageNet views, the
# released CanViT-B. The shared teacher heads (the NYU teacher head, the SSv2 teacher probes) are kept in HEADS once trained, so these
# assume them kept. SSv2: scoring through a kept probe, 12 rollouts of 24,777 videos, took about 1.8 hours on 4 GPUs; the model's own
# probe, 4.0 s per sweep step and 1.1 s per chosen step on 4 GPUs. The job's time limit is twice the estimate.
# YouTube-VOS and MOSE (R-IID and U-IID at K=1 to 16, 62 looks a frame with keep and reset), on one GH200 for CanViT-B and 40-GFLOP
# foveated models: the K=1 and 4 rows took 0.5-0.7 h and 0.85-1.0 h (jobs 8292680-8313052), the K=2, 8 and 16 rows 1.9-3.1 h and
# 2.5-4.0 h (jobs 8317489-8317582); CanViT-B's whole frames 0.5 + 1.9 h and 1.4 + 2.6 h. A native-aspect model's whole frames run slower
# (fewer tracking workers): give it --hours.
GPU_HOURS = {"ssv2_whole": 6.0, "ssv2_own_whole": 80.0, "flops": 0.1, "davis": 0.6, "davis_whole": 0.6, "ytvos": 4.0, "ytvos_whole": 4.0, "mose": 5.0, "mose_whole": 7.5, "ade": 3.8, "ade_square": 3.8, "imagenet": 1.3, "nyu": 4.0, "ssv2": 6.0, "ssv2_own": 80.0, "imagenet_whole": 0.8, "nyu_whole": 4.0,
             # TAP-Vid-DAVIS (R-IID and U-IID at K = 1 to 16 with memory carried and reset, 30 videos) and the two correspondence sets
             # (two rows of 21 glimpses): measured on one RTX 5090 with a 40-GFLOP foveated model and 6 worker processes, set high for GH200.
             "tapvid": 0.5, "tapvid_whole": 0.5, "navi": 0.3, "spair": 0.3, "navi_square": 0.3, "spair_square": 0.3}
# A handed-over model on ImageNet, where the released CanViT-B's 1.3 does not hold: six rows of 21 looks on 50,000 images is 6.3 million
# looks, at about 2.6 to 3.2 ms a look (36-GFLOP foveated models on ADE20K) about 5 GPU-hours. An estimate, not yet measured.
MODEL_GPU_HOURS = {"imagenet": 6.0, "imagenet_whole": 6.0}
FULL_ITEMS = {"ssv2_whole": 24777, "ssv2_own_whole": 24777, "flops": 1, "davis": 30, "davis_whole": 30, "ytvos": 690, "ytvos_whole": 690, "mose": 301, "mose_whole": 301, "ade": 2000, "ade_square": 2000, "imagenet": 50000, "nyu": 654, "ssv2": 24777, "ssv2_own": 24777, "imagenet_whole": 50000, "nyu_whole": 654,
              "tapvid": 30, "tapvid_whole": 30, "navi": 555, "spair": 3600, "navi_square": 555, "spair_square": 3600}      # navi: tools/prepare_navi.py's pairs
SMALL_ROWS = {"ssv2_whole": "R-IID:1:0,R-IID:4:0", "ssv2_own_whole": "R-IID:1:0,R-IID:4:0", "flops": "", "davis": "R-IID:1:0,R-IID:4:0,C2F:4:0", "davis_whole": "R-IID:1:0,R-IID:4:0,C2F:4:0", "ytvos": "R-IID:1:0,R-IID:4:0", "ytvos_whole": "R-IID:1:0,R-IID:4:0",
              "mose": "R-IID:1:0,R-IID:4:0", "mose_whole": "R-IID:1:0,R-IID:4:0", "ade": "C2F:0,R-IID:0", "ade_square": "C2F:0,R-IID:0", "imagenet": "", "nyu": "C2F:0,R-IID:0",
              "ssv2": "R-IID:1:0,R-IID:4:0", "ssv2_own": "R-IID:1:0,R-IID:4:0", "imagenet_whole": "", "nyu_whole": "C2F:0,R-IID:0",
              "tapvid": "R-IID:1:0,U-IID:4:0", "tapvid_whole": "R-IID:1:0,U-IID:4:0", "navi": "U-IID:0", "spair": "U-IID:0", "navi_square": "U-IID:0", "spair_square": "U-IID:0"}
SMALL_ROW_SHARE = {"ssv2_whole": 5 / 7, "ssv2_own_whole": 5 / 7, "flops": 1.0, "davis": 9 / 56, "davis_whole": 9 / 56, "ytvos": 5 / 62, "ytvos_whole": 5 / 62, "mose": 5 / 62, "mose_whole": 5 / 62, "ade": 2 / 5, "ade_square": 2 / 5, "imagenet": 1.0, "nyu": 2 / 5, "ssv2": 5 / 7, "ssv2_own": 5 / 7, "imagenet_whole": 1.0, "nyu_whole": 2 / 5,
                   "tapvid": 5 / 62, "tapvid_whole": 5 / 62, "navi": 1 / 2, "spair": 1 / 2, "navi_square": 1 / 2, "spair_square": 1 / 2}     # a small run's looks as a share of a full run's
HEAD_TRAINING_TASKS = ("ade", "ade_square", "nyu", "nyu_whole", "ssv2_own", "ssv2_own_whole")     # jobs that train a head on the model's output
# A job's CPUs and memory where the default (24 CPUs and 96 GB a GPU) starves it. The cluster charges max(GPUs/4, CPUs/288, memory/864 GB)
# of a node, so one GPU may take 72 CPUs and 216 GB at no extra charge: the head trainings' data loaders need them to keep the GPU busy.
CPUS = {"ade": 72, "ade_square": 72, "nyu": 72, "nyu_whole": 72,
        # tracking: one GPU and its share of a node's cores, with worker processes for the CPU-bound scoring (tracking.parallel_videos);
        # 200 GB: run.py starts one worker per 8 GB, 25 here. Large sets run on several nodes (bench run --nodes 4).
        "davis": 72, "davis_whole": 72, "ytvos": 72, "ytvos_whole": 72, "mose": 72, "mose_whole": 72, "tapvid": 72, "tapvid_whole": 72}
MEMORY_GB = {"ade": 200, "ade_square": 200, "nyu": 200, "nyu_whole": 200, "davis": 200, "davis_whole": 200, "ytvos": 200, "ytvos_whole": 200, "mose": 200, "mose_whole": 200, "tapvid": 200, "tapvid_whole": 200}
SMALL_PROBE_STEPS = 200                                               # enough to see a head train and to measure a step
SMALL_SSV2 = ["--probe-train-videos", "6400", "--probe-epochs", "2", "--sweep-epochs", "1"]
SMALL_PROBE_ARGS = {"ade": ["--probe-steps", str(SMALL_PROBE_STEPS)], "ade_square": ["--probe-steps", str(SMALL_PROBE_STEPS)], "nyu": ["--probe-steps", str(SMALL_PROBE_STEPS)], "nyu_whole": ["--probe-steps", str(SMALL_PROBE_STEPS)], "ssv2": SMALL_SSV2, "ssv2_own": SMALL_SSV2, "ssv2_whole": SMALL_SSV2, "ssv2_own_whole": SMALL_SSV2}
# What a run sends. Each family is video or still and has up to two views: "our" preferable scores each image's centre
# square, "their" preferable the whole image, squashed to the model's square scene. A run picks families, a kind and views; by default
# every family but SSv2, our view only. A family's view without a job yet is named and left out.
FAMILIES = {
    "davis": ("video", {"our": ["davis"], "their": ["davis_whole"]}),
    "ytvos": ("video", {"our": ["ytvos"], "their": ["ytvos_whole"]}),
    "mose": ("video", {"our": ["mose"], "their": ["mose_whole"]}),
    "ssv2": ("video", {"our": ["ssv2", "ssv2_own"], "their": ["ssv2_whole", "ssv2_own_whole"]}),
    "ade": ("still", {"our": ["ade_square"], "their": ["ade"]}),
    "imagenet": ("still", {"our": ["imagenet"], "their": ["imagenet_whole"]}),
    "nyu": ("still", {"our": ["nyu"], "their": ["nyu_whole"]}),
    "tapvid": ("video", {"our": ["tapvid"], "their": ["tapvid_whole"]}),
    # Their preferable is Probe3D's scene (NAVI's square around the object, SPair's image padded to a square).
    "navi": ("still", {"our": ["navi_square"], "their": ["navi"]}),
    "spair": ("still", {"our": ["spair_square"], "their": ["spair"]}),
}
NEEDS_MODEL = ("tapvid", "tapvid_whole", "navi", "spair", "navi_square", "spair_square")      # SUBMISSION.md section 1 has no protocol files for them yet
LEFT_OUT_BY_DEFAULT = ("ssv2",)      # about 86 GPU-hours a view (6 scoring, 80 the model's own probe): run it when asked
# Jobs that read what another job of the same run keeps wait for it. None: each SSv2 view trains its own probes.
AFTER: dict[str, str] = {}


def family_of(task: str) -> str | None:
    return next((family for family, (_, views) in FAMILIES.items() if task in views["our"] + views["their"]), None)


def select(names: list[str], kind: str | None = None, our: bool = True, their: bool = False, jobs: list[str] | None = None, extracted: bool = False) -> tuple[list[str], list[str]]:
    """The tasks a run sends, in order, and a note for each family or view left out. names: families (davis, ytvos, mose, ssv2, ade,
    imagenet, nyu) or "all"; none, and no jobs: every family but SSv2. kind: "still" or "video" only. our, their: the views of the named
    families. jobs: task names taken as named, whatever the other options (ade for the squashed ADE job alone, ssv2 for the teacher probe)."""
    notes = []
    jobs = [job for job in jobs or [] if job]
    names = [name for name in names if name]
    if not names and not jobs:
        names = [family for family in FAMILIES if family not in LEFT_OUT_BY_DEFAULT]
        notes.append("SSv2 is left out by default: --tasks ssv2 (or --tasks all) runs it")
    elif names == ["all"]:
        names = list(FAMILIES)
    if names and not (our or their):
        raise SystemExit("no view: --our, --their or both")
    chosen: list[str] = []
    for name in names:
        if name not in FAMILIES:
            raise SystemExit(f"no family {name}: {', '.join(FAMILIES)} or all. One job by its name: --jobs {name}")
        family_kind, views = FAMILIES[name]
        if kind and family_kind != kind:
            continue
        for view, wanted in (("our", our), ("their", their)):
            if wanted and not views[view]:
                notes.append(f"{name}, {view} preferable: no job yet")
            chosen += views[view] if wanted else []
    for job in jobs:
        if job not in GPU_HOURS:
            raise SystemExit(f"task {job} is not built yet. Built: {sorted(GPU_HOURS)}")
        chosen.append(job)
    if extracted:      # SUBMISSION.md section 1: no model, so no head trained on its output
        own = [task for task in chosen if task in ("ssv2_own", "ssv2_own_whole")]
        chosen = [task for task in chosen if task not in own]
        if own:
            notes.append(f"{', '.join(own)}: the model's own probe needs the model; extracted outputs fill the teacher-probe column only")
        needs_model = [task for task in dict.fromkeys(chosen) if task in NEEDS_MODEL]
        chosen = [task for task in chosen if task not in NEEDS_MODEL]
        if needs_model:
            notes.append(f"{', '.join(needs_model)}: no protocol files for extracted outputs yet, so these run only with the model")
        return list(dict.fromkeys(chosen)), notes
    return list(dict.fromkeys(chosen)), notes


NHR_PER_GPU_HOUR = 0.25
MAX_JOB_HOURS = 24      # the cluster's per-job limit (QOS workq_qos)
GPUS = {"ssv2": 4, "ssv2_own": 4, "ssv2_whole": 4, "ssv2_own_whole": 4}      # GPUs per node; 4 is a whole node: 4 GH200, 288 cores
# Nodes per job; bench run --nodes overrides (SSv2: 1, 2 or 4, so the ranks divide its batch of 64). One node by default: the own probe's
# second stage is bound by the rollout's latency (0.87 s per step on 16 GPUs against 1.1 on 4), so 4 nodes cost about 210 GPU-hours
# against about 80 for a speed-up of 1.4. --nodes 4 when a deadline is near.
NODES: dict[str, int] = {}
# Several nodes talk over Slingshot through a libfabric plugin for NCCL, whose library folders are a setting (cluster_multinode_libs,
# PATHS.md), added by hand so the job keeps PyTorch's own NCCL.
MULTI_NODE_ENV = f"""export LD_LIBRARY_PATH=${{LD_LIBRARY_PATH:-}}:{config.CLUSTER_MULTINODE_LIBS}
export NCCL_NET="AWS Libfabric" FI_PROVIDER=cxi NCCL_SOCKET_IFNAME=hsn NCCL_CROSS_NIC=1 FI_CXI_DISABLE_HOST_REGISTER=1 FI_MR_CACHE_MONITOR=userfaultfd FI_CXI_DEFAULT_CQ_SIZE=131072
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET"""
HEADS = f"{config.CLUSTER_ROOT}/heads"     # heads trained on teacher features only, shared by every model
SSH = ["ssh", "-a", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", config.CLUSTER_HOST]
RSYNC_SSH = "ssh -a -x -o BatchMode=yes -o ConnectTimeout=25"


def job_task(task: str) -> str:
    return JOB_TASK.get(task, (task, []))[0]


def private(task: str) -> bool:
    """SSv2 is under a research licence that forbids third-party access."""
    return job_task(task) == "ssv2"


SETUP_FAILURES = ("kex_exchange_identification", "Connection reset by peer", "Connection closed by remote host", "Connection timed out", "Connection refused", "banner exchange")


def ssh_to(host: str) -> list[str]:
    return SSH[:-1] + [host]


def remote(command: list[str], *, input=None, text: bool = False, check: bool = True, repeatable: bool = True, tries: int = 5, host: str = config.CLUSTER_HOST):
    """Runs a command on the cluster (or another host). Its login nodes now and then drop a new connection (ssh exit 255), so it tries again
    after a pause. A command not safe to repeat (sbatch) is tried again only when the connection failed before the command could start."""
    for attempt in range(tries):
        reply = subprocess.run(ssh_to(host) + command, input=input, capture_output=True, text=text)
        if reply.returncode != 255:
            break
        error = reply.stderr if text else reply.stderr.decode(errors="replace")
        if not repeatable and not any(sign in error for sign in SETUP_FAILURES):
            break
        time.sleep(10 * (attempt + 1))
    if check and reply.returncode:
        raise subprocess.CalledProcessError(reply.returncode, ssh_to(host) + command, reply.stdout, reply.stderr)
    return reply


def copy(arguments: list[str], tries: int = 5) -> None:
    """rsync over ssh, tried again when the connection drops (exit 12 or 255); copying again is safe."""
    for attempt in range(tries):
        reply = subprocess.run(["rsync", *arguments])
        if reply.returncode not in (12, 255):
            break
        time.sleep(10 * (attempt + 1))
    if reply.returncode:
        raise subprocess.CalledProcessError(reply.returncode, ["rsync", *arguments])


def is_full(folder: Path) -> bool:
    for path in folder.glob("*/result.json"):
        result = json.loads(path.read_text())
        return result.get("n_items") == result.get("n_expected")
    return False


def can_reach(host: str = config.CLUSTER_HOST) -> bool:
    try:
        return subprocess.run(ssh_to(host) + ["true"], capture_output=True, timeout=60).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def find_record(model_id: str) -> dict:
    path = config.models_dir() / model_id / "model.json"
    if model_id in record.REFERENCES:
        record.save(record.REFERENCES[model_id])
    if not path.exists():
        raise SystemExit(f"no such model: {model_id}. See bench status.")
    return json.loads(path.read_text())


def code_files() -> list[Path]:
    """The job's code: only what it imports, not the 160 GB of experiments."""
    roots = [config.CODE_ROOT / "bench" / "job"]
    files = [p for root in roots for p in root.glob("*.py")]
    files += [config.CODE_ROOT / "bench" / name for name in ("__init__.py", "policies.py", "colors.py", "extraction.py", "teachers.py")]
    files += list((config.CODE_ROOT / "bench" / "items").glob("*.txt"))
    files += list((config.CODE_ROOT / "bench" / "items").glob("tapvid_*.json"))      # TAP-Vid-DAVIS's point tracks (tools/make_tapvid_items.py)
    files += list((config.CODE_ROOT / "bench" / "items" / "boxes").glob("*.json"))      # the box policies' tracker boxes (tools/track_boxes.py)
    files += list((config.CODE_ROOT / "bench" / "items" / "still_boxes").glob("*.json"))      # their detector boxes on still images (tools/detect_still_boxes.py)
    return sorted(files)


def code_hash() -> str:
    digest = hashlib.sha256()
    for path in code_files():
        digest.update(str(path.relative_to(config.CODE_ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def script_tag(model_id: str) -> str:
    """The model's mark in its batch scripts' names (jobs/<task>_<code>_<tag>.sbatch): Slurm shows it as the job's command, so bench
    remove finds the model's queued jobs by it."""
    return hashlib.sha256(model_id.encode()).hexdigest()[:8]


def parse_limits(text: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in text.split(",") if part)


def plan(rec: dict, tasks: list[str], limits: dict[str, str], nodes: int | None = None, hours: float | None = None) -> list[dict]:
    """nodes, hours: override the task's node count and the job's time limit (hours; one job, no chain)."""
    plans = []
    for task in tasks:
        if task not in GPU_HOURS:
            raise SystemExit(f"task {task} is not built yet. Built: {sorted(GPU_HOURS)}")
        limit = limits.get(task) or limits.get(family_of(task) or task)      # a family's limit holds for each of its tasks
        items = FULL_ITEMS[task] if not limit else int(limit) if limit.isdigit() else len(limit.split("+"))
        share = items / FULL_ITEMS[task] * (SMALL_ROW_SHARE[task] if limit else 1.0)
        count = nodes or NODES.get(task, 1)
        if job_task(task) == "ssv2" and 64 % (count * GPUS[task]):
            raise SystemExit(f"SSv2 on {count} nodes: {count * GPUS[task]} ranks do not divide its batch of 64")
        base = MODEL_GPU_HOURS.get(task, GPU_HOURS[task]) if rec.get("role") != "reference" else GPU_HOURS[task]
        plans.append({"task": task, "limit": limit, "items": items, "gpu_hours": base * share, "nodes": count, "hours": hours})
    return plans


# Heads trained on a teacher's features only are trained by the first full job that needs them and kept in the teacher's folder of HEADS
# (bench/teachers.py, heads; DINOv3's in HEADS itself) for every later model with that teacher. GPU_HOURS assume them kept; a full run
# adds the training when they are not. The SSv2 teacher probe of each view: about 60 GPU-hours (README.md). The NYUv2 teacher head and,
# for a teacher with no released ADE20K probe, its ADE20K probe of each table: estimates (no new teacher's has been trained yet).
TEACHER_PROBE_HOURS = 60.0
TEACHER_HEAD_HOURS = {"ssv2": TEACHER_PROBE_HOURS, "ssv2_whole": TEACHER_PROBE_HOURS, "nyu": 2.0, "nyu_whole": 2.0, "ade": 2.0, "ade_square": 2.0}
SSV2_UPDATE_VIDEOS = 152022      # 90% of SSv2's 168,913 training videos (bench/job/action.py)
NYU_HEAD_STEPS = 38400           # bench/job/depth.py STEPS
ADE_PROBE_STEPS = 40000          # bench/job/probe.py STEPS


def teacher_heads(teacher: teachers.Teacher | None = None) -> str:
    """The teacher's folder of the shared heads store (bench/job/run.py derives the same from the record)."""
    teacher = teacher or teachers.get(None)
    return f"{HEADS}/{teacher.heads}" if teacher.heads else HEADS


def teacher_probe(task: str, teacher: teachers.Teacher | None = None) -> str:
    """The kept file of the teacher probe a full SSv2 job reads (bench/job/action.py names it)."""
    view = "squash" if task == "ssv2_whole" else "square"
    return f"{teacher_heads(teacher)}/ssv2_attentive_probe_{view}_{SSV2_UPDATE_VIDEOS}_20_2.pt"


def teacher_head(task: str, teacher: teachers.Teacher) -> str | None:
    """The kept head on the teacher's features a full job of the task reads, or None: SSv2's teacher probe, the NYUv2 teacher head
    (bench/job/depth.py names it; one file for both views), the ADE20K teacher probe of each table for a teacher with no released one
    (bench/job/probe.py teacher_probe_name)."""
    if task in ("ssv2", "ssv2_whole"):
        return teacher_probe(task, teacher)
    if task in ("nyu", "nyu_whole"):
        return f"{teacher_heads(teacher)}/nyu_square_teacher_head_direct_{NYU_HEAD_STEPS}.pt"
    if task in ("ade", "ade_square") and not teacher.ade_probe:
        return f"{teacher_heads(teacher)}/ade_teacher_probe_{'square' if task == 'ade_square' else 'squash'}_{ADE_PROBE_STEPS}.pt"
    return None


def add_teacher_probe_training(plans: list[dict], check: bool, teacher: teachers.Teacher | None = None) -> None:
    """For each full job whose head on the teacher's features is not kept on the cluster yet, the hours to train it. Unreachable counts as
    not kept. check False (a dry run, which reaches no host): only a note. The NYUv2 and ADE20K heads are looked for only for a teacher
    with its own folder of the store: DINOv3's were kept before teachers were plural, and the tasks' hours were measured with them."""
    teacher = teacher or teachers.get(None)
    for item in plans:
        task = item["task"]
        path = teacher_head(task, teacher)
        if path is None or item["limit"] or (task not in ("ssv2", "ssv2_whole") and not teacher.heads):
            continue
        what = "teacher probe" if task in ("ssv2", "ssv2_whole", "ade", "ade_square") else "teacher head"
        hours = TEACHER_HEAD_HOURS[task]
        whose = f"once for every model with {teacher.label} as teacher" if teacher.heads else "once for every model"
        if not check:
            item["note"] = f"if its {what} is not kept yet, the job trains it first (about {hours:.0f} more GPU-hours, {whose})"
            continue
        try:
            kept = remote(["test", "-f", path], check=False, tries=2).returncode == 0
        except Exception:      # no answer: plan for the training
            kept = False
        if not kept:
            item["gpu_hours"] += hours
            item["note"] = f"its {what} is not kept yet, so this job trains it first (about {hours:.0f} GPU-hours, {whose})"


def wall_hours(item: dict) -> float:
    return item["gpu_hours"] / (GPUS.get(item["task"], 1) * item.get("nodes", 1))


def parts(item: dict) -> int:
    """Jobs in a chain: a task longer than the per-job limit continues from its checkpoints in the next job."""
    if item.get("hours"):
        return 1
    return max(1, math.ceil(wall_hours(item) * 2 / MAX_JOB_HOURS))


def job_environment(code: str) -> str:
    """The lines that set up every job: the cluster's Python environment, this code copy with DINOv3's and the DAVIS evaluation's
    code on the import path, the offline Hugging Face cache (all from $BENCH_ROOT/paths.json, PATHS.md)."""
    c = config.CLUSTER
    return f"""export PATH="{c['cluster_python']}:$PATH"
export PYTHONPATH="{code}:{c['cluster_dinov3']}:{c['cluster_davis_eval']}"
export HF_HOME="{c['cluster_hf_home']}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"""


def needed_settings(tasks: list[str], multinode: bool = False) -> None:
    """Stops before anything is sent when a setting the jobs need is missing."""
    values = {"cluster_host": config.CLUSTER_HOST, "cluster_root": config.CLUSTER_ROOT, **config.CLUSTER}
    if multinode:
        values["cluster_multinode_libs"] = config.CLUSTER_MULTINODE_LIBS
    values.update({f"data for {job_task(task)}": DATA[job_task(task)] for task in tasks if job_task(task) in DATA})
    paths.need(**{name.replace(" ", "_"): value for name, value in values.items()})


def job_script(rec: dict, item: dict, code: str, model_folder: str, out: str) -> str:
    task = item["task"]
    extra = list(JOB_TASK.get(task, (task, []))[1]) + (["--extracted"] if rec.get("route") == "extracted" else [])
    hours = min(max(1, math.ceil(item["hours"] or wall_hours(item) * 2)), MAX_JOB_HOURS)
    gpus, nodes = GPUS.get(task, 1), item.get("nodes", 1)
    if item["limit"]:
        # A small run keeps the fewest rows that still exercise every check.
        chosen = ["--limit", item["limit"]] if item["limit"].isdigit() else ["--samples", item["limit"].replace("+", ",")]
        extra += chosen + (["--rows", item.get("rows") or SMALL_ROWS[task]] if (item.get("rows") or SMALL_ROWS[task]) else []) + SMALL_PROBE_ARGS.get(task, [])
    elif item.get("rows"):      # a full run of chosen rows only, e.g. a reference model's baseline rows
        extra += ["--rows", item["rows"]]
    if item.get("reuse_heads") and task in HEAD_TRAINING_TASKS and not task.startswith("ssv2"):
        extra += ["--reuse-heads"]      # score again through the head the last run of the task kept, if trained as this run would train it
    # Canvas updates a look: bench run --passes (a comparison, kept aside), else the record's still_passes on a still-image task (record.py)
    passes = item.get("passes") or (rec.get("still_passes") if record.is_still(task) else None)
    if passes:
        extra += ["--passes", str(int(passes))]
    arguments = " ".join(shlex.quote(a) for a in extra)
    return f"""#!/usr/bin/env bash
#SBATCH --job-name=bench_{task}
#SBATCH --nodes={nodes}
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node={gpus}
#SBATCH --cpus-per-task={CPUS.get(task, 24 if gpus == 1 else 72 * gpus)}
#SBATCH --mem={MEMORY_GB.get(task, 96 if gpus == 1 else 110 * gpus)}G
#SBATCH --time={hours:02d}:00:00
#SBATCH --output={config.CLUSTER_ROOT}/logs/%x_%j.out
set -euo pipefail
{"umask 077  # a research licence forbids third-party access" if private(task) else ""}
{job_environment(code)}
{f'export {ROOT_VARIABLE[job_task(task)]}="{DATA[job_task(task)]}"' if job_task(task) in DATA else ""}
export BENCH_HEADS={HEADS}
{"export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600  # a rank waiting minutes for the others must not be killed by the NCCL watchdog (480 s by default)" if gpus > 1 else ""}
{MULTI_NODE_ENV if nodes > 1 else ""}
cd {code}
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
{launcher(gpus, nodes)} -m bench.job.run --record {out}.model.json {f"--model-folder {model_folder} " if model_folder else ""}--out {out} --task {job_task(task)} {arguments}{f" --skip-if-done --chain {item.get('chain') or 'none'}" if parts(item) > 1 else ""}
"""


def launcher(gpus: int, nodes: int) -> str:
    if nodes > 1:     # one torchrun per node, meeting at the first node
        return ('nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); port=$((29500 + SLURM_JOB_ID % 1000))\n'
                f'srun --ntasks={nodes} --ntasks-per-node=1 --cpus-per-task=$SLURM_CPUS_PER_TASK --kill-on-bad-exit=1 '
                f'torchrun --nnodes={nodes} --nproc_per_node={gpus} --rdzv_backend=c10d --rdzv_endpoint="${{nodes[0]}}:$port" --rdzv_id=$SLURM_JOB_ID')
    return "python -u" if gpus == 1 else f"torchrun --standalone --nproc_per_node={gpus}"


def run(model_id: str, tasks: list[str], limit_text: str, go: bool, dependency: str = "", nodes: int | None = None, hours: float | None = None, rows: str = "",
        kind: str | None = None, our: bool = True, their: bool = False, jobs: list[str] | None = None, reuse_heads: bool = False, passes: int = 0) -> int:
    """tasks, kind, our, their, jobs: what to send (select). dependency: a Slurm dependency for the first job of each task, for example
    after:<job>+110 to start once another model's job has kept a shared teacher head. passes: a avit model run at this number of
    canvas updates a look instead of its checkpoint's, a comparison whose results go aside to the work folder (fetch_results), never to
    the tables."""
    rec = find_record(model_id)
    if passes and (limit_text or reuse_heads):
        raise SystemExit("--passes: a full run of its own, without --limit or --reuse-heads")
    extracted = rec.get("route") == "extracted"
    tasks, notes = select(tasks, kind, our, their, jobs, extracted)
    # ImageNet reads the model's CLS through the teacher's classifier. A model that declares no CLS (has_cls) has nothing to score; the
    # released CanViT-B runs it through its own classifier wrapper, without the reference wrapper the other tasks use, so on its own.
    teacher = teachers.of(rec)      # the model's teacher (bench/teachers.py)
    for name in ("imagenet", "imagenet_whole"):
        if name in tasks and not extracted and rec.get("role") != "reference" and not rec.get("has_cls"):
            tasks.remove(name)
            notes.append(f"{name}: the model declares no CLS (has_cls is not true in its record), so there is nothing to score")
        elif name in tasks and not teacher.imagenet_classifier:
            tasks.remove(name)
            notes.append(f"{name}: the model's teacher, {teacher.name}, has no released ImageNet-1k classifier to read its CLS through")
    classified = [name for name in ("imagenet", "imagenet_whole") if name in tasks]
    if classified and rec.get("role") == "reference" and len(tasks) > len(classified):
        tasks = [task for task in tasks if task not in classified]
        notes.append(f"{', '.join(classified)} run on their own for a reference model: bench run {model_id} --jobs {','.join(classified)}")
    # A head on the model's output trains on the model's own training episodes (SUBMISSION.md section 2, train_episode).
    headed = [task for task in tasks if task in HEAD_TRAINING_TASKS]
    if headed and not extracted and not (rec.get("head_episode") or rec.get("train_episode")):
        tasks = [task for task in tasks if task not in headed]
        notes.append(f"{', '.join(headed)}: the record declares no train_episode, which the heads on the model's output train on; add it with bench add --fields")
    for note in notes:
        print(f"  {note}")
    if not tasks:
        raise SystemExit("nothing to run: the options leave no task")
    wrapper = None
    if rec.get("role") == "reference" and (rec.get("wrapper") is None or set(tasks) <= {"imagenet", "imagenet_whole"}):
        model_folder = ""
    elif rec.get("role") == "reference":
        if "imagenet" in tasks or "imagenet_whole" in tasks:
            raise SystemExit("run ImageNet for a reference model on its own: bench run canvit_b_released --tasks imagenet")
        wrapper = config.CODE_ROOT / rec["wrapper"]
        model_folder = f"{config.CLUSTER_ROOT}/{rec['wrapper']}"
    elif rec.get("source", "").startswith(f"{config.CLUSTER_HOST}:"):
        model_folder = rec["source"].split(":", 1)[1]
    else:
        raise SystemExit("the model folder must be on the cluster: add it with bench add <cluster>:<path>")
    # FLOPs are part of the protocol: a model without its measurement gets the flops task with its first run (SUBMISSION.md, Compute).
    queued = [json.loads(j.read_text()) for j in config.jobs_dir().glob("*.json")] if config.jobs_dir().is_dir() else []
    queued = any(j["model_id"] == model_id and j["task"] == "flops" and j.get("state") == "submitted" for j in queued)
    # Nothing to count for section 1, which declares gflops_per_look and gflops_per_read in meta.json; and a --passes comparison keeps
    # the model's FLOPs those of its folder's own number of passes.
    if extracted or passes:
        tasks = [task for task in tasks if task != "flops"]
    elif model_folder and "flops" not in tasks and not queued and not (config.results_dir() / model_id / "flops" / "flops.json").exists():
        tasks = [*tasks, "flops"]
        print("  the model's FLOPs are not measured yet: the flops task is added")
    code = f"{config.CLUSTER_ROOT}/code/{code_hash()}"
    plans = plan(rec, tasks, parse_limits(limit_text), nodes, hours)
    add_teacher_probe_training(plans, check=go, teacher=teacher)
    for p in plans:
        p["rows"] = rows
        p["reuse_heads"] = reuse_heads
        p["passes"] = passes
        p["chain"] = uuid.uuid4().hex[:12]      # the parts of one chain share it; a folder of an earlier run never matches it
    total = sum(p["gpu_hours"] for p in plans)
    print(f"{model_id}")
    for p in plans:
        print(f"  {p['task']}: {p['items']} of {FULL_ITEMS[p['task']]} samples, about {p['gpu_hours']:.2f} GPU-hours" + (f" on {p['nodes']} nodes" if p["nodes"] > 1 else "")
              + (f"; {p['note']}" if p.get("note") else ""))
    back = config.work_dir() / f"passes{passes}_<task>_{model_id}_<job>" if passes else config.results_dir() / model_id
    print(f"  total about {total:.2f} GPU-hours, {total * NHR_PER_GPU_HOUR:.2f} NHR. Results come back to {back}")
    scripts = {}
    for p in plans:
        # A full run of chosen rows adds them to the task's results (fetch_results merges); it never replaces the other rows.
        tag = "limit" if p["limit"] else f"passes{passes}" if passes else "rows" if p.get("rows") else "full"
        out = f"{config.CLUSTER_ROOT}/results/{model_id}/{p['task']}_{tag}" + (f"_{hashlib.sha256(p['rows'].encode()).hexdigest()[:8]}" if p.get("rows") and tag != "limit" else "")
        scripts[p["task"]] = (job_script(rec, p, code, model_folder, out), out, tag, parts(p), p["chain"])
        if parts(p) > 1:
            print(f"  {p['task']} runs as a chain of {parts(p)} jobs of at most {MAX_JOB_HOURS} hours; each continues from the last checkpoint and a finished chain skips the rest")
    if not go:
        for task, (script, *_) in scripts.items():
            print(f"\n--- the batch job for {task}, not submitted (add --go) ---\n{script}")
        return 0
    needed_settings(tasks, multinode=any(p["nodes"] > 1 for p in plans))
    if not can_reach():
        raise SystemExit("The cluster does not answer. Log in to it again, then try again.")
    remote(["mkdir", "-p", "-m", "700", HEADS])
    if teacher.heads:      # the teacher's own folder of the store
        remote(["mkdir", "-p", "-m", "700", teacher_heads(teacher)])
    if wrapper is not None:     # the reference model's contract wrapper, and the empty checkpoint path the contract names
        remote(["mkdir", "-p", f"{model_folder}/code", f"{model_folder}/model"])
        copy(["-a", "-e", RSYNC_SSH, f"{wrapper}/code/", f"{config.CLUSTER_HOST}:{model_folder}/code/"])
        remote(["touch", f"{model_folder}/model/checkpoint.pt"])
    remote(["mkdir", "-p", f"{code}/bench/job", f"{code}/bench/items", f"{config.CLUSTER_ROOT}/logs", f"{config.CLUSTER_ROOT}/jobs", f"{config.CLUSTER_ROOT}/results/{model_id}"])
    sources = [str(p) for p in code_files()]
    copy(["-a", "--relative", "-e", RSYNC_SSH] + [f"{config.CODE_ROOT}/./{Path(s).relative_to(config.CODE_ROOT)}" for s in sources] + [f"{config.CLUSTER_HOST}:{code}/"])
    config.jobs_dir().mkdir(parents=True, exist_ok=True)
    last_job: dict[str, str] = {}
    for task, (script, out, tag, count, chain) in scripts.items():
        remote([f"cat > {shlex.quote(out)}.model.json"], input=json.dumps(rec).encode())
        # The model is in the name: two models' scripts of one task and code version overwrote each other.
        sbatch_file = f"{config.CLUSTER_ROOT}/jobs/{task}{'_' + tag if tag.startswith('passes') else ''}_{code_hash()}_{script_tag(model_id)}.sbatch"
        remote([f"cat > {shlex.quote(sbatch_file)}"], input=script.encode())
        previous = None
        first = f"afterok:{last_job[AFTER[task]]}" if task in AFTER and AFTER[task] in last_job else dependency
        for part in range(1, count + 1):
            wait = [f"--dependency=afterany:{previous}"] if previous else [f"--dependency={first}"] if first else []
            reply = remote(["sbatch", "--parsable", *wait, sbatch_file], text=True, check=False, repeatable=False)
            if reply.returncode:
                raise SystemExit(f"sbatch refused {task}: {reply.stderr.strip()}")
            job_id = reply.stdout.strip().split(";")[0]
            (config.jobs_dir() / f"{job_id}.json").write_text(json.dumps({"job_id": job_id, "model_id": model_id, "task": task, "out": out, "tag": tag, "rows": rows, "part": part, "parts": count, "chain": chain if count > 1 else None, "code": code_hash(),
                                                                          "submitted_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "state": "submitted"}, indent=1))
            print(f"submitted {task} as job {job_id}" + (f", part {part} of {count}" if count > 1 else ""))
            previous = job_id
        last_job[task] = previous
    return 0


PROTOCOL_DIR = f"{config.CLUSTER_ROOT}/protocol/v1"


def protocol_script(code: str) -> str:
    """The job that writes SUBMISSION.md section 1's protocol files from the datasets (bench/job/extracted.write_protocol)."""
    roots = "\n".join(f'export {ROOT_VARIABLE[task]}="{path}"' for task, path in DATA.items())
    return f"""#!/usr/bin/env bash
#SBATCH --job-name=bench_protocol
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output={config.CLUSTER_ROOT}/logs/%x_%j.out
set -euo pipefail
{job_environment(code)}
{roots}
cd {code}
echo '{{"scene_px": 512}}' > {PROTOCOL_DIR}.record.json
python -u -m bench.job.run --record {PROTOCOL_DIR}.record.json --out {PROTOCOL_DIR} --task protocol
chmod -R g+rX {PROTOCOL_DIR}      # the project group; SSv2 video ids come from a research-licensed list
"""


def submit_protocol(go: bool) -> int:
    """bench protocol: make <cluster_root>/protocol/v1 (section 1's files). Without go, print the job only."""
    code = f"{config.CLUSTER_ROOT}/code/{code_hash()}"
    script = protocol_script(code)
    if not go:
        print(script)
        return 0
    needed_settings(list(DATA))
    if not can_reach():
        raise SystemExit("The cluster does not answer. Log in to it again, then try again.")
    remote(["mkdir", "-p", f"{code}/bench/job", f"{code}/bench/items", f"{config.CLUSTER_ROOT}/logs", f"{config.CLUSTER_ROOT}/jobs", f"{config.CLUSTER_ROOT}/protocol"])
    copy(["-a", "--relative", "-e", RSYNC_SSH] + [f"{config.CODE_ROOT}/./{p.relative_to(config.CODE_ROOT)}" for p in code_files()] + [f"{config.CLUSTER_HOST}:{code}/"])
    path = f"{config.CLUSTER_ROOT}/jobs/protocol_{code_hash()}.sbatch"
    remote([f"cat > {shlex.quote(path)}"], input=script.encode())
    reply = remote(["sbatch", "--parsable", path], text=True, check=False, repeatable=False)
    if reply.returncode:
        raise SystemExit(f"sbatch refused the protocol job: {reply.stderr.strip()}")
    print(f"submitted the protocol job as {reply.stdout.strip()}; the files appear in {PROTOCOL_DIR}")
    return 0


def collect() -> None:
    """Fetch the result files of finished jobs. Features never come back. Called by bench open."""
    root = config.jobs_dir()
    pending = [json.loads(p.read_text()) for p in sorted(root.glob("*.json"))] if root.is_dir() else []
    pending = sorted((job for job in pending if job.get("state") == "submitted"), key=lambda job: int(job["job_id"]))      # a chain's parts in order
    if not pending:
        return
    if not (paths.is_set(config.CLUSTER_HOST) and paths.is_set(config.CLUSTER_ROOT)):
        print(f"{len(pending)} job(s) could not be checked: cluster_host and cluster_root are not set in $BENCH_ROOT/paths.json (PATHS.md)")
        return
    if not can_reach():
        print(f"{len(pending)} job(s) on the cluster could not be checked: log in to the cluster again to collect them.")
        return
    for job in pending:
        reply = remote(["sacct", "-n", "-X", "-P", "-o", "State", "-j", job["job_id"]], text=True, check=False)
        state = reply.stdout.strip().split("\n")[0].split(" ")[0] if reply.stdout.strip() else "UNKNOWN"
        if state in ("PENDING", "RUNNING", "UNKNOWN", ""):
            print(f"job {job['job_id']} ({job['task']}): {state.lower() or 'unknown'}")
            continue
        if state == "TIMEOUT" and job.get("part", 1) < job.get("parts", 1):
            job["state"] = "continued"
            (root / f"{job['job_id']}.json").write_text(json.dumps(job, indent=1))
            print(f"job {job['job_id']} ({job['task']}) reached the time limit; the next job of its chain continues")
            continue
        if state == "OUT_OF_MEMORY" and moved_into_place(job):
            # A tracking job's pool replaces a worker the kernel kills and gives its videos to the others (tracking.parallel_videos), so
            # it can end whole with an oom_kill on its record, which Slurm reports as OUT_OF_MEMORY (job 8314853). The job
            # writes under its own name and moves the folder into place only at its end (bench/job/run.py), so a moved folder is whole.
            print(f"job {job['job_id']} ({job['task']}): an oom_kill is on record, but the job moved its results into place; collecting them")
            state = "COMPLETED"
        if state != "COMPLETED":
            job["state"] = state.lower()
            (root / f"{job['job_id']}.json").write_text(json.dumps(job, indent=1))
            print(f"job {job['job_id']} ({job['task']}) ended as {state}; see {config.CLUSTER_ROOT}/logs")
            continue
        jobs = [json.loads(p.read_text()) for p in sorted(root.glob("*.json"))]
        maker = collected_part(job, jobs)
        if maker:      # an earlier part of its chain finished the task; this part found the chain's mark and stopped at once
            job["state"] = "finished_by_chain"
            (root / f"{job['job_id']}.json").write_text(json.dumps(job, indent=1))
            print(f"job {job['job_id']} ({job['task']}): job {maker} of its chain finished the task and was collected; nothing more to collect")
            continue
        newer = superseded_by(job, jobs)
        if newer:      # a later full run of the same task is coming: these results would overwrite or undo it
            job["state"] = "superseded"
            (root / f"{job['job_id']}.json").write_text(json.dumps(job, indent=1))
            print(f"job {job['job_id']} ({job['task']}) is superseded by job {newer}, submitted after it: not collected")
            continue
        fetch_results(job)
        job["state"] = "collected"
        (root / f"{job['job_id']}.json").write_text(json.dumps(job, indent=1))
        print(f"collected job {job['job_id']} ({job['task']})")


def moved_into_place(job: dict) -> bool:
    """Whether the job reached its end: its results folder exists and its own stage folder (.<name>.<job id>, bench/job/run.py) is gone."""
    out = job["out"].rstrip("/")
    stage = f"{out.rsplit('/', 1)[0]}/.{out.rsplit('/', 1)[1]}.{job['job_id']}"
    return remote(["test", "-d", out, "-a", "!", "-e", stage], check=False).returncode == 0


ROWS_MARK = ".added_by_rows_run"


def merge_rows(stage: Path, final: Path) -> list[str]:
    """A run of chosen rows: its row folders join the task's results, replacing rows of the same name; files the task already has
    (shared clips and teacher pages, probe records) stay, and ones it lacks are added."""
    added = []
    for item in sorted(stage.iterdir()):
        target = final / item.name
        if item.is_dir() and (item / "result.json").exists():
            if target.exists():
                shutil.rmtree(target)
            (item / ROWS_MARK).write_text("")      # a full run collected later keeps it (fetch_results)
            shutil.move(str(item), str(target))
            added.append(item.name)
        elif not target.exists():
            shutil.move(str(item), str(target))
    shutil.rmtree(stage)
    return added


def same_chain(job: dict, other: dict) -> bool:
    """Parts of one chain share its token (bench run): a later part continues the earlier ones, it never replaces them."""
    return bool(job.get("chain")) and job.get("chain") == other.get("chain")


def collected_part(job: dict, jobs: list[dict]) -> str | None:
    """The part of this job's chain already collected: it finished the task, so the later parts only skipped."""
    for other in jobs:
        if same_chain(job, other) and other["job_id"] != job["job_id"] and other.get("state") == "collected":
            return other["job_id"]
    return None


def superseded_by(job: dict, jobs: list[dict]) -> str | None:
    """A full run of the same model and task submitted after this job, outside its chain (and not failed): its results replace this job's
    whatever the order in which the two end, so this job's are not collected (a protocol change reruns tasks while earlier jobs still run).
    A comparison at another number of passes goes aside (fetch_results), so no full run replaces it."""
    if str(job.get("tag", "")).startswith("passes"):
        return None
    for other in jobs:
        if (other["model_id"], other["task"]) == (job["model_id"], job["task"]) and other.get("tag") == "full" and other["job_id"] != job["job_id"] \
                and not same_chain(job, other) and other.get("submitted_at", "") > job.get("submitted_at", "") and other.get("state") in ("submitted", "collected", "continued"):
            return other["job_id"]
    return None


def stamp(folder: Path, job: dict) -> None:
    """Each fetched result says which job made it and with which version of this code (the job record's code hash), so a result can be
    traced to the code and protocol it was measured under."""
    for path in folder.glob("*/result.json"):
        result = json.loads(path.read_text())
        result.update(job_id=job["job_id"], code=job.get("code"), collected_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
        path.write_text(json.dumps(result, indent=1, ensure_ascii=False))


def fetch_results(job: dict) -> None:
    """A small run never replaces a full one: it goes aside, to the work folder. A run of chosen rows joins the full results."""
    final = config.results_dir() / job["model_id"] / job["task"]
    if str(job.get("tag", "")).startswith("passes"):      # bench run --passes: a comparison, kept aside, never in the tables
        final = config.work_dir() / f"{job['tag']}_{job['task']}_{job['model_id']}_{job['job_id']}"
        print(f"job {job['job_id']} ran {job['tag'].removeprefix('passes')} canvas updates a look: kept in {final}")
    elif job.get("tag") == "limit" and final.is_dir() and is_full(final):
        final = config.work_dir() / f"small_{job['task']}_{job['job_id']}"
        print(f"job {job['job_id']} is a small run and full results exist: kept in {final}")
    stage = final.with_name(f".{job['task']}.{job['job_id']}")
    stage.parent.mkdir(parents=True, exist_ok=True)
    if private(job["task"]):
        stage.mkdir(mode=0o700, exist_ok=True)
    copy(["-a", "-e", RSYNC_SSH, f"{config.CLUSTER_HOST}:{job['out']}/", f"{stage}/"])
    stamp(stage, job)
    if job.get("tag") == "rows" and final.is_dir():
        added = merge_rows(stage, final)
        print(f"job {job['job_id']}: rows {', '.join(added)} added to {final}")
        if private(job["task"]):
            os.chmod(final, 0o700)
        return
    if final.exists():
        # Rows added by a run of chosen rows survive a full run collected after them, unless the full run has them too: the order in
        # which jobs end does not matter, so a rows run need not wait for the full run.
        for kept in (p for p in final.iterdir() if (p / ROWS_MARK).exists() and not (stage / p.name).exists()):
            shutil.move(str(kept), str(stage / kept.name))
        shutil.rmtree(final)
    stage.replace(final)
    if private(job["task"]):
        os.chmod(final, 0o700)
