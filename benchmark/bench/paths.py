"""This machine's settings: the cluster's host and folders, the jobs' environment, the datasets. None is written in the code: each is
read from $BENCH_ROOT/paths.json, and one not given keeps the placeholder UNSET. PATHS.md lists them all."""
from __future__ import annotations

import json
import os
from pathlib import Path

UNSET = "__SET_ME__"
OPTIONAL = ("data_navi", "data_spair", "cluster2_host", "cluster2_root", "cluster_multinode_libs", "submission_root", "cluster_group", "local_gpu_python", "nano_host", "nano_export_python")
KEYS = {
    "cluster_host": "SSH host of the Slurm cluster that runs the jobs, as `ssh <host>` reaches it from this machine",
    "cluster_root": "Folder on that cluster where the benchmark keeps its code copies, results, logs, shared heads and protocol files",
    "cluster_python": "bin folder of the Python environment the jobs run in (python and torchrun)",
    "cluster_dinov3": "Checkout of facebookresearch/dinov3 on the cluster",
    "cluster_davis_eval": "Checkout of davisvideochallenge/davis2017-evaluation on the cluster",
    "cluster_hf_home": "Hugging Face cache on the cluster holding the models the jobs load (they run offline)",
    "data_davis": "DAVIS 2017 (trainval, 480p) on the cluster",
    "data_ytvos": "YouTube-VOS 2019 on the cluster (with train/JPEGImages and train/Annotations)",
    "data_mose": "MOSE on the cluster (with train/JPEGImages and train/Annotations)",
    "data_ade20k": "ADEChallengeData2016 on the cluster",
    "data_imagenet": "ImageNet-1k validation images on the cluster, one folder per class",
    "data_nyu": "NYUv2 (the BTS split) on the cluster",
    "data_ssv2": "Something-Something V2 on the cluster (videos/ and labels/)",
    "data_navi": "Optional, for the tasks navi and navi_square: NAVI's correspondence pairs as tools/prepare_navi.py writes them (images/, xyz/, images_square/, xyz_square/, pairs.json)",
    "data_spair": "Optional, for the tasks spair and spair_square: SPair-71k (JPEGImages, ImageAnnotation, PairAnnotation)",
    "cluster_multinode_libs": "Optional, for jobs on several nodes (bench run --nodes): the library folders, joined by ':', that NCCL needs to talk between nodes (on the cluster: libfabric and the AWS OFI NCCL plugin)",
    "submission_root": "Optional: folder on the cluster where submitters put model folders (SUBMISSION.md section 2); shown by bench add --help",
    "cluster_group": "Optional: the project group on the cluster that must read submitted folders",
    "cluster2_host": "Optional: SSH host of a second cluster where SSv2 model-probe jobs are run by hand",
    "cluster2_root": "Optional: the benchmark folder on that second cluster",
    "local_gpu_python": "Optional: bin folder of a Python environment on this machine with its CUDA GPU, torch and canvit_pytorch (and what the models' code imports), for bench latency",
    "nano_host": "Optional: SSH host of the Jetson Nano (JetPack 4.6, TensorRT 8.2, clocks locked with jetson_clocks) that bench latency --device nano times on",
    "nano_export_python": "Optional: bin folder of a Python environment on this machine with torch, canvit_pytorch, what the models' code imports, onnx, onnxslim and onnxruntime, for bench latency --device nano's export",
}


def load() -> dict[str, str]:
    """Every key, from $BENCH_ROOT/paths.json where given, else UNSET. Unknown keys are refused, so a misspelt one cannot pass silently."""
    root = os.environ.get("BENCH_ROOT")
    path = Path(root) / "paths.json" if root else None
    given = json.loads(path.read_text()) if path and path.exists() else {}
    unknown = sorted(set(given) - set(KEYS))
    if unknown:
        raise SystemExit(f"{path}: unknown keys {unknown}; the keys are listed in PATHS.md")
    return {key: str(given.get(key) or UNSET) for key in KEYS}


def is_set(value: str) -> bool:
    return value != UNSET and UNSET not in value


def need(**values: str) -> None:
    """Stops with the names of the settings a step needs and does not have."""
    missing = [name for name, value in values.items() if not is_set(value)]
    if missing:
        raise SystemExit(f"not set: {', '.join(missing)}. Give them in $BENCH_ROOT/paths.json (PATHS.md)")
