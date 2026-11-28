"""Where things live. The same code runs on any one machine; everything it keeps is under one folder, BENCH_ROOT."""
from __future__ import annotations

import os
from pathlib import Path

from . import paths

CODE_ROOT = Path(__file__).resolve().parent.parent
_PATHS = paths.load()           # $BENCH_ROOT/paths.json (PATHS.md); paths.UNSET where not given
CLUSTER_HOST = _PATHS["cluster_host"]
CLUSTER_ROOT = _PATHS["cluster_root"]
CLUSTER = {key: _PATHS[key] for key in ("cluster_python", "cluster_dinov3", "cluster_davis_eval", "cluster_hf_home")}
CLUSTER_MULTINODE_LIBS = _PATHS["cluster_multinode_libs"]
LOCAL_GPU_PYTHON = _PATHS["local_gpu_python"]   # optional: this machine's GPU environment, for bench latency
NANO_HOST = _PATHS["nano_host"]                 # optional: the Jetson Nano, for bench latency --device nano
NANO_EXPORT_PYTHON = _PATHS["nano_export_python"]   # optional: the environment that exports models for it
DATA = {task: _PATHS[f"data_{name}"] for task, name in (("davis", "davis"), ("ytvos", "ytvos"), ("mose", "mose"), ("ade", "ade20k"),
                                                         ("imagenet", "imagenet"), ("nyu", "nyu"), ("ssv2", "ssv2"),
                                                         ("tapvid", "davis"), ("navi", "navi"), ("spair", "spair"))}
SUBMISSION_ROOT = _PATHS["submission_root"]
CLUSTER_GROUP = _PATHS["cluster_group"]
CLUSTER2_HOST = _PATHS["cluster2_host"]                  # optional second cluster, where SSv2 model-probe jobs may be run by hand
CLUSTER2_ROOT = _PATHS["cluster2_root"]
SITE_PORT = 8765
RERUN_VERSION = "0.42.0"


def bench_root() -> Path:
    """The folder that holds this machine's records, results, viewer files and paths.json."""
    env = os.environ.get("BENCH_ROOT")
    if not env:
        raise SystemExit("set BENCH_ROOT to the folder that holds this machine's records and results (PATHS.md)")
    return Path(env)


def has_cluster2() -> bool:
    return paths.is_set(CLUSTER2_HOST) and paths.is_set(CLUSTER2_ROOT)


def models_dir() -> Path:
    return bench_root() / "models"


def results_dir() -> Path:
    return bench_root() / "results"


def viewer_dir() -> Path:
    return bench_root() / "viewer"


def site_dir() -> Path:
    return bench_root() / "site"


def work_dir() -> Path:
    return bench_root() / "work"


def jobs_dir() -> Path:
    return bench_root() / "jobs"


def rerun_env() -> dict[str, str]:
    """Rerun keeps its settings inside BENCH_ROOT, with its analytics off, and never touches the user's home."""
    state = bench_root() / ".rerun"
    env = dict(os.environ)
    env.update(XDG_CONFIG_HOME=str(state / "config"), XDG_DATA_HOME=str(state / "data"), XDG_CACHE_HOME=str(state / "cache"),
               RERUN_TELEMETRY_ENABLED="false")
    return env
