"""Where the experiments find what is not in this repository: the data, the models, the code they import, and the files
they make that are too large to keep here. Each is an environment variable, read here and nowhere else. A script that needs
a setting that is not set stops and names it. experiments/README.md lists the settings.

    import paths                                   # experiments/shared/ on sys.path (nyu.py and mf_common.py put it there)
    paths.get("NYUV2_DIR")                         # the folder the setting names
    paths.work("com_glance", "feats")              # a path under EXPERIMENTS_WORK
    paths.avit()                                   # the avit package on sys.path
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]        # the repository's root, which holds the avit package

SETTINGS = {
    "NYUV2_DIR": "the NYUv2 labelled set as com_glance/nyu.py reads it (rgb/, depth/, instance/, splits.json, "
                 "instances.json, classes.json)",
    "DINOV3_DIR": "the folder of DINOv3 ViT-B/16's weights, as avit.teacher.Teacher takes it",
    "AVIT_MODELS": "the folder of the two inference files of our model that the experiments used: every3_loop_512.pt and "
                   "every3_loop_720.pt",
    "AVIT_RUN_720": "the checkpoint (last.pt) of the 720 px model",
    "AVIT_RUN_720_TILE": "the checkpoint (last.pt) of the 720 px model's fine-tune on glimpses of several fixations",
    "AVIT_RUN_720_TILELV": "the checkpoint (last.pt) of the 720 px model's fine-tune on glimpses of several fixations and on "
                           "level sets",
    "AVIT_STATS_720": "the file stats_t720.pt, the feature statistics of the 720 px models",
    "STT_DIR": "the folder of Segment This Thing: its code in code/ and the released weights (stt-b-qbkbmb5qsb4q2.pth)",
    "CANVIT_DIR": "the folder of CanViT-B: its code in code/ (canvit_min.py) and the released weights in "
                  "canvit/model.safetensors",
    "SAM_CKPT": "the Segment Anything ViT-H checkpoint, sam_vit_h_4b8939.pth",
    "SAM2_DIR": "a checkout of SAM 2 (its code) with checkpoints/sam2.1_hiera_tiny.pt",
    "EXPERIMENTS_WORK": "the folder for the files the experiments make and this repository does not keep, laid out as "
                        "experiments/ (com_glance/, multi_fovea/, shared/)",
    "AVIT_CODE": "the folder that holds the avit package (optional; by default this repository)",
}


def get(name: str) -> Path:
    """The path a setting names. Stops, naming the setting, when it is not set or the path does not exist."""
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"set {name} to {SETTINGS[name]} (see experiments/README.md, Settings)")
    path = Path(value).expanduser()
    if not path.exists():
        raise SystemExit(f"{name} is {value}, which does not exist; it should be {SETTINGS[name]}")
    return path


def work(*parts: str) -> Path:
    """A path under EXPERIMENTS_WORK, for example work("com_glance", "feats")."""
    return get("EXPERIMENTS_WORK").joinpath(*parts)


def on_path(folder) -> str:
    """Put a code folder first on sys.path (once) and return it."""
    folder = str(folder)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return folder


def avit() -> str:
    """Put the avit package on sys.path: AVIT_CODE if it is set, else this repository's own."""
    return on_path(get("AVIT_CODE") if os.environ.get("AVIT_CODE") else REPO)
