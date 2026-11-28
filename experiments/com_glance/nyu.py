"""NYUv2 labelled set helpers for the single-glimpse object benchmark (com_glance).

The scene is a 480 x 480 square of a 480 x 640 image: columns x0 .. x0 + 479 (the centre square is x0 = 80), optionally
mirrored. It is resized to the model's side with PIL's bicubic filter, as avit.data.square does when it enlarges.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))    # paths.py: the settings for what is not in the repository
import paths  # noqa: E402

SQ = 480                     # the square's side in px of the original image
CX0 = 80                     # the centre square's first column
# the 720 px model (the checkpoint AVIT_RUN_720, with its statistics AVIT_STATS_720) and the 512 px model (an inference file
# in AVIT_MODELS, its statistics inside)


def root():
    """The NYUv2 labelled set (NYUV2_DIR)."""
    return paths.get("NYUV2_DIR")


def ckpt720():
    return paths.get("AVIT_RUN_720")


def stats720():
    return paths.get("AVIT_STATS_720")


def ckpt512():
    return paths.get("AVIT_MODELS") / "every3_loop_512.pt"


def key(k):
    return f"{int(k):04d}"


@lru_cache(maxsize=1)
def splits():
    return json.load(open(root() / "splits.json"))


@lru_cache(maxsize=1)
def instances():
    return json.load(open(root() / "instances.json"))


@lru_cache(maxsize=1)
def class_names():
    return json.load(open(root() / "classes.json"))["names"]


def rgb(k):
    return np.asarray(Image.open(root() / f"rgb/{key(k)}.png").convert("RGB"))


def depth(k):
    return np.load(root() / f"depth/{key(k)}.npy").astype(np.float32)


def inst(k):
    return np.asarray(Image.open(root() / f"instance/{key(k)}.png")).astype(np.int32)


def crop(a, x0=CX0, flip=False):
    """The 480 x 480 square of a (480, 640, ...) array at column x0, mirrored if flip."""
    s = a[:, x0:x0 + SQ]
    return np.ascontiguousarray(s[:, ::-1] if flip else s)


def scene(k, side, x0=CX0, flip=False, img=None):
    """(3, side, side) uint8 tensor: the square, resized to side px (bicubic)."""
    sq = crop(rgb(k) if img is None else img, x0, flip)
    im = Image.fromarray(sq)
    if side != SQ:
        im = im.resize((side, side), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).contiguous()
