"""Shared set-up of the multi-fovea experiment: paths, the object list and fixations, the token sets, and scoring. Our
model and the token sets come from this repository's avit package; other code is imported read-only. What is not in the
repository (STT-B, the checkpoints, NYUv2, the saved predictions) is found through the settings of
experiments/shared/paths.py.

The protocol is com_glance's (../com_glance, README.md): the centre 480 px square of each NYUv2
labelled test image, resized (bicubic) to the scene side S; the objects of com_glance/objects_test.json; predictions resized
to 480 px (bilinear, logits) and scored there by mask IoU (logit > 0).

Fixations. Each object has 4 fixations in px of the 480 px square: the first is the centre of mass (COM) of its ground-truth
mask, as in com_glance; the other three are pixel centres drawn uniformly without replacement from the pixels of the mask,
with numpy's default_rng([SEED, object index]). n fixations are the first n of the four, so the sets are nested (n = 1, 2,
4). In a scene of side S a fixation is floor(p S / 480), clipped to the scene, as com_glance does for the COM.

Token sets. avit.tokensets.make_layout at zoom 1: single, separate, dropped, tile64, tile128 (layout, layouts_for). Both
models are given the same boxes. One process serves one scene side; setup(S) is called first.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
CG = ROOT.parent / "com_glance"                    # com_glance's code and object list (its weights and results: work("com_glance"))
sys.path.insert(0, str(ROOT.parent / "shared"))    # paths.py: the settings for what is not in the repository
import paths as P  # noqa: E402

SEED = 20261114
NFIX = (1, 2, 4)
CASES = ("separate", "dropped", "tile64", "tile128")
SCENES = {512: 32, 720: 45}                       # scene side in px -> the canvas's side in cells (the models' frames)
MODELS = {   # name -> (scene, checkpoint: (setting, path in it; "": the setting names the file), statistics: a setting, or
    #          None = inside the file). src720: the 720 px model; tile720, tilelv720: its fine-tunes on glimpses of several
    #          fixations (token sets; token sets with level sets)
    "ours512": (512, ("AVIT_MODELS", "every3_loop_512.pt"), None),
    "src720": (720, ("AVIT_RUN_720", ""), "AVIT_STATS_720"),
    "tile720": (720, ("AVIT_RUN_720_TILE", ""), "AVIT_STATS_720"),
    "tilelv720": (720, ("AVIT_RUN_720_TILELV", ""), "AVIT_STATS_720"),
}
EXAMPLES = [768, 5250, 3767, 4671, 1628]      # com_glance/figs/examples.json: picked by a rule that looks at no result


def model(name):
    """(scene, checkpoint, statistics or None) of a model of MODELS, as paths; stops if a setting it needs is not set."""
    scene, (setting, rel), stats = MODELS[name]
    return scene, P.get(setting) / rel, None if stats is None else P.get(stats)


def work(*parts):
    """A path in this experiment's folder under EXPERIMENTS_WORK (saved predictions, per-object results)."""
    return P.work("multi_fovea", *parts)


def setup(scene):
    """Put com_glance's code and the avit package on the path, for a scene side of SCENES. Call once, first."""
    assert scene in SCENES, scene
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    P.on_path(CG)
    P.avit()


def objects():
    objs = json.load(open(CG / "objects_test.json"))
    by_img = {}
    for i, o in enumerate(objs):
        by_img.setdefault(o["image"], []).append(i)
    return objs, by_img


def make_fixations(objs, by_img):
    """(N, 4, 2) float64 x, y in px of the 480 px square: the COM, then 3 pixel centres of the ground-truth mask."""
    import nyu
    out = np.zeros((len(objs), 4, 2))
    for k in sorted(by_img):
        inst = nyu.crop(nyu.inst(k))
        for i in by_img[k]:
            o = objs[i]
            ys, xs = np.nonzero(inst == o["id"])
            assert len(ys) == o["area"], (i, len(ys), o["area"])
            j = np.random.default_rng([SEED, i]).choice(len(ys), size=3, replace=False)
            out[i, 0] = o["com"]
            out[i, 1:, 0], out[i, 1:, 1] = xs[j] + 0.5, ys[j] + 0.5
    return out


def fixations():
    """The fixations of every object, made once and kept in results/fixations.csv (obj, k, x480, y480)."""
    path = ROOT / "results/fixations.csv"
    objs, by_img = objects()
    if not path.exists():
        fx = make_fixations(objs, by_img)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["obj", "k", "x480", "y480"])
            for i in range(len(objs)):
                for k in range(4):
                    w.writerow([i, k, repr(float(fx[i, k, 0])), repr(float(fx[i, k, 1]))])
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    assert a.shape == (4 * len(objs), 4)
    return a[:, 2:].reshape(len(objs), 4, 2)


def to_scene(fx480, S):
    """Fixations in px of the 480 px square -> integer px of the S px scene (com_glance's rule)."""
    return np.clip(np.floor(np.asarray(fx480) * S / 480.0), 0, S - 1).astype(np.int64)


def layout(case, fix, S, rng=None, stats=None):
    """One token set at zoom 1 (an avit.tokensets.Layout): fix (F, 2) int px of the S px scene, the first the glimpse's own.
    rng is only drawn from if the set passes the cap of 688 tokens (stats counts those; none does in this experiment)."""
    P.avit()
    from avit import tokensets
    return tokensets.make_layout(case, fix, 1.0, np.random.default_rng(0) if rng is None else rng, S, stats=stats)


def layouts_for(fix, S, stats=None):
    """The token sets of one object: fix (4, 2) int px of the S px scene -> {(case, n): Layout}; single is ("single", 1). The
    tilings are also made for n = 1 (one fixation's tiling, which differs from its pattern). separate and dropped with one
    fixation are the single pattern, so they start at n = 2."""
    rng = np.random.default_rng(0)                       # only drawn from if a set passes the cap of 688 tokens (counted)
    out = {("single", 1): layout("single", fix[:1], S, rng, stats)}
    for case in CASES:
        for n in NFIX:
            if n == 1 and case in ("separate", "dropped"):
                continue
            out[(case, n)] = layout(case, fix[:n], S, rng, stats)
    return out


def iou(pred, gt):
    inter, union = int((pred & gt).sum()), int((pred | gt).sum())
    return inter / max(union, 1)


def image_list(by_img, shard="0/1", limit=0, images="", objs_only=""):
    imgs = sorted(by_img)
    if objs_only:
        want = {int(x) for x in objs_only.split(",")}
        return [k for k in imgs if any(i in want for i in by_img[k])]
    if images:
        return [int(x) for x in images.split(",")]
    si, sn = (int(x) for x in shard.split("/"))
    imgs = imgs[si::sn]
    return imgs[:limit] if limit else imgs
