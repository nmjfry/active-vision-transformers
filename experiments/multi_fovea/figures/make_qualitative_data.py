"""Data of the qualitative figure (figures/code/multi_fovea_qualitative_pick_ref_chop_c1/ in this repository): for each example
object, the 480 px square, the ground-truth mask, the fixations, the boxes of the token sets and the predicted masks saved
by mf_run.py --save-preds (preds/obj<i>_s<S>.npz), with their IoUs from the raw results. The predictions and the raw
results are read from $EXPERIMENTS_WORK/multi_fovea/ (preds/, and results/raw/s<S>.jsonl unless --raw says), the images
from NYUV2_DIR (experiments/shared/paths.py).

    python -B figures/make_qualitative_data.py [--scene 512] [--raw RAW]          (from experiments/multi_fovea/)
    ->  figures/data/qualitative_s<S>.npz

The objects are com_glance/figs/examples.json's five (com_glance/figs/pick_examples.py): objects covering 2% to 25% of the
square, in a random order (numpy seed 0), the first 4 with the COM inside the mask and the first 1 with it outside, each from
a different image and class. The rule looks at no result, and none was replaced here.

--objs I,J,... --tag T (for a figure with hand-picked examples) writes the same data for other objects to
data/qualitative_s<S>_T.npz; their masks must have been saved first by mf_run.py --only-objs ... --save-preds ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                     # mf_common.py
sys.dont_write_bytecode = True
import mf_common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--scene", type=int, default=512)
ap.add_argument("--raw", default="")
ap.add_argument("--objs", default="", help="object indices in place of the five examples (comma-separated); needs --tag")
ap.add_argument("--tag", default="", help="written to data/qualitative_s<S>_<tag>.npz")
a = ap.parse_args()
OBJS = [int(i) for i in a.objs.split(",")] if a.objs else C.EXAMPLES
assert bool(a.objs) == bool(a.tag), "--objs and --tag go together, so the five examples' file is never overwritten"
S = a.scene
sys.path.insert(0, str(C.CG))
import nyu  # noqa: E402

objs, _ = C.objects()
fx = C.fixations()
raw = a.raw or str(C.work("results", "raw", f"s{S}.jsonl"))
res = {}
for f in raw.split(","):
    for line in open(f):
        r = json.loads(line)
        if r["obj"] in OBJS:
            res[(r["obj"], r["method"], r["n"])] = r
out = {"objects": np.array(OBJS), "scene": S}
meta = []
for i in OBJS:
    o = objs[i]
    p = np.load(C.work("preds", f"obj{i:05d}_s{S}.npz"))
    out[f"img|{i}"] = nyu.crop(nyu.rgb(o["image"]))
    out[f"gt|{i}"] = nyu.crop(nyu.inst(o["image"])) == o["id"]
    out[f"fix480|{i}"] = fx[i]
    for k in p.files:
        if k.startswith("mask|"):
            out[f"{k}|{i}"] = np.unpackbits(p[k])[:480 * 480].reshape(480, 480).astype(bool)
        elif k.startswith("boxes|"):
            out[f"{k}|{i}"] = p[k]
    meta.append({"obj": i, "image": o["image"], "name": o["name"], "area_frac": o["area_frac"], "com_inside": o["com_inside"],
                 "iou": {f"{m}|{n}": r["iou"] for (j, m, n), r in res.items() if j == i},
                 "tokens": {f"{m}|{n}": r["tokens"] for (j, m, n), r in res.items() if j == i}})
out["meta"] = json.dumps(meta)
(HERE / "data").mkdir(exist_ok=True)
np.savez_compressed(HERE / (f"data/qualitative_s{S}" + (f"_{a.tag}" if a.tag else "") + ".npz"), **out)
for m in meta:
    print(m["obj"], m["image"], m["name"], round(m["area_frac"], 3), m["com_inside"])
