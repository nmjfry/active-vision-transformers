"""The objects of the qualitative figure, by a fixed rule that does not look at any result: objects of objects_test.json
covering 2% to 25% of the square (large enough to see at figure size), in a random order (numpy seed 0), taking the first 4
with the COM inside the mask and the first 1 with it outside, each from a different image and class.

    python figs/pick_examples.py  ->  figs/examples.json
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
objs = json.load(open(HERE.parent / "objects_test.json"))
cand = [i for i, o in enumerate(objs) if 0.02 <= o["area_frac"] <= 0.25]
order = np.random.default_rng(0).permutation(cand)
pick, imgs, cls = {"in": [], "out": []}, set(), set()
for i in order:
    o = objs[int(i)]
    kind = "in" if o["com_inside"] else "out"
    if len(pick[kind]) >= (4 if kind == "in" else 1) or o["image"] in imgs or o["name"] in cls:
        continue
    pick[kind].append(int(i))
    imgs.add(o["image"])
    cls.add(o["name"])
    if len(pick["in"]) == 4 and len(pick["out"]) == 1:
        break
sel = pick["in"] + pick["out"]
json.dump({"objects": sel, "images": [objs[i]["image"] for i in sel], "rule": __doc__.strip().splitlines()[0]},
          open(HERE / "examples.json", "w"), indent=1)
for i in sel:
    print(i, objs[i]["image"], objs[i]["name"], round(objs[i]["area_frac"], 3), objs[i]["com_inside"])
