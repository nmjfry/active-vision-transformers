"""The fixed list of test objects for the single-glimpse benchmark (objects_test.json), and the counts per rule.

Scene: the centre 480 x 480 square (columns 80 to 559) of each of the 654 NYUv2 test images. An object is an instance (class,
instance pair; the README.md of the NYUv2 folder, NYUV2_DIR). Rules, in order:
  1. class not wall, floor or ceiling (classes 21, 11, 4): they are surfaces of the room rather than objects;
  2. at least 80% of the instance's area in the whole image lies in the square (cut by at most 20% at the square's edge);
  3. its area in the square is 0.5% to 40% of the square (1,152 to 92,160 px);
  4. at least half of it in the square lies in the rows of the Eigen crop (45 to 470), where the depth is scored, so that
     one set of objects serves every metric (this drops objects at the very top or bottom, such as ceiling lights).
The COM is the mean of the mask's pixel centres in the square, (x, y) in px of the 480 px square (x right, y down; a pixel
(r, c) has centre (c + 0.5, r + 0.5)). com_inside: the pixel holding the COM is in the mask.

    python select_objects.py  ->  objects_test.json, objects_counts.json  (and the same for train with --split train)
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import nyu

EXCLUDE = {4: "ceiling", 11: "floor", 21: "wall"}
MIN_IN, AMIN, AMAX, MIN_EIGEN = 0.8, 0.005, 0.40, 0.5
EIGEN_R0, EIGEN_R1 = 45, 471          # rows of the Eigen crop (0-based, end exclusive); its columns 41..600 hold the square


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    ids = nyu.splits()[a.split]
    names = nyu.class_names()
    A = nyu.SQ * nyu.SQ
    objs, cnt = [], {"images": len(ids), "instances": 0, "after_class": 0, "after_cut": 0, "after_area": 0, "after_eigen": 0}
    yy, xx = np.mgrid[0:nyu.SQ, 0:nyu.SQ]
    for k in ids:
        ins = nyu.inst(k)
        sq = nyu.crop(ins)
        for o in nyu.instances()[nyu.key(k)]:
            cnt["instances"] += 1
            if o["class"] in EXCLUDE:
                continue
            cnt["after_class"] += 1
            m = sq == o["id"]
            a_sq = int(m.sum())
            if a_sq < MIN_IN * o["area"]:
                continue
            cnt["after_cut"] += 1
            if not (AMIN * A <= a_sq <= AMAX * A):
                continue
            cnt["after_area"] += 1
            if m[EIGEN_R0:EIGEN_R1].sum() < MIN_EIGEN * a_sq:
                continue
            cnt["after_eigen"] += 1
            cx, cy = float(xx[m].mean() + 0.5), float(yy[m].mean() + 0.5)
            inside = bool(m[int(cy), int(cx)])
            r0, c0, r1, c1 = int(yy[m].min()), int(xx[m].min()), int(yy[m].max()) + 1, int(xx[m].max()) + 1
            objs.append({"image": int(k), "id": int(o["id"]), "class": int(o["class"]), "name": names[o["class"] - 1],
                         "area": a_sq, "area_frac": a_sq / A, "in_square": a_sq / o["area"], "com": [cx, cy],
                         "com_inside": inside, "bbox": [c0, r0, c1, r1],
                         "eigen_share": float(m[EIGEN_R0:EIGEN_R1].sum() / a_sq)})
    cnt["objects"] = len(objs)
    cnt["images_with_objects"] = len({o["image"] for o in objs})
    cnt["com_outside_mask"] = sum(not o["com_inside"] for o in objs)
    af = np.array([o["area_frac"] for o in objs])
    cnt["size_bins"] = {"small 0.5-2%": int((af < 0.02).sum()), "medium 2-8%": int(((af >= 0.02) & (af < 0.08)).sum()),
                        "large 8-40%": int((af >= 0.08).sum())}
    cls = {}
    for o in objs:
        cls[o["name"]] = cls.get(o["name"], 0) + 1
    cnt["top_classes"] = dict(sorted(cls.items(), key=lambda t: -t[1])[:25])
    cnt["classes"] = len(cls)
    cnt["rules"] = {"exclude_classes": EXCLUDE, "min_share_in_square": MIN_IN, "area_frac": [AMIN, AMAX], "min_share_in_eigen_rows": MIN_EIGEN,
                    "square": "centre 480 x 480, columns 80..559"}
    suf = "" if a.split == "test" else f"_{a.split}"
    json.dump(objs, open(nyu.HERE / f"objects_{a.split}.json", "w"), indent=0)
    json.dump(cnt, open(nyu.HERE / f"objects_counts{suf}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in cnt.items() if k != "top_classes"}, indent=1))
    print(cnt["top_classes"])


if __name__ == "__main__":
    main()
