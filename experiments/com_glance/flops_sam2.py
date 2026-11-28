"""GFLOPs of SAM 2.1 Hiera-tiny (the optional row), added to results/flops.json as "sam2.1_tiny": the image encoder in full
on the 480 px square (resized to 1024 px inside), then one point prompt. CPU, FlopCounterMode with the CPU attention fix
(methods.counted), as flops.py.

    python flops_sam2.py [threads, default 12] [--canvit2]      (needs SAM 2's code: SAM2_DIR)
--canvit2: instead, the extra CanViT-B row (canvit_full+128: two glimpses, one read-out).
"""
from __future__ import annotations

import json
import sys

import torch

import methods as M
import nyu


def main():
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
    objs = json.load(open(nyu.HERE / "objects_test.json"))
    sq = nyu.crop(nyu.rgb(objs[0]["image"]))
    p = nyu.HERE / "results/flops.json"
    out = json.load(open(p))
    with torch.no_grad():
        if "--canvit2" in sys.argv:                  # the extra CanViT row: full view, then 128 px at a COM, one read-out
            cv = M.CanViTB()
            s512 = nyu.scene(objs[0]["image"], 512)
            com = torch.tensor([objs[0]["com"]]) * 512 / 480.0
            _, c = M.counted(lambda: cv.seq(s512, [(torch.tensor([[256.0, 256.0]]), 512), (com, 128)]))
            out["canvit_full+128"] = {"total": c["Global"], "glimpses": 2}
            print("canvit_full+128", out["canvit_full+128"])
        else:
            out["sam2.1_tiny"] = M.SAM2().gflops(sq, objs[0]["com"])
            print("sam2.1_tiny", out["sam2.1_tiny"])
    json.dump(out, open(p, "w"), indent=1)


if __name__ == "__main__":
    main()
