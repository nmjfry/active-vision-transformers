"""GFLOPs of every method of the benchmark (CPU, FlopCounterMode, a multiply-add is 2 FLOPs, the CPU attention kernel counted
as the counter counts the GPU kernels; methods.counted).

Our glimpse's cost depends on where it lands, because tokens outside the scene are dropped: it is a function of the number
of valid tokens n. So n is computed for every object's COM glimpse (the model's own Fovea.valid), the cost is counted once
for each distinct n (at the first object with that n) and checked to be the same at a second object with the same n for a
few values, and the mean over the objects is reported (with its range). CanViT, STT, SAM and DINOv3 cost the same at every
position (checked for CanViT and STT at two places). The decoders are counted separately, once per grid.

"ours512" is every3_loop_512 at 1 pass a glimpse; "ours512_p3" the file's default of
3 passes (superseded, appendix only). The 720 px rows are appendix only.

    python flops.py [--threads 12] [--only ours512,canvit,...]  ->  results/flops.json (entries updated in place)
    (SAM needs the segment_anything package)
--only: a comma-separated subset of ours512, ours512_p3, ours720 (with its zooms), canvit, stt, dino, sam, heads; the other
entries of an existing results/flops.json are kept.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

import nyu
import methods as M
import paths  # experiments/shared/paths.py, put on sys.path by nyu
from heads import MaskHead, MetricDepthHead

paths.avit()
from avit.fovea import FRAMES, zoom_side      # noqa: E402
from avit.teacher import Teacher               # noqa: E402

PARTS = ("ours512", "ours512_p3", "ours720", "canvit", "stt", "dino", "sam", "heads")


def count_ours(ours, variants, com, k0):
    """{name: summary} for our model ours (methods.Ours) at each (name, zoom) of variants, over the COM glimpses com. zoom: the
    paper's zoom factor (2: the scene enlarged 2 times)."""
    out = {}
    S = ours.S
    sc = nyu.scene(k0, S)
    fov = ours.m.glimpser.fov
    fix = torch.from_numpy(np.clip(np.floor(com * S / 480.0), 0, S - 1).astype(np.int64))
    for name, z in variants:
        side = None if z == 1 else zoom_side(S, z)
        n = fov.valid(fix, side).sum(1).numpy()
        cache, checks = {}, []
        for v in np.unique(n):
            idx = np.nonzero(n == v)[0]
            cache[int(v)] = ours.gflops(sc, fix[idx[0]].tolist(), z)
            if len(idx) > 1 and len(checks) < 4:
                g2 = ours.gflops(sc, fix[idx[-1]].tolist(), z)
                checks.append({"n": int(v), "a": cache[int(v)]["total"], "b": g2["total"]})
        per = np.array([cache[int(v)]["total"] for v in n])
        enc = np.array([cache[int(v)]["encoder"] for v in n])
        ps = np.array([cache[int(v)]["pass"] for v in n])
        out[name] = {"mean": float(per.mean()), "min": float(per.min()), "max": float(per.max()),
                     "encoder_mean": float(enc.mean()), "pass_mean": float(ps.mean()),
                     "readout": cache[int(n[0])]["readout"], "passes": cache[int(n[0])]["passes"],
                     "valid_tokens_mean": float(n.mean()), "valid_tokens_min": int(n.min()), "valid_tokens_max": int(n.max()),
                     "same_n_checks": checks, "scene_px": S, "zoom": z}
        print(name, json.dumps(out[name]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--only", default=",".join(PARTS))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    want = set(a.only.split(","))
    assert want <= set(PARTS), want - set(PARTS)
    path = nyu.HERE / "results/flops.json"
    out = json.load(open(path)) if path.exists() else {}
    out["note"] = "GFLOPs; multiply-add = 2 FLOPs; CPU attention counted as the GPU kernels"
    objs = json.load(open(nyu.HERE / "objects_test.json"))
    com = np.array([o["com"] for o in objs])
    k0 = objs[0]["image"]
    with torch.no_grad():
        if "ours512" in want:
            out.update(count_ours(M.Ours("512", passes=1), [("ours512", 1.0)], com, k0))
        if "ours512_p3" in want:
            out.update(count_ours(M.Ours("512", passes=3), [("ours512_p3", 1.0)], com, k0))
        if "ours720" in want:
            # the numbers in the names are the factor the scene is reduced by, the inverse of the zoom given here
            out.update(count_ours(M.Ours("720"), [("ours720", 1.0), ("ours720_z0.5", 2.0), ("ours720_z2", 0.5)], com, k0))
        if "canvit" in want:
            cv = M.CanViTB()
            s512 = nyu.scene(k0, 512)
            for side in (512, 128, 256):
                out[f"canvit{side}" if side != 512 else "canvit_full"] = cv.gflops(s512, side)
            (_, _), c1 = M.counted(lambda: cv(s512, [(40.0, 470.0)], 128))
            out["canvit_check_other_place"] = c1["Global"]
            print("canvit", out["canvit_full"], out["canvit128"], c1["Global"], flush=True)
        if "stt" in want:
            stt = M.STT()
            for S in (512, 720, 1280):
                hwc = nyu.scene(k0, S).permute(1, 2, 0).contiguous()
                g1 = stt.gflops(hwc, (S // 2, S // 2))
                g2 = stt.gflops(hwc, (10, S - 10))
                out[f"stt{S}"] = {"total": g1, "check_corner": g2}
                print("stt", S, g1, g2, flush=True)
        if "dino" in want:
            for S, fr in ((720, "720"), (512, "crop512")):
                T = Teacher(paths.get("DINOV3_DIR"), "cpu", frame=FRAMES[fr])
                _, c = M.counted(lambda: T(nyu.scene(k0, S)[None]))
                out[f"dino{S}"] = c["Global"]
                print("dino", S, c["Global"], flush=True)
        if "sam" in want:
            sam = M.SAM()                                    # needs the segment_anything package
            sq = nyu.crop(nyu.rgb(k0))
            out["sam_vit_h"] = sam.gflops(sq, objs[0]["com"])
            print("sam", out["sam_vit_h"], flush=True)
            del sam
        if "heads" in want:
            mh, dh = MaskHead().eval(), MetricDepthHead().eval()
            for G in (32, 45):
                f = torch.randn(1, G, G, 768)
                _, c = M.counted(lambda: mh(f, torch.tensor([[0.5, 0.5]])))
                _, d = M.counted(lambda: dh(f))
                out[f"mask_head_G{G}"], out[f"depth_head_G{G}"] = c["Global"], d["Global"]
            print("heads", {k: v for k, v in out.items() if "head" in k}, flush=True)
    json.dump(out, open(path, "w"), indent=1)
    print("saved results/flops.json")


if __name__ == "__main__":
    main()
