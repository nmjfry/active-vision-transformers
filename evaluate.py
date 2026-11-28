#!/usr/bin/env python3
"""The held-out numbers of a checkpoint (avit.validate): the loss after 1, 2, 4 and 8 glimpses on held-out SA-V
scenes, by the finest foveation level seen, and on 12 held-out SA-V clips with the canvas carried and fresh.

Takes a training checkpoint or an export, in the frame the run was trained in (its own
scenes, clips and targets); also the first model's checkpoints, with oracle tokens (DINOv3's own pooled features) or with its
encoder. A run of another backbone (avit/backbones.py) is scored against that backbone's own teacher: --weights is
then its weights folder (--dinov3 is the same option), and --backbone, when given, must be the run's.

    python evaluate.py --ckpt runs/avit512_s0/best.pt --stats runs/stats_crop512.pt --data $SAV --weights $DV3 --json out.json

Token sets (avit/tokensets.py; README, "Several fixations in one glimpse"), on the held-out scenes from the
65th on (--tile-scenes of them, 256 by default):
  --tiling   tokensets.TEST_CONFIGS: one fixation's pattern at zoom factor 0.5, 1 and 2, and each other case with 2 and 4
             fixations at 0.5, 1 and 2 (39 sets); 4 glimpses from the start canvas, each with its own fixations and layout; the
             loss after glimpses 1 and 4, the mean token count and the reads per pixel
  --levels   every band [lo, hi] for one glimpse from the start canvas, and the sequences of 4 glimpses of tokensets.LEVEL_SEQS, at
             zoom 1; the loss and the token count
Not for the oracle tokens, STT's learned positions or the ramp (their positions are tied to the pattern's boxes).

    python evaluate.py --ckpt $BEST --stats $STATS --data $SAV --dinov3 $DV3 --tiling --levels --no-clips --json out.json
"""
from __future__ import annotations

import argparse
import json

import torch

from avit import data as D
from avit import tokensets as TS
from avit import validate as V
from avit.backbones import check_same
from avit.canvas import FeatCanvas, cfg_from_args, check_args, enc_rope_of, fill_of, passes_of, ramp_of
from avit.encoder import Encoder, Glimpser, TokenSetGlimpser
from avit.fovea import Fovea, frame_of
from avit.teacher import Standardiser, Teacher


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", "--dinov3", dest="dinov3", required=True, help="the run's backbone's weights folder (DINOv3 "
                    "ViT-B/16's by default), for the targets")
    ap.add_argument("--backbone", default=None, help="the backbone the checkpoint must have (default: its own)")
    ap.add_argument("--stats", default="", help="the stats.pt of the run (an export carries its own)")
    ap.add_argument("--scenes", type=int, default=64)
    ap.add_argument("--no-clips", action="store_true")
    ap.add_argument("--tiling", action="store_true", help="the token sets (module docstring)")
    ap.add_argument("--levels", action="store_true", help="the level sets (module docstring)")
    ap.add_argument("--tile-scenes", type=int, default=256, help="--tiling and --levels: this many held-out scenes from the 65th on")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    args = ck.get("args") or {}
    check_args(args, a.ckpt)
    bb = check_same(a.backbone, args, a.ckpt)
    m = FeatCanvas(cfg_from_args(args, ck["model"])).to(dev).eval()   # the weights: a run without position-only terms
    m.load_state_dict(ck["model"])
    passes = passes_of(ck)
    oracle = "encoder" not in ck
    frame = frame_of(args)
    enc = None if oracle else Encoder(dev, ckpt=ck, fill=fill_of(args), head=not args.get("tok768"), **enc_rope_of(args)).eval()
    if enc is not None and args.get("enc_rope_size_ramp"):            # the ramp at the checkpoint's step
        enc.backbone.set_rope_ramp(ramp_of(args, ck.get("step")))
    glimpser = Glimpser(Fovea(dev, fill=fill_of(args), frame=frame), enc, model=m)
    sav = D.SAV(a.data)
    teacher = Teacher(a.dinov3, dev, frame, backbone=bb.name)
    std = Standardiser(ck["stats"] if "stats" in ck else a.stats, dev, backbone=bb.name)
    r = V.validate(m, glimpser, V.still_set(sav, teacher, std, a.scenes, frame), passes)
    if not a.no_clips:
        r["clips"] = V.validate_clips(m, glimpser, V.clip_set(sav, teacher, std, frame=frame), passes)
    if a.tiling or a.levels:                                          # token sets (module docstring)
        assert enc is not None and getattr(enc.backbone, "tok_ok", True), \
            "--tiling, --levels: not for the oracle tokens, STT's learned positions or the ramp"
        scenes = [D.load_scene(sav, i, frame=frame) for i in sav.val[64:64 + a.tile_scenes]]
        tg = TokenSetGlimpser(enc, model=m)
        target = lambda i0, sc: std(teacher(sc))
        if a.tiling:
            r["tiling"] = V.token_set_losses(m, tg, scenes, target, passes, TS.TEST_CONFIGS, n_looks=4)
        if a.levels:
            r["levels"] = V.level_set_losses(m, tg, scenes, target, passes, TS.LEVEL_BANDS, TS.LEVEL_SEQS)
    r["ckpt"], r["step"], r["oracle_tokens"] = a.ckpt, ck.get("step"), oracle
    V.log(ck.get("step"), r)
    if "tiling" in r:
        v = r["tiling"]
        print(f"[tiling] {len(scenes)} scenes, mean over {len(v)} sets: g1 {sum(x['g1'] for x in v.values()) / len(v):.4f} g4 "
              f"{sum(x['g4'] for x in v.values()) / len(v):.4f}; " + "  ".join(
              f"{k} g1 {x['g1']:.4f} g4 {x['g4']:.4f} ({x['tokens']:.0f})" for k, x in v.items()), flush=True)
    if "levels" in r:
        v = r["levels"]
        print(f"[levels] {len(scenes)} scenes, one glimpse of each band: " + "  ".join(
              f"{k[1:]} {x['g1']:.4f} ({x['tokens']:.0f})" for k, x in v.items() if k[0] == "b") + "; sequences, glimpses 1 to 4: "
              + "  ".join(f"{k[4:]} " + " ".join(f"{x[f'g{i}']:.4f}" for i in range(1, 5)) for k, x in v.items()
                          if k.startswith("seq_")), flush=True)
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
