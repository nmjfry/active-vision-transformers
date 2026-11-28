#!/usr/bin/env python3
"""Export a training checkpoint to a single inference file.

The file contains the canvas model, the encoder and the standardisation statistics, but not the optimiser state (1.2 GB ->
about 0.4 GB). avit.load reads it without a stats argument.

    python export.py --ckpt best.pt --stats stats.pt --out model.pt

A run with any backbone (avit/backbones.py) is exported in the same way. The statistics must be for that backbone. The
statistics file records the backbone, and the inference file keeps it. If you pass --backbone, it must match the run.
"""
from __future__ import annotations

import argparse

import torch

from avit.backbones import check_same, check_stats, of_args
from avit.canvas import check_args, passes_of
from avit.inference import FORMAT


def inference_file(ck, st, where="the checkpoint", run_frame=None):
    """Return the contents of an inference file, from a training checkpoint ck and the statistics st of its run (mean and
    std). where: the name of the checkpoint in error messages. run_frame: the name of another frame to run the model in
    (avit/inference.py). st must then be the statistics of that frame."""
    args = ck.get("args") or {}
    check_args(args, where)
    check_stats(st, of_args(args), "the statistics given for " + where)
    plain = bool(args.get("tok768"))                     # an encoder without a head
    assert "encoder" in ck and (plain or "enc_head" in ck), f"{where} is not a checkpoint with an encoder"
    out = {"model": ck["model"], "encoder": ck["encoder"], "args": args,
           "stats": {"mean": st["mean"], "std": st["std"], **({"backbone": st["backbone"]} if "backbone" in st else {})}, "passes": passes_of(ck), "step": ck.get("step"),
           "run": args.get("name"), "format": FORMAT}
    if not plain:
        out["enc_head"] = ck["enc_head"]
    if ck.get("cls_stats") is not None:                  # CLS statistics of a run with a CLS output, which inference.py reads
        out["cls_stats"] = ck["cls_stats"]
    if run_frame:
        out["run_frame"] = run_frame
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True, help="training checkpoint (last.pt or best.pt)")
    ap.add_argument("--stats", required=True, help="statistics file that the run used")
    ap.add_argument("--out", required=True, help="inference file to write")
    ap.add_argument("--backbone", default=None, help="backbone that the checkpoint must have (default: its own)")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    check_same(a.backbone, ck.get("args"), a.ckpt)
    out = inference_file(ck, torch.load(a.stats, map_location="cpu"), a.ckpt)
    torch.save(out, a.out)
    print(f"{a.ckpt} (step {ck.get('step')}, {out['passes']} pass a glimpse) -> {a.out}")


if __name__ == "__main__":
    main()
