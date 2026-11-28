#!/usr/bin/env python3
"""Make an inference file from a training checkpoint: the canvas model, the encoder (with its head, for the first model) and
the standardisation statistics, without the optimiser state (1.2 GB -> about 0.4 GB).

    python export.py --ckpt best.pt --stats stats.pt --out model.pt

A run of another backbone (avit/backbones.py) is exported the same way; its statistics must be that backbone's (the
file records it; the inference file keeps the record), and --backbone, when given, must be the run's.
"""
from __future__ import annotations

import argparse

import torch

from avit.backbones import check_same, check_stats, of_args
from avit.canvas import check_args, passes_of
from avit.inference import FORMAT


def inference_file(ck, st, where="the checkpoint", run_frame=None):
    """The inference file's contents from a training checkpoint ck and its run's statistics st (mean and std). run_frame:
    the name of another frame to run it in (inference.py, "Another frame"); st are then that frame's statistics."""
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
    if ck.get("cls_stats") is not None:                  # a run with a CLS output: its statistics (inference.py reads them)
        out["cls_stats"] = ck["cls_stats"]
    if run_frame:
        out["run_frame"] = run_frame
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stats", required=True, help="the stats.pt the run used")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", default=None, help="the backbone the checkpoint must have (default: its own)")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    check_same(a.backbone, ck.get("args"), a.ckpt)
    out = inference_file(ck, torch.load(a.stats, map_location="cpu"), a.ckpt)
    torch.save(out, a.out)
    print(f"{a.ckpt} (step {ck.get('step')}, {out['passes']} pass a glimpse) -> {a.out}")


if __name__ == "__main__":
    main()
