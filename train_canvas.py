#!/usr/bin/env python3
r"""Train an aViT model. The encoder (the student) and the canvas model (the memory) are trained together, in one stage.

    python train_canvas.py --name avit512_s0 --data $SAV --weights $DV3 --stats runs/stats_dinov3_vitb16_crop512.pt
    python train_canvas.py --frame 720 --name avit720_s0 --data $SAV --weights $DV3 --stats runs/stats_dinov3_vitb16_720.pt
    python train_canvas.py --name avit512_tile_s0 --data $SAV --weights $DV3 --stats runs/stats_dinov3_vitb16_crop512.pt \
        --finetune-from runs/avit512_s0/last.pt --tile --tile-levels 0.4,0.2,0.2,0.1,0.1 --batch 16 --steps 15000

$SAV is the prepared data folder, which contains index_train.json (prepare_sav.py). $DV3 is the folder with the DINOv3
ViT-B/16 weights (config.json and model.safetensors). If the statistics file does not exist, it is fitted on 2,048 training
scenes at the start of the first run. The first command trains the default model, the second a model in the 720 px frame.
The third fine-tunes a finished run on token sets (avit/tokensets.py).

The defaults train the model described in the paper (README). Run `python train_canvas.py --help` to see every option with
its default, in groups. Boolean options also have a --no- form, such as --no-zoom-in-out. --null turns the null slot of the
write back on.

What is trained. The encoder starts from the backbone weights (DINOv3 ViT-B/16 by default). It has no head, so its tokens
are the backbone features after the final norm. All its layers and the final norm are trained at --lr-enc. The canvas model
starts from random weights and is trained at --lr. The gates of its token block are trained at 10 x --lr-pre, without weight
decay. The teacher is the same backbone, frozen, on the whole scene. Half the steps are clips and half are still scenes, so
one model works for both.

A training step, on a batch of B scenes or clips:
    still scenes   The targets are the standardised teacher features of each scene. The step starts with 0 to --warm-max
                   glimpses at random places without gradients, so that the trained glimpses often start from a used canvas.
                   Then come --glimpses trained glimpses. The first is at a random place. Each later one stays at the same
                   place with probability --p-stay, and otherwise moves to a random place. Repeats, returns and scene cuts
                   (--p-rep, --p-return, --p-cut) are off by default.
    clips          The step starts with 0 to --vid-warm frames without gradients. Then come --vid-frames trained frames,
                   each with one glimpse at a random place. Each frame is scored against the teacher on that frame. The
                   frames are --vid-steps apart at 6 fps (0 repeats one frame), drawn with probabilities --vid-p.
    zoom           With --zoom-in-out, each glimpse of a still scene and each clip frame is at zoom 1 with probability 1/3.
                   Otherwise the zoom is log-uniform in [1/2, 2] (fovea.zoom_in_out_sides). Validation always uses zoom 1.
    passes         With --loops N, each glimpse runs 1 + r passes, with r drawn per glimpse from 0 to N. All passes have
                   gradients. The loss of a glimpse is the mean over the canvases after its passes. With --loops-last it is
                   the loss of the canvas after the last pass only.
    damage         With --damage P, the canvas of each scene is damaged with probability P in each step, before one trained
                   glimpse or clip frame drawn for the step. This is the perturbation from Solv3R. See damage() for its
                   three kinds.
    loss           After every trained glimpse, the mean squared error between the read-out of every cell and the
                   standardised teacher feature at the same place. --dmap-w times the loss of the map from teacher features
                   into cells is added (canvas.FeatCanvas.dmap_loss, which does not change the predictions).
The random draws of a step are made in a fixed order, so two runs with the same seed and options make the same draws.

Extensions. You can fine-tune a finished run on glimpses with several fixations and other token sets (--finetune-from with
--tile), add a CLS read-out (--cls-out, canvas.ClsReadout), or use another backbone as the encoder and the teacher
(--backbone, avit/backbones.py). See `--help` for their options.

Validation runs every --val-every steps (avit/validate.py), and last.pt is saved then. best.pt is the checkpoint with the
lowest loss after 8 glimpses. To resume a run from <out>/last.pt, run the same command again. A finished run writes
<out>/DONE.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from avit import data as D
from avit import tokensets as TS
from avit import validate as V
from avit.backbones import DEFAULT as DEFAULT_BACKBONE
from avit.backbones import REGISTRY as BACKBONES
from avit.backbones import check_same as check_backbone
from avit.canvas import FeatCanvas, cfg_from_args, check_args, enc_rope_of
from avit.encoder import Encoder, Glimpser, TokenSetGlimpser
from avit.fovea import FRAMES, STRIDES, Fovea, frame_of, on_device, zoom_in_out_sides
from avit.teacher import Standardiser, Teacher
from fit_stats import fit as fit_stats

DAMAGE_KINDS = ("noise", "reset", "shift")             # kinds 0, 1 and 2 in damage()

# Defaults for the model described in the paper. Options on the command line override them.
DEFAULTS = dict(frame="crop512", no_null=True, damage=0.15, p_rep=0.0, p_return=0.0, p_cut=0.0, loops=2, head_ln=True,
                batch=32, steps=100000, fit_stats_if_missing=2048, rope_scale=8.0, rope_loc=0.0, rope_loc_fixed=False,
                tb_rope="2d", tb_pos_glimpse=True, enc_rope_size=False, enc_rope_size_pairs="add", loops_last=False)


def plan(a, g, B):
    """Draw the places and events of one still-scene step from the CPU generator g. Repeats, returns and cuts are drawn even
    when their probabilities are 0, so that the other draws do not depend on those options."""
    W = int(torch.randint(0, a.warm_max + 1, (1,), generator=g)) if a.warm_max else 0
    G = a.glimpses
    fix = torch.randint(0, a.scene, (B, W + G, 2), generator=g)
    stay = torch.rand(B, G, generator=g) < a.p_stay
    for k in range(1, G):
        fix[:, W + k] = torch.where(stay[:, k, None], fix[:, W + k - 1], fix[:, W + k])
    ret = torch.rand(B, generator=g) < a.p_return
    if G >= 3:
        k_ret = torch.randint(2, G, (B,), generator=g)
        for b in torch.nonzero(ret).flatten().tolist():
            fix[b, W + int(k_ret[b])] = fix[b, W]
    reps = [int(torch.randint(1, a.rep_max + 1, (1,), generator=g)) if (a.rep_max and float(torch.rand(1, generator=g)) < a.p_rep) else 0
            for _ in range(G)]
    cut = int(torch.randint(2, G, (1,), generator=g)) if (G >= 3 and float(torch.rand(1, generator=g)) < a.p_cut) else -1
    return {"W": W, "fix": fix, "reps": reps, "cut": cut}


# Options that a fine-tune (--finetune-from) must share with the run it starts from, when both record them. Most are
# options of older checkpoints, which check_args requires to be off. load_finetune also compares the canvas model
# configuration, the encoder position options, the frame and the backbone.
FT_KEYS = ("width", "rw", "rope_scale", "rope_mixed", "rope_loc", "rope_loc_fixed", "level", "cself", "tok768", "no_null",
           "token_loop", "block_qknorm", "block_gates", "enc_reads", "write_skip", "cmix", "cmix_r", "box", "box_soft", "acc",
           "ctx", "inp_ln", "no_prov", "enc_glob", "c0_grid", "motion", "core", "size_term", "size_in_encoder", "cls",
           "global_rescale", "core_cs", "no_rescale", "rescale_after", "cs_rope_scale", "rho_c", "rho_pass", "cs_rope_mixed",
           "rope_size", "rope_values", "cdim", "no_tok_lin", "head_ln", "enc_dv3", "tok_head", "oracle_tokens",
           "drop_levels", "unf", "enc_rope_size", "enc_rope_size_pmin", "enc_rope_size_pmax", "enc_rope_size_learn",
           "enc_rope_size_pairs", "enc_rope_size_ramp", "enc_pos_learned", "cls_glance", "head_id",
           "rw_rope_size", "rw_rope_dv3", "tb_rope", "enc_lora", "enc_pos_scene", "enc_pos_corner", "tb_pos_glimpse",
           "write_plain", "write_plain_mlp")


def load_finetune(m, enc, path, a, frame, backbone):
    """Load the canvas model and the trained encoder of a finished run (--finetune-from). Its frame, backbone, canvas model,
    encoder options and FT_KEYS must match this run. Return its step and CLS statistics (None when the read-out is new)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ca = ck.get("args") or {}
    check_args(ca, f"--finetune-from {path}")
    if frame_of(ca) != frame:
        raise SystemExit(f"--finetune-from {path}: trained in the {frame_of(ca).name} frame, this run is in the {frame.name} frame")
    check_backbone(backbone, ca, f"--finetune-from {path}")
    here = vars(a)
    diff = [(k, ca.get(k), here[k]) for k in FT_KEYS if k in ca and k in here and ca.get(k) != here[k]]
    src = cfg_from_args(ca, ck["model"])
    add_cls = bool(a.cls_only and not src.cls_out)       # --cls-only on a run without a read-out, so the read-out is new
    add_wg = bool(a.write_gate and not src.write_gate)   # --write-gate added on top of an ungated checkpoint
    if add_cls:
        src = dataclasses.replace(src, cls_out=a.cls_out, cls_acc=a.cls_acc)
    if add_wg:
        src = dataclasses.replace(src, write_gate=True)
    if src != cfg_from_args(here):
        diff.append(("canvas model", src, cfg_from_args(here)))
    if enc_rope_of(ca) != enc_rope_of(here):
        diff.append(("encoder positions", enc_rope_of(ca), enc_rope_of(here)))
    if diff:
        raise SystemExit(f"--finetune-from {path}: options differ from this run's (name, there, here): {diff}")
    assert "encoder" in ck and "ema" not in ck, f"--finetune-from {path}: a run with its trained encoder and no moving average"
    if add_cls or add_wg:
        missing, extra = m.load_state_dict(ck["model"], strict=False)
        allowed = (tuple(["clsr."]) if add_cls else ()) + (tuple(["wg_"]) if add_wg else ())
        assert not extra and missing and all(k.startswith(allowed) for k in missing), (missing, extra)
    else:
        m.load_state_dict(ck["model"])
    enc.backbone.load_state_dict(ck["encoder"])
    if a.cls_only:
        print(f"--cls-only: the canvas model and the encoder of {path} (step {ck.get('step')}), held as they are; only the CLS "
              f"read-out trains", flush=True)
    else:
        print(f"fine-tuning {path} (step {ck.get('step')}): the canvas model and the trained encoder; learning rates x "
              f"{a.ft_lr_scale}", flush=True)
    return int(ck.get("step") or 0), (ck.get("cls_stats") if not add_cls else None)


def mse(pred, tgt):
    return (pred.float() - tgt).pow(2).mean()


BOX_SIDES = (128, 192, 256, 320)                       # --cls-boxes: box sides in px that a step draws from


@torch.no_grad()
def fit_cls_stats(sav, teacher, frame, workers, n=512):
    """Fit the mean and standard deviation per channel of the teacher's CLS token on n training scenes of the frame
    (--cls-out). They are saved in the checkpoints as cls_stats."""
    cc, seen = [], 0
    for scenes in D.loader(D.Scenes(sav, sav.train, 778, frame), 16, min(workers, 4), 2):
        cc.append(teacher(scenes.cuda(non_blocking=True), with_cls=True)[1].double())
        seen += scenes.shape[0]
        if seen >= n:
            break
    cc = torch.cat(cc)
    print(f"cls stats from {seen} training scenes: mean |mean| {float(cc.mean(0).abs().mean()):.4f}, mean std {float(cc.std(0).mean()):.4f}", flush=True)
    return {"mean": cc.mean(0).float(), "std": cc.std(0).clamp(min=1e-6).float(), "n": seen}


def draw_damage(a, g, B, n):
    """Draw which canvases are damaged, before which of the n trained glimpses or frames, and how (--damage). The draws come
    from the CPU generator g in a fixed order."""
    if not a.damage:
        return None
    sh = torch.randint(-3, 4, (B, 2), generator=g)
    sh[(sh == 0).all(-1)] = torch.tensor([1, 0])         # a shift moves the cells by at least one
    kinds = a.damage_kind_ids                            # the kinds to draw from (--damage-kinds)
    return {"at": int(torch.randint(0, n, (1,), generator=g)), "on": torch.rand(B, generator=g) < a.damage,
            "kind": torch.tensor(kinds)[torch.randint(0, len(kinds), (B,), generator=g)], "sig": 0.5 * torch.rand(B, generator=g),
            "share": 0.5 * torch.rand(B, generator=g), "shift": sh}


def shift_cells(x, dx, dy, fill, G):
    """Move the cells x (B, G*G, D) so that the cell at (r, c) shows what (r + dy, c + dx) showed. Cells with no source
    take their values from fill (B, G*G, D)."""
    B, _, D = x.shape
    a = x.view(B, G, G, D)
    out = fill.view(B, G, G, D).clone()
    rs, re_ = max(0, -dy), G - max(0, dy)
    cs, ce = max(0, -dx), G - max(0, dx)
    out[:, rs:re_, cs:ce] = a[:, rs + dy:re_ + dy, cs + dx:ce + dx]
    return out.view(B, G * G, D)


def damage(m, C, d):
    """Apply the perturbation from Solv3R to the canvas of the scenes that draw_damage chose. The canvas is rescaled
    afterwards.

    kind 0   Add noise of sig times the RMS of the canvas to every row, with sig from 0 to 0.5.
    kind 1   Reset a share of the cells, from 0 to 0.5, to the start canvas.
    kind 2   Shift the cells by (dx, dy) cells, each from -3 to 3 and not both 0. The start canvas fills the cells where
             nothing comes in. This is like a canvas after the camera has moved."""
    dev = C.device
    B, R = C.shape[0], m.npre
    if not bool(d["on"].any()):                          # decided on the CPU copy, so nothing is read from the device
        return C
    put = lambda v: on_device(v, dev)  # noqa: E731     (uses pinned memory, as a copy from pageable memory waits for the device)
    on, kind = put(d["on"]), put(d["kind"])
    S = m.start(B).to(C.dtype)
    rms = C.float().pow(2).mean((1, 2), keepdim=True).sqrt()
    noisy = C + (put(d["sig"])[:, None, None] * rms).to(C.dtype) * torch.randn_like(C)
    rmask = torch.rand(B, C.shape[1], device=dev) < put(d["share"])[:, None]
    rmask[:, :R] = False
    reset = torch.where(rmask[..., None], S, C)
    shifted = torch.cat([C[:, :R], torch.stack([shift_cells(C[b:b + 1, R:], int(d["shift"][b, 0]), int(d["shift"][b, 1]),
                                                            S[b:b + 1, R:], m.c.grid)[0] for b in range(B)])], 1)
    new = torch.where((kind == 0)[:, None, None], noisy, torch.where((kind == 1)[:, None, None], reset, shifted))
    return torch.where(on[:, None, None], m.rescale(new), C)


class HelpWithDefaults(argparse.HelpFormatter):
    """Add the default of each option to its description in --help."""

    def _get_help_string(self, action):
        h = action.help or ""
        if (action.option_strings and not action.required and action.default not in (None, "", argparse.SUPPRESS)
                and "%(default)" not in h):
            h += " (default: %(default)s)"
        return h


def parse():
    """Parse and check the command line. Return the arguments as they are saved with the run, the backbone entry and the
    frame."""
    BO = argparse.BooleanOptionalAction
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=HelpWithDefaults,
                                 epilog="See the module docstring for what a training step does, and README.md "
                                        "for the usual commands.")
    g = ap.add_argument_group("the run")
    g.add_argument("--name", required=True, help="name of the run (saved to <out-root>/<name>)")
    g.add_argument("--out-root", default="runs", help="folder where runs are saved")
    g.add_argument("--data", required=True, help="prepared data folder, which contains index_train.json (prepare_sav.py)")
    g.add_argument("--weights", "--dinov3", dest="dinov3", required=True, help="folder with the pretrained weights (config.json "
                    "and model.safetensors for the default, DINOv3 ViT-B/16)")
    g.add_argument("--backbone", default=None, choices=list(BACKBONES), metavar="NAME", help="pretrained ViT used as the encoder "
                   "and the teacher (avit/backbones.py). Default dinov3_vitb16. One of: " + ", ".join(BACKBONES))
    g.add_argument("--stats", required=True, help="statistics file for this backbone and frame (fit_stats.py)")
    g.add_argument("--fit-stats-if-missing", type=int, help="if the --stats file does not exist, "
                    "fit it on this many training scenes (0: never)")
    g.add_argument("--frame", choices=["720", "crop512"], help="scene and canvas size (avit/fovea.py): the 720 px square of a "
                    "video frame with a 45 x 45 canvas, or a 512 px crop of it with a 32 x 32 canvas")
    g.add_argument("--seed", type=int, default=0, help="random seed")
    g.add_argument("--steps", type=int, help="number of training steps")
    g.add_argument("--batch", type=int, help="batch size, in scenes or clips")
    g.add_argument("--workers", type=int, default=8, help="number of data-loading processes")
    g.add_argument("--val-every", type=int, default=500, help="steps between validations and checkpoints")
    g.add_argument("--val-scenes", type=int, default=64, help="number of held-out scenes for validation")
    g.add_argument("--log-every", type=int, default=50, help="steps between log lines")
    g = ap.add_argument_group("training sequences")
    g.add_argument("--video-mix", type=float, default=0.5, help="share of steps that train on a clip")
    g.add_argument("--glimpses", type=int, default=8, help="trained glimpses per still scene")
    g.add_argument("--warm-max", type=int, default=8, help="at most this many glimpses without gradients first")
    g.add_argument("--p-stay", type=float, default=0.3, help="probability that a glimpse stays at the previous fixation")
    g.add_argument("--vid-frames", type=int, default=6, help="trained frames per clip, with one glimpse each")
    g.add_argument("--vid-warm", type=int, default=4, help="at most this many clip frames without gradients first")
    g.add_argument("--vid-glimpses", default="1,1", help="min,max glimpses per clip frame (default: 1,1)")
    g.add_argument("--vid-steps", default="0,1,2", help="frame steps of the clips at 6 fps (0 repeats a still frame)")
    g.add_argument("--vid-p", default="0.2,0.4,0.4", help="probabilities of the frame steps in --vid-steps")
    g.add_argument("--zoom-in-out", action=BO, default=None, help="random zoom in training: each glimpse is at zoom 1 with "
                    "probability 1/3, and otherwise at 2^u with u uniform in [-1, 1] "
                    "(fovea.zoom_in_out_sides). On by default, off with --tile")
    g.add_argument("--loops", type=int, help="run each glimpse for 1 + r passes, with r drawn from 0 to N")
    g.add_argument("--loops-last", action=BO, help="with --loops, score only the canvas after the last pass "
                    "of a glimpse (every pass still has gradients)")
    g.add_argument("--damage", type=float, help="probability, per scene and step, of damaging the canvas before one "
                    "trained glimpse (the perturbation from Solv3R)")
    g.add_argument("--damage-kinds", default="noise,reset,shift", help="with --damage, the kinds to draw from, comma-separated")
    g.add_argument("--p-return", type=float, help="probability that one later glimpse "
                    "on a still scene returns to the first fixation")
    g.add_argument("--p-rep", type=float, help="probability that a glimpse is first "
                    "repeated without gradients, 1 to --rep-max times")
    g.add_argument("--rep-max", type=int, default=7, help="maximum number of repeats (--p-rep)")
    g.add_argument("--p-cut", type=float, help="probability that the scene changes "
                    "part way through the glimpses on a still scene")
    g = ap.add_argument_group("optimiser")
    g.add_argument("--lr", type=float, default=5e-4, help="learning rate of the canvas model")
    g.add_argument("--lr-enc", type=float, default=2e-5, help="learning rate of the encoder")
    g.add_argument("--lr-pre", type=float, default=1e-4, help="the token block gates train at 10 x this, without weight decay")
    g.add_argument("--unf", type=int, default=None, help="train only the last N encoder "
                    "layers and the final norm (default: all layers)")
    g.add_argument("--wd", type=float, default=0.05, help="weight decay")
    g.add_argument("--warmup", type=int, default=500, help="warm-up steps for the learning rates")
    g.add_argument("--clip", type=float, default=1.0, help="clip gradients to this norm")
    g.add_argument("--dmap-w", type=float, default=1.0, help="weight of the loss on the map from teacher features into cells")
    g = ap.add_argument_group("positions")
    g.add_argument("--rope-scale", type=float, help="factor on the RoPE positions of the read and the write, which are (row, "
                    "col) in [-1, 1] over the scene (CanViT uses 1)")
    g.add_argument("--rope-loc", type=float, help="if above 0, add position-only query and key terms to the read and the write, "
                    "starting at this value (0: none, as in CanViT)")
    g.add_argument("--rope-loc-fixed", action=BO, help="with --rope-loc above 0, keep those terms fixed at --rope-loc")
    g.add_argument("--tb-rope", choices=["none", "2d", "every3"], help="RoPE in the token block: none, 2d (on the place of each "
                    "token) or every3 (2d with every third pair rotated by the box size)")
    g.add_argument("--tb-pos-glimpse", action=BO, help="with --tb-rope, measure the token block positions from the fixation in "
                    "the frame of the glimpse, so they are the same at every zoom. "
                    "Off: use the places of the tokens in the scene")
    g.add_argument("--rw-rope-size", action=BO, default=False, help="rotate every third RoPE "
                    "pair of the read and the write by the box size")
    g.add_argument("--enc-pos", choices=["fixation", "scene", "corner"], default="fixation", help="encoder RoPE positions: "
                    "measured from the fixation, or the places of the tokens in the scene from its centre (scene) or its top "
                    "left corner (corner). Not with --enc-rope-size")
    g.add_argument("--enc-rope-size", action=BO, help="give the encoder the size of "
                    "each box as a RoPE rotation (avit/encoder.py)")
    g.add_argument("--enc-rope-size-pairs", choices=["add", "every3", "slow"], help="which RoPE pairs carry the size rotation")
    g.add_argument("--enc-rope-size-pmin", type=float, default=2.0, help="with "
                    "--enc-rope-size, the shortest period of the size rotation")
    g.add_argument("--enc-rope-size-pmax", type=float, default=32.0, help="with --enc-rope-size, the longest period")
    g.add_argument("--size-term", action="store_true", help="add the box side of each token "
                    "to its features as a learned term (canvas.py)")
    g.add_argument("--size-in-encoder", action="store_true", help="with --size-term, add the size term before the first "
                    "backbone layer. This gives the box size to a backbone without RoPE")
    g = ap.add_argument_group("the canvas and its update")
    g.add_argument("--cdim", type=int, default=None, help="width of the canvas cells: the backbone feature width D "
                    "(the default), or 1024 with a linear read-out")
    g.add_argument("--head-ln", action=BO, help="use only a LayerNorm as the read-out, so the D values of "
                    "each cell are its prediction (needs --cdim D)")
    g.add_argument("--rescale", dest="rescale_mode", choices=["cell", "scene", "none"], default="cell", help="after each write: "
                    "rescale every cell and register to RMS 1 (cell), rescale by one "
                    "factor per scene (scene), or do not rescale (none)")
    g.add_argument("--no-null", dest="no_null", action="store_true", help="no null slot in the write")
    g.add_argument("--null", dest="no_null", action="store_false", help="use a null slot in the write (a learned key with a "
                    "zero value, so a cell can take nothing from a glimpse)")
    g.add_argument("--canvas-read", action=BO, default=True, help="let the tokens read the canvas before the token block. Off: "
                    "the token block, or the write, takes the encoder tokens as they are")
    g.add_argument("--block-depth", type=int, default=2, help="number of transformer layers in the token block (0: no token "
                    "block, so the write takes the output of the read, or the encoder tokens with --no-canvas-read)")
    g.add_argument("--block-qknorm", action=BO, default=True, help="apply a LayerNorm to the "
                    "queries and keys of each head in the token block")
    g.add_argument("--block-gates", action=BO, default=True, help="learned "
                    "per-channel gates in the token block (off: fixed at 1)")
    g.add_argument("--write-plain", action=BO, default=False, help="ablation: use a standard pre-LN cross-attention layer as "
                    "the write (query, key, value and output maps, a residual and an MLP), followed by the usual "
                    "rescaling. It has no null slot (canvas.Cfg.write_plain)")
    g.add_argument("--write-plain-mlp", action=BO, default=True, help="with --write-plain, keep the MLP after the attention "
                    "(off: only the attention, its residual and the rescaling)")
    g.add_argument("--write-gate", action=BO, default=False, help="content-aware per-cell forget and write gate in FeatCanvas.write")
    g = ap.add_argument_group("several fixations in one glimpse, and fine-tunes")
    g.add_argument("--finetune-from", default="", help="last.pt of a finished run to start from. The canvas model and the "
                    "encoder are loaded from it, with a new optimiser and schedule. Also give the other "
                    "options of that run, which are checked against it")
    g.add_argument("--ft-lr-scale", type=float, default=0.3, help="with "
                    "--finetune-from, the factor on --lr, --lr-pre and --lr-enc")
    g.add_argument("--tile", action="store_true", help="draw a token set for every training glimpse, warm-up glimpses included "
                    "(avit/tokensets.py). A token set is made from the patterns of one or several fixations, a tiling of the "
                    "scene, or random splits and merges of boxes. It has 1 to 4 fixations and a "
                    "zoom from 0.25 to 2. Validation adds token sets")
    g.add_argument("--tile-probs", default="", help="with --tile, the probabilities of the cases, comma-separated in the "
                    "order of tokensets.CASES (default tokensets.PROBS)")
    g.add_argument("--tile-zoom1", type=float, default=0.5, help="with --tile, the probability of zoom 1 per glimpse")
    g.add_argument("--tile-cap", type=int, default=688, help="with --tile, the maximum number of tokens per glimpse")
    g.add_argument("--tile-levels", default="", help="with --tile, let each fixation use a part of its pattern (a level set) in "
                    "the cases single, separate and dropped. Give five comma-separated probabilities: the whole pattern, outer "
                    "rings dropped, fine levels replaced, both, and rings without replacement (tokensets.LEVEL_KINDS). For "
                    "example 0.4,0.2,0.2,0.1,0.1. Validation adds level sets")
    g.add_argument("--tile-plain", type=float, default=0.15, help="with --tile-levels, the share of ordinary glimpses "
                    "(the whole pattern of one fixation at zoom 1)")
    g = ap.add_argument_group("a CLS output")
    g.add_argument("--cls-out", choices=["none", "glimpse", "canvas", "both"], default="none", help="add a CLS read-out next to "
                    "the model (canvas.ClsReadout). It predicts the teacher's CLS of the scene after every glimpse, from the "
                    "encoder's CLS of the glimpse, from the canvas pooled by a learned query, or from both. Its inputs are "
                    "detached and it has its own optimiser, so the model trains exactly as without it")
    g.add_argument("--cls-acc", action=BO, default=False, help="with --cls-out, the read-out keeps its own memory of the "
                    "evidence from the glimpses, next to the canvas, and reads the CLS from it (a "
                    "weighted running mean with a learned forgetting)")
    g.add_argument("--cls-grad", action=BO, default=False, help="with --cls-out, also train the model with the CLS loss, times "
                    "--cls-w (the read-out inputs are not detached)")
    g.add_argument("--cls-w", type=float, default=1.0, help="with --cls-grad, the weight of the CLS loss in the model loss")
    g.add_argument("--cls-boxes", action=BO, default=False, help="with --cls-out canvas or both, also predict the CLS of a box "
                    "of the scene from the cells of the box, for several objects in one canvas. Each step trains this on one "
                    "random square per scene, against the teacher's CLS of its crop")
    g.add_argument("--cls-only", action="store_true", help="with --cls-out and --finetune-from, train only the CLS read-out on "
                    "a finished run. Its canvas model and encoder do not change. best.pt then has the lowest CLS loss")
    ap.set_defaults(**DEFAULTS)
    a = ap.parse_args()

    bb = BACKBONES[a.backbone or DEFAULT_BACKBONE]
    a.backbone = bb.name                                 # saved with the run arguments (older checkpoints have none)
    if a.unf is None:
        a.unf = bb.depth
    DW = bb.width                                        # feature width of the backbone
    if a.cdim is None:
        a.cdim = DW
    a.tb_rope = "" if a.tb_rope == "none" else a.tb_rope   # as checkpoints record it
    if not a.tb_rope:
        a.tb_pos_glimpse = False                         # a token block without RoPE has no positions to place
    if a.zoom_in_out is None:
        a.zoom_in_out = not a.tile
    a.no_rescale, a.global_rescale = a.rescale_mode == "none", a.rescale_mode == "scene"   # the names used in checkpoints
    a.enc_pos_scene, a.enc_pos_corner = a.enc_pos in ("scene", "corner"), a.enc_pos == "corner"
    names = [k for k in a.damage_kinds.split(",") if k]
    assert names and all(k in DAMAGE_KINDS for k in names) and len(set(names)) == len(names), \
        f"--damage-kinds: one or more of {', '.join(DAMAGE_KINDS)}, comma-separated"
    a.damage_kind_ids = sorted(DAMAGE_KINDS.index(k) for k in names)
    assert a.block_depth >= 0, "--block-depth: 0 or more"
    a.cls_out = "" if a.cls_out == "none" else a.cls_out   # off is saved as an empty string, like the other options
    assert not a.cls_out or bb.family == "dinov3", f"--cls-out: DINOv3 backbones only (the teacher's and the glimpse's CLS), not {bb.name}"
    assert a.cls_out or not (a.cls_boxes or a.cls_grad or a.cls_only or a.cls_acc), "--cls-boxes, --cls-grad, --cls-only, --cls-acc: with --cls-out"
    assert not a.cls_boxes or a.cls_out in ("canvas", "both"), "--cls-boxes: with --cls-out canvas or both (a box is pooled from the canvas)"
    assert not a.cls_only or (a.finetune_from and not a.cls_grad), "--cls-only: with --finetune-from, not with --cls-grad"
    assert not (a.enc_pos_scene and a.enc_rope_size), "--enc-pos scene or corner: not with --enc-rope-size"
    assert not a.size_in_encoder or a.size_term, "--size-in-encoder: with --size-term"
    assert not a.rope_loc_fixed or a.rope_loc > 0, "--rope-loc-fixed: with --rope-loc above 0"
    assert not a.loops_last or a.loops, "--loops-last: with --loops"
    assert a.cdim in (1024, DW), f"--cdim: {DW} (the backbone's width) or 1024"
    assert not a.head_ln or a.cdim == DW, f"--head-ln: with --cdim {DW}"
    assert not a.enc_rope_size or (bb.rope and (bb.family == "dinov3" or a.enc_rope_size_pairs == "every3")), \
        f"--enc-rope-size: {bb.name} has {'the size rotation every3 only' if bb.rope else 'no RoPE: use --size-term --size-in-encoder'}"
    if a.tile:                                           # token sets in training (tokensets.py)
        assert not a.zoom_in_out, "--tile: not with --zoom-in-out (the token sets draw their own zoom)"
    assert not a.tile_levels or a.tile, "--tile-levels: with --tile"
    if a.finetune_from:                                  # a fine-tune uses smaller learning rates
        assert Path(a.finetune_from).exists(), f"--finetune-from {a.finetune_from}: no such file"
        if not a.cls_only:                               # --cls-only: only the read-out is trained. It is new, so it uses --lr
            a.lr, a.lr_pre, a.lr_enc = a.lr * a.ft_lr_scale, a.lr_pre * a.ft_lr_scale, a.lr_enc * a.ft_lr_scale
    # Fields saved in the checkpoints, so that canvas.check_args, cfg_from_args and avit.load can read this run.
    a.stage, a.core, a.width, a.no_ac_cache = "scratch", True, DW, True
    a.zoom = "inout2" if a.zoom_in_out else ""
    a.fill, a.drop_levels = False, ""
    frame = FRAMES[a.frame]
    a.scene, a.canvas_grid, a.teach_px, a.crop = frame.scene, frame.grid, frame.teach_px, frame.crop
    a.enc_dv3, a.tok768, a.encoder_kind = True, True, "dv3"
    a.strides, a.data_kind = STRIDES, "sav"
    return a, bb, frame


def main():
    a, bb, frame = parse()
    DW = bb.width
    dev = "cuda"
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    # Turn off the autocast weight cache for the whole run. PyTorch turns it on by default. The bf16 weight copies made
    # in the warm-up glimpses of a step, which run without gradients, would then be reused by its trained glimpses. Those
    # copies carry no gradient, so such a step would train none of the linear layers. The "nograd" pair in the log counts
    # the parameters without a gradient in a step. Both numbers are 0.
    torch.set_autocast_cache_enabled(False)
    sav = D.SAV(a.data)
    teacher = Teacher(a.dinov3, dev, frame, backbone=bb.name)
    if a.fit_stats_if_missing and not Path(a.stats).exists():      # the first job of a run
        fit_stats(sav, teacher, a.fit_stats_if_missing, a.workers, a.stats, frame)
    std = Standardiser(a.stats, dev, backbone=bb.name)
    assert std.mean.shape[0] == frame.grid ** 2, f"{a.stats}: statistics for {std.mean.shape[0]} cells, the canvas has {frame.grid ** 2}"
    fov = Fovea(dev, frame=frame)
    enc = Encoder(dev, unf=a.unf, folder=a.dinov3, head=False,   # backbone weights, no head. It is made before the canvas
                  **enc_rope_of(vars(a)))                       # model, because this order fixes the random weights for a seed
    glimpser = Glimpser(fov, enc)
    glimpser.cls = a.cls_out in ("glimpse", "both")      # --cls-out: the encoder also returns the CLS of the glimpse (g["cls"])
    m = FeatCanvas(cfg_from_args(vars(a))).to(dev)      # avit.load reads this configuration back from the saved arguments
    glimpser.model = m                                   # the size term before the backbone comes from the model
    is_gate = lambda n: n.endswith(".gate")              # gates of the token block: 10 x --lr-pre, no weight decay
    is_cls = lambda n: n.startswith("clsr.")             # --cls-out: the CLS read-out has its own optimiser (opt_c, below)
    is_wg = lambda n: n.startswith("wg_")                # --write-gate: content-aware write gate (full unscaled lr if newly added)
    wg_lr = (a.lr / a.ft_lr_scale) if (a.finetune_from and a.write_gate and not a.cls_only) else a.lr
    groups = [{"params": [q for n, q in m.named_parameters() if not is_gate(n) and not is_cls(n) and not is_wg(n)], "base": a.lr, "name": "new"},
              {"params": [q for n, q in m.named_parameters() if is_wg(n)], "base": wg_lr, "name": "wgate", "weight_decay": 0.0},
              {"params": [q for n, q in m.named_parameters() if is_gate(n)], "base": 10 * a.lr_pre, "name": "gates", "weight_decay": 0.0},
              {"params": enc.trainable(), "base": a.lr_enc, "name": "enc"}]
    groups = [gr for gr in groups if gr["params"]]       # --no-block-gates: no gates to train
    for gr in groups:
        gr["lr"] = gr["base"]
    opt = torch.optim.AdamW(groups, weight_decay=a.wd, betas=(0.9, 0.95))
    opt_c = torch.optim.AdamW([{"params": list(m.clsr.parameters()), "base": a.lr, "lr": a.lr}], weight_decay=a.wd,
                              betas=(0.9, 0.95)) if a.cls_out else None
    cosine = lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * cosine(s)
    out = Path(a.out_root) / a.name
    out.mkdir(parents=True, exist_ok=True)
    step, best = 0, float("inf")
    cls_st = None
    if a.finetune_from and not (out / "last.pt").exists():   # weights of the source run (a resumed fine-tune loads its own)
        a.finetune_src_step, cls_st = load_finetune(m, enc, a.finetune_from, a, frame, bb.name)
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        assert frame_of(ck.get("args")) == frame, f"{out}/last.pt was trained in another frame"
        check_backbone(bb.name, ck.get("args"), f"{out}/last.pt")
        m.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step, best = ck["step"], ck["best"]
        enc.backbone.load_state_dict(ck["encoder"])
        if opt_c is not None:
            opt_c.load_state_dict(ck["opt_cls"]); cls_st = ck["cls_stats"]
        print(f"resumed {out}/last.pt at step {step}", flush=True)
    std_c = None
    if a.cls_out:                                        # the teacher's CLS, standardised per channel
        cls_st = cls_st if cls_st is not None else fit_cls_stats(sav, teacher, frame, a.workers)
        std_c = Standardiser({"mean": cls_st["mean"], "std": cls_st["std"]}, dev)
    if a.cls_only:                                       # only the read-out is trained, so nothing else has gradients
        for n, q in m.named_parameters():
            q.requires_grad_(is_cls(n))
        enc.requires_grad_(False)
    json.dump(vars(a), open(out / "args.json", "w"), indent=1)
    val = V.still_set(sav, teacher, std, a.val_scenes, frame)
    clips_val = V.clip_set(sav, teacher, std, frame=frame) if a.video_mix > 0 else None
    if a.cls_out:                                        # the CLS targets of the validation scenes and clips
        V.add_cls_targets(val, clips_val, teacher, std_c, frame, boxes=a.cls_out != "glimpse")
    T = a.vid_warm + a.vid_frames
    clips = iter(D.loader(D.Clips(sav, sav.train, a.seed * 100 + step, T, [int(x) for x in a.vid_steps.split(",")],
                                  [float(x) for x in a.vid_p.split(",")], frame), a.batch, a.workers, 2)) if a.video_mix > 0 else None
    stills = iter(D.loader(D.Scenes(sav, sav.train, a.seed * 100 + step + (7 if clips is not None else 0), frame),
                           a.batch, a.workers, 4)) if a.video_mix < 1 else None
    g = torch.Generator().manual_seed(a.seed * 7919 + step)
    gb = torch.Generator().manual_seed(a.seed * 7919 + step + 303)   # --cls-boxes: the boxes use their own generator

    def npass():                                       # passes of one glimpse: 1 + r, with r drawn from 0 to --loops
        return 1 + int(torch.randint(0, a.loops + 1, (1,), generator=g)) if a.loops else 1

    every = a.loops and not a.loops_last               # --loops without --loops-last: every pass is scored

    train_gl = glimpser                                # glimpser for the training glimpses (validation keeps glimpser)
    if a.tile:                                         # token sets use their own generator, so no other draw changes
        probs = tuple(float(x) for x in a.tile_probs.split(",")) if a.tile_probs else TS.PROBS
        lv = tuple(float(x) for x in a.tile_levels.split(",")) if a.tile_levels else None
        train_gl = TokenSetGlimpser(enc, model=m, sampler=TS.Sampler(a.seed * 7919 + step + 101, frame.scene, probs, a.tile_zoom1,
                                                                     a.tile_cap, **({"levels": lv, "plain": a.tile_plain} if lv else {})))
        train_gl.cls = glimpser.cls
        print(f"token sets: cases {dict(zip(TS.CASES, probs))}, zoom 1 with probability {a.tile_zoom1}, at most {a.tile_cap} "
              f"tokens a glimpse", flush=True)
        if lv:
            print(f"level sets per fixation in the cases {', '.join(TS.PATTERN_CASES)}: {dict(zip(TS.LEVEL_KINDS, lv))}; an "
                  f"ordinary glimpse drawn first with probability {train_gl.sampler.q:.4f}, so that ordinary glimpses are "
                  f"{a.tile_plain} of all", flush=True)

    def look_loss(C, po, tt):                          # loss of a trained glimpse (with --loops, the mean over its passes)
        return torch.stack([mse(m.predict(Cj), tt) for Cj in po]).mean() if every else mse(m.predict(C), tt)

    def at(sides, *i):                                 # --zoom-in-out: the glimpse side per scene (fovea.py), otherwise native
        return sides[(slice(None),) + i] if sides is not None else None     # on the CPU (Glimpser)

    fx = (lambda v: v.to(dev)) if a.tile else (lambda v: v)   # the fixations stay on the CPU for Glimpser, which counts there

    closses, blosses, cmem = [], [], [None]            # --cls-out: read-out losses of a step (scene, boxes), and its memory

    def cls_warm(C, geo):                              # --cls-acc: a glimpse without gradients still goes into the memory
        if a.cls_acc:
            cmem[0] = m.cls_step(C, geo, cmem[0])[1]

    def cls_loss(C, geo, tc, box=None, tb=None):       # after a trained glimpse: the scene CLS and, with --cls-boxes, a box CLS
        with torch.enable_grad():                      # --cls-only runs the model without gradients, but the read-out has them
            pred, cmem[0] = m.cls_step(C, geo, cmem[0], detach=not a.cls_grad)
            closses.append(mse(pred, tc))
            if box is not None:
                blosses.append(mse(m.predict_box_cls(C, box[:, None], detach=not a.cls_grad)[:, 0], tb))
    vg_lo, vg_hi = (int(x) for x in a.vid_glimpses.split(","))
    assert 1 <= vg_lo <= vg_hi, f"--vid-glimpses {a.vid_glimpses}: need 1 <= lo <= hi"
    multi_vg = vg_hi > 1
    m.train()
    t0, tl = time.time(), time.time()
    recent = []
    while step < a.steps:
        if 0 < a.video_mix < 1:
            clip = float(torch.rand(1, generator=g)) < a.video_mix
        else:
            clip = a.video_mix >= 1
        if clip:                                           # warm-up frames without gradients, then trained frames
            frames = next(clips).to(dev, non_blocking=True)
            B = frames.shape[0]
            W = int(torch.randint(0, a.vid_warm + 1, (1,), generator=g))
            frames = frames[:, :W + a.vid_frames]
            if a.cls_out:                                  # the teacher's CLS of every frame, with its features
                tv, tcv = teacher(frames.flatten(0, 1), with_cls=True)
                tv, tcv = std(tv).view(B, frames.shape[1], -1, DW), std_c(tcv).view(B, frames.shape[1], DW)
            else:
                tv = std(teacher(frames.flatten(0, 1))).view(B, frames.shape[1], -1, DW)
            t = tv[:, W]
            if multi_vg:
                vg = [int(torch.randint(vg_lo, vg_hi + 1, (1,), generator=g)) for _ in range(frames.shape[1])]
                fixv = torch.randint(0, a.scene, (B, sum(vg), 2), generator=g)
                sidev = zoom_in_out_sides(g, fixv.shape[:-1], a.scene) if a.zoom_in_out else None
            else:
                vg = [1] * frames.shape[1]
                fixv = torch.randint(0, a.scene, (B, frames.shape[1], 2), generator=g)
                sidev = zoom_in_out_sides(g, fixv.shape[:-1], a.scene) if a.zoom_in_out else None   # the zoom of each frame
                torch.randint(0, 1, (1,), generator=g)     # an unused draw, kept so that the random stream does not change
            p = {"W": W, "cut": -1, "vg": vg}
        else:
            scenes = next(stills).to(dev, non_blocking=True)
            B = scenes.shape[0]
            if a.cls_out:
                t, tcl = teacher(scenes, with_cls=True)
                t, tcl = std(t), std_c(tcl)
            else:
                t = std(teacher(scenes))
            p = plan(a, g, B)
            p["side"] = zoom_in_out_sides(g, p["fix"].shape[:-1], a.scene) if a.zoom_in_out else None   # the zoom of each glimpse
            perm = torch.roll(torch.arange(B, device=dev), 1)
        dmg = draw_damage(a, g, B, a.vid_frames if clip else a.glimpses)
        box = tbox = None
        if a.cls_boxes:                                    # one square per scene, one side for the batch
            bside = BOX_SIDES[int(torch.randint(0, len(BOX_SIDES), (1,), generator=gb))]
            bx0 = torch.randint(0, (a.scene - bside) // 16 + 1, (B, 2), generator=gb) * 16
            box = torch.cat([bx0, bx0 + bside], 1).to(dev)                              # (B, 4) x0, y0, x1, y1
            if clip:                                       # the crop of the box in every trained frame
                nf = frames.shape[1] - W
                tbox = std_c(teacher.box_cls(frames[:, W:].flatten(0, 1), box.repeat_interleave(nf, 0))).view(B, nf, DW)
            else:
                tbox = std_c(teacher.box_cls(scenes, box))
        for gr in opt.param_groups + (opt_c.param_groups if opt_c is not None else []):
            gr["lr"] = gr["base"] * sched(step)
        closses.clear(); blosses.clear(); cmem[0] = None
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.set_grad_enabled(not a.cls_only):
            C = m.start(B)
            losses = []
            if clip:
                gi = 0
                with torch.no_grad():
                    for f in range(p["W"]):
                        for _ in range(p["vg"][f]):
                            feats, geo = train_gl(frames[:, f], fx(fixv[:, gi]), tv[:, f], side=at(sidev, gi))
                            C, _ = m.glimpse(C, feats, geo, npass())
                            cls_warm(C, geo)
                            gi += 1
                for f in range(p["W"], frames.shape[1]):
                    if dmg is not None and f - p["W"] == dmg["at"]:
                        C = damage(m, C, dmg)
                    for _ in range(p["vg"][f]):
                        feats, geo = train_gl(frames[:, f], fx(fixv[:, gi]), tv[:, f], side=at(sidev, gi))
                        po = [] if every else None
                        C, _ = m.glimpse(C, feats, geo, npass(), pass_out=po)
                        losses.append(look_loss(C, po, tv[:, f]))
                        if a.cls_out:
                            cls_loss(C, geo, tcv[:, f], box, None if box is None else tbox[:, f - p["W"]])
                        gi += 1
            else:
                with torch.no_grad():
                    for k in range(p["W"]):
                        feats, geo = train_gl(scenes, fx(p["fix"][:, k]), t, side=at(p["side"], k))
                        C, _ = m.glimpse(C, feats, geo, npass())
                        cls_warm(C, geo)
                for k in range(a.glimpses):
                    if dmg is not None and k == dmg["at"]:
                        C = damage(m, C, dmg)
                    cut = p["cut"] >= 0 and k >= p["cut"]
                    sc, tt = (scenes[perm], t[perm]) if cut else (scenes, t)
                    feats, geo = train_gl(sc, fx(p["fix"][:, p["W"] + k]), tt, side=at(p["side"], p["W"] + k))
                    if p["reps"][k]:
                        with torch.no_grad():
                            for _ in range(p["reps"][k]):
                                C, _ = m.glimpse(C, feats, geo, npass())
                        C = C.detach()
                    po = [] if every else None
                    C, _ = m.glimpse(C, feats, geo, npass(), pass_out=po)
                    losses.append(look_loss(C, po, tt))
                    if a.cls_out:
                        if box is None:
                            cls_loss(C, geo, tcl[perm] if cut else tcl)
                        else:
                            cls_loss(C, geo, tcl[perm] if cut else tcl, box[perm] if cut else box, tbox[perm] if cut else tbox)
            loss = torch.stack(losses).mean()
            ld = m.dmap_loss(t[:, torch.randperm(t.shape[1], device=dev)[:256]])
        opt.zero_grad(set_to_none=True)
        total = loss + a.dmap_w * ld
        lc = lb = None
        if a.cls_out:                                      # CLS read-out loss: the scene CLS and the box CLS
            opt_c.zero_grad(set_to_none=True)
            lc = torch.stack(closses).mean()
            lb = torch.stack(blosses).mean() if blosses else None
            lcb = lc if lb is None else lc + lb
            if a.cls_grad:                                 # --cls-grad: it also trains the model
                total = total + a.cls_w * lcb
        if not a.cls_only:
            total.backward()
        if a.cls_out and not a.cls_grad:                   # its inputs were detached, so this only reaches the read-out
            lcb.backward()
        trunk = [(n, q) for n, q in m.named_parameters() if not is_cls(n)]                                  # the model without the read-out
        params = [q for _, q in trunk] + enc.trainable()
        logging = (step + 1) % a.log_every == 0 or step == 0      # this step prints a log line. Numbers are read only then
        if logging:
            nograd = (sum(q.grad is None for n, q in trunk if n not in ("c0_reg", "c0_cell")),              # without a gradient
                      sum(q.grad is None for q in enc.trainable()))                                       # this step
            gnorm = lambda l: float(torch.norm(torch.stack(l))) if l else 0.0
            gn = {k: gnorm([q.grad.norm() for n, q in m.named_parameters() if n.startswith(pre) and q.grad is not None])
                  for k, pre in (("B", "B."), ("read", "r_"), ("write", "w_"), ("head", "head"))}
            gn["enc"] = gnorm([q.grad.norm() for q in enc.trainable() if q.grad is not None])
        # Check all the gradients for non-finite values in one pass, with one read of the result. This is the check that
        # GradScaler uses in AMP. A scale of 1 leaves the gradients unchanged. The non-finite tensors are counted only on
        # the steps that print the count.
        grads = [q.grad for q in params if q.grad is not None]
        bad = 0
        if grads:                                          # (none with --cls-only: the model has no gradients then)
            found = torch.zeros(1, device=grads[0].device)
            torch._amp_foreach_non_finite_check_and_unscale_(grads, found, torch.ones(1, device=grads[0].device))
            bad = int(found.item())
            if bad and logging:
                bad = sum(int(not torch.isfinite(g_).all()) for g_ in grads)
        torch.nn.utils.clip_grad_norm_(params, a.clip)
        if bad == 0 and not a.cls_only:                    # skip a step with non-finite gradients
            opt.step()
        if opt_c is not None:                              # the read-out has its own clipping and step
            cp = [q for q in m.clsr.parameters() if q.grad is not None]
            if logging:
                gn["cls"] = gnorm([q.grad.norm() for q in cp])
            c_bad = 0
            if cp:
                c_found = torch.zeros(1, device=cp[0].device)
                torch._amp_foreach_non_finite_check_and_unscale_([q.grad for q in cp], c_found, torch.ones(1, device=cp[0].device))
                c_bad = int(c_found.item())
            if c_bad == 0:
                torch.nn.utils.clip_grad_norm_(cp, a.clip)
                opt_c.step()
        step += 1
        recent.append(loss.detach())                       # read at validation
        if logging:
            dt = (time.time() - tl) / (a.log_every if step > 1 else 1); tl = time.time()
            print(f"step {step} loss {float(loss.detach()):.4f} g1 {float(losses[0].detach()):.4f} last {float(losses[-1].detach()):.4f} "
                  f"dmap {float(ld.detach()):.4f} " + (f"cls {float(lc.detach()):.4f} " if lc is not None else "") +
                  (f"box {float(lb.detach()):.4f} " if lb is not None else "") +
                  f"{'clip' if clip else 'still'} " + (f"tiles: {train_gl.sampler.summary()} | " if a.tile else "") +
                  f"warm {p['W']} cut {p['cut']} nograd {nograd[0]}/{nograd[1]} | grad "
                  + " ".join(f"{k} {v:.3f}" for k, v in gn.items()) + f" | nonfinite {bad} | {dt:.2f} s/step | "
                  f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB | lr {opt.param_groups[0]['lr']:.2e}", flush=True)
        if step % a.val_every == 0 or step == a.steps:
            r = V.validate(m, glimpser, val, 1)
            if clips_val is not None:
                r["clips"] = V.validate_clips(m, glimpser, clips_val, 1)
            if a.tile:                                 # token sets: loss after glimpses 1 and 2
                r["token_sets"] = V.token_set_losses(m, train_gl, list(val["scenes"]), lambda i0, sc: val["t"][i0:i0 + sc.shape[0]],
                                                     1, TS.VAL_TILE, n_looks=2)
            if a.tile_levels:                          # level sets: bands and sequences
                r["level_sets"] = V.level_set_losses(m, train_gl, list(val["scenes"]), lambda i0, sc: val["t"][i0:i0 + sc.shape[0]],
                                                     1, TS.VAL_LEVEL_BANDS, TS.VAL_LEVEL_SEQS)
            r["step"] = step
            r["train_loss"] = float(np.mean([float(x) for x in recent])) if recent else None
            recent.clear()
            V.log(step, r)
            V.log_token_sets(step, r)
            with open(out / "metrics.jsonl", "a") as fh:
                fh.write(json.dumps(r) + "\n")
            ck = {"model": m.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "args": vars(a),
                  "encoder": enc.backbone.state_dict()}
            if a.cls_out:                                  # read-out optimiser and the CLS statistics (avit.load reads them)
                ck["opt_cls"], ck["cls_stats"] = opt_c.state_dict(), {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in cls_st.items()}
            def _atomic_save(obj, dst):
                tmp = dst.with_name(f".{dst.name}.tmp{os.getpid()}")
                torch.save(obj, tmp)
                os.replace(tmp, dst)

            score = r["cls_g8"] if a.cls_only else r["loss_g8"]   # with --cls-only, only the read-out changes
            if score < best:
                best = score; ck["best"] = best
                _atomic_save(ck, out / "best.pt")
            _atomic_save(ck, out / "last.pt")
    (out / "DONE").write_text(f"{step} steps, {time.time() - t0:.0f} s\n")


if __name__ == "__main__":
    main()
