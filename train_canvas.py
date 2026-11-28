#!/usr/bin/env python3
r"""Train aViT: the foveated encoder and the canvas model together, in one stage.

The encoder starts from the backbone's weights (DINOv3 ViT-B/16 by default) with no head, so its tokens are the backbone's
features after its final norm; all its layers and the final norm train at --lr-enc. The canvas model starts from random
weights and trains at --lr (its token block's gates at 10 x --lr-pre, without weight decay). Half the steps are clips, half
still scenes, so one model serves both.

The defaults are the paper's model (README, "The model"):
  positions   the encoder: DINOv3's 2D RoPE on each token's place from the fixation (no size pairs); the read and the write:
              CanViT's scene-relative RoPE, (row, col) in [-1, 1] over the scene, multiplied by 8 (--rope-scale 8), with no
              position-only terms (--rope-loc 0); the token block: 2D RoPE on each token's place from the fixation, in the
              glimpse's own frame (--tb-rope 2d --tb-pos-glimpse)
  canvas      cells as wide as the backbone's features (--cdim D), read out by a LayerNorm only (--head-ln), no null slot in
              the write (--no-null), each cell rescaled to RMS 1 after every write
  training    the 512 px crop of SA-V's frames (--frame crop512; or --frame 720), zoom in and out (--zoom-in-out), 1 to 3
              passes a glimpse with every pass scored (--loops 2), the canvas damaged before one trained glimpse in 15% of
              scenes (--damage 0.15), batch 32, 100,000 steps
Every option can be changed on the command line (the lists below and --help); the boolean options also have a --no- form
(--no-zoom-in-out, --no-head-ln, --no-loops-last, --no-tb-pos-glimpse, ...; --null puts the null slot back).

A training step, on a batch of B scenes or clips (the random draws are made in a fixed order, so a run with the same seed
and options repeats earlier runs):
  still scenes  the teacher's targets of each scene, standardised. 0 .. --warm-max glimpses at random places without gradients
                (so the trained glimpses often start from a used canvas), then --glimpses trained glimpses: the first at a random
                place, each later one staying at the last place with probability --p-stay, else moving to a random place.
                Repeats, returns and scene cuts (--p-rep, --p-return, --p-cut) are off by default.
  clips         0 .. --vid-warm frames without gradients, then --vid-frames trained frames, one glimpse each at a random place,
                each scored against the teacher on its own frame. Frames are --vid-steps apart at 6 fps (0: one frame
                repeated), drawn with probabilities --vid-p.
  zoom          --zoom-in-out: each glimpse of each scene, and each clip frame, at zoom 1 with probability 1/3, else at a zoom
                log-uniform in [1/2, 2] (fovea.py, "Zoom in training"). Validation stays at zoom 1.
  passes        --loops N: each glimpse runs 1 + r passes, r drawn per glimpse from 0 to N, all with gradients; the glimpse's loss is the
                mean over the canvases after its passes (--loops-last: the canvas after its last pass only).
  damage        --damage P: Solv3R's perturbation. In each step, for each scene with probability P, before one trained glimpse (or
                clip frame) drawn for the step, its canvas is damaged in one of three ways drawn per scene: noise of s x the
                canvas's RMS on every row (s from 0 to 0.5), a share (0 to 0.5) of the cells reset to the start canvas, or the
                cells shifted by (dx, dy) cells (each from -3 to 3, not both 0) with the start canvas where nothing comes in;
                then the canvas is rescaled.
  loss          after every trained glimpse, the mean squared error between the read-out of every cell and the standardised
                teacher feature at its place; plus --dmap-w x the loss of the map from teacher features into cells
                (canvas.FeatCanvas.dmap_loss, which does not change the predictions).
Autocast's weight cache is always off: with it on (PyTorch's default), the bf16 copies of the weights made in a step's
no-grad warm-up glimpses are reused by its trained glimpses and carry no gradient, so a step with warm-up glimpses would train none of
the linear layers. The training log's "nograd C/E" counts the parameters without a
gradient in a step; both are 0.

Ablation options (each off or at the paper's value by default; canvas.py's and encoder.py's docstrings describe them):
  --block-depth N, --no-block-qknorm, --no-block-gates   the token block's layers (2; 0 takes the token block out), the
                            LayerNorm on its queries and keys, its per-channel gates
  --no-canvas-read          the tokens do not read the canvas before the token block; with --block-depth 0 the canvas
                            asks the encoder's tokens directly (C = rescale(C + write(C, x)))
  --rescale cell|scene|none every cell to RMS 1 after each write (the paper), one factor per scene, or never
  --rw-rope-size            every third pair of the read's and the write's RoPE turned by the box size
  --enc-pos fixation|scene|corner   the encoder's RoPE positions from the fixation (the paper), or the tokens' places in the
                            scene from its centre or its top left corner; not with --enc-rope-size
  --damage-kinds noise,reset,shift  which of the three kinds of damage --damage draws from
and the options above: --rope-scale, --rope-loc, --rope-loc-fixed, --tb-rope, --tb-pos-glimpse, --enc-rope-size,
--size-term, --size-in-encoder, --null, --cdim, --head-ln, --loops, --loops-last, --damage, --zoom-in-out, --unf.

The CLS read-out (canvas.ClsReadout; off by default):
  --cls-out glimpse|canvas|both   after every glimpse, a prediction of the teacher's CLS token of the scene, standardised per
                            channel with statistics fitted on 512 training scenes (kept in the checkpoints as cls_stats):
                            from the encoder's own CLS of the glimpse (DINOv3's CLS token after the final norm, which every
                            glimpse computes already), from the canvas pooled by a learned query, or from both. Its loss is
                            the mean squared error after every trained glimpse (after the glimpse's last pass), logged as cls.
                            The read-out's inputs are detached and it has its own optimiser and its own gradient clipping, so
                            the model's losses, gradients and updates are those of a run without it: the model trains exactly as it would without the option.
  --cls-boxes               with canvas or both: the read-out is also trained to give the CLS of a box of the scene from the
                            box's cells (for several objects in one canvas): each step draws one square per scene (side 128,
                            192, 256 or 320 px, on the cell grid, from a generator of its own), and the target is the
                            teacher's CLS of that square's crop; logged as box.
  --cls-acc                 the read-out keeps a memory of the glimpses' evidence (a weighted running mean with a learned forgetting,
                            canvas.ClsReadout, "Accumulating"), carried through a step's glimpses and frames beside the canvas,
                            warm-up glimpses included, and the CLS is read from it; the loss of a later glimpse trains the
                            read-out through the earlier ones. The model is still not changed.
  --cls-grad, --cls-w W     the CLS loss, times W, also trains the model (the inputs are not detached).
  --cls-only                with --finetune-from RUN/last.pt: add the read-out to a finished run. The run's canvas model and
                            encoder are loaded and never changed (no gradients, no updates); the steps run the usual sequences
                            and only the read-out trains. best.pt is then the checkpoint with the lowest CLS loss.

Other backbones (avit/backbones.py; README, "Other backbones"):
  --backbone NAME           the encoder and the teacher together: NAME's layers on the glimpse's tokens, started from its weights
                            (--weights FOLDER, also spelt --dinov3), and NAME frozen on the whole scene for the target, D wide.
                            --unf defaults to all of the backbone's layers. The statistics must be NAME's for the frame
                            (fit_stats.py --backbone NAME; their file records it). No box size is given to the encoder by
                            default; as an option, a backbone with RoPE takes it through --enc-rope-size and one
                            without through the learned size term (--size-term --size-in-encoder).
Token sets and fine-tunes (avit/tokensets.py; README, "Several fixations in one glimpse"):
  --finetune-from RUN/last.pt   start the canvas model and the encoder from a finished run,
                            after checking that its frame, backbone, canvas model, encoder options and FT_KEYS
                            are this run's; a new optimiser and schedule; --lr, --lr-pre and --lr-enc times --ft-lr-scale (0.3).
                            A resumed fine-tune takes its own last.pt. Give the source's options.
  --tile                    every training glimpse, stills and clip frames, warm-up glimpses too, draws a token set: per glimpse (shared by
                            the batch) a case (--tile-probs, default tokensets.PROBS), 1 to 4 fixations (the first the trainer's
                            own place, the others uniform per scene) and a zoom (1 with probability --tile-zoom1 0.5, else 2^(k/4),
                            0.25 to 2); at most --tile-cap 688 tokens. Drawn from a generator of its own (seed x 7919 + step + 101),
                            so the other draws are those of a run without it. --zoom-in-out is off with --tile (the token sets
                            draw their own zoom). Validation adds the token sets of tokensets.VAL_TILE
  --tile-levels P1,..,P5    with --tile: level sets per fixation (tokensets.LEVEL_KINDS; for example 0.4,0.2,0.2,0.1,0.1),
                            ordinary glimpses kept at --tile-plain (0.15). Validation adds the level sets

Validation every --val-every steps (avit.validate); best.pt is the checkpoint with the lowest loss after 8 glimpses.
Resubmitting resumes from <out>/last.pt; a finished run writes <out>/DONE.

    python train_canvas.py --name avit512_s0 --data $SAV --weights $DV3 --stats runs/stats_crop512.pt          # the paper's model
    python train_canvas.py --frame 720 --name avit720_s0 --data $SAV --weights $DV3 --stats runs/stats_720.pt
    python train_canvas.py --name avit512_tilelv15k_s0 --data $SAV --weights $DV3 --stats runs/stats_crop512.pt \
        --finetune-from runs/avit512_s0/last.pt --tile --tile-levels 0.4,0.2,0.2,0.1,0.1 --batch 16 --steps 15000
(SAV: the folder of SA-V's frames with index_train.json; DV3: DINOv3 ViT-B/16's folder with config.json and model.safetensors.
The statistics are fitted on 2,048 training scenes by the run's first job when the file does not exist yet.)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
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

DAMAGE_KINDS = ("noise", "reset", "shift")             # damage()'s kinds 0, 1 and 2

# The defaults of the paper's model (module docstring); the command line overrides them.
DEFAULTS = dict(frame="crop512", no_null=True, damage=0.15, p_rep=0.0, p_return=0.0, p_cut=0.0, loops=2, head_ln=True,
                batch=32, steps=100000, fit_stats_if_missing=2048, rope_scale=8.0, rope_loc=0.0, rope_loc_fixed=False,
                tb_rope="2d", tb_pos_glimpse=True, enc_rope_size=False, enc_rope_size_pairs="add", loops_last=False)


def plan(a, g, B):
    """Places and events of one still-scene step (CPU generator g). The draws for repeats, returns and cuts are made even
    when their probabilities are 0, so that a run with the same seed repeats earlier runs."""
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


# the options a fine-tune (--finetune-from) must share with its source run, when both record them (most are options of
# older checkpoints that check_args requires off); the canvas model's configuration, the encoder's position options,
# the frame and the backbone are compared as well (load_finetune)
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
    """--finetune-from: the canvas model and the trained encoder of a finished run,
    after checking that its frame, backbone, canvas model, encoder options and FT_KEYS are this run's. Returns its step."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ca = ck.get("args") or {}
    check_args(ca, f"--finetune-from {path}")
    if frame_of(ca) != frame:
        raise SystemExit(f"--finetune-from {path}: trained in the {frame_of(ca).name} frame, this run is in the {frame.name} frame")
    check_backbone(backbone, ca, f"--finetune-from {path}")
    here = vars(a)
    diff = [(k, ca.get(k), here[k]) for k in FT_KEYS if k in ca and k in here and ca.get(k) != here[k]]
    src = cfg_from_args(ca, ck["model"])
    add_cls = bool(a.cls_only and not src.cls_out)       # --cls-only on a run without a read-out: the read-out is new
    if add_cls:
        src = dataclasses.replace(src, cls_out=a.cls_out, cls_acc=a.cls_acc)
    if src != cfg_from_args(here):
        diff.append(("canvas model", src, cfg_from_args(here)))
    if enc_rope_of(ca) != enc_rope_of(here):
        diff.append(("encoder positions", enc_rope_of(ca), enc_rope_of(here)))
    if diff:
        raise SystemExit(f"--finetune-from {path}: options differ from this run's (name, there, here): {diff}")
    assert "encoder" in ck and "ema" not in ck, f"--finetune-from {path}: a run with its trained encoder and no moving average"
    if add_cls:
        missing, extra = m.load_state_dict(ck["model"], strict=False)
        assert not extra and missing and all(k.startswith("clsr.") for k in missing), (missing, extra)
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


BOX_SIDES = (128, 192, 256, 320)                       # --cls-boxes: the sides in px a step's boxes are drawn from


@torch.no_grad()
def fit_cls_stats(sav, teacher, frame, workers, n=512):
    """--cls-out: the mean and std per channel of the teacher's CLS token over n training scenes of the frame (seed 778,
    batches of 16), as fit_stats.fit takes the features' statistics. Kept in the run's checkpoints as cls_stats."""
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
    """--damage: whose canvas is damaged, before which of the n trained glimpses or frames, and how (CPU generator g; drawn in
    a fixed order)."""
    if not a.damage:
        return None
    sh = torch.randint(-3, 4, (B, 2), generator=g)
    sh[(sh == 0).all(-1)] = torch.tensor([1, 0])         # a shift moves the cells by at least one
    kinds = a.damage_kind_ids                            # all three: the draw of earlier runs, unchanged
    return {"at": int(torch.randint(0, n, (1,), generator=g)), "on": torch.rand(B, generator=g) < a.damage,
            "kind": torch.tensor(kinds)[torch.randint(0, len(kinds), (B,), generator=g)], "sig": 0.5 * torch.rand(B, generator=g),
            "share": 0.5 * torch.rand(B, generator=g), "shift": sh}


def shift_cells(x, dx, dy, fill, G):
    """x (B, G*G, D) cells -> the cells moved so that the cell at (r, c) shows what (r + dy, c + dx) showed; cells with no
    source take fill (B, G*G, D)."""
    B, _, D = x.shape
    a = x.view(B, G, G, D)
    out = fill.view(B, G, G, D).clone()
    rs, re_ = max(0, -dy), G - max(0, dy)
    cs, ce = max(0, -dx), G - max(0, dx)
    out[:, rs:re_, cs:ce] = a[:, rs + dy:re_ + dy, cs + dx:ce + dx]
    return out.view(B, G * G, D)


def damage(m, C, d):
    """Solv3R's perturbation, for the canvas, on the scenes drawn (draw_damage): noise of sig x the canvas's RMS on every row
    (kind 0), a share of the cells reset to the start canvas (kind 1), or the cells shifted by (dx, dy) cells with the start
    canvas where nothing comes in (kind 2, a canvas the camera has moved under); then the canvas's rescaling."""
    dev = C.device
    B, R = C.shape[0], m.npre
    if not bool(d["on"].any()):                          # decided on the CPU copy: no read from the device
        return C
    put = lambda v: on_device(v, dev)  # noqa: E731     (through pinned memory: a copy from pageable memory waits for the device)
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


def parse():
    """The command line over the defaults (module docstring), checked, and the run's record of it."""
    BO = argparse.BooleanOptionalAction
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frame", choices=["720", "crop512"], help="the scene and canvas (avit/fovea.py): the 720 px "
                    "square of SA-V's frames with a 45 x 45 canvas, or its 512 px crop with a 32 x 32 canvas")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--data", required=True, help="SA-V frames: the folder with index_train.json")
    ap.add_argument("--weights", "--dinov3", dest="dinov3", required=True, help="the backbone's weights folder (DINOv3 "
                    "ViT-B/16's by default: config.json, model.safetensors)")
    ap.add_argument("--backbone", default=None, choices=list(BACKBONES), help="the encoder and the teacher together "
                    "(avit/backbones.py; default DINOv3 ViT-B/16)")
    ap.add_argument("--stats", required=True, help="the standardisation statistics (fit_stats.py)")
    ap.add_argument("--fit-stats-if-missing", type=int, help="fit --stats on this many training scenes first, when the file "
                    "does not exist yet (fit_stats.py; 0: never)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--glimpses", type=int, default=8, help="trained glimpses of a still scene")
    ap.add_argument("--warm-max", type=int, default=8, help="at most this many glimpses without gradients before them")
    ap.add_argument("--p-stay", type=float, default=0.3)
    ap.add_argument("--p-return", type=float)
    ap.add_argument("--p-rep", type=float)
    ap.add_argument("--rep-max", type=int, default=7)
    ap.add_argument("--p-cut", type=float)
    ap.add_argument("--video-mix", type=float, default=0.5, help="the share of steps that train on a clip")
    ap.add_argument("--vid-frames", type=int, default=6)
    ap.add_argument("--vid-warm", type=int, default=4)
    ap.add_argument("--vid-steps", default="0,1,2", help="frame steps of the clips at 6 fps (0: a still frame repeated)")
    ap.add_argument("--vid-p", default="0.2,0.4,0.4", help="their probabilities")
    ap.add_argument("--zoom-in-out", action=BO, default=None, help="each glimpse (and clip frame) of each scene at zoom 1 with "
                    "probability 1/3, else at 2^u, u uniform in [-1, 1] ("
                    "fovea.zoom_in_out_sides). Default: on, off with --tile")
    ap.add_argument("--loops", type=int, help="1 + r passes per glimpse, r from 0 to N")
    ap.add_argument("--loops-last", action=BO, help="with --loops: only the canvas after a glimpse's last pass is scored; every "
                    "pass has gradients")
    ap.add_argument("--damage", type=float, help="the probability per scene and step that its canvas is damaged before one "
                    "trained glimpse (Solv3R's perturbation; the module docstring)")
    ap.add_argument("--rope-scale", type=float, help="the read's and the write's RoPE positions, (row, col) in [-1, 1] over "
                    "the scene, times this (CanViT: 1)")
    ap.add_argument("--rope-loc", type=float, help="> 0: position-only query and key terms in the read and the write, "
                    "started at this value (0: none, as CanViT)")
    ap.add_argument("--rope-loc-fixed", action=BO, help="with --rope-loc > 0: those terms held at --rope-loc, not learned")
    ap.add_argument("--tb-rope", choices=["none", "2d", "every3"], help="RoPE in the token block: none, 2D on each token's "
                    "place, or 2D with every third pair turned by the box size")
    ap.add_argument("--tb-pos-glimpse", action=BO, help="with --tb-rope: the token block's positions from the fixation in "
                    "the glimpse's own frame, the same at every zoom, not the tokens' places in the scene")
    ap.add_argument("--block-depth", type=int, default=2, help="the token block's transformer layers (0: no token block, "
                    "the write takes the read's output, or the encoder's tokens with --no-canvas-read)")
    ap.add_argument("--canvas-read", action=BO, default=True, help="the tokens read the canvas before the token block "
                    "(without: the token block, or the write, takes the encoder's tokens as they are)")
    ap.add_argument("--block-qknorm", action=BO, default=True, help="a LayerNorm on each of the token block's heads' queries "
                    "and keys")
    ap.add_argument("--block-gates", action=BO, default=True, help="the token block's learned per-channel gates (without: "
                    "fixed at 1)")
    ap.add_argument("--rescale", dest="rescale_mode", choices=["cell", "scene", "none"], default="cell", help="after each "
                    "write: every cell and register to RMS 1, one factor per scene, or no rescaling")
    ap.add_argument("--rw-rope-size", action=BO, default=False, help="every third pair of the read's and the write's RoPE "
                    "turned by the box size")
    ap.add_argument("--enc-pos", choices=["fixation", "scene", "corner"], default="fixation", help="the encoder's RoPE "
                    "positions: from the fixation, or the tokens' places in the scene from its centre or top left "
                    "corner")
    ap.add_argument("--damage-kinds", default="noise,reset,shift", help="with --damage: the kinds drawn from, comma-separated")
    ap.add_argument("--write-plain", action=BO, default=False, help="the write as a textbook pre-LN cross-attention layer "
                    "(query, key, value and output maps, residual, MLP), then the usual rescaling; with the core, no null slot "
                    "(an ablation; canvas.Cfg.write_plain)")
    ap.add_argument("--write-plain-mlp", action=BO, default=True, help="with --write-plain: the MLP after the attention "
                    "(--no-write-plain-mlp: the attention, its residual and the rescaling only)")
    ap.add_argument("--cls-out", choices=["none", "glimpse", "canvas", "both"], default="none", help="a CLS read-out beside the "
                    "model (canvas.ClsReadout): the teacher's CLS of the scene after every glimpse, from the encoder's CLS of "
                    "the glimpse, from the canvas pooled by a learned query, or from both. Its inputs are detached and it has "
                    "its own optimiser, so the model trains exactly as without it")
    ap.add_argument("--cls-boxes", action=BO, default=False, help="with --cls-out canvas or both: also the CLS of a box of the "
                    "scene from the box's cells, trained on one random square a scene and step against the teacher's CLS of "
                    "its crop (for several objects in one canvas)")
    ap.add_argument("--cls-acc", action=BO, default=False, help="with --cls-out: the read-out accumulates the glimpses' evidence in a "
                    "memory carried beside the canvas (a weighted running mean with a learned forgetting) and reads the CLS from it")
    ap.add_argument("--cls-grad", action=BO, default=False, help="with --cls-out: the CLS loss, times --cls-w, also trains the "
                    "model (the read-out's inputs are not detached)")
    ap.add_argument("--cls-w", type=float, default=1.0, help="with --cls-grad: the weight of the CLS loss in the model's loss")
    ap.add_argument("--cls-only", action="store_true", help="with --cls-out and --finetune-from: train only the CLS read-out on "
                    "a finished run, whose canvas model and encoder are loaded and never changed")
    ap.add_argument("--no-null", dest="no_null", action="store_true", help="no null slot in the write")
    ap.add_argument("--null", dest="no_null", action="store_false", help="the write's null slot (a learned key with a zero "
                    "value, so that a cell can take nothing from a glimpse)")
    ap.add_argument("--cdim", type=int, default=None, help="the canvas cells' width: the backbone's D (768 for DINOv3 "
                    "ViT-B/16; the default), or 1024 with a linear read-out")
    ap.add_argument("--head-ln", action=BO, help="the read-out is the LayerNorm only, so each cell's D values are its "
                    "prediction (needs --cdim D)")
    ap.add_argument("--size-term", action="store_true", help="each token's box side as a learned term added to its features "
                    "(canvas.py)")
    ap.add_argument("--size-in-encoder", action="store_true", help="with --size-term: the size term added before the "
                    "backbone's first layer (the size route of backbones without RoPE)")
    ap.add_argument("--enc-rope-size", action=BO, help="the size rotation in the encoder's RoPE (encoder.py); "
                    "off by default")
    ap.add_argument("--enc-rope-size-pairs", choices=["add", "every3", "slow"], help="which pairs carry it")
    ap.add_argument("--enc-rope-size-pmin", type=float, default=2.0)
    ap.add_argument("--enc-rope-size-pmax", type=float, default=32.0)
    ap.add_argument("--finetune-from", default="", help="a finished run's checkpoint (last.pt): "
                    "the canvas model and the trained encoder start from it, with a new optimiser and schedule and "
                    "the learning rates times --ft-lr-scale")
    ap.add_argument("--ft-lr-scale", type=float, default=0.3, help="with --finetune-from: --lr, --lr-pre and --lr-enc times this")
    ap.add_argument("--tile", action="store_true", help="every training glimpse, stills and clip frames, warm-up glimpses too, draws a "
                    "token set (avit/tokensets.py: one fixation's pattern, several fixations' patterns, covered "
                    "boxes dropped, tilings, splits to a budget, random splits and merges; 1 to 4 fixations; a zoom from 0.25 "
                    "to 2). Validation adds the token sets")
    ap.add_argument("--tile-probs", default="", help="with --tile: the cases' probabilities, comma-separated in the order of "
                    "tokensets.CASES (default tokensets.PROBS)")
    ap.add_argument("--tile-zoom1", type=float, default=0.5, help="with --tile: the probability of zoom 1 per glimpse")
    ap.add_argument("--tile-cap", type=int, default=688, help="with --tile: at most this many tokens a glimpse")
    ap.add_argument("--tile-levels", default="", help="with --tile: level sets per fixation and scene in the cases single, "
                    "separate and dropped, the probabilities of the whole pattern, outer rings dropped [0, hi], fine levels "
                    "replaced [lo, 4], both [lo, hi] and rings without replacement, comma-separated (for example "
                    "0.4,0.2,0.2,0.1,0.1). Validation adds the level sets")
    ap.add_argument("--tile-plain", type=float, default=0.15, help="with --tile-levels: the share of ordinary glimpses (one "
                    "fixation's whole pattern at zoom 1)")
    ap.add_argument("--unf", type=int, default=None, help="the encoder's last N layers trained (with its final norm); default "
                    "all the backbone's layers (12 for DINOv3 ViT-B/16)")
    ap.add_argument("--lr", type=float, default=5e-4, help="the canvas model")
    ap.add_argument("--lr-pre", type=float, default=1e-4, help="the token block's gates train at 10 x this, without weight decay")
    ap.add_argument("--lr-enc", type=float, default=2e-5, help="the encoder")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--dmap-w", type=float, default=1.0)
    ap.add_argument("--val-scenes", type=int, default=64)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.set_defaults(**DEFAULTS)
    a = ap.parse_args()

    bb = BACKBONES[a.backbone or DEFAULT_BACKBONE]
    a.backbone = bb.name                                 # recorded in the run's arguments (older checkpoints: none)
    if a.unf is None:
        a.unf = bb.depth
    DW = bb.width                                        # the backbone's feature width
    if a.cdim is None:
        a.cdim = DW
    a.tb_rope = "" if a.tb_rope == "none" else a.tb_rope   # as checkpoints record it
    if not a.tb_rope:
        a.tb_pos_glimpse = False                         # positions of a token block without RoPE: nothing to place
    if a.zoom_in_out is None:
        a.zoom_in_out = not a.tile
    a.no_rescale, a.global_rescale = a.rescale_mode == "none", a.rescale_mode == "scene"   # the names checkpoints record
    a.enc_pos_scene, a.enc_pos_corner = a.enc_pos in ("scene", "corner"), a.enc_pos == "corner"
    names = [k for k in a.damage_kinds.split(",") if k]
    assert names and all(k in DAMAGE_KINDS for k in names) and len(set(names)) == len(names), \
        f"--damage-kinds: one or more of {', '.join(DAMAGE_KINDS)}, comma-separated"
    a.damage_kind_ids = sorted(DAMAGE_KINDS.index(k) for k in names)
    assert a.block_depth >= 0, "--block-depth: 0 or more"
    a.cls_out = "" if a.cls_out == "none" else a.cls_out   # as the other options are recorded: off is empty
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
    if a.finetune_from:                                  # a fine-tune: smaller learning rates
        assert Path(a.finetune_from).exists(), f"--finetune-from {a.finetune_from}: no such file"
        if not a.cls_only:                               # (--cls-only: the read-out is new and trains at --lr; nothing else trains)
            a.lr, a.lr_pre, a.lr_enc = a.lr * a.ft_lr_scale, a.lr_pre * a.ft_lr_scale, a.lr_enc * a.ft_lr_scale
    # what older checkpoints record, so that canvas.check_args, cfg_from_args and avit.load read this run as they read those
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
    torch.set_autocast_cache_enabled(False)              # every autocast block made from here on has no cache (module docstring)
    sav = D.SAV(a.data)
    teacher = Teacher(a.dinov3, dev, frame, backbone=bb.name)
    if a.fit_stats_if_missing and not Path(a.stats).exists():      # the first job of a run
        fit_stats(sav, teacher, a.fit_stats_if_missing, a.workers, a.stats, frame)
    std = Standardiser(a.stats, dev, backbone=bb.name)
    assert std.mean.shape[0] == frame.grid ** 2, f"{a.stats}: statistics for {std.mean.shape[0]} cells, the canvas has {frame.grid ** 2}"
    fov = Fovea(dev, frame=frame)
    enc = Encoder(dev, unf=a.unf, folder=a.dinov3, head=False,   # the backbone's weights, no head (made before the canvas model,
                  **enc_rope_of(vars(a)))                       # as in earlier runs, so its random weights are the same)
    glimpser = Glimpser(fov, enc)
    glimpser.cls = a.cls_out in ("glimpse", "both")      # --cls-out: the encoder also gives the glimpse's CLS (g["cls"])
    m = FeatCanvas(cfg_from_args(vars(a))).to(dev)      # the configuration avit.load will read back from the run's arguments
    glimpser.model = m                                   # the size term before the backbone comes from the model
    is_gate = lambda n: n.endswith(".gate")              # B's gates: 10 x --lr-pre, no weight decay
    is_cls = lambda n: n.startswith("clsr.")             # --cls-out: the CLS read-out has its own optimiser (opt_c, below)
    groups = [{"params": [q for n, q in m.named_parameters() if not is_gate(n) and not is_cls(n)], "base": a.lr, "name": "new"},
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
    if a.finetune_from and not (out / "last.pt").exists():   # the source run's weights (a resumed fine-tune takes its own)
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
    if a.cls_out:                                        # the teacher's CLS, standardised per channel (module docstring)
        cls_st = cls_st if cls_st is not None else fit_cls_stats(sav, teacher, frame, a.workers)
        std_c = Standardiser({"mean": cls_st["mean"], "std": cls_st["std"]}, dev)
    if a.cls_only:                                       # nothing but the read-out trains: no gradients anywhere else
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
    gb = torch.Generator().manual_seed(a.seed * 7919 + step + 303)   # --cls-boxes: the boxes, from a generator of their own

    def npass():                                       # passes of one glimpse: 1 + r, r drawn from 0 to --loops
        return 1 + int(torch.randint(0, a.loops + 1, (1,), generator=g)) if a.loops else 1

    every = a.loops and not a.loops_last               # --loops without --loops-last: every pass scored

    train_gl = glimpser                                # the training glimpses' glimpser (validation keeps glimpser)
    if a.tile:                                         # token sets, drawn from their own generator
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

    def look_loss(C, po, tt):                          # a trained glimpse's loss: with --loops the mean over its passes
        return torch.stack([mse(m.predict(Cj), tt) for Cj in po]).mean() if every else mse(m.predict(C), tt)

    def at(sides, *i):                                 # --zoom-in-out: the glimpse's side per scene (fovea.py), else native
        return sides[(slice(None),) + i] if sides is not None else None     # on the CPU (Glimpser)

    fx = (lambda v: v.to(dev)) if a.tile else (lambda v: v)   # the glimpses' fixations: on the CPU for Glimpser, which counts there

    closses, blosses, cmem = [], [], [None]            # --cls-out: the read-out's losses of a step (scene, boxes); its memory

    def cls_warm(C, geo):                              # --cls-acc: a glimpse without gradients still goes into the memory
        if a.cls_acc:
            cmem[0] = m.cls_step(C, geo, cmem[0])[1]

    def cls_loss(C, geo, tc, box=None, tb=None):       # after a trained glimpse: the scene's CLS, and with --cls-boxes a box's
        with torch.enable_grad():                      # (--cls-only runs the model without gradients; the read-out has them)
            pred, cmem[0] = m.cls_step(C, geo, cmem[0], detach=not a.cls_grad)
            closses.append(mse(pred, tc))
            if box is not None:
                blosses.append(mse(m.predict_box_cls(C, box[:, None], detach=not a.cls_grad)[:, 0], tb))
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
            fixv = torch.randint(0, a.scene, (B, frames.shape[1], 2), generator=g)
            sidev = zoom_in_out_sides(g, fixv.shape[:-1], a.scene) if a.zoom_in_out else None   # each frame's zoom
            torch.randint(0, 1, (1,), generator=g)         # an unused draw, kept so that the random stream does not change
            p = {"W": W, "cut": -1}
        else:
            scenes = next(stills).to(dev, non_blocking=True)
            B = scenes.shape[0]
            if a.cls_out:
                t, tcl = teacher(scenes, with_cls=True)
                t, tcl = std(t), std_c(tcl)
            else:
                t = std(teacher(scenes))
            p = plan(a, g, B)
            p["side"] = zoom_in_out_sides(g, p["fix"].shape[:-1], a.scene) if a.zoom_in_out else None   # each glimpse's zoom
            perm = torch.roll(torch.arange(B, device=dev), 1)
        dmg = draw_damage(a, g, B, a.vid_frames if clip else a.glimpses)
        box = tbox = None
        if a.cls_boxes:                                    # one square a scene, one side for the batch (module docstring)
            bside = BOX_SIDES[int(torch.randint(0, len(BOX_SIDES), (1,), generator=gb))]
            bx0 = torch.randint(0, (a.scene - bside) // 16 + 1, (B, 2), generator=gb) * 16
            box = torch.cat([bx0, bx0 + bside], 1).to(dev)                              # (B, 4) x0, y0, x1, y1
            if clip:                                       # the box's crop in every trained frame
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
                with torch.no_grad():
                    for f in range(p["W"]):
                        feats, geo = train_gl(frames[:, f], fx(fixv[:, f]), tv[:, f], side=at(sidev, f))
                        C, _ = m.glimpse(C, feats, geo, npass())
                        cls_warm(C, geo)
                for f in range(p["W"], frames.shape[1]):
                    if dmg is not None and f - p["W"] == dmg["at"]:
                        C = damage(m, C, dmg)
                    feats, geo = train_gl(frames[:, f], fx(fixv[:, f]), tv[:, f], side=at(sidev, f))
                    po = [] if every else None
                    C, _ = m.glimpse(C, feats, geo, npass(), pass_out=po)
                    losses.append(look_loss(C, po, tv[:, f]))
                    if a.cls_out:
                        cls_loss(C, geo, tcv[:, f], box, None if box is None else tbox[:, f - p["W"]])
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
        if a.cls_out:                                      # the CLS read-out's loss: the scene's CLS, and the boxes'
            opt_c.zero_grad(set_to_none=True)
            lc = torch.stack(closses).mean()
            lb = torch.stack(blosses).mean() if blosses else None
            lcb = lc if lb is None else lc + lb
            if a.cls_grad:                                 # --cls-grad: it also trains the model
                total = total + a.cls_w * lcb
        if not a.cls_only:
            total.backward()
        if a.cls_out and not a.cls_grad:                   # its inputs were detached: this reaches the read-out only
            lcb.backward()
        trunk = [(n, q) for n, q in m.named_parameters() if not is_cls(n)]                                  # the model without the read-out
        params = [q for _, q in trunk] + enc.trainable()
        logging = (step + 1) % a.log_every == 0 or step == 0      # this step prints a line: its numbers are read only then
        if logging:
            nograd = (sum(q.grad is None for n, q in trunk if n not in ("c0_reg", "c0_cell")),              # without a gradient
                      sum(q.grad is None for q in enc.trainable()))                                       # this step
            gnorm = lambda l: float(torch.norm(torch.stack(l))) if l else 0.0
            gn = {k: gnorm([q.grad.norm() for n, q in m.named_parameters() if n.startswith(pre) and q.grad is not None])
                  for k, pre in (("B", "B."), ("read", "r_"), ("write", "w_"), ("head", "head"))}
            gn["enc"] = gnorm([q.grad.norm() for q in enc.trainable() if q.grad is not None])
        # Any non-finite gradient, in one pass over all of them and one read of the result (the check AMP's GradScaler uses, with a
        # scale of 1, which leaves the gradients as they are); the count of such tensors is read on the steps that print it.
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
        if opt_c is not None:                              # the read-out: its own clipping and step
            cp = [q for q in m.clsr.parameters() if q.grad is not None]
            if logging:
                gn["cls"] = gnorm([q.grad.norm() for q in cp])
            if all(bool(torch.isfinite(q.grad).all()) for q in cp):
                torch.nn.utils.clip_grad_norm_(cp, a.clip)
                opt_c.step()
        step += 1
        recent.append(loss.detach())                       # read at validation (np.mean of floats, as before)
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
            if a.cls_out:                                  # the read-out's optimiser and the CLS statistics (avit.load reads them)
                ck["opt_cls"], ck["cls_stats"] = opt_c.state_dict(), {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in cls_st.items()}
            score = r["cls_g8"] if a.cls_only else r["loss_g8"]   # --cls-only: the model does not change, the read-out does
            if score < best:
                best = score; ck["best"] = best
                torch.save(ck, out / "best.pt")
            torch.save(ck, out / "last.pt")
    (out / "DONE").write_text(f"{step} steps, {time.time() - t0:.0f} s\n")


if __name__ == "__main__":
    main()
