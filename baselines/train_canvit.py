#!/usr/bin/env python3
"""Train the CanViT-B baseline: CanViT's own model, unchanged, trained as aViT is.

The baseline answers one question: how does CanViT do when it is trained on the same data, with the same fixations, schedule
and loss as aViT? The model is CanViT's own code (canvit_5e13a99/ beside this file: m2b3/CanViT at commit 5e13a99, MIT; see
its NOTICE). What follows aViT's trainer (train_canvas.py):

  data      SA-V's training frames in the 512 px crop frame (avit/data.py; prepare_sav.py makes the folder), half the steps
            clips and half still scenes;
            a clip: 0 to --vid-warm frames without gradients (the canvas carried in), then --vid-frames trained frames, one
            glimpse a frame;
            a still scene: 0 to --warm-max glimpses without gradients, then --glimpses trained glimpses (train_canvas.plan: a
            glimpse stays at the last place with probability --p-stay; no repeats, returns or scene cuts).
  places    each glimpse is centred on the random fixation aViT's trainer would draw for it, moved inside the scene if it
            would cross the edge; its side is drawn from CanViT's own distribution (its random_viewpoints: a share s of the
            scene side on [0.05, 1] with density proportional to 1 - s, mean 0.37), so its inputs are as in its own training.
  loss      aViT's only: the squared error of the standardised patch map (DINOv3 ViT-B/16 on the scene at 512 px, the
            statistics of --stats) after every trained glimpse, the mean over them; gradients through every trained glimpse
            of the clip or scene. CanViT's CLS head stays in the model and is not trained.
  schedule  AdamW (betas 0.9 and 0.95, weight decay --wd), --warmup warm-up steps, then a cosine down to a tenth of the
            peak; gradients clipped to norm 1. Autocast's weight cache is off, as in train_canvas.py.

  --init dv3       CanViT-B with its backbone from DINOv3 ViT-B/16 (from_dinov3: the patch embedding and the 12 blocks, the
                   recurrent CLS token from DINOv3's CLS token, 4 of the 5 backbone registers from DINOv3's 4; the canvas
                   reads' output maps start at 0, so the backbone starts as DINOv3). Its patch standardiser is set from
                   --stats. The backbone trains at --lr-backbone (5e-5), the rest at --lr (4e-4, CanViT-B's peak rate).
  --init released  the released CanViT-B (canvitb16-add-vpe-pretrain-g128px-s512px-in21k-dv3b16: trained with DINOv3 ViT-B/16
                   as its teacher, 512 px scenes, 128 px glimpses), fine-tuned; --released is its model.safetensors. Its own
                   standardiser is kept, and its prediction is put into the run's standardised space for the loss
                   (destandardised with its statistics, standardised with the run's), so at step 0 it is exactly the released
                   model. The backbone trains at 2e-5 (the rate of aViT's encoder), the rest at 1e-4.

Validation every --val-every steps: the held-out scenes at fixed places (seed 4242) and fixed CanViT sides (seed 4243), the
loss after glimpses 1, 2, 4 and 8; and 12 held-out clips, one glimpse a frame, with the canvas carried, with a fresh canvas
each frame, and with a glimpse on every second frame only. best.pt is the checkpoint with the lowest loss after 8 glimpses.
Resubmitting resumes from <out>/last.pt; a finished run writes <out>/DONE. The first run fits the statistics on
--fit-stats-if-missing training scenes when the --stats file does not exist yet (the same file as an aViT run of the frame).

The defaults are the paper's baseline runs: 100,000 steps at batch 32.

    python baselines/train_canvit.py --name canvit512_dv3_s0 --init dv3 --data $SAV --weights $DV3 \
        --stats runs/stats_dinov3_vitb16_crop512.pt
    python baselines/train_canvit.py --name canvit512_rel_s0 --init released --released $CANVIT/model.safetensors \
        --data $SAV --weights $DV3 --stats runs/stats_dinov3_vitb16_crop512.pt
(SAV: the folder of SA-V's frames with index_train.json; DV3: DINOv3 ViT-B/16's folder with config.json and model.safetensors;
CANVIT: the folder of the released CanViT-B. make_canvit_folder.py hands a run's checkpoint to the benchmark.)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                    # the repository: avit, train_canvas.py, fit_stats.py
sys.path.insert(0, str(HERE / "canvit_5e13a99"))        # CanViT's code, before any canvit installed in the environment
import canvit_pytorch  # noqa: E402
from canvit_core.config import CanViTConfig  # noqa: E402
from canvit_pytorch.model.pretraining import CanViTForPretraining  # noqa: E402
from canvit_pytorch.viewpoint import Viewpoint, sample_at_viewpoint  # noqa: E402

from avit import data as D  # noqa: E402
from avit import dinov3  # noqa: E402
from avit import validate as V  # noqa: E402
from avit.fovea import FRAMES, STRIDES  # noqa: E402
from avit.teacher import IN_MEAN, IN_STD, Teacher  # noqa: E402
from fit_stats import fit as fit_stats  # noqa: E402
from train_canvas import plan  # noqa: E402

assert Path(canvit_pytorch.__file__).resolve().is_relative_to(HERE), "canvit_pytorch must be the copy in canvit_5e13a99/"

FRAME = FRAMES["crop512"]            # the scene: the 512 px crop of the frame's 720 px square; a 32 x 32 target
S5, GL, MIN_SCALE = 512, 128, 0.05   # CanViT's scene and glimpse sides in px; its smallest glimpse, as a share of the scene
RECIPE = "CanViT-B (m2b3/CanViT 5e13a99, unchanged) with aViT's video schedule, places and loss"


def draw_sides(shape, gen):
    """CanViT's random_viewpoints scale: A ~ U(0, (1 - 0.05)^2), s = 1 - sqrt(A); the side in px of the 512 px scene."""
    a = torch.rand(shape, generator=gen) * (1 - MIN_SCALE) ** 2
    return (1 - a.sqrt()) * S5


def to512(scenes_u8):
    """The scene as CanViT sees it: at 512 px (area averages), ImageNet-normalised."""
    x = F.interpolate(scenes_u8.float() / 255.0, size=(S5, S5), mode="area")
    return (x - IN_MEAN.to(x.device)) / IN_STD.to(x.device)


class Teacher512:
    """DINOv3 ViT-B/16 on the scene at 512 px: the normalised pixels (CanViT's input), and DINOv3's raw patch and CLS features."""

    def __init__(self, folder, dev):
        self.t = Teacher(folder, dev, FRAME)
        self.IM, self.IS = IN_MEAN.to(dev), IN_STD.to(dev)

    @torch.no_grad()
    def __call__(self, scenes_u8):
        x = F.interpolate(scenes_u8.float() / 255.0, size=(S5, S5), mode="area")
        x = (x - self.IM) / self.IS
        p, c = [], []
        for i in range(0, x.shape[0], 16):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = self.t.net(x[i:i + 16])
            p.append(o["patch"].float()); c.append(o["cls"].float())
        return x, torch.cat(p), torch.cat(c)


@torch.no_grad()
def from_dinov3(cv, net):
    """Copy DINOv3 ViT-B/16's weights into CanViT's backbone (module docstring, --init dv3)."""
    bb, e = cv.backbone, net.embeddings
    bb.patch_embed.proj.weight.copy_(e.patch_embeddings.weight); bb.patch_embed.proj.bias.copy_(e.patch_embeddings.bias)
    assert len(bb.blocks) == len(net.layer)
    for blk, L in zip(bb.blocks, net.layer):
        a = L.attention
        blk.norm1.load_state_dict(L.norm1.state_dict()); blk.norm2.load_state_dict(L.norm2.state_dict())
        blk.attn.qkv.weight.copy_(torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]))
        kb = a.k_proj.bias if a.k_proj.bias is not None else torch.zeros_like(a.q_proj.bias)
        blk.attn.qkv.bias.copy_(torch.cat([a.q_proj.bias, kb, a.v_proj.bias]))
        blk.attn.proj.load_state_dict(a.o_proj.state_dict())
        blk.ls1.gamma.copy_(L.layer_scale1.lambda1); blk.ls2.gamma.copy_(L.layer_scale2.lambda1)
        blk.mlp.fc1.load_state_dict(L.mlp.up_proj.state_dict()); blk.mlp.fc2.load_state_dict(L.mlp.down_proj.state_dict())
    cv.init_recurrent_cls.copy_(e.cls_token)
    n = e.register_tokens.shape[1]
    cv.backbone_registers[:, :n].copy_(e.register_tokens)
    for r in cv.canvas_reads:                              # the backbone starts as DINOv3: the reads add nothing at first
        torch.nn.init.zeros_(r.o_map.weight); torch.nn.init.zeros_(r.o_map.bias)


class Runner:
    """CanViT at aViT's places and in aViT's loss space: start, a glimpse at a fixation, predict (the run's standardised map)."""

    def __init__(self, model, st):
        self.m, self.st = model, st
        self.R = model.canvit.config.num_canvas_registers

    def start(self, B):
        return self.m.init_state(batch_size=B, canvas_grid_size=FRAME.grid)

    def glimpse(self, state, x512, fix, side):
        """x512 (B, 3, 512, 512); fix (B, 2) x, y in px of the scene; side (B,) px of the 512 px scene."""
        f = fix.float().cpu() * (S5 / FRAME.scene)
        sides = side.float().cpu()
        cs = torch.stack([(f[:, 1] - sides / 2).clamp(min=0), (f[:, 0] - sides / 2).clamp(min=0)], 1)   # top, left
        cs = torch.minimum(cs, (S5 - sides)[:, None]) + sides[:, None] / 2                              # inside the scene
        vp = Viewpoint(centers=(cs / S5 * 2 - 1).to(x512.device), scales=(sides / S5).to(x512.device))
        g = sample_at_viewpoint(spatial=x512, viewpoint=vp, glimpse_size_px=GL)
        return self.m(glimpse=g, state=state, viewpoint=vp).state

    def predict(self, state):
        """(B, 1024, 768) in the run's standardised space (the model's own standardiser undone, then the run's)."""
        pred = self.m.predict_teacher_patches(state.canvas)
        raw = self.m.teacher_patch_standardizer.destandardize(pred.float())
        return (raw - self.st["mean"]) / self.st["std"]


def load_stats(path, dev):
    """The run's statistics: mean and std per position and channel, float32, (G * G, 768)."""
    st = torch.load(path, map_location=dev)
    G2 = FRAME.grid ** 2
    out = {k: (v.float() if v.dim() == 2 else v.float().expand(G2, -1)).contiguous() for k, v in st.items() if k in ("mean", "std")}
    assert set(out) == {"mean", "std"} and out["mean"].shape == (G2, 768), f"{path}: needs mean and std of {G2} positions x 768"
    return out


def build(init, released, st, dev, teacher_net=None):
    """CanViT-B for the 32 x 32 target: from DINOv3 (the run's statistics in its standardiser) or the released weights (its
    own standardiser)."""
    model = CanViTForPretraining(canvit_config=CanViTConfig(), teacher_dim=768, teacher_patch_grid=FRAME.grid).to(dev)
    if init == "released":
        sd = dinov3.read_safetensors(Path(released))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"released weights {released}: {len(sd)} tensors; missing {missing}; unexpected {unexpected}", flush=True)
        assert not unexpected and not [k for k in missing if "standardizer" not in k], (missing, unexpected)
        assert bool(model.teacher_patch_standardizer.fitted), "the released checkpoint has no fitted patch standardiser"
    else:
        ps = model.teacher_patch_standardizer
        ps.mean.copy_(st["mean"]); ps.var.copy_((st["std"].square() - ps.eps).clamp(min=0)); ps.fitted.fill_(True)
        from_dinov3(model.canvit, teacher_net)
    return model


@torch.no_grad()
def validate_clips(Rn, frames, tg, fx, seed=2202):
    """Held-out clips, one glimpse a frame at fx: the canvas carried, a fresh canvas each frame, and (alt_unseen) a glimpse on
    frames 1, 3, 5, .. only, scored on frames 2, 4, 6, ..; the mean loss over frames 2 .. T. CanViT's sides come from a fixed
    seed, the same for every model."""
    res = {"carried": [], "fresh": [], "alt_unseen": []}
    sd_all = draw_sides(tuple(fx.shape[:2]), torch.Generator().manual_seed(seed))
    for b0 in range(0, frames.shape[0], 8):
        fr, tt, xx = frames[b0:b0 + 8].to("cuda"), tg[b0:b0 + 8].to("cuda").float(), fx[b0:b0 + 8]
        sd = sd_all[b0:b0 + 8]
        B, T = fr.shape[:2]
        start = Rn.start(B)
        S = {k: start for k in res}
        for t in range(T):
            x = to512(fr[:, t])
            for k in res:
                if k == "alt_unseen" and t % 2 == 1:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        p = Rn.predict(S[k])
                    res[k] += (p.float() - tt[:, t]).pow(2).mean((1, 2)).tolist()
                    continue
                if k == "fresh":
                    S[k] = start
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    S[k] = Rn.glimpse(S[k], x, xx[:, t], sd[:, t])
                    p = Rn.predict(S[k])
                if t > 0 and k != "alt_unseen":
                    res[k] += (p.float() - tt[:, t]).pow(2).mean((1, 2)).tolist()
    return {k: float(np.mean(v)) for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--data", required=True, help="SA-V frames: the folder with index_train.json")
    ap.add_argument("--weights", required=True, help="DINOv3 ViT-B/16's folder (config.json, model.safetensors): the teacher, "
                    "and with --init dv3 the backbone's start")
    ap.add_argument("--stats", required=True, help="the standardisation statistics of DINOv3 in the 512 px crop frame "
                    "(fit_stats.py; the file an aViT run of that frame uses)")
    ap.add_argument("--fit-stats-if-missing", type=int, default=2048, help="fit --stats on this many training scenes first, "
                    "when the file does not exist yet (0: never)")
    ap.add_argument("--init", choices=["dv3", "released"], default="dv3", help="the start (module docstring)")
    ap.add_argument("--released", default="", help="with --init released: the released CanViT-B's model.safetensors")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.0, help="the parts other than the backbone (0: 4e-4 with dv3, 1e-4 released)")
    ap.add_argument("--lr-backbone", type=float, default=0.0, help="the backbone (0: 5e-5 with dv3, 2e-5 released)")
    ap.add_argument("--wd", type=float, default=1e-4, help="AdamW weight decay (CanViT's)")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--video-mix", type=float, default=0.5, help="the share of steps that train on a clip")
    ap.add_argument("--vid-frames", type=int, default=6)
    ap.add_argument("--vid-warm", type=int, default=4)
    ap.add_argument("--vid-steps", default="0,1,2", help="frame steps of the clips at 6 fps (0: a still frame repeated)")
    ap.add_argument("--vid-p", default="0.2,0.4,0.4", help="their probabilities")
    ap.add_argument("--glimpses", type=int, default=8, help="trained glimpses of a still scene")
    ap.add_argument("--warm-max", type=int, default=8, help="at most this many glimpses without gradients before them")
    ap.add_argument("--p-stay", type=float, default=0.3)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-scenes", type=int, default=64)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.lr = a.lr or (4e-4 if a.init == "dv3" else 1e-4)
    a.lr_backbone = a.lr_backbone or (5e-5 if a.init == "dv3" else 2e-5)
    assert a.init != "released" or Path(a.released).is_file(), "--init released: give --released, the released CanViT-B's model.safetensors"
    dev = "cuda"
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_autocast_cache_enabled(False)              # every autocast block made from here on has no cache: otherwise the
    a.no_ac_cache = True                                 # warm-up glimpses leave weights without gradients for the trained ones
    sav = D.SAV(a.data)
    teacher = Teacher512(a.weights, dev)
    if a.fit_stats_if_missing and not Path(a.stats).exists():      # the first job of a run
        fit_stats(sav, teacher.t, a.fit_stats_if_missing, a.workers, a.stats, FRAME)
    st = load_stats(a.stats, dev)
    model = build(a.init, a.released, st, dev, teacher.t.net)
    Rn = Runner(model, st)
    std_p = lambda p: (p - st["mean"]) / st["std"]  # noqa: E731
    # validation: held-out scenes at fixed places and sides; held-out clips
    vs = torch.stack([D.load_scene(sav, i, frame=FRAME) for i in sav.val[:a.val_scenes]])
    vfix = torch.randint(0, FRAME.scene, (len(vs), 8, 2), generator=torch.Generator().manual_seed(4242))
    vsd = draw_sides((len(vs), 8), torch.Generator().manual_seed(4243))
    vt = torch.cat([std_p(teacher(vs[i:i + 16].to(dev))[1]).cpu() for i in range(0, len(vs), 16)])
    rval = V.clip_set(sav, lambda fr: teacher(fr)[1], std_p, frame=FRAME)

    out = Path(a.out_root) / a.name
    out.mkdir(parents=True, exist_ok=True)
    a.scene, a.strides, a.data_kind = FRAME.scene, list(STRIDES), "sav"          # the run's record (make_canvit_folder.py
    a.canvas_grid, a.teach_px, a.crop, a.cvt_scene = FRAME.grid, FRAME.teach_px, FRAME.crop, S5   # reads it)
    a.recipe = RECIPE
    json.dump(vars(a), open(out / "args.json", "w"), indent=1)
    bb = set(id(q) for q in model.canvit.backbone.parameters())
    tr = [q for q in model.parameters() if q.requires_grad]
    groups = [{"params": [q for q in tr if id(q) not in bb], "lr": a.lr, "base": a.lr, "name": "rest"},
              {"params": [q for q in tr if id(q) in bb], "lr": a.lr_backbone, "base": a.lr_backbone, "name": "backbone"}]
    opt = torch.optim.AdamW(groups, weight_decay=a.wd, betas=(0.9, 0.95))
    cosine = lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))  # noqa: E731
    step, best = 0, float("inf")
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        ca = ck.get("args") or {}
        same = {k: (ca.get(k), getattr(a, k)) for k in ("scene", "canvas_grid", "teach_px", "crop", "cvt_scene", "init")}
        assert all(x == y for x, y in same.values()), f"{out}/last.pt was made with other settings: {same}"
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step, best = ck["step"], ck["best"]
        print(f"resumed {out}/last.pt at step {step}", flush=True)
    itc = iter(D.loader(D.Clips(sav, sav.train, a.seed * 100 + step, a.vid_warm + a.vid_frames,
                                [int(x) for x in a.vid_steps.split(",")], [float(x) for x in a.vid_p.split(",")], FRAME),
                        a.batch, a.workers, 2))
    its = iter(D.loader(D.Scenes(sav, sav.train, a.seed * 100 + step + 7, FRAME), a.batch, a.workers, 4))
    g = torch.Generator().manual_seed(a.seed * 7919 + step)
    pa = SimpleNamespace(scene=FRAME.scene, warm_max=a.warm_max, glimpses=a.glimpses, p_stay=a.p_stay, p_return=0.0,
                         rep_max=0, p_rep=0.0, p_cut=0.0)                       # train_canvas.plan without repeats, returns or cuts
    params = [q for gr in opt.param_groups for q in gr["params"]]
    model.train()
    t0, n0, recent, nclip = time.time(), step, [], 0

    def run(x, fix, sides, W, n):
        """W glimpses without gradients, then n trained ones; x (B, F, 3, 512, 512); the mean of the trained glimpses' losses."""
        s = Rn.start(x.shape[0])
        if W:
            with torch.no_grad():
                for k in range(W):
                    s = Rn.glimpse(s, x[:, k], fix[:, k], sides[:, k])
            s = s.detach()
        ls = []
        for k in range(W, W + n):
            s = Rn.glimpse(s, x[:, k], fix[:, k], sides[:, k])
            ls.append((Rn.predict(s) - tgt[:, k]).pow(2).mean())
        return torch.stack(ls).mean()

    while step < a.steps:
        clip = float(torch.rand(1, generator=g)) < a.video_mix
        if clip:                                           # a clip: warm-up frames, then trained frames, one glimpse each
            frames = next(itc).to(dev, non_blocking=True)
            B = frames.shape[0]
            Wv = int(torch.randint(0, a.vid_warm + 1, (1,), generator=g))
            Fn = Wv + a.vid_frames
            frames = frames[:, :Fn]
            x, pt, _ = teacher(frames.flatten(0, 1))
            x, tgt = x.view(B, Fn, 3, S5, S5), std_p(pt).view(B, Fn, -1, 768)
            fix = torch.randint(0, FRAME.scene, (B, Fn, 2), generator=g)
            W, n = Wv, a.vid_frames
        else:                                              # a still scene: warm-up glimpses, then trained glimpses
            scenes = next(its).to(dev, non_blocking=True)
            B = scenes.shape[0]
            p = plan(pa, g, B)
            W, n = p["W"], a.glimpses
            x1, pt, _ = teacher(scenes)
            x = x1[:, None].expand(B, W + n, 3, S5, S5)
            tgt = std_p(pt)[:, None].expand(B, W + n, -1, 768)
            fix = p["fix"]
        sides = draw_sides((B, W + n), g)
        for gr in opt.param_groups:
            gr["lr"] = gr["base"] * min(1.0, (step + 1) / a.warmup) * cosine(step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = run(x, fix, sides, W, n)
        loss.backward()
        nograd = sum(q.grad is None for q in params)      # trained parameters without a gradient this step
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        nclip += int(clip)
        recent.append(float(loss.detach()))
        if step % a.log_every == 0 or step == 1:
            k = len(recent)
            print(f"step {step} loss {np.mean(recent):.4f} | clips {nclip}/{k} | warm {W} nograd {nograd} | grad {float(gn):.3f} | "
                  f"{(time.time() - t0) / (step - n0):.3f} s/step | mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB | "
                  f"lr {opt.param_groups[0]['lr']:.2e}", flush=True)
            recent, nclip = [], 0
        if step % a.val_every == 0 or step == a.steps:
            model.eval()
            tot = torch.zeros(8)
            with torch.no_grad():
                for i in range(0, len(vs), 16):
                    sc = vs[i:i + 16].to(dev)
                    xv = to512(sc)
                    s = Rn.start(sc.shape[0])
                    for k in range(8):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            s = Rn.glimpse(s, xv, vfix[i:i + 16, k], vsd[i:i + 16, k])
                            pr = Rn.predict(s)
                        tot[k] += float((pr.float() - vt[i:i + 16].to(dev)).pow(2).mean((1, 2)).sum())
            by = (tot / len(vs)).tolist()
            v = validate_clips(Rn, rval["frames"], rval["t"], rval["fix"])
            r = {"step": step, "loss_g8": by[7], "by_glimpse": by, "clips": v}
            print(f"[val {step}] loss after 8 glimpses {by[7]:.4f}  (1.0 = predicting the mean; aViT's places, CanViT's glimpse sides)", flush=True)
            print(f"[val {step}] by glimpse " + "  ".join(f"g{k} {by[k - 1]:.4f}" for k in (1, 2, 4, 8)), flush=True)
            print(f"[val {step}] clips (12 held-out SA-V videos, 6 fps, 1 glimpse a frame): frames 2..8 carried "
                  f"{v['carried']:.4f} fresh {v['fresh']:.4f}; glimpses on frames 1, 3, 5, 7 only, frames 2, 4, 6, 8 "
                  f"(unseen) {v['alt_unseen']:.4f}", flush=True)
            model.train()
            with open(out / "metrics.jsonl", "a") as fh:
                fh.write(json.dumps(r) + "\n")
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "args": vars(a)}
            if by[7] < best:
                best = ck["best"] = by[7]
                torch.save(ck, out / "best.pt")
            torch.save(ck, out / "last.pt")
    (out / "DONE").write_text(f"{step} steps\n")


if __name__ == "__main__":
    main()
