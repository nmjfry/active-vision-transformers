"""Validation on held-out SA-V scenes and clips (the numbers in the README).

Still scenes: the first V held-out frames (centre crops), 8 glimpses each at fixed random places (generator seed 4242); the
loss (mean squared error against the standardised DINOv3 features, over all cells and channels) after glimpses 1, 2, 4 and 8,
and after 8 glimpses by the finest foveation level that has covered each cell (0 finest .. 4; 5: never covered).
Clips: the first 12 held-out videos, 8 consecutive frames at 6 fps from a random start (seed 2200), one glimpse per frame at a
fixed random place (seed 2201); the loss with the canvas carried from frame to frame, and with a fresh canvas each frame
(the same glimpse on the start canvas). In the native frames (fovea.py, "Frames") the scenes and clips are those frames'
(load_scene and load_clip with the frame), and the places are drawn over the frame's scene.

Token sets (avit/tokensets.py):
  token_set_losses  the loss after glimpses 1 and n_looks of token sets from the start canvas: for each configuration (case,
                    fixations, zoom factor f) every glimpse of every scene has its own fixations (a generator seeded with seed,
                    the same for every configuration) and layout (a numpy generator seeded with seed + the configuration's
                    index). Validation with --tile: tokensets.VAL_TILE, 2 glimpses; evaluate.py --tiling: tokensets.TEST_CONFIGS,
                    4 glimpses
  level_set_losses  level sets at zoom 1: each scene has 4 places (seed); bands [(lo, hi)]: one glimpse of band [lo, hi] at place 0
                    from the start canvas; seqs {name: [(level set, place)] x 4}: 4 glimpses. Validation with --tile-levels:
                    tokensets.VAL_LEVEL_BANDS and VAL_LEVEL_SEQS; evaluate.py --levels: LEVEL_BANDS and LEVEL_SEQS
"""
from __future__ import annotations

import numpy as np
import torch

from . import data as D
from . import tokensets as TS
from .fovea import FRAMES


def mse(pred, tgt):
    return (pred.float() - tgt).pow(2).mean()


def still_set(sav, teacher, std, n, frame=None):
    """The validation scenes, their standardised targets and their fixed glimpse places."""
    frame = frame or FRAMES["1280"]
    gv = torch.Generator().manual_seed(4242)
    vids = sav.val[:n]
    vs = torch.stack([D.load_scene(sav, i, frame=frame) for i in vids]).cuda()
    return {"scenes": vs, "t": std(teacher(vs)), "fix": torch.randint(0, frame.scene, (len(vids), 8, 2), generator=gv)}


def clip_set(sav, teacher, std, n=12, T=8, step=1, frame=None):
    frame = frame or FRAMES["1280"]
    rng = np.random.default_rng(2200)
    fr = torch.stack([D.load_clip(sav, i, T, step, rng, frame) for i in sav.val[:n]])
    tg = torch.stack([std(teacher(fr[i].cuda())).half().cpu() for i in range(len(fr))])
    fix = torch.randint(0, frame.scene, (len(fr), T, 2), generator=torch.Generator().manual_seed(2201))
    return {"frames": fr, "t": tg, "fix": fix}


@torch.no_grad()
def add_cls_targets(val, clips, teacher, std_c, frame, boxes=True):
    """The CLS read-out's targets (canvas.ClsReadout, train_canvas.py --cls-out) of the validation scenes and clips: the
    teacher's CLS of each scene and of each clip frame, standardised with std_c; with boxes, one fixed 192 px square a scene
    (on the cell grid, generator seed 4243) and the teacher's CLS of its crop."""
    val["tc"], val["cls_std"] = std_c(teacher(val["scenes"], with_cls=True)[1]), std_c
    if boxes:
        x0 = torch.randint(0, (frame.scene - 192) // 16 + 1, (val["scenes"].shape[0], 2), generator=torch.Generator().manual_seed(4243)) * 16
        val["box"] = torch.cat([x0, x0 + 192], 1).cuda()
        val["tbox"] = std_c(teacher.box_cls(val["scenes"], val["box"]))
    if clips is not None:
        clips["tc"] = torch.stack([std_c(teacher(clips["frames"][i].cuda(), with_cls=True)[1]).cpu() for i in range(len(clips["frames"]))])


@torch.no_grad()
def validate(m, glimpser, val, passes):
    """Loss by glimpse count and by the finest level seen, on the still scenes."""
    was_training = m.training
    m.eval()
    V = val["scenes"].shape[0]
    bs = min(16, V)
    by_glimpse = {1: [], 2: [], 4: [], 8: []}
    sharp = {k: [0.0, 0] for k in range(6)}
    cls = {"cls_g1": [], "cls_g8": [], "cls_cos_g1": [], "cls_cos_g8": [], "cls_box_g1": [], "cls_box_g8": []}   # the CLS read-out
    for i in range(0, V, bs):
        sc, t, fx = val["scenes"][i:i + bs], val["t"][i:i + bs], val["fix"][i:i + bs].cuda()
        B = sc.shape[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            C = m.start(B)
            mem = None                                             # the CLS read-out's memory (Cfg.cls_acc; else it stays None)
            best = torch.full((B, m.c.grid * m.c.grid), 5, device="cuda")
            for k in range(8):
                feats, g = glimpser(sc, fx[:, k], t)
                C, _ = m.glimpse(C, feats, g, passes)
                if "tc" in val:
                    q, mem = m.cls_step(C, g, mem)
                err = (m.predict(C).float() - t).pow(2).mean(-1)                      # (B, G2)
                best = torch.minimum(best, glimpser.fov.cell_level(fx[:, k]))
                if k + 1 in by_glimpse:
                    by_glimpse[k + 1].append(float(err.mean()))
                if "tc" in val and k + 1 in (1, 8):                # the CLS read-out: loss, and cosine in the teacher's own units
                    q, tc, inv = q.float(), val["tc"][i:i + bs], val["cls_std"].invert
                    cls[f"cls_g{k + 1}"].append(float((q - tc).pow(2).mean()))
                    cls[f"cls_cos_g{k + 1}"].append(float(torch.nn.functional.cosine_similarity(inv(q), inv(tc), dim=-1).mean()))
                    if "box" in val:
                        qb = m.predict_box_cls(C, val["box"][i:i + bs, None])[:, 0].float()
                        cls[f"cls_box_g{k + 1}"].append(float((qb - val["tbox"][i:i + bs]).pow(2).mean()))
                if k == 7:
                    for lv in range(6):
                        sel = best == lv
                        sharp[lv][0] += float((err * sel).sum()); sharp[lv][1] += int(sel.sum())
    m.train(was_training)
    mean = lambda x: float(np.mean(x)) if len(x) else float("nan")
    return {"loss_g8": mean(by_glimpse[8]), "by_glimpse": {k: mean(v) for k, v in by_glimpse.items()},
            "by_level": {f"level{lv}": (s / n if n else None) for lv, (s, n) in sharp.items()},
            **{k: mean(v) for k, v in cls.items() if v}}


@torch.no_grad()
def validate_clips(m, glimpser, d, passes):
    """The loss on the held-out clips: frame 1, and the mean over frames 2 .. T carried and fresh."""
    was_training = m.training
    m.eval()
    fr, tg, fx = d["frames"].cuda(), d["t"].cuda().float(), d["fix"]
    B, T = fr.shape[:2]
    out = {"carry": [], "fresh": [], "cls_carry": [], "cls_fresh": []}
    tc = d["tc"].cuda().float() if "tc" in d else None                 # the CLS read-out's targets (add_cls_targets)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        C = m.start(B)
        mem = None                                                     # the CLS read-out's memory, carried as the canvas is
        for t in range(T):
            feats, g = glimpser(fr[:, t], fx[:, t].cuda(), tg[:, t])
            C, _ = m.glimpse(C, feats, g, passes)
            out["carry"].append(float((m.predict(C).float() - tg[:, t]).pow(2).mean()))
            F0 = m.start(B)
            F0, _ = m.glimpse(F0, feats, g, passes)
            out["fresh"].append(float((m.predict(F0).float() - tg[:, t]).pow(2).mean()))
            if tc is not None:
                q, mem = m.cls_step(C, g, mem)
                out["cls_carry"].append(float((q.float() - tc[:, t]).pow(2).mean()))
                out["cls_fresh"].append(float((m.cls_step(F0, g, None)[0].float() - tc[:, t]).pow(2).mean()))
    m.train(was_training)
    r = {"frame1": out["fresh"][0], "carry_2_T": float(np.mean(out["carry"][1:])), "fresh_2_T": float(np.mean(out["fresh"][1:])),
         "carry_by_frame": out["carry"], "fresh_by_frame": out["fresh"]}
    if tc is not None:
        r.update({"cls_carry_2_T": float(np.mean(out["cls_carry"][1:])), "cls_fresh_2_T": float(np.mean(out["cls_fresh"][1:]))})
    return r


def log(step, r):
    f = lambda x: "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"
    tl = f"; training loss {f(r['train_loss'])}" if r.get("train_loss") is not None else ""
    print(f"[val {step}] loss after 8 glimpses {f(r['loss_g8'])} (1.0 = predicting the mean){tl}", flush=True)
    print(f"[val {step}] by glimpse " + "  ".join(f"g{k} {f(v)}" for k, v in r["by_glimpse"].items()), flush=True)
    print(f"[val {step}] by finest level seen (0 finest, 5 never covered) " + "  ".join(f"{k} {f(v)}" for k, v in r["by_level"].items()), flush=True)
    if "clips" in r:
        v = r["clips"]
        print(f"[val {step}] clips (12 held-out SA-V videos, 6 fps, 1 glimpse a frame): frame 1 {f(v['frame1'])}; frames 2..8 "
              f"carried {f(v['carry_2_T'])} fresh {f(v['fresh_2_T'])}", flush=True)
    if "cls_g8" in r:                                    # the CLS read-out (train_canvas.py --cls-out)
        v = r.get("clips") or {}
        print(f"[val {step}] cls read-out (1.0 = predicting the mean CLS): after glimpse 1 {f(r['cls_g1'])}, after 8 {f(r['cls_g8'])}; "
              f"cosine to the teacher's CLS {f(r['cls_cos_g1'])}, {f(r['cls_cos_g8'])}"
              + (f"; a 192 px box's CLS {f(r['cls_box_g1'])}, {f(r['cls_box_g8'])}" if "cls_box_g8" in r else "")
              + (f"; clips, frames 2..8 carried {f(v['cls_carry_2_T'])} fresh {f(v['cls_fresh_2_T'])}" if "cls_carry_2_T" in v else ""), flush=True)


@torch.no_grad()
def token_set_losses(m, tg, scenes, target, passes, configs, n_looks=4, seed=4300, bs=16):
    """The loss after glimpses 1 and n_looks of token sets (module docstring). m the canvas model, tg an
    encoder.TokenSetGlimpser, scenes a list of (3, S, S) uint8, target(i0, sc) the standardised targets of scenes i0.. (sc on
    the device). -> {name: {g1, g<n_looks>, tokens (mean), reads (mean reads per pixel)}}."""
    was = m.training
    m.eval()
    res = {}
    S = scenes[0].shape[-1]
    for ci, (case, nf, f) in enumerate(configs):
        rng, gen = np.random.default_rng(seed + ci), torch.Generator().manual_seed(seed)
        out, cnt, rpp = {1: [], n_looks: []}, [], []
        for b0 in range(0, len(scenes), bs):
            sc = torch.stack(scenes[b0:b0 + bs]).cuda()
            B = sc.shape[0]
            t = target(b0, sc)
            fx = torch.randint(0, S, (B, n_looks, 4, 2), generator=gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                C = m.start(B)
                for k in range(n_looks):
                    lay = [TS.make_layout(case, fx[b, k, :nf].numpy(), f, rng, S) for b in range(B)]
                    cnt += [len(L) for L in lay]; rpp += [L.reads_per_pixel() for L in lay]
                    feats, g = tg(sc, None, t, layouts=lay)
                    C, _ = m.glimpse(C, feats, g, passes)
                    if k + 1 in out:
                        out[k + 1] += (m.predict(C).float() - t).pow(2).mean((1, 2)).tolist()
        res[TS.config_name(case, nf, f)] = {**{f"g{k}": float(np.mean(v)) for k, v in out.items()},
                                            "tokens": float(np.mean(cnt)), "reads": float(np.mean(rpp))}
    m.train(was)
    return res


@torch.no_grad()
def level_set_losses(m, tg, scenes, target, passes, bands, seqs, seed=4400, bs=16):
    """Level sets at zoom 1 (module docstring). -> {b<lo><hi>: {g1, tokens}, seq_<name>: {g1 .. g4, tokens (the mean count of
    each glimpse)}}."""
    was = m.training
    m.eval()
    S = scenes[0].shape[-1]
    places = torch.randint(0, S, (len(scenes), 4, 2), generator=torch.Generator().manual_seed(seed)).numpy()
    jobs = [(f"b{lo}{hi}", [(TS.band(lo, hi), 0)]) for lo, hi in bands] + [(f"seq_{k}", v) for k, v in seqs.items()]
    acc = {name: ([[] for _ in seq], [[] for _ in seq]) for name, seq in jobs}
    rng = np.random.default_rng(seed)
    dev = next(m.parameters()).device
    for b0 in range(0, len(scenes), bs):
        sc = torch.stack(scenes[b0:b0 + bs]).to(dev)
        B = sc.shape[0]
        t = target(b0, sc)
        for name, seq in jobs:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                C = m.start(B)
                for k, (spec, i) in enumerate(seq):
                    lay = [TS.make_layout("single", places[b0 + b, i][None], 1.0, rng, S, levels=[spec]) for b in range(B)]
                    acc[name][1][k] += [len(L) for L in lay]
                    feats, g = tg(sc, None, t, layouts=lay)
                    C, _ = m.glimpse(C, feats, g, passes)
                    acc[name][0][k] += (m.predict(C).float() - t).pow(2).mean((1, 2)).tolist()
    m.train(was)
    return {name: {**{f"g{k + 1}": float(np.mean(v)) for k, v in enumerate(acc[name][0])},
                   "tokens": [float(np.mean(v)) for v in acc[name][1]] if len(seq) > 1 else float(np.mean(acc[name][1][0]))}
            for name, seq in jobs}


def log_token_sets(step, r):
    """The validation lines of the token sets."""
    if "token_sets" in r:
        print(f"[val {step}] token sets, loss after glimpses 1 and 2 (mean tokens): " + "  ".join(
            f"{k} {v['g1']:.4f} {v['g2']:.4f} ({v['tokens']:.0f})" for k, v in r["token_sets"].items()), flush=True)
    if "level_sets" in r:
        v = r["level_sets"]
        print(f"[val {step}] level sets, one glimpse of a band (mean tokens): " + "  ".join(
            f"{k} {x['g1']:.4f} ({x['tokens']:.0f})" for k, x in v.items() if k[0] == "b") +
            "; sequences, loss after glimpses 1 to 4: " + "  ".join(
            f"{k[4:]} " + " ".join(f"{x[f'g{i}']:.4f}" for i in range(1, 5)) for k, x in v.items() if k.startswith("seq_")),
            flush=True)
