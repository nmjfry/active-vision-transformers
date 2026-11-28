"""Run a trained model on scenes.

    import avit
    model = avit.load("runs/avit512_s0/best.pt", stats="runs/stats_crop512.pt")   # a training checkpoint with its statistics,
                                                                                  # or an export (export.py) alone
    scene = avit.scene_from_image("photo.jpg", model.frame)    # (3, 512, 512) uint8: the scene of the run's frame
    out = model.run(scene, fixations=[(256, 256), (100, 400)])
    out["features"]   # (1, 2, 32, 32, 768) float32: DINOv3 ViT-B/16's patch features of the scene, predicted after 1 and after
                      # 2 glimpses (the teacher's raw feature space; standardised=True for the standardised one the loss uses)
    out["canvas"]     # (1, 2, 1040, 768) float32: the 16 register cells, then the 32 x 32 cells row-major
    nxt = model.run(next_frame, fixations=[(300, 200)], canvas=out["last"])   # carry the canvas to the next frame of a video

Fixations are (x, y) in px of the scene, x to the right and y down. Scenes (B, 3, S, S) and fixations (B, K, 2) can be batched.
The canvas is carried from glimpse to glimpse; canvas= continues from an earlier one. model.passes (1 by default) sets the passes a
glimpse. A run's frame (fovea.py, "Frames") decides its scenes: avit.scene_from_image(image, model.frame) makes one (the 512 px
crop 96 px in from the left and top of the image's centre square at 720 px, or that 720 px square), and the features are
(B, K, G, G, D) for the frame's G x G canvas (45 x 45 in the 720 px frame). Without a frame, scene_from_image gives the first
model's 1280 px scene.

Another frame: load(..., frame="crop512") runs a model in a frame other than its own with the same cell size (16 px): a run of
the 720 px frame on 512 px scenes with a 32 x 32 canvas. The canvas attention's RoPE positions are in units of half the scene,
so they are scaled by the new scene over the training scene (512 / 720): a cell then keeps the RoPE spacing it was trained with
(rope_rescale=False leaves them unscaled, for comparison). The encoder's positions are in 640 px units in every frame and need
no change. The read-out's statistics are per position, so stats= must be the new frame's; an inference file made for another
frame (make_bench_folder.py --frame) holds them and its frame ("run_frame").

Zoom (fovea.py, "Zoom"; the paper's zoom factor): model.run(..., zoom=z) runs every glimpse at zoom z, or zoom=[z1, ..., zK]
each glimpse at its own. z = 2 gives boxes of half their native side over half the field (the glimpse sees the scene resized
to floor(S z) px, 2 times enlarged), and z = 0.5 boxes twice as large over twice the field. Fixations stay in px of the scene.
z = 1, or zoom=None with no zoom in the file, is the native glimpse. An inference file may hold one zoom for every glimpse
("zoom"; make_bench_folder.py --zoom), used when run() is given none; a file written before the zoom had the paper's sense
(its "format" is not FORMAT) holds the inverse, and load turns it over. Zooms from 1/4 to 4 are allowed; the models are trained
at zooms 1/2 to 2.

Other backbones (avit/backbones.py): a run records its backbone, and load builds that encoder (its weights are in the
checkpoint); the features are then (B, K, G, G, D) in that model's own feature space, and model.backbone is its entry.
load(..., backbone=NAME) refuses a checkpoint of another backbone; stats= must be the run's backbone's.

Token sets (avit/tokensets.py; README, "Several fixations in one glimpse"). model.run(..., case=CASE) makes each
glimpse a token set in place of one fixation's pattern:
    out = model.run(scenes, fixations, case="tile64")          # fixations (B, K, F, 2) or (K, F, 2): F fixations a glimpse
    out = model.run(scenes, fixations, case="dropped", zoom=[1, 2], levels=[tokensets.band(1, 4), tokensets.FULL])
    out = model.run(scenes, fixations, boxes=[[np.array([[x0, y0, side], ...])] * B] * K)   # explicit boxes
case is one of tokensets.CASES (single, separate, dropped, tile64, tile128, budget, random); the first fixation of each glimpse is
its reference point (the encoder's positions are relative to it). zoom is Model.run's zoom (the token set is laid out in the
scene resized by the zoom, tokensets.py's factor f, by its rule floor(S f + 1e-6)). levels: a level set per fixation (tokensets.band,
tokensets.rings), for single, separate and dropped, the same for every glimpse, or one such list per glimpse. budget and random draw
from a numpy generator seeded with seed. boxes: in place of case, explicit boxes for each glimpse and scene, (n, 3) x0, y0, side in
px of the scene (at zoom 1; sides multiples of 16, each box with some part in the scene), with fixations (B, K, 2) the glimpses'
reference points. return_boxes=True adds out["boxes"] (for each glimpse, a list of B (n, 3) float arrays: x0, y0, side in scene
px), out["levels"] (each box's level 0 to 4) and out["tokens"] (B, K), the tokens of each glimpse. Not for runs with STT's learned
positions or the ramp, whose positions belong to the pattern's boxes.

Runs with the CLS state also return out["cls"], (B, K, D) float32: the teacher's CLS token of the scene, predicted after
each glimpse; their canvas has one more row, the CLS state first. Runs with the CLS read-out (train_canvas.py --cls-out;
canvas.ClsReadout) return out["cls"] the same way, with the canvas as without it; Model.box_cls(canvas, boxes) gives the CLS of
boxes of the scene from a canvas (--cls-out canvas or both, trained with --cls-boxes). With --cls-acc the read-out's memory
of the glimpses so far travels with out["last"], as two more rows after the cells (split_state, join_state), so passing
"last" back as canvas= continues the canvas and the CLS's memory together; out["canvas"] holds the canvases alone.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch

from .backbones import check_same
from .canvas import FeatCanvas, cfg_from_args, check_args, enc_rope_of, fill_of, passes_of, ramp_of
from . import tokensets as TS
from .encoder import Encoder, Glimpser, TokenSetGlimpser
from .fovea import FRAMES, Fovea, frame_of, zoom_side
from .teacher import Standardiser

FORMAT = "avit inference 2"            # an inference file's format (export.py); 2: its zoom has the paper's sense


class Model:
    def __init__(self, ck, device="cuda", stats=None, frame=None, rope_rescale=True, backbone=None):
        self.device = device
        args = ck.get("args") or {}
        check_args(args, "this checkpoint")
        self.backbone = check_same(backbone, args, "this checkpoint")       # its entry (module docstring, "Other backbones")
        self.run_name, self.step = args.get("name") or ck.get("run"), ck.get("step")
        self.trained_frame = frame_of(args)
        name = frame or ck.get("run_frame")
        self.frame = FRAMES[name] if name else self.trained_frame
        cfg = cfg_from_args(args, ck["model"])                          # the weights: a run without position-only terms
        other = self.frame != self.trained_frame
        if other:                                                       # another frame (module docstring)
            t = self.trained_frame
            assert self.frame.cell == t.cell, f"frame {self.frame.name}: cells of {self.frame.cell} px, the run's are {t.cell} px"
            k = self.frame.scene / t.scene if rope_rescale else 1.0
            cfg = dataclasses.replace(cfg, grid=self.frame.grid, rope_scale=cfg.rope_scale * k)
        self.m = FeatCanvas(cfg).to(device).eval()
        self.m.load_state_dict(ck["model"])
        self.enc = Encoder(device, ckpt=ck, fill=fill_of(args), head=not args.get("tok768"), **enc_rope_of(args)).eval()
        if args.get("enc_rope_size_ramp"):                              # the ramp at the checkpoint's step
            self.enc.backbone.set_rope_ramp(ramp_of(args, ck.get("step")))
        self.glimpser = Glimpser(Fovea(device, fill=fill_of(args), frame=self.frame), self.enc, model=self.m)
        self.passes = passes_of(ck)
        self.zoom = ck.get("zoom")                                      # the file's own zoom (module docstring, "Zoom"), or None
        if self.zoom is not None and ck.get("format") != FORMAT:        # a file from before the zoom had the paper's sense
            self.zoom = 1.0 / float(self.zoom)
        self.sides(self.zoom, 1)
        st = stats if (other and stats is not None) else (ck.get("stats") or stats)
        assert st is not None, "a training checkpoint has no stats: give stats= (the stats.pt the run used)"
        self.std = Standardiser(st, device, backbone=self.backbone.name)
        G2 = self.frame.grid ** 2
        assert self.std.mean.shape[0] == G2, (f"the statistics have {self.std.mean.shape[0]} positions, the {self.frame.name} "
                                              f"frame's canvas {G2}: give stats= of that frame")
        self.cls = self.m.c.cls
        self.cls_out = self.m.c.cls_out                                 # the CLS read-out beside the model (canvas.ClsReadout)
        if self.cls or self.cls_out:                                    # the CLS statistics: (768,) mean and std
            assert ck.get("cls_stats") is not None, "a run with a CLS output needs its cls_stats (in its checkpoints)"
            self.cls_std = Standardiser(ck["cls_stats"], device)
        self.glimpser.cls = self.cls_out in ("glimpse", "both")         # the encoder also gives each glimpse's CLS

    def sides(self, zoom, K):
        """Each of K glimpses' resized scene side in px (fovea.py, "Zoom"), None for a native one: zoom None (the file's
        own, else native), one number for every glimpse, or K numbers."""
        if zoom is None:
            return [None] * K
        z = torch.as_tensor(zoom, dtype=torch.float64).flatten().tolist()
        z = z * K if len(z) == 1 else z
        assert len(z) == K, f"zoom: one number, or one per glimpse ({K}), not {len(z)}"
        S = self.frame.scene
        out = []
        for v in z:
            side = zoom_side(S, v)
            assert S // 4 <= side <= 4 * S, f"zoom {v}: the resized scene would be {side} px; allowed {S // 4} to {4 * S}"
            out.append(None if side == S else side)
        return out

    def layouts(self, fixations, case=None, zoom=None, levels=None, boxes=None, seed=0):
        """The token sets of K glimpses (module docstring, "Token sets"): a list of K lists of B tokensets.Layout. fixations
        (B, K, F, 2) numpy or tensor with case, (B, K, 2) with boxes."""
        fx = np.asarray(fixations.cpu() if torch.is_tensor(fixations) else fixations, dtype=np.int64)
        S = self.frame.scene
        B, K = fx.shape[:2]
        if boxes is not None:
            assert case is None and zoom is None and levels is None, "boxes=: in place of case, zoom and levels"
            assert fx.shape[2:] == (2,) and len(boxes) == K and all(len(bk) == B for bk in boxes), \
                "boxes=: fixations (B, K, 2) and boxes a list of K glimpses, each a list of B (n, 3) arrays"
            out = []
            for k in range(K):
                glimpse = []
                for b in range(B):
                    bx = np.asarray(boxes[k][b], dtype=np.int64).reshape(-1, 3)
                    inside = ((np.minimum(bx[:, 0] + bx[:, 2], S) - np.maximum(bx[:, 0], 0)) > 0) & \
                             ((np.minimum(bx[:, 1] + bx[:, 2], S) - np.maximum(bx[:, 1], 0)) > 0)
                    assert len(bx) > 0 and (bx[:, 2] > 0).all() and (bx[:, 2] % 16 == 0).all() and inside.all(), \
                        f"boxes=: glimpse {k}, scene {b}: sides multiples of 16 px, each box with some part in the scene"
                    glimpse.append(TS.Layout(bx, fx[b, k][None], S, 1.0, "boxes"))
                out.append(glimpse)
            return out
        assert case in TS.CASES, f"case: one of {TS.CASES}"
        assert fx.ndim == 4 and fx.shape[3] == 2 and fx.shape[2] >= 1, "case=: fixations (B, K, F, 2)"
        assert fx.min() >= 0 and fx.max() < S, "fixations must be inside the scene"
        z = torch.as_tensor(1.0 if zoom is None else zoom, dtype=torch.float64).flatten().tolist()
        z = z * K if len(z) == 1 else z
        assert len(z) == K and all(0.25 <= v <= 4 for v in z), f"zoom: one number, or one per glimpse ({K}), from 0.25 to 4"
        if levels is not None:                                       # a level set is (fill, bits): a list of them is for
            levels = list(levels) if isinstance(levels[0][0], (list, tuple)) else [levels] * K   # every glimpse, else one per glimpse
        rng = np.random.default_rng(seed)
        return [[TS.make_layout(case, fx[b, k], z[k], rng, S, levels=None if levels is None else list(levels[k]))
                 for b in range(B)] for k in range(K)]

    @torch.no_grad()
    def run(self, scenes, fixations, counts=None, canvas=None, return_canvas=True, standardised=False, to_cpu=True, zoom=None,
            case=None, levels=None, boxes=None, seed=0, return_boxes=False):
        """scenes (3, S, S) or (B, 3, S, S) uint8; fixations (K, 2) or (B, K, 2) px (x, y) in the scene. Returns the
        predicted features (B, len(counts), G, G, 768) after each count of glimpses in counts (default 1 .. K), the
        canvas after each of them, and "last": the final canvas (on the device), to pass back as canvas=. A run with the CLS
        state also returns "cls" (B, len(counts), 768): the predicted CLS token of DINOv3 after each count. to_cpu=False:
        the outputs stay on the model's device (no copy to the CPU after each count; the benchmark's entry, avit_bench.py).
        zoom: every glimpse at this zoom, or a list of K zooms, one per glimpse (module docstring, "Zoom"); None: the
        inference file's own zoom if it has one, else native. case, levels, boxes, seed, return_boxes: glimpses made of token
        sets (module docstring, "Token sets"); then fixations are (B, K, F, 2) with case, (B, K, 2) with boxes."""
        put = (lambda x: x.cpu()) if to_cpu else (lambda x: x)
        sc = torch.as_tensor(scenes)
        sc = sc[None] if sc.dim() == 3 else sc
        sets = case is not None or boxes is not None                  # token sets (module docstring)
        fx = torch.as_tensor(fixations).long()
        fx = fx[None] if fx.dim() == (3 if case is not None else 2) else fx
        B, K = sc.shape[0], fx.shape[1]
        S, G = self.frame.scene, self.frame.grid
        assert sc.shape[1:] == (3, S, S) and sc.dtype == torch.uint8, f"scenes must be (B, 3, {S}, {S}) uint8"
        assert fx.shape[0] == B and int(fx.min()) >= 0 and int(fx.max()) < S, \
            f"fixations must be ({'B, K, F, 2' if case is not None else 'B, K, 2'}) inside the scene"
        counts = list(range(1, K + 1)) if counts is None else sorted(counts)
        assert counts[-1] <= K
        if sets:
            assert levels is None or case is not None, "levels=: with case="
            lay = self.layouts(fx, case, zoom, levels, boxes, seed)
            if not hasattr(self, "token_glimpser"):
                self.token_glimpser = TokenSetGlimpser(self.enc, model=self.m)
                self.token_glimpser.cls = self.glimpser.cls
        else:
            assert levels is None, "levels=: with case="
            sides = self.sides(self.zoom if zoom is None else zoom, K)
        sc, fx = sc.to(self.device), fx.to(self.device)
        feats_out, canv_out, cls_out = [], [], []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            C, mem = (self.m.start(B), None) if canvas is None else self.split_state(canvas.to(self.device))
            for k in range(K):
                if sets:
                    f, g = self.token_glimpser(sc, None, layouts=lay[k])
                else:
                    f, g = self.glimpser(sc, fx[:, k], side=sides[k])
                C, _ = self.m.glimpse(C, f, g, self.passes)
                if self.cls_out:                                   # every glimpse: with cls_acc each goes into the memory
                    q, mem = self.m.cls_step(C, g, mem)
                if k + 1 in counts:
                    p = self.m.predict(C).float()
                    p = p if standardised else self.std.invert(p)
                    feats_out.append(put(p.view(B, G, G, -1)))
                    if self.cls or self.cls_out:
                        q = (self.m.predict_cls(C) if self.cls else q).float()
                        cls_out.append(put(q if standardised else self.cls_std.invert(q)))
                    if return_canvas:
                        canv_out.append(put(C.float()))
        out = {"features": torch.stack(feats_out, 1), "counts": counts, "last": self.join_state(C, mem)}
        if sets and return_boxes:                                      # each glimpse's boxes in scene px, levels and counts
            out["boxes"] = [[L.boxes.astype(np.float64) * (S / L.Sr) for L in glimpse] for glimpse in lay]
            out["levels"] = [[TS.level_of(L.boxes[:, 2]) for L in glimpse] for glimpse in lay]
            out["tokens"] = torch.tensor([[len(lay[k][b]) for k in range(K)] for b in range(B)])
        if return_canvas:
            out["canvas"] = torch.stack(canv_out, 1)
        if self.cls or self.cls_out:
            out["cls"] = torch.stack(cls_out, 1)
        return out

    def split_state(self, state):
        """out["last"] of an earlier run() -> (the canvas, the CLS read-out's memory or None). With Cfg.cls_acc "last" has two
        more rows after the cells, the memory (canvas.ClsReadout, "Accumulating"); a canvas without them starts an empty memory."""
        rows = self.m.npre + self.frame.grid ** 2
        if state.shape[1] == rows + 2:
            return state[:, :rows], state[:, rows:, :self.m.c.tdim].float()
        assert state.shape[1] == rows, f"canvas=: {state.shape[1]} rows, this model's canvas has {rows}"
        return state, None

    def join_state(self, C, mem):
        """The canvas to hand back as "last": with a memory of the CLS read-out, its two rows are put after the cells, so that
        whatever carries the canvas to the next call carries the memory."""
        if mem is None:
            return C
        return torch.cat([C, torch.nn.functional.pad(mem.to(C.dtype), (0, C.shape[-1] - mem.shape[-1]))], 1)

    @torch.no_grad()
    def box_cls(self, canvas, boxes, standardised=False, to_cpu=True):
        """The CLS of boxes of the scene, read from a canvas: for several objects in one canvas (a run with --cls-out canvas or
        both, trained with --cls-boxes; canvas.ClsReadout.boxes). canvas (B, R + G*G, D): out["last"] of run(), or one count of
        out["canvas"]; boxes (n, 4) or (B, n, 4), x0, y0, x1, y1 in scene px. Returns (B, n, D) float32: the teacher's CLS
        of each box's crop as the read-out predicts it, in the teacher's own units unless standardised."""
        assert self.cls_out in ("canvas", "both"), "box_cls: a run with --cls-out canvas or both"
        C = self.split_state(torch.as_tensor(canvas).to(self.device))[0]
        bx = torch.as_tensor(boxes).to(self.device).float()
        bx = bx[None].expand(C.shape[0], -1, -1) if bx.dim() == 2 else bx
        q = self.m.predict_box_cls(C, bx).float()
        q = q if standardised else self.cls_std.invert(q)
        return q.cpu() if to_cpu else q


def load(path, device="cuda", stats=None, frame=None, rope_rescale=True, backbone=None):
    """A model from an export (export.py) or from a training checkpoint (best.pt / last.pt; give stats=, the path
    of the stats.pt its run used). frame: run it in another frame of the same cell size (module docstring). backbone: the
    backbone the caller expects (module docstring, "Other backbones"); None: the checkpoint's own."""
    return Model(torch.load(path, map_location="cpu", weights_only=False), device, stats, frame, rope_rescale, backbone)
