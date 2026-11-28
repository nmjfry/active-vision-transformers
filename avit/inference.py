"""Load a trained model and run it on scenes.

    import avit
    model = avit.load("runs/avit512_s0/best.pt", stats="runs/stats_dinov3_vitb16_crop512.pt")
    scene = avit.scene_from_image("photo.jpg", model.frame)       # (3, 512, 512) uint8
    out = model.run(scene, fixations=[(256, 256), (100, 400)])    # two glimpses
    out["features"]   # (1, 2, 32, 32, 768) float32: the predicted feature map after 1 and after 2 glimpses
    out["canvas"]     # (1, 2, 1040, 768) float32: the canvas after each, 16 register cells then the 32 x 32 cells by rows
    nxt = model.run(next_frame, fixations=[(300, 200)], canvas=out["last"])   # keep the canvas for the next video frame

The example uses a DINOv3 ViT-B/16 model trained in the 512 px frame. In general the features are (B, K, G, G, D): for each
of B scenes and after each of K glimpses, the predicted backbone patch features on the G x G canvas of the frame. The canvas
is the memory of the model.

Loading. Use avit.load with a training checkpoint (best.pt or last.pt) and stats=, the statistics file from the same run. It
also reads a file written by export.py, which contains its own statistics.

Scenes. A scene is (3, S, S) uint8, or (B, 3, S, S) for a batch. The frame of the run (fovea.Frame) sets the side S and the
canvas grid G: 512 px and 32 x 32 for "crop512", 720 px and 45 x 45 for "720". avit.scene_from_image(image, model.frame)
makes a scene from the centre square of an image (avit/data.py).

Fixations. A fixation is (x, y) in px of the scene, with x to the right and y down. Each fixation is one glimpse, so
fixations are (K, 2), or (B, K, 2) for a batch. The canvas is kept from one glimpse to the next. Pass canvas= to continue
from an earlier canvas, such as out["last"] of the previous video frame. model.passes (1 by default) sets the passes per
glimpse.

Outputs. The features are in the feature space of the teacher. standardised=True returns the standardised features that the
loss uses. counts=[...] returns the outputs after those numbers of glimpses only. See Model.run for the rest.

Another frame. load(..., frame="crop512") runs a model in a frame other than the one it was trained in, if both have the
same cell size (16 px). A model trained in the 720 px frame can then run on 512 px scenes with a 32 x 32 canvas. Three
things follow. The RoPE positions of the canvas attention are in units of half the scene, so load scales them by the new
scene side over the training scene side (512 / 720). A cell then keeps the RoPE spacing it was trained with.
rope_rescale=False leaves them unscaled, for comparison. The encoder positions are in 640 px units in every frame and need
no change. The read-out statistics are per position, so stats= must be for the new frame. An inference file made for another
frame (make_bench_folder.py --frame) contains those statistics and the frame name ("run_frame").

Zoom. model.run(..., zoom=z) runs every glimpse at zoom z, the zoom factor from the paper. zoom=[z1, ..., zK] sets one zoom
per glimpse. At z = 2 every box has half its native side, so the glimpse is finer and covers half the field. At z = 0.5 the
boxes are twice as large and cover twice the field. z = 1 is the native glimpse. Fixations stay in px of the scene. The
glimpse is taken from the scene resized to floor(S z) px (fovea.zoom_side). Zooms from 1/4 to 4 are allowed. The models are
trained at zooms from 1/2 to 2. An inference file can store one zoom for every glimpse ("zoom", written by
make_bench_folder.py --zoom). run() uses it when no zoom is given. A file whose "format" is not FORMAT stores the inverse of
the factor, and load inverts it.

Other backbones (avit/backbones.py). The backbone is saved with a run, and load builds that encoder from the weights in the
checkpoint. The features are then in the feature space of that backbone, and model.backbone is its registry entry. stats=
must be the statistics for that backbone. load(..., backbone=NAME) refuses a checkpoint of another backbone.

Token sets (avit/tokensets.py and README, "Running a model"). A glimpse can be a token set instead of the pattern of one
fixation:

    out = model.run(scenes, fixations, case="tile64")          # fixations (B, K, F, 2) or (K, F, 2): F fixations per glimpse
    out = model.run(scenes, fixations, case="dropped", zoom=[1, 2], levels=[tokensets.band(1, 4), tokensets.FULL])
    out = model.run(scenes, fixations, boxes=[[np.array([[x0, y0, side], ...])] * B] * K)   # your own boxes

    case           One of tokensets.CASES: single, separate, dropped, tile64, tile128, budget, random. The first fixation of
                   each glimpse is its reference point, and the encoder positions are relative to it.
    zoom           As above. The token set is laid out in the scene resized by the zoom.
    levels         One level set per fixation (tokensets.band, tokensets.rings), for the cases single, separate and dropped.
                   Give one list for every glimpse, or a list of such lists with one per glimpse.
    seed           The seed of the numpy generator that the cases budget and random draw from.
    boxes          Your own boxes, instead of case, zoom and levels. boxes[k][b] is an (n, 3) array of x0, y0, side in px of
                   the scene, for glimpse k of scene b. Sides are multiples of 16 px and each box is partly inside the
                   scene. fixations are then (B, K, 2), the reference points of the glimpses.
    return_boxes   Adds three outputs. out["boxes"] has, for each glimpse, a list of B (n, 3) float arrays of x0, y0, side
                   in scene px. out["levels"] has the level of each box, 0 to 4. out["tokens"] is (B, K), the token count of
                   each glimpse.

Token sets do not work with STT's learned positions or the ramp, because those positions belong to the pattern boxes.

CLS outputs. A model trained with the CLS read-out (train_canvas.py --cls-out, canvas.ClsReadout) also returns out["cls"],
(B, K, D) float32: the teacher's CLS token of the scene, predicted after each glimpse. The canvas is the same as without the
read-out. Model.box_cls(canvas, boxes) returns the CLS of boxes of the scene from a canvas, for models trained with
--cls-out canvas or both and --cls-boxes. With --cls-acc the read-out keeps its own memory of the glimpses so far. This
memory is stored in out["last"], as two more rows after the cells (split_state, join_state). Passing "last" back as canvas=
therefore continues the canvas and the memory together. out["canvas"] contains the canvases alone. A model with the CLS
state returns out["cls"] in the same way. Its canvas has one more row, the CLS state, which comes first.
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

FORMAT = "avit inference 2"            # inference file format (export.py). In format 2 the zoom is the factor from the paper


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
        cfg = cfg_from_args(args, ck["model"])                          # the weights show if it has position-only terms
        other = self.frame != self.trained_frame
        if other:                                                       # another frame (module docstring)
            t = self.trained_frame
            assert self.frame.cell == t.cell, f"frame {self.frame.name}: cells of {self.frame.cell} px, the run's are {t.cell} px"
            k = self.frame.scene / t.scene if rope_rescale else 1.0
            cfg = dataclasses.replace(cfg, grid=self.frame.grid, rope_scale=cfg.rope_scale * k)
        self.m = FeatCanvas(cfg).to(device).eval()
        self.m.load_state_dict(ck["model"])
        self.enc = Encoder(device, ckpt=ck, fill=fill_of(args), head=not args.get("tok768"), **enc_rope_of(args)).eval()
        if args.get("enc_rope_size_ramp"):                              # the ramp at the step of the checkpoint
            self.enc.backbone.set_rope_ramp(ramp_of(args, ck.get("step")))
        self.glimpser = Glimpser(Fovea(device, fill=fill_of(args), frame=self.frame), self.enc, model=self.m)
        self.passes = passes_of(ck)
        self.zoom = ck.get("zoom")                                      # zoom from the file (module docstring, "Zoom"), or None
        if self.zoom is not None and ck.get("format") != FORMAT:        # an older format stores the inverse of the factor
            self.zoom = 1.0 / float(self.zoom)
        self.sides(self.zoom, 1)
        st = stats if (other and stats is not None) else (ck.get("stats") or stats)
        assert st is not None, "a training checkpoint has no stats: give stats= (the stats.pt the run used)"
        self.std = Standardiser(st, device, backbone=self.backbone.name)
        G2 = self.frame.grid ** 2
        assert self.std.mean.shape[0] == G2, (f"the statistics have {self.std.mean.shape[0]} positions, the {self.frame.name} "
                                              f"frame's canvas {G2}: give stats= of that frame")
        self.cls = self.m.c.cls
        self.cls_out = self.m.c.cls_out                                 # the CLS read-out next to the model (canvas.ClsReadout)
        if self.cls or self.cls_out:                                    # the CLS statistics: mean and std per channel
            assert ck.get("cls_stats") is not None, "a run with a CLS output needs its cls_stats (in its checkpoints)"
            self.cls_std = Standardiser(ck["cls_stats"], device)
        self.glimpser.cls = self.cls_out in ("glimpse", "both")         # the encoder also returns the CLS of each glimpse

    def sides(self, zoom, K):
        """Return the side in px of the resized scene for each of K glimpses (fovea.zoom_side), with None for a native
        glimpse. zoom is None for native glimpses, one number for every glimpse, or K numbers."""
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
        """Make the token sets of K glimpses (module docstring, "Token sets"): a list of K lists of B tokensets.Layout.
        fixations are (B, K, F, 2) with case and (B, K, 2) with boxes, as numpy or a tensor."""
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
        if levels is not None:                                       # a level set is (fill, bits). levels is one list of
            levels = list(levels) if isinstance(levels[0][0], (list, tuple)) else [levels] * K   # them, or one list per glimpse
        rng = np.random.default_rng(seed)
        return [[TS.make_layout(case, fx[b, k], z[k], rng, S, levels=None if levels is None else list(levels[k]))
                 for b in range(B)] for k in range(K)]

    @torch.no_grad()
    def run(self, scenes, fixations, counts=None, canvas=None, return_canvas=True, standardised=False, to_cpu=True, zoom=None,
            case=None, levels=None, boxes=None, seed=0, return_boxes=False):
        """Take K glimpses of each scene and return the predictions.

        scenes         (3, S, S) or (B, 3, S, S) uint8.
        fixations      (K, 2) or (B, K, 2): (x, y) in px of the scene, one glimpse each.
        counts         Return the outputs after these numbers of glimpses only. Default: 1 .. K.
        canvas         A canvas to continue from: out["last"] of an earlier call. Default: the start canvas.
        return_canvas  False leaves out["canvas"] out.
        standardised   True returns the standardised features that the loss uses, not the teacher's own units.
        to_cpu         False keeps the outputs on the model device, with no copy to the CPU after each count.
        zoom           One zoom for every glimpse, or a list of K zooms (module docstring, "Zoom"). None uses the zoom
                       stored in the inference file if there is one, otherwise the native glimpse.
        case, levels, boxes, seed, return_boxes
                       Use token sets as glimpses (module docstring, "Token sets"). fixations are then (B, K, F, 2) with
                       case and (B, K, 2) with boxes.

        Returns a dict:
        "features"     (B, len(counts), G, G, D): the predicted features after each count of glimpses.
        "canvas"       The canvas after each count.
        "last"         The final canvas, on the device. Pass it back as canvas= to continue.
        "counts"       The counts.
        "cls"          (B, len(counts), D): the predicted CLS token after each count, for a model with a CLS output."""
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
                if self.cls_out:                                   # on every glimpse (with cls_acc each one goes into the memory)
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
        if sets and return_boxes:                                      # per glimpse: boxes in scene px, levels and token counts
            out["boxes"] = [[L.boxes.astype(np.float64) * (S / L.Sr) for L in glimpse] for glimpse in lay]
            out["levels"] = [[TS.level_of(L.boxes[:, 2]) for L in glimpse] for glimpse in lay]
            out["tokens"] = torch.tensor([[len(lay[k][b]) for k in range(K)] for b in range(B)])
        if return_canvas:
            out["canvas"] = torch.stack(canv_out, 1)
        if self.cls or self.cls_out:
            out["cls"] = torch.stack(cls_out, 1)
        return out

    def split_state(self, state):
        """Split out["last"] of an earlier run() into (canvas, CLS read-out memory or None). With Cfg.cls_acc, "last" has
        two more rows after the cells, which store the memory (canvas.ClsReadout). A canvas without them starts an empty
        memory."""
        rows = self.m.npre + self.frame.grid ** 2
        if state.shape[1] == rows + 2:
            return state[:, :rows], state[:, rows:, :self.m.c.tdim].float()
        assert state.shape[1] == rows, f"canvas=: {state.shape[1]} rows, this model's canvas has {rows}"
        return state, None

    def join_state(self, C, mem):
        """Return the canvas to give back as "last". A memory of the CLS read-out is added after the cells as two rows, so
        that passing the canvas to the next call also passes the memory."""
        if mem is None:
            return C
        return torch.cat([C, torch.nn.functional.pad(mem.to(C.dtype), (0, C.shape[-1] - mem.shape[-1]))], 1)

    @torch.no_grad()
    def box_cls(self, canvas, boxes, standardised=False, to_cpu=True):
        """Predict the CLS of boxes of the scene from a canvas, for several objects in one canvas. This needs a model
        trained with --cls-out canvas or both and with --cls-boxes (canvas.ClsReadout.boxes).

        canvas   (B, R + G*G, D): out["last"] of run(), or one count of out["canvas"].
        boxes    (n, 4) or (B, n, 4): x0, y0, x1, y1 in scene px.

        Returns (B, n, D) float32: the predicted teacher CLS of the crop of each box, in the teacher's own units unless
        standardised."""
        assert self.cls_out in ("canvas", "both"), "box_cls: a run with --cls-out canvas or both"
        C = self.split_state(torch.as_tensor(canvas).to(self.device))[0]
        bx = torch.as_tensor(boxes).to(self.device).float()
        bx = bx[None].expand(C.shape[0], -1, -1) if bx.dim() == 2 else bx
        q = self.m.predict_box_cls(C, bx).float()
        q = q if standardised else self.cls_std.invert(q)
        return q.cpu() if to_cpu else q


def load(path, device="cuda", stats=None, frame=None, rope_rescale=True, backbone=None):
    """Load a model from a training checkpoint or from an export.

    path           best.pt or last.pt of a run, or a file written by export.py.
    stats          The statistics file from the same run. A training checkpoint needs it.
    frame          The name of another frame with the same cell size to run the model in (module docstring, "Another
                   frame").
    rope_rescale   False leaves the canvas attention positions unscaled in another frame.
    backbone       The backbone you expect (module docstring, "Other backbones"). None accepts the one in the checkpoint."""
    return Model(torch.load(path, map_location="cpu", weights_only=False), device, stats, frame, rope_rescale, backbone)
