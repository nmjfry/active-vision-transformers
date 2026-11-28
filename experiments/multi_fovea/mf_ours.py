"""Our model for the multi-fovea experiment, through this repository's avit package (avit.load, Model.run).

    seq     n ordinary glimpses on one canvas (Model.run with fixations (B, K, 2): one fixation's pattern a glimpse), the
            model's native use
    joint   one glimpse of a token set (Model.run(case=...) with fixations (B, 1, F, 2)): avit.tokensets cuts the tokens of
            the set's boxes, every token has its RoPE angles from its centre (relative to the glimpse's first fixation) and
            its side, and the encoder and the canvas model take the glimpse as any other

Both run at 1 pass a glimpse: the models here were trained with one pass a glimpse, and every3_loop_512.pt, which records 3,
is measured at 1. On the GPU the model runs under bfloat16 autocast, as com_glance's benchmark does. The read-out is inverted
to DINOv3's raw feature space with the model's statistics (inside the 512 px file; AVIT_STATS_720 for the 720 px models).
"""
from __future__ import annotations

import numpy as np
import torch

import mf_common as C


class Ours:
    def __init__(self, ckpt, stats=None, device="cuda"):
        C.P.avit()
        import avit
        st = None if stats is None else torch.load(stats, map_location="cpu", weights_only=False)
        self.m = avit.load(str(ckpt), device=device, stats=st)
        self.m.passes = 1                                                   # the measurement rule (module docstring)
        self.S, self.G, self.step, self.dev = self.m.frame.scene, self.m.frame.grid, self.m.step, device
        assert self.G == C.SCENES.get(self.S), f"{ckpt}: a {self.S} px scene with a canvas of {self.G} x {self.G}"

    @torch.no_grad()
    def seq(self, scenes, fix, counts=None):
        """scenes (B, 3, S, S) uint8 on the device; fix (B, K, 2) long: K ordinary glimpses in order on one canvas ->
        {k: (B, G, G, 768) raw features after k glimpses} for k in counts (default K), and the valid tokens of each glimpse
        (B, K): the pattern's tokens whose box has some part in the scene."""
        K = fix.shape[1]
        out = self.m.run(scenes, fix, counts=[K] if counts is None else list(counts), return_canvas=False, to_cpu=False)
        fov = self.m.glimpser.fov
        ntok = torch.stack([fov.valid_host(fix[:, k].cpu()).sum(1) for k in range(K)], 1)
        return {k: out["features"][:, j] for j, k in enumerate(out["counts"])}, ntok

    @torch.no_grad()
    def joint(self, scenes, layouts):
        """One glimpse of a token set per scene from the start canvas -> (B, G, G, 768) raw features. layouts: one
        avit.tokensets.Layout per scene (mf_common.layout), all of one case and one number of fixations. The model makes the
        set from the case and the fixations; its boxes must be the layouts', which are the boxes STT-B is given."""
        fx = np.stack([L.fr for L in layouts])[:, None]                     # (B, 1, F, 2); at zoom 1 fr is in scene px
        out = self.m.run(scenes, fx, case=layouts[0].case, return_canvas=False, return_boxes=True, to_cpu=False)
        for L, bx in zip(layouts, out["boxes"][0]):
            assert L.case == layouts[0].case and np.array_equal(np.asarray(bx).astype(np.int64), L.boxes), \
                f"{L.case}: the model's boxes are not the layout's"
        return out["features"][:, 0]

    @torch.no_grad()
    def readout(self, B=1):
        """The read-out of a start canvas (for its cost alone): (B, G * G, 768), standardised."""
        return self.m.m.predict(self.m.m.start(B))
