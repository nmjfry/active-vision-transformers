"""A CanViT-B that we trained ourselves (a run of baselines/train_canvit.py) behind the benchmark's model contract
(benchmark/SUBMISSION.md, section 2), as the repository's make_canvit_folder.py writes it.

load() reads model/checkpoint.pt (the weights, CanViT's configuration, the canvas grid, the glimpse and scene sides, and the
run's own feature statistics) and builds the model with this folder's copy of CanViT (canvit_5e13a99: m2b3/CanViT at commit
5e13a99, the code the run was trained with, under a package name of its own, so the canvit_pytorch of the Python environment
is neither used nor changed). run() does what train_canvit.Runner does:

- the scene is resized to the model's scene side (512 px; area, as train_canvit.to512, so a 512 px scene is unchanged)
  and normalised with ImageNet's mean and standard deviation;
- a look is (x, y, side): the window centre in integer pixels of the scene and the window side as a share of the scene side
  (CanViT's viewpoint scale). A window that reaches past the scene's edge is moved inside it, its side kept, as
  Runner.glimpse did in training and in its tests; a window inside the scene is not moved;
- the window is resampled to a 128 px glimpse (canvit_pytorch.viewpoint.sample_at_viewpoint) and the canvas updated;
- the features are the patch read-out of the canvas, destandardised with the model's own teacher_patch_standardizer (the
  trainer's raw features, from which it computes its loss: Runner.predict). standardised=True gives them standardised
  with the run's statistics (stats.pt), which is Runner.predict's output.

On CUDA the glimpse and the read-out run under bfloat16 autocast, as the model was trained and tested (and as
the benchmark runs the released CanViT-B); set model.amp = False for float32. The outputs stay on the model's device.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from canvit_5e13a99.canvit_core.config import CanViTConfig  # noqa: E402
from canvit_5e13a99.canvit_pytorch.model.pretraining import CanViTForPretraining  # noqa: E402
from canvit_5e13a99.canvit_pytorch.viewpoint import Viewpoint, sample_at_viewpoint  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CanViTRun:
    def __init__(self, checkpoint, device="cuda"):
        ck = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        self.device = torch.device(device)
        self.grid, self.glimpse_px, self.scene_px = int(ck["canvas_grid"]), int(ck["glimpse_px"]), int(ck["scene_px"])
        self.net = CanViTForPretraining(canvit_config=CanViTConfig(**ck["canvit_config"]), teacher_dim=int(ck["teacher_dim"]),
                                        teacher_patch_grid=self.grid)
        self.net.load_state_dict(ck["model"])                     # strict: every tensor of the run, nothing else
        self.net.to(self.device).eval().requires_grad_(False)
        assert bool(self.net.teacher_patch_standardizer.fitted), "the checkpoint's patch standardiser was never fitted"
        self.registers = self.net.canvit.config.num_canvas_registers
        self.stats_mean = ck["stats"]["mean"].float().to(self.device)     # (grid * grid, 768), the run's stats.pt
        self.stats_std = ck["stats"]["std"].float().to(self.device)
        self.im_mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.im_std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self.amp = self.device.type == "cuda"
        self.run_name, self.step = ck.get("run"), ck.get("step")

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and self.device.type == "cuda")

    def viewpoint(self, looks, side):
        """looks (B, 3): x, y in pixels of the side px scene and the side as a share of it -> CanViT's viewpoint on the model's
        scene, the window moved inside the scene (train_canvit.Runner.glimpse, the same operations in the same order)."""
        S5 = self.scene_px
        f = looks[:, :2] * (S5 / side)                            # x, y in pixels of the model's scene
        sides = looks[:, 2] * S5                                  # the window side in pixels of the model's scene
        cs = torch.stack([(f[:, 1] - sides / 2).clamp(min=0), (f[:, 0] - sides / 2).clamp(min=0)], 1)   # top, left
        cs = torch.minimum(cs, (S5 - sides)[:, None]) + sides[:, None] / 2                              # inside the scene
        return Viewpoint(centers=cs / S5 * 2 - 1, scales=sides / S5)

    def raw(self, state):
        """(B, grid, grid, 768): the read-out destandardised with the model's own statistics (Runner.predict before ours)."""
        with self._autocast():
            pred = self.net.predict_teacher_patches(state.canvas)
        raw = self.net.teacher_patch_standardizer.destandardize(pred.float())
        return raw.view(raw.shape[0], self.grid, self.grid, -1)

    @torch.no_grad()
    def run(self, scenes, fixations, counts, state=None, return_canvas=True, standardised=False):
        """scenes (B, 3, S, S) uint8; fixations (B, K, 3): x, y in integer pixels and the window side as a share of the scene
        side; counts: the sorted numbers of looks to read after. Returns features (B, len(counts), 32, 32, 768), canvas
        (B, len(counts), 16 + 32 * 32, 1024) when return_canvas, and state (CanViT's RecurrentState: canvas and recurrent CLS)."""
        counts = [int(n) for n in counts]
        looks = torch.as_tensor(fixations, device=self.device).float()
        assert looks.dim() == 3 and looks.shape[-1] == 3, f"a window model takes (B, K, 3) looks (x, y, side), not {tuple(looks.shape)}"
        assert counts == sorted(counts) and len(set(counts)) == len(counts) and counts and counts[0] >= 1 \
            and counts[-1] <= looks.shape[1], f"counts {counts}: sorted, distinct, between 1 and {looks.shape[1]}"
        scenes = scenes.to(self.device)
        B, side = scenes.shape[0], int(scenes.shape[-1])
        x = F.interpolate(scenes.float() / 255.0, size=(self.scene_px, self.scene_px), mode="area")
        x = (x - self.im_mean) / self.im_std
        if state is None:
            state = self.net.init_state(batch_size=B, canvas_grid_size=self.grid)
        features, canvas = [], []
        for g in range(counts[-1]):
            vp = self.viewpoint(looks[:, g], side)
            with self._autocast():
                glimpse = sample_at_viewpoint(spatial=x, viewpoint=vp, glimpse_size_px=self.glimpse_px)
                state = self.net(glimpse=glimpse, state=state, viewpoint=vp).state
            if g + 1 in counts:
                raw = self.raw(state)
                if standardised:
                    raw = ((raw.flatten(1, 2) - self.stats_mean) / self.stats_std).view_as(raw)
                features.append(raw)
                if return_canvas:
                    canvas.append(state.canvas.float())
        out = {"features": torch.stack(features, 1), "state": state}
        if return_canvas:
            out["canvas"] = torch.stack(canvas, 1)
        return out


def load(checkpoint, device="cuda"):
    return CanViTRun(checkpoint, device)
