"""The released CanViT-B behind the benchmark's model contract (SUBMISSION.md section 2), so its baseline rows come from the same jobs,
scenes, looks, heads and checks as every submitted model (no squash; the CanViT paper squashes its scenes).

Weights: canvit_pytorch's FLAGSHIP (CanViT-B, ImageNet-21k pretraining) from the Hub cache, canvas 32 x 32, glimpses of 128 px, as
bench/job/classification.py runs it. The checkpoint path of the contract is not used. A look is (x, y, side): integer pixels of the
scene and the window side as a share of the scene side, CanViT's viewpoint scale."""
from __future__ import annotations

import torch


class CanViTB:
    def __init__(self, device: str):
        from canvit_core.preprocess import IMAGENET_MEAN, IMAGENET_STD
        from canvit_pytorch.hub import repos
        from canvit_pytorch.model import CanViTForPretraining

        self.repos, self.device = repos, device
        self.net = CanViTForPretraining.from_pretrained(repos.FLAGSHIP).to(device).eval().requires_grad_(False)
        self.grid = repos.RELEASED_CANVAS_GRID_SIZE
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda"))

    @torch.no_grad()
    def run(self, scenes: torch.Tensor, fixations, counts, state=None, return_canvas: bool = False, standardised: bool = False) -> dict:
        """scenes (B, 3, S, S) uint8; fixations (B, K, 3): x, y in pixels and the window side. Reads after each count in counts."""
        from canvit_pytorch.viewpoint import Viewpoint, sample_at_viewpoint

        assert not standardised, "raw features only"
        images = (scenes.to(self.device).float() / 255 - self.mean) / self.std
        side = images.shape[-1]
        looks = torch.as_tensor(fixations).to(self.device, non_blocking=True).float()     # given on the CPU (SUBMISSION.md section 2)
        assert looks.shape[-1] == 3, "a window model needs (x, y, side) looks"
        if state is None:
            state = self.net.canvit.init_state(batch_size=len(images), canvas_grid_size=self.grid)
        features, canvas = [], []
        for g in range(looks.shape[1]):
            centres = torch.stack([looks[:, g, 1] / (side / 2) - 1, looks[:, g, 0] / (side / 2) - 1], -1)     # CanViT: (row, col) in [-1, 1]
            viewpoint = Viewpoint(centers=centres, scales=looks[:, g, 2])
            glimpse = sample_at_viewpoint(spatial=images, viewpoint=viewpoint, glimpse_size_px=self.repos.RELEASED_GLIMPSE_SIZE_PX)
            with self._autocast():
                state = self.net.canvit(glimpse=glimpse, state=state, viewpoint=viewpoint).state
            if g + 1 in counts:
                with self._autocast():
                    standard = self.net.predict_teacher_patches(state.canvas)
                raw = self.net.teacher_patch_standardizer.destandardize(standard.float()).float()
                features.append(raw.view(len(images), self.grid, self.grid, -1))
                if return_canvas:
                    canvas.append(state.canvas.float())
        out = {"features": torch.stack(features, 1), "state": state}
        if return_canvas:
            out["canvas"] = torch.stack(canvas, 1)
        return out


def load(checkpoint: str, device: str = "cuda") -> CanViTB:
    return CanViTB(device)
