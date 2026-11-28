"""The methods of the single-glimpse object benchmark, each behind a small wrapper (CPU or GPU).

Feature methods (DINOv3-space features, decoded by the shared heads):
  Ours      our model (nyu.ckpt512(), 512 px, 32 x 32, or nyu.ckpt720(), 720 px, 45 x 45), one glimpse at a fixation, at a
            zoom.
  CanViTB   the released CanViT-B (512 px scene, 32 x 32 canvas): one glimpse of side s px of the 512 px scene, box-filtered
            (area) to 128 px, centred on a point and moved inside the scene if it would cross an edge, with its viewpoint;
            its own read-out to DINOv3's features (LayerNorm + Linear, then its per-position standardiser, inverted to
            DINOv3's raw space).
  DINOv3    avit.teacher.Teacher on the whole scene (precomputed by extract_feats.py).
Mask methods (point prompts):
  STT       Segment This Thing B, fixated at the point (its predictor's crop, padding and token validity); the best of its 3
            masks by predicted IoU, mapped back to the scene's pixels (outside its 1280 px field: background).
  SAM       Segment Anything ViT-H, SamPredictor, one positive point, multimask output, the best by predicted IoU (sam.py).

GFLOPs: torch.utils.flop_counter.FlopCounterMode (a multiply-add is 2 FLOPs) with the CPU attention kernel counted as the
counter counts the GPU kernels (CPU_SDPA; as counted() in the teaser viewer's server.py).

The code and weights of the methods are found through the settings of experiments/shared/paths.py: AVIT_RUN_720,
AVIT_STATS_720 and AVIT_MODELS (ours), CANVIT_DIR, STT_DIR, SAM_CKPT and SAM2_DIR; the avit package is this repository's
unless AVIT_CODE names another.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode, sdpa_flop_count

import nyu
import paths  # experiments/shared/paths.py, put on sys.path by nyu

sys.dont_write_bytecode = True
CPU_SDPA = {torch.ops.aten._scaled_dot_product_flash_attention_for_cpu:
            lambda q, k, v, *a, out_shape=None, **kw: sdpa_flop_count(q, k, v)}
IN_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IN_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def counted(fn):
    """fn() and its GFLOPs per top-level module class ("Global": all of it)."""
    with FlopCounterMode(display=False, custom_mapping=CPU_SDPA) as fc:
        out = fn()
    return out, {k: sum(v.values()) / 1e9 for k, v in fc.get_flop_counts().items() if "." not in k}


class Ours:
    """kind "720": the 720 px model (nyu.ckpt720(), 100k steps, 720 px scene, 45 x 45, its stats_t720.pt);
    kind "512": the 512 px model every3_loop_512 (nyu.ckpt512(); frame crop512: a 512 px scene, 32 x 32; self-contained, its
    statistics inside). Either takes any scene of its side: here the NYUv2 square resized to it."""

    def __init__(self, kind="720", device="cpu", passes=None):
        """passes: passes per glimpse; None keeps the file's (3 for every3_loop_512). "ours" in the benchmark is
        every3_loop_512 at 1 pass a glimpse (it was trained with one), so bench.py's ours512 uses passes=1."""
        paths.avit()
        import avit
        if kind == "720":
            st = torch.load(nyu.stats720(), map_location="cpu", weights_only=False)
            self.m = avit.load(str(nyu.ckpt720()), device=device, stats=st)
        else:
            self.m = avit.load(str(nyu.ckpt512()), device=device)
        if passes is not None:
            self.m.passes = int(passes)
        self.S, self.G = self.m.frame.scene, self.m.frame.grid
        assert (self.S, self.G) == {"720": (720, 45), "512": (512, 32)}[kind]

    @torch.no_grad()
    def __call__(self, scene, fix, zoom=1.0):
        """scene (3, S, S) uint8; fix (B, 2) px (x, y) in the scene -> (B, G, G, 768) raw features after one glimpse. zoom:
        the paper's zoom factor, as Model.run takes it (2: boxes of half their side over half the field)."""
        fix = torch.as_tensor(fix).long().view(-1, 1, 2)
        sc = scene[None].expand(fix.shape[0], -1, -1, -1).contiguous()
        o = self.m.run(sc, fix, zoom=None if zoom == 1 else zoom, return_canvas=False)
        return o["features"][:, 0].float()

    def gflops(self, scene, fix, zoom=1.0):
        """GFLOPs of one glimpse at fix (x, y): {"encoder", "pass", "readout", "total"} (the read-out of the whole canvas)."""
        with torch.no_grad():
            _, c = counted(lambda: self(scene, [fix], zoom))
            C = self.m.m.start(1)
            _, r = counted(lambda: self.m.m.predict(C))
        enc, tot, ro = c.get("Encoder", 0.0), c.get("Global", 0.0), r.get("Global", 0.0)
        return {"encoder": enc, "pass": (tot - enc - ro) / self.m.passes, "readout": ro, "total": tot,
                "passes": self.m.passes}


class CanViTB:
    S, G, GL = 512, 32, 128

    def __init__(self, device="cpu"):
        paths.on_path(paths.get("CANVIT_DIR") / "code")
        import canvit_min as CV
        self.CV = CV
        path = paths.get("CANVIT_DIR") / "canvit/model.safetensors"
        sd = CV.read_safetensors(path)
        self.dev = device
        self.cv = CV.load_canvitb(path).to(device).eval()
        self.ro_norm = torch.nn.LayerNorm(1024).to(device)
        with torch.no_grad():
            self.ro_norm.weight.copy_(sd["teacher_patch_readout.norm.weight"])
            self.ro_norm.bias.copy_(sd["teacher_patch_readout.norm.bias"])
        self.ro_w, self.ro_b = sd["teacher_patch_readout.proj.weight"].to(device), sd["teacher_patch_readout.proj.bias"].to(device)
        self.mean = sd["teacher_patch_standardizer.mean"].to(device)
        self.std = sd["teacher_patch_standardizer.var"].to(device).clamp(min=0).sqrt()
        self.R = self.cv.config.num_canvas_registers

    def glimpse(self, s512, cx, cy, side):
        """s512 (B, 3, 512, 512) normalised; cx, cy (B,) px; side int -> glimpse (B, 3, 128, 128), centres (B, 2) (row, col) in
        [-1, 1], scales (B,), and the square's corners (B, 2) x0, y0 (the convention of CanViT's evaluation code)."""
        B = s512.shape[0]
        S = self.S
        x0 = (cx - side / 2).round().clamp(0, S - side).long()
        y0 = (cy - side / 2).round().clamp(0, S - side).long()
        crops = torch.stack([s512[b, :, y0[b]:y0[b] + side, x0[b]:x0[b] + side] for b in range(B)])
        g = crops if side == self.GL else F.interpolate(crops, size=(self.GL, self.GL), mode="area")
        centres = torch.stack([(y0 + side / 2) / S * 2 - 1, (x0 + side / 2) / S * 2 - 1], 1).float()
        return g, centres, torch.full((B,), side / S, device=s512.device), torch.stack([x0, y0], 1)

    @torch.no_grad()
    def __call__(self, scene, cxy, side):
        """scene (3, 512, 512) uint8; cxy (B, 2) px centres in the scene; side: the square's side in px -> (B, 32, 32, 768) raw
        DINOv3-space features after one glimpse, and the squares' corners (B, 2)."""
        cxy = torch.as_tensor(cxy, dtype=torch.float32).view(-1, 2).to(self.dev)
        B = cxy.shape[0]
        x = (scene[None].float().to(self.dev) / 255.0 - IN_MEAN.to(self.dev)) / IN_STD.to(self.dev)
        x = x.expand(B, -1, -1, -1)
        g, centres, scales, corner = self.glimpse(x, cxy[:, 0], cxy[:, 1], side)
        state = self.cv.init_state(batch_size=B, canvas_grid_size=self.G)
        state, _ = self.cv(glimpse=g, state=state, viewpoint=self.CV.Viewpoint(centers=centres, scales=scales))
        return self.readout(state.canvas), corner.cpu()

    @torch.no_grad()
    def seq(self, scene, glimpses):
        """Several glimpses in order on one fresh canvas (an extra row): scene (3, 512, 512) uint8; glimpses: a list
        of (cxy (B, 2) px centres, side px) -> (B, 32, 32, 768) raw DINOv3-space features after the last glimpse (one
        read-out), and each glimpse's corners (B, 2)."""
        B = torch.as_tensor(glimpses[0][0]).view(-1, 2).shape[0]
        x = (scene[None].float().to(self.dev) / 255.0 - IN_MEAN.to(self.dev)) / IN_STD.to(self.dev)
        x = x.expand(B, -1, -1, -1)
        state = self.cv.init_state(batch_size=B, canvas_grid_size=self.G)
        corners = []
        for cxy, side in glimpses:
            cxy = torch.as_tensor(cxy, dtype=torch.float32).view(-1, 2).to(self.dev)
            g, centres, scales, corner = self.glimpse(x, cxy[:, 0], cxy[:, 1], side)
            state, _ = self.cv(glimpse=g, state=state, viewpoint=self.CV.Viewpoint(centers=centres, scales=scales))
            corners.append(corner.cpu())
        return self.readout(state.canvas), corners

    def readout(self, canvas):
        p = self.ro_norm(canvas[:, self.R:].float()) @ self.ro_w.T + self.ro_b
        return (p * self.std + self.mean).view(-1, self.G, self.G, 768).float().cpu()

    def gflops(self, scene, side):
        """{"glimpse", "readout", "total"} for one glimpse (the cost does not depend on where it lands)."""
        with torch.no_grad():
            (_, _), c = counted(lambda: self(scene, [(256, 256)], side))
            st = self.cv.init_state(batch_size=1, canvas_grid_size=self.G)
            _, r = counted(lambda: self.readout(st.canvas))
        return {"glimpse": c["Global"] - r["Global"], "readout": r["Global"], "total": c["Global"]}


class STT:
    def __init__(self, device="cpu", size="b"):
        paths.on_path(paths.get("STT_DIR") / "code")
        import segment_this_thing as stt
        from segment_this_thing.utils import get_centered_crop, get_crop_bounds, get_imagenet_mean, get_imagenet_std
        self.u = (get_centered_crop, get_crop_bounds, get_imagenet_mean, get_imagenet_std)
        self.dev = device
        self.fov = stt.Foveator(token_size=16, strides=[1, 2, 4, 6, 8], grid_sizes=[4, 4, 6, 8, 10]).to(device)
        w = {"b": "stt-b-qbkbmb5qsb4q2.pth", "l": "stt-l-hrcdm1dxzwvxhd.pth"}[size]
        self.model = getattr(stt, f"build_segment_this_thing_{size}")(num_tokens=self.fov.get_num_tokens(), token_size=16)
        self.model.load_state_dict(torch.load(paths.get("STT_DIR") / w, weights_only=True, map_location="cpu"))
        self.model = self.model.to(device).eval()
        self.F = self.fov.get_pattern_bounds_size()          # 1280

    @torch.no_grad()
    def __call__(self, scene_hwc, fix):
        """scene_hwc (S, S, 3) uint8 tensor; fix (x, y) px -> (S, S) float logits of the best mask (by predicted IoU) in the
        scene's pixels (-20 outside STT's field), and the predicted IoUs (3,)."""
        get_centered_crop, get_crop_bounds, mean, std = self.u
        img = scene_hwc.to(self.dev)
        c = torch.tensor([int(fix[0]), int(fix[1])], device=self.dev)
        bounds = get_crop_bounds(c, self.F).to(self.dev)
        crop = get_centered_crop(img, bounds)
        valid = self.fov.get_in_bounds_tokens(torch.tensor(img.shape[1::-1], device=self.dev), bounds).unsqueeze(0)
        fov = self.fov.extract_foveated_image(crop.permute(2, 0, 1))
        x = (fov.unsqueeze(0) - 255.0 * mean(self.dev).view(3, 1, 1)) / (255.0 * std(self.dev).view(3, 1, 1))
        masks, ious = self.model(x, valid)
        masks, ious = masks[0], ious[0]                                   # (3, N, 16, 16), (3,)
        k = int(ious.argmax())
        rec = self.fov.generate_foveated_visualization(masks[k].unsqueeze(1).cpu().float())[0]   # (1280, 1280), crop frame
        S = img.shape[0]
        out = torch.full((S, S), -20.0)
        lx, ly = int(bounds[0, 0]), int(bounds[0, 1])
        xs0, ys0 = max(0, lx), max(0, ly)
        xs1, ys1 = min(S, lx + self.F), min(S, ly + self.F)
        out[ys0:ys1, xs0:xs1] = rec[ys0 - ly:ys1 - ly, xs0 - lx:xs1 - lx]
        return out, ious.cpu()

    def gflops(self, scene_hwc, fix):
        with torch.no_grad():
            _, c = counted(lambda: self(scene_hwc, fix))
        return c["Global"]


class SAM:
    """Segment Anything (the segment_anything package): SamPredictor on the 480 px square (resized inside to 1024 px
    on the long side), one positive point, multimask output, the mask with the highest predicted IoU. ckpt: by default
    SAM_CKPT."""

    def __init__(self, device="cpu", kind="vit_h", ckpt=None):
        from segment_anything import SamPredictor, sam_model_registry
        ckpt = paths.get("SAM_CKPT") if ckpt is None else ckpt
        self.sam = sam_model_registry[kind](checkpoint=str(ckpt)).to(device).eval().requires_grad_(False)
        self.pred = SamPredictor(self.sam)

    @torch.no_grad()
    def set_image(self, img_hwc):
        self.pred.set_image(np.ascontiguousarray(img_hwc))

    @torch.no_grad()
    def __call__(self, pt):
        """pt (x, y) px in the image -> (H, W) bool mask, its predicted IoU, and all 3 scores."""
        masks, scores, _ = self.pred.predict(point_coords=np.array([[pt[0], pt[1]]], dtype=np.float32),
                                             point_labels=np.array([1]), multimask_output=True)
        k = int(np.argmax(scores))
        return masks[k], float(scores[k]), scores

    def gflops(self, img_hwc, pt):
        """{"image_encoder", "prompt_and_decoder", "total"}: the image encoder in full, then one prompt."""
        _, c = counted(lambda: self.set_image(img_hwc))
        _, d = counted(lambda: self(pt))
        return {"image_encoder": c["Global"], "prompt_and_decoder": d["Global"], "total": c["Global"] + d["Global"]}


class SAM2:
    """SAM 2.1 Hiera-tiny (code from the checkout SAM2_DIR, read only, put on sys.path), SAM2ImagePredictor on the 480 px
    square, one positive point, multimask output, the best by predicted IoU. ckpt: by default SAM2_DIR's
    checkpoints/sam2.1_hiera_tiny.pt."""

    def __init__(self, device="cpu", cfg="configs/sam2.1/sam2.1_hiera_t.yaml", ckpt=None):
        code = paths.on_path(paths.get("SAM2_DIR"))
        ckpt = Path(code) / "checkpoints/sam2.1_hiera_tiny.pt" if ckpt is None else ckpt
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.model = build_sam2(cfg, str(ckpt), device=device).eval().requires_grad_(False)
        self.pred = SAM2ImagePredictor(self.model)

    @torch.no_grad()
    def set_image(self, img_hwc):
        self.pred.set_image(np.ascontiguousarray(img_hwc))

    @torch.no_grad()
    def __call__(self, pt):
        masks, scores, _ = self.pred.predict(point_coords=np.array([[pt[0], pt[1]]], dtype=np.float32),
                                             point_labels=np.array([1]), multimask_output=True)
        k = int(np.argmax(scores))
        return masks[k].astype(bool), float(scores[k]), scores

    def gflops(self, img_hwc, pt):
        _, c = counted(lambda: self.set_image(img_hwc))
        _, d = counted(lambda: self(pt))
        return {"image_encoder": c["Global"], "prompt_and_decoder": d["Global"], "total": c["Global"] + d["Global"]}
