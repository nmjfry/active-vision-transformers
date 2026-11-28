"""Depth on NYUv2 (DINOv3 paper, arXiv 2508.10104, App. D.2, with the numbers of its config-nyu.yaml): a linear layer after a trained
BatchNorm reads 256 depth bins per cell, depth is their weighted sum at the output grid, then bilinear to the truth's size. AdamW, 38,400
steps with 12,800 of warm-up, total batch 16, gradient clip 35, the scale-invariant loss with 100 warm-up steps, DINOv3's augmentation with
square crops of 416 x 416 (the paper's are 416 x 544). The sweep of the paper runs in parallel: learning rates 1e-4, 3e-4, 1e-3 and weight
decays 1e-4, 1e-3. RMSE is per image on the Eigen crop, with left-right flip averaging, then the mean.

The head's BatchNorm is scored with precise statistics (precise_batchnorm): after training, its running mean and variance are set to the
plain average over the maps of PRECISE_BN_BATCHES fixed training batches, for every member of the sweep before one is chosen. Training
updates them with momentum 0.1 once per map, and a batch gives up to 16 maps of the same 16 images, so at the end of training they rest
on the last batch or two; scored that way, the same trained weights moved by 0.013-0.041 RMSE (one standard deviation) from one such
ending to another, as much as two runs of the whole job differed.

The scene is the centre square of each 640 x 480 frame, 480 x 480, resized to the model's scene (the paper takes the whole
frame). Depth is scored on that square only: the Eigen crop's rows 45:471, and every column of the square, which lies inside the crop's.

The model's own head is trained on its output over the model's own training episodes (the glimpse count and look policy its record
declares: train_episode, policies.draw_episodes), read after every graded glimpse, and selected on fixed episodes of the same kind; every
score comes from it. The teacher's head, on DINOv3 features at 512 px, is trained once and kept: it scores the teacher's own row and
pages, and extracted outputs (section 1).

A native-aspect model (record "scene_aspect": "native", Adapter.whole) gets the whole frame of nyu_whole at its own aspect instead (640 x 480
-> 960 x 720 at a 720 px short side, 45 x 60 cells), not squashed; its teacher reads the frame at the same size (bilinear), and the kept
teacher head scores the teacher's row on it. A teacher head trained in such a run is never kept for the other models. The model's own head
still trains on square crops, as every model's does."""
from __future__ import annotations

import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import colors, policies, teachers
from . import episodes, still_looks
from .adapter import Adapter, centre_box
from .probe import TRAIN_SCENE, canvas_channels

READS = tuple(range(1, 22))
BIN_READS = (1, 5, 10, 21)
LEARNING_RATES = (1e-4, 3e-4, 1e-3)
WEIGHT_DECAYS = (1e-4, 1e-3)
STEPS = 38_400
PRECISE_BN_BATCHES = 200      # training batches the BatchNorm statistics are averaged over (precise_batchnorm)
PRECISE_BN_SEED = 7           # their draw: the same batches and looks for every member, run and model
WARMUP = 12_800
BATCH = 16
BINS = 256
MIN_DEPTH, MAX_DEPTH = 0.001, 10.0
TEACHER_PX = 512
TEACHER_INPUT = "the frame's centre square, bilinear to 512 px"      # results say so; before, the model's scene shrunk to 512 px
IMAGENET_MEAN, IMAGENET_STD = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
NATIVE = (480, 640)                 # every NYUv2 frame, (height, width)
BOX = centre_box(NATIVE[1], NATIVE[0])      # (80, 0, 560, 480)
SQUARE = (BOX[3] - BOX[1], BOX[2] - BOX[0])
TRAIN_CROP = (416, 416)
PAGE_SIZE = (120, 120)
TEACHER_INPUT_WHOLE = "the whole frame, bilinear to 512 px"
TEACHER_INPUT_NATIVE = "the whole frame at the model's scene size, bilinear"
# The part of the frame a run scores, set by run(): the centre square (task nyu) or the whole frame squashed into the scene (nyu_whole).
FRAME_BOX, FRAME_SIZE, PAGE = BOX, SQUARE, PAGE_SIZE
ERROR_LIMIT = 2.0
PAGE_COUNT = 16
EXPLANATION_SAMPLES = (60, 300, 560)


class LinearDepthHead(nn.Module):
    """layer_norm: a LayerNorm on the input first, as CanViT's probes read its canvas (its features are not normalised)."""

    def __init__(self, dim: int, layer_norm: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(dim) if layer_norm else None
        self.bn = nn.BatchNorm2d(dim)
        self.conv = nn.Conv2d(dim, BINS, kernel_size=1)
        nn.init.normal_(self.conv.weight, mean=0, std=0.01)
        nn.init.zeros_(self.conv.bias)
        self.register_buffer("bins", torch.linspace(MIN_DEPTH, MAX_DEPTH, BINS))

    def weights(self, grid: torch.Tensor) -> torch.Tensor:
        grid = grid.float() if self.norm is None else self.norm(grid.float())
        output = torch.relu(self.conv(self.bn(grid.permute(0, 3, 1, 2)))) + 0.1
        return output / output.sum(1, keepdim=True)

    def forward(self, grid: torch.Tensor, size) -> torch.Tensor:
        depth = (self.weights(grid) * self.bins[None, :, None, None]).sum(1, keepdim=True)
        return F.interpolate(depth, size=tuple(size), mode="bilinear", align_corners=False)[:, 0]

    def forward_maps(self, grids: torch.Tensor, size) -> torch.Tensor:
        """Training: P maps of a batch at once, (P, B, G, G, D) -> (P, B, H, W), as P calls of forward in training mode would give:
        the BatchNorm normalises each map with that map's own statistics and updates its running statistics once per map, in order."""
        P, B, G1, G2, D = grids.shape
        x = grids.float() if self.norm is None else self.norm(grids.float())
        x = x.permute(0, 1, 4, 2, 3)                                                     # (P, B, D, G, G)
        mean, var = x.mean((1, 3, 4)), x.var((1, 3, 4), unbiased=False)                   # (P, D)
        bn = self.bn
        x = (x - mean[:, None, :, None, None]) / torch.sqrt(var[:, None, :, None, None] + bn.eps) * bn.weight[None, None, :, None, None] + bn.bias[None, None, :, None, None]
        with torch.no_grad():
            count = B * G1 * G2
            for k in range(P):
                bn.running_mean.mul_(1 - bn.momentum).add_(bn.momentum * mean[k])
                bn.running_var.mul_(1 - bn.momentum).add_(bn.momentum * var[k] * count / (count - 1))
            bn.num_batches_tracked.add_(P)
        output = torch.relu(self.conv(x.reshape(P * B, D, G1, G2))) + 0.1
        weights = output / output.sum(1, keepdim=True)
        depth = (weights * self.bins[None, :, None, None]).sum(1, keepdim=True)
        return F.interpolate(depth, size=tuple(size), mode="bilinear", align_corners=False)[:, 0].view(P, B, *size)


def rows_of(root: Path, name: str) -> list[list[str]]:
    return sorted(line.split() for line in (root / name).read_text().splitlines() if line.strip())


def sample_name(row: list[str]) -> str:
    return row[0].strip("/").removesuffix(".jpg").replace("/", "_")


class TrainSet(torch.utils.data.Dataset):
    """DINOv3's NYU training crops (normalised, at the frame's own pixels: the transform crops, rotates and flips but does not resize) and
    depth in metres. With scene=(side, PIL filter), also the crop as the model's scene: resized from those pixels to the model's side with
    its filter in one step, as the evaluation's scenes are made from the frame."""

    def __init__(self, root: Path, scene: tuple[int, int] | None = None):
        from dinov3.eval.depth.transforms import make_depth_train_transforms

        self.root, self.rows, self.scene = root, rows_of(root, "nyu_train.txt"), scene
        self.transform = make_depth_train_transforms(normalization_constant=1000.0, random_crop_size=TRAIN_CROP, fixed_crop="NYU", brightness_range=(0.75, 1.25))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image_path, depth_path = (self.root / self.rows[index][i].strip("/") for i in (0, 1))
        with Image.open(image_path) as image, Image.open(depth_path) as depth:
            crop, meters = self.transform(image.convert("RGB"), depth)
        crop = torch.as_tensor(crop).float()
        scene = torch.zeros(0, dtype=torch.uint8)
        if self.scene is not None:
            side, scene_filter = self.scene
            pixels = ((crop * IMAGENET_STD.view(3, 1, 1) + IMAGENET_MEAN.view(3, 1, 1)) * 255).clamp(0, 255).round().byte().permute(1, 2, 0).numpy()
            scene = torch.from_numpy(np.asarray(Image.fromarray(pixels).resize((side, side), scene_filter)).copy()).permute(2, 0, 1).contiguous()
        return crop, torch.as_tensor(meters).float().squeeze(0), scene


def valid_pixels(meters: torch.Tensor) -> torch.Tensor:
    return (meters > MIN_DEPTH) & (meters < MAX_DEPTH)


def eigen_mask(shape, device, left: int | None = None, top: int | None = None) -> torch.Tensor:
    """The evaluation crop of DINOv3's NYU config (datasets_utils.py): rows 45:471, columns 41:601 of a 480 x 640 frame, in the
    coordinates of a part of the frame whose corner is (left, top), by default the part the run scores (FRAME_BOX)."""
    left, top = FRAME_BOX[0] if left is None else left, FRAME_BOX[1] if top is None else top
    mask = torch.zeros(shape, dtype=torch.bool, device=device)
    height, width = shape[-2:]
    mask[..., max(45 - top, 0):max(min(471 - top, height), 0), max(41 - left, 0):max(min(601 - left, width), 0)] = True
    return mask


def image_rmse(prediction: torch.Tensor, meters: torch.Tensor) -> torch.Tensor:
    """(B) per image. prediction, meters (B, H, W)."""
    valid = valid_pixels(meters) & eigen_mask(meters.shape, meters.device)
    squared = ((prediction - meters) ** 2) * valid
    return (squared.sum((1, 2)) / valid.sum((1, 2)).clamp(min=1)).sqrt()


def sig_loss_maps(prediction: torch.Tensor, meters: torch.Tensor, warm: bool) -> torch.Tensor:
    """sig_loss of each of P maps, (P, B, H, W) -> (P,), over each map's valid pixels, without leaving the GPU (no boolean indexing,
    no branch on a value)."""
    valid = valid_pixels(meters).float()
    g = (torch.log(prediction + 0.001) - torch.log(meters.clamp(min=0) + 0.001)) * valid
    count = valid.sum((1, 2, 3))
    mean = g.sum((1, 2, 3)) / count
    value = 0.15 * mean ** 2
    if not warm:
        value = value + (((g - mean[:, None, None, None]) * valid) ** 2).sum((1, 2, 3)) / (count - 1)
    return torch.where(value > 0, torch.sqrt(value.clamp(min=1e-12)), value.abs())


def sig_loss(prediction: torch.Tensor, meters: torch.Tensor, valid: torch.Tensor, warm: bool) -> torch.Tensor:
    """DINOv3's SigLoss: no variance term during its first 100 steps."""
    g = torch.log(prediction[valid] + 0.001) - torch.log(meters[valid] + 0.001)
    value = 0.15 * g.mean() ** 2
    if not warm:
        value = value + g.var()
    return torch.abs(value) if value <= 0 else torch.sqrt(value)


class Sweep:
    """The paper's grid, trained on the same batches."""

    def __init__(self, dim: int, device: str, steps: int, layer_norm: bool = False, learning_rates: tuple = LEARNING_RATES):
        from dinov3.eval.depth.schedulers import build_scheduler

        self.steps, self.members = steps, []
        for lr in learning_rates:
            for wd in WEIGHT_DECAYS:
                head = LinearDepthHead(dim, layer_norm).to(device)
                optimizer = torch.optim.AdamW(head.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=wd)
                scheduler = build_scheduler("WarmupOneCycleLR", optimizer=optimizer, lr=lr, total_iter=steps,
                                            constructor_kwargs={"final_div_factor": 1000.0, "warmup_iters": min(WARMUP, max(steps // 3, 1)), "base_momentum": 0.85, "max_momentum": 0.95})
                self.members.append({"lr": lr, "wd": wd, "head": head, "optimizer": optimizer, "scheduler": scheduler})

    def step(self, grids: torch.Tensor, truths: torch.Tensor, step: int) -> torch.Tensor:
        """grids (P, B, G, G, D): the maps after each of P graded glimpses; truths (P, B, H, W) the truth each map is scored against (a
        scene cut scores later maps against another scene). The mean loss over the members, left on the GPU."""
        total = torch.zeros((), device=grids.device)
        for member in self.members:
            member["head"].train()
            loss = sig_loss_maps(member["head"].forward_maps(grids, truths.shape[-2:]), truths, step < 100).mean()
            member["optimizer"].zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(member["head"].parameters(), 35)
            member["optimizer"].step()
            member["scheduler"].step()
            total = total + loss.detach()
        return total / len(self.members)

    def select(self, read, batches) -> tuple[nn.Module, list[dict]]:
        """The member with the lowest RMSE. read(batch) gives the output (B, G, G, D) that is scored."""
        return self.select_pairs(lambda: ((read(batch), meters) for batch, meters in batches()))

    def select_pairs(self, pairs) -> tuple[nn.Module, list[dict]]:
        """The member with the lowest RMSE over pairs(): (output (B, G, G, D), truth (B, H, W))."""
        for member in self.members:
            member["head"].eval()
        totals, seen = [0.0] * len(self.members), 0
        with torch.no_grad():
            for grid, meters in pairs():
                for i, member in enumerate(self.members):
                    totals[i] += float(image_rmse(member["head"](grid, meters.shape[-2:]), meters).sum())
                seen += len(meters)
        table = [{"lr": m["lr"], "wd": m["wd"], "rmse": total / max(seen, 1)} for m, total in zip(self.members, totals, strict=True)]
        best = min(range(len(table)), key=lambda i: table[i]["rmse"])
        head = self.members[best]["head"].eval().requires_grad_(False)
        return head, table


@torch.no_grad()
def precise_batchnorm(heads: list, maps_batches) -> None:
    """Sets each head's BatchNorm running mean and variance to the plain average, over every map of maps_batches (each (P, B, G, G, D),
    what the head reads), of that map's mean and unbiased variance of the BatchNorm's input (after the head's own LayerNorm), as
    BatchNorm's cumulative average (momentum None) would."""
    sums = [None] * len(heads)
    count = 0
    for maps in maps_batches:
        maps = maps.float()
        for i, head in enumerate(heads):
            x = head.norm(maps) if head.norm is not None else maps
            n = x.shape[1] * x.shape[2] * x.shape[3]
            mean, var = x.mean((1, 2, 3)), x.var((1, 2, 3), unbiased=False) * n / (n - 1)      # (P, D)
            add = (mean.double().sum(0), var.double().sum(0))
            sums[i] = add if sums[i] is None else (sums[i][0] + add[0], sums[i][1] + add[1])
        count += maps.shape[0]
    for head, (mean, var) in zip(heads, sums, strict=True):
        head.bn.running_mean.copy_(mean / count)
        head.bn.running_var.copy_(var / count)


PRECISE_BN_TEXT = f"precise: the plain average over the maps of {PRECISE_BN_BATCHES} fixed training batches"


def reuse_head(kept: Path, spec: dict | None, steps: int, dim: int, device: str):
    """The per-model head a finished run of this task kept (bench run --reuse-heads), if it was trained exactly as this run would train
    it (depth_heads.json: steps, training scenes, episodes): (head, its sweep table), or None. Its BatchNorm statistics are set again
    (precise_batchnorm), so a head kept before precise statistics scores as one trained now would."""
    from .probe import TRAIN_SCENE as wanted_scene

    record_path, weights = kept / "depth_heads.json", kept / "depth_heads.pt"
    if not (record_path.exists() and weights.exists()):
        print(f"no kept per-model head in {kept}: training one", flush=True)
        return None
    found = json.loads(record_path.read_text())
    wanted = {"steps": steps, "train_scene": wanted_scene, "episode": spec}
    stored = torch.load(weights, map_location=device)
    if any(found.get(name) != value for name, value in wanted.items()) or "model" not in stored:
        print(f"the kept per-model head in {kept} was trained otherwise: training one", flush=True)
        return None
    head = LinearDepthHead(dim, bool(spec and spec.get("layer_norm"))).to(device)
    head.load_state_dict(stored["model"])
    print(f"using the per-model head kept in {kept}", flush=True)
    return head.eval().requires_grad_(False), (found.get("sweep") or {}).get("model")


def jpeg_bytes(image: Image.Image, quality: int = 86) -> np.ndarray:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=quality)
    return np.frombuffer(buffer.getvalue(), dtype=np.uint8)


def gray(values: torch.Tensor, limit: float) -> np.ndarray:
    return ((values / limit).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)


def smaller(values: torch.Tensor) -> torch.Tensor:
    return F.interpolate(values[None, None].float(), size=PAGE, mode="nearest")[0, 0]


def bin_table(head: LinearDepthHead, grid: torch.Tensor) -> np.ndarray:
    """(cells, 32) uint8: each cell's bin weights in 32 groups, scaled to its largest."""
    weights = head.weights(grid[None])[0]
    coarse = F.avg_pool1d(weights.permute(1, 2, 0).reshape(grid.shape[0] * grid.shape[1], 1, -1), 8)[:, 0]
    coarse = coarse / coarse.amax(1, keepdim=True)
    return (coarse.cpu().numpy() * 255).round().astype(np.uint8)


@torch.no_grad()
def run(adapter: Adapter, root: Path, out: Path, rows: list[tuple[str, int]], limit: int | None, teacher, device: str, batch: int = 32, steps: int = STEPS, store: Path | None = None,
        delivered=None, whole: bool = False, reuse_from: Path | None = None) -> list[dict]:
    """rows: (policy, view). Trains both heads, then reads each row's rollout after every glimpse through each. whole: the whole frame
    squashed into the model's scene, scored on the whole frame's Eigen crop (task nyu_whole); else the centre square. delivered: outputs a
    submitter extracted (SUBMISSION.md section 1, with each scene's mirror), read at the stored glimpse counts through the teacher's
    head only; the model's own head needs fresh glimpses, so it is not trained, and no viewer pages are made."""
    from ..extraction import STILL_READS as delivered_reads
    boxed = sorted({policy for policy, _ in rows if policy in policies.BOXED})
    if boxed and whole:
        raise SystemExit(f"{', '.join(boxed)}: the detector's boxes are made on the centre-square scenes only (nyu)")
    global FRAME_BOX, FRAME_SIZE, PAGE
    FRAME_BOX, FRAME_SIZE, PAGE = ((0, 0, NATIVE[1], NATIVE[0]), NATIVE, (120, 160)) if whole else (BOX, SQUARE, PAGE_SIZE)
    task, scene_name, teacher_input = ("nyu_whole", "512 squash", TEACHER_INPUT_WHOLE) if whole else ("nyu", "centre square", TEACHER_INPUT)
    native = whole and getattr(adapter, "native", False)          # the whole frame at its own aspect (module docstring)
    native_size = adapter.native_size(NATIVE[1], NATIVE[0]) if native else None      # (960, 720) at a 720 px short side
    if native:
        scene_name, teacher_input = "whole, aspect kept", TEACHER_INPUT_NATIVE
    out.mkdir(parents=True, exist_ok=True)
    test_rows = rows_of(root, "nyu_test.txt")
    scored = test_rows[:limit] if limit else test_rows
    named = [test_rows[i] for i in EXPLANATION_SAMPLES if i < len(test_rows)]
    pages = (named + [row for row in test_rows if row not in named])[:PAGE_COUNT]
    mean, std = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def load(row):
        """The model's scene, the truth, and the teacher's input, all the frame's centre square. The teacher's is made from the frame on
        its own (bilinear to 512 px), not from the model's scene, so the teacher's score is the same whatever model it sits beside."""
        image_path, depth_path = (root / row[i].strip("/") for i in (0, 1))
        with Image.open(image_path) as image, Image.open(depth_path) as depth:
            assert image.size == depth.size == (NATIVE[1], NATIVE[0]), (image_path, image.size, depth.size)
            scene = adapter.whole(image) if whole else adapter.centre_square(image)
            view = (image.convert("RGB") if whole else image.convert("RGB").crop(centre_box(*image.size))).resize(native_size or (TEACHER_PX, TEACHER_PX), Image.BILINEAR)
            meters = torch.from_numpy(np.array(depth.crop(FRAME_BOX), dtype=np.float32)) / 1000.0
        return scene, meters, torch.from_numpy(np.asarray(view).copy()).permute(2, 0, 1).contiguous()

    loaded = {row[0]: load(row) for row in {r[0]: r for r in scored + pages}.values()}
    # The teacher's input at TEACHER_PX, or for a native model at the scene's size (the views are already that size)
    teacher_side = (native_size[1], native_size[0]) if native else (TEACHER_PX, TEACHER_PX)
    teacher_scene = lambda scenes: (F.interpolate(scenes.to(device).float() / 255, size=teacher_side, mode="bilinear", align_corners=False) - mean) / std  # noqa: E731
    teacher_grid = lambda normalized: teacher(normalized.float()).patches.reshape(len(normalized), normalized.shape[-2] // 16, normalized.shape[-1] // 16, -1).float()  # noqa: E731
    stats = None
    if delivered is None and not native:      # the output's MSE against the teacher: statistics from the task's full test list (bench/job/mse.py;
        # a native model's cells are not the 32 x 32 the statistics were fitted on)
        from .mse import load_or_fit

        view_of = lambda row: (loaded[row[0]] if row[0] in loaded else load(row))[2]  # noqa: E731
        stats = load_or_fit(store, task, len(test_rows), lambda chosen: teacher_grid(teacher_scene(torch.stack([view_of(test_rows[i]) for i in chosen]))))

    def train_batches(scene: bool = False):
        """Training batches without end, from one loader whose workers stay up between epochs (a new loader per epoch left the GPU idle
        for a minute while its workers started)."""
        loader = torch.utils.data.DataLoader(TrainSet(root, (adapter.scene_px, adapter.filter) if scene else None), batch_size=BATCH, shuffle=True, drop_last=True, pin_memory=device.startswith("cuda"), **episodes.loader_options())
        while True:
            yield from loader

    def fixed_batches(scene: bool = False):
        """The PRECISE_BN_BATCHES training batches the BatchNorm statistics are averaged over (precise_batchnorm): the same draw in
        every run."""
        loader = torch.utils.data.DataLoader(TrainSet(root, (adapter.scene_px, adapter.filter) if scene else None), batch_size=BATCH, shuffle=True, drop_last=True,
                                             generator=torch.Generator().manual_seed(PRECISE_BN_SEED), pin_memory=device.startswith("cuda"),
                                             **(episodes.loader_options() | {"persistent_workers": False}))
        for _, item in zip(range(PRECISE_BN_BATCHES), loader):
            yield item

    def test_batches():
        for start in range(0, len(scored), batch):
            part = scored[start:start + batch]
            yield [row for row in part], torch.stack([loaded[row[0]][1] for row in part]).to(device)

    def stack_scenes(part):
        return torch.stack([loaded[row[0]][0] for row in part])

    def stack_views(part):
        return torch.stack([loaded[row[0]][2] for row in part])

    # What the model's own head reads: the model's output, or its canvas for a baseline whose authors probe the canvas (head_episode).
    on_canvas = delivered is None and (policies.episode_spec(adapter.record).get("source") == "canvas")
    adapter.keep_canvas = adapter.keep_canvas or on_canvas
    head_input = (lambda state: adapter.canvas(state).to(device)) if on_canvas else (lambda state: adapter.read(state).to(device))  # noqa: E731

    teacher_width = teachers.of(adapter.record).dim      # the teacher's features per cell
    with torch.enable_grad():
        records = {}
        began = time.perf_counter()
        # The teacher's head, on the model's teacher's features of the same crops (bench/teachers.py). It reads teacher features only, so
        # it is trained once and kept, in that teacher's folder of the store (DINOv3's in the store itself).
        # The centre-square protocol keeps its own; nyu_teacher_head_<steps>.pt was trained and chosen on whole frames.
        # "direct": chosen on teacher inputs made from the frame alone; nyu_square_teacher_head_<steps>.pt was chosen on the
        # first model's scenes shrunk to 512 px.
        # "_precise_bn": with precise BatchNorm statistics (precise_batchnorm). A head kept before them gives its weights, and its
        # statistics are set again.
        kept = (store or out.parent) / f"nyu_square_teacher_head_direct_{steps}_precise_bn.pt"
        before = (store or out.parent) / f"nyu_square_teacher_head_direct_{steps}.pt"

        def teacher_maps():
            for crops, _, _ in fixed_batches():
                yield teacher_grid(F.interpolate(crops.to(device), size=(TEACHER_PX, TEACHER_PX), mode="bilinear", align_corners=False))[None]

        teacher_head = None
        if kept.exists() or before.exists():
            teacher_head = LinearDepthHead(teacher_width).to(device)
            teacher_head.load_state_dict(torch.load(kept if kept.exists() else before, map_location=device))
            teacher_head.eval().requires_grad_(False)
            records["teacher"] = json.loads((kept if kept.exists() else before).with_suffix(".json").read_text())
            if not kept.exists():
                precise_batchnorm([teacher_head], teacher_maps())
                print(f"the teacher head kept at {before}, with precise BatchNorm statistics", flush=True)
                if not limit and not native:
                    torch.save(teacher_head.state_dict(), kept.with_suffix(".tmp"))
                    kept.with_suffix(".tmp").replace(kept)
                    kept.with_suffix(".json").write_text(json.dumps(records["teacher"]))
            else:
                print(f"using the teacher head kept at {kept}", flush=True)
        had_head = teacher_head is not None
        sweep = Sweep(teacher_width, device, max(steps, 1))
        batches = train_batches() if not had_head else None      # a kept teacher head needs no loader
        for step in range(0 if had_head else steps):
            crops, meters, _ = next(batches)
            crops, meters = crops.to(device), meters.to(device)
            with torch.no_grad():
                grid = teacher_grid(F.interpolate(crops, size=(TEACHER_PX, TEACHER_PX), mode="bilinear", align_corners=False))
            loss = sweep.step(grid[None], meters[None], step)
            if (step + 1) % 500 == 0 or step + 1 == steps:
                print(f"teacher head step {step + 1}: mean loss {float(loss):.3f}, {time.perf_counter() - began:.0f} s", flush=True)
        if not had_head:
            batches.close()
            precise_batchnorm([member["head"] for member in sweep.members], teacher_maps())
            teacher_head, table = sweep.select(lambda part: teacher_grid(teacher_scene(stack_views(part))), test_batches)
            records["teacher"] = table
            print("teacher head sweep", json.dumps(table), flush=True)
            if not limit and not kept.exists() and not native:     # only a head trained and chosen on the whole test set is kept, and the first one stays
                # (never one chosen on a native model's scenes)
                kept.parent.mkdir(parents=True, exist_ok=True)
                torch.save(teacher_head.state_dict(), kept.with_suffix(".tmp"))
                kept.with_suffix(".tmp").replace(kept)
                kept.with_suffix(".json").write_text(json.dumps(table))

        # The model's own head, on its output over the model's own training episodes (protocol: policies.draw_episodes), several
        # training batches rolled out together (episodes.rollout); the head steps one batch at a time.
        began = time.perf_counter()
        rng = np.random.default_rng(0)
        spec = policies.episode_spec(adapter.record) if delivered is None else None
        reader = head_input
        dim = canvas_channels(adapter) if on_canvas else teacher_width      # the model's output is in its teacher's space
        sweep = Sweep(dim, device, steps, layer_norm=bool(spec and spec.get("layer_norm")))
        reused = reuse_head(reuse_from, spec, steps, dim, device) if reuse_from is not None and delivered is None else None      # bench run --reuse-heads
        batches = train_batches(scene=True) if reused is None else None
        pending: list = []
        for step in range(steps if delivered is None and reused is None else 0):
            if not pending:
                drawn = []
                for _ in range(min(episodes.ROLLOUT_BATCHES, steps - step)):
                    drawn.append(next(batches))
                plans = episodes.training_plans(spec, [len(scenes) for _, _, scenes in drawn], rng)
                rolled = episodes.rollout(adapter, [scenes for _, _, scenes in drawn], plans, reader)
                pending = [(maps, targets, meters.to(device, non_blocking=True)) for (maps, targets), (_, meters, _) in zip(rolled, drawn, strict=True)]
            maps, targets, meters = pending.pop(0)
            loss = sweep.step(maps, meters[torch.as_tensor(targets, device=device)], step)
            if (step + 1) % 500 == 0 or step + 1 == steps:
                print(f"model head step {step + 1}: mean loss {float(loss):.3f}, {time.perf_counter() - began:.0f} s", flush=True)

        if batches is not None:
            batches.close()

        def fixed_model_maps():
            """The maps of the model's training episodes over fixed_batches, for precise_batchnorm."""
            fixed, draw = fixed_batches(scene=True), np.random.default_rng(PRECISE_BN_SEED)
            while drawn := [item for _, item in zip(range(episodes.ROLLOUT_BATCHES), fixed)]:
                plans = episodes.training_plans(spec, [len(scenes) for _, _, scenes in drawn], draw)
                for maps, _ in episodes.rollout(adapter, [scenes for _, _, scenes in drawn], plans, reader):
                    yield maps

        if delivered is None:      # precise BatchNorm statistics before a member is chosen, and for a kept head
            precise_batchnorm([reused[0]] if reused is not None else [member["head"] for member in sweep.members], fixed_model_maps())

        def chosen_maps():
            """The output after the last graded glimpse of fixed episodes of the model's training draws, with the truth it is scored against."""
            plans = episodes.selection_plans(spec, len(scored), BATCH, "nyu-head-selection")
            for first in range(0, len(plans), episodes.ROLLOUT_BATCHES):
                group = range(first, min(first + episodes.ROLLOUT_BATCHES, len(plans)))
                parts = [scored[i * BATCH:(i + 1) * BATCH] for i in group]
                rolled = episodes.rollout(adapter, [stack_scenes(part) for part in parts], [plans[i] for i in group], reader, last_only=True)
                for part, (maps, targets) in zip(parts, rolled, strict=True):
                    meters = torch.stack([loaded[row[0]][1] for row in part]).to(device)
                    yield maps[-1], meters[torch.as_tensor(targets[-1], device=device)]

        model_head = None
        if reused is not None:
            model_head, records["model"] = reused
        elif delivered is None:
            model_head, table = sweep.select_pairs(chosen_maps)
            records["model"] = table
            print("model head sweep", json.dumps(table), flush=True)
    (out / "depth_heads.json").write_text(json.dumps({"steps": steps, "train_scene": TRAIN_SCENE, **({"episode": spec, "episode_text": policies.describe_episode(spec)} if spec else {}),
                                                      "batchnorm": PRECISE_BN_TEXT, **({"head_weights": "kept from the run before; its sweep table is that run's"} if reused is not None else {}),
                                                      "sweep": records}, indent=1))
    torch.save({"teacher": teacher_head.state_dict(), **({"model": model_head.state_dict()} if model_head is not None else {})}, out / "depth_heads.pt")
    # Every score comes from the head trained on the model's own output (protocol); the teacher's head reads the teacher's own features
    # (its row and pages) and extracted outputs (section 1) only.
    heads = {"per-model head": ("", model_head)} if model_head is not None else {"teacher head": ("_teacher", teacher_head)}

    def both_ways(scenes: torch.Tensor, places: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
        """Each scene and its mirror image, with looks mirrored too."""
        mirrored = places.copy()
        mirrored[..., 0] = scenes.shape[-1] - 1 - mirrored[..., 0]
        return torch.cat([scenes, scenes.flip(-1)]), np.concatenate([places, mirrored])

    def averaged(head, grids: torch.Tensor) -> torch.Tensor:
        """DINOv3's flip averaging: grids hold B scenes then their B mirrors. The square is centred, so its mirror is the mirrored frame's."""
        depth = head(grids, FRAME_SIZE)
        half = len(depth) // 2
        return (depth[:half] + depth[half:].flip(-1)) / 2

    # The teacher on the same images: its own head on its own features.
    teacher_total = 0.0
    for part, meters in test_batches():
        views = stack_views(part)
        teacher_total += float(image_rmse(averaged(teacher_head, teacher_grid(teacher_scene(torch.cat([views, views.flip(-1)])))), meters).sum())
    teacher_value = teacher_total / len(scored)
    print(f"teacher RMSE {teacher_value:.4f} on {len(scored)} images", flush=True)

    teacher_pages = {}
    (out / "shared").mkdir(exist_ok=True)
    for row in pages:
        name = sample_name(row)
        _, meters, view = loaded[row[0]]
        meters = meters.to(device)
        grids = teacher_grid(teacher_scene(torch.stack([view, view.flip(-1)])))
        cells = grids[0].cpu().numpy()
        basis = colors.fit_basis(cells.reshape(-1, cells.shape[-1]))
        depth = averaged(teacher_head, grids)[0]
        mask = valid_pixels(meters) & eigen_mask(meters.shape, device)
        with Image.open(root / row[0].strip("/")) as image:
            original = jpeg_bytes(image)
        teacher_pages[row[0]] = (cells, basis, mask)
        np.savez_compressed(out / "shared" / f"{name}.npz", original_jpeg=original, scene_jpeg=jpeg_bytes(Image.fromarray(view.permute(1, 2, 0).numpy())),
                            truth=gray(smaller(meters * valid_pixels(meters)), MAX_DEPTH), mask=gray(smaller(mask.float()), 1.0), depth=gray(smaller(depth), MAX_DEPTH), error=gray(smaller((depth - meters).abs() * mask), ERROR_LIMIT),
                            rmse=float(image_rmse(depth[None], meters[None])[0]), bins=bin_table(teacher_head, grids[0]), feature_rgb=colors.to_rgb(basis, cells),
                            basis_mean=basis.mean, basis_components=basis.components, basis_low=basis.low, basis_high=basis.high)

    summaries = []
    for policy, view in rows:
        fixed = policy not in policies.MULTI and policy not in policies.GUIDED      # a fixed sequence (pages in the viewer)
        reads = still_looks.COUNTS if policy in policies.MULTI else READS             # fixations for a MULTI row, glimpses otherwise
        totals = {head: {n: 0.0 for n in reads} for head in heads}
        cosine_sums = {n: 0.0 for n in reads}       # the output's cosine with DINOv3-B's features of the same view, summed over images
        mse_sums = {n: 0.0 for n in reads}          # its standardised MSE against them (bench/job/mse.py), summed over images
        spent, count = 0.0, 0
        for part, meters in test_batches():
            if delivered is not None:      # the B scenes then their B mirrors, as both_ways stacks them
                for n in delivered_reads:
                    grids = torch.from_numpy(delivered.still((policy, view), [sample_name(row) for row in part], n)).to(device)
                    totals["teacher head"][n] += float(image_rmse(averaged(teacher_head, grids), meters).sum())
                continue
            if not fixed:      # bench/job/still_looks.py: looks chosen on each scene, their mirror images on its mirror
                target = teacher_grid(teacher_scene(stack_views(part)))
                target_unit = F.normalize(target, dim=-1)

                def observe(n, state):
                    grids = adapter.read(state).to(device)
                    cosine_sums[n] += float((F.normalize(grids[: len(part)].float(), dim=-1) * target_unit).sum(-1).mean((1, 2)).sum())
                    if stats is not None:
                        mse_sums[n] += float(stats.per_sample(grids[: len(part)], target).sum())
                    for name, (_, head) in heads.items():
                        feed = head_input(state) if name == "per-model head" else grids
                        totals[name][n] += float(image_rmse(averaged(head, feed), meters).sum())

                originals = stack_scenes(part)
                if policy in policies.MULTI:
                    for k in reads:
                        looks = still_looks.multi_looks(policy, k, "nyu", [sample_name(row) for row in part], view)
                        scenes, places = both_ways(originals, adapter.places(looks, native_size))
                        state, took = still_looks.multi_rollout(adapter, scenes, places, policies.multi_case(policy))
                        spent += took
                        count += len(scenes) * k
                        observe(k, state)
                else:
                    scenes = torch.cat([originals, originals.flip(-1)])
                    spent += still_looks.guided_rollout(adapter, scenes, READS[-1], lambda g, state: observe(g + 1, state), size=native_size, mirror=True)
                    count += len(scenes) * READS[-1]
                continue
            looks = np.stack([still_looks.fixed_looks(policy, READS[-1], "nyu", "nyu", sample_name(row), view) for row in part])
            scenes, places = both_ways(stack_scenes(part), adapter.places(looks, native_size))
            target = teacher_grid(teacher_scene(stack_views(part)))
            target_unit = F.normalize(target, dim=-1)
            state = adapter.start(len(scenes))
            for g in range(READS[-1]):
                began = time.perf_counter()
                state = adapter.look(state, scenes, places[:, g])
                spent += time.perf_counter() - began
                count += len(scenes)
                grids = adapter.read(state).to(device)
                cosine_sums[g + 1] += float((F.normalize(grids[: len(part)].float(), dim=-1) * target_unit).sum(-1).mean((1, 2)).sum())
                if stats is not None:
                    mse_sums[g + 1] += float(stats.per_sample(grids[: len(part)], target).sum())
                for name, (_, head) in heads.items():
                    feed = head_input(state) if name == "per-model head" else grids
                    totals[name][g + 1] += float(image_rmse(averaged(head, feed), meters).sum())

        page_scores: dict[str, dict] = {name: {} for name in heads}
        for name, (suffix, _) in heads.items():
            if delivered is None and fixed:
                (out / f"{policy}_v{view}{suffix}" / "page").mkdir(parents=True, exist_ok=True)
        for row in (pages if delivered is None and fixed else []):
            stem = sample_name(row)
            scene, meters, _ = loaded[row[0]]
            meters = meters.to(device)
            cells, basis, mask = teacher_pages[row[0]]
            target_unit = cells / np.maximum(np.linalg.norm(cells, axis=-1, keepdims=True), 1e-9)
            looks = still_looks.fixed_looks(policy, READS[-1], "nyu", "nyu", stem, view)
            scenes, places = both_ways(scene[None], adapter.places(looks, native_size)[None])
            state = adapter.start(2)
            shared = {"feature_rgb": [], "cosine_map": [], "cosine": []}
            per_head = {name: {"depth": [], "error": [], "rmse": [], "bins": []} for name in heads}
            for g in range(READS[-1]):
                state = adapter.look(state, scenes, places[:, g])
                grids = adapter.read(state).to(device)
                features = grids[0].cpu().numpy()
                similarity = (features / np.maximum(np.linalg.norm(features, axis=-1, keepdims=True), 1e-9) * target_unit).sum(-1)
                shared["feature_rgb"].append(colors.to_rgb(basis, features))
                shared["cosine_map"].append(similarity.astype(np.float16))
                shared["cosine"].append(float(similarity.mean()))
                for name, (_, head) in heads.items():
                    feed = head_input(state) if name == "per-model head" else grids
                    depth = averaged(head, feed)[0]
                    page = per_head[name]
                    page["depth"].append(gray(smaller(depth), MAX_DEPTH))
                    page["error"].append(gray(smaller((depth - meters).abs() * mask), ERROR_LIMIT))
                    page["rmse"].append(float(image_rmse(depth[None], meters[None])[0]))
                    if g + 1 in BIN_READS:
                        page["bins"].append(bin_table(head, feed[0]))
            for name, (suffix, _) in heads.items():
                page = per_head[name]
                page_scores[name][stem] = page["rmse"][-1]
                np.savez_compressed(out / f"{policy}_v{view}{suffix}" / "page" / f"{stem}.npz", looks=looks, reads=np.array(READS), bin_reads=np.array(BIN_READS), **{key: np.stack(values) for key, values in {**shared, **page}.items()})

        for name, (suffix, _) in heads.items():
            curve = [[n, round(totals[name][n] / len(scored), 4)] for n in (delivered_reads if delivered is not None else reads)]
            summary = {"task": task, "dataset": "NYUv2 test", "scene": scene_name, "policy": policy, "budget": str(reads[-1]), "view": view, "state": None, "head": name, "value": curve[-1][1], "curve": curve, "n_items": len(scored), "n_expected": 654,
                       "ms_per_look": 1000 * spent / max(count, 1), "page_scores": page_scores[name], "teacher_same_samples": round(teacher_value, 4), "teacher_input": teacher_input,
                       **({"cosine_curve": [[n, round(cosine_sums[n] / len(scored), 5)] for n in reads], "cosine": round(cosine_sums[reads[-1]] / len(scored), 5)}
                          if delivered is None else {}),
                       **({"mse_curve": [[n, round(mse_sums[n] / len(scored), 5)] for n in reads], "mse": round(mse_sums[reads[-1]] / len(scored), 5), "mse_stats": stats.record()}
                          if stats is not None else {}),
                       **({"multi_fixation": {"case": policies.multi_case(policy), "per_look": policies.MAX_FIXATIONS, "counts": list(reads),
                                              "reads": "once after the count of fixations"}, "still_boxes": still_looks.described("nyu")}
                          if policy in policies.MULTI else {}),
                       **({"look_guide": adapter.record.get("look_guide")} if policy in policies.GUIDED else {}),
                       **({"still_boxes": still_looks.described("nyu"), "box_policy": {"sigma": policies.BOX_SIGMA, "gaussian_share": policies.BOX_GAUSSIAN_SHARE}} if policy in policies.BOXED else {}),
                       **({"native_scene": f"the whole frame at its own aspect, {native_size[0]} x {native_size[1]}, a cell per {adapter.cell} px; "
                                           "the teacher on the same scene"} if native else {}),
                       **({"route": "extracted"} if delivered is not None else {})}
            folder = out / f"{policy}_v{view}{suffix}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "result.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
            summaries.append(summary)
            print(f"nyu {policy} view {view} {name}: RMSE {curve[-1][1]:.4f} after {reads[-1]} {'fixations' if policy in policies.MULTI else 'glimpses'} on {len(scored)} images, "
                  f"{summary['ms_per_look']:.1f} ms per {'fixation' if policy in policies.MULTI else 'look'}", flush=True)
    return summaries
