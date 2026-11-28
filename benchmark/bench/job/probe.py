"""The canvas probe of the CanViT paper (arXiv 2603.22570, App. D.3), with the numbers of its code (canvit_pytorch.specialize.ade20k):
40,000 steps, batch 16, AdamW at 3e-4 with weight decay 1e-3, 1,500 warm-up steps then a cosine to zero, dropout 0.1, DINOv3's
segmentation augmentation. One probe reads the canvas after every graded glimpse, and the probe with the best validation mIoU on the
last one is kept.

The episodes are the model's own training episodes (protocol): the glimpse count and the look policy its record declares
(train_episode, drawn by policies.draw_episodes), for training and for selection alike. CanViT-B's are its pretraining's: chunks of 2,
stopping after each with probability 0.5, one F-IID and one R-IID rollout per scene. (CanViT's own probe code trains on 10 R-IID
glimpses; the protocol holds every model to its own training episodes instead.)

Only the model differs. The augmentation runs at the model's scene side with its resize filter, so a training crop goes from the original
image to the model's scene in one resize, as the evaluation's scenes do; for CanViT (512 px, bilinear) that is its own
recipe. A model without a window uses the look's centre."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .. import policies
from . import episodes
from .adapter import Adapter

STEPS = 40_000
VALIDATE_EVERY = 500
PRECISE_BN_BATCHES = 200      # training batches the probe's BatchNorm statistics are averaged over (NormMoments)
PRECISE_BN_SEED = 7           # their draw: the same batches and looks for every validation, run and model
PRECISE_BN_TEXT = f"precise: the plain average over the maps of {PRECISE_BN_BATCHES} fixed training batches, without dropout"


# Heads trained on the model's output take their training scenes straight from the original image, at the model's side and filter;
# the head records say so, and a head without the mark was trained on 512 px crops enlarged by a bilinear filter.
TRAIN_SCENE = "original to scene"


def interpolation(scene_filter: str):
    from torchvision.transforms import InterpolationMode

    return {"PIL.BOX": InterpolationMode.BOX, "PIL.BICUBIC": InterpolationMode.BICUBIC, "PIL.BILINEAR": InterpolationMode.BILINEAR}[scene_filter]


class Augmentation:
    """DINOv3's segmentation training augmentation as CanViT's probe uses it (canvit_pytorch.specialize.ade20k.data): scale jitter, a random
    square crop (padded when the image is smaller), horizontal flip, photometric distortion; label 0 becomes 255. Run at the model's scene
    side with the model's filter on the PIL image, so the crop is resized once, from the original, to the model's scene."""

    def __init__(self, config, side: int, scene_filter: str):
        from dinov3.eval.segmentation.transforms import make_segmentation_train_transforms

        self.augment = make_segmentation_train_transforms(img_size=side, random_img_size_ratio_range=list(config.scale_jitter_range), crop_size=(side, side),
                                                          flip_prob=config.horizontal_flip_probability, reduce_zero_label=True, image_interpolation=interpolation(scene_filter))

    def __call__(self, image, label_map):
        image_tensor, labels = self.augment(image, label_map)
        return image_tensor, labels.squeeze(0).long()


def training_batches(adapter: Adapter, config):
    import itertools

    from canvit_pytorch.benchmarks.ade20k import ADE20kDataset, dataset_root

    dataset = ADE20kDataset(root=dataset_root(), split="training", transform=Augmentation(config, adapter.scene_px, adapter.filter_name))
    loader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True, pin_memory=adapter.device.startswith("cuda"), **episodes.loader_options())
    return itertools.chain.from_iterable(itertools.repeat(loader))


def scenes_from_crops(crops: torch.Tensor) -> torch.Tensor:
    """ImageNet-normalized crops (B, 3, S, S), already at the model's side -> the model's scenes (B, 3, S, S) uint8."""
    from canvit_core.preprocess import IMAGENET_MEAN, IMAGENET_STD

    mean, std = crops.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1), crops.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return ((crops * std + mean) * 255).clamp(0, 255).round().byte()


def probe_maps(probe, maps: torch.Tensor) -> torch.Tensor:
    """Training: canvit_pytorch's SegmentationProbe on P maps of a batch at once, (P, B, H, W, D) -> (P, B, classes, H, W), as P calls
    in training mode compute them (in float32, outside autocast): Dropout2d per sample and channel, and the BatchNorm normalising each
    map with its own statistics and updating its running statistics once per map, in order. One call instead of P: P calls left the
    GPU waiting on the CPU that launches their small kernels."""
    P, B, H, W, D = maps.shape
    with torch.autocast(device_type=maps.device.type, enabled=False):
        x = probe.ln(maps.float()).permute(0, 1, 4, 2, 3).reshape(P * B, D, H, W)
        x = probe.dropout(x).view(P, B, D, H, W)
        bn = probe.bn
        mean, var = x.mean((1, 3, 4)), x.var((1, 3, 4), unbiased=False)
        x = (x - mean[:, None, :, None, None]) / torch.sqrt(var[:, None, :, None, None] + bn.eps) * bn.weight[None, None, :, None, None] + bn.bias[None, None, :, None, None]
        with torch.no_grad():
            count = B * H * W
            for k in range(P):
                bn.running_mean.mul_(1 - bn.momentum).add_(bn.momentum * mean[k])
                bn.running_var.mul_(1 - bn.momentum).add_(bn.momentum * var[k] * count / (count - 1))
            bn.num_batches_tracked.add_(P)
        logits = probe.conv(x.reshape(P * B, D, H, W))
    return logits.view(P, B, *logits.shape[1:])


class NormMoments:
    """Precise BatchNorm statistics for a SegmentationProbe (LayerNorm, Dropout2d, BatchNorm, conv), whatever its LayerNorm weights.
    Training updates the BatchNorm's running statistics with momentum 0.1 once per map, and a batch gives up to 16 maps of the same 16
    images, so they rest on the last batch or two (bench/job/depth.py precise_batchnorm). The BatchNorm reads the LayerNorm's output
    y = g * z + b of the normalised token z, so a map's channel mean is g * E[z] + b and its variance g^2 Var[z]: the moments of z over
    the maps of fixed training batches are taken once (maps_batches, each (P, B, H, W, D)) and set() turns them into the plain average
    over those maps for the probe's current LayerNorm, before every validation and for a kept probe. Without dropout, as the probe scores."""

    @torch.no_grad()
    def __init__(self, maps_batches, eps: float):
        means, squares, self.count = [], [], 0
        for maps in maps_batches:
            z = F.layer_norm(maps.float(), maps.shape[-1:], eps=eps)
            means.append(z.mean((1, 2, 3)).double().cpu())
            squares.append((z * z).mean((1, 2, 3)).double().cpu())
            self.count = z.shape[1] * z.shape[2] * z.shape[3]
        self.mean, self.square = torch.cat(means), torch.cat(squares)          # (maps, D)

    @torch.no_grad()
    def set(self, probe) -> None:
        g, b = probe.ln.weight.detach().double().cpu(), probe.ln.bias.detach().double().cpu()
        mean = g * self.mean + b
        var = g * g * (self.square - self.mean ** 2) * self.count / (self.count - 1)
        probe.bn.running_mean.copy_(mean.mean(0).float())
        probe.bn.running_var.copy_(var.mean(0).float())


def fixed_canvas_maps(adapter: Adapter, config, spec: dict, device: str):
    """The canvas maps of the model's probe-training episodes over PRECISE_BN_BATCHES fixed ADE20K training batches (NormMoments)."""
    from canvit_pytorch.benchmarks.ade20k import ADE20kDataset, dataset_root

    dataset = ADE20kDataset(root=dataset_root(), split="training", transform=Augmentation(config, adapter.scene_px, adapter.filter_name))
    loader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True, pin_memory=device.startswith("cuda"),
                                         generator=torch.Generator().manual_seed(PRECISE_BN_SEED), **(episodes.loader_options() | {"persistent_workers": False}))
    fixed, draw = iter(zip(range(PRECISE_BN_BATCHES), loader)), np.random.default_rng(PRECISE_BN_SEED)
    reader = lambda state: adapter.canvas(state).to(device)  # noqa: E731
    while drawn := [item for _, item in itertools.islice(fixed, episodes.ROLLOUT_BATCHES)]:
        plans = episodes.training_plans(spec, [len(crops) for crops, _ in drawn], draw)
        for maps, _ in episodes.rollout(adapter, [scenes_from_crops(crops.to(device, non_blocking=True)) for crops, _ in drawn], plans, reader):
            yield maps


def map_losses(logits: torch.Tensor, labels: torch.Tensor, ignore: int) -> torch.Tensor:
    """(P, B, classes, H, W) and (P, B, H, W) -> (P,): each map's cross-entropy averaged over its labelled pixels, as one
    F.cross_entropy per map gives it."""
    P, B = labels.shape[:2]
    each = F.cross_entropy(logits.flatten(0, 1), labels.flatten(0, 1), ignore_index=ignore, reduction="none").view(P, B, -1)
    counted = (labels != ignore).view(P, B, -1).float()
    return each.sum((1, 2)) / counted.sum((1, 2)).clamp(min=1)


def resize_labels(labels: torch.Tensor, size) -> torch.Tensor:
    if labels.shape[1:] == tuple(size):
        return labels
    return F.interpolate(labels.unsqueeze(1).float(), size=tuple(size), mode="nearest").squeeze(1).long()


def canvas_channels(adapter: Adapter) -> int:
    blank = torch.zeros((1, 3, adapter.scene_px, adapter.scene_px), dtype=torch.uint8)
    state = adapter.look(adapter.start(1), blank, adapter.places(np.array([[0.0, 0.0, 1.0]], dtype=np.float32)))
    return adapter.canvas(state).shape[-1]


def load_validation(adapter: Adapter, pairs: list[tuple[Path, Path]], transform, square: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Kept in memory, because validation runs every 500 steps: scenes uint8 and labels at 512 px."""
    from .segmentation import cut

    scenes, labels = [], []
    for image_path, label_path in pairs:
        with Image.open(image_path) as image, Image.open(label_path) as label:
            image, label = cut(image.convert("RGB"), label, square)
            _, target = transform(image, label)
            scenes.append(adapter.squash(image))
        labels.append(target.short())
    return torch.stack(scenes), torch.stack(labels)


def load_validation_native(adapter: Adapter, pairs: list[tuple[Path, Path]], batch: int) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[int]]]:
    """A native-aspect model's whole-image table (the task ade, segmentation.py): each scene at its own aspect (Adapter.whole), each label
    map at its original size, and the batches of the selection, of images that share a scene size, at most the training batch size."""
    from .segmentation import native_labels

    scenes, labels = [], []
    for image_path, label_path in pairs:
        with Image.open(image_path) as image, Image.open(label_path) as label:
            scenes.append(adapter.whole(image))
            labels.append(native_labels(label).short())
    return scenes, labels, size_batches([tuple(s.shape[-2:]) for s in scenes], batch)


def size_batches(sizes: list[tuple[int, int]], batch: int = 16) -> list[list[int]]:
    """Indices grouped by size, in order of first appearance, then cut into batches of at most `batch`: a batch of scenes is one tensor."""
    groups: dict[tuple[int, int], list[int]] = {}
    for i, size in enumerate(sizes):
        groups.setdefault(size, []).append(i)
    return [members[k:k + batch] for members in groups.values() for k in range(0, len(members), batch)]


def reuse(adapter: Adapter, kept: Path, out: Path, device: str, steps: int = STEPS):
    """The canvas probe a finished run of this task kept (bench run --reuse-heads), if it was trained exactly as this run would train it:
    the same steps, training scenes and episodes (canvas_probe.json). Returns it in evaluation mode with its files copied to out, or None."""
    from canvit_pytorch.benchmarks import ade20k
    from canvit_pytorch.probes import SegmentationProbe

    record_path, weights = kept / "canvas_probe.json", kept / "canvas_probe.pt"
    if not (record_path.exists() and weights.exists()):
        print(f"no kept canvas probe in {kept}: training one", flush=True)
        return None
    found = json.loads(record_path.read_text())
    wanted = {"steps": steps, "train_scene": TRAIN_SCENE, "episode": policies.episode_spec(adapter.record)}
    if any(found.get(name) != value for name, value in wanted.items()):
        print(f"the kept canvas probe in {kept} was trained otherwise ({ {name: found.get(name) for name in wanted} }): training one", flush=True)
        return None
    from canvit_pytorch.specialize.ade20k.config import ProbeTrainingConfig

    adapter.keep_canvas = True
    probe = SegmentationProbe(embed_dim=canvas_channels(adapter), num_classes=ade20k.NUM_CLASSES, dropout=0.1, use_ln=True).to(device)
    probe.load_state_dict(torch.load(weights, map_location=device))
    out.mkdir(parents=True, exist_ok=True)
    config = ProbeTrainingConfig(output_dir=out, device=device, seed=0, num_steps=steps, num_workers=episodes.loader_workers())
    NormMoments(fixed_canvas_maps(adapter, config, wanted["episode"], device), probe.ln.eps).set(probe)      # precise BatchNorm statistics
    torch.save({k: v.detach().cpu() for k, v in probe.state_dict().items()}, out / weights.name)
    (out / record_path.name).write_text(json.dumps({**found, "batchnorm": PRECISE_BN_TEXT, "probe_weights": "kept from the run before; its selection is that run's"}, indent=1))
    print(f"using the canvas probe kept in {kept} (selected at step {found.get('selected_step')}), with precise BatchNorm statistics", flush=True)
    return probe.eval().requires_grad_(False)


@torch.enable_grad()      # the caller evaluates under no_grad
def train(adapter: Adapter, pairs: list[tuple[Path, Path]], out: Path, device: str, steps: int = STEPS, seed: int = 0, square: bool = False):
    """Trains on ADE20K training, selects on the given validation images as the task scores them, and returns the selected probe in evaluation mode."""
    from canvit_pytorch.benchmarks import ade20k
    from canvit_pytorch.probes import SegmentationProbe
    from canvit_pytorch.specialize.ade20k.config import ProbeTrainingConfig
    from dinov3.eval.segmentation.schedulers import WarmupOneCycleLR

    spec = policies.episode_spec(adapter.record)
    config = ProbeTrainingConfig(output_dir=out, device=device, seed=seed, num_steps=steps, num_workers=episodes.loader_workers(), warmup_steps=min(1500, max(steps // 4, 1)))
    adapter.keep_canvas = True
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    probe = SegmentationProbe(embed_dim=canvas_channels(adapter), num_classes=ade20k.NUM_CLASSES, dropout=config.dropout, use_ln=True).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=config.peak_lr, weight_decay=config.weight_decay)
    scheduler = WarmupOneCycleLR(optimizer, max_lr=config.peak_lr, total_steps=steps, warmup_iters=config.warmup_steps, warmup_ratio=config.warmup_start_lr_fraction,
                                 pct_start=0, anneal_strategy="cos", final_div_factor=float("inf"), use_beta1=False, update_momentum=False)
    batches = training_batches(adapter, config)
    native = getattr(adapter, "native", False) and not square       # the whole-image table at the image's own aspect (segmentation.py)
    if native:
        scenes, labels, groups = load_validation_native(adapter, pairs, config.batch_size)
        rng_selection = policies.rng_for("selection", "ade-probe-validation")
        chosen = [policies.draw_episodes(spec, len(members), rng_selection, select=True) for members in groups]
    else:
        scenes, labels = load_validation(adapter, pairs, ade20k.evaluation_transform(config.scene_size_px), square)
        chosen = episodes.selection_plans(spec, len(scenes), config.batch_size, "ade-probe-validation")
    best = {"miou": -1.0, "step": -1, "state": None}
    history, began = [], time.perf_counter()
    reader = lambda state: adapter.canvas(state).to(device)  # noqa: E731     (a model may hand its canvas back on the CPU)
    moments = NormMoments(fixed_canvas_maps(adapter, config, spec, device), probe.ln.eps)
    print(f"precise BatchNorm moments from {PRECISE_BN_BATCHES} training batches, {time.perf_counter() - began:.0f} s", flush=True)

    @torch.no_grad()
    def validate(step: int) -> float:
        moments.set(probe)      # precise BatchNorm statistics for the probe as it is now
        probe.eval()
        meter = ade20k.MeanIoU(device=device)
        size = config.batch_size
        if native:      # batches of one scene size, rolled out together while the size holds; each prediction at its label's own size
            first = 0
            while first < len(chosen):
                shape = tuple(scenes[groups[first][0]].shape[-2:])
                last = first
                while last + 1 < len(chosen) and last + 1 - first < episodes.ROLLOUT_BATCHES and tuple(scenes[groups[last + 1][0]].shape[-2:]) == shape:
                    last += 1
                group = range(first, last + 1)
                parts = [torch.stack([scenes[j] for j in groups[i]]) for i in group]
                for i, (maps, targets) in zip(group, episodes.rollout(adapter, parts, [chosen[i] for i in group], reader, last_only=True)):
                    found = probe(maps[-1].to(device)).argmax(1)
                    for row, index in enumerate(targets[-1]):
                        target = labels[groups[i][int(index)]].long().to(device)
                        target[target < 0] = ade20k.IGNORE_LABEL
                        meter.update(resize_labels(found[row:row + 1], target.shape), target[None])
                first = last + 1
        for first in range(0, len(chosen) if not native else 0, episodes.ROLLOUT_BATCHES):
            group = range(first, min(first + episodes.ROLLOUT_BATCHES, len(chosen)))
            parts = [scenes[i * size:(i + 1) * size] for i in group]
            for i, (maps, targets) in zip(group, episodes.rollout(adapter, parts, [chosen[i] for i in group], reader, last_only=True)):
                target = labels[i * size:(i + 1) * size][torch.as_tensor(targets[-1])].long().to(device)
                target[target < 0] = ade20k.IGNORE_LABEL
                meter.update(resize_labels(probe(maps[-1].to(device)).argmax(1), target.shape[1:]), target)
        value = meter.compute()
        if value > best["miou"]:
            best.update(miou=value, step=step, state={k: v.detach().cpu().clone() for k, v in probe.state_dict().items()})
        history.append({"step": step, "validation_miou": 100 * value, "seconds": round(time.perf_counter() - began, 1)})
        print(f"probe step {step}: validation mIoU {100 * value:.2f} on the last graded glimpse, best {100 * best['miou']:.2f} at step {best['step']}, {time.perf_counter() - began:.0f} s", flush=True)
        return value

    pending: list = []
    for step in range(steps):
        if not pending:      # the next training batches, rolled out together (episodes.ROLLOUT_BATCHES)
            drawn = [next(batches) for _ in range(min(episodes.ROLLOUT_BATCHES, steps - step))]
            plans = episodes.training_plans(spec, [len(crops) for crops, _ in drawn], rng)
            rolled = episodes.rollout(adapter, [scenes_from_crops(crops.to(device, non_blocking=True)) for crops, _ in drawn], plans, reader)
            pending = [(maps, targets, label.to(device, non_blocking=True)) for (maps, targets), (_, label) in zip(rolled, drawn)]
        if step % VALIDATE_EVERY == 0:
            validate(step)
        maps, targets, target = pending.pop(0)
        probe.train()
        logits = probe_maps(probe, maps)
        truth = target[torch.as_tensor(targets, device=device)]                      # (P, B, h, w): the truth each map is scored against
        truth = resize_labels(truth.flatten(0, 1), logits.shape[-2:]).view(*truth.shape[:2], *logits.shape[-2:])   # not `labels`: validate() reads that name
        loss = map_losses(logits, truth, ade20k.IGNORE_LABEL).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if (step + 1) % 100 == 0:
            print(f"probe step {step + 1}: loss {float(loss):.3f}, {time.perf_counter() - began:.0f} s", flush=True)
    validate(steps)
    probe.load_state_dict(best["state"])
    probe.eval().requires_grad_(False)
    torch.save(best["state"], out / "canvas_probe.pt")
    (out / "canvas_probe.json").write_text(json.dumps({"steps": steps, "selected_step": best["step"], "validation_images": len(scenes), "validation_scene": "centre square" if square else ("whole, aspect kept" if native else "512 squash"), "train_scene": TRAIN_SCENE, "batchnorm": PRECISE_BN_TEXT,
                                                       "episode": spec, "episode_text": policies.describe_episode(spec), "validation_miou": 100 * best["miou"], "seconds": time.perf_counter() - began, "history": history}, indent=1))
    return probe


# The ADE20K probe on a teacher's own features, for a teacher with no released one (bench/teachers.py, ade_probe ""). DINOv3's released
# probe (canvit/probe-ade20k-40k-dv3b-512px) reads its map at 512 px; this one is trained the same way on the teacher's map at 512 px.
TEACHER_SIDE = 512
TEACHER_FILTER = "PIL.BILINEAR"      # CanViT's own filter, with which its DINOv3 probes were trained


def teacher_probe_name(square: bool, steps: int) -> str:
    """The kept file's name, in the teacher's folder of the store (bench/dispatch.py teacher_head repeats it)."""
    return f"ade_teacher_probe_{'square' if square else 'squash'}_{steps}"


@torch.enable_grad()      # the caller evaluates under no_grad
def teacher_probe(teacher, spec, pairs: list[tuple[Path, Path]], store: Path | None, out: Path, device: str, steps: int = STEPS, seed: int = 0, square: bool = False,
                  keep: bool = True):
    """The ADE20K probe on the teacher's features, for a teacher without a released one: kept in its folder of the store (store/<name>.pt
    and .json) and taken from there, or trained as the canvas probe is (CanViT's probe code and numbers: 40,000 steps, batch 16, AdamW,
    warm-up then a cosine, dropout 0.1, a LayerNorm before the head), on the teacher's 32 x 32 map of DINOv3's segmentation training
    augmentation at 512 px with a bilinear filter, and selected on the given validation images as the task scores them (each table its
    own). Only a probe trained for the protocol's steps on every validation image is kept (keep), and the first one stays. Returns the
    probe in evaluation mode; writes its record to out/teacher_probe.json."""
    from canvit_pytorch.benchmarks import ade20k
    from canvit_pytorch.benchmarks.ade20k import ADE20kDataset, dataset_root
    from canvit_pytorch.probes import SegmentationProbe
    from canvit_pytorch.specialize.ade20k.config import ProbeTrainingConfig
    from dinov3.eval.segmentation.schedulers import WarmupOneCycleLR

    from .segmentation import cut

    name = teacher_probe_name(square, steps)
    # "_precise_bn": with precise BatchNorm statistics (NormMoments). A probe kept before them gives its weights, its statistics set again.
    before = store / f"{name}.pt" if store is not None else None
    kept = store / f"{name}_precise_bn.pt" if store is not None else None
    grid = TEACHER_SIDE // 16
    config = ProbeTrainingConfig(output_dir=out, device=device, seed=seed, num_steps=steps, num_workers=episodes.loader_workers(), warmup_steps=min(1500, max(steps // 4, 1)))

    @torch.no_grad()
    def teacher_map(images: torch.Tensor, bf16: bool = False) -> torch.Tensor:
        """The teacher's map; bf16: under bfloat16 autocast, as CanViT's probe code computes its training features (feature_dtype), on
        which DINOv3's released probe was trained. The validation maps that select the probe are float32, as the task scores it."""
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
            return teacher(images.float().to(device)).patches.reshape(len(images), grid, grid, -1).float()

    def fixed_teacher_maps():
        """The teacher's float32 maps of PRECISE_BN_BATCHES fixed training batches (NormMoments), as the probe reads them when it scores."""
        dataset = ADE20kDataset(root=dataset_root(), split="training", transform=Augmentation(config, TEACHER_SIDE, TEACHER_FILTER))
        loader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True, pin_memory=device.startswith("cuda"),
                                             generator=torch.Generator().manual_seed(PRECISE_BN_SEED), **(episodes.loader_options() | {"persistent_workers": False}))
        for _, (crops, _) in zip(range(PRECISE_BN_BATCHES), loader):
            yield teacher_map(crops)[None]

    if kept is not None and (kept.exists() or before.exists()):
        source = kept if kept.exists() else before
        probe = SegmentationProbe(embed_dim=spec.dim, num_classes=ade20k.NUM_CLASSES, dropout=0.1, use_ln=True).to(device)
        probe.load_state_dict(torch.load(source, map_location=device))
        found = json.loads(source.with_suffix(".json").read_text())
        if source == before:
            NormMoments(fixed_teacher_maps(), probe.ln.eps).set(probe)
            found = {**found, "batchnorm": PRECISE_BN_TEXT}
            if keep:
                torch.save({k: v.detach().cpu() for k, v in probe.state_dict().items()}, kept.with_suffix(".tmp"))
                kept.with_suffix(".tmp").replace(kept)
                kept.with_suffix(".json").write_text(json.dumps(found, indent=1))
            print(f"the teacher probe kept at {before}, with precise BatchNorm statistics", flush=True)
        else:
            print(f"using the teacher probe kept at {kept}", flush=True)
        (out / "teacher_probe.json").write_text(json.dumps({**found, "kept": str(kept if kept.exists() else source)}, indent=1))
        return probe.eval().requires_grad_(False)
    torch.manual_seed(seed)
    probe = SegmentationProbe(embed_dim=spec.dim, num_classes=ade20k.NUM_CLASSES, dropout=config.dropout, use_ln=True).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=config.peak_lr, weight_decay=config.weight_decay)
    scheduler = WarmupOneCycleLR(optimizer, max_lr=config.peak_lr, total_steps=steps, warmup_iters=config.warmup_steps, warmup_ratio=config.warmup_start_lr_fraction,
                                 pct_start=0, anneal_strategy="cos", final_div_factor=float("inf"), use_beta1=False, update_momentum=False)
    dataset = ADE20kDataset(root=dataset_root(), split="training", transform=Augmentation(config, TEACHER_SIDE, TEACHER_FILTER))
    loader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True, pin_memory=device.startswith("cuda"), **episodes.loader_options())
    import itertools

    batches = itertools.chain.from_iterable(itertools.repeat(loader))
    transform = ade20k.evaluation_transform(TEACHER_SIDE)

    # The validation images' teacher maps, once (float16 on the CPU: 2,000 maps are 3 GB), and their labels at 512 px.
    maps, labels = [], []
    for image_path, label_path in pairs:
        with Image.open(image_path) as image, Image.open(label_path) as label:
            image, label = cut(image.convert("RGB"), label, square)
            normalized, target = transform(image, label)
        maps.append(teacher_map(normalized[None])[0].half().cpu())
        labels.append(target.short())
    maps, labels = torch.stack(maps), torch.stack(labels)
    best = {"miou": -1.0, "step": -1, "state": None}
    history, began = [], time.perf_counter()
    moments = NormMoments(fixed_teacher_maps(), probe.ln.eps)

    @torch.no_grad()
    def validate(step: int) -> None:
        moments.set(probe)      # precise BatchNorm statistics for the probe as it is now
        probe.eval()
        meter = ade20k.MeanIoU(device=device)
        for first in range(0, len(maps), config.batch_size):
            target = labels[first:first + config.batch_size].long().to(device)
            target[target < 0] = ade20k.IGNORE_LABEL
            meter.update(resize_labels(probe(maps[first:first + config.batch_size].float().to(device)).argmax(1), target.shape[1:]), target)
        value = meter.compute()
        if value > best["miou"]:
            best.update(miou=value, step=step, state={k: v.detach().cpu().clone() for k, v in probe.state_dict().items()})
        history.append({"step": step, "validation_miou": 100 * value, "seconds": round(time.perf_counter() - began, 1)})
        print(f"teacher probe step {step}: validation mIoU {100 * value:.2f}, best {100 * best['miou']:.2f} at step {best['step']}, {time.perf_counter() - began:.0f} s", flush=True)

    for step in range(steps):
        if step % VALIDATE_EVERY == 0:
            validate(step)
        crops, target = next(batches)
        features = teacher_map(crops, bf16=True)
        probe.train()
        logits = probe_maps(probe, features[None])
        target = target.to(device, non_blocking=True)[None]
        target = resize_labels(target.flatten(0, 1), logits.shape[-2:]).view(*target.shape[:2], *logits.shape[-2:])
        loss = map_losses(logits, target, ade20k.IGNORE_LABEL).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if (step + 1) % 100 == 0:
            print(f"teacher probe step {step + 1}: loss {float(loss):.3f}, {time.perf_counter() - began:.0f} s", flush=True)
    validate(steps)
    probe.load_state_dict(best["state"])
    probe.eval().requires_grad_(False)
    found = {"teacher": spec.id, "steps": steps, "selected_step": best["step"], "validation_images": len(maps), "validation_scene": "centre square" if square else "512 squash",
             "train_scene": f"DINOv3's segmentation augmentation at {TEACHER_SIDE} px, {TEACHER_FILTER}", "train_features": "bfloat16 autocast", "batchnorm": PRECISE_BN_TEXT, "validation_miou": 100 * best["miou"],
             "seconds": time.perf_counter() - began, "history": history}
    (out / "teacher_probe.json").write_text(json.dumps(found, indent=1))
    if keep and kept is not None and not kept.exists():
        kept.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best["state"], kept.with_suffix(".tmp"))
        kept.with_suffix(".tmp").replace(kept)
        kept.with_suffix(".json").write_text(json.dumps(found, indent=1))
    return probe
