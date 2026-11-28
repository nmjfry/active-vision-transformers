"""Action recognition on Something-Something V2 (DINOv3 paper, arXiv 2508.10104, App. D.6): attentive probes read on the model's output.

The probe as the paper states it: 16 frames at random temporal locations, a spatial crop of 40-100% of the area shared across the frames, each
frame an independent 256 x 256 image giving 16 x 16 teacher patch features; projected to 1024 dimensions, a flat sequence of 4,096 tokens; four
self-attention blocks; the timestamp and spatial coordinates injected both as an additive sine-cosine embedding and as a 3D factorized RoPE with
random spatial rotations in each attention head; a cross-attention block with one learnable query; a linear layer. 20 epochs at batch 64, cross
entropy, 90% of the training set to update and 10% to choose among learning rates 1e-4 to 5e-3 and weight decays 1e-3 to 1e-1. Inference: the
first frame, the last frame and uniform steps between, the largest centre square, one clip per video.

Two probes, one job each: the teacher's, trained on teacher features once and kept for every later model; and the model's own, trained on
the model's output as the paper trains one per backbone. The model's probe learns from looks of the model's own training policy
(policies.head_policies: U-IID for models trained on it, R-IID for CanViT's recipe) with K drawn from 1, 2, 4 and keep or
reset drawn per batch, the outputs the rows are scored on, so one probe serves every row.

Where this departs from the paper: all 18 settings train for the first 2 epochs on the same batches and the best one continues to 20, because
training all 18 for 20 epochs takes about four times as long. The training crop is a square (no aspect change anywhere; the
paper states only the area): its side is sqrt(u) of the frame's short side, u drawn from 0.4 to 1, at a random place, so the largest square,
the one scored, is the crop at u = 1. Global batch 64 on any number of GPUs and nodes. On a node of 4 GPUs each GPU decodes, and for the model's probe rolls out, a
quarter of every batch; the settings are spread over the GPUs, then the chosen one trains data-parallel. The paper gives no learning rate
schedule or RoPE periods; these are one warm-up epoch then a cosine, and DINOv3's RoPE base of 100.

The model sees the same 16 frames, K glimpses per frame, and its output is read once per frame and averaged from 32 x 32 to 16 x 16. Its
frames are cut from the decoded frame and resized once to the model's scene with the model's filter, not taken from the
teacher's 256 x 256 frames. The features are not kept. SSv2 is under a research licence, so everything this job writes is readable by its
owner alone."""
from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import random
import re
import time

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import colors, policies, teachers
from .adapter import Adapter

FRAMES = 16
TEACHER_PX = 256
SIDE = 16
TOKENS = FRAMES * SIDE * SIDE
WIDTH = 1024
HEADS = 16
DEPTH = 4
EPOCHS = 20
SWEEP_EPOCHS = 2
BATCH = 64
LEARNING_RATES = (1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3)
WEIGHT_DECAYS = (1e-3, 1e-2, 1e-1)
ROPE_BASE = 100.0
PAGE_COUNT = 12
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def decode(path: Path) -> list[np.ndarray]:
    import av

    av.logging.restore_default_callback()    # the Python log callback can deadlock decoder threads
    av.logging.set_libav_level(av.logging.PANIC)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1  # the data loader already runs one decoder per worker
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]


# "Their preferable" (task ssv2_whole): the whole frame squashed to the square. Its probes are trained on squashed crops:
# a separate teacher probe and a separate model probe. Set by run(whole=True); one task per job process.
WHOLE = False
# The model's frames come straight from the decoded frame at the model's side and filter; results and probe records say so.
MODEL_SCENE = "original to scene"


def crop_box(height: int, width: int, rng: random.Random | None) -> tuple[int, int, int, int]:
    """(top, left, h, w), shared across the frames. Centre square: always a square, so resizing it keeps the aspect; training takes 40-100%
    of the largest square's area at a random place, inference the largest centre square. Whole frame (WHOLE): training takes 40-100% of
    the frame's area at the frame's aspect at a random place, inference the whole frame; either is then squashed to the square."""
    short = min(height, width)
    if WHOLE:
        if rng is None:
            return 0, 0, height, width
        scale = math.sqrt(rng.uniform(0.4, 1.0))
        h, w = max(1, min(height, int(round(height * scale)))), max(1, min(width, int(round(width * scale))))
        return rng.randint(0, height - h), rng.randint(0, width - w), h, w
    if rng is None:
        return (height - short) // 2, (width - short) // 2, short, short
    side = max(1, min(short, int(round(short * math.sqrt(rng.uniform(0.4, 1.0))))))
    return rng.randint(0, height - side), rng.randint(0, width - side), side, side


class Clips(torch.utils.data.Dataset):
    """The teacher's frames (16, 3, 256, 256) uint8, positions (4,096, 3) of time, row and column in [0, 1], the label, the index, and with
    scene=(side, PIL filter) the model's frames (16, 3, side, side) uint8 cut from the same place and resized once from the decoded frame
    (else an empty tensor)."""

    def __init__(self, root: Path, rows: list[dict], label_ids: dict, seed: int | None, scene: tuple[int, int] | None = None):
        self.root, self.rows, self.label_ids, self.seed, self.scene = root, rows, label_ids, seed, scene
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        frames = decode(self.root / "videos/20bn-something-something-v2" / f"{row['id']}.webm")
        training = self.seed is not None
        rng = random.Random(f"{self.seed}-{self.epoch}-{index}") if training else None
        picks = np.sort([rng.randrange(len(frames)) for _ in range(FRAMES)]) if training else np.linspace(0, len(frames) - 1, FRAMES).round().astype(int)
        height, width = frames[0].shape[:2]
        top, left, h, w = crop_box(height, width, rng)
        cut = [np.ascontiguousarray(frames[int(pick)][top:top + h, left:left + w]) for pick in picks]
        chosen = torch.from_numpy(np.stack(cut)).permute(0, 3, 1, 2)
        clip = F.interpolate(chosen.float(), size=(TEACHER_PX, TEACHER_PX), mode="bicubic", align_corners=False, antialias=True).clamp(0, 255).round().byte()
        scenes = torch.zeros(0, dtype=torch.uint8)
        if self.scene is not None:
            side, scene_filter = self.scene
            scenes = torch.from_numpy(np.stack([np.asarray(Image.fromarray(frame).resize((side, side), scene_filter)) for frame in cut])).permute(0, 3, 1, 2).contiguous()
        times = torch.tensor(picks / max(len(frames) - 1, 1), dtype=torch.float32)
        rows_ = (top + (torch.arange(SIDE) + 0.5) / SIDE * h) / height
        cols = (left + (torch.arange(SIDE) + 0.5) / SIDE * w) / width
        t_, y_, x_ = torch.meshgrid(times, rows_.float(), cols.float(), indexing="ij")
        return clip, torch.stack([t_, y_, x_], -1).reshape(TOKENS, 3), self.label_ids[row["template"].replace("[", "").replace("]", "")], index, scenes


def sine_cosine(positions: torch.Tensor, width: int) -> torch.Tensor:
    """(B, N, 3) in [0, 1] -> (B, N, width): an additive embedding, one third of the width per axis."""
    part = width // 3 // 2
    scales = 2.0 ** torch.linspace(0.0, 8.0, part, device=positions.device)
    angles = positions[..., None] * scales * math.pi
    code = torch.cat([angles.sin(), angles.cos()], -1).flatten(-2)
    return F.pad(code, (0, width - code.shape[-1]))


class FactorizedRope(nn.Module):
    """3D factorized RoPE: the head dimensions split among time, row and column. Each head rotates (row, col) by its own random angle."""

    def __init__(self, heads: int, head_dim: int):
        super().__init__()
        self.pairs = head_dim // 3 // 2
        periods = ROPE_BASE ** (torch.arange(self.pairs).float() / self.pairs)
        self.register_buffer("periods", periods)
        self.register_buffer("angles", torch.rand(heads) * 2 * math.pi)

    def phases(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, N, 3) -> sin and cos, each (B, heads, N, 3 * pairs)."""
        coords = positions * 2 - 1
        c, s = self.angles.cos()[None, :, None], self.angles.sin()[None, :, None]
        t = coords[:, None, :, 0].expand(-1, len(self.angles), -1)
        y = c * coords[:, None, :, 1] - s * coords[:, None, :, 2]
        x = s * coords[:, None, :, 1] + c * coords[:, None, :, 2]
        angles = torch.stack([t, y, x], -1)[..., None] * 2 * math.pi / self.periods
        angles = angles.flatten(-2)
        return angles.sin(), angles.cos()


def rotate(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    """x (B, heads, N, head_dim): the leading pairs of dimensions rotate; any left over stay as they are."""
    n = sin.shape[-1]
    a, b, rest = x[..., :n], x[..., n:2 * n], x[..., 2 * n:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos, rest], -1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.query_key_value = nn.Linear(WIDTH, 3 * WIDTH)
        self.project = nn.Linear(WIDTH, WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = self.query_key_value(self.norm1(x)).reshape(b, n, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(rotate(q, sin, cos), rotate(k, sin, cos), v)
        x = x + self.project(attended.transpose(1, 2).reshape(b, n, WIDTH))
        return x + self.mlp(self.norm2(x))


class AttentiveProbe(nn.Module):
    def __init__(self, dim: int, classes: int):
        super().__init__()
        self.project = nn.Linear(dim, WIDTH)
        self.rope = FactorizedRope(HEADS, WIDTH // HEADS)
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(WIDTH)
        self.query = nn.Parameter(torch.randn(1, 1, WIDTH) * 0.02)
        self.to_key = nn.Linear(WIDTH, WIDTH)
        self.to_query = nn.Linear(WIDTH, WIDTH)
        self.to_value = nn.Linear(WIDTH, WIDTH)
        self.after = nn.Linear(WIDTH, WIDTH)
        self.cross_norm = nn.LayerNorm(WIDTH)
        self.cross_mlp = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))
        self.head = nn.Linear(WIDTH, classes)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor, want_attention: bool = False):
        x = self.project(tokens.float()) + sine_cosine(positions, WIDTH)
        sin, cos = self.rope.phases(positions)
        for block in self.blocks:
            x = block(x, sin, cos)
        x = self.norm(x)
        b, n, _ = x.shape
        query = self.to_query(self.query.expand(b, -1, -1)).reshape(b, 1, HEADS, -1).transpose(1, 2)
        key = self.to_key(x).reshape(b, n, HEADS, -1).transpose(1, 2)
        value = self.to_value(x).reshape(b, n, HEADS, -1).transpose(1, 2)
        weights = (query @ key.transpose(-1, -2) / math.sqrt(WIDTH // HEADS)).softmax(-1)
        pooled = self.query.expand(b, -1, -1) + self.after((weights @ value).transpose(1, 2).reshape(b, 1, WIDTH))
        pooled = pooled + self.cross_mlp(self.cross_norm(pooled))
        logits = self.head(pooled[:, 0])
        return (logits, weights.mean(1)[:, 0]) if want_attention else logits


def learning_rate(lr: float, step: int, steps_per_epoch: int, total: int) -> float:
    if step < steps_per_epoch:
        return lr * (step + 1) / steps_per_epoch
    return lr * 0.5 * (1 + math.cos(math.pi * (step - steps_per_epoch) / max(total - steps_per_epoch, 1)))


def pool(grids: torch.Tensor) -> torch.Tensor:
    """(B, 32, 32, D) -> (B, 16, 16, D)."""
    return F.avg_pool2d(grids.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)


def jpeg_bytes(array: np.ndarray, quality: int = 80) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


class Group:
    """The ranks of a multi-GPU job, or one process."""

    def __init__(self, device: str):
        import torch.distributed as dist

        self.dist = dist if dist.is_available() and dist.is_initialized() else None
        self.rank = self.dist.get_rank() if self.dist else 0
        self.size = self.dist.get_world_size() if self.dist else 1
        self.main = self.rank == 0
        self.device = device

    def barrier(self) -> None:
        if self.dist:
            self.dist.barrier()

    def sum(self, values: list[float]) -> list[float]:
        if not self.dist:
            return values
        tensor = torch.tensor(values, dtype=torch.float64, device=self.device)
        self.dist.all_reduce(tensor)
        return tensor.tolist()

    def gather(self, item) -> list:
        if not self.dist:
            return [item]
        found = [None] * self.size
        self.dist.all_gather_object(found, item)
        return found


def train_probe(group: Group, root: Path, label_ids: dict, classes: list[str], update_rows: list[dict], held_out: list[dict], features, store: Path, name: str, epochs: int, sweep_epochs: int,
                scene: tuple[int, int] | None = None, dim: int = 768):
    """An attentive probe on whatever features(clips, names, epoch, number) gives: the teacher's patches or the model's output. Kept in the
    store under name, and taken from there when an earlier job trained it.

    Each rank decodes and computes features for a quarter of every batch. While the 18 settings are compared, the quarters are gathered so
    that every setting sees the whole batch of 64; the chosen setting then trains data-parallel on the quarters."""
    from torch.nn.parallel import DistributedDataParallel

    device = group.device
    kept = store / f"{name}.pt"
    if kept.exists():
        probe = AttentiveProbe(dim, len(classes)).to(device)
        probe.load_state_dict(torch.load(kept, map_location=device))
        if group.main:
            print(f"using the probe kept at {kept}", flush=True)
        return probe.eval().requires_grad_(False), json.loads(kept.with_suffix(".json").read_text())
    work = store / f"{name}.training"
    if group.main:
        work.mkdir(parents=True, exist_ok=True)
    group.barrier()
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda"))  # noqa: E731
    steps_per_epoch = max(len(update_rows) // BATCH, 1)
    total_steps = epochs * steps_per_epoch
    settings = [(lr, wd) for lr in LEARNING_RATES for wd in WEIGHT_DECAYS]
    mine = [i for i in range(len(settings)) if i % group.size == group.rank]
    # The batch of 64 is the protocol's: 12 ranks would make it 60 and stretch the epoch past the schedule's steps.
    assert BATCH % group.size == 0, f"{group.size} ranks do not divide the batch of {BATCH}: use 1, 2, 4, 8 or 16 GPUs"
    share = BATCH // group.size

    def gathered(*tensors):
        """Each rank's quarter of a batch -> the whole batch on every rank, in the same order."""
        if not group.dist:
            return tensors
        out = []
        for tensor in tensors:
            parts = [torch.empty_like(tensor) for _ in range(group.size)]
            group.dist.all_gather(parts, tensor.contiguous())
            out.append(torch.cat(parts))
        return out

    def quarters(rows, seed, epoch, shuffle):
        data = Clips(root, rows, label_ids, seed, scene)
        data.epoch = epoch
        sampler = torch.utils.data.DistributedSampler(data, num_replicas=group.size, rank=group.rank, shuffle=shuffle, seed=0, drop_last=True)
        sampler.set_epoch(epoch)
        return torch.utils.data.DataLoader(data, batch_size=share, sampler=sampler, drop_last=True, num_workers=8 if scene else 20, pin_memory=True), rows

    def member(index: int, state=None, optimizer_state=None, parallel=False):
        torch.manual_seed(index)
        probe = AttentiveProbe(dim, len(classes)).to(device)
        if state is not None:
            probe.load_state_dict(state)
        optimizer = torch.optim.AdamW(probe.parameters(), lr=settings[index][0], weight_decay=settings[index][1])
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
        index_ = torch.device(device).index
        model = DistributedDataParallel(probe, device_ids=None if index_ is None else [index_]) if parallel and group.size > 1 else probe
        return {"index": index, "lr": settings[index][0], "wd": settings[index][1], "probe": probe, "model": model, "optimizer": optimizer}

    chosen_file, sweep_file = work / "chosen.pt", work / f"sweep_rank{group.rank}.pt"
    table, start_epoch = [], 0
    if chosen_file.exists():
        saved = torch.load(chosen_file, map_location=device)
        members = [member(saved["index"], saved["probe"], saved["optimizer"], parallel=True)]
        start_epoch, table = saved["epoch"], saved["table"]
    elif sweep_file.exists():
        saved = torch.load(sweep_file, map_location=device)
        members = [member(i, s, o) for i, s, o in zip(saved["indices"], saved["probes"], saved["optimizers"], strict=True)]
        start_epoch = saved["epoch"]
    else:
        members = [member(i) for i in mine]
    if start_epoch and group.main:
        print(f"resumed at epoch {start_epoch} with {len(members)} setting(s) per rank", flush=True)

    @torch.no_grad()
    def held_out_accuracy(probes: list) -> list[float]:
        """Each setting's top-1 on the held-out videos; features are computed once, a quarter per rank, and shared."""
        right, seen = [0] * len(probes), 0
        for probe in probes:
            probe.eval()
        loader, rows_ = quarters(held_out, None, 0, False)
        for number, (clips, positions, labels, indices, scenes) in enumerate(loader):
            tokens = features(clips, scenes, [rows_[i]["id"] for i in indices.tolist()], -1, number)
            tokens, positions, labels = gathered(tokens.to(torch.bfloat16), positions.to(device), labels.to(device))
            for i, probe in enumerate(probes):
                with autocast():
                    right[i] += int((probe(tokens.float(), positions).argmax(1) == labels).sum())
            seen += len(labels)
        return [100 * r / max(seen, 1) for r in right]

    def choose():
        scores = held_out_accuracy([m["probe"] for m in members])
        entries = [{"index": m["index"], "lr": m["lr"], "wd": m["wd"], "held_out_top1": score} for m, score in zip(members, scores, strict=True)]
        found = sorted((entry for part in group.gather(entries) for entry in part), key=lambda e: e["index"])
        best = max(found, key=lambda e: (e["held_out_top1"], -e["index"]))
        handoff = work / "handoff.pt"
        owner = [m for m in members if m["index"] == best["index"]]
        if owner:
            torch.save({"probe": owner[0]["probe"].state_dict(), "optimizer": owner[0]["optimizer"].state_dict()}, handoff)
        group.barrier()
        saved = torch.load(handoff, map_location=device)
        if group.main:
            print(f"chose lr {best['lr']}, weight decay {best['wd']}: {json.dumps(found)}", flush=True)
        return found, member(best["index"], saved["probe"], saved["optimizer"], parallel=True)

    began = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        sweeping = epoch < sweep_epochs
        loader, rows_ = quarters(update_rows, 0, epoch, True)
        for number, (clips, positions, labels, indices, scenes) in enumerate(loader):
            step = epoch * steps_per_epoch + number
            tokens = features(clips, scenes, [rows_[i]["id"] for i in indices.tolist()], epoch, number)
            positions, labels = positions.to(device), labels.to(device)
            if sweeping:
                tokens, positions, labels = gathered(tokens.to(torch.bfloat16), positions, labels)
                tokens = tokens.float()
            total = 0.0
            for m in members:
                m["model"].train()
                for param_group in m["optimizer"].param_groups:
                    param_group["lr"] = learning_rate(m["lr"], step, steps_per_epoch, total_steps)
                with autocast():
                    loss = F.cross_entropy(m["model"](tokens, positions), labels)
                m["optimizer"].zero_grad(set_to_none=True)
                loss.backward()
                m["optimizer"].step()
                total += float(loss.detach())
            if group.main and ((number + 1) % 100 == 0 or number + 1 == len(loader)):
                print(f"epoch {epoch + 1} step {number + 1}/{len(loader)}: mean loss {total / max(len(members), 1):.3f}, {len(members)} setting(s) on this rank, {group.size} rank(s), {time.perf_counter() - began:.0f} s", flush=True)
        if sweeping and epoch + 1 == sweep_epochs:
            table, chosen = choose()
            members = [chosen]
        if not sweeping or epoch + 1 == sweep_epochs:
            if group.main:
                torch.save({"epoch": epoch + 1, "index": members[0]["index"], "table": table, "probe": members[0]["probe"].state_dict(), "optimizer": members[0]["optimizer"].state_dict()}, chosen_file.with_suffix(".tmp"))
                chosen_file.with_suffix(".tmp").replace(chosen_file)
        else:
            torch.save({"epoch": epoch + 1, "indices": [m["index"] for m in members], "probes": [m["probe"].state_dict() for m in members], "optimizers": [m["optimizer"].state_dict() for m in members]}, sweep_file.with_suffix(".tmp"))
            sweep_file.with_suffix(".tmp").replace(sweep_file)
        group.barrier()
    if len(members) > 1 or not table:      # a run too short to reach the choice
        table, chosen = choose()
        members = [chosen]
    probe = members[0]["probe"].eval().requires_grad_(False)
    record = {"epochs": epochs, "sweep_epochs": sweep_epochs, "train_crop": "40-100% of the frame's area at its aspect, squashed to the square" if WHOLE else "square, 40-100% of the largest square", "chosen": {"lr": members[0]["lr"], "wd": members[0]["wd"]}, "held_out": table, "update_videos": len(update_rows), "ranks": group.size, "seconds": time.perf_counter() - began}
    if group.main:
        torch.save(probe.state_dict(), kept.with_suffix(".tmp"))
        kept.with_suffix(".tmp").replace(kept)
        kept.with_suffix(".json").write_text(json.dumps(record, indent=1))
    group.barrier()
    return probe, record


TRAIN_BUDGETS = (1, 2, 4)


def run(adapter: Adapter, root: Path, out: Path, rows: list[tuple[str, int, int]], limit: int | None, teacher, device: str, train_videos: int | None = None, epochs: int = EPOCHS, sweep_epochs: int = SWEEP_EPOCHS, store: Path | None = None, batch: int = 32, own: str | None = None, whole: bool = False,
        delivered=None) -> list[dict]:
    """rows: (policy, K, view). Without own: the teacher's probe, from the store or trained once, read on the model's output. With own (the
    model's id): a probe trained on the model's own output, as DINOv3 App. D.6 trains one per backbone. One probe serves all rows: each
    training batch takes K from 1, 2, 4 and keep or reset at random, the outputs the rows are scored on. Then each row's output, keep and
    reset, on the same looks. With several ranks, the videos are shared out and only rank 0 writes."""
    os.umask(0o077)
    global WHOLE
    WHOLE = whole
    group = Group(device)
    if group.main:
        out.mkdir(parents=True, exist_ok=True)
        os.chmod(out, 0o700)
    label_ids = {name: int(value) for name, value in json.loads((root / "labels/labels/labels.json").read_text()).items()}
    classes = [name for name, _ in sorted(label_ids.items(), key=lambda item: item[1])]
    train_rows = json.loads((root / "labels/labels/train.json").read_text())
    val_rows = json.loads((root / "labels/labels/validation.json").read_text())
    np.random.default_rng(0).shuffle(train_rows)
    np.random.default_rng(0).shuffle(val_rows)
    n_expected = len(val_rows)
    if train_videos:
        train_rows = train_rows[:train_videos]
    held_out = train_rows[: len(train_rows) // 10]
    update_rows = train_rows[len(train_rows) // 10:]
    scored = val_rows[:limit] if limit else val_rows
    pages = scored[:PAGE_COUNT]
    if group.main:
        print(f"{len(update_rows)} videos to update, {len(held_out)} to choose, {len(scored)} to score, {group.size} rank(s)", flush=True)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda"))  # noqa: E731

    @torch.no_grad()
    def teacher_tokens(clips: torch.Tensor) -> torch.Tensor:
        flat = clips.reshape(-1, 3, TEACHER_PX, TEACHER_PX).to(device).float() / 255
        with autocast():
            patches = teacher((flat - mean) / std).patches
        return patches.reshape(len(clips), TOKENS, -1).float()

    @torch.no_grad()
    def rollout_with(scenes: torch.Tensor, names: list[str], policy: str, k: int, view, reset: bool, key: str):
        """scenes: the model's frames (B, 16, 3, S, S) uint8. Tokens (B, 4,096, D) and the looks (B, 16, K, 3)."""
        looks = np.stack([np.stack([policies.sequence(policy, k, key, name, view, t) for t in range(FRAMES)]) for name in names])
        places = adapter.places(looks)
        scenes = scenes.to(device)
        state = adapter.start(len(scenes))
        outputs = []
        for t in range(FRAMES):
            if reset:
                state = adapter.start(len(scenes))
            for g in range(k):
                state = adapter.look(state, scenes[:, t], places[:, t, g])
            outputs.append(adapter.read(state).to(device))
        grids = torch.stack(outputs, 1)
        width = grids.shape[-1]      # the teacher's width: a model's output is in its teacher's space
        return pool(grids.reshape(-1, 32, 32, width)).reshape(len(scenes), TOKENS, width), looks

    # Videos are decoded in worker processes only: once the main process has used the decoder, forking new workers can deadlock them.
    scene = (adapter.scene_px, adapter.filter)
    # A batch of the model's frames at a large scene is large (16 frames of 1,280² is 79 MB a video): fewer videos a batch, fewer workers.
    scene_batch = max(1, min(batch, int(1.2e9 // (FRAMES * 3 * adapter.scene_px ** 2))))

    def loader(rows_, seed, size, workers=int(os.environ.get("BENCH_LOADER_WORKERS", 20)), scenes: bool = False):     # the second cluster's GPU nodes have 64 cores for 4 GPUs
        return torch.utils.data.DataLoader(Clips(root, rows_, label_ids, seed, scene if scenes else None), batch_size=size, num_workers=min(workers, 8) if scenes else workers,
                                           pin_memory=device.startswith("cuda"), persistent_workers=False)

    def own_tokens(clips: torch.Tensor, scenes: torch.Tensor, names: list[str], epoch: int, number: int) -> torch.Tensor:
        """The model's output for a training batch: K and keep or reset drawn per batch, the same on every rank; looks per video."""
        pick = random.Random(f"own-{epoch}-{number}")
        k, reset = pick.choice(TRAIN_BUDGETS), pick.random() < 0.5
        tokens, _ = rollout_with(scenes, names, adapter.head_train, k, f"train-{epoch}", reset, "ssv2-own-train")
        return tokens

    # Probe names carry the view they are trained for: "square" (square crops) or "squash" (whole-frame crops squashed).
    # The model's probe also carries its training looks and "direct" (frames resized once from the decoded frame).
    view_name = "squash" if whole else "square"
    probe_name = (f"ssv2_own_probe_{view_name}_{adapter.head_train.replace('-', '').lower()}_direct_{re.sub(r'[^A-Za-z0-9_]', '_', own)}_{len(update_rows)}_{epochs}_{sweep_epochs}" if own
                  else f"ssv2_attentive_probe_{view_name}_{len(update_rows)}_{epochs}_{sweep_epochs}")
    reader = own_tokens if own else (lambda clips, scenes, names, epoch, number: teacher_tokens(clips))
    probe, record = train_probe(group, root, label_ids, classes, update_rows, held_out, reader, store or out.parent, probe_name, epochs, sweep_epochs, scene if own else None,
                                dim=teachers.of(adapter.record).dim)
    record = {**record, "train_view": view_name}
    if own:
        record = {**record, "train_looks": adapter.head_train, "train_scene": MODEL_SCENE}
    head = "model attentive probe" if own else "teacher attentive probe"
    suffix = "_own" if own else ""
    if group.main:
        (out / "classes.json").write_text(json.dumps(classes))
        (out / f"attentive_probe{suffix}.json").write_text(json.dumps(record, indent=1))

    @torch.no_grad()
    def classify(tokens, positions, want_attention=False):
        with autocast():
            return probe(tokens, positions, want_attention=want_attention)

    mine = scored[group.rank::group.size]
    teacher_value = None
    if not own:
        right, seen = 0, 0
        for clips, positions, labels, _, _ in loader(mine, None, BATCH):
            right += int((classify(teacher_tokens(clips), positions.to(device)).argmax(1) == labels.to(device)).sum())
            seen += len(clips)
        right, seen = group.sum([right, seen])
        teacher_value = 100 * right / max(seen, 1)
        if group.main:
            print(f"teacher top-1 {teacher_value:.2f} on {int(seen)} videos", flush=True)

    def rollout(scenes: torch.Tensor, names: list[str], policy: str, k: int, view: int, reset: bool):
        return rollout_with(scenes, names, policy, k, view, reset, "ssv2")

    teacher_pages = {}
    if group.main:
        (out / "shared").mkdir(exist_ok=True)
        for clips, positions_, labels_, indices, scenes_ in loader(pages, None, 1, workers=2, scenes=delivered is None):
            row = pages[int(indices[0])]
            clip, positions, label = clips[0], positions_[0][None].to(device), int(labels_[0])
            tokens = teacher_tokens(clip[None])
            cells = tokens[0].cpu().numpy()
            basis = colors.fit_basis(cells)
            teacher_pages[row["id"]] = (scenes_[0], positions, label, basis)
            frames = [jpeg_bytes(frame.permute(1, 2, 0).numpy()) for frame in clip]
            common = {"frame_bytes": np.frombuffer(b"".join(frames), np.uint8), "frame_sizes": np.array([len(b) for b in frames]), "label": label, "feature_rgb": colors.to_rgb(basis, cells).reshape(FRAMES, SIDE, SIDE, 3),
                      "template": row["template"], "object": str(row.get("label", ""))}
            if own:     # the teacher's own prediction comes from the teacher probe's job
                np.savez_compressed(out / "shared" / f"{row['id']}.npz", **common)
                continue
            logits, attention = classify(tokens, positions, True)
            shares = logits[0].float().softmax(0)
            best = shares.topk(5)
            np.savez_compressed(out / "shared" / f"{row['id']}.npz", **common, attention=(attention[0].float() / attention[0].float().max()).cpu().numpy().reshape(FRAMES, SIDE, SIDE).astype(np.float16),
                                top5_ids=best.indices.cpu().numpy(), top5_shares=best.values.cpu().numpy(), right_share=float(shares[label]))

    summaries = []
    for policy, k, view in rows:
        for state_name in ("keep", "reset"):
            right, seen, spent, count = 0, 0, 0.0, 0
            for clips, positions, labels, indices, scenes in loader(mine, None, batch if delivered is not None else scene_batch, scenes=delivered is None):
                names = [mine[i]["id"] for i in indices.tolist()]
                began = time.perf_counter()
                if delivered is not None:     # SUBMISSION.md section 1: the submitter's 16 x 16 maps, frame by frame
                    stacked = np.stack([delivered.video((policy, k, view), state_name, str(name), FRAMES) for name in names])
                    tokens = torch.from_numpy(stacked.reshape(len(names), TOKENS, -1)).to(device)
                else:
                    tokens, _ = rollout(scenes, names, policy, k, view, state_name == "reset")
                spent += time.perf_counter() - began
                count += len(clips) * FRAMES * k
                right += int((classify(tokens, positions.to(device)).argmax(1) == labels.to(device)).sum())
                seen += len(clips)
            right, seen, spent, count = group.sum([right, seen, spent, count])
            if not group.main:
                continue
            folder = out / f"{policy}_K{k}_v{view}_{state_name}{suffix}"
            folder.mkdir(parents=True, exist_ok=True)
            if delivered is None:
                (folder / "page").mkdir(exist_ok=True)
            page_scores = {}
            for row in (pages if delivered is None else []):
                page_scenes, positions, label, basis = teacher_pages[row["id"]]
                tokens, looks = rollout(page_scenes[None], [row["id"]], policy, k, view, state_name == "reset")
                logits, attention = classify(tokens, positions, True)
                shares = logits[0].float().softmax(0)
                best = shares.topk(5)
                page_scores[row["id"]] = 100 * float(shares[label])
                np.savez_compressed(folder / "page" / f"{row['id']}.npz", looks=looks[0], label=label, feature_rgb=colors.to_rgb(basis, tokens[0].cpu().numpy()).reshape(FRAMES, SIDE, SIDE, 3),
                                    attention=(attention[0].float() / attention[0].float().max()).cpu().numpy().reshape(FRAMES, SIDE, SIDE).astype(np.float16), top5_ids=best.indices.cpu().numpy(), top5_shares=best.values.cpu().numpy(), right_share=float(shares[label]))
            value = 100 * right / max(seen, 1)
            summary = {"task": "ssv2_whole" if whole else "ssv2", "scene": "512 squash" if whole else "centre square", "dataset": "Something-Something V2 val", "policy": policy, "budget": f"K={k}", "view": view, "state": state_name, "head": head, "value": value, "n_items": int(seen), "n_expected": n_expected,
                       "ms_per_look": 1000 * spent / max(count, 1), "page_scores": page_scores, "teacher_same_samples": round(teacher_value, 3) if teacher_value is not None else None,
                       "model_scene": MODEL_SCENE, "probe_view": view_name,
                       **({"route": "extracted"} if delivered is not None else {})}
            (folder / "result.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
            summaries.append(summary)
            print(f"ssv2 {policy} K={k} view {view} {state_name} {head}: top-1 {value:.2f} on {int(seen)} videos, {summary['ms_per_look']:.1f} ms per look", flush=True)
    group.barrier()
    return summaries
