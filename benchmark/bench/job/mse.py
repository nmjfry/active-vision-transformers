"""The output's mean squared error against its teacher's features of the same input, for the MSE graph: the loss the avit package computes
for validation (avit/validate.py, `mse`), with both the output and the teacher's features standardised per
position and channel and the squared difference averaged over every cell and channel, so 1.0 is what predicting each position's mean
scores. The statistics are fitted as fit_stats.py fits them: each position's and channel's mean and standard deviation,
summed in double over 2,048 scenes (seed 777; every scene when a task has fewer) in batches of 16, the deviation clamped at 1e-4. Here
the scenes are drawn from the task view's own full list (not a small run's part of it), with the teacher input the task gives every
model, so the statistics depend on the task view and the teacher only. They are fitted once, kept beside that teacher's shared heads
(BENCH_HEADS/<teacher>/mse_stats/<task>.pt, written once: a second job that fitted them at the same time reads the first one's file),
and every model of the task is measured with the same file."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np
import torch

SCENES = 2048        # fit_stats.py --n
SEED = 777           # fit_stats.py's scene order
BATCH = 16           # fit_stats.py's batches
FLOOR = 1e-8         # fit_stats.py clamps the variance at 1e-8 before the square root


class Stats:
    """Per position and channel: mean and std, (G*G, D)."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, n: int, path: Path | None = None):
        self.mean, self.std, self.n, self.path = mean.float(), std.float(), int(n), path

    def standardise(self, x: torch.Tensor) -> torch.Tensor:
        """(..., G, G, D) or (..., G*G, D) raw features -> standardised, the same shape."""
        shape = x.shape
        flat = x.reshape(*shape[:-3], -1, shape[-1]) if x.dim() >= 3 and shape[-3] * shape[-2] == self.mean.shape[0] else x
        mean, std = self.mean.to(x.device), self.std.to(x.device)
        return ((flat.float() - mean) / std).reshape(shape)

    def per_sample(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """(B, G, G, D) output and teacher features, raw -> (B,): validate.py's mse of the standardised pair, per sample."""
        diff = self.standardise(output.float()) - self.standardise(target.float())
        return diff.pow(2).reshape(diff.shape[0], -1).mean(1)

    def video(self, features: np.ndarray, teacher: np.ndarray) -> float:
        """(F, G, G, D) output and teacher features of one video, raw -> the per-frame MSE averaged over the frames, one frame at a time
        (as tracking.mean_cosine averages the cosine), so a long video needs no copy of its whole feature stack."""
        mean, std = self.mean.numpy(), self.std.numpy()
        total = 0.0
        for output, target in zip(features, teacher, strict=True):
            a = (output.astype(np.float32).reshape(-1, output.shape[-1]) - mean) / std
            b = (target.astype(np.float32).reshape(-1, target.shape[-1]) - mean) / std
            total += float(np.square(a - b).mean())
        return total / max(len(features), 1)

    def record(self) -> dict:
        """What a result says about the statistics it was measured with."""
        return {"scenes": self.n, "seed": SEED, "file": str(self.path) if self.path else None}


def drawn(count: int) -> list[int]:
    """The scenes the statistics are fitted on: SCENES of the task's `count`, in the order seed SEED gives them (all when fewer)."""
    order = np.random.default_rng(SEED).permutation(count)
    return sorted(int(i) for i in order[:SCENES])


@torch.no_grad()
def fit(count: int, features_of: Callable[[list[int]], torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, int]:
    """features_of(indices) -> (B, G, G, D) raw teacher features of those scenes of the task's list. Returns mean, std (G*G, D) and n."""
    s1 = s2 = None
    seen = 0
    chosen = drawn(count)
    for start in range(0, len(chosen), BATCH):
        t = torch.as_tensor(features_of(chosen[start:start + BATCH])).double()
        t = t.reshape(t.shape[0], -1, t.shape[-1])
        s1 = t.sum(0) if s1 is None else s1 + t.sum(0)
        s2 = t.pow(2).sum(0) if s2 is None else s2 + t.pow(2).sum(0)
        seen += t.shape[0]
    mean = s1 / seen
    std = (s2 / seen - mean.pow(2)).clamp(min=FLOOR).sqrt()
    return mean.float().cpu(), std.float().cpu(), seen


def stats_path(store: Path | None, task: str) -> Path | None:
    return store / "mse_stats" / f"{task}.pt" if store is not None else None


def load_or_fit(store: Path | None, task: str, count: int, features_of: Callable[[list[int]], torch.Tensor]) -> Stats:
    """The task view's statistics for this teacher: read from the store, or fitted and kept there (written once). store: the teacher's
    folder of shared heads (bench/job/run.py), None for a run without one (then fitted and not kept)."""
    path = stats_path(store, task)
    if path is not None and path.exists():
        found = torch.load(path, map_location="cpu")
        print(f"MSE statistics for {task}: {path} ({found['n']} scenes)", flush=True)
        return Stats(found["mean"], found["std"], found["n"], path)
    mean, std, n = fit(count, features_of)
    print(f"MSE statistics for {task}: fitted on {n} of {count} scenes (seed {SEED})", flush=True)
    if path is None:
        return Stats(mean, std, n)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp{os.getpid()}")
    torch.save({"mean": mean, "std": std, "n": n, "count": count, "seed": SEED, "task": task}, temporary)
    try:
        os.link(temporary, path)      # write once: a job that fitted at the same time keeps the first file, and reads it below
    except FileExistsError:
        pass
    finally:
        temporary.unlink(missing_ok=True)
    found = torch.load(path, map_location="cpu")
    return Stats(found["mean"], found["std"], found["n"], path)
