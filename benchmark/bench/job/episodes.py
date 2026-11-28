"""Rollouts of the episodes a head trains and is selected on: each model's own training episodes (policies.draw_episodes, from the
record's train_episode). The model is frozen, so the episodes of several training batches are rolled out together, in one batch, and
the head then takes its steps one training batch at a time, as before: only the GPU's batch grows, not the head's (the glimpse loop
launched from Python on a batch of 16 left the GPU half idle)."""
from __future__ import annotations

import os

import numpy as np
import torch

from .. import policies
from .adapter import Adapter

# Training batches rolled out together. Set by the cluster probe run (GPU utilisation); BENCH_ROLLOUT_BATCHES overrides it.
ROLLOUT_BATCHES = int(os.environ.get("BENCH_ROLLOUT_BATCHES", "8"))


# How the data workers start. Forked workers copy the parent (model loaded) as they touch it, so 68 of them ran a 200 GB job out of
# memory within a minute; forkserver workers start clean, so 64 fit, which DINOv3's augmentation at a 1,280 px scene needs (24 left
# the GPU waiting). BENCH_LOADER_CONTEXT and BENCH_LOADER_WORKERS override.
LOADER_CONTEXT = os.environ.get("BENCH_LOADER_CONTEXT", "forkserver")


def loader_workers() -> int:
    if os.environ.get("BENCH_LOADER_WORKERS"):
        return int(os.environ["BENCH_LOADER_WORKERS"])
    return max(4, min(24 if LOADER_CONTEXT == "fork" else 40, len(os.sched_getaffinity(0)) - 4))


def loader_options() -> dict:
    """DataLoader settings for a head's training batches. The forkserver imports torch and the data code once, and every worker forks
    from it sharing those pages: 64 workers that each imported torch on their own took a 200 GB job out of memory."""
    import multiprocessing

    workers = loader_workers()
    if workers and LOADER_CONTEXT == "forkserver":
        multiprocessing.set_forkserver_preload(["torch", "torchvision", "PIL.Image", "numpy", "bench.job.probe", "bench.job.depth", "bench.job.classification"])
    return {"num_workers": workers, "multiprocessing_context": LOADER_CONTEXT if workers else None, "persistent_workers": workers > 0}


@torch.no_grad()
def rollout(adapter: Adapter, scenes: list[torch.Tensor], plans: list[dict], reader, last_only: bool = False) -> list[tuple[torch.Tensor, np.ndarray]]:
    """scenes[i] (B_i, 3, S, S) uint8 (one size for all of them) and plans[i] (policies.draw_episodes over those scenes), rolled out together. reader(state) gives
    what the head reads (B, G, G, C). Returns, per plan, (maps (P, R_i, G, G, C), targets (P, R_i)): the maps after its P graded looks
    (the last one only with last_only) and, for each, the index into scenes[i] whose label it is scored against."""
    device = adapter.device
    offsets = np.cumsum([0] + [len(s) for s in scenes])
    pool = torch.cat([s.to(device, non_blocking=True) for s in scenes])
    length = max(p["looks"].shape[1] for p in plans)
    looks, source, graded, owner = [], [], [], []
    for i, plan in enumerate(plans):
        R, L = plan["source"].shape
        pad = length - L          # looks after an episode's end are never read: each rollout's state is its own
        looks.append(np.concatenate([plan["looks"], np.tile(np.asarray(policies.FULL, dtype=np.float32), (R, pad, 1))], 1))
        src = plan["source"] + offsets[i]
        source.append(np.concatenate([src, np.repeat(src[:, -1:], pad, 1)], 1))
        graded.append(np.concatenate([plan["graded"], np.zeros((R, pad), dtype=bool)], 1))
        owner.append(np.full(R, i))
    looks, source, graded, owner = np.concatenate(looks), np.concatenate(source), np.concatenate(graded), np.concatenate(owner)
    # A native-aspect model's scenes need not be square (a head's square training crops are, its whole-image scenes are not): the looks
    # span this pool's width and height.
    places = adapter.places(looks, (pool.shape[-1], pool.shape[-2]) if getattr(adapter, "native", False) else None)
    finals = [np.flatnonzero(plan["graded"][0])[-1] for plan in plans]
    collected: list[list] = [[] for _ in plans]
    state = adapter.start(len(looks))
    current, batch = None, None
    for g in range(length):
        if current is None or not np.array_equal(source[:, g], current):     # a cut switches scenes; otherwise the same batch
            current = source[:, g]
            batch = pool[torch.as_tensor(current, device=device)]
        state = adapter.look(state, batch, places[:, g])
        wanted = [i for i, plan in enumerate(plans) if g < plan["graded"].shape[1] and plan["graded"][0, g] and (not last_only or g == finals[i])]
        if not wanted:
            continue
        maps = reader(state)
        for i in wanted:
            rows = np.flatnonzero(owner == i)
            collected[i].append((maps[torch.as_tensor(rows, device=maps.device)], source[rows, g] - offsets[i]))
    return [(torch.stack([m for m, _ in parts]), np.stack([t for _, t in parts])) for parts in collected]


def training_plans(spec: dict, batches: list[int], rng: np.random.Generator) -> list[dict]:
    return [policies.draw_episodes(spec, size, rng) for size in batches]


def selection_plans(spec: dict, count: int, batch: int, key: str) -> list[dict]:
    """Fixed episodes for selecting a head: the model's training draws on fixed-seed batches of the training batch size, so every
    selection sees the same looks."""
    rng = policies.rng_for("selection", key)
    return [policies.draw_episodes(spec, min(batch, count - start), rng, select=True) for start in range(0, count, batch)]
