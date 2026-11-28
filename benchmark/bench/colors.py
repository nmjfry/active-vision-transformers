"""Feature colours that stay comparable across models: one basis per sample, fitted on the teacher and stored once."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The site's sequential blue ramp, light to dark, for cosine maps.
BLUE = np.array([[0xcd, 0xe2, 0xfb], [0x9e, 0xc5, 0xf4], [0x6d, 0xa7, 0xec], [0x39, 0x87, 0xe5], [0x25, 0x6a, 0xbf], [0x18, 0x4f, 0x95],
                 [0x0d, 0x36, 0x6b]], dtype=np.float32)


# The site's error ramp, light to dark.
ORANGE = np.array([[0xfb, 0xe9, 0xdf], [0xf7, 0xc8, 0xb0], [0xf2, 0xa2, 0x7f], [0xeb, 0x68, 0x34], [0xc4, 0x4f, 0x22], [0x95, 0x3a, 0x18], [0x67, 0x28, 0x10]], dtype=np.float32)


@dataclass
class Basis:
    mean: np.ndarray
    components: np.ndarray
    low: np.ndarray
    high: np.ndarray

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, components=self.components, low=self.low, high=self.high)

    @classmethod
    def load(cls, path: Path) -> "Basis":
        with np.load(path, allow_pickle=False) as d:
            return cls(d["mean"], d["components"], d["low"], d["high"])


def fit_basis(cells: np.ndarray) -> Basis:
    """cells (N, D): the teacher's features of one sample. A deterministic SVD, with signs fixed, so a refit gives the same basis."""
    cells = np.asarray(cells, dtype=np.float64)
    mean = cells.mean(0)
    _, _, vt = np.linalg.svd(cells - mean, full_matrices=False)
    components = vt[:3]
    signs = np.sign(components[np.arange(3), np.abs(components).argmax(1)])
    components = components * signs[:, None]
    projected = (cells - mean) @ components.T
    return Basis(mean.astype(np.float32), components.astype(np.float32), np.quantile(projected, 0.01, axis=0).astype(np.float32),
                 np.quantile(projected, 0.99, axis=0).astype(np.float32))


def to_rgb(basis: Basis, cells: np.ndarray) -> np.ndarray:
    """cells (..., D) -> (..., 3) uint8, in the sample's stored colour basis."""
    projected = (np.asarray(cells, dtype=np.float32) - basis.mean) @ basis.components.T
    scaled = (projected - basis.low) / np.maximum(basis.high - basis.low, 1e-6)
    return (np.clip(scaled, 0, 1) * 255 + 0.5).astype(np.uint8)


def ramp_rgb(values: np.ndarray, low: float, high: float, ramp: np.ndarray = BLUE) -> np.ndarray:
    """values (...) -> (..., 3) uint8 on a sequential ramp, blue by default."""
    t = np.clip((np.asarray(values, dtype=np.float32) - low) / max(high - low, 1e-6), 0, 1) * (len(ramp) - 1)
    i = np.minimum(t.astype(np.int64), len(ramp) - 2)
    w = (t - i)[..., None]
    return (ramp[i] * (1 - w) + ramp[i + 1] * w + 0.5).astype(np.uint8)
