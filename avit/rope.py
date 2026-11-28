"""CanViT's 2D rotary position encoding, copied from CanViT-PyTorch (MIT licence, Copyright (c) 2026 Yohai-Eliel Berreby and
Sabrina Du; see NOTICE.md). Positions are (row, col); each head's dimensions are split between the two axes, with periods
base ** (i / n) for i < n = head_dim / 4. Rows before the last positions.shape[-2] rows of x (a prefix such as register
cells or the write's null slot) are left unrotated."""
from __future__ import annotations

import math
from typing import NamedTuple

import torch


class RoPE(NamedTuple):
    sin: torch.Tensor
    cos: torch.Tensor


def make_rope_periods(*, head_dim: int, base: float, device) -> torch.Tensor:
    n_freqs = head_dim // 4
    return base ** (torch.arange(n_freqs, device=device, dtype=torch.float32) / n_freqs)


def compute_2d_rope(*, positions: torch.Tensor, periods: torch.Tensor) -> RoPE:
    angles = 2 * math.pi * positions.unsqueeze(-1) / periods
    angles = angles.flatten(-2, -1).tile((2,))
    return RoPE(sin=torch.sin(angles).unsqueeze(1), cos=torch.cos(angles).unsqueeze(1))


def apply_2d_rope(x: torch.Tensor, rope: RoPE) -> torch.Tensor:
    n_prefix = x.shape[2] - rope.sin.shape[2]
    half = x.shape[3] // 2
    out = torch.empty_like(x)
    out[:, :, :n_prefix] = x[:, :, :n_prefix]
    rotated = x[:, :, n_prefix:].float()
    swapped = torch.cat([-rotated[..., half:], rotated[..., :half]], dim=-1)
    out[:, :, n_prefix:] = (rotated * rope.cos + swapped * rope.sin).to(x.dtype)
    return out
