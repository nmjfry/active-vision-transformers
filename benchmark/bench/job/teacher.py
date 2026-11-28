"""A model's teacher (bench/teachers.py) on the cluster, behind one call. Every task builds the teacher's input as CanViT's evaluation
transforms do, ImageNet-normalised at the protocol's side (512 px for still images and tracking, 256 px for SSv2), and calls

    teacher(images) -> TeacherFeatures(patches (B, G * G, dim), cls (B, dim) or None),   G = side / 16

DINOv3 ViT-B/16 and ViT-S/16 are canvit_pytorch's own DINOv3Teacher (its load_teacher takes either release). Any other teacher is
wrapped (Wrapped): its input
is brought back to pixels in [0, 1] and normalised its own way, and resized to G x its patch px when its patch is not 16 (its entry's
resize: bilinear and antialiased, or area averaging for DINOv2, as the avit package trains with it), so its map has the protocol's G x G
cells. Weights come from the cluster's offline Hugging Face cache (HF_HOME,
PATHS.md cluster_hf_home), at the revision named below (WEIGHTS), or, for a release not on Hugging Face (iBOT), from the teacher's own
folder of the shared heads store (BENCH_HEADS/<heads>/weights/), checked against the sha256 named below (FILES)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F

from ..teachers import IMAGENET_MEAN, IMAGENET_STD, Teacher

PROTOCOL_CELL = 16                    # px of the protocol's scenes per cell: 512 px -> 32 x 32, 256 px -> 16 x 16

# Where each teacher's weights are in the Hugging Face cache: repository, file, revision. DINOv3's are canvit_pytorch's to load, from
# the repository's snapshot that the cache's main ref names (DINOV3).
DINOV3 = {"dinov3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m", "dinov3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m"}
WEIGHTS = {"pe_spatial_b16": ("facebook/PE-Spatial-B16-512", "PE-Spatial-B16-512.pt", "9ea59c16f2d31b1bac766e9b54d94e78bb03ee93"),
           "dinov2_vitb14_reg": ("facebook/dinov2-with-registers-base", "model.safetensors", "a1d738ccfa7ae170945f210395d99dde8adb1805"),
           "cradio_v3_b": ("nvidia/C-RADIOv3-B", "model.safetensors", "44653a0482cf460bb4f12595fc3cc3dfecc403d1")}
# Releases that are not on Hugging Face: the file in the teacher's folder of the heads store (BENCH_HEADS/<heads>/weights/) and its sha256.
FILES = {"ibot_vitb16": ("checkpoint_teacher.pth", "734b9c49f46cd330d740f6c35d6a83517aab770a3efd86d7f1175ced582c9b7f")}
NETS = {"pe_spatial_b16": "pe_spatial", "dinov2_vitb14_reg": "dinov2", "cradio_v3_b": "cradio", "ibot_vitb16": "ibot"}


class TeacherFeatures(NamedTuple):
    patches: torch.Tensor             # (B, G * G, dim), row-major, the teacher's raw features
    cls: torch.Tensor | None          # (B, dim), or None for a teacher without a CLS


class Wrapped(torch.nn.Module):
    """A teacher network that returns {"patch": (B, N, D), "cls": (B, D)} for its own normalised input, called with the tasks' input."""

    def __init__(self, spec: Teacher, net: torch.nn.Module):
        super().__init__()
        self.spec, self.net = spec, net
        self.register_buffer("in_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("in_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("mean", torch.tensor(spec.mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(spec.std).view(1, 3, 1, 1), persistent=False)

    @property
    def embed_dim(self) -> int:
        return self.spec.dim

    @property
    def patch_size(self) -> int:
        return self.spec.patch

    def forward(self, images: torch.Tensor) -> TeacherFeatures:
        """images: (B, 3, S, S) ImageNet-normalised, S a multiple of 16."""
        side = images.shape[-1]
        assert images.shape[-2] == side and side % PROTOCOL_CELL == 0, images.shape
        x = images.float() * self.in_std + self.in_mean
        x = (x - self.mean) / self.std
        px = self.spec.px(side // PROTOCOL_CELL)
        if px != side:
            if self.spec.resize == "area":
                x = F.interpolate(x, size=(px, px), mode="area")
            else:
                assert self.spec.resize == "bilinear", self.spec.resize
                x = F.interpolate(x, size=(px, px), mode="bilinear", align_corners=False, antialias=True)
        out = self.net(x)
        return TeacherFeatures(out["patch"], out["cls"] if self.spec.has_cls else None)


def weights_path(spec: Teacher) -> Path:
    """The teacher's weights file: from the offline Hugging Face cache, or from its heads folder after a sha256 check."""
    if spec.id in WEIGHTS:
        from huggingface_hub import hf_hub_download

        repo, filename, revision = WEIGHTS[spec.id]
        return Path(hf_hub_download(repo, filename, revision=revision))
    filename, digest = FILES[spec.id]
    if not os.environ.get("BENCH_HEADS"):
        raise SystemExit(f"{spec.name}: its weights are kept in the heads store (BENCH_HEADS/{spec.heads}/weights/{filename}), and "
                         "BENCH_HEADS is not set")
    path = Path(os.environ["BENCH_HEADS"]) / spec.heads / "weights" / filename
    if not path.is_file():
        raise SystemExit(f"{path}: not found. {spec.name}'s release ({spec.weights}) must be copied there (PATHS.md)")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise SystemExit(f"{path}: sha256 {h.hexdigest()}, {spec.name}'s release is {digest}")
    return path


def load(spec: Teacher, device) -> torch.nn.Module:
    """The teacher, frozen, in evaluation mode, on device."""
    device = torch.device(device)
    if spec.id in DINOV3:
        from canvit_pytorch.teacher import load_teacher

        net = load_teacher(DINOV3[spec.id], device)
        assert net.embed_dim == spec.dim, (spec.id, net.embed_dim)
        return net
    if spec.id in WEIGHTS or spec.id in FILES:
        import importlib

        net = importlib.import_module(f".{NETS[spec.id]}", __package__).load(weights_path(spec))
        return Wrapped(spec, net).to(device).eval().requires_grad_(False)
    raise SystemExit(f"bench/job/teacher.py does not load teacher {spec.id!r}")
