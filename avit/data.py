"""Training data: SA-V's training videos, as still scenes and as clips.

The frames are those of SA-V's training split, extracted at 6 fps with the long side at most 1,280 px, in YouTube-VOS's
layout: <root>/index_train.json lists every video's frames, and frame f of video v is
<root>/<frames_dir>/JPEGImages/<v>/<f>.jpg (frames_dir from the index, default "train"). YouTube-VOS 2019 has the same
layout and can stand in for checks.

Held out: every 20th video in sorted order (5%), each by its middle frame, so every validation scene is a different unseen
video; no frame of a held-out video is trained on.

A scene is a square crop of a frame (the short side; a random offset and a random horizontal flip in training, the centre in
validation) in the frame of the run (fovea.py, "Frames"): in "crop512" the square is brought to 720 px (SA-V's frames as they
are), then a 512 px square of it is cut at native resolution (native_crop: at a random place in training, one place for a whole
clip, else 96 px in from the left and top); in "720" the square is the scene; in the first model's "1280" frame the square is
resized to 1280 x 1280 (a box filter when the crop is larger, bicubic when smaller). A clip is T frames of one video, `step`
frames apart at 6 fps (0: one frame repeated), all through the same random crop and flip. The random numbers are drawn in a
fixed order (the square's offset, the crop's place, the flip), so the same seeds give the scenes and clips of earlier runs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .fovea import CROP_FROM, CROP_OFF, FRAMES


class SAV:
    """The frame index. frames: (video, frame name) of every frame of every video, sorted by video; a frame id is a position
    in it. videos: {video: (first id, frame count)}. train: ids of every frame of the training videos; val: one id per
    held-out video."""

    def __init__(self, root):
        self.root = Path(root)
        idx = json.load(open(self.root / "index_train.json"))
        self.frames_dir = self.root / idx.get("frames_dir", "train") / "JPEGImages"
        self.frames, self.videos, self.train, self.val = [], {}, [], []
        for n, v in enumerate(sorted(idx["videos"])):
            fl = list(idx["videos"][v]["frames"])
            if not fl:
                continue
            start = len(self.frames)
            self.frames += [(v, f) for f in fl]
            self.videos[v] = (start, len(fl))
            if n % 20 == 0:
                self.val.append(start + len(fl) // 2)
            else:
                self.train += range(start, start + len(fl))

    def path(self, frame_id):
        v, f = self.frames[frame_id]
        return self.frames_dir / v / f"{f}.jpg"


def square(im: Image.Image, box, frame=None) -> Image.Image:
    """Crop box (x0, y0, x1, y1) of a PIL image, brought to the frame's scene side (with a crop frame, to CROP_FROM px): a box
    filter when the crop is larger, bicubic when smaller."""
    frame = frame or FRAMES["1280"]
    side = CROP_FROM if frame.crop else frame.scene
    s = box[2] - box[0]
    return im.crop(box).resize((side, side), Image.BICUBIC if s < side else Image.BOX)


def native_crop(im: Image.Image, frame, rng=None, off=None):
    """With a crop frame: its crop x crop px square of the CROP_FROM px square im, at off (x, y), else at a random place with
    rng, else CROP_OFF px in from the left and top; otherwise im unchanged. Returns the crop and its offset."""
    if not frame.crop:
        return im, (0, 0)
    if off is None:
        n = CROP_FROM - frame.crop + 1
        off = (int(rng.integers(n)), int(rng.integers(n))) if rng is not None else (CROP_OFF, CROP_OFF)
    return im.crop((off[0], off[1], off[0] + frame.crop, off[1] + frame.crop)), off


def to_tensor(im: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).contiguous()


def to_scene(im: Image.Image, box, flip=False, frame=None) -> torch.Tensor:
    """Crop box (x0, y0, x1, y1) of a PIL image -> (3, S, S) uint8, the frame's scene (a crop frame's crop at CROP_OFF)."""
    frame = frame or FRAMES["1280"]
    im, _ = native_crop(square(im, box, frame), frame)
    if flip:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    return to_tensor(im)


def scene_from_image(image, frame=None) -> torch.Tensor:
    """A path or PIL image -> (3, S, S) uint8: the centre square crop, as the validation scenes, in the frame given (a
    fovea.Frame such as model.frame, or its name "crop512", "720" or "1280"; None: the first model's 1280 px frame)."""
    frame = FRAMES[frame] if isinstance(frame, str) else frame
    im = (Image.open(image) if not isinstance(image, Image.Image) else image).convert("RGB")
    W, H = im.size
    s = min(W, H)
    x0, y0 = (W - s) // 2, (H - s) // 2
    return to_scene(im, (x0, y0, x0 + s, y0 + s), frame=frame)


def load_scene(sav: SAV, frame_id: int, rng=None, frame=None) -> torch.Tensor:
    """(3, S, S) uint8: a square crop of the frame (a random offset, crop place and flip with rng, else the centre and, with
    a crop frame, the crop at CROP_OFF)."""
    frame = frame or FRAMES["1280"]
    im = Image.open(sav.path(frame_id)).convert("RGB")
    W, H = im.size
    s = min(W, H)
    if rng is None:
        x0, y0 = (W - s) // 2, (H - s) // 2
    else:
        x0, y0 = int(rng.integers(W - s + 1)), int(rng.integers(H - s + 1))
    im, _ = native_crop(square(im, (x0, y0, x0 + s, y0 + s), frame), frame, rng)
    scene = to_tensor(im)
    if rng is not None and rng.random() < 0.5:
        scene = scene.flip(-1)
    return scene


def load_clip(sav: SAV, frame_id, T, step, rng, frame=None) -> torch.Tensor:
    """(T, 3, S, S) uint8: T frames of the video of frame_id, step frames apart, from a random start, through one random
    square crop, crop place (a crop frame) and flip."""
    frame = frame or FRAMES["1280"]
    v = sav.frames[frame_id][0]
    start, count = sav.videos[v]
    span = (T - 1) * step
    assert count > span, f"video {v}: {count} frames, a clip needs {span + 1}"
    p0 = int(rng.integers(count - span))
    flip = rng.random() < 0.5
    out, box, off = [], None, None
    for j in range(T):
        im = Image.open(sav.path(start + p0 + j * step)).convert("RGB")
        if box is None:
            W, H = im.size
            s = min(W, H)
            x0, y0 = int(rng.integers(W - s + 1)), int(rng.integers(H - s + 1))
            box = (x0, y0, x0 + s, y0 + s)
        im, off = native_crop(square(im, box, frame), frame, rng if off is None else None, off)
        if flip:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        out.append(to_tensor(im))
    return torch.stack(out)


class Scenes(torch.utils.data.IterableDataset):
    """Training scenes, for ever: random training frames, random crops and flips."""

    def __init__(self, sav, ids, seed, frame=None):
        self.sav, self.ids, self.seed, self.frame = sav, list(ids), seed, frame

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        while True:
            i = self.ids[int(rng.integers(len(self.ids)))]
            try:
                yield load_scene(self.sav, i, rng, self.frame)
            except OSError:
                continue


class Clips(torch.utils.data.IterableDataset):
    """Training clips, for ever: a random training frame's video, the frame step drawn from steps with probabilities p."""

    def __init__(self, sav, ids, seed, T, steps, p, frame=None):
        self.sav, self.ids, self.seed, self.T, self.steps, self.p = sav, list(ids), seed, T, list(steps), list(p)
        self.frame = frame

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + 17 + (wi.id if wi else 0))
        while True:
            i = self.ids[int(rng.integers(len(self.ids)))]
            k = int(rng.choice(self.steps, p=self.p))
            try:
                yield load_clip(self.sav, i, self.T, k, rng, self.frame)
            except (OSError, AssertionError):
                continue


def loader(dataset, batch, workers, prefetch):
    # the timeout stops a run whose data workers have died (a job's temporary folder removed under them),
    # which otherwise waits for ever holding its GPU; the run can then be resubmitted and resumes
    return torch.utils.data.DataLoader(dataset, batch_size=batch, num_workers=workers, pin_memory=True,
                                       persistent_workers=workers > 0, prefetch_factor=prefetch if workers > 0 else None,
                                       timeout=600 if workers > 0 else 0)
