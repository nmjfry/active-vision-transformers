"""Load the training data: video frames, used as still scenes and as clips.

The trainer reads a folder of extracted video frames. prepare_sav.py makes one from the SA-V training split, at 6 fps and
with the long side at most 1,280 px. To use other data, put it in the same layout, which is the YouTube-VOS layout:

    <root>/index_train.json                              {"videos": {<video>: {"frames": [<name>, ...]}}, "frames_dir": "train"}
    <root>/<frames_dir>/JPEGImages/<video>/<name>.jpg    one frame

"frames_dir" can be left out and is then "train".

Held out. Every 20th video in sorted order is held out (5%). Each gives one validation scene, its middle frame, so every
validation scene is from a different unseen video. No frame of a held-out video is used for training.

Scenes. A scene is a square crop of a frame, as wide as the short side of the frame. In training the square has a random
offset and a random horizontal flip. In validation it is the centre square. The frame of the run (fovea.Frame) then sets the
scene:

    "crop512"   The square is resized to 720 px, the size that SA-V frames already have. A 512 px square of it is then cut
                without resizing (native_crop). The cut is at a random place in training, and 96 px in from the left and top
                otherwise.
    "720"       The square at 720 px is the scene.
    "1280"      The square is resized to 1280 px.

A resize uses a box filter when the crop is larger than its target and a bicubic filter when it is smaller.

Clips. A clip is T frames of one video, `step` frames apart at 6 fps (0 repeats one frame). All its frames use the same
random crop and flip.

The random numbers are drawn in a fixed order: the square offset, the crop place, then the flip. The same seeds therefore
give the same scenes and clips.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .fovea import CROP_FROM, CROP_OFF, FRAMES


class SAV:
    """The frame index of a data folder.

    frames   (video, frame name) of every frame of every video, sorted by video. A frame id is a position in this list.
    videos   {video: (first frame id, frame count)}
    train    the ids of every frame of the training videos
    val      one id per held-out video, its middle frame"""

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
    """Crop the box (x0, y0, x1, y1) from a PIL image and resize it to the scene side of the frame, or to CROP_FROM px for a
    crop frame. A box filter is used when the crop is larger than its target and a bicubic filter when it is smaller."""
    frame = frame or FRAMES["1280"]
    side = CROP_FROM if frame.crop else frame.scene
    s = box[2] - box[0]
    return im.crop(box).resize((side, side), Image.BICUBIC if s < side else Image.BOX)


def native_crop(im: Image.Image, frame, rng=None, off=None):
    """Cut the scene of a crop frame from im, the CROP_FROM px square. The cut is at off (x, y) when off is given. Otherwise
    it is at a random place drawn from rng, or CROP_OFF px in from the left and top without rng. For a frame without a crop,
    im is returned unchanged. Return the image and the offset."""
    if not frame.crop:
        return im, (0, 0)
    if off is None:
        n = CROP_FROM - frame.crop + 1
        off = (int(rng.integers(n)), int(rng.integers(n))) if rng is not None else (CROP_OFF, CROP_OFF)
    return im.crop((off[0], off[1], off[0] + frame.crop, off[1] + frame.crop)), off


def to_tensor(im: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).contiguous()


def to_scene(im: Image.Image, box, flip=False, frame=None) -> torch.Tensor:
    """Crop the box (x0, y0, x1, y1) from a PIL image and return the scene of the frame, (3, S, S) uint8. A crop frame is
    cut at CROP_OFF."""
    frame = frame or FRAMES["1280"]
    im, _ = native_crop(square(im, box, frame), frame)
    if flip:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    return to_tensor(im)


def scene_from_image(image, frame=None) -> torch.Tensor:
    """Make a scene, (3, S, S) uint8, from the centre square of an image (a path or a PIL image), in the same way as the
    validation scenes. frame is a fovea.Frame such as model.frame, or its name: "crop512", "720" or "1280". None gives the
    1280 px frame."""
    frame = FRAMES[frame] if isinstance(frame, str) else frame
    im = (Image.open(image) if not isinstance(image, Image.Image) else image).convert("RGB")
    W, H = im.size
    s = min(W, H)
    x0, y0 = (W - s) // 2, (H - s) // 2
    return to_scene(im, (x0, y0, x0 + s, y0 + s), frame=frame)


def load_scene(sav: SAV, frame_id: int, rng=None, frame=None) -> torch.Tensor:
    """Load one frame as a scene, (3, S, S) uint8. With rng, the square offset, the crop place and the flip are random.
    Without it, the scene is the centre square and a crop frame is cut at CROP_OFF."""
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
    """Load a clip, (T, 3, S, S) uint8: T frames from the video of frame_id, step frames apart, from a random start. Every
    frame uses the same random square, crop place and flip."""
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
    """An endless stream of training scenes: random training frames with random crops and flips."""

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
    """An endless stream of training clips. Each clip is from the video of a random training frame. Its frame step is drawn
    from steps with probabilities p."""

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
    # The timeout stops a run if its data workers have died, for example when the temporary folder of a job is removed
    # while it runs. Without it the run would wait for ever and keep its GPU. To resume a stopped run, start it again.
    return torch.utils.data.DataLoader(dataset, batch_size=batch, num_workers=workers, pin_memory=True,
                                       persistent_workers=workers > 0, prefetch_factor=prefetch if workers > 0 else None,
                                       timeout=600 if workers > 0 else 0)
