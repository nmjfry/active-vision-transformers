"""DAVIS 2017 val cut to the centre square, for baselines that run outside the benchmark's jobs (SAM 2.1 through its own
tools/vos_inference.py, the mask copy), and their J&F as bench/job/tracking.py scores model rows: the official DAVIS measures per
object at native resolution of the centre square, each object from the frame after the one its mask is given in (the first frame it
occupies a cell of the 32 x 32 grid, as bench/job/tracking.object_spans) to the frame before the video's last, the
mean over all objects (no squashed baselines in the square table; SAM 2's loader squashes whole frames).

  python square_davis.py make DAVIS_ROOT OUT        frames (JPEG quality 100, 4:4:4) and masks cut to the centre square, and the masks
                                                    SAM 2.1 is given (Prompts/480p): each object left out before the frame it starts
  python square_davis.py copy OUT PRED              each object's given mask copied to every later frame
  python square_davis.py score OUT PRED NAME        J&F of PRED/<video>/<frame>.png, written to OUT/scores/NAME.json
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def box(width: int, height: int) -> tuple[int, int, int, int]:
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    return left, top, left + side, top + side


GRID = 32


def grid_cells(mask: np.ndarray, object_id: int) -> int:
    """The object's cells on the protocol's 32 x 32 grid (nearest), as bench/job/tracking.grid_cells."""
    return int((np.array(Image.fromarray(mask).resize((GRID, GRID), Image.NEAREST)) == object_id).sum())


def starts(truth: np.ndarray) -> dict[int, int]:
    """{object: the first frame it occupies a cell of the grid}; objects that never do are absent."""
    found = {}
    for object_id in sorted(set(np.unique(truth).tolist()) - {0, 255}):
        start = next((t for t in range(len(truth)) if (truth[t] == object_id).any() and grid_cells(truth[t], object_id) > 0), None)
        if start is not None:
            found[object_id] = start
    return found


def make(davis: Path, out: Path) -> None:
    videos = (davis / "ImageSets/2017/val.txt").read_text().split()
    lost = {}
    for video in videos:
        frames_in, masks_in = davis / "JPEGImages/480p" / video, davis / "Annotations/480p" / video
        frames_out, masks_out = out / "JPEGImages/480p" / video, out / "Annotations/480p" / video
        frames_out.mkdir(parents=True, exist_ok=True)
        masks_out.mkdir(parents=True, exist_ok=True)
        for path in sorted(frames_in.glob("*.jpg")):
            with Image.open(path) as image:
                image.convert("RGB").crop(box(*image.size)).save(frames_out / path.name, "JPEG", quality=100, subsampling=0)
        for path in sorted(masks_in.glob("*.png")):
            with Image.open(path) as mask:
                mask.crop(box(*mask.size)).save(masks_out / path.name)      # palette kept, object ids unchanged
        # SAM 2.1's per-object path starts each object at the first frame its given mask is non-empty: before its start, it is left out.
        paths = sorted(masks_out.glob("*.png"))
        truth = np.stack([np.array(Image.open(p)) for p in paths])
        prompts_out = out / "Prompts/480p" / video
        prompts_out.mkdir(parents=True, exist_ok=True)
        begin = starts(truth)
        for t, path in enumerate(paths):
            with Image.open(path) as mask:
                prompt = np.array(mask)
                for object_id in set(np.unique(prompt).tolist()) - {0, 255}:
                    if object_id not in begin or t < begin[object_id]:
                        prompt[prompt == object_id] = 0
                image = Image.fromarray(prompt, mode="P")
                image.putpalette(mask.getpalette())
                image.save(prompts_out / path.name)
        first = sorted(masks_in.glob("*.png"))[0]
        whole, cut = np.array(Image.open(first)), np.array(Image.open(masks_out / first.name))
        gone = sorted(set(np.unique(whole).tolist()) - set(np.unique(cut).tolist()))
        if gone:
            lost[video] = gone
    (out / "ImageSets/2017").mkdir(parents=True, exist_ok=True)
    (out / "ImageSets/2017/val.txt").write_text("\n".join(videos) + "\n")
    (out / "lost_first_frame_objects.json").write_text(json.dumps(lost, indent=1))
    print(f"{len(videos)} videos cut to the centre square; first-frame objects outside it: {lost or 'none'}", flush=True)


def spans(truth: np.ndarray) -> dict[int, tuple[int, int]]:
    """{object: (the frame its mask is given, the last scored frame)}: bench/job/tracking.object_spans for DAVIS."""
    return {object_id: (start, len(truth) - 2) for object_id, start in starts(truth).items() if start < len(truth) - 2}


def copy(out: Path, pred: Path) -> None:
    """Each object's mask from the frame it is given, kept on every later frame; later ids are laid over earlier ones."""
    for video in (out / "ImageSets/2017/val.txt").read_text().split():
        paths = sorted((out / "Annotations/480p" / video).glob("*.png"))
        truth = np.stack([np.array(Image.open(p)) for p in paths])
        palette = Image.open(paths[0]).getpalette()
        given = spans(truth)
        (pred / video).mkdir(parents=True, exist_ok=True)
        for t, path in enumerate(sorted((out / "JPEGImages/480p" / video).glob("*.jpg"))):
            labels = np.zeros_like(truth[0])
            for object_id, (start, _) in given.items():
                if start <= t:
                    labels[truth[start] == object_id] = object_id
            image = Image.fromarray(labels, mode="P")
            image.putpalette(palette)
            image.save(pred / video / f"{path.stem}.png")


def score(out: Path, pred: Path, name: str) -> None:
    from davis2017.metrics import db_eval_boundary, db_eval_iou

    per_video = {}
    for video in (out / "ImageSets/2017/val.txt").read_text().split():
        truth = np.stack([np.array(Image.open(p)) for p in sorted((out / "Annotations/480p" / video).glob("*.png"))])
        frames = sorted((out / "JPEGImages/480p" / video).glob("*.jpg"))
        labels = np.stack([np.array(Image.open(pred / video / f"{p.stem}.png")) for p in frames])
        assert labels.shape == truth.shape, (video, labels.shape, truth.shape)
        per_video[video] = {str(o): {"j": float(db_eval_iou(truth[a + 1:b + 1] == o, labels[a + 1:b + 1] == o).mean()), "f": float(db_eval_boundary(truth[a + 1:b + 1] == o, labels[a + 1:b + 1] == o).mean()),
                                     "start": a} for o, (a, b) in spans(truth).items()}
    objects = [o for video in per_video.values() for o in video.values()]
    j, f = 100 * float(np.mean([o["j"] for o in objects])), 100 * float(np.mean([o["f"] for o in objects]))
    result = {"name": name, "scene": "centre square", "j": j, "f": f, "jf": (j + f) / 2, "objects": len(objects), "videos": per_video}
    (out / "scores").mkdir(exist_ok=True)
    (out / "scores" / f"{name}.json").write_text(json.dumps(result, indent=1))
    print(f"{name}: J&F {(j + f) / 2:.2f} (J {j:.2f}, F {f:.2f}) over {len(objects)} objects", flush=True)


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    {"make": lambda: make(Path(rest[0]), Path(rest[1])), "copy": lambda: copy(Path(rest[0]), Path(rest[1])),
     "score": lambda: score(Path(rest[0]), Path(rest[1]), rest[2])}[command]()
