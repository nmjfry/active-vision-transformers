"""Boxes of a light detector-tracker for the box-guided tracking policies (bench/policies.py, BOXED): YOLO11n with ByteTrack, run once
per tracking set on the scored scene (the centre square of each frame, native pixels), shared by every model as a teacher head is.

Each object is taken from the frame it is given at (bench/job/tracking.py object_spans), where its given mask's box stands; the
tracker's track with the largest IoU with that box (at least ASSOCIATE_IOU) becomes the object's. On every later frame the object's
box is that track's box; while the track is missing, the last box is held, and a track overlapping the held box by ASSOCIATE_IOU or
more, not taken by another object, is taken instead. No truth is read after the given frame. Detections are class-agnostic (COCO
classes are not required to match the object's).

The object that moves most (`mover`) is an oracle from the truth, for the policy that assumes it known: the mean frame-to-frame
displacement of its mask's centroid, as a share of the square's side, over the frames it is visible in.

Runs in an environment with ultralytics (pip install ultralytics lapx), not the benchmark's job environment:
    python tools/track_boxes.py --task davis --root <DAVIS> --weights yolo11n.pt --out bench/items/boxes/davis.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.job import tracking  # noqa: E402

ASSOCIATE_IOU = 0.3
IMGSZ = 640


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def mask_box(mask: np.ndarray, object_id: int) -> list[float] | None:
    """(x0, y0, x1, y1) as shares of the square's side."""
    ys, xs = np.nonzero(mask == object_id)
    if len(xs) == 0:
        return None
    h, w = mask.shape
    return [float(xs.min() / w), float(ys.min() / h), float((xs.max() + 1) / w), float((ys.max() + 1) / h)]


def centroid_motion(masks: list[np.ndarray], object_id: int) -> float:
    centres = []
    for mask in masks:
        ys, xs = np.nonzero(mask == object_id)
        centres.append((xs.mean() / mask.shape[1], ys.mean() / mask.shape[0]) if len(xs) else None)
    steps = [np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(centres, centres[1:]) if a is not None and b is not None]
    return float(np.mean(steps)) if steps else 0.0


def track_video(weights: str, frames: list[Path], masks: list[np.ndarray], spans: dict[int, tuple[int, int]], device: str) -> dict:
    from ultralytics import YOLO

    model = YOLO(weights)      # a fresh tracker state per video
    boxes = {object_id: [None] * len(frames) for object_id in spans}
    source = {object_id: [None] * len(frames) for object_id in spans}
    owner: dict[int, int | None] = {object_id: None for object_id in spans}       # object -> track id
    for t, path in enumerate(frames):
        with Image.open(path) as image:
            square = np.asarray(image.convert("RGB").crop(tracking.crop_box(*image.size)))[:, :, ::-1].copy()      # BGR, as ultralytics reads arrays
        result = model.track(square, persist=True, tracker="bytetrack.yaml", agnostic_nms=True, imgsz=IMGSZ, verbose=False, device=device)[0]
        side_h, side_w = square.shape[:2]
        tracks = {}
        if result.boxes is not None and result.boxes.id is not None:
            for track_id, xyxy in zip(result.boxes.id.int().tolist(), result.boxes.xyxy.cpu().numpy()):
                tracks[track_id] = [float(xyxy[0] / side_w), float(xyxy[1] / side_h), float(xyxy[2] / side_w), float(xyxy[3] / side_h)]
        taken = {owner[o] for o in spans if owner[o] in tracks}
        for object_id, (start, _) in sorted(spans.items()):
            if t < start:
                continue
            if t == start:
                boxes[object_id][t], source[object_id][t] = mask_box(masks[t], object_id), "given"
                reference = boxes[object_id][t]
            elif owner[object_id] in tracks:
                boxes[object_id][t], source[object_id][t] = tracks[owner[object_id]], "track"
                continue
            else:
                boxes[object_id][t], source[object_id][t] = boxes[object_id][t - 1], "held"
                reference = boxes[object_id][t]
            free = [(iou(box, reference), track_id) for track_id, box in tracks.items() if track_id not in taken]
            best = max(free, default=(0.0, None))
            if best[0] >= ASSOCIATE_IOU:
                owner[object_id] = best[1]
                taken.add(best[1])
                if t > start:
                    boxes[object_id][t], source[object_id][t] = tracks[best[1]], "track"
    return {"boxes": {str(k): v for k, v in boxes.items()}, "source": {str(k): v for k, v in source.items()}}


def tracker_cost(weights: str, device: str) -> tuple[float, float]:
    """GFLOPs of one detector forward on a square frame at IMGSZ (torch FlopCounterMode, 2 per multiply-add, as bench/job/flops.py
    counts), and its median GPU milliseconds at batch 1 (CUDA events, eager)."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from ultralytics import YOLO

    net = YOLO(weights).model.float().eval()
    x = torch.zeros(1, 3, IMGSZ, IMGSZ)
    with torch.no_grad(), FlopCounterMode(display=False) as mode:
        net(x)
    gflops = mode.get_total_flops() / 1e9
    ms = float("nan")
    if device.startswith("cuda") and torch.cuda.is_available():
        net, x = net.to(device), x.to(device)
        times = []
        with torch.no_grad():
            for i in range(250):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record(); net(x); end.record(); torch.cuda.synchronize()
                if i >= 50:
                    times.append(start.elapsed_time(end))
        ms = float(np.median(times))
    return round(gflops, 3), round(ms, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="davis", choices=sorted(tracking.DATASETS))
    parser.add_argument("--root", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--videos", default="", help="comma-separated; default: the task's list")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    import ultralytics

    root = Path(args.root)
    listed = root / "ImageSets" / "2017" / "val.txt" if args.task == "davis" else Path(tracking.__file__).resolve().parents[1] / "items" / f"{args.task}.txt"
    videos = args.videos.split(",") if args.videos else listed.read_text().split()
    gflops, ms = tracker_cost(args.weights, args.device)
    found, began = {}, time.perf_counter()
    for number, video in enumerate(videos):
        frames, mask_paths = tracking.video_files(root, video, args.task)
        masks = tracking.load_masks(mask_paths)
        spans = tracking.object_spans(masks, args.task)
        item = track_video(args.weights, frames, masks, spans, args.device)
        motion = {str(o): centroid_motion(masks, o) for o in spans}
        item.update(motion=motion, mover=int(max(motion, key=motion.get)) if motion else None, frames=len(frames))
        found[video] = item
        print(f"{number + 1}/{len(videos)} {video}: {len(spans)} objects, mover {item['mover']}, {time.perf_counter() - began:.0f} s", flush=True)
    out = {"task": args.task, "scene": "centre square", "detector": Path(args.weights).name, "weights_sha256": hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
           "ultralytics": ultralytics.__version__, "tracker": "bytetrack.yaml (ultralytics defaults)", "imgsz": IMGSZ, "agnostic_nms": True,
           "associate_iou": ASSOCIATE_IOU, "gflops_per_frame": gflops, "ms_per_frame": ms, "objects_rule": tracking.OBJECTS_RULE,
           "mover": "oracle from the truth: the largest mean frame-to-frame displacement of the mask centroid", "videos": found}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    print(f"wrote {args.out}: {len(found)} videos; detector {gflops} GFLOPs, {ms} ms a frame", flush=True)


if __name__ == "__main__":
    main()
