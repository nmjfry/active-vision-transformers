"""Boxes of the light detector for the box-guided policies on still images (bench/policies.py, MULTI on ADE20K and NYUv2): YOLO11n, the
detector of tools/track_boxes.py with the same settings (class-agnostic NMS, 640 px input, ultralytics' default confidence), run once
per still set on the scored scene (the centre square of each image at its own pixels, as the task cuts it), shared by every model as a
teacher head is. A still image has no objects given by the task, so every detection is an object: kept in the detector's order of
confidence, at most MAX_OBJECTS, as shares of the square's side. An image with no detection has no boxes (the policies then place
their looks as U-IID).

Runs in an environment with ultralytics, not the benchmark's job environment:
    python tools/detect_still_boxes.py --task ade --root <ADEChallengeData2016/images/validation> --weights yolo11n.pt --out bench/items/still_boxes/ade.json
    python tools/detect_still_boxes.py --task nyu --root <NYU> --weights yolo11n.pt --out bench/items/still_boxes/nyu.json
    python tools/detect_still_boxes.py --task navi_square --root <NAVI_ROOT> --weights yolo11n.pt --out bench/items/still_boxes/navi_square.json
    python tools/detect_still_boxes.py --task spair_square --root <SPAIR_ROOT> --weights yolo11n.pt --out bench/items/still_boxes/spair_square.json
(--root for nyu holds nyu_test.txt and the frames it names; navi_square and spair_square take the images of their pairs,
bench/job/correspondence.py, named as the pairs name them. Each image's detections' classes and confidences are kept beside its boxes.)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

from PIL import Image

IMGSZ = 640
MAX_OBJECTS = 16        # the most fixations a still row places (policies.MULTI_STILL_COUNTS)


def centre_box(width: int, height: int) -> tuple[int, int, int, int]:
    """The largest centred square (bench/job/adapter.py centre_box)."""
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    return left, top, left + side, top + side


def images(task: str, root: Path) -> list[tuple[str, Path]]:
    """(name, path) as the tasks key their looks: ADE20K by the image's stem, NYUv2 by depth.sample_name of its test row, the
    correspondence sets by the names of their pairs (<object>/<image> on NAVI, <category>/<image> on SPair)."""
    if task in ("navi_square", "spair_square"):
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from bench.job import correspondence as corr

        pairs = corr.TASKS[task]["pairs"](root, None, True)
        names = sorted({p[key] for p in pairs for key in ("a", "b")})
        if task == "navi_square":      # the prepared centre squares (tools/prepare_navi.py)
            return [(name, root / "images_square" / f"{name.replace('/', '__')}.jpg") for name in names]
        return [(name, root / "JPEGImages" / f"{name}.jpg") for name in names]
    if task == "ade":
        return [(path.stem, path) for path in sorted(root.glob("*.jpg"))]
    rows = sorted(line.split() for line in (root / "nyu_test.txt").read_text().splitlines() if line.strip())
    return [(row[0].strip("/").removesuffix(".jpg").replace("/", "_"), root / row[0].strip("/")) for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("ade", "nyu", "navi_square", "spair_square"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    import ultralytics
    from ultralytics import YOLO

    model = YOLO(args.weights)
    found, detail, began = {}, {}, time.time()
    named = images(args.task, args.root)
    for name, path in named:
        with Image.open(path) as image:
            square = image.convert("RGB").crop(centre_box(*image.size))
        result = model.predict(square, agnostic_nms=True, imgsz=IMGSZ, verbose=False, device=args.device)[0]
        side = square.size[0]
        order = result.boxes.conf.argsort(descending=True)[:MAX_OBJECTS]
        found[name] = [[round(float(v) / side, 5) for v in result.boxes.xyxy[i].tolist()] for i in order.tolist()]
        detail[name] = [[result.names[int(result.boxes.cls[i])], round(float(result.boxes.conf[i]), 4)] for i in order.tolist()]
    counts = [len(v) for v in found.values()]
    out = {"task": args.task, "scene": "centre square", "detector": Path(args.weights).name, "weights_sha256": hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
           "ultralytics": ultralytics.__version__, "imgsz": IMGSZ, "agnostic_nms": True, "max_objects": MAX_OBJECTS,
           "objects_rule": "every detection is an object, in the detector's order of confidence", "images_without_boxes": sum(1 for c in counts if not c),
           "mean_objects": round(sum(counts) / len(counts), 3), "images": found, "classes_confidences": detail}
    args.out.write_text(json.dumps(out))
    print(f"{args.task}: {len(found)} images, {out['mean_objects']} objects on average, {out['images_without_boxes']} with none, {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
