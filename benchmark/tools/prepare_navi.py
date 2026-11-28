"""NAVI's correspondence pairs for bench/job/correspondence.py (task navi), made as Probe3D makes its test set (mbanani/probe3d,
evals/datasets/navi.py with split "test", data_processing/resize_navi.py, evaluate_navi_correspondence.py; the DINOv3 paper's App. D.3).

Probe3D's test set: the in-the-wild images ("wild_set") of every object that also has a multiview scene; each image is paired with a
random other image of its object whose camera rotation differs by at most 120 degrees, and every fourth image of the list is a pair's
first image. Each image is the 1,024 px short-side copy of the original (EXIF orientation applied, bicubic), brought to 512 px short side
and cut to its centre 512 x 512 (nearest), and then cut to the square around the object (the pixels with depth, made square on the
box's longer side) and resized to 512 x 512 (nearest). The object's 3D points come from the depth map through the same cuts, in the
camera's frame in metres; the evaluation reads them on a 128 x 128 grid (nearest, scale 0.25).

What this writes under <out>:
  images/<object>__<image>.jpg  the square around the object, cut from the 1,024 px copy at twice the 512 px box (JPEG quality 95), so
                                each model resizes it to its own scene;
  xyz/<object>__<image>.npy     (3, 128, 128) float32 3D points, 0 where there is no object;
  images_square/, xyz_square/   the same for the centre-square scene (task navi_square): Probe3D's cut before its crop around the
                                object, the centre 512 x 512 of the 512 px short side, cut from the 1,024 px copy at twice its box;
  pairs.json                    the pairs: {"a", "b", "rt"}, rt the 3 x 4 transform from a's camera frame to b's.
Probe3D orders images and objects as the file system lists them and draws the partners with torch.manual_seed(8); here both lists
are sorted and each partner is drawn by its own seed (the object and the image's name), so the same pairs come out on any machine.

    python tools/prepare_navi.py <navi_v1 root: <object>/wild_set, <object>/multiview_*> <out>"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

MAX_ANGLE = 120.0
SHORT = 1024            # resize_navi.py's short side
SIDE = 512              # the dataset's image_size
GRID = 128              # the evaluation's scale_factor 0.25


def rotation(q) -> np.ndarray:
    """Probe3D's quaternion_to_rotation_matrix: q = (w, x, y, z)."""
    w, x, y, z = (float(v) for v in q)
    s = 2.0 / (w * w + x * x + y * y + z * z)
    return np.array([[1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
                     [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
                     [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]])


def pose(annotation: dict) -> np.ndarray:
    """4 x 4 camera matrix of an annotation (camera_matrices_from_annotation), translation in metres."""
    out = np.eye(4)
    out[:3, :3] = rotation(annotation["camera"]["q"])
    out[:3, 3] = np.asarray(annotation["camera"]["t"], dtype=np.float64) / 1000.0
    return out


def angle(a: np.ndarray, b: np.ndarray) -> float:
    trace = np.trace(a[:3, :3] @ b[:3, :3].T)
    return float(np.degrees(np.arccos(np.clip(0.5 * trace - 0.5, -1, 1))))


def nearest(array: np.ndarray, height: int, width: int) -> np.ndarray:
    """torchvision's nearest resize of an (H, W, ...) array: source index floor(i * in / out)."""
    rows = np.minimum((np.arange(height) * array.shape[0] / height).astype(np.int64), array.shape[0] - 1)
    cols = np.minimum((np.arange(width) * array.shape[1] / width).astype(np.int64), array.shape[1] - 1)
    return array[rows][:, cols]


def short_side(width: int, height: int, short: int) -> tuple[int, int]:
    """(W, H) with the short side at `short`, as torchvision's Resize(int) computes it."""
    if width <= height:
        return short, int(short * height / width)
    return int(short * width / height), short


def centre(width: int, height: int, side: int) -> tuple[int, int]:
    """torchvision's CenterCrop offsets (left, top)."""
    return int(round((width - side) / 2.0)), int(round((height - side) / 2.0))


def square_box(mask: np.ndarray) -> tuple[int, int, int]:
    """Probe3D's bbox_crop on a (H, W) mask: (top, left, side) of the square around it."""
    ys, xs = np.nonzero(mask)
    tl = np.array([ys.min(), xs.min()])
    br = np.array([ys.max(), xs.max()])
    size = br - tl
    side = int(size.max())
    assert side <= min(mask.shape), "aspect ratio prevents square crop"
    pad = side - size
    start = tl - pad // 2
    if (start >= 0).all() and (start + side <= np.array(mask.shape)).all():
        return int(start[0]), int(start[1]), side
    far = np.clip(tl - pad, 0, None)
    return int(far[0]), int(far[1]), side


def prepare(job: tuple) -> dict:
    """One image: its crop for the models and its 3D points."""
    folder, image_id, annotation, out = job
    with Image.open(folder / "images" / f"{image_id}.jpg") as original:
        original = ImageOps.exif_transpose(original).convert("RGB")
        width, height = original.size
        factor = SHORT / min(width, height)
        copy = original.resize((int(width * factor), int(height * factor)), Image.BICUBIC)
    with Image.open(folder / "depth" / f"{image_id}.png") as depth_png:
        dw, dh = depth_png.size
        factor = SHORT / min(dw, dh)
        depth_png = depth_png.resize((int(dw * factor), int(dh * factor)), Image.NEAREST)
        raw = np.asarray(depth_png).astype(np.uint16).astype(np.float32)
    with np.errstate(divide="ignore"):
        depth = np.where(raw > 0, (2 ** 16 - 1) * 10.0 / raw, 0.0) / 1000.0      # read_depth, then millimetres to metres
    assert depth.shape[::-1] == copy.size, (image_id, depth.shape, copy.size)
    # 512 px short side and the centre square (nearest), the camera of that square, the 3D points
    w512, h512 = short_side(*copy.size, SIDE)
    left, top = centre(w512, h512, SIDE)
    depth = nearest(depth, h512, w512)[top:top + SIDE, left:left + SIDE]
    orig_h, orig_w = annotation["image_size"]
    focal = annotation["camera"]["focal_length"] * SIDE / min(orig_h, orig_w)
    grid_x, grid_y = np.meshgrid(np.arange(SIDE) + 0.5, np.arange(SIDE) + 0.5)
    xyz = np.stack([(grid_x - 0.5 * SIDE) / focal * depth, (grid_y - 0.5 * SIDE) / focal * depth, depth])         # K^-1 (u, v, 1) depth
    xyz_square = nearest(xyz.transpose(1, 2, 0), GRID, GRID).transpose(2, 0, 1).astype(np.float32)      # the centre square at scale 0.25
    box_top, box_left, side = square_box(depth > 0)
    xyz = xyz[:, box_top:box_top + side, box_left:box_left + side]
    xyz = nearest(xyz.transpose(1, 2, 0), SIDE, SIDE)                    # the shared Resize to 512 x 512 (nearest)
    xyz = nearest(xyz, GRID, GRID).transpose(2, 0, 1).astype(np.float32)  # the evaluation's scale 0.25 (nearest)
    # The same square on the 1,024 px copy: its 512 px box, through the centre cut, at twice the scale.
    scale = copy.size[0] / w512
    crop = copy.crop((round((box_left + left) * scale), round((box_top + top) * scale), round((box_left + left + side) * scale), round((box_top + top + side) * scale)))
    name = f"{folder.parent.name}__{image_id}"
    crop.save(out / "images" / f"{name}.jpg", quality=95)
    np.save(out / "xyz" / f"{name}.npy", xyz)
    square = copy.crop((round(left * scale), round(top * scale), round((left + SIDE) * scale), round((top + SIDE) * scale)))
    square.save(out / "images_square" / f"{name}.jpg", quality=95)
    np.save(out / "xyz_square" / f"{name}.npy", xyz_square)
    return {"name": name, "crop_px": crop.size[0], "object_cells": int((xyz[2] > 0).sum()), "square_object_cells": int((xyz_square[2] > 0).sum())}


def main(root: str, out: str) -> int:
    root, out = Path(root), Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "xyz").mkdir(parents=True, exist_ok=True)
    (out / "images_square").mkdir(parents=True, exist_ok=True)
    (out / "xyz_square").mkdir(parents=True, exist_ok=True)
    instances, annotations = [], {}
    for obj in sorted(p for p in root.iterdir() if p.is_dir()):
        scenes = [p.name for p in obj.iterdir() if p.is_dir() and (p.name == "wild_set" or p.name.startswith("multiview"))]
        if "wild_set" not in scenes or len(scenes) == 1:
            print(f"skipping object {obj.name}")
            continue
        wild = obj / "wild_set"
        listed = {a["filename"].split(".")[0]: a for a in json.loads((wild / "annotations.json").read_text())}
        ids = sorted(p.stem for p in (wild / "images").glob("*.jpg") if "_" not in p.stem)
        annotations[obj.name] = listed
        instances += [(obj.name, image_id) for image_id in ids]
    partner = {}
    for obj in sorted(annotations):
        ids = [i for o, i in instances if o == obj]
        poses = {i: pose(annotations[obj][i]) for i in ids}
        for image_id in ids:
            candidates = [other for other in ids if 0 < angle(poses[image_id], poses[other]) <= MAX_ANGLE]
            seed = int.from_bytes(hashlib.sha256(f"navi:{obj}:{image_id}".encode()).digest()[:8], "little")
            partner[(obj, image_id)] = candidates[np.random.default_rng(seed).integers(len(candidates))] if candidates else None
    chosen = [inst for inst in instances[::4] if partner[inst] is not None]
    needed = sorted({inst for inst in chosen} | {(obj, partner[(obj, image_id)]) for obj, image_id in chosen})
    jobs = [(root / obj / "wild_set", image_id, annotations[obj][image_id], out) for obj, image_id in needed]
    with ProcessPoolExecutor(16) as pool:
        made = {item["name"]: item for item in pool.map(prepare, jobs, chunksize=4)}
    pairs = []
    for obj, image_id in chosen:
        other = partner[(obj, image_id)]
        rt = pose(annotations[obj][other]) @ np.linalg.inv(pose(annotations[obj][image_id]))
        pairs.append({"a": f"{obj}/{image_id}", "b": f"{obj}/{other}", "rt": np.round(rt[:3], 8).tolist(), "angle": round(angle(pose(annotations[obj][image_id]), pose(annotations[obj][other])), 3)})
    (out / "pairs.json").write_text(json.dumps({"source": "NAVI v1 (navi_v1.tar.gz), wild sets; Probe3D's test pairs", "pairs": pairs}, indent=0))
    cells = [m["object_cells"] for m in made.values()]
    square = [m["square_object_cells"] for m in made.values()]
    print(f"{len(annotations)} objects, {len(instances)} wild images, {len(pairs)} pairs over {len(made)} images -> {out}; object cells of 128 x 128: "
          f"min {min(cells)}, median {int(np.median(cells))}; on the centre square min {min(square)}, median {int(np.median(square))}, "
          f"{sum(c < 1000 for c in square)} images under 1,000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
