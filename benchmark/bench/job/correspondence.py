"""Keypoint correspondence between two images (DINOv3 paper, arXiv 2508.10104, Sec. 6.1.3 and App. D.3, which follows Probe3D: El Banani
et al., "Probing the 3D Awareness of Visual Foundation Models", CVPR 2024, mbanani/probe3d), scored without a head: features of one
image are matched to the other's by cosine similarity.

navi, geometric correspondence on NAVI's in-the-wild images (Jampani et al., NeurIPS 2023 Datasets and Benchmarks): every fourth image of
the objects' wild sets, each paired with a random other image of the same object within 120 degrees of rotation (tools/prepare_navi.py
makes the pairs, the square crops around the object and the object's 3D points). Both maps are brought bicubically to the 128 x 128
grid of the 3D points; each object pixel of the first image is matched to its nearest object pixel of the second, the 1,000 matches of
the best ratio test (1 - d1 / d2, cosine distances to the two nearest) are kept, and the 3D error of each is measured through the
known poses and depths. Recall within 1, 2 and 5 cm, averaged over the three, is the value.

spair, semantic correspondence on SPair-71k's test pairs (Min et al., 2019): per category, 200 pairs drawn with Probe3D's seed from the
category's test pairs (its viewpoint "all" column; the list sorted first, as Probe3D's file order is the file system's). Each image is
padded at the right or bottom to a square with white, as Probe3D does. Every keypoint annotated in both images is read bilinearly from
the first map and matched to the cell of the highest similarity in the second; it is correct within 0.1 of the larger side of the second
image's object box. Recall per category, averaged over the 18 categories, is the value.

Two scenes, as the other tasks' two tables: navi_square and spair_square (our preferable, --square) take the largest centred square of
each image, as every task's centre-square table does. NAVI's is Probe3D's cut before its crop around the object (the short side at 512 px,
the centre 512 x 512) and the 3D points on that square; on SPair a keypoint outside either image's square is not scored, and the
threshold stays 0.1 of the larger side of the target's object box (in the image's pixels). navi and spair (their preferable) are
Probe3D's scenes as above. The scene is resized to the model's (square already); the teacher reads it at 512 px, as on the other tasks,
a 32 x 32 map. The DINOv3 paper runs the teacher at 512 px on NAVI and 1,024 px on SPair; here every map is 32 x 32. Matched cells are
taken at their centres (Probe3D's SPair code takes a cell's corner and reads keypoints with align_corners=True, half a cell apart).
A row (policy, view) runs each image's 21 glimpses (the fixed sequence keyed by the image's name, so an image sees the same looks in
every pair and for every model) and reads after every glimpse, as ADE20K does: the value is after the 21st, the curve after each.

Region policies (policies.REGION, centre-square scenes only) place each glimpse uniformly inside a region of the image: the ground-truth
object (GT-MASK-IID: NAVI's pixels with 3D points, SPair's segmentation of the pair's category; GT-Obj-IID: their box), both oracles,
or YOLO11n's boxes of the scene (Obj-IID: their union; Obj1-IID: the most confident one; tools/detect_still_boxes.py,
bench/items/still_boxes/<task>.json). The box layouts of several fixations a look (policies.MULTI: Obj-Tile and the others)
run on the same boxes as on ADE20K and NYUv2 (bench/job/still_looks.py): one rollout per count of fixations in still_looks.COUNTS, read
once after the count. Obj runs as a fixed sequence of 21 glimpses around the same boxes (still_looks.fixed_looks). Each result keeps, at reads PER_PAIR_READS, every pair's own counts, for paired comparisons."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .. import policies
from . import still_looks
from .adapter import Adapter, centre_box

READS = tuple(range(1, 22))
PER_PAIR_READS = (1, 2, 4, 8, 16, 21)
STILL_BOXES = Path(__file__).resolve().parents[1] / "items" / "still_boxes"
SPAIR_CLASS_IDS = {"aeroplane": 1, "bicycle": 2, "bird": 3, "boat": 4, "bottle": 5, "bus": 6, "car": 7, "cat": 8, "chair": 9, "cow": 10, "dog": 12, "horse": 13,
                   "motorbike": 14, "person": 15, "pottedplant": 16, "sheep": 17, "train": 19, "tvmonitor": 20}      # PASCAL VOC's, as Probe3D's CLASS_IDS
BATCH_PAIRS = 32
TEACHER_PX = 512
NAVI_GRID = 128                 # the 3D points' grid: Probe3D's 512 px crop at scale 0.25
NAVI_MATCHES = 1000
NAVI_THRESHOLDS_M = (0.01, 0.02, 0.05)
SPAIR_PAIRS = 200
SPAIR_SEED = 20
SPAIR_THRESHOLD = 0.10
SPAIR_CLASSES = ("aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dog", "horse", "motorbike", "person",
                 "pottedplant", "sheep", "train", "tvmonitor")


# ---------------------------------------------------------------- the two datasets


def navi_pairs(root: Path, limit: int | None, square: bool = False) -> list[dict]:
    """tools/prepare_navi.py's pairs: {"a", "b", "rt"} with rt the 3 x 4 pose of b's camera from a's."""
    pairs = json.loads((root / "pairs.json").read_text())["pairs"]
    return pairs[:limit] if limit else pairs


def spair_pairs(root: Path, limit: int | None, square: bool = False) -> list[dict]:
    """Probe3D's draw: per category, the test pairs shuffled with random.seed(20) and the first 200, from the sorted file list."""
    files = sorted((root / "PairAnnotation" / "test").glob("*.json"))
    annotations = [json.loads(path.read_text()) for path in files]
    images: dict[str, dict] = {}
    pairs = []
    for category in SPAIR_CLASSES:
        chosen = [a for a in annotations if a["category"] == category]
        random.seed(SPAIR_SEED)
        random.shuffle(chosen)
        for pair in chosen[:SPAIR_PAIRS]:
            names = [f"{category}/{pair[key].removesuffix('.jpg')}" for key in ("src_imname", "trg_imname")]
            for name in names:
                if name not in images:
                    images[name] = json.loads((root / "ImageAnnotation" / f"{name}.json").read_text())
            left, top, right, bottom = pair["trg_bndbox"]
            target = images[names[1]]
            side = min(target["image_width"], target["image_height"]) if square else max(pair["trg_imsize"][:2])      # the target scene's side, in px
            pairs.append({"a": names[0], "b": names[1], "category": category, "kps_a": keypoints(images[names[0]], square), "kps_b": keypoints(target, square),
                          "scale": max(right - left, bottom - top) / side})
    return pairs[:limit] if limit else pairs


def keypoints(annotation: dict, square: bool = False) -> list:
    """Every keypoint slot of an SPair image, [x, y] in [0, 1] of its scene or None, in slot order: the padded square, or with square
    the largest centred square, where a keypoint outside it is None."""
    width, height = annotation["image_width"], annotation["image_height"]
    left, top, right, _ = centre_box(width, height) if square else (0, 0, max(width, height), 0)
    side = right - left
    out = []
    for i in range(len(annotation["kps"])):
        slot = annotation["kps"][str(i)]
        place = None if slot is None else [(slot[0] - left) / side, (slot[1] - top) / side]
        out.append(place if place is not None and 0 <= place[0] < 1 and 0 <= place[1] < 1 else None)
    return out


def navi_image(root: Path, name: str, square: bool = False) -> Image.Image:
    with Image.open(root / ("images_square" if square else "images") / f"{name.replace('/', '__')}.jpg") as image:
        return image.convert("RGB")


def spair_image(root: Path, name: str, square: bool = False) -> Image.Image:
    """The image padded at the right or bottom to a square with white (Probe3D's SPairDataset.get_image, square=True), or with square its
    largest centred square."""
    with Image.open(root / "JPEGImages" / f"{name}.jpg") as image:
        image = image.convert("RGB")
    if square:
        return image.crop(centre_box(*image.size))
    side = max(image.size)
    square = Image.new("RGB", (side, side), (255, 255, 255))
    square.paste(image, (0, 0))
    return square


def box_region(box, size: int = 256) -> np.ndarray:
    """A box (x0, y0, x1, y1) in shares of the scene's side, rasterised on a size x size grid."""
    region = np.zeros((size, size), bool)
    x0, y0, x1, y1 = (int(round(v * size)) for v in box)
    region[max(0, y0):max(min(size, y1), y0 + 1), max(0, x0):max(min(size, x1), x0 + 1)] = True
    return region


def mask_box(mask: np.ndarray) -> np.ndarray:
    """The box of a mask, as a mask of the same grid."""
    region = np.zeros_like(mask)
    if mask.any():
        ys, xs = np.nonzero(mask)
        region[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    return region


_BOXES: dict[str, dict] = {}


def detector_region(task: str, name: str, policy: str) -> np.ndarray | None:
    """Obj-IID: the union of the detector's boxes of the image; Obj1-IID: its most confident box; None without a box."""
    if task not in _BOXES:
        path = STILL_BOXES / f"{task}.json"
        if not path.exists():
            raise SystemExit(f"{policy} on {task}: no detector boxes ({path}; tools/detect_still_boxes.py makes them)")
        _BOXES[task] = json.loads(path.read_text())
    boxes = _BOXES[task]["images"].get(name) or []
    if not boxes:
        return None
    if policy == "Obj1-IID":
        boxes = boxes[:1]
    return np.logical_or.reduce([box_region(box) for box in boxes])


def navi_region(root: Path, name: str, policy: str) -> np.ndarray | None:
    if policy in ("Obj-IID", "Obj1-IID"):
        return detector_region("navi_square", name, policy)
    mask = np.load(root / "xyz_square" / f"{name.replace('/', '__')}.npy")[2] > 0
    return mask if policy == "GT-MASK-IID" else mask_box(mask)


def spair_region(root: Path, name: str, policy: str) -> np.ndarray | None:
    if policy in ("Obj-IID", "Obj1-IID"):
        return detector_region("spair_square", name, policy)
    with Image.open(root / "Segmentation" / f"{name}.png") as label:
        mask = np.asarray(label.crop(centre_box(*label.size))) == SPAIR_CLASS_IDS[name.split("/")[0]]
    if policy == "GT-MASK-IID":
        return mask
    annotation = json.loads((root / "ImageAnnotation" / f"{name}.json").read_text())
    left, top, right, _ = centre_box(annotation["image_width"], annotation["image_height"])
    side = right - left
    x0, y0, x1, y1 = annotation["bndbox"]
    return box_region(np.clip([(x0 - left) / side, (y0 - top) / side, (x1 - left) / side, (y1 - top) / side], 0, 1))


TASKS = {
    "navi_square": {"dataset": "NAVI wild sets, every fourth image with a partner within 120 degrees", "pairs": navi_pairs, "image": navi_image, "n_expected": None, "region": navi_region,
                    "metric": "recall at 1, 2 and 5 cm, averaged", "scene": "centre square",
                    "head": f"nearest neighbour, cosine, on maps bicubic to {NAVI_GRID} x {NAVI_GRID}; the {NAVI_MATCHES} matches of the best ratio test"},
    "spair_square": {"dataset": "SPair-71k test, 200 pairs per category", "pairs": spair_pairs, "image": spair_image, "n_expected": SPAIR_PAIRS * len(SPAIR_CLASSES), "region": spair_region,
                     "metric": f"keypoint recall within {SPAIR_THRESHOLD:g} of the object box's larger side, averaged over the categories", "scene": "centre square",
                     "head": "nearest neighbour, cosine, keypoints read bilinearly, the matched cell's centre"},
    "navi": {"dataset": "NAVI wild sets, every fourth image with a partner within 120 degrees", "pairs": navi_pairs, "image": navi_image, "n_expected": None,
             "metric": "recall at 1, 2 and 5 cm, averaged", "scene": "Probe3D's square crop around the object",
             "head": f"nearest neighbour, cosine, on maps bicubic to {NAVI_GRID} x {NAVI_GRID}; the {NAVI_MATCHES} matches of the best ratio test"},
    "spair": {"dataset": "SPair-71k test, 200 pairs per category", "pairs": spair_pairs, "image": spair_image, "n_expected": SPAIR_PAIRS * len(SPAIR_CLASSES),
              "metric": f"keypoint recall within {SPAIR_THRESHOLD:g} of the object box's larger side, averaged over the categories", "scene": "the whole image padded to a square",
              "head": "nearest neighbour, cosine, keypoints read bilinearly, the matched cell's centre"},
}


# ---------------------------------------------------------------- scoring one batch of pairs


class NaviScore:
    """Hits within each threshold and matches, summed over the pairs, per read."""

    def __init__(self, root: Path, device: str, square: bool = False):
        self.root, self.device, self.folder = root, device, "xyz_square" if square else "xyz"
        self.hits: dict = {}
        self.count: dict = {}
        self.per_pair: dict = {}
        self._xyz: dict[str, torch.Tensor] = {}

    def xyz(self, name: str) -> torch.Tensor:
        if name not in self._xyz:
            self._xyz[name] = torch.from_numpy(np.load(self.root / self.folder / f"{name.replace('/', '__')}.npy")).float()
        return self._xyz[name]

    @torch.no_grad()
    def pair(self, fa: torch.Tensor, fb: torch.Tensor, pair: dict) -> tuple[np.ndarray, int]:
        """fa, fb (G, G, D): hits within each threshold and the number of matches."""
        xa, xb = self.xyz(pair["a"]).to(self.device), self.xyz(pair["b"]).to(self.device)        # (3, 128, 128)
        up = lambda f: F.interpolate(f.permute(2, 0, 1)[None].float(), size=(NAVI_GRID, NAVI_GRID), mode="bicubic", align_corners=False)[0]  # noqa: E731
        ma, mb = xa[2] > 0, xb[2] > 0
        pa = F.normalize(up(fa).permute(1, 2, 0)[ma], dim=-1)
        pb = F.normalize(up(fb).permute(1, 2, 0)[mb], dim=-1)
        nearest, second, index = [], [], []
        for start in range(0, len(pa), 4096):
            top = (pa[start:start + 4096] @ pb.T).topk(2, dim=1)
            nearest.append(1 - top.values[:, 0])
            second.append(1 - top.values[:, 1])
            index.append(top.indices[:, 0])
        nearest, second, index = torch.cat(nearest), torch.cat(second), torch.cat(index)
        weight = 1 - nearest.clamp(min=1e-9) / second.clamp(min=1e-9)
        kept = weight.topk(min(NAVI_MATCHES, len(weight))).indices
        points_a, points_b = xa.permute(1, 2, 0)[ma][kept], xb.permute(1, 2, 0)[mb][index[kept]]
        rt = torch.tensor(pair["rt"], device=self.device, dtype=torch.float32)
        error = (points_a @ rt[:, :3].T + rt[:, 3] - points_b).norm(dim=1)
        return np.array([int((error < t).sum()) for t in NAVI_THRESHOLDS_M]), len(kept)

    def add(self, read: int, batch: list[dict], fa: torch.Tensor, fb: torch.Tensor) -> None:
        for i, pair in enumerate(batch):
            hits, count = self.pair(fa[i], fb[i], pair)
            self.hits[read] = self.hits.get(read, 0) + hits
            self.count[read] = self.count.get(read, 0) + count
            if read in PER_PAIR_READS:
                self.per_pair.setdefault(read, []).append([*hits.tolist(), count])

    def value(self, read: int) -> tuple[float, dict]:
        recall = 100 * self.hits[read] / max(self.count[read], 1)
        return float(recall.mean()), {"recall_cm": {f"{100 * t:g}": float(r) for t, r in zip(NAVI_THRESHOLDS_M, recall, strict=True)}, "matches": int(self.count[read]),
                                      **({"per_pair": self.per_pair[read], "per_pair_fields": ["hits 1 cm", "hits 2 cm", "hits 5 cm", "matches"]} if read in self.per_pair else {})}


class SpairScore:
    """Correct keypoints and keypoints, per category and read."""

    def __init__(self, root: Path, device: str, square: bool = False):
        self.device = device
        self.correct: dict = {}
        self.total: dict = {}
        self.per_pair: dict = {}

    @torch.no_grad()
    def add(self, read: int, batch: list[dict], fa: torch.Tensor, fb: torch.Tensor) -> None:
        grid_rows, grid_cols = fa.shape[1:3]
        ua, ub = F.normalize(fa.float(), dim=-1), F.normalize(fb.float(), dim=-1)
        for i, pair in enumerate(batch):
            both = [s for s, (a, b) in enumerate(zip(pair["kps_a"], pair["kps_b"], strict=True)) if a is not None and b is not None]
            if not both:
                if read in PER_PAIR_READS:
                    self.per_pair.setdefault(read, []).append([pair["category"], 0, 0])
                continue
            uv = torch.tensor([pair["kps_a"][s] for s in both], device=self.device, dtype=torch.float32)
            grid = (uv * 2 - 1)[None, :, None, :]
            wanted = F.grid_sample(ua[i].permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False, padding_mode="border")[0, :, :, 0].T   # (K, D)
            index = (wanted @ ub[i].reshape(-1, ub.shape[-1]).T).argmax(1)
            found = torch.stack([(index % grid_cols + 0.5) / grid_cols, (index // grid_cols + 0.5) / grid_rows], -1)
            truth = torch.tensor([pair["kps_b"][s] for s in both], device=self.device, dtype=torch.float32)
            correct = int(((found - truth).norm(dim=1) / pair["scale"] < SPAIR_THRESHOLD).sum())
            key = (read, pair["category"])
            self.correct[key] = self.correct.get(key, 0) + correct
            self.total[key] = self.total.get(key, 0) + len(both)
            if read in PER_PAIR_READS:
                self.per_pair.setdefault(read, []).append([pair["category"], correct, len(both)])

    def value(self, read: int) -> tuple[float, dict]:
        per = {c: 100 * self.correct[(read, c)] / self.total[(read, c)] for c in SPAIR_CLASSES if self.total.get((read, c))}
        return float(np.mean(list(per.values()))), {"per_category": per, "keypoints": int(sum(self.total.get((read, c), 0) for c in SPAIR_CLASSES)),
                                                   **({"per_pair": self.per_pair[read], "per_pair_fields": ["category", "correct", "keypoints"]} if read in self.per_pair else {})}


SCORERS = {"navi": NaviScore, "spair": SpairScore}


# ---------------------------------------------------------------- the job


def teacher_maps(teacher, images: list[Image.Image], device: str) -> torch.Tensor:
    """The teacher on each image at 512 px (bilinear, ImageNet-normalised, as tracking.teacher_features): (B, 32, 32, D)."""
    from canvit_pytorch.benchmarks.ade20k.dataset import EvaluationTransform

    transform = EvaluationTransform(TEACHER_PX).image_transform
    with torch.no_grad():
        patches = teacher(torch.stack([transform(image) for image in images]).to(device).float()).patches
    side = TEACHER_PX // 16
    return patches.reshape(len(images), side, side, -1).float()


def run(task: str, adapter: Adapter, root: Path, out: Path, rows: list[tuple[str, int]], limit: int | None, teacher, device: str, square: bool = False) -> list[dict]:
    """rows: (policy, view). Every pair's two images run the row's 21 glimpses side by side, read after each; the teacher is scored once.
    square: the largest centred square of each image (the tasks navi_square, spair_square)."""
    dataset, task = task, f"{task}_square" if square else task
    spec = TASKS[task]
    pairs = spec["pairs"](root, limit, square)
    expected = spec["n_expected"] or len(spec["pairs"](root, None, square))
    unsupported = sorted({policy for policy, _ in rows if policy in policies.BOXED and policy != "Obj"})
    if unsupported:
        raise SystemExit(f"{', '.join(unsupported)}: follows the object that moves most, a video policy")
    guided = sorted({policy for policy, _ in rows if policy in policies.GUIDED})
    if guided and not (adapter.record.get("look_guide") or {}).get("probe"):
        raise SystemExit(f"{', '.join(guided)}: the record declares no look_guide probe for the policy to read")
    regional = sorted({policy for policy, _ in rows if policy in policies.REGION + policies.MULTI + policies.BOXED})
    if regional and not square:
        raise SystemExit(f"{', '.join(regional)}: regions and detector boxes are made on the centre-square scenes only (--square)")
    out.mkdir(parents=True, exist_ok=True)
    loader = ThreadPoolExecutor(max_workers=16)
    batches = [pairs[start:start + BATCH_PAIRS] for start in range(0, len(pairs), BATCH_PAIRS)]

    def load(batch: list[dict]) -> list[Image.Image]:
        return list(loader.map(lambda name: spec["image"](root, name, square), [p["a"] for p in batch] + [p["b"] for p in batch]))

    teacher_value, teacher_detail = None, {}
    if teacher is not None:
        scorer = SCORERS[dataset](root, device, square)
        for batch in batches:
            maps = teacher_maps(teacher, load(batch), device)
            scorer.add(0, batch, maps[: len(batch)], maps[len(batch):])
        teacher_value, teacher_detail = scorer.value(0)
        print(f"{task} teacher: {teacher_value:.2f} on {len(pairs)} pairs", flush=True)

    summaries = []
    for policy, view in rows:
        reads = still_looks.COUNTS if policy in policies.MULTI else READS      # fixations for a MULTI row, glimpses otherwise
        scorer, spent, count, began = SCORERS[dataset](root, device, square), 0.0, 0, time.perf_counter()
        prefetch = ThreadPoolExecutor(max_workers=1)
        upcoming = prefetch.submit(load, batches[0])
        for number, batch in enumerate(batches):
            images = upcoming.result()
            if number + 1 < len(batches):
                upcoming = prefetch.submit(load, batches[number + 1])
            scenes = torch.stack([adapter.whole(image) for image in images])
            half = len(batch)

            def observe(n: int, state) -> None:
                maps = adapter.read(state).to(device)
                scorer.add(n, batch, maps[:half], maps[half:])

            if policy in policies.GUIDED:
                spent += still_looks.guided_rollout(adapter, scenes, READS[-1], lambda g, state: observe(g + 1, state))
                count += len(scenes) * READS[-1]
            elif policy in policies.MULTI:
                names = [p["a"] for p in batch] + [p["b"] for p in batch]
                for k in reads:
                    places = adapter.places(still_looks.multi_looks(policy, k, task, names, view))
                    state, took = still_looks.multi_rollout(adapter, scenes, places, policies.multi_case(policy))
                    spent += took
                    count += len(scenes) * k
                    observe(k, state)
            else:
                names = [p["a"] for p in batch] + [p["b"] for p in batch]
                if policy in policies.REGION:
                    looks = np.stack([policies.region_looks(policy, READS[-1], spec["region"](root, name, policy), dataset, name, view) for name in names])
                else:      # a fixed sequence, Obj's on the detector's boxes included (still_looks.fixed_looks)
                    looks = np.stack([still_looks.fixed_looks(policy, READS[-1], task, dataset, name, view) for name in names])
                places = adapter.places(looks)
                state = adapter.start(len(names))
                for g in range(READS[-1]):
                    started = time.perf_counter()
                    state = adapter.look(state, scenes, places[:, g])
                    spent += time.perf_counter() - started
                    observe(g + 1, state)
                count += len(scenes) * READS[-1]
        curve, details = [], {}
        for n in reads:
            value, detail = scorer.value(n)
            curve.append([n, round(value, 3)])
            details[str(n)] = detail
        summary = {
            "task": task, "dataset": spec["dataset"], "scene": spec["scene"], "policy": policy, "budget": str(reads[-1]), "view": view, "state": None, "head": spec["head"],
            "metric": spec["metric"], "value": curve[-1][1], "curve": curve, "detail": details[str(reads[-1])], "detail_by_read": details,
            "n_items": len(pairs), "n_expected": expected, "ms_per_look": 1000 * spent / max(count, 1),
            "teacher_same_samples": teacher_value, "teacher_detail": teacher_detail or None, "teacher_px": TEACHER_PX,
            **({"look_guide": adapter.record.get("look_guide")} if policy in policies.GUIDED else {}),
            **({"still_boxes": still_looks.described(task), "box_policy": {"sigma": policies.BOX_SIGMA, "gaussian_share": policies.BOX_GAUSSIAN_SHARE}} if policy in policies.BOXED else {}),
            **({"multi_fixation": {"case": policies.multi_case(policy), "per_look": policies.MAX_FIXATIONS, "counts": list(reads),
                                   "reads": "once after the count of fixations"}, "still_boxes": still_looks.described(task)} if policy in policies.MULTI else {}),
        }
        folder = out / f"{policy}_v{view}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "result.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        summaries.append(summary)
        print(f"{task} {policy} view {view}: {summary['value']:.2f} after {reads[-1]} {'fixations' if policy in policies.MULTI else 'glimpses'} "
              f"({curve[0][0]}: {curve[0][1]:.2f}) on {len(pairs)} pairs, "
              f"{summary['ms_per_look']:.1f} ms per look, {time.perf_counter() - began:.0f} s", flush=True)
    return summaries
