"""Segmentation on ADE20K val (CanViT paper, arXiv 2603.22570, App. D.3). The score that counts comes from a probe trained on the model's
canvas (probe.py); the teacher's probe is scored beside it, on the same rollouts: the released one for a teacher that has one (DINOv3
ViT-B/16), otherwise one trained once on the teacher's features by the same recipe and kept in its folder of the heads store
(probe.teacher_probe; bench/teachers.py).

Two scenes, two tables: the paper's, each image and its label map squashed to 512 x 512 ("ade"), and the centre square
of each, cut at the short side and resized to 512 ("ade_square"; pixels outside the square are not scored). Each trains and selects its own
canvas probe; the training crops are square either way, so only the validation that selects the probe and the scoring differ. The looks
are the same in both.

A native-aspect model (record "scene_aspect": "native", Adapter.whole) gets each image of the whole-image table ("ade") at its own aspect
instead, short side scene_px, and is scored on the label map at its original size (the probe's map upsampled to it); its teacher sees the
same scene, so the teacher row of its result is on that scene too. Its canvas probe still trains on square crops, as every model's does,
and is selected on those native scenes (probe.train).

Scores cover all requested images. Viewer pages cover a fixed list, so a small run and a full run show the same images: the three
of the explanation pages, then the first of the task's list."""
from __future__ import annotations

import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .. import colors, policies, teachers
from . import probe as canvas_probe
from . import still_looks
from .adapter import Adapter, centre_box

READS = tuple(range(1, 22))      # the output after every glimpse, t=0..20 of the CanViT paper's protocol
CLASS_CURVE_READS = (1, 5, 21)
SCENE_512 = 512
LABEL_STEP = 4                  # label maps at 128 px, as on the explanation pages
PAGE_COUNT = 16
EXPLANATION_SAMPLES = ("ADE_val_00000921", "ADE_val_00001819", "ADE_val_00001825")


def files(root: Path, limit: int | None) -> list[tuple[Path, Path]]:
    images = sorted((root / "images" / "validation").glob("*.jpg"))
    pairs = [(p, root / "annotations" / "validation" / f"{p.stem}.png") for p in images]
    assert all(a.exists() for _, a in pairs), "ADE20K annotations are missing"
    return pairs[:limit] if limit else pairs


def page_samples(pairs: list[tuple[Path, Path]]) -> list[tuple[Path, Path]]:
    named = [p for p in pairs if p[0].stem in EXPLANATION_SAMPLES]
    rest = [p for p in pairs if p[0].stem not in EXPLANATION_SAMPLES]
    return (named + rest)[:PAGE_COUNT]


def jpeg_bytes(image: Image.Image, quality: int = 86) -> np.ndarray:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=quality)
    return np.frombuffer(buffer.getvalue(), dtype=np.uint8)


def class_counts(prediction: torch.Tensor, labels: torch.Tensor, ignore: int) -> list[list[int]]:
    """[class, overlap, union] for each class present in this image, in pixels."""
    keep = labels != ignore
    table = []
    for cls in torch.unique(torch.cat([prediction[keep], labels[keep]])).tolist():
        a, b = (prediction == cls) & keep, labels == cls
        table.append([int(cls), int((a & b).sum()), int((a | b).sum())])
    return table


def image_miou(counts: list[list[int]]) -> float:
    return 100 * float(np.mean([overlap / max(union, 1) for _, overlap, union in counts])) if counts else 0.0


def map_for_page(prediction: torch.Tensor) -> np.ndarray:
    """Class id + 1 at 128 px; 0 means no class."""
    return (prediction[::LABEL_STEP, ::LABEL_STEP] + 1).byte().cpu().numpy()


def top5_arrays(logits: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per cell of a [C, G, G] score map, the five best classes and their shares: (5, cells) uint8 each."""
    shares, ids = logits.softmax(0).topk(5, dim=0)
    return ids.flatten(1).byte().cpu().numpy(), (shares.flatten(1).cpu().numpy() * 255).round().astype(np.uint8)


def per_class(meter) -> list[float | None]:
    values = (meter.intersection / (meter.union + 1e-8)).cpu().tolist()
    return [round(v, 4) if u > 0 else None for v, u in zip(values, meter.union.cpu().tolist(), strict=True)]


NATIVE = "whole, aspect kept"      # a native-aspect model's whole-image scene (bench/viewer_data.py NATIVE)


def native_labels(label: Image.Image) -> torch.Tensor:
    """A label map at its original size, decoded as the evaluation transform decodes it (0 unlabelled -> ignore, k -> class k - 1)."""
    from canvit_pytorch.benchmarks.ade20k.dataset import decode_annotation

    return decode_annotation(torch.from_numpy(np.array(label, dtype=np.int64)))


def cut(image: Image.Image, label: Image.Image, square: bool) -> tuple[Image.Image, Image.Image]:
    """The scene and its labels before the 512 px resize: whole (squashed by the resize), or both cut to the image's centre square."""
    if not square:
        return image, label
    assert image.size == label.size, (image.size, label.size)
    box = centre_box(*image.size)
    return image.crop(box), label.crop(box)


@torch.no_grad()
def run(adapter: Adapter, root: Path, out: Path, rows: list[tuple[str, int]], limit: int | None, teacher, device: str, batch: int = 64, probe_steps: int = canvas_probe.STEPS, square: bool = False,
        delivered=None, kept: Path | None = None, store: Path | None = None, teacher_steps: int = canvas_probe.STEPS) -> list[dict]:
    """rows: (policy, view). One rollout of 21 glimpses per row, read after every glimpse through the canvas probe; a MULTI policy's row is
    a rollout per count of fixations in still_looks.COUNTS, read after the count, and EG-C2F's chooses its looks from the canvas
    (bench/job/still_looks.py; neither has viewer pages). probe_steps 0: the teacher probe only.
    square: the centre square of each image instead of the whole image squashed (the task ade_square). delivered: outputs a submitter
    extracted (SUBMISSION.md section 1), read at the stored glimpse counts through the teacher's head only, without viewer pages."""
    if delivered is not None:
        probe_steps = 0
    boxed = sorted({policy for policy, _ in rows if policy in policies.BOXED})
    if boxed and not square:
        raise SystemExit(f"{', '.join(boxed)}: the detector's boxes are made on the centre-square scenes only (ade_square)")
    from canvit_pytorch.benchmarks import ade20k
    from canvit_pytorch.evaluate.tasks.ade20k_segmentation import predicted_labels
    from canvit_pytorch.hub import repos
    from canvit_pytorch.probes import SegmentationProbe

    spec = teachers.of(adapter.record)
    everything = files(root, None)
    pairs = everything[:limit] if limit else everything
    pages = page_samples(everything)
    transform = ade20k.evaluation_transform(SCENE_512)
    summaries = []
    out.mkdir(parents=True, exist_ok=True)
    if spec.ade_probe:      # the released probe on the teacher's features (DINOv3 ViT-B/16's)
        released = SegmentationProbe.from_pretrained(repos.released_dinov3_ade20k_probe("dv3b", input_size_px=SCENE_512)).to(device).eval()
    elif teacher is not None:      # trained once on the teacher's features and kept (a small run's is never kept)
        released = canvas_probe.teacher_probe(teacher, spec, pairs, store, out, device, teacher_steps, square=square,
                                              keep=not limit and teacher_steps == canvas_probe.STEPS)
    else:
        released = None
    (out / "classes.json").write_text(json.dumps(list(ade20k.CLASS_NAMES)))

    task, scene_name = ("ade_square", "centre square") if square else ("ade", "512 squash")
    native = getattr(adapter, "native", False) and not square      # the whole image at its own aspect (module docstring)
    if native:
        scene_name = NATIVE
        if not spec.ade_probe:
            raise SystemExit(f"teacher {spec.id}: native scenes need a teacher with a released ADE20K probe; a probe trained on its own "
                             "features at 512 px is not built for them")
        from torchvision import transforms as T

    def native_view(image: Image.Image) -> torch.Tensor:
        """The teacher's input for a native scene: the image at the model's scene size, normalised as the evaluation transform does."""
        width, height = adapter.native_size(*image.size)
        return T.Compose([T.Resize((height, width)), *transform.image_transform.transforms[1:]])(image)

    def load(pair):
        with Image.open(pair[0]) as image, Image.open(pair[1]) as label:
            if native:          # the scene, the teacher's input at the same size, the labels at the original size
                image = image.convert("RGB")
                return adapter.whole(image), native_view(image), native_labels(label)
            image, label = cut(image.convert("RGB"), label, square)
            normalized, labels = transform(image, label)
            return adapter.squash(image), normalized, labels     # a cut square is only resized

    def teacher_grid(normalized: torch.Tensor) -> torch.Tensor:
        height, width = normalized.shape[-2:]
        return teacher(normalized.float().to(device)).patches.reshape(len(normalized), height // 16, width // 16, -1).float()

    def predict(logits: torch.Tensor, labels) -> list[torch.Tensor] | torch.Tensor:
        """Labels from logits: at 512 px, or for a native scene each at its label map's own size (bilinear, then argmax)."""
        if not native:
            return predicted_labels(logits, size_px=SCENE_512)
        return [F.interpolate(logits[i:i + 1], size=tuple(target.shape[-2:]), mode="bilinear", align_corners=False).argmax(1)[0] for i, target in enumerate(labels)]

    def update(meter, logits: torch.Tensor, labels) -> None:
        if not native:
            meter.update(predict(logits, labels), labels)
            return
        for found, target in zip(predict(logits, labels), labels, strict=True):
            meter.update(found[None], target[None])

    stats = None
    if teacher is not None and delivered is None and not native:      # the output's MSE against the teacher: statistics from the task's
        # full image list (a native model's scenes differ in size, so per-position statistics have no one grid: no MSE for it)
        from .mse import load_or_fit

        stats = load_or_fit(store, task, len(everything), lambda chosen: teacher_grid(torch.stack([load(everything[i])[1] for i in chosen])))

    teacher_pages = {}
    if teacher is not None:
        for pair in pages:
            stem = pair[0].stem
            _, normalized, labels = load(pair)
            labels = labels.to(device)
            grid = teacher_grid(normalized[None])
            basis = colors.fit_basis(grid[0].reshape(-1, grid.shape[-1]).cpu().numpy())
            logits = released(grid)
            prediction = predict(logits, [labels])[0]
            ids, shares = top5_arrays(logits[0])
            counts = class_counts(prediction, labels, ade20k.IGNORE_LABEL)
            truth = torch.where(labels == ade20k.IGNORE_LABEL, torch.zeros_like(labels), labels + 1)[::LABEL_STEP, ::LABEL_STEP].byte().cpu().numpy()
            with Image.open(pair[0]) as image:
                photo = image.convert("RGB")
                original = photo.copy()
                original.thumbnail((640, 640))
                scene = jpeg_bytes((photo.crop(centre_box(*photo.size)) if square else photo).resize(adapter.native_size(*photo.size) if native else (SCENE_512, SCENE_512), Image.BILINEAR))
                original_bytes = jpeg_bytes(original)
            teacher_pages[stem] = (grid[0].cpu().numpy(), basis)
            (out / "shared").mkdir(exist_ok=True)
            np.savez_compressed(out / "shared" / f"{stem}.npz", scene_jpeg=scene, original_jpeg=original_bytes, truth=truth, feature_rgb=colors.to_rgb(basis, grid[0].cpu().numpy()),
                                segmentation=map_for_page(prediction), top5_ids=ids, top5_shares=shares, counts=json.dumps(counts), miou=image_miou(counts),
                                basis_mean=basis.mean, basis_components=basis.components, basis_low=basis.low, basis_high=basis.high)

    # Every score comes from a head trained on the model's own output (protocol); the teacher's head serves only extracted outputs
    # (section 1) and runs without a canvas probe.
    heads = {"teacher head": ("", lambda state: released(adapter.read(state).to(device)))} if released is not None else {}
    own_release = (adapter.record.get("released_probes") or {}).get(task)
    if own_release and delivered is None:      # a baseline's own released canvas probe (record.REFERENCES): read as its authors read it
        from canvit_pytorch.probes import SegmentationProbe

        adapter.keep_canvas = True
        probe = SegmentationProbe.from_pretrained(own_release).to(device).eval().requires_grad_(False)
        name = adapter.record["released_heads"][task]
        heads = {name: ("_released", lambda state: probe(adapter.canvas(state).to(device)))}
        (out / "released_probe.json").write_text(json.dumps({"repo": own_release, "head": name}, indent=1))
    elif probe_steps:
        trained = canvas_probe.reuse(adapter, kept, out, device, probe_steps) if kept is not None else None      # bench run --reuse-heads
        if trained is None:
            trained = canvas_probe.train(adapter, pairs, out, device, probe_steps, square=square)
        heads = {"canvas probe": ("_canvas", lambda state: trained(adapter.canvas(state).to(device)))}

    from concurrent.futures import ThreadPoolExecutor

    readers, prefetch = ThreadPoolExecutor(max_workers=16), ThreadPoolExecutor(max_workers=1)
    teacher_meter = ade20k.MeanIoU(device=device) if teacher is not None else None
    from ..extraction import STILL_READS as delivered_reads
    for number, (policy, view) in enumerate(rows):
        fixed = policy not in policies.MULTI and policy not in policies.GUIDED      # a fixed sequence (pages in the viewer)
        reads = still_looks.COUNTS if policy in policies.MULTI else READS             # fixations for a MULTI row, glimpses otherwise
        meters = {head: {n: ade20k.MeanIoU(device=device) for n in reads} for head in heads}
        cosine_sums = {n: 0.0 for n in reads}       # the output's cosine with DINOv3-B's features of the same scene, summed over images
        mse_sums = {n: 0.0 for n in reads}          # its standardised MSE against them (bench/job/mse.py), summed over images
        spent, count = 0.0, 0
        # The next batch's images are read while this one runs: read one by one in this process, they left the GPU idle half the time.
        if native:      # a batch of scenes is one tensor: images of one native size together
            from .probe import size_batches

            sizes = []
            for image_path, _ in pairs:
                with Image.open(image_path) as image:
                    sizes.append(adapter.native_size(*image.size)[::-1])
            parts = [[pairs[i] for i in members] for members in size_batches(sizes, batch)]
        else:
            parts = [pairs[start:start + batch] for start in range(0, len(pairs), batch)]
        upcoming = prefetch.submit(lambda part: list(readers.map(load, part)), parts[0]) if parts else None
        for number_in_row, part in enumerate(parts):
            loaded = upcoming.result()
            if number_in_row + 1 < len(parts):
                upcoming = prefetch.submit(lambda part: list(readers.map(load, part)), parts[number_in_row + 1])
            scenes = torch.stack([x[0] for x in loaded])
            targets = [x[2].to(device) for x in loaded] if native else torch.stack([x[2] for x in loaded]).to(device)
            if delivered is not None:
                for n in delivered_reads:
                    maps = torch.from_numpy(delivered.still((policy, view), [p[0].stem for p in part], n)).to(device)
                    meters["teacher head"][n].update(predicted_labels(released(maps), size_px=SCENE_512), targets)
            if delivered is None and not fixed:      # bench/job/still_looks.py
                target = teacher_grid(torch.stack([x[1] for x in loaded])) if teacher is not None else None
                target_unit = F.normalize(target, dim=-1) if target is not None else None

                def observe(n, state):
                    for head, (_, read) in heads.items():
                        update(meters[head][n], read(state), targets)
                    if target_unit is not None:
                        output = adapter.read(state).to(device).float()
                        cosine_sums[n] += float((F.normalize(output, dim=-1) * target_unit).sum(-1).mean((1, 2)).sum())
                        if stats is not None:
                            mse_sums[n] += float(stats.per_sample(output, target).sum())

                size = (scenes.shape[-1], scenes.shape[-2]) if native else None
                if policy in policies.MULTI:
                    for k in reads:
                        places = adapter.places(still_looks.multi_looks(policy, k, "ade", [p[0].stem for p in part], view), size)
                        state, took = still_looks.multi_rollout(adapter, scenes, places, policies.multi_case(policy))
                        spent += took
                        count += len(part) * k
                        observe(k, state)
                else:
                    spent += still_looks.guided_rollout(adapter, scenes, READS[-1], lambda g, state: observe(g + 1, state), size=size)
                    count += len(part) * READS[-1]
                if teacher_meter is not None and number == 0:
                    update(teacher_meter, released(teacher_grid(torch.stack([x[1] for x in loaded]))), targets)
                continue
            looks = np.stack([still_looks.fixed_looks(policy, READS[-1], "ade", "ade", p[0].stem, view) for p in part])
            places = adapter.places(looks, (scenes.shape[-1], scenes.shape[-2]) if native else None)
            state = adapter.start(len(part)) if delivered is None else None
            target = teacher_grid(torch.stack([x[1] for x in loaded])) if teacher is not None and delivered is None else None
            target_unit = F.normalize(target, dim=-1) if target is not None else None
            for g in range(READS[-1] if delivered is None else 0):
                began = time.perf_counter()
                state = adapter.look(state, scenes, places[:, g])
                spent += time.perf_counter() - began
                count += len(part)
                for head, (_, read) in heads.items():
                    update(meters[head][g + 1], read(state), targets)
                if target_unit is not None:
                    output = adapter.read(state).to(device).float()
                    cosine_sums[g + 1] += float((F.normalize(output, dim=-1) * target_unit).sum(-1).mean((1, 2)).sum())
                    if stats is not None:
                        mse_sums[g + 1] += float(stats.per_sample(output, target).sum())
            if teacher_meter is not None and number == 0:
                update(teacher_meter, released(teacher_grid(torch.stack([x[1] for x in loaded]))), targets)

        page_scores: dict[str, dict] = {head: {} for head in heads}
        if teacher is not None and delivered is None and fixed:
            for head, (suffix, _) in heads.items():
                (out / f"{policy}_v{view}{suffix}" / "page").mkdir(parents=True, exist_ok=True)
            for pair in pages:
                stem = pair[0].stem
                scene, _, labels = load(pair)
                labels = labels.to(device)
                target, basis = teacher_pages[stem]
                target_unit = target / np.maximum(np.linalg.norm(target, axis=-1, keepdims=True), 1e-9)
                looks = still_looks.fixed_looks(policy, READS[-1], "ade", "ade", stem, view)
                places = adapter.places(looks, (scene.shape[-1], scene.shape[-2]) if native else None)
                state = adapter.start(1)
                shared = {"feature_rgb": [], "cosine_map": [], "cosine": []}
                per_head = {head: {"segmentation": [], "top5_ids": [], "top5_shares": [], "counts": [], "miou": []} for head in heads}
                for g in range(READS[-1]):
                    state = adapter.look(state, scene[None], places[g][None])
                    features = adapter.read(state)[0].cpu().numpy()
                    similarity = (features / np.maximum(np.linalg.norm(features, axis=-1, keepdims=True), 1e-9) * target_unit).sum(-1)
                    shared["feature_rgb"].append(colors.to_rgb(basis, features))
                    shared["cosine_map"].append(similarity.astype(np.float16))
                    shared["cosine"].append(float(similarity.mean()))
                    for head, (_, read) in heads.items():
                        logits = read(state)
                        prediction = predict(logits, [labels])[0]
                        ids, shares = top5_arrays(logits[0])
                        counts = class_counts(prediction, labels, ade20k.IGNORE_LABEL)
                        page = per_head[head]
                        page["segmentation"].append(map_for_page(prediction))
                        page["top5_ids"].append(ids)
                        page["top5_shares"].append(shares)
                        page["counts"].append(counts)
                        page["miou"].append(image_miou(counts))
                for head, (suffix, _) in heads.items():
                    page = per_head[head]
                    page_scores[head][stem] = page["miou"][-1]
                    np.savez_compressed(out / f"{policy}_v{view}{suffix}" / "page" / f"{stem}.npz", looks=looks, scene_px=adapter.scene_px, reads=np.array(READS), counts=json.dumps(page.pop("counts")),
                                        **{name: np.stack(values) for name, values in {**shared, **page}.items()})

        for head, (suffix, _) in heads.items():
            curve = [[n, round(100 * meters[head][n].compute(), 3)] for n in (delivered_reads if delivered is not None else reads)]
            classes = {str(n): per_class(meters[head][n]) for n in CLASS_CURVE_READS if n in meters[head]}
            if teacher_meter is not None:
                classes["teacher"] = per_class(teacher_meter)
            summary = {
                "task": task, "dataset": "ADE20K val", "scene": scene_name, "policy": policy, "budget": str(reads[-1]), "view": view, "state": None, "head": head, "value": curve[-1][1], "curve": curve,
                "n_items": len(pairs), "n_expected": ade20k.NUM_VALIDATION_IMAGES, "ms_per_look": 1000 * spent / max(count, 1), "per_class": classes, "page_scores": page_scores[head],
                "teacher_same_samples": round(100 * teacher_meter.compute(), 3) if teacher_meter is not None else None,
                **({"cosine_curve": [[n, round(cosine_sums[n] / len(pairs), 5)] for n in reads], "cosine": round(cosine_sums[reads[-1]] / len(pairs), 5)}
                   if teacher is not None and delivered is None else {}),
                **({"mse_curve": [[n, round(mse_sums[n] / len(pairs), 5)] for n in reads], "mse": round(mse_sums[reads[-1]] / len(pairs), 5), "mse_stats": stats.record()}
                   if stats is not None else {}),
                **({"multi_fixation": {"case": policies.multi_case(policy), "per_look": policies.MAX_FIXATIONS, "counts": list(reads),
                                       "reads": "once after the count of fixations"}, "still_boxes": still_looks.described("ade")}
                   if policy in policies.MULTI else {}),
                **({"look_guide": adapter.record.get("look_guide")} if policy in policies.GUIDED else {}),
                **({"still_boxes": still_looks.described("ade"), "box_policy": {"sigma": policies.BOX_SIGMA, "gaussian_share": policies.BOX_GAUSSIAN_SHARE}} if policy in policies.BOXED else {}),
                **({"native_scene": f"the whole image at its own aspect, short side {adapter.scene_px} px, a cell per {adapter.cell} px; scored on "
                                    "the label map at its original size; the teacher on the same scene"} if native else {}),
                **({"route": "extracted"} if delivered is not None else {}),
            }
            folder = out / f"{policy}_v{view}{suffix}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "result.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
            summaries.append(summary)
            print(f"{task} {policy} view {view} {head}: mIoU {curve[-1][1]:.2f} after {reads[-1]} {'fixations' if policy in policies.MULTI else 'glimpses'} on {len(pairs)} images, "
                  f"{summary['ms_per_look']:.1f} ms per {'fixation' if policy in policies.MULTI else 'look'}", flush=True)
    return summaries
