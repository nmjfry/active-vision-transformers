"""Classification on ImageNet-1k val (CanViT paper, arXiv 2603.22570, App. D.4): short side to 512 px, centre crop, the model's CLS through
the teacher's classifier. run() drives the released CanViT-B through its own classifier wrapper; run_model() drives a handed-over model
through the adapter (SUBMISSION.md section 2: out["cls"], raw DINOv3 space) and reads its CLS through the same teacher classifier. The
scene of a handed-over model is the centre square at the model's scene_px and filter, as on every centre-square task.

Looks come from the same fixed sequences as every other task. Viewer pages cover images drawn at random, without regard to the result."""
from __future__ import annotations

import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .. import colors, policies

READS = tuple(range(1, 22))
SCENE_PX = 512
PAGE_COUNT = 24
GRID = 32
# Close-ups of private people's faces, left out of the pictures. They are still scored.
NOT_SHOWN = ("Band Aid", "mask", "sunglasses", "sunglass", "lipstick")


def jpeg_bytes(image: Image.Image, quality: int = 86) -> np.ndarray:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=quality)
    return np.frombuffer(buffer.getvalue(), dtype=np.uint8)


def shown_order(total: int) -> np.ndarray:
    return np.random.default_rng(0).permutation(total)


class Indexed(torch.utils.data.Dataset):
    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        image, label = self.dataset[int(self.indices[position])]
        return image, label, int(self.indices[position])


@torch.no_grad()
def run(root: Path, out: Path, rows: list[tuple[str, int]], limit: int | None, device: str, batch: int = 128, whole: bool = False, store: Path | None = None) -> list[dict]:
    """rows: (policy, view). limit: images drawn at random, all of them when None. whole: the whole image squashed to the scene (task
    imagenet_whole) instead of CanViT's centre crop. store: the teacher's folder of shared heads, where the MSE statistics are kept
    (bench/job/mse.py)."""
    from canvit_core.preprocess import IMAGENET_MEAN, IMAGENET_STD
    from canvit_pytorch.benchmarks import imagenet
    from canvit_pytorch.hub import repos
    from canvit_pytorch.model import CanViTForImageClassification, CanViTForPretraining
    from canvit_pytorch.teacher import TEACHER_REPO, load_teacher
    from canvit_pytorch.viewpoint import Viewpoint, sample_at_viewpoint
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    net = CanViTForPretraining.from_pretrained(repos.FLAGSHIP).to(device).eval().requires_grad_(False)
    classifier = CanViTForImageClassification.from_pretrained_with_probe(pretrained_repo=repos.FLAGSHIP, probe_repo=repos.DINOV3_VITB16_IN1K_PROBE).to(device).eval()
    teacher = load_teacher(TEACHER_REPO, torch.device(device))
    teacher_probe = load_file(hf_hub_download(repos.DINOV3_VITB16_IN1K_PROBE, "model.safetensors"))
    weight, bias = teacher_probe["weight"].to(device), teacher_probe["bias"].to(device)
    autocast = lambda: torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=device.startswith("cuda"))  # noqa: E731
    dataset = imagenet.validation_set(Path(root), size_px=SCENE_PX)
    if whole:
        dataset.transform = squashed(SCENE_PX)
    classes = list(imagenet.CLASS_NAMES)
    out.mkdir(parents=True, exist_ok=True)
    (out / "classes.json").write_text(json.dumps(classes))
    order = shown_order(len(dataset))
    scored = order[:limit] if limit else order
    name_of = lambda i: Path(dataset.samples[int(i)][0]).stem  # noqa: E731
    pages = [int(i) for i in order if classes[dataset.samples[int(i)][1]] not in NOT_SHOWN][:PAGE_COUNT]
    mean, std = torch.tensor(IMAGENET_MEAN).view(3, 1, 1), torch.tensor(IMAGENET_STD).view(3, 1, 1)
    from .mse import load_or_fit      # the output's MSE against the teacher: statistics from the whole validation set

    stats = load_or_fit(store, "imagenet_whole" if whole else "imagenet", len(dataset),
                        lambda chosen: teacher(torch.stack([dataset[i][0] for i in chosen]).float().to(device)).patches.float().reshape(len(chosen), GRID, GRID, -1))

    def viewpoint_of(looks: torch.Tensor) -> Viewpoint:
        return Viewpoint(centers=looks[:, :2].float(), scales=looks[:, 2].float())

    def look(state, images, looks):
        viewpoint = viewpoint_of(looks)
        crop = sample_at_viewpoint(spatial=images, viewpoint=viewpoint, glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX)
        with autocast():
            return net.canvit(glimpse=crop, state=state, viewpoint=viewpoint).state

    teacher_pages = {}
    (out / "shared").mkdir(exist_ok=True)
    for index in pages:
        image, label = dataset[index]
        name = name_of(index)
        target = teacher(image[None].float().to(device))
        cells = target.patches[0].float().cpu().numpy().reshape(GRID, GRID, -1)
        basis = colors.fit_basis(cells.reshape(GRID * GRID, -1))
        shares = (target.cls.float() @ weight.T + bias)[0].softmax(0)
        best = shares.topk(5)
        standard_cls = net.teacher_cls_standardizer(target.cls.float()[:, None])[0, 0]
        with Image.open(dataset.samples[index][0]) as photo:
            original = photo.convert("RGB")
            original.thumbnail((640, 640))
            original_bytes = jpeg_bytes(original)
        scene = ((image * std + mean).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
        teacher_pages[index] = (cells, basis, standard_cls)
        np.savez_compressed(out / "shared" / f"{name}.npz", original_jpeg=original_bytes, scene_jpeg=jpeg_bytes(Image.fromarray(scene)), label=label, feature_rgb=colors.to_rgb(basis, cells),
                            top5_ids=best.indices.cpu().numpy(), top5_shares=best.values.cpu().numpy(), right_share=float(shares[label]),
                            basis_mean=basis.mean, basis_components=basis.components, basis_low=basis.low, basis_high=basis.high)

    from .episodes import loader_options

    loader = torch.utils.data.DataLoader(Indexed(dataset, scored), batch_size=batch, pin_memory=device.startswith("cuda"), **loader_options())      # 8 workers left the GPU at 83%
    teacher_right, teacher_seen, summaries = 0, 0, []
    for number, (policy, view) in enumerate(rows):
        right = {n: 0 for n in READS}
        cosine_sums = {n: 0.0 for n in READS}       # the output's cosine with DINOv3-B's features of the same image, summed over images
        mse_sums = {n: 0.0 for n in READS}          # its standardised MSE against them (bench/job/mse.py), summed over images
        seen, spent, count = 0, 0.0, 0
        for images, labels, indices in loader:
            images, labels = images.to(device), labels.to(device)
            looks = torch.tensor(np.stack([policies.sequence(policy, READS[-1], "imagenet", name_of(i), view) for i in indices.tolist()]), device=device)
            state = net.canvit.init_state(batch_size=len(images), canvas_grid_size=repos.RELEASED_CANVAS_GRID_SIZE)
            target = teacher(images.float())
            target_grid = target.patches.float().reshape(len(images), GRID, GRID, -1)
            target_unit = torch.nn.functional.normalize(target_grid, dim=-1)
            for g in range(READS[-1]):
                began = time.perf_counter()
                state = look(state, images, looks[:, g])
                spent += time.perf_counter() - began
                count += len(images)
                right[g + 1] += int((classifier.classify(state.recurrent_cls).argmax(1) == labels).sum())
                with autocast():
                    standardized = net.predict_teacher_patches(state.canvas)
                raw = net.teacher_patch_standardizer.destandardize(standardized.float()).float().reshape(len(images), GRID, GRID, -1)
                cosine_sums[g + 1] += float((torch.nn.functional.normalize(raw, dim=-1) * target_unit).sum(-1).mean((1, 2)).sum())
                mse_sums[g + 1] += float(stats.per_sample(raw, target_grid).sum())
            seen += len(images)
            if number == 0:
                teacher_right += int(((target.cls.float() @ weight.T + bias).argmax(1) == labels).sum())
                teacher_seen += len(images)

        folder = out / f"{policy}_v{view}"
        (folder / "page").mkdir(parents=True, exist_ok=True)
        page_scores = {}
        for index in pages:
            image, label = dataset[index]
            name = name_of(index)
            cells, basis, standard_cls = teacher_pages[index]
            target_unit = cells / np.maximum(np.linalg.norm(cells, axis=-1, keepdims=True), 1e-9)
            looks = policies.sequence(policy, READS[-1], "imagenet", name, view)
            tensor_looks = torch.tensor(looks, device=device)
            images = image[None].to(device)
            state = net.canvit.init_state(batch_size=1, canvas_grid_size=repos.RELEASED_CANVAS_GRID_SIZE)
            page = {"feature_rgb": [], "cosine_map": [], "cosine": [], "cls_cosine": [], "top5_ids": [], "top5_shares": [], "right_share": []}
            for g in range(READS[-1]):
                state = look(state, images, tensor_looks[g:g + 1])
                with autocast():
                    standardized = net.predict_teacher_patches(state.canvas)
                    predicted_cls = net.predict_teacher_cls(state.recurrent_cls)
                raw = net.teacher_patch_standardizer.destandardize(standardized.float())[0].float().cpu().numpy().reshape(GRID, GRID, -1)
                similarity = (raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-9) * target_unit).sum(-1)
                shares = classifier.classify(state.recurrent_cls)[0].softmax(0)
                best = shares.topk(5)
                page["feature_rgb"].append(colors.to_rgb(basis, raw))
                page["cosine_map"].append(similarity.astype(np.float16))
                page["cosine"].append(float(similarity.mean()))
                page["cls_cosine"].append(float(F.cosine_similarity(predicted_cls.float().flatten(), standard_cls.flatten(), dim=0)))
                page["top5_ids"].append(best.indices.cpu().numpy())
                page["top5_shares"].append(best.values.cpu().numpy())
                page["right_share"].append(float(shares[label]))
            page_scores[name] = 100 * page["right_share"][-1]
            np.savez_compressed(folder / "page" / f"{name}.npz", looks=looks, reads=np.array(READS), label=label, **{key: np.stack(values) for key, values in page.items()})

        curve = [[n, round(100 * right[n] / max(seen, 1), 3)] for n in READS]
        summary = {
            "task": "imagenet_whole" if whole else "imagenet", "dataset": "ImageNet-1k val", "scene": "512 squash" if whole else "centre square", "policy": policy, "budget": str(READS[-1]), "view": view, "state": None,
            "head": "released readout with the teacher's classifier", "value": curve[-1][1], "curve": curve,
            "cosine_curve": [[n, round(cosine_sums[n] / max(seen, 1), 5)] for n in READS], "cosine": round(cosine_sums[READS[-1]] / max(seen, 1), 5),
            "mse_curve": [[n, round(mse_sums[n] / max(seen, 1), 5)] for n in READS], "mse": round(mse_sums[READS[-1]] / max(seen, 1), 5), "mse_stats": stats.record(),
            "n_items": seen, "n_expected": imagenet.NUM_VALIDATION_IMAGES, "ms_per_look": 1000 * spent / max(count, 1), "page_scores": page_scores,
            "teacher_same_samples": round(100 * teacher_right / max(teacher_seen, 1), 3),
        }
        (folder / "result.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        summaries.append(summary)
        print(f"imagenet {policy} view {view}: top-1 first {curve[0][1]:.2f}, last {curve[-1][1]:.2f} on {seen} images, teacher {summary['teacher_same_samples']:.2f}, {summary['ms_per_look']:.1f} ms per look", flush=True)
    return summaries


def squashed(size_px: int):
    """CanViT's evaluation preprocessing with the whole image resized to size_px x size_px (the aspect changes) instead of a centre crop."""
    from canvit_core.preprocess import IMAGENET_MEAN, IMAGENET_STD
    from torchvision import transforms

    return transforms.Compose([transforms.Resize((size_px, size_px)), transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])


class Scenes(torch.utils.data.Dataset):
    """A handed-over model's scenes: each image's centre square at the model's side and filter (as Adapter.centre_square), or with
    whole the whole image squashed, and with teacher=True also the teacher's input from the ImageNet loader."""
    def __init__(self, dataset, indices, scene_px: int, scene_filter, teacher: bool, whole: bool = False):
        self.dataset, self.indices, self.scene_px, self.filter, self.teacher, self.whole = dataset, indices, scene_px, scene_filter, teacher, whole

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        from .adapter import centre_box

        index = int(self.indices[position])
        path, label = self.dataset.samples[index]
        with Image.open(path) as photo:
            photo = photo.convert("RGB")
            scene = (photo if self.whole else photo.crop(centre_box(*photo.size))).resize((self.scene_px, self.scene_px), self.filter)
        scene = torch.from_numpy(np.asarray(scene).copy()).permute(2, 0, 1).contiguous()
        normalized = self.dataset[index][0] if self.teacher else torch.zeros(0)
        return scene, normalized, label, index


@torch.no_grad()
def run_model(adapter, root: Path, out: Path, rows: list[tuple[str, int]], limit: int | None, teacher, device: str, batch: int = 64, whole: bool = False,
              store: Path | None = None) -> list[dict]:
    """A handed-over model's CLS after every glimpse through the teacher's classifier (DINOv3 ViT-B/16's ImageNet-1k linear probe on
    the raw CLS). rows: (policy, view). limit: images drawn at random, all of them when None. teacher: DINOv3 ViT-B/16, for the
    teacher's top-1 on the same images, the output's cosine and MSE against it and the viewer pages; None skips them. store: the
    teacher's folder of shared heads, where the MSE statistics are kept (bench/job/mse.py)."""
    from canvit_pytorch.benchmarks import imagenet
    from canvit_pytorch.hub import repos
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    teacher_probe = load_file(hf_hub_download(repos.DINOV3_VITB16_IN1K_PROBE, "model.safetensors"))
    weight, bias = teacher_probe["weight"].to(device).float(), teacher_probe["bias"].to(device).float()
    logits_of = lambda cls: cls.float() @ weight.T + bias  # noqa: E731
    dataset = imagenet.validation_set(Path(root), size_px=SCENE_PX)
    if whole:
        dataset.transform = squashed(SCENE_PX)
    classes = list(imagenet.CLASS_NAMES)
    out.mkdir(parents=True, exist_ok=True)
    (out / "classes.json").write_text(json.dumps(classes))
    order = shown_order(len(dataset))
    scored = order[:limit] if limit else order
    name_of = lambda i: Path(dataset.samples[int(i)][0]).stem  # noqa: E731
    pages = [int(i) for i in order if classes[dataset.samples[int(i)][1]] not in NOT_SHOWN][:PAGE_COUNT] if teacher is not None else []
    from canvit_core.preprocess import IMAGENET_MEAN, IMAGENET_STD
    mean, std = torch.tensor(IMAGENET_MEAN).view(3, 1, 1), torch.tensor(IMAGENET_STD).view(3, 1, 1)
    stats = None
    if teacher is not None:      # the output's MSE against the teacher: statistics from the whole validation set (bench/job/mse.py)
        from .mse import load_or_fit

        stats = load_or_fit(store, "imagenet_whole" if whole else "imagenet", len(dataset),
                            lambda chosen: teacher(torch.stack([dataset[i][0] for i in chosen]).float().to(device)).patches.float().reshape(len(chosen), GRID, GRID, -1))

    teacher_pages = {}
    (out / "shared").mkdir(exist_ok=True)
    for index in pages:
        image, label = dataset[index]
        name = name_of(index)
        target = teacher(image[None].float().to(device))
        cells = target.patches[0].float().cpu().numpy().reshape(GRID, GRID, -1)
        basis = colors.fit_basis(cells.reshape(GRID * GRID, -1))
        shares = logits_of(target.cls)[0].softmax(0)
        best = shares.topk(5)
        with Image.open(dataset.samples[index][0]) as photo:
            original = photo.convert("RGB")
            original.thumbnail((640, 640))
            original_bytes = jpeg_bytes(original)
        scene = ((image * std + mean).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
        teacher_pages[index] = (cells, basis, target.cls.float()[0])
        np.savez_compressed(out / "shared" / f"{name}.npz", original_jpeg=original_bytes, scene_jpeg=jpeg_bytes(Image.fromarray(scene)), label=label, feature_rgb=colors.to_rgb(basis, cells),
                            top5_ids=best.indices.cpu().numpy(), top5_shares=best.values.cpu().numpy(), right_share=float(shares[label]),
                            basis_mean=basis.mean, basis_components=basis.components, basis_low=basis.low, basis_high=basis.high)

    teacher_right, teacher_seen, summaries = 0, 0, []
    for number, (policy, view) in enumerate(rows):
        with_teacher = teacher is not None      # every row: the output's cosine needs the teacher's features
        loader = torch.utils.data.DataLoader(Scenes(dataset, scored, adapter.scene_px, adapter.filter, with_teacher, whole), batch_size=batch, num_workers=16,
                                             pin_memory=device.startswith("cuda"))
        right = {n: 0 for n in READS}
        cosine_sums = {n: 0.0 for n in READS}       # the output's cosine with DINOv3-B's features of the same image, summed over images
        mse_sums = {n: 0.0 for n in READS}          # its standardised MSE against them (bench/job/mse.py), summed over images
        seen, spent, count = 0, 0.0, 0
        for scenes, normalized, labels, indices in loader:
            labels = labels.to(device)
            looks = np.stack([policies.sequence(policy, READS[-1], "imagenet", name_of(i), view) for i in indices.tolist()])
            places = adapter.places(looks)
            state = adapter.start(len(scenes))
            target = teacher(normalized.float().to(device)) if with_teacher else None
            target_grid = target.patches.float().reshape(len(scenes), GRID, GRID, -1) if target is not None else None
            target_unit = torch.nn.functional.normalize(target_grid, dim=-1) if target is not None else None
            for g in range(READS[-1]):
                began = time.perf_counter()
                state = adapter.look(state, scenes, places[:, g])
                spent += time.perf_counter() - began
                count += len(scenes)
                right[g + 1] += int((logits_of(adapter.read_cls(state)).argmax(1) == labels).sum())
                if target_unit is not None and adapter.features is not None:
                    output = adapter.read(state).to(device).float()
                    cosine_sums[g + 1] += float((torch.nn.functional.normalize(output, dim=-1) * target_unit).sum(-1).mean((1, 2)).sum())
                    mse_sums[g + 1] += float(stats.per_sample(output, target_grid).sum())
            seen += len(scenes)
            if with_teacher and number == 0:
                teacher_right += int((logits_of(target.cls).argmax(1) == labels).sum())
                teacher_seen += len(scenes)

        if adapter.features is None:
            pages = []      # a model with a CLS and no feature maps: scored, without viewer pages (they draw the maps)
        folder = out / f"{policy}_v{view}"
        (folder / "page").mkdir(parents=True, exist_ok=True)
        page_scores = {}
        for index in pages:
            name = name_of(index)
            scene, _, label, _ = Scenes(dataset, [index], adapter.scene_px, adapter.filter, False, whole)[0]
            cells, basis, teacher_cls = teacher_pages[index]
            target_unit = cells / np.maximum(np.linalg.norm(cells, axis=-1, keepdims=True), 1e-9)
            looks = policies.sequence(policy, READS[-1], "imagenet", name, view)
            places = adapter.places(looks)
            state = adapter.start(1)
            page = {"feature_rgb": [], "cosine_map": [], "cosine": [], "cls_cosine": [], "top5_ids": [], "top5_shares": [], "right_share": []}
            for g in range(READS[-1]):
                state = adapter.look(state, scene[None], places[g][None])
                raw = adapter.read(state)[0].cpu().numpy()
                cls = adapter.read_cls(state)[0].float()
                similarity = (raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-9) * target_unit).sum(-1)
                shares = logits_of(cls[None])[0].softmax(0)
                best = shares.topk(5)
                page["feature_rgb"].append(colors.to_rgb(basis, raw))
                page["cosine_map"].append(similarity.astype(np.float16))
                page["cosine"].append(float(similarity.mean()))
                page["cls_cosine"].append(float(F.cosine_similarity(cls, teacher_cls.to(cls.device), dim=0)))
                page["top5_ids"].append(best.indices.cpu().numpy())
                page["top5_shares"].append(best.values.cpu().numpy())
                page["right_share"].append(float(shares[label]))
            page_scores[name] = 100 * page["right_share"][-1]
            np.savez_compressed(folder / "page" / f"{name}.npz", looks=looks, reads=np.array(READS), label=label, **{key: np.stack(values) for key, values in page.items()})

        curve = [[n, round(100 * right[n] / max(seen, 1), 3)] for n in READS]
        summary = {
            "task": "imagenet_whole" if whole else "imagenet", "dataset": "ImageNet-1k val", "scene": "512 squash" if whole else "centre square", "policy": policy, "budget": str(READS[-1]), "view": view, "state": None,
            "head": "teacher classifier", "value": curve[-1][1], "curve": curve,
            **({"cosine_curve": [[n, round(cosine_sums[n] / max(seen, 1), 5)] for n in READS], "cosine": round(cosine_sums[READS[-1]] / max(seen, 1), 5)} if teacher is not None else {}),
            **({"mse_curve": [[n, round(mse_sums[n] / max(seen, 1), 5)] for n in READS], "mse": round(mse_sums[READS[-1]] / max(seen, 1), 5), "mse_stats": stats.record()}
               if teacher is not None and adapter.features is not None else {}),      # a model with a CLS and no feature maps has no MSE
            "n_items": seen, "n_expected": imagenet.NUM_VALIDATION_IMAGES, "ms_per_look": 1000 * spent / max(count, 1), "page_scores": page_scores,
            "teacher_same_samples": round(100 * teacher_right / max(teacher_seen, 1), 3) if teacher_seen else None,
        }
        (folder / "result.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        summaries.append(summary)
        print(f"imagenet {policy} view {view}: top-1 first {curve[0][1]:.2f}, last {curve[-1][1]:.2f} on {seen} images, {summary['ms_per_look']:.1f} ms per look", flush=True)
    return summaries
