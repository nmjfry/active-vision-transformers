"""Route 1 of SUBMISSION.md on the cluster: the protocol files a submitter extracts by, and the reading of what they hand over.

Delivered reads a folder's benchmark/<task>/ arrays for the task modules (tracking, segmentation, depth, action), which score them
with the same code as a handed-over model's outputs; every look is checked against the fixed sequence first. ExtractedAdapter stands
in for the model where a task module asks for the scene side or the look places. score_imagenet reads the CLS through the teacher's
classifier. write_protocol makes <cluster_root>/protocol/v1 from the datasets."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .. import extraction, policies


class ExtractedAdapter:
    """The model's side a task module needs when the outputs were extracted by the submitter: its scene side and look places. There
    is no model, so nothing can look or read; the heads trained on fresh glimpses are not trained."""

    def __init__(self, record: dict):
        self.record = record
        self.scene_px = int(record["scene_px"])
        self.grid = int(record.get("output_grid") or 32)
        self.window = record.get("look_kind") == "window"
        self.head_train, self.head_select = policies.head_policies(record)
        self.extracted = True

    def places(self, looks: np.ndarray) -> np.ndarray:
        pixels = policies.to_pixels(looks, self.scene_px)
        if not self.window:
            return pixels
        return np.concatenate([pixels.astype(np.float32), np.asarray(looks, dtype=np.float32)[..., 2:3]], -1)

    # The scene as the protocol makes it, for the teacher's side of the task modules (the submitter makes their own the same way).
    def squash(self, image):
        from .adapter import FILTERS

        filtered = FILTERS[self.record.get("scene_filter") or "PIL.BOX"]
        return torch.from_numpy(np.asarray(image.convert("RGB").resize((self.scene_px, self.scene_px), filtered)).copy()).permute(2, 0, 1).contiguous()

    def centre_square(self, image):
        from .adapter import centre_box

        image = image.convert("RGB")
        return self.squash(image.crop(centre_box(*image.size)))

    def start(self, batch):
        raise RuntimeError("extracted outputs: no model to run")


class Delivered:
    """One task of a delivered folder. Arrays are memory-mapped; an index line names the array row of each output."""

    def __init__(self, folder: Path, task: str, scene_px: int):
        self.task, self.scene_px, self.spec = task, scene_px, extraction.TASKS[task]
        self.root = Path(folder) / "benchmark" / task
        self.cache: dict[str, tuple] = {}

    def folder(self, row: tuple, state: str | None) -> Path:
        name = extraction.row_name(self.task, row)
        return self.root / (f"{name}_{state}" if state else name)

    def _load(self, row: tuple, state: str | None):
        path = self.folder(row, state)
        if str(path) in self.cache:
            return self.cache[str(path)]
        lines = extraction.read_index(path / "index.csv")
        wrong = [line for line in lines if not np.array_equal(extraction.fixations(line["fixations_px_xy"]), extraction.expected_fixations(self.task, row, line, self.scene_px))]
        assert not wrong, f"{path}: {len(wrong)} of {len(lines)} outputs looked elsewhere than the fixed sequence, first {wrong[0]['scene_id']} frame {wrong[0]['frame']}"
        array = np.load(path / ("cls.npy" if self.spec["kind"] == "cls" else "features.npy"), mmap_mode="r")
        where = {}
        for line in lines:
            key = (line["scene_id"], int(line["frame"]) if line["frame"] != "" else None, int(line["n_glimpses"]))
            where[key] = (int(line["scene_index"]), int(line["count_index"]))
        self.cache[str(path)] = (array, where)
        return array, where

    def video(self, row: tuple, state: str, video: str, frames: int) -> np.ndarray:
        """(frames, grid, grid, 768) float32: the read after each frame's K looks."""
        array, where = self._load(row, state)
        k = row[1]
        picked = [array[where[(video, t, k)][0], 0] for t in range(frames)]
        return np.stack(picked).astype(np.float32)

    def still(self, row: tuple, samples: list[str], n: int) -> np.ndarray:
        """(B, grid, grid, 768) float32 after n glimpses; on NYUv2 the B scenes then their B mirrors."""
        array, where = self._load(row, None)
        names = samples + ([f"{s}{extraction.MIRROR}" for s in samples] if self.spec.get("mirror") else [])
        picked = [array[where[(name, None, n)][0], where[(name, None, n)][1]] for name in names]
        return np.stack(picked).astype(np.float32)

    def cls(self, row: tuple, samples: list[str], n: int) -> np.ndarray:
        array, where = self._load(row, None)
        return np.stack([array[where[(name, None, n)][0], where[(name, None, n)][1]] for name in samples]).astype(np.float32)


@torch.no_grad()
def score_imagenet(delivered: Delivered, root: Path, out: Path, rows: list[tuple], device: str, batch: int = 256, record: dict | None = None) -> list[dict]:
    """ImageNet-1k val, all 50,000 images: the delivered CLS through the teacher's classifier (CanViT App. D.4: the classifier fitted on
    DINOv3 ViT-B/16 CLS), top-1 after every glimpse; the teacher's own CLS beside it on the same images."""
    from canvit_pytorch.benchmarks import imagenet
    from canvit_pytorch.hub import repos
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    from .. import teachers
    from .classification import SCENE_PX
    from .teacher import load as load_teacher

    spec = teachers.of(record)      # the model's teacher (bench/teachers.py)
    assert spec.imagenet_classifier, f"{spec.name} has no released ImageNet-1k classifier, so ImageNet does not run for its models"

    dataset = imagenet.validation_set(Path(root), size_px=SCENE_PX)
    probe = load_file(hf_hub_download(repos.DINOV3_VITB16_IN1K_PROBE, "model.safetensors"))
    weight, bias = probe["weight"].to(device), probe["bias"].to(device)
    names = [Path(path).stem for path, _ in dataset.samples]
    labels = torch.tensor([label for _, label in dataset.samples], device=device)
    out.mkdir(parents=True, exist_ok=True)
    (out / "classes.json").write_text(json.dumps(list(imagenet.CLASS_NAMES)))
    teacher = load_teacher(spec, device)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, num_workers=8)
    right_teacher, seen = 0, 0
    for images, target in loader:
        right_teacher += int(((teacher(images.float().to(device)).cls.float() @ weight.T + bias).argmax(1).cpu() == target).sum())
        seen += len(images)
    teacher_value = 100 * right_teacher / seen
    summaries = []
    for row in rows:
        curve = []
        for n in extraction.CLS_READS:
            right = 0
            for start in range(0, len(names), batch):
                cls = torch.from_numpy(delivered.cls(row, names[start:start + batch], n)).to(device)
                right += int(((cls @ weight.T + bias).argmax(1) == labels[start:start + batch]).sum())
            curve.append([n, round(100 * right / len(names), 3)])
        policy, view = row
        summary = {"task": "imagenet", "dataset": "ImageNet-1k val", "policy": policy, "budget": str(extraction.CLS_READS[-1]), "view": view, "state": None, "head": "teacher classifier",
                   "value": curve[-1][1], "curve": curve, "n_items": len(names), "n_expected": 50000, "teacher_same_samples": round(teacher_value, 3), "route": "extracted"}
        folder = out / f"{policy}_v{view}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "result.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        summaries.append(summary)
        print(f"imagenet {policy} view {view} (extracted): top-1 {curve[-1][1]:.2f} after {extraction.CLS_READS[-1]} glimpses", flush=True)
    return summaries


def write_protocol(out: Path, roots: dict[str, Path]) -> None:
    """protocol.json, items/<task>.txt and glimpses/<task>/<row>.npz (arrays sample, frame, look, row, col, half_side; frame -1 on
    stills), made with the job's own lists and look keys so both routes see the same samples and looks."""
    from .depth import rows_of, sample_name
    from .segmentation import files as ade_files
    from .tracking import video_files

    out.mkdir(parents=True, exist_ok=True)
    items: dict[str, list[str]] = {}
    frames: dict[str, dict[str, int]] = {}
    lists = Path(__file__).resolve().parent.parent / "items"
    for dataset in ("davis", "ytvos", "mose"):
        listed = roots["davis"] / "ImageSets" / "2017" / "val.txt" if dataset == "davis" else lists / f"{dataset}.txt"
        videos = listed.read_text().split()
        items[dataset] = videos
        frames[dataset] = {video: len(video_files(roots[dataset], video, dataset)[0]) for video in videos}
    items["ade"] = [image.stem for image, _ in ade_files(roots["ade"], None)]
    items["nyu"] = [sample_name(row) for row in rows_of(roots["nyu"], "nyu_test.txt")]
    items["ssv2"] = [str(row["id"]) for row in json.loads((roots["ssv2"] / "labels/labels/validation.json").read_text())]
    from canvit_pytorch.benchmarks import imagenet

    items["imagenet"] = [Path(path).stem for path, _ in imagenet.validation_set(roots["imagenet"], size_px=512).samples]
    (out / "items").mkdir(exist_ok=True)
    for task, spec in extraction.TASKS.items():
        (out / "items" / f"{task}.txt").write_text("\n".join(items[spec["dataset"]]) + "\n")
        folder = out / "glimpses" / task
        folder.mkdir(parents=True, exist_ok=True)
        for row in extraction.rows(task):
            sample, frame, look, sequence = [], [], [], []
            for name in items[spec["dataset"]]:
                if spec["kind"] == "video":
                    count = spec.get("frames") or frames[spec["dataset"]][name]
                    for t in range(count):
                        found = extraction.looks(task, row, name, t)
                        sample += [name] * len(found); frame += [t] * len(found); look += list(range(len(found))); sequence.append(found)
                else:
                    found = extraction.looks(task, row, name)
                    sample += [name] * len(found); frame += [-1] * len(found); look += list(range(len(found))); sequence.append(found)
            sequence = np.concatenate(sequence)
            np.savez_compressed(folder / f"{extraction.row_name(task, row)}.npz", sample=np.array(sample), frame=np.array(frame, dtype=np.int32), look=np.array(look, dtype=np.int16),
                                row=sequence[:, 0], col=sequence[:, 1], half_side=sequence[:, 2])
        print(f"protocol {task}: {len(items[spec['dataset']])} samples, {len(extraction.rows(task))} rows", flush=True)
    protocol = {"version": 1, "tasks": {task: {**spec, "items": f"items/{task}.txt", "rows": [extraction.row_name(task, row) for row in extraction.rows(task)],
                                               "states": list(extraction.STATES) if spec["kind"] == "video" else None, "reads": list(extraction.stored_reads(task)) if spec["kind"] != "video" else "after each frame's K looks"}
                                        for task, spec in extraction.TASKS.items()},
                "frames_per_video": {dataset: counts for dataset, counts in frames.items()},
                "rules": "SUBMISSION.md, section 1. Looks: (row, col) in [-1, 1] and half_side, the window side as a share of the scene side; fixation (x, y) = "
                         "rint((col + 1) * S / 2), rint((row + 1) * S / 2), clipped to [0, S - 1]. NYUv2 mirrors: the mirrored scene with x -> S - 1 - x."}
    (out / "protocol.json").write_text(json.dumps(protocol, indent=1))
