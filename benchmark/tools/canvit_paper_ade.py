"""The CanViT paper's ADE20K rows (arXiv 2603.22570 App. D.3: the released CanViT-B with its released canvas probes, and DINOv3-B with
its released probes at 128, 256 and 512 px), run by CanViT's own evaluation code with one change: each image and its label map are cut to
the largest centre square before the 512 px resize, as the benchmark's ade_square table scores (no squashed baselines in
a square table). --scene squash runs the paper's scenes unchanged, to check this harness against the paper's numbers.

Writes <out>/<scene>.json: the mIoU (%) after every glimpse, per canvas size and policy, and the DINOv3 rows.
Run on a GPU node with canvit_pytorch, ADE20K_ROOT and the Hub cache (bench/dispatch.py's job environment)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


class SquareThenResize:
    """The centre square of the image and of its label map, then CanViT's evaluation transform (a square-to-square resize)."""

    def __init__(self, size_px: int):
        from canvit_pytorch.benchmarks import ade20k

        self.inner = ade20k.evaluation_transform(size_px)

    def __call__(self, image, label):
        assert image.size == label.size, (image.size, label.size)
        width, height = image.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        box = (left, top, left + side, top + side)
        return self.inner(image.crop(box), label.crop(box))


@torch.no_grad()
def dinov3_whole(sizes: list[int], limit: int | None) -> dict:
    """DINOv3-B as DINOv3 itself feeds images ("their preferable" table): the whole image, short side resized to the
    released probe's size with the aspect kept and the long side rounded to a multiple of the patch (16 px), the probe on the whole patch
    grid, the logits upsampled to the label map's native size and scored there. The probes are those of the CanViT release."""
    import math

    import numpy as np
    from PIL import Image
    import torch.nn.functional as F
    from canvit_core.preprocess import IMAGENET_MEAN, IMAGENET_STD
    from canvit_pytorch.benchmarks import ade20k
    from canvit_pytorch.hub import repos
    from canvit_pytorch.probes import SegmentationProbe
    from canvit_pytorch.teacher import TEACHER_REPO, load_teacher

    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher = load_teacher(TEACHER_REPO, torch.device(device))
    root = ade20k.dataset_root()
    images = sorted((root / "images" / "validation").glob("*.jpg"))[: limit or None]
    mean, std = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1), torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    found = {}
    for size in sizes:
        probe = SegmentationProbe.from_pretrained(repos.released_dinov3_ade20k_probe("dv3b", input_size_px=size)).to(device).eval()
        meter = ade20k.MeanIoU(device=device)
        for path in images:
            with Image.open(path) as image, Image.open(root / "annotations" / "validation" / f"{path.stem}.png") as label:
                width, height = image.size
                scale = size / min(width, height)
                new_w, new_h = (max(16, int(round(width * scale / 16)) * 16), max(16, int(round(height * scale / 16)) * 16))
                pixels = torch.from_numpy(np.asarray(image.convert("RGB").resize((new_w, new_h), Image.BICUBIC)).copy()).permute(2, 0, 1)[None].to(device).float() / 255
                labels = ade20k.decode_annotation(torch.from_numpy(np.asarray(label).copy()).long()).to(device)
            with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=device == "cuda"):
                patches = teacher((pixels - mean) / std).patches
            grid = patches.reshape(1, new_h // 16, new_w // 16, -1).float()
            with torch.autocast(device_type=torch.device(device).type, enabled=False):
                logits = probe(grid)
            prediction = F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False).argmax(1)
            meter.update(prediction, labels[None])
        found[str(size)] = round(100 * float(meter.compute()), 3)
        print(f"whole DINOv3-B {size} px (short side, aspect kept): {found[str(size)]:.2f} on {len(images)} images", flush=True)
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--scene", choices=("square", "squash", "whole"), default="square", help="whole: DINOv3-B only, the whole image at its own aspect")
    parser.add_argument("--policies", default="coarse_to_fine,full_then_random,random,fine_to_coarse,repeated_full_scene")
    parser.add_argument("--canvas", default="", help="canvas sizes of the released CanViT-B to run, none by default: on the centre square its c32 duplicates its model row (bench run canvit_b_released --jobs ade_square); 32 with --scene squash checks this harness against the paper")
    parser.add_argument("--dinov3", default="128,256,512", help="DINOv3-B input sizes with a released probe")
    parser.add_argument("--limit", type=int, default=0, help="the first N validation images, for a test")
    args = parser.parse_args(argv)

    if args.scene == "whole":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        found = {"scene": "whole, aspect kept", "limit": args.limit or None, "dinov3": dinov3_whole([int(s) for s in args.dinov3.split(",") if s], args.limit or None)}
        (out / "whole.json").write_text(json.dumps(found, indent=1))
        return 0
    from canvit_pytorch.benchmarks import ade20k
    from canvit_pytorch.evaluate.config import EpisodeConfig
    from canvit_pytorch.evaluate.tasks import ade20k_segmentation as seg
    from canvit_pytorch.hub import repos

    calls = []

    def validation_set(size_px: int | None = None, **kwargs):
        size_px = size_px if size_px is not None else kwargs["size_px"]
        calls.append(size_px)
        transform = SquareThenResize(size_px) if args.scene == "square" else ade20k.evaluation_transform(size_px)
        dataset = ade20k.ADE20kDataset(root=ade20k.dataset_root(), split="validation", transform=transform)
        return torch.utils.data.Subset(dataset, range(args.limit)) if args.limit else dataset

    # The one change; everything else is CanViT's code. Releases differ in where the tasks take the dataset from (canvit_pytorch 0.2.1:
    # ade20k_segmentation.ade20k_validation_set; the release on the cluster: benchmarks.ade20k.validation_set), so both are replaced, and
    # each task must be seen to call the replacement (otherwise the squashed scenes are scored for the "square" rows).
    seg.ade20k_validation_set = validation_set
    ade20k.validation_set = validation_set

    def run(task) -> dict:
        before = len(calls)
        path = task.run()
        assert len(calls) > before, f"{type(task).__name__} did not take its scenes from the replaced validation set"
        return torch.load(path, weights_only=False)
    out = Path(args.out)
    work = out / f"{args.scene}_parts"
    found = {"scene": args.scene, "limit": args.limit or None, "canvit": {}, "dinov3": {}}
    for canvas in (int(c) for c in args.canvas.split(",") if c):
        probe = repos.released_ade20k_probe("in21k", scene_size_px=repos.RELEASED_SCENE_SIZE_PX, canvas_grid_size=canvas)
        for policy in (p for p in args.policies.split(",") if p):
            task = seg.ADE20kSegmentationCanViT(probe_repo=probe, episode=EpisodeConfig(policy=policy, canvas_grid_size=canvas), output=work / f"canvit_c{canvas}_{policy}.pt")
            mious = run(task)["mious"]
            found["canvit"].setdefault(f"c{canvas}", {})[policy] = [round(100 * float(mious[f"t{t}"]), 3) for t in range(len(mious))]
            print(f"{args.scene} CanViT-B c{canvas} {policy}: t=20 {found['canvit'][f'c{canvas}'][policy][-1]:.2f}", flush=True)
    for size in (int(s) for s in args.dinov3.split(",") if s):
        task = seg.ADE20kSegmentationDINOv3(input_size_px=size, output=work / f"dinov3_{size}.pt")
        found["dinov3"][str(size)] = round(100 * float(run(task)["mious"]["t0"]), 3)
        print(f"{args.scene} DINOv3-B {size} px: {found['dinov3'][str(size)]:.2f}", flush=True)
    (out / f"{args.scene}.json").write_text(json.dumps(found, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
