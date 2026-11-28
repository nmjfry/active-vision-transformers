"""The fixed video lists of YouTube-VOS 2019 and MOSE for tracking, as the DINOv3 paper (arXiv 2508.10104, App. D.5) evaluates them.

The paper splits the annotated training videos 80/20 at random and evaluates on the 20%: 690 of YouTube-VOS 2019, 301 of MOSE. Its lists
are not published. This draws the same number from the videos that have an object in their first annotated frame (only first-frame
objects are tracked, so a video without one cannot be scored), with a fixed seed, and writes them sorted.

    python tools/make_items.py <dataset root with train/Annotations> <ytvos|mose> <count>"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image

SEED = 0


def main(root: str, name: str, count: str) -> int:
    annotations = Path(root) / "train" / "Annotations"
    eligible = []
    for video in sorted(p.name for p in annotations.iterdir() if p.is_dir()):
        masks = sorted((annotations / video).glob("*.png"))
        if masks and np.any(np.array(Image.open(masks[0]))):
            eligible.append(video)
    chosen = sorted(np.random.default_rng(SEED).permutation(eligible)[: int(count)].tolist())
    target = Path(__file__).resolve().parent.parent / "bench" / "items" / f"{name}.txt"
    target.write_text("\n".join(chosen) + "\n")
    print(f"{name}: {len(eligible)} videos with a first-frame object of {sum(1 for p in annotations.iterdir() if p.is_dir())}; wrote {len(chosen)} to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
