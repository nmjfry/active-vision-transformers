"""The point tracks of TAP-Vid-DAVIS (Doersch et al., "TAP-Vid: A Benchmark for Tracking Any Point in a Video", NeurIPS 2022 Datasets
and Benchmarks) as a small file of the benchmark, bench/items/tapvid_davis.json, which bench/job/points.py reads beside the DAVIS 2017
frames it already has.

TAP-Vid-DAVIS annotates the 30 videos of DAVIS 2017 val: 650 tracks, each a position on every frame in [0, 1] of the frame's width
and height (x, y) and whether the point is occluded there. Its release (tapvid_davis.zip, tapvid_davis.pkl) stores the decoded
frames too; they are the DAVIS 480p JPEG frames, the same count in every video and the same pictures up to the JPEG decoder (mean
absolute difference about 1 of 255), so the benchmark keeps only the tracks. The pickle is read with an unpickler that builds numpy
arrays and nothing else. The annotations are released under CC BY 4.0 (NOTICE.md).

    python -I tools/make_tapvid_items.py <tapvid_davis.pkl> <DAVIS root with JPEGImages/480p>"""
from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys

import numpy as np

ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
           ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")}
DIGITS = 5          # 1e-5 of the frame's side: under 0.01 px on DAVIS's 854 px


class ArraysOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return getattr(__import__(module, fromlist=[name]), name)
        raise pickle.UnpicklingError(f"{module}.{name} is not a numpy array part: refused")


def main(pkl: str, davis: str) -> int:
    with open(pkl, "rb") as handle:
        data = ArraysOnly(handle).load()
    out = {}
    for video in sorted(data):
        item = data[video]
        frames, height, width = item["video"].shape[:3]
        jpegs = sorted((Path(davis) / "JPEGImages" / "480p" / video).glob("*.jpg"))
        assert len(jpegs) == frames, f"{video}: {frames} frames in the release, {len(jpegs)} DAVIS JPEG frames"
        points, occluded = np.asarray(item["points"], np.float64), np.asarray(item["occluded"], bool)
        assert points.shape == (*occluded.shape, 2) and occluded.shape[1] == frames, (video, points.shape, occluded.shape)
        out[video] = {"frames": frames, "size": [width, height],
                      "points": np.round(points, DIGITS).tolist(),
                      "occluded": ["".join("1" if o else "0" for o in track) for track in occluded]}
    target = Path(__file__).resolve().parent.parent / "bench" / "items" / "tapvid_davis.json"
    target.write_text(json.dumps({"source": "TAP-Vid-DAVIS (tapvid_davis.pkl), CC BY 4.0", "format": "points: per track, per frame [x, y] in [0, 1] of the "
                                  "frame's width and height; occluded: per track, one character per frame, 1 where the point is occluded", "videos": out},
                                 separators=(",", ":")))
    print(f"{len(out)} videos, {sum(len(v['occluded']) for v in out.values())} tracks -> {target} ({target.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
