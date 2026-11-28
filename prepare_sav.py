#!/usr/bin/env python3
"""Prepare SA-V's training videos for train_canvas.py: the frames, and their index.

SA-V (the video set of SAM 2; CC BY 4.0) ships its training split as tars, sav_NNN.tar, each holding sav_train/sav_NNN/<video>.mp4
(24 fps) with <video>_manual.json, whose "masklet" has one entry per annotated frame: every 4th frame of the video, 6 fps.
This script reads the tars in place (nothing is unpacked), keeps the annotated frames of every video that has manual
annotations, and writes

    OUT/train/JPEGImages/<video>/<k:05d>.jpg    frame k of the kept ones, reduced with a box filter so that its long side is at
                                                most 1,280 px (never enlarged), JPEG quality 90
    OUT/index_train.json                        {"split": "train", "frames_dir": "train", "videos": {<video>: {"W", "H",
                                                "frames": ["00000", ...]}}}

which is what avit/data.py reads (YouTube-VOS's layout). The masks are not written: training uses the frames only. Each
video is written to a temporary folder and moved into place when complete, so running the script again skips the finished
videos and redoes an interrupted one; the index is built from what is in OUT at the end.

The paper's models were trained on the tars sav_000 to sav_007: 7,376 videos, 613,664 frames.

    python prepare_sav.py --raw RAW --tars sav_000,sav_001,sav_002,sav_003,sav_004,sav_005,sav_006,sav_007 --out OUT --workers 32

(RAW: the folder with the downloaded tars. Needs opencv-python besides the package's requirements.)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
from PIL import Image

MAX_SIDE, STEP = 1280, 4          # the long side's limit in px; every STEP-th frame of the video is kept


def scan(tar_path):
    """{video: {"mp4": (offset, size), "manual": (offset, size)}} for the videos with both, read from the tar's headers."""
    out = {}
    with tarfile.open(tar_path, "r:") as tf:
        for ti in tf:
            if not ti.isfile():
                continue
            name = os.path.basename(ti.name)
            if name.endswith(".mp4"):
                out.setdefault(name[:-4], {})["mp4"] = (ti.offset_data, ti.size)
            elif name.endswith("_manual.json"):
                out.setdefault(name[: -len("_manual.json")], {})["manual"] = (ti.offset_data, ti.size)
    return {v: d for v, d in out.items() if "mp4" in d and "manual" in d}


def read(path, off_size):
    with open(path, "rb") as f:
        f.seek(off_size[0])
        return f.read(off_size[1])


def process(job):
    """One video: its annotated frames to OUT/train/JPEGImages/<video>/. -> (video, status, frames written, frames annotated)."""
    tar_path, vid, rec, out = job
    fdir = out / "train" / "JPEGImages" / vid
    if fdir.exists():
        return vid, "skipped", 0, 0
    n_ann = len(json.loads(read(tar_path, rec["manual"]))["masklet"])
    tmp = Path(tempfile.mkdtemp(prefix=f"sav_{vid}_", dir=os.environ.get("TMPDIR", "/tmp")))
    try:
        mp4 = tmp / "v.mp4"
        mp4.write_bytes(read(tar_path, rec["mp4"]))
        tdir = tmp / "JPEGImages"
        tdir.mkdir()
        cap = cv2.VideoCapture(str(mp4))
        i = k = 0
        size = None
        while k < n_ann:
            ok, frame = cap.read()
            if not ok:
                break
            if i % STEP == 0:
                h, w = frame.shape[:2]
                if size is None:
                    s = min(1.0, MAX_SIDE / max(h, w))
                    size = (max(1, round(w * s)), max(1, round(h * s)))
                img = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if size != (w, h) else frame
                cv2.imwrite(str(tdir / f"{k:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                k += 1
            i += 1
        cap.release()
        if k == 0:
            return vid, "no frames decoded", 0, n_ann
        fdir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tdir), str(fdir))                  # moved when complete: the folder marks a finished video
        return vid, "ok", k, n_ann
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def index_entry(vdir):
    frames = sorted(p.stem for p in vdir.glob("*.jpg"))
    if not frames:
        return vdir.name, None
    with Image.open(vdir / f"{frames[0]}.jpg") as im:
        w, h = im.size
    return vdir.name, {"W": w, "H": h, "frames": frames}


def build_index(out, workers):
    """OUT/index_train.json from the videos in OUT/train/JPEGImages (module docstring)."""
    vdirs = sorted(p for p in (out / "train" / "JPEGImages").iterdir() if p.is_dir())
    with Pool(workers) as p:
        videos = {v: e for v, e in p.imap_unordered(index_entry, vdirs, chunksize=64) if e is not None}
    index = {"split": "train", "frames_dir": "train", "videos": {v: videos[v] for v in sorted(videos)}}
    tmp = out / "index_train.json.tmp"
    tmp.write_text(json.dumps(index))
    tmp.replace(out / "index_train.json")
    return len(videos), sum(len(e["frames"]) for e in videos.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="the folder with SA-V's training tars (sav_NNN.tar)")
    ap.add_argument("--tars", required=True, help="comma-separated, e.g. sav_000,sav_001")
    ap.add_argument("--out", required=True, help="the folder to write; give it to train_canvas.py as --data")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="videos per tar (0: all), for a trial")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for t in a.tars.split(","):
        tp = Path(a.raw) / f"{t}.tar"
        vids = scan(tp)
        names = sorted(vids)[: a.limit] if a.limit else sorted(vids)
        print(f"{t}: {len(vids)} videos with manual annotations; preparing {len(names)}", flush=True)
        jobs += [(tp, v, vids[v], out) for v in names]
    t0, done, stats = time.time(), 0, {"ok": 0, "skipped": 0, "short": 0, "failed": 0, "frames": 0}
    with Pool(a.workers) as p:
        for vid, status, k, n in p.imap_unordered(process, jobs, chunksize=1):
            done += 1
            if status == "ok":
                stats["ok"] += 1
                stats["frames"] += k
                stats["short"] += int(k < n)
            elif status == "skipped":
                stats["skipped"] += 1
            else:
                stats["failed"] += 1
                print(f"  {vid}: {status}", flush=True)
            if done % 200 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] {time.time() - t0:.0f}s {stats}", flush=True)
    (out / "prepare_summary.json").write_text(json.dumps({"tars": a.tars, "stats": stats, "max_side": MAX_SIDE, "step": STEP}, indent=1))
    n_videos, n_frames = build_index(out, a.workers)
    print(f"index_train.json: {n_videos} videos, {n_frames} frames", flush=True)


if __name__ == "__main__":
    main()
