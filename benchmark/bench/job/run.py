"""Runs where the data is. python -m bench.job.run --record model.json --model-folder <folder> --out <folder> --task davis ...

The results and small viewer files go to --out, written under a temporary name and moved into place when the task is whole."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import torch

from .. import teachers
from .adapter import Adapter

TASK_ROOTS = {"protocol": "", "flops": "", "davis": "DAVIS_ROOT", "ytvos": "YTVOS_ROOT", "mose": "MOSE_ROOT", "ade": "ADE20K_ROOT", "imagenet": "IMAGENET_VAL", "nyu": "NYU_ROOT", "ssv2": "SSV2_ROOT",
              "tapvid": "DAVIS_ROOT", "navi": "NAVI_ROOT", "spair": "SPAIR_ROOT"}      # TAP-Vid-DAVIS: the DAVIS frames and the tracks in bench/items
ITEMS = Path(__file__).resolve().parent.parent / "items"      # fixed video lists of the tracking sets without a public answer key
NATIVE_TRACKING_WORKERS = 12      # tracking worker processes per GPU for a native-aspect model's whole frames (main below)
TRACKING_WORKER_GB = {"mose": 12}      # host memory a tracking worker is given per set, in GB (default 8; main below)


STILL_POLICIES = ("C2F", "F-IID", "R-IID", "RFS", "F2C", "U-IID")
# U-IID, uniform places, runs beside R-IID at the same K: view 0 only.
VIDEO_U_IID = {"davis": (1, 2, 4, 8, 16), "ytvos": (1, 2, 4, 8, 16), "mose": (1, 2, 4, 8, 16), "ssv2": (1, 2, 4)}


def tracking_rows(view_list: list[int]) -> list[tuple[str, int, int]]:
    rows = [("R-IID", k, view) for k in (1, 4) for view in view_list] + [("R-IID", k, 0) for k in (2, 8, 16)]
    return rows + [("C2F", 1, 0), ("C2F", 4, 0)] + [("U-IID", k, 0) for k in VIDEO_U_IID["davis"]]


def large_set_rows(task: str) -> list[tuple[str, int, int]]:
    """YouTube-VOS and MOSE: R-IID and U-IID at DAVIS's K, view 0 only (DAVIS adds views 1-4 at K=1 and 4, and C2F)."""
    return [(policy, k, 0) for policy in ("R-IID", "U-IID") for k in VIDEO_U_IID[task]]


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True)
    parser.add_argument("--model-folder", default="", help="the handed-over model; not used for the released CanViT-B on ImageNet")
    parser.add_argument("--out", required=True)
    parser.add_argument("--task", required=True, choices=sorted(TASK_ROOTS))
    parser.add_argument("--dataset-root", help="default: the environment variable of the task")
    parser.add_argument("--samples", default="", help="tracking: comma-separated videos instead of all")
    parser.add_argument("--limit", type=int, default=0, help="the first N samples of the task's list")
    parser.add_argument("--rows", default="", help="for a small run: policy:K:view,... or policy:view,...")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-teacher", action="store_true")
    parser.add_argument("--probe-steps", type=int, default=0, help="for a small run: steps of the segmentation or depth head instead of the protocol's")
    parser.add_argument("--no-canvas-probe", action="store_true", help="segmentation: the teacher probe only")
    parser.add_argument("--reuse-heads", action="store_true", help="ADE20K and NYUv2: score through the head the last run of this task kept in --out, if it was trained as this run would train it")
    parser.add_argument("--whole", action="store_true", help="tracking: the whole frame squashed to the scene (the task <task>_whole)")
    parser.add_argument("--square", action="store_true", help="segmentation and correspondence: the centre square of each image instead of the whole image squashed or Probe3D's scene (ade_square, navi_square, spair_square)")
    parser.add_argument("--probe-train-videos", type=int, default=0, help="action: for a small run, the videos that train the probe")
    parser.add_argument("--probe-epochs", type=int, default=0, help="action: for a small run, epochs instead of the protocol's")
    parser.add_argument("--sweep-epochs", type=int, default=0, help="action: for a small run, epochs of all settings before the choice")
    parser.add_argument("--own-probe", action="store_true", help="action: train the probe on the model's own output instead of using the teacher's")
    parser.add_argument("--skip-if-done", action="store_true", help="for a chain of jobs: stop at once when an earlier job of the same chain finished the task")
    parser.add_argument("--chain", default="", help="the chain's token: a finished job leaves it in the results folder, and only a job of the same chain skips on it")
    parser.add_argument("--extracted", action="store_true", help="SUBMISSION.md section 1: score the arrays in <model-folder>/benchmark instead of running a model")
    parser.add_argument("--guide-probe", default="", help="EG-C2F on a model whose record names no look_guide: the model's own ADE20K canvas "
                        "probe (the canvas_probe.pt its ade_square job kept), read as the released CanViT-B's EG-C2F reads its released probe")
    parser.add_argument("--passes", type=int, default=0, help="a avit model: canvas updates a look instead of its checkpoint's "
                        "(the record's still_passes on still-image tasks, or bench run --passes); recorded in each result")
    return parser.parse_args(argv)


def own_guide(record: dict, probe: Path) -> dict:
    """The look_guide of a model without one (--guide-probe): its own ADE20K canvas probe file, with the file's sha256."""
    import hashlib

    if record.get("look_guide"):
        raise SystemExit(f"{record.get('model_id')}: the record names its own look_guide ({record['look_guide'].get('probe')})")
    if not probe.is_file():
        raise SystemExit(f"--guide-probe {probe}: no such file")
    return {"policy": "EG-C2F", "probe": "the model's own ADE20K canvas probe (ade_square)", "file": str(probe.resolve()),
            "file_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(),
            "source": "as CanViT's EG-C2F (App. D.1) with the released ADE20K probe of the canvas, here the probe the benchmark trained on this model's canvas"}


def start_ranks(args) -> int:
    """Under torchrun each rank takes its own GPU. Returns the rank."""
    if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return 0
    import datetime

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    args.device = f"cuda:{local}"
    torch.distributed.init_process_group("nccl", timeout=datetime.timedelta(hours=3))
    return torch.distributed.get_rank()


def main(argv=None) -> int:
    args = parse(argv)
    rank = start_ranks(args)
    record = json.loads(Path(args.record).read_text())
    if args.passes:      # every Adapter of this job applies it, the tracking workers' own included (Adapter.__init__)
        record["job_passes"] = args.passes
    if args.guide_probe:      # every Adapter reads it from the record (Adapter.guide_logits), the tracking workers' own included
        record["look_guide"] = own_guide(record, Path(args.guide_probe))
    spec = teachers.of(record)      # the model's teacher (bench/teachers.py): its heads are kept in its own folder of the store
    store = Path(os.environ["BENCH_HEADS"]) / spec.heads if os.environ.get("BENCH_HEADS") else None
    root = Path(args.dataset_root or os.environ[TASK_ROOTS[args.task]]) if TASK_ROOTS[args.task] else None
    final = Path(args.out)
    # A folder left by an earlier run (another chain, or no chain) never counts: only this chain's own token does.
    mark = final / ".chain"
    if args.skip_if_done and args.chain and mark.exists() and mark.read_text().strip() == args.chain:
        print(f"{final} is complete: an earlier job of the chain finished it", flush=True)
        return 0
    stage = final.with_name(f".{final.name}.{os.environ.get('SLURM_JOB_ID', os.getpid())}")
    if rank == 0:
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True)
    parts = [tuple(part.split(":")) for part in args.rows.split(",") if part]
    delivered = None
    if args.extracted:      # SUBMISSION.md section 1: the submitter's arrays stand in for the model's outputs
        from .extracted import Delivered, ExtractedAdapter

        if args.task in ("davis", "ytvos", "mose", "ssv2"):
            key = f"{args.task}_whole" if args.whole else args.task
        elif args.task == "ade":
            key = "ade_square" if args.square else "ade"
        else:
            key = args.task
        delivered = Delivered(Path(args.model_folder), key, int(record["scene_px"]))
        assert not args.own_probe, "the model's own probe needs the model: section 1 fills the teacher-probe column only"
    if args.task == "protocol":      # the files section 1 submitters extract by (bench/job/extracted.write_protocol)
        from .extracted import write_protocol

        if rank == 0:
            names = {"davis": "DAVIS_ROOT", "ytvos": "YTVOS_ROOT", "mose": "MOSE_ROOT", "ade": "ADE20K_ROOT", "imagenet": "IMAGENET_VAL", "nyu": "NYU_ROOT", "ssv2": "SSV2_ROOT"}
            write_protocol(stage, {dataset: Path(os.environ[variable]) for dataset, variable in names.items()})
    elif args.task == "imagenet" and delivered is not None:
        from .extracted import score_imagenet

        score_imagenet(delivered, root, stage, [(p, int(v)) for p, v in parts] or [(p, 0) for p in STILL_POLICIES], args.device, record=record)
    elif args.task == "flops":      # part of the protocol: the model's GFLOPs per look and per read (bench/job/flops.py)
        from .flops import run as measure_flops

        if rank == 0:
            measure_flops(record, Path(args.model_folder), stage, passes=args.passes or None)
    elif args.task == "imagenet" and record.get("role") == "reference":      # the released CanViT-B through its own classifier wrapper
        from .classification import run

        run(root, stage, [(p, int(v)) for p, v in parts] or [(p, 0) for p in STILL_POLICIES], args.limit or None, args.device, whole=args.whole, store=store)
    else:
        adapter = Adapter(Path(args.model_folder), record, args.device) if delivered is None else ExtractedAdapter(record)
        assert not (args.passes and delivered is not None), "--passes: a model the benchmark runs, not delivered arrays"
        teacher = None
        if not args.no_teacher:
            from .teacher import load as load_teacher

            teacher = load_teacher(spec, args.device)
        if args.task in ("davis", "ytvos", "mose"):
            from .tracking import run

            listed = root / "ImageSets" / "2017" / "val.txt" if args.task == "davis" else ITEMS / f"{args.task}.txt"
            all_videos = listed.read_text().split()
            videos = args.samples.split(",") if args.samples else all_videos[: args.limit or None]
            # DAVIS carries the full set of rows; the larger sets R-IID and U-IID at the same K, view 0 (README.md, the task table).
            rows = [(p, int(k), int(v)) for p, k, v in parts] or (tracking_rows(list(range(5))) if args.task == "davis" else large_set_rows(args.task))
            # Worker processes per GPU for the CPU-bound scoring (tracking.parallel_videos): one per 2 CPUs and per 8 GB of the node's share
            # for this rank (12 GB on MOSE, TRACKING_WORKER_GB), at most 32. MOSE's long full-resolution videos take up to 7 GB a worker
            # on their own, more while the longest run side by side (they go first): 32 workers in 200 GB had workers killed, and so had
            # 25 (8 GB each) in every MOSE job, which then started again with 18; 12 left the GPU at 77-79%.
            per_node = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
            memory_gb = int(os.environ.get("SLURM_MEM_PER_NODE", "0")) // 1024
            worker_gb = TRACKING_WORKER_GB.get(args.task, 8)
            workers = int(os.environ.get("BENCH_TRACKING_WORKERS", "0")) or min(32, max(1, len(os.sched_getaffinity(0)) // per_node // 2), max(1, memory_gb // per_node // worker_gb) if memory_gb else 16)
            if args.whole and record.get("scene_aspect") == "native" and not os.environ.get("BENCH_TRACKING_WORKERS"):
                # A native-aspect model's whole frames (3,600 cells at 16:9, 4,860 at DAVIS's widest) with its teacher on the same scene and
                # label propagation over those cells took 3.7 GB of GPU memory in one worker (RTX 5090), against about 1 GB for
                # a 32 x 32 model: at most 12 workers, so they fit in a GH200's 96 GB with their CUDA contexts. Host memory binds first on
                # MOSE: its long high-resolution videos held 8 to 21 GB a worker (outputs and teacher maps of 3,600-4,900 cells per frame),
                # and of 12 workers in 200 GB one was killed (job 8314853): one worker per 24 GB of the node's share as well.
                workers = min(workers, NATIVE_TRACKING_WORKERS, max(1, memory_gb // per_node // 24) if memory_gb else NATIVE_TRACKING_WORKERS)
            run(adapter, record, root, stage, videos, rows, teacher, len(all_videos), args.device, task=args.task, whole=args.whole, delivered=delivered,
                workers=workers if len(videos) > 1 else 1, model_folder=args.model_folder, all_videos=all_videos, store=store)
        elif args.task == "tapvid":      # point tracking on DAVIS 2017 val's frames (bench/job/points.py)
            from .points import default_rows, run, tracks

            all_videos = sorted(tracks())
            videos = args.samples.split(",") if args.samples else all_videos[: args.limit or None]
            rows = [(p, int(k), int(v)) for p, k, v in parts] or default_rows()
            per_node = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
            workers = int(os.environ.get("BENCH_TRACKING_WORKERS", "0")) or min(16, max(1, len(os.sched_getaffinity(0)) // per_node // 2))
            run(adapter, record, root, stage, videos, rows, teacher, len(all_videos), args.device, whole=args.whole, workers=workers, model_folder=args.model_folder)
        elif args.task in ("navi", "spair"):      # keypoint correspondence between two images, no head (bench/job/correspondence.py)
            from .correspondence import run

            run(args.task, adapter, root, stage, [(p, int(v)) for p, v in parts] or [("U-IID", 0), ("R-IID", 0)], args.limit or None, teacher, args.device,
                square=args.square)
        elif args.task == "ade":
            from .probe import STEPS
            from .segmentation import run

            run(adapter, root, stage, [(p, int(v)) for p, v in parts] or [(p, 0) for p in STILL_POLICIES], args.limit or None, teacher, args.device, probe_steps=0 if args.no_canvas_probe else args.probe_steps or STEPS,
                square=args.square, delivered=delivered, kept=final if args.reuse_heads else None, store=store, teacher_steps=args.probe_steps or STEPS)
        elif args.task == "imagenet":      # a handed-over model's out["cls"] through the teacher's classifier
            assert spec.imagenet_classifier, f"{spec.name} has no released ImageNet-1k classifier, so ImageNet does not run for its models"
            from .classification import run_model

            run_model(adapter, root, stage, [(p, int(v)) for p, v in parts] or [(p, 0) for p in STILL_POLICIES], args.limit or None, teacher, args.device, whole=args.whole, store=store)
        elif args.task == "nyu":
            from .depth import STEPS, run

            run(adapter, root, stage, [(p, int(v)) for p, v in parts] or [(p, 0) for p in STILL_POLICIES], args.limit or None, teacher, args.device, steps=args.probe_steps or STEPS, store=store, delivered=delivered,
                whole=args.whole, reuse_from=final if args.reuse_heads else None)
        else:
            from .action import EPOCHS, SWEEP_EPOCHS, run

            rows = [(p, int(k), int(v)) for p, k, v in parts] or [("R-IID", k, 0) for k in (1, 2, 4)] + [("U-IID", k, 0) for k in VIDEO_U_IID["ssv2"]]
            # The model's own probe is kept beside its results (stage.parent), not with the heads every model shares.
            run(adapter, root, stage, rows, args.limit or None, teacher, args.device, train_videos=args.probe_train_videos or None, epochs=args.probe_epochs or EPOCHS, sweep_epochs=args.sweep_epochs or SWEEP_EPOCHS,
                store=None if args.own_probe else store, own=record["model_id"] if args.own_probe else None, whole=args.whole, delivered=delivered)
    if rank:
        return 0
    if args.passes:      # each result says how many canvas updates a look it was measured with
        for path in stage.glob("*/result.json"):
            result = json.loads(path.read_text())
            result["passes"] = args.passes
            path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    if final.exists():
        shutil.rmtree(final)
    stage.replace(final)
    if args.chain:
        (final / ".chain").write_text(args.chain)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
