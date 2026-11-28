"""bench: reflect a new model in the benchmark, and open it. Nothing keeps running between commands."""
from __future__ import annotations

import argparse
import json
import sys

from . import config, record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="check a model folder and record it")
    add.add_argument("source", help=f"the submission folder on the cluster as {config.CLUSTER_HOST}:{config.SUBMISSION_ROOT}/<run> (SUBMISSION.md section 2; the settings are in PATHS.md), or a local folder")
    add.add_argument("--fields", help="JSON with the fields of SUBMISSION.md that meta.json lacks")
    add.add_argument("--description")
    add.add_argument("--keep-work", action="store_true", help="keep the transient copy, for debugging")

    run = sub.add_parser("run", help="show the work a model needs; with --go, send it to the cluster")
    run.add_argument("model_id")
    run.add_argument("--tasks", default="", help="comma-separated families: davis, ytvos, mose, ssv2, ade, imagenet, nyu, or all. "
                     "Default: every family but SSv2, unless --jobs names jobs")
    run.add_argument("--only", choices=("still", "video"), help="only still-image or only video families")
    run.add_argument("--our", action=argparse.BooleanOptionalAction, default=True, help="the centre-square view of the named families (default on)")
    run.add_argument("--their", action=argparse.BooleanOptionalAction, default=False, help="the whole-image view, submitted models squashed (default off)")
    run.add_argument("--jobs", default="", help="comma-separated jobs by name, taken as named: ade_square, ade (squashed), davis_whole, ssv2 (teacher probe), ssv2_own, ...")
    run.add_argument("--limit", default="", help="sample limits for a small run, for example davis=2,ade=32")
    run.add_argument("--go", action="store_true", help="submit. Without it nothing leaves this machine")
    run.add_argument("--nodes", type=int, help="nodes per job instead of the task's (SSv2: 3 for the teacher probe, 4 for the model's own)")
    run.add_argument("--hours", type=float, help="the job's time limit in hours instead of twice the estimate; one job, no chain")
    run.add_argument("--rows", default="", help="only these rows: policy:K:view,... on video, policy:view,... on stills")
    run.add_argument("--dependency", default="", help="a Slurm dependency for the jobs, e.g. after:<job>+110 (start 110 minutes after that job starts)")
    run.add_argument("--passes", type=int, default=0, help="a avit model at this number of canvas updates a look instead of its "
                     "checkpoint's: a comparison, whose results go aside to the work folder and never to the tables")
    run.add_argument("--reuse-heads", action="store_true", help="ADE20K and NYUv2: score again through the head the last full run of the task kept on the cluster, if it was trained as this run would train it (the job trains one otherwise)")

    opened = sub.add_parser("open", help="collect finished work, build the pages, and show them until you stop it")
    opened.add_argument("--port", type=int, default=config.SITE_PORT)
    opened.add_argument("--no-browser", action="store_true")

    stopped = sub.add_parser("stop", help="stop bench open from any terminal, for when Ctrl-C does not reach it")
    stopped.add_argument("--port", type=int, help="only the one on this port")

    proto = sub.add_parser("protocol", help="make the protocol files of SUBMISSION.md section 1 on the cluster (with --go)")
    proto.add_argument("--go", action="store_true")

    removed = sub.add_parser("remove", help="take a model out of the benchmark entirely: cancel its jobs, delete its records, results and "
                             "files here, on the cluster and on the second cluster. Without --go it lists them only")
    removed.add_argument("model_id")
    removed.add_argument("--go", action="store_true", help="remove. Without it nothing is cancelled or deleted")

    sub.add_parser("status", help="models, results and jobs")

    timing = sub.add_parser("latency", help="time a model (and with --baselines DINOv3-B) on this machine's GPU, for the latency graphs")
    timing.add_argument("model_id", nargs="?")
    timing.add_argument("--baselines", action="store_true", help="also time DINOv3-B at the sizes the baseline rows name")
    timing.add_argument("--folder", default="", help="a copy of the model's folder on this machine, instead of fetching it from the cluster")
    timing.add_argument("--device", default="rtx5090", choices=["rtx5090", "nano"], help="rtx5090: this machine's GPU (default); nano: the Jetson Nano (nano_host, PATHS.md)")
    timing.add_argument("--policies", default="", help="comma-separated look policies to time alone (e.g. Obj-Tile), added to the model's latency file")
    timing.add_argument("--still-policies", default="", help="with --policies: the still-image passes' policies (a model with still_passes), e.g. U-IID,R-IID")
    timing.add_argument("--same-as", default="", help="take the latency of this model (same code and FLOPs, e.g. the model a fine-tune started from) instead of timing")
    args = parser.parse_args(argv)

    if args.command == "add":
        from .ingest import add as add_model

        return add_model(args.source, args.fields, args.description, args.keep_work)
    if args.command == "run":
        from .dispatch import run as run_tasks

        return run_tasks(args.model_id, args.tasks.split(","), args.limit, args.go, args.dependency, args.nodes, args.hours, args.rows, args.only, args.our, args.their, args.jobs.split(","),
                         reuse_heads=args.reuse_heads, passes=args.passes)
    if args.command == "open":
        from .opening import open_site

        return open_site(args.port, not args.no_browser)
    if args.command == "stop":
        from .opening import stop_sites

        return stop_sites(args.port)
    if args.command == "protocol":
        from .dispatch import submit_protocol

        return submit_protocol(args.go)
    if args.command == "remove":
        from .removal import remove

        return remove(args.model_id, args.go)
    if args.command == "latency":
        from .timing import measure

        if not args.model_id and not args.baselines:
            raise SystemExit("name a model, or give --baselines")
        if args.same_as:
            from .timing import same_as

            return same_as(args.model_id, args.same_as, args.policies)
        return measure(args.model_id, args.baselines, args.folder, args.device, args.policies, args.still_policies)
    if args.command == "status":
        return status()
    return 2


def status() -> int:
    print(f"BENCH_ROOT {config.bench_root()}")
    records = record.all_records()
    print(f"{len(records)} model(s)")
    for rec in records:
        results = config.results_dir() / rec["model_id"]
        done = sorted(p.name for p in results.iterdir() if p.is_dir() and not p.name.startswith(".")) if results.is_dir() else []
        print(f"  {rec['model_id']}: results {', '.join(done) or 'none'}")
    jobs = sorted(config.jobs_dir().glob("*.json")) if config.jobs_dir().is_dir() else []
    for path in jobs:
        job = json.loads(path.read_text())
        print(f"  job {job['job_id']} {job['model_id']} {job['task']}: {job.get('state', 'submitted')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
