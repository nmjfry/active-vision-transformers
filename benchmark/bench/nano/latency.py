"""bench latency --device nano: a model's latency on the Jetson Nano, written as results/<model>/latency/latency_nano.json (and
latency_nano_still.json at the record's still_passes, as flops_still.json), in the shape of the RTX 5090's latency.json. The model is
exported here (export.py, canvit.py) and its engines built and timed there (run.py). With --baselines, DINOv3-B's one forward at the
baseline rows' sizes that fit in the Nano's memory and the box policies' detector are timed (teacher.py), into
results/latency_baselines_nano.json. Each step keeps its output under the work folder, so a run stopped half way goes on from there."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from .. import config, paths
from ..dispatch import find_record
from . import run


def baseline_file() -> Path:
    return config.results_dir() / "latency_baselines_nano.json"


def tracker_ms() -> float | None:
    """The box policies' detector forward on the Nano (teacher.py), once a frame on the read; None until it is timed."""
    path = baseline_file()
    return json.loads(path.read_text()).get("tracker_ms_per_frame") if path.exists() else None


def exporter(rec: dict) -> str:
    """The export module for the record's code: CanViT's (the released CanViT-B and models built on canvit_pytorch) or avit's."""
    return "bench.nano.canvit" if rec.get("look_kind") == "window" else "bench.nano.export"


def export(rec: dict, folder: Path, work: Path, passes: int | None, only: str = "") -> dict:
    plan = work / "plan.json"
    if plan.exists():
        return json.loads(plan.read_text())
    work.mkdir(parents=True, exist_ok=True)
    (work / "record.json").write_text(json.dumps(rec))
    environment = {**os.environ, "PYTHONPATH": str(config.CODE_ROOT), "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}
    command = [str(Path(config.NANO_EXPORT_PYTHON) / "python"), "-m", exporter(rec), "--record", str(work / "record.json"), "--folder", str(folder), "--out", str(work)]
    if passes:
        command += ["--passes", str(passes)]
    if only:
        command += ["--policies", only]
    with open(work / "export.log", "w") as log:
        done = subprocess.run(command, env=environment, cwd=config.CODE_ROOT, stdout=log, stderr=subprocess.STDOUT)
    if done.returncode != 0 or not plan.exists():
        raise SystemExit(f"the Nano export of {rec['model_id']} failed: see {work / 'export.log'}")
    return json.loads(plan.read_text())


def measure_model(nano: run.Nano, device: dict, rec: dict, folder: Path, only: str = "", still_only: str = "") -> None:
    """The model's latency_nano.json (and latency_nano_still.json); with only (comma-separated look policies), those policies alone,
    added to the file's policies (box policies are video policies, so no still-image passes then)."""
    from .. import policies

    wanted = {p for p in only.split(",") if p}
    variants = [("latency_nano.json", None, "", only)]
    if rec.get("still_passes") and (still_only or not (wanted and wanted <= set(policies.BOXED + policies.MULTI))):
        variants.append(("latency_nano_still.json", int(rec["still_passes"]), "_still", still_only or only))
    for name, passes, suffix, chosen in variants:
        tag = "_" + chosen.replace(",", "_") if chosen else ""
        work = config.work_dir() / "nano" / f"{rec['model_key']}{suffix}{tag}"
        plan = export(rec, folder, work, passes, chosen)
        progress = run.measure(nano, work, f"{rec['model_key']}{suffix}{tag}", work / "progress.json")
        found = run.latency_record(plan, progress, device, tracker_ms())
        out = config.results_dir() / rec["model_id"] / "latency" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        if chosen and out.exists():      # added to the policies timed before
            kept = json.loads(out.read_text())
            kept.setdefault("policies", {}).update(found["policies"])
            kept["policies_added_alone"] = sorted(set(kept.get("policies_added_alone", [])) | set(found["policies"]))
            found = kept
        out.write_text(json.dumps(found, indent=1))
        print(f"latency {rec['model_id']} ({name}): {found['per_look_ms']} ms per look (R-IID), {found['read_ms']} ms per read on the Jetson Nano", flush=True)


def measure(model_id: str | None, baselines: bool, folder: str = "", only: str = "", still_only: str = "") -> int:
    paths.need(nano_host=config.NANO_HOST, nano_export_python=config.NANO_EXPORT_PYTHON)
    from ..timing import model_folder

    nano = run.Nano(config.NANO_HOST)
    device = run.prepare(nano)
    if baselines:
        from . import teacher

        teacher.measure(nano, device)
    if model_id:
        rec = find_record(model_id)
        where, fetched = model_folder(rec, folder)
        try:
            measure_model(nano, device, rec, where, only, still_only)
        finally:
            if fetched is not None:
                shutil.rmtree(fetched, ignore_errors=True)
    return 0
