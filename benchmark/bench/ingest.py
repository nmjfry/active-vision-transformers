"""bench add: fetch a model folder, check it, record it, and delete the features again."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from . import config, record, validate


def fetch(source: str) -> tuple[Path, bool]:
    """A local path is used in place. host:path is copied to the work folder; the copy is transient."""
    if ":" not in source or Path(source).exists():
        return Path(source), False
    target = config.work_dir() / f"add_{Path(source.split(':', 1)[1]).name}_{os.getpid()}"
    target.mkdir(parents=True, exist_ok=True)
    print(f"copying {source} to {target}", flush=True)
    # Section 1's arrays (up to 1.5 TB) stay where they are: only their index files come, and their headers are read there.
    done = subprocess.run(["rsync", "-a", "--exclude", "*_canvas.npy", "--exclude", "/benchmark/**.npy", "-e", "ssh -a -x -o BatchMode=yes -o ConnectTimeout=25", f"{source.rstrip('/')}/", f"{target}/"])
    if done.returncode:
        shutil.rmtree(target, ignore_errors=True)
        raise SystemExit("copy failed. If the source is on the cluster, your login to it may have expired: log in to it again and try again.")
    return target, True


def remote_headers(source: str) -> dict[str, dict]:
    """The .npy headers of a section 1 folder on the cluster, read there by a short Python script (no array is copied)."""
    host, path = source.split(":", 1)
    reply = subprocess.run(["ssh", "-a", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", host, "python3", "-", path], input=validate.NPY_HEADERS, capture_output=True, text=True)
    if reply.returncode:
        raise SystemExit(f"could not read the array headers on {host}: {reply.stderr.strip()[-300:]}")
    return json.loads(reply.stdout)


def load_stats(folder: Path) -> dict | None:
    """The feature standardisation, for checking exported maps against it (raw, not standardised): a "stats" entry with "mean" and "std"
    in the checkpoint, if there is one. Only tensors are read, no model code runs on this machine, and a checkpoint that cannot be read
    that way, or has no such entry, skips the check. Read only when maps were exported."""
    path = folder / "model" / "checkpoint.pt"
    if not path.exists() or not (folder / "outputs" / "index.csv").exists():
        return None
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        stats = checkpoint.get("stats") if isinstance(checkpoint, dict) else None
        return None if stats is None else {"mean": stats["mean"].numpy().astype(np.float32), "std": stats["std"].numpy().astype(np.float32)}
    except Exception:
        return None


def save_checks(rec: dict, checks: list[validate.Check]) -> Path:
    """What bench add found, kept beside the model's record."""
    path = config.models_dir() / rec["model_id"] / "checks.json"
    path.write_text(json.dumps(validate.checks_json(checks), indent=1, ensure_ascii=False))
    return path


def add(source: str, fields_path: str | None, description: str | None, keep_work: bool = False) -> int:
    folder, transient = fetch(source)
    try:
        fields = record.load_fields(Path(fields_path) if fields_path else None)
        rec = record.build(folder, source, fields, description)
        stats = load_stats(folder)
        if rec["route"] == "extracted":       # SUBMISSION.md section 1
            checks = validate.validate_extracted(folder, rec, remote_headers(source) if transient else validate.array_headers(folder))
        else:
            checks, _ = validate.validate_export(folder, rec, stats)
        print(validate.report(checks), flush=True)
        bad = validate.failed(checks)
        if bad:
            print(f"\n{len(bad)} check(s) failed: no record was made.", file=sys.stderr)
            return 1
        record.save(rec)
        save_checks(rec, checks)
        if fields_path:      # the fields as given, kept with the record (and removed with it), never in the code folder
            shutil.copyfile(fields_path, config.models_dir() / rec["model_id"] / "fields.json")
        print(f"\nregistered {rec['model_id']}")
        print(f"not reported by the model: {', '.join(rec['not_reported']) or 'nothing'}")
        return 0
    finally:
        if transient and not keep_work:
            shutil.rmtree(folder, ignore_errors=True)
