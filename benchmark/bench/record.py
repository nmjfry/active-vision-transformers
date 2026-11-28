"""The model record: what was trained, when and how, so a result can be paired with its training later. No weights are kept."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import re

from . import config, teachers

# Given by the training side in meta.json or --fields. Unknown keys are rejected, so a stale field cannot pass silently.
GIVEN_FIELDS = {
    "description", "code_commit", "trained_at", "train_data", "train_policies", "train_policy_names", "train_on_video", "train_seed", "memory", "look_kind", "scene_px",
    "scene_filter", "window_px", "fovea_px", "tokens_per_look", "output_grid", "has_cls", "has_canvas", "canvas_layout", "params",
    "gflops_per_look", "gflops_per_read", "readout_included", "labelprop", "entry", "ms_per_look", "train_episode",
    # The backbone whose raw features the model predicts (bench/teachers.py). Absent: DINOv3 ViT-B/16, as before teachers were plural.
    "teacher",
    # "native": in the whole-image tasks the model takes the image at its own aspect, short side scene_px, and gives a cell per
    # scene_px / output_grid px of it (bench/job/adapter.py, Adapter.whole). Absent or "square": the square scene of every model.
    "scene_aspect",
    # A avit model trained with a varying number of canvas updates a look (--loops): the passes each look runs on the
    # still-image tasks (ADE20K, NYUv2, ImageNet), where its folder's checkpoint gives the number it runs on video
    # (bench/job/adapter.py, Adapter.set_passes). Its FLOPs on those tasks are measured at this number (flops_still.json, flops_of).
    "still_passes",
}
REQUIRED_FIELDS = ("scene_px", "output_grid", "look_kind", "tokens_per_look")
STILL_FAMILIES = ("ade", "nyu", "imagenet", "navi", "spair")


def is_still(task: str | None) -> bool:
    """A still-image task (ADE20K, NYUv2, ImageNet, either view; a job's task name or a table's key), as against the video tasks."""
    return bool(task) and task.split("_")[0] in STILL_FAMILIES
TEMPLATE_VALUE = re.compile(r"^<.*>$")


# Models that are run for reference, with a record but no exported folder. Each is one row of the model table, scored exactly as a
# submitted model is; only its heads are its authors' (released_heads, released_probes, head_episode). CanViT-B runs every task but
# ImageNet through the wrapper in reference/canvit_b_released (the model contract around the Hub weights), copied to the cluster by bench run.
REFERENCES = {
    "canvit_b_released": {
        "model_id": "canvit_b_released", "model_key": "canvit_b_released", "name": "released CanViT-B", "label": "released CanViT-B", "step": None, "role": "reference", "has_weights": True,
        "source": "hub:canvit/canvitb16-add-vpe-pretrain-g128px-s512px-in21k-dv3b16-2026-02-02", "teacher": "dinov3_vitb16", "look_kind": "window", "tokens_per_look": 64, "scene_px": 512, "output_grid": 32, "has_cls": True, "memory": "canvas",
        "entry": "canvit_b", "scene_filter": "PIL.BILINEAR", "has_canvas": True, "train_policy_names": ["F-IID", "R-IID"], "train_on_video": False,
        # CanViT's pretraining episodes (canvit_pytorch.pretrain.config: tbptt_chunk_glimpses 2, stop_probability 0.5, rollout_policies).
        "train_episode": {"kind": "chunks", "chunk": 2, "stop": 0.5, "policies": ["F-IID", "R-IID"]},
        # A baseline's heads are its authors': the released ones where they exist, otherwise trained as the authors train theirs. CanViT
        # releases its ADE20K canvas probes and its ImageNet-1k head (its CLS readout fused with DINOv3's classifier, paper App. D.4);
        # it trains a probe on the canvas with a LayerNorm, on 10 R-IID glimpses, selected on the last canvas of F-IID episodes (App. D.3,
        # canvit_pytorch.specialize.ade20k), which the NYUv2 head follows with the task's own head and schedule.
        "released_heads": {"ade": "released canvas probe", "ade_square": "released canvas probe", "imagenet": "released readout with the teacher's classifier",
                           "imagenet_whole": "released readout with the teacher's classifier"},
        "released_probes": {"ade": "canvit/probe-ade20k-40k-s512-c32-in21k", "ade_square": "canvit/probe-ade20k-40k-s512-c32-in21k"},
        # What its EG-C2F reads (policies.EntropyGuidedC2F): the released ADE20K probe of its 32 x 32 canvas, as the paper's EG-C2F and
        # canvit_pytorch's evaluate (--episode.policy entropy_coarse_to_fine) read the probe of the canvas grid they run.
        "look_guide": {"policy": "EG-C2F", "probe": "canvit/probe-ade20k-40k-s512-c32-in21k",
                       "source": "CanViT (Berreby et al., NeurIPS 2026) App. D.1; github.com/m2b3/CanViT canvit_pytorch/policies/entropy.py"},
        "head_episode": {"kind": "fixed", "glimpses": 10, "train": "R-IID", "select": "F-IID", "source": "canvas", "layer_norm": True},
        "wrapper": "reference/canvit_b_released",
    },
}


def cost_of(entry: dict | None, looks: float, policy: str | None = None) -> float | None:
    """The cost of one scored output after `looks` looks (a frame of K, or an image after n): looks x per_look + read. A MULTI policy
    whose looks were measured per fixation count (by_count: the cost of a look of F fixations over F) is charged each of its looks at
    its own count instead, the looks of policies.fixation_groups, as a look of 1 fixation of a tiling costs more per fixation than one of
    4."""
    if entry is None:
        return None
    from . import policies

    by = entry.get("by_count")
    if by and policy in policies.MULTI and float(looks).is_integer():
        sizes = [g.stop - g.start for g in policies.fixation_groups(int(looks))]
        if all(str(n) in by for n in sizes):
            return sum(n * by[str(n)] for n in sizes) + entry.get("read", 0.0)
    return looks * entry["per_look"] + entry.get("read", 0.0)


def flops_of(model_id: str, policy: str | None = None, task: str | None = None) -> dict | None:
    """GFLOPs per look and per read: measured by the flops task (results/<model>/flops/flops.json; a look at the given look policy's
    average when the task measured it per policy), else declared by the submission (gflops_per_look, gflops_per_read; for the feature route,
    which hands over no code), else the reference table (flops.json). On a still-image task, a model with still_passes is charged its
    measurement at that number of passes (flops_still.json)."""
    measured = config.results_dir() / model_id / "flops" / "flops.json"
    still = measured.with_name("flops_still.json")
    if is_still(task) and still.exists():
        measured = still
    if measured.exists():
        found = json.loads(measured.read_text())
        entry = (found.get("policies") or {}).get(policy)
        if entry is None and policy is not None:
            from . import policies

            if policy in policies.MULTI:      # a look of several fixations has no stand-in among single looks: measured or nothing
                return None
        entry = entry or found
        return {"per_look": entry["per_look"], "read": entry["read"], "source": "measured",
                **({"by_count": entry["per_fixation_by_count"]} if entry.get("per_fixation_by_count") else {})}
    path = config.models_dir() / model_id / "model.json"
    rec = json.loads(path.read_text()) if path.exists() else REFERENCES.get(model_id, {})
    if rec.get("gflops_per_look"):
        read = 0.0 if rec.get("readout_included") else float(rec.get("gflops_per_read") or 0.0)
        return {"per_look": float(rec["gflops_per_look"]), "read": read, "source": "declared"}
    table = config.CODE_ROOT / "flops.json"
    entry = json.loads(table.read_text())["glimpse_models"].get(model_id) if table.exists() else None
    return {"per_look": entry["per_look"], "read": entry.get("read", 0.0), "source": "reference table"} if entry else None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tree(folder: Path, pattern: str = "*.py") -> str:
    digest = hashlib.sha256()
    for path in sorted(folder.rglob(pattern)):
        if "__pycache__" in path.parts:
            continue
        digest.update(str(path.relative_to(folder)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def setting_id(args: dict) -> str:
    """Runs that differ only in seed or name count as seeds of one setting."""
    kept = {k: v for k, v in args.items() if k not in {"seed", "name"}}
    return hashlib.sha256(json.dumps(kept, sort_keys=True).encode()).hexdigest()[:12]


def load_fields(path: Path | None) -> dict:
    if path is None:
        return {}
    fields = json.loads(Path(path).read_text())
    unknown = set(fields) - GIVEN_FIELDS
    if unknown:
        raise SystemExit(f"unknown fields in {path}: {sorted(unknown)}")
    if "teacher" in fields:
        teachers.get(fields["teacher"])      # stops on a teacher this benchmark does not have
    return fields


def build(folder: Path, source: str, fields: dict, description: str | None = None) -> dict:
    """The record of the model folder. Hashes come from the files, everything else from meta.json and fields."""
    meta = json.loads((folder / "outputs" / "meta.json").read_text())
    given = {k: meta[k] for k in GIVEN_FIELDS if k in meta} | fields
    bad = [k for k, v in given.items() if isinstance(v, str) and TEMPLATE_VALUE.match(v)]
    if bad:
        raise SystemExit(f"template values left in: {bad}")
    missing = [k for k in REQUIRED_FIELDS if given.get(k) is None]
    if missing:
        raise SystemExit(f"required fields missing: {missing}. Give them in meta.json or --fields (SUBMISSION.md).")
    checkpoint = folder / "model" / "checkpoint.pt"
    has_weights = checkpoint.exists()
    # SUBMISSION.md section 1: no model, the submitter's arrays under benchmark/ (route "extracted"); section 2: the model (route "model").
    extracted = not has_weights and (folder / "benchmark").is_dir()
    if has_weights:
        sha = sha256_file(checkpoint)
    else:      # no weights: the declared hash, else a hash of what was handed over instead (section 1's indexes, or exported maps)
        indexes = sorted((folder / "benchmark").glob("*/*/index.csv")) if extracted else []
        exported = folder / "outputs" / "index.csv"
        fallback = (hashlib.sha256(b"".join(sha256_file(p).encode() for p in indexes)).hexdigest() if indexes
                    else sha256_file(exported) if exported.exists() else None)
        sha = given.get("checkpoint_sha256") or fallback
        if sha is None:
            raise SystemExit("nothing to identify the model by: no model/checkpoint.pt (SUBMISSION.md section 2), no benchmark/ arrays (section 1) "
                             "and no checkpoint_sha256 in meta.json")
    run, step = meta["run"], int(meta["step"])
    args = meta.get("args") or {}
    trained_at, trained_source = given.get("trained_at"), "given"
    if trained_at is None and has_weights:
        trained_at = dt.datetime.fromtimestamp(checkpoint.stat().st_mtime, dt.timezone.utc).isoformat(timespec="seconds")
        trained_source = "file time of the exported checkpoint"
    record = {k: given.get(k) for k in sorted(GIVEN_FIELDS)}
    record["teacher"] = teachers.get(given.get("teacher")).id      # named in full, the default included; an unknown one stops here
    record.update(
        model_id=f"{run}@{step}~{sha[:8]}",
        model_key=re.sub(r"[^A-Za-z0-9_]", "_", f"{run}_{step}"),
        name=run,
        step=step,
        role="model",
        route="extracted" if extracted else "model",
        source=source,
        has_weights=has_weights,
        checkpoint_sha256=sha if has_weights else given.get("checkpoint_sha256"),
        code_sha256=sha256_tree(folder / "code") if (folder / "code").is_dir() else None,
        readme_sha256=sha256_file(folder / "README.md") if (folder / "README.md").exists() else None,
        trained_at=trained_at,
        trained_at_source=trained_source if trained_at else None,
        train_args=args,
        train_seed=given.get("train_seed", args.get("seed")),
        setting_id=setting_id(args) if args else None,
        feature_space=meta.get("feature_space"),
        canvas_layout=given.get("canvas_layout") or meta.get("canvas_layout"),
        added_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    )
    if description is not None:
        record["description"] = description
    record["not_reported"] = sorted(k for k in ("trained_at", "code_commit", "train_data", "train_policies", "train_seed") if record.get(k) is None)
    return record


def save(record: dict) -> Path:
    path = config.models_dir() / record["model_id"] / "model.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    temporary.replace(path)
    return path


def all_records() -> list[dict]:
    root = config.models_dir()
    if not root.is_dir():
        return []
    return [json.loads(p.read_text()) for p in sorted(root.glob("*/model.json"))]
