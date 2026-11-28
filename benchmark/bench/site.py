"""The page data: models, registration checks, and one table per task where models and baselines sit side by side.

Comparison is never blocked by differing conditions. Each row says what differs from the task's protocol; an interval and bold
are reserved for pairs measured under the same conditions (bench.js)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np

from . import config, information, policies, record, viewer_data, teachers

MIN_PAIR_ITEMS = 10
BOOTSTRAP_DRAWS = 4000


def baselines() -> dict:
    return json.loads((config.CODE_ROOT / "baselines.json").read_text())


# The scene each task's protocol scores lives with the viewer, which leaves out results outside the protocol too.
SQUARE, SQUASH, NATIVE, PROTOCOL_SCENE = viewer_data.SQUARE, viewer_data.SQUASH, viewer_data.NATIVE, viewer_data.PROTOCOL_SCENE
SCENE_WORDS = {SQUARE: "centre square", SQUASH: "512² squash", NATIVE: "whole image at its own aspect"}
MEASURED_ON = {SQUARE: "on the centre square", SQUASH: "on the 512² squash", NATIVE: "on the whole image at its own aspect"}


# DINOv3 App. D.6 trains each of its 18 learning-rate and weight-decay settings for 20 epochs; this system compares them after 2 and
# continues the best to 20, to save compute (kept). Every SSv2 probe row says so.
SSV2_SWEEP_NOTE = "probe settings compared after 2 of 20 epochs (the paper trains all 18 for 20)"


# The Resolution toggle (bench.js): the models run at one resolution are shown and compared among themselves. 720: run on
# 720 px scenes (a 720 px run's 45 x 45 maps averaged to 32 x 32, "_at720", and the native-aspect full-frame model, short side 720). 512:
# every other model: 512 px scenes with a 32 x 32 canvas, and the 1280 px model, whose 32 x 32 cells are DINOv3's features at 512 px.
# Baselines, teacher rows and reference models (the released CanViT-B) show at every resolution.
RESOLUTIONS = {512: "512 px", 720: "720 px"}


def resolution_of(rec: dict) -> int:
    return 720 if int(rec.get("scene_px") or 512) == 720 else 512


# The Teacher dropdown (bench.js): one teacher's models (bench/teachers.py) and that teacher's baselines, every other teacher's rows left
# out of the tables, graphs and legends altogether, not merely unticked: a model's ceiling is its teacher, so a row of
# another teacher is no valid comparison. A model goes by its record's teacher, the released CanViT-B (DINOv3-B's student) included. A
# baseline row names its teacher in "teacher": baselines.json tags DINOv3 itself at any size and CanViT-B, and measured_rows gives each
# {teacher} row its own; a row without one (SAM 2.1, AdaGlimpse, mask copy, ...) belongs to no teacher and shows in every group. The CanViT
# paper's curves (baselines.json "curves", the flops_curves series) are CanViT-B's, so CURVES_TEACHER's.
CURVES_TEACHER = teachers.DINOV3_VITB16.id


def teacher_groups(models: list[dict]) -> dict[str, dict]:
    """The dropdown's choices, in the registry's order (the default first): the default teacher and every teacher with a model."""
    present = {m["teacher"] for m in models}
    return {t.id: {"label": t.label, "name": t.name} for t in teachers.TEACHERS.values() if t.id == teachers.DEFAULT or t.id in present}


def conditions(row: dict, model: dict, task: str | None = None) -> str:
    """What differs from the protocol for one model row, in words."""
    notes = []
    spec = teachers.of(model)
    if spec.id != teachers.DEFAULT:      # its outputs, heads and teacher rows are its own teacher's (bench/teachers.py)
        notes.append(f"teacher {spec.label}: its features, heads and teacher rows")
    wanted, measured = PROTOCOL_SCENE.get(task or ""), row.get("scene") or SQUASH
    if measured == NATIVE and wanted == SQUASH:          # a native-aspect model: its own way to see the whole image (viewer_data.NATIVE)
        notes.append(f"the whole image at its own aspect, not squashed: short side {model.get('scene_px')} px, a cell per "
                     f"{int(model.get('scene_px') or 0) // max(int(model.get('output_grid') or 1), 1)} px; the teacher on the same scene")
    elif wanted and measured != wanted:
        notes.append(f"measured {MEASURED_ON[measured]} (the protocol: {SCENE_WORDS[wanted]}), replaced when the new run ends")
    if row.get("passes"):      # a avit model trained with a varying number of canvas updates a look (record still_passes)
        notes.append(f"{row['passes']} canvas update{'s' if row['passes'] != 1 else ''} a look on still images (the model's still_passes); "
                     "on video the number its checkpoint gives")
    if row.get("own_setting"):
        notes.append("the propagation setting the model used, shown beside the row of the DINOv3 default setting")
    if (task or "").startswith("ssv2") and "attentive probe" in (row.get("head") or ""):
        notes.append(SSV2_SWEEP_NOTE)
    if model.get("look_kind") == "fixation" and row.get("policy"):
        notes.append("positions only (no window size)")
    guide = row.get("look_guide") or {}
    if guide.get("probe"):      # policies.GUIDED: each look chosen from the model's canvas through a probe
        notes.append(f"each look chosen from the entropy of {guide['probe']} on the canvas, its cost counted")
    tracker = row.get("tracker") or {}
    if tracker.get("detector"):      # policies.BOXED: looks around a detector-tracker's boxes
        notes.append(f"looks around {'YOLO' + tracker['detector'].removesuffix('.pt')[4:] if tracker['detector'].startswith('yolo') else tracker['detector']} + ByteTrack boxes, {tracker.get('gflops_per_frame')} GFLOPs a frame counted")
        if row.get("policy") == "Obj-MOV":
            notes.append("the object that moves most known from the ground truth (oracle)")
    multi = row.get("multi_fixation") or {}
    if multi.get("case"):      # policies.MULTI: several fixations a look, one token set
        tiled = (model.get("train_args") or {}).get("tile")
        notes.append(f"{'an image' if row.get('still_boxes') else 'a frame'}'s fixations in looks of up to {multi.get('per_look')} fixations, each one look ({'separate patterns' if multi['case'] == 'separate' else multi['case'] + ' tiling'}), "
                     + ("on a model fine-tuned with looks of several fixations" if tiled else "on a model trained with one fixation a look (no training for it)"))
    boxes = row.get("still_boxes") or {}
    if boxes.get("detector"):      # MULTI on a still image: around a detector's boxes of the image (bench/job/still_looks.py)
        notes.append(f"fixations around {'YOLO' + boxes['detector'].removesuffix('.pt')[4:] if boxes['detector'].startswith('yolo') else boxes['detector']} boxes of the image "
                     f"(every detection an object, {boxes.get('mean_objects')} an image on average; U-IID places where it finds none), its GFLOPs counted")
    trained = model.get("train_policy_names")
    if row.get("policy") and trained is not None and row["policy"] not in trained:
        notes.append(f"not trained with {row['policy']} sequences")
    if row.get("state") == "keep" and model.get("train_on_video") is False:
        notes.append("not trained on consecutive frames")
    if row.get("n_items") and row.get("n_expected") and row["n_items"] < row["n_expected"]:
        teacher = row.get("teacher_same_samples")
        notes.append(f"partial sample {row['n_items']}/{row['n_expected']}" + (f", teacher on the same samples {teacher:.1f}" if teacher is not None else ""))
    if row.get("views", 1) > 1:
        notes.append(f"mean of {row['views']} random orders, range {row['spread']:.1f}")
    if not model.get("has_weights"):
        notes.append("no weights, self-declared")
    for name, (bad, total) in (row.get("check_failures") or {}).items():
        notes.append(f"check failed {name} {bad}/{total}")
    return ", ".join(notes) or "none"


def video_parts(result: dict) -> dict[str, tuple[float, int]]:
    """Per video with a scored object: the sum of its objects' J&F (0-100) and how many there are. The table's score is the sum over
    videos over the count over videos (every object weighs the same, as DAVIS scores); a video without objects adds nothing."""
    if "item_parts" in result:      # a task that gives each video's part itself (bench/job/points.py: each video's measure, weight 1)
        return {video: (float(part[0]), int(part[1])) for video, part in result["item_parts"].items()}
    parts = {}
    for video, item in (result.get("videos") or {}).items():
        objects = list(item["objects"].values())
        if objects:
            parts[video] = (50 * sum(o["j"] + o["f"] for o in objects), len(objects))
    return parts


def check_failures(results: list[dict], raw_floor: float | None = None) -> dict[str, tuple[int, int]]:
    """Checks the job ran on its outputs in memory: for each check that failed, on how many of its videos. raw_floor: the model's
    teacher's floor (teachers.Teacher.raw_floor), against which raw_space is judged from the cosines the job kept."""
    from .job.checks import verdict

    counts: dict[str, list[int]] = {}
    for result in results:
        for name, per_video in (result.get("checks") or {}).items():
            verdicts = [verdict(name, item, result.get("budget"), raw_floor) for item in per_video.values()]
            verdicts = [v for v in verdicts if v is not None]
            if verdicts:
                found = counts.setdefault(name, [0, 0])
                found[0] += sum(not v for v in verdicts)
                found[1] += len(verdicts)
    return {name: (bad, total) for name, (bad, total) in counts.items() if bad}


# How long each trained head's protocol trains it, and the file in the task's results folder that says how long a job did (bench/job/probe.py,
# depth.py, action.py). A small run trains briefly to check that training works; its score must not read as the protocol's. The ADE
# teacher head is fixed and the NYU teacher head comes from the shared store, so neither is listed.
HEAD_TRAINING = {"canvas probe": ("canvas_probe.json", "steps", 40000, "step"), "per-model head": ("depth_heads.json", "steps", 38400, "step"),
                 "teacher attentive probe": ("attentive_probe.json", "epochs", 20, "epoch"), "model attentive probe": ("attentive_probe_own.json", "epochs", 20, "epoch")}


SSV2_UPDATE_VIDEOS = 152022     # the protocol's SSv2 probes learn from 90% of the 168,913 training videos (job/action.py)


def short_training(folder: Path, head: str | None) -> str | None:
    """'head trained for 200 steps (protocol 40,000)' when the job trained this head for less than the protocol, else None. An SSv2
    probe must also have learnt from every training video the protocol uses."""
    spec = HEAD_TRAINING.get(head or "")
    if not spec:
        return None
    if not (folder / spec[0]).exists():
        return "no record of the head's training"
    trained = json.loads((folder / spec[0]).read_text())
    done = trained.get(spec[1])
    if isinstance(done, int) and done < spec[2]:
        return f"head trained for {done:,} {spec[3]}s (protocol {spec[2]:,})"
    videos = trained.get("update_videos")
    if spec[0].startswith("attentive_probe") and isinstance(videos, int) and videos < SSV2_UPDATE_VIDEOS:
        return f"probe trained on {videos:,} videos (protocol {SSV2_UPDATE_VIDEOS:,})"
    return None


# Why a row lies outside the current protocol (viewer_data.off_protocol), in the row's conditions. Each such row is replaced when its rerun ends.
OFF_PROTOCOL_NOTES = {
    "scene": "measured on another scene than the protocol's",
    "tracking rule": "measured before each object was given at the first frame it occupies a cell of the 32 x 32 grid",
    "model scene": "the model's SSv2 frames were enlarged from the teacher's 256² frames (the protocol: resized once from the decoded frame)",
    "probe view": "probe trained on the other view's crops (the protocol: each view its own probe)",
    "stretched crops": "probe trained on crops stretched to aspect 3:4 to 4:3 (the protocol: square crops)",
    "teacher head": "read through the teacher's head (the protocol: a head trained on the model's own output)",
    "head episode": "head trained on other episodes than the model's own training episodes (the protocol: its glimpse count and look policy)",
    "head input": "head trained on crops enlarged from 512 or 416 px (the protocol: crops resized once from the original to the model's scene)",
    "no head record": "no record of the head's training",
    "teacher input": "the teacher read the model's scene shrunk to 512 px, so its score depended on the model (the protocol: the frame's centre square on its own)",
}


def model_rows(records: list[dict]) -> dict[str, list[dict]]:
    """results/<model_id>/<task>/<row>/result.json -> table rows per task. Rows that differ only in the random sequence become one."""
    grouped: dict[tuple, list] = {}
    for rec in records:
        root = config.results_dir() / rec["model_id"]
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*/*/result.json")):
            result = json.loads(path.read_text())
            if "task" not in result:
                continue
            result["_folder"], result["_root"] = path.parent.name, path.parent.parent
            grouped.setdefault((result["task"], rec["model_id"], result.get("policy"), result.get("budget"), result.get("state"), result.get("head")), []).append((rec, result))
    rows: dict[str, list[dict]] = {}
    for (task, *_), members in grouped.items():
        rec, first = members[0]
        values = [result["value"] for _, result in members]
        per_video: dict[str, list[tuple[float, int]]] = {}
        for _, result in members:
            for video, part in video_parts(result).items():
                per_video.setdefault(video, []).append(part)
        row = {
            "label": rec["name"], "model_id": rec["model_id"], "step": rec["step"], "kind": "model", "value": float(np.mean(values)), "policy": first.get("policy"),
            "budget": first.get("budget"), "state": first.get("state"), "head": first.get("head"), "n_items": first.get("n_items"), "n_expected": first.get("n_expected"),
            "curve": first.get("curve"), "source": "this system", "trained_at": rec.get("trained_at"), "views": len(members), "spread": float(max(values) - min(values)),
            "teacher_same_samples": first.get("teacher_same_samples"), "teacher": teachers.of(rec).id, "own_setting": bool(first.get("own_setting")), "scene": first.get("scene"), "ms_per_look": float(np.mean([result.get("ms_per_look", 0.0) for _, result in members])),
            "per_video": {video: (float(np.mean([f[0] for f in found])), found[0][1]) for video, found in per_video.items()}, "check_failures": check_failures([result for _, result in members], teachers.of(rec).raw_floor),
            # the output's cosine with DINOv3-B's features (job results), for the cosine graph
            "cosine": float(np.mean([result["cosine"] for _, result in members])) if all(result.get("cosine") is not None for _, result in members) else None,
            "cosine_curve": first.get("cosine_curve"),
            # its standardised MSE against them (job results, bench/job/mse.py), for the MSE graph
            "mse": float(np.mean([result["mse"] for _, result in members])) if all(result.get("mse") is not None for _, result in members) else None,
            "mse_curve": first.get("mse_curve"),
            # what a guided or box policy reads beside the model (policies.GUIDED, policies.BOXED), named in the conditions
            "look_guide": first.get("look_guide"), "tracker": first.get("tracker"), "multi_fixation": first.get("multi_fixation"),
            "passes": first.get("passes"),      # canvas updates a look when not the checkpoint's (bench/job/run.py --passes)
        }
        row["conditions"] = conditions(row, rec, task)
        short = short_training(first["_root"], first.get("head"))
        why = viewer_data.off_protocol(task, first["_root"], first)
        if why is not None:      # every row a table or the viewer shows follows its task's current protocol
            continue
        notes = [short]
        if first.get("n_scored_videos") is not None or task in viewer_data.TRACKING_RULE_TASKS + ("davis_whole", "mose_whole"):
            scored_videos = first.get("n_scored_videos", sum(1 for video in (first.get("videos") or {}).values() if video.get("objects")))
            scored_objects = first.get("n_scored_objects", sum(len(video.get("objects") or {}) for video in (first.get("videos") or {}).values()))
            row["scored"] = {"videos": scored_videos, "objects": scored_objects}
            notes.append(f"{scored_videos} of {first.get('n_items')} videos and {scored_objects} objects scored")
        for note in filter(None, notes):
            row["conditions"] = f"{row['conditions']}, {note}" if row["conditions"] != "none" else note
        # Measured under a rule the user has since replaced (another scene, stretched training crops), on part of the samples, or with a
        # head trained shorter than the protocol: such a row is never a headline score (headline_ready).
        row["off_protocol"] = why is not None
        row["partial"] = bool(row.get("n_items") and row.get("n_expected") and row["n_items"] < row["n_expected"])
        row["short_head"] = short is not None
        folder = viewer_data.row_folder(first["_folder"])
        if (first["_root"] / folder / "page").is_dir():
            row["viewer_url"] = viewer_data.viewer_url(task, rec["model_key"], viewer_data.safe(folder))
        rows.setdefault(task, []).append(row)
    return rows


def pair_difference(a: dict[str, tuple[float, int]], b: dict[str, tuple[float, int]]) -> dict | None:
    """a minus b on the videos both scored, as the table scores: J&F summed over objects, over the objects (video_parts). The 95%
    interval resamples whole videos (a video's objects move together) and recomputes that same statistic; too few videos give the
    difference alone (an earlier version: it averaged per-video means and counted videos without objects as a difference of 0)."""
    common = sorted(set(a) & set(b))
    if not common:
        return None
    sa, na = np.array([a[v][0] for v in common]), np.array([a[v][1] for v in common], dtype=float)
    sb, nb = np.array([b[v][0] for v in common]), np.array([b[v][1] for v in common], dtype=float)
    found = {"delta": float(sa.sum() / na.sum() - sb.sum() / nb.sum()), "n": len(common), "objects": int(na.sum())}
    if len(common) >= MIN_PAIR_ITEMS:
        picks = np.random.default_rng(0).integers(0, len(common), (BOOTSTRAP_DRAWS, len(common)))
        draws = sa[picks].sum(1) / na[picks].sum(1) - sb[picks].sum(1) / nb[picks].sum(1)
        found["low"], found["high"] = (float(v) for v in np.percentile(draws, [2.5, 97.5]))
    return found


def same_condition_pairs(rows: list[dict]) -> list[dict]:
    """Only these carry an interval: keep against reset of one row, and two models on one row. Both saw the same looks on the same videos,
    under the task's current protocol and on every sample (headline_ready), so rows of a superseded rule never pair."""
    pairs = []
    measured = [r for r in rows if r.get("per_video") and headline_ready(r)]
    by_state: dict[tuple, dict] = {}
    for r in measured:
        by_state.setdefault((r["model_id"], r["policy"], r["budget"], r["head"]), {})[r["state"]] = r
    for (_, policy, budget, _), states in by_state.items():
        if "keep" in states and "reset" in states:
            found = pair_difference(states["keep"]["per_video"], states["reset"]["per_video"])
            if found:
                setting = ", the propagation setting the model used" if states["keep"].get("own_setting") else ""
                pairs.append({"name": f"{states['keep']['label']}: keep − reset", "row": f"{policy} {budget}{setting}", "models": [states["keep"]["model_id"]], **found})
    by_row: dict[tuple, list] = {}
    for r in measured:
        by_row.setdefault((r["policy"], r["budget"], r["state"], r["head"]), []).append(r)
    for (policy, budget, state, _), members in by_row.items():
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                found = pair_difference(a["per_video"], b["per_video"])
                if found:
                    pairs.append({"name": f"{a['label']} − {b['label']}", "row": f"{policy} {budget} {state}", "models": [a["model_id"], b["model_id"]], **found})
    return pairs


# Tasks that score through a trained head: the head trained on the model's own output (viewer_data.PROTOCOL_HEADS), the only one shown.
HEAD_TASKS = ("ade", "ade_square", "nyu", "nyu_whole", "ssv2", "ssv2_whole")


# Checks whose failure means the output itself is wrong (job/checks.py): frame 0 must match exactly between keep and reset, and outputs
# must be raw features. The others (reset_alignment, look_alignment) are heuristics: shown beside the row, never blocking it.
BLOCKING_CHECKS = ("first_frames_equal", "raw_space")


def headline_ready(row: dict) -> bool:
    """A headline score comes from a full run under the task's current protocol: every sample, the current scene and
    training crops, and the head trained for the protocol's full length, with no blocking check failed, by a policy that reads no ground
    truth beyond what the task gives (policies.ORACLE). Other rows stay in the task table, never in the overview."""
    failed = row.get("check_failures") or {}
    if row.get("policy") in policies.ORACLE:      # it reads the ground truth beyond what the task gives
        return False
    return not (row.get("off_protocol") or row.get("partial") or row.get("short_head") or any(name in failed for name in BLOCKING_CHECKS))


def mark_roles(rows: dict[str, list[dict]], records: list[dict], base: dict) -> None:
    """Per model and task the table shows two rows: the best score, and the row of the policy the model was trained with (then the best
    score, as the viewer opens). Both are picked among the headline-ready rows (headline_ready). With no ready row, the best other row
    (partial samples or a short head) shows in the task table as held_back and the overview cell stays empty. Rows scored with the model's own propagation setting are not picked. Every
    other row stays an option of the dropdowns on the shown rows. The rows the best is picked among are marked "headline": the overview's
    compute budget picks among the same rows (budget_points)."""
    trained_of = {rec["model_id"]: set(rec.get("train_policy_names") or []) for rec in records}
    for key, found in rows.items():
        sign = 1 if base["tasks"][key]["higher_better"] else -1
        by_model: dict[str, list[dict]] = {}
        for row in found:
            row["roles"], row["stand_in"], row["headline"] = [], False, False
            by_model.setdefault(row["model_id"], []).append(row)
        for model_id, mine in by_model.items():
            usable = [r for r in mine if not r.get("own_setting")] or mine
            ready = [r for r in usable if headline_ready(r)]
            if not ready:
                max(usable, key=lambda r: sign * r["value"])["roles"].append("held_back")
                continue
            for row in ready:
                row["headline"] = True
            usable = ready
            pool = usable
            stand_in = False
            picks = [max(pool, key=lambda r: sign * r["value"])]
            picks[0]["roles"].append("best")
            trained = [r for r in pool if r.get("policy") in trained_of.get(model_id, set())]
            if trained:
                picks.append(max(trained, key=lambda r: sign * r["value"]))
                picks[-1]["roles"].append("trained")
            for row in picks:
                row["stand_in"] = stand_in


def measured_rows(key: str, rows: list[dict], model_rows_of_task: list[dict]) -> list[dict]:
    """Baseline rows whose value this system measured (no squashed baselines in a square table). from_result: a
    reference model's result folder, {"model_id", "folder", "results": task folder}; from_teacher: the teacher on the same samples
    as the full model rows, {"own_setting": bool, "except": [teacher ids]}: one row for each teacher (bench/teachers.py) of the task's model
    rows, valued from those models' rows only, its "{teacher}" text filled in; "except" names teachers whose value is a row of its own.
    A row whose run has not finished yet is left out."""
    out = []
    for row in rows:
        row = dict(row)
        found = row.pop("from_result", None)
        if found:
            path = config.results_dir() / found["model_id"] / found.get("results", key) / found["folder"] / "result.json"
            if not path.exists():
                continue
            result = json.loads(path.read_text())
            # The same gate as a model's rows: every sample, and the task's current protocol (scene, tracking rule, heads, SSv2 frames).
            if result.get("n_items") != result.get("n_expected") or viewer_data.off_protocol(found.get("results", key), path.parent.parent, result):
                continue
            row.update(value=float(result["value"]), curve=result.get("curve"), n_items=result.get("n_items"), n_expected=result.get("n_expected"))
            if (path.parent / "page").is_dir():
                row["viewer_url"] = viewer_data.viewer_url(found.get("results", key), found["model_id"], viewer_data.safe(found["folder"]))
        teacher = row.pop("from_teacher", None)
        if teacher is not None:
            for spec in teachers.TEACHERS.values():      # one row per teacher, from its own models' rows
                if spec.id in teacher.get("except", []):
                    continue
                values = [r["teacher_same_samples"] for r in model_rows_of_task if r.get("teacher_same_samples") is not None and r.get("n_items") == r.get("n_expected")
                          and bool(r.get("own_setting")) == teacher.get("own_setting", False) and not r.get("off_protocol") and (r.get("teacher") or teachers.DEFAULT) == spec.id]
                if values:
                    out.append({**row, "label": teachers.label(row["label"], spec), "value": float(values[0]), "teacher": spec.id,
                                "flops": {k: teachers.label(v, spec) for k, v in (row.get("flops") or {}).items()}})
            continue
        out.append(row)
    return out


# FLOPs (results/<model>/flops/flops.json for models, flops.json for baselines): the metric-FLOPs chart above each task table. A model's cost per scored output is its looks
# and one read: an image after n glimpses, a frame after K looks, an SSv2 video of 16 frames. Heads and flip averaging are left out.
VIDEO_FRAMES = {"ssv2": 16, "ssv2_whole": 16}
TRACKING = ("davis", "davis_whole", "ytvos", "ytvos_whole", "mose", "mose_whole", "tapvid", "tapvid_whole")      # rows along K a frame


def flops_table() -> dict:
    path = config.CODE_ROOT / "flops.json"
    return json.loads(path.read_text()) if path.exists() else {"glimpse_models": {}, "one_pass": {}}


def look_entry(costs: dict, model: str, policy: str | None = None, task: str | None = None) -> dict | None:
    """A model's own measurement (or declaration) first, a look at the row's look policy where measured per policy, and on a still-image
    task at the model's still_passes; flops.json holds the baselines' (record.flops_of)."""
    return record.flops_of(model, policy, task) or costs["glimpse_models"].get(model)


def look_cost(costs: dict, model: str, looks: float, policy: str | None = None, task: str | None = None) -> float | None:
    return record.cost_of(look_entry(costs, model, policy, task), looks, policy)


def budget_looks(row: dict) -> int | None:
    budget = str(row.get("budget") or "")
    return int(budget[2:]) if budget.startswith("K=") else None


# Policies whose K=1 is another policy's K=1, the same looks: (base policy, why). EG-C2F's first look of a frame is C2F's whole scene
# (policies.EntropyGuidedC2F). A multi-fixation box policy's one fixation is the box centre of the frame's first object, whatever its
# layout places after the box centres (policies.box_layout), so the MFS and MFO layouts take MF's K=1 of the same case (Obj-Overlap
# Obj-MF-Overlap's, Obj-Tile Obj-MF-Tile's); only on a set whose tracker boxes have a box on every frame, as a frame without one draws U-IID
# places from the policy's own seed.
FIRST_LOOK_OF = {"EG-C2F": ("C2F", "EG-C2F's first look of a frame is C2F's first look"),
                 **{policies.multi_name(layout, case): (policies.multi_name("MF", case),
                                                        f"{policies.multi_name(layout, case)}'s K=1 is one fixation on a box centre, as {policies.multi_name('MF', case)}'s")
                    for case in policies.MULTI_CASES for layout in policies.MULTI_LAYOUTS if layout != "MF"}}


def boxes_on_every_frame(key: str) -> bool:
    """Whether the task's tracker boxes (information.tracker_boxes) have a box on every frame of every video."""
    found = information.tracker_boxes(key)
    return found is not None and all(any(t < len(b) and b[t] is not None for b in entry["boxes"].values())
                                     for entry in found["videos"].values() for t in range(entry["frames"]))


def first_look_rows(rows: list[dict], key: str | None = None) -> list[dict]:
    """Rows a policy has only through its base policy (FIRST_LOOK_OF): where a model has the policy's rows in a state, head and own
    setting but no K=1 among them, a copy of the base policy's K=1 row under the policy's name, marked same_look_as (and charged as the
    base policy's look, same_look_policy), so the table's options and the graphs' series reach K=1 without running the same looks again.
    A multi-fixation box policy gets its copy only on a task whose tracker boxes have a box on every frame (boxes_on_every_frame). The
    copy is never a pick of the table or the overview (no roles, not headline, no budget readings) and is not in the pairs; build adds
    it after those are made."""
    out = []
    every_frame = None
    for guided, (base, why) in FIRST_LOOK_OF.items():
        if guided in policies.MULTI:
            every_frame = (key is not None and boxes_on_every_frame(key)) if every_frame is None else every_frame
            if not every_frame:
                continue
        settings = {(r["model_id"], r["state"], r["head"], r.get("own_setting")) for r in rows if r.get("policy") == guided and budget_looks(r)}
        have = {(r["model_id"], r["state"], r["head"], r.get("own_setting")) for r in rows if r.get("policy") == guided and budget_looks(r) == 1}
        for row in rows:
            setting = (row["model_id"], row["state"], row["head"], row.get("own_setting"))
            if row.get("policy") == base and budget_looks(row) == 1 and setting in settings - have:
                copy = {k: v for k, v in row.items() if k not in ("series", "budget_points")}
                note = f"the {base} K=1 measurement ({why})"
                copy.update(policy=guided, same_look_as=f"{base} K=1", same_look_policy=base, roles=[], headline=False, stand_in=False, is_reference=False,
                            conditions=f"{row['conditions']}; {note}" if row.get("conditions") and row["conditions"] != "none" else note)
                out.append(copy)
    return out


def look_policy(row: dict) -> str | None:
    """The policy whose looks a row measured, which its cost is read at: a first_look_rows copy's base policy, else its own."""
    return row.get("same_look_policy") or row.get("policy")


def k_series_rows(rows: list[dict], anchor: dict, field: str = "value") -> list[tuple[dict, str]]:
    """The rows along K of the anchor's policy, state, head and own setting, with a value in `field`, fewest looks first, each with the
    note its graph point carries: its K, and for a row of another policy's measurement (first_look_rows) which one."""
    found = [(r, r["budget"] if not r.get("same_look_as") else f"{r['budget']}, the same look as {r['same_look_as']}") for r in rows
             if (r["policy"], r["state"], r["head"], r.get("own_setting")) == (anchor["policy"], anchor["state"], anchor["head"], anchor.get("own_setting"))
             and budget_looks(r) and r.get(field) is not None]
    return sorted(found, key=lambda pair: budget_looks(pair[0]))


def reading(policy: str | None, n: int) -> str:
    """What a still curve's point n is: the glimpse, or for a MULTI row (bench/job/still_looks.py) the fixations read once after."""
    return f"{n} fixations" if policy in policies.MULTI else f"glimpse {n}"


def budget_points(key: str, row: dict, costs: dict) -> list[list] | None:
    """A model row's readings with what each costs, for the overview's compute budget: [GFLOPs per scored output, value, reading], cheapest
    first. A video row is read after its K looks of each frame; a still row after every glimpse of its curve (the score after n glimpses
    is that of an n-glimpse run, read through the same head). Charged as the graphs charge it (record.cost_of: a MULTI row's looks each at
    their own number of fixations). None when the model has no compute value."""
    entry = look_entry(costs, row["model_id"], row.get("policy"), key)
    if entry is None:
        return None
    cost = lambda looks: VIDEO_FRAMES.get(key, 1) * record.cost_of(entry, looks, row.get("policy"))
    if budget_looks(row):
        points = [[cost(budget_looks(row)), row["value"], row["budget"]]]
    elif row.get("curve"):
        points = [[cost(n), value, reading(row.get("policy"), n)] for n, value in row["curve"]]
    elif str(row.get("budget") or "").isdigit():
        points = [[cost(int(row["budget"])), row["value"], f"glimpse {row['budget']}"]]
    else:
        return None
    return sorted((p for p in points if p[0] > 0), key=lambda p: p[0]) or None


# The Latency toggle (bench.js): latency is timed on more than one device, each in files of its own with one schema:
# results/<model>/latency/latency<suffix>.json, latency<suffix>_still.json for a model with still_passes (its time at that number of passes),
# and results/latency_baselines<suffix>.json for DINOv3-B's one forward. The first device is the page's default. "method" is how it was
# timed, for the graph's axis ({device}: the device names its files give). The Jetson Nano runs TensorRT FP32 engines timed with trtexec
# (GPU compute time); the RTX 5090 is bench latency's (GPU time of each call captured as a CUDA graph and replayed).
LATENCY_DEVICES = (
    {"id": "nano", "label": "Jetson Nano", "suffix": "_nano", "method": "ms on Jetson Nano (TensorRT, FP32), batch 1, CUDA graph"},
    {"id": "rtx5090", "label": "RTX 5090", "suffix": "", "method": "GPU ms on {device}, batch 1, CUDA graph"},
)
LATENCY_DEVICE = {device["id"]: device for device in LATENCY_DEVICES}


def latency_entry(path: Path) -> dict | None:
    """One latency file in flops.json's shape, or None for a file without per_look_ms: it holds no time on the same footing (a model
    whose run() could not be captured has only its eager time)."""
    found = json.loads(path.read_text())
    if "per_look_ms" not in found:
        return None
    read = found.get("read_ms", 0.0)
    return {"per_look": found["per_look_ms"], "read": read, "device": found.get("device"),
            "policies": {p: {"per_look": v["per_look_ms"], "read": v.get("read_ms", read), "by_count": v.get("per_fixation_by_count")}
                         for p, v in (found.get("policies") or {}).items() if "per_look_ms" in v}}


def latency_table(device: str) -> dict:
    """Milliseconds at batch 1 on one device of LATENCY_DEVICES, in flops.json's shape: each model's look and read ("glimpse_models",
    results/<model>/latency/latency<suffix>.json); a model's time at its still_passes where it has that file ("still_models",
    latency<suffix>_still.json, None where the file holds no time); DINOv3-B's one forward at the baseline rows' sizes ("one_pass",
    results/latency_baselines<suffix>.json); and the device names the files give ("devices"). A file without a time is left out
    (latency_entry), and a model or baseline size the device has no value for is not in the table, so not in that device's graph."""
    suffix = LATENCY_DEVICE[device]["suffix"]
    results = config.results_dir()
    read = lambda name: {path.parent.parent.name: latency_entry(path) for path in sorted(results.glob(f"*/latency/{name}"))} if results.is_dir() else {}
    models = {model: entry for model, entry in read(f"latency{suffix}.json").items() if entry is not None}
    still = read(f"latency{suffix}_still.json")
    shared = results / f"latency_baselines{suffix}.json"
    baselines = json.loads(shared.read_text()) if shared.exists() else {}
    one_pass = {name: ms for name, ms in (baselines.get("one_pass") or {}).items() if ms is not None}
    devices = {entry["device"] for entry in [*models.values(), *still.values()] if entry and entry.get("device")}
    if one_pass and baselines.get("device"):
        devices.add(baselines["device"])
    return {"glimpse_models": models, "still_models": still, "one_pass": one_pass, "devices": sorted(devices)}


def latency_cost(table: dict, model: str, looks: float, policy: str | None = None, task: str | None = None) -> float | None:
    """Milliseconds of `looks` looks and one read on one device (latency_table), at the row's look policy where timed per policy. On a
    still-image task a model with a still_passes file is charged that file, and nothing where it holds no time, as record.flops_of
    charges FLOPs."""
    still = table.get("still_models") or {}
    entry = still[model] if record.is_still(task) and model in still else table["glimpse_models"].get(model)
    timed = None if entry is None else (entry.get("policies") or {}).get(policy)
    if timed is None and policy in policies.MULTI:      # a look of several fixations has no stand-in among single looks: no time
        return None
    if timed is None and entry is not None and entry.get("per_look") is None:      # a file of policies timed alone has no R-IID look at
        return None                                                                  # its top to stand in for an untimed policy
    entry = None if entry is None else timed or entry
    return record.cost_of(entry, looks, policy)


def latency_devices(timing: dict[str, dict]) -> list[dict]:
    """The Latency toggle's choices in display order (index "latency_devices"): each device's id, label, the device names its files give,
    and how it was timed for the graph's axis. A device with no file still has its choice, its graph empty."""
    out = []
    for spec in LATENCY_DEVICES:
        names = ", ".join(timing[spec["id"]]["devices"]) or None
        out.append({"id": spec["id"], "label": spec["label"], "device": names, "method": spec["method"].format(device=names or f"the {spec['label']}")})
    return out


def flops_series(key: str, task: dict, model_rows: list[dict], costs: dict, curves: dict | None, cost=None, one_pass: dict | None = None, tag_rows: bool = True) -> list[dict]:
    """Series of (GFLOPs, metric, note) for one task: submitted models along their glimpses or K, CanViT-B along its glimpses, and baselines
    with a known cost. A series of one point is a dot; points of one method at several glimpse counts are joined. Each table row a series
    comes from is given the series' name ("series"), so the page can hide a series from its row as well as from the legend. cost(model, looks,
    policy) and one_pass give another axis in the same shape (latency_table): GFLOPs by default. A model's row is charged at its own look
    policy's per-look cost, as a look's cost may depend on where it falls."""
    frames = VIDEO_FRAMES.get(key, 1)
    cost = cost or (lambda model, looks, policy=None: look_cost(costs, model, looks, policy, key))
    one_pass = costs["one_pass"] if one_pass is None else one_pass
    tag = (lambda row, name: row.__setitem__("series", name)) if tag_rows else (lambda row, name: None)
    out = []
    by_model: dict[str, list[dict]] = {}
    for row in model_rows:
        by_model.setdefault(row["model_id"], []).append(row)
    for model_id, rows in by_model.items():
        shown = [r for r in rows if {"best", "trained"} & set(r.get("roles") or [])]
        if key in TRACKING or key in VIDEO_FRAMES:      # join the K of the shown rows' policy, state and head
            for anchor in shown:
                points = [[frames * cost(model_id, budget_looks(r), look_policy(r)), r["value"], note] for r, note in k_series_rows(rows, anchor) if cost(model_id, 1, look_policy(r)) is not None]
                if points:
                    name = f"{anchor['label']}, {anchor['policy']} {anchor['state']}"
                    tag(anchor, name)
                    out.append({"name": name, "group": "model", "model_id": model_id, "points": points})
        else:
            for anchor in shown:
                if anchor.get("curve") and cost(model_id, 1, anchor["policy"]) is not None:
                    name = f"{anchor['label']}, {anchor['policy']} {anchor['head']}"
                    tag(anchor, name)
                    out.append({"name": name, "group": "model", "model_id": model_id, "points": [[cost(model_id, n, anchor["policy"]), v, reading(anchor["policy"], n)] for n, v in anchor["curve"]]})
    joined: dict[str, dict] = {}
    for row in task["rows"]:
        spec = row.get("flops")
        if row.get("kind") == "model" or not spec:
            continue
        x, points = None, None
        if "gflops" in spec:
            x = spec["gflops"] if tag_rows else None      # a declared GFLOPs value says nothing of time
        elif "one_pass" in spec:
            x = one_pass.get(spec["one_pass"])
            x = None if x is None else x * spec.get("times", 1)
        elif "one_pass_key" in spec:
            x = one_pass.get(spec["one_pass_key"])
        elif spec.get("curve") and row.get("curve"):
            points = [[cost(spec["glimpse_model"], n), v, f"glimpse {n}"] for n, v in row["curve"]] if cost(spec["glimpse_model"], 1) is not None else None
        elif "looks" in spec:
            x = cost(spec["glimpse_model"], spec["looks"])
            x = None if x is None else x * spec.get("times", 1)
        if points is None and x is None:
            continue
        points = points or [[x, row["value"], row["label"]]]
        name = spec.get("series") or row["label"]
        tag(row, name)
        group = "reference" if spec.get("series") or row.get("is_reference") else "baseline"
        if name in joined:
            joined[name]["points"] += points
        else:
            joined[name] = {"name": name, "group": group, "points": points, "note": spec.get("note"), "teacher": row.get("teacher")}
            out.append(joined[name])
    for name, spec in (task.get("flops_curves") or {}).items():
        for policy, lines in (curves or {}).items():
            if policy != "C2F" or name not in lines:
                continue
            per_look = spec.get("per_look") if tag_rows else None      # a declared GFLOPs value says nothing of time
            if per_look is None and not spec.get("glimpse_model"):
                continue
            curve_cost = (lambda n: n * per_look + spec.get("read", 0.0)) if per_look is not None else (lambda n, m=spec["glimpse_model"]: cost(m, n))
            if curve_cost(1) is None:
                continue
            out.append({"name": f"{name}, C2F", "group": "reference", "points": [[curve_cost(n), v, f"glimpse {n}"] for n, v in lines[name]], "note": spec.get("note"),
                        "teacher": CURVES_TEACHER})
    for item in out:
        item["points"] = sorted((p for p in item["points"] if p[0] and p[0] > 0), key=lambda p: p[0])
    kept = [item for item in out if item["points"]]
    if tag_rows:
        names = {item["name"] for item in kept}
        for row in [*model_rows, *task["rows"]]:      # a row whose series has no point is not in the graph
            if row.get("series") not in names:
                row.pop("series", None)
    return kept


def cosine_series(key: str, model_rows: list[dict], costs: dict, field: str = "cosine") -> list[dict]:
    """The model's output against DINOv3-B's features of the same input (cosine similarity, job results "cosine" and "cosine_curve"; with
    field="mse" the standardised MSE, "mse" and "mse_curve", bench/job/mse.py), along the GFLOPs of the shown rows' glimpses or K: models
    whose output is DINOv3-B's feature space only, named as in the GFLOPs graph."""
    frames = VIDEO_FRAMES.get(key, 1)
    out = []
    by_model: dict[str, list[dict]] = {}
    for row in model_rows:
        by_model.setdefault(row["model_id"], []).append(row)
    for model_id, rows in by_model.items():
        if look_cost(costs, model_id, 1) is None:      # not measured at all
            continue
        for anchor in (r for r in rows if {"best", "trained"} & set(r.get("roles") or [])):
            if key in TRACKING or key in VIDEO_FRAMES:
                points = [[frames * look_cost(costs, model_id, budget_looks(r), look_policy(r), key), r[field], note] for r, note in k_series_rows(rows, anchor, field)]
                name = f"{anchor['label']}, {anchor['policy']} {anchor['state']}"
            else:
                points = [[look_cost(costs, model_id, n, anchor["policy"], key), v, reading(anchor["policy"], n)] for n, v in anchor.get(f"{field}_curve") or []]
                name = f"{anchor['label']}, {anchor['policy']} {anchor['head']}"
            if points and name not in {item["name"] for item in out}:
                out.append({"name": name, "group": "model", "model_id": model_id, "points": sorted(points, key=lambda p: p[0])})
    return out


def information_series(key: str, task: dict, model_rows: list[dict], geometry_of: dict, cache: information.Cache) -> list[dict]:
    """Series of (information gathered in % of the scene's pixels, metric, note) for one task (bench/information.py): the shown rows of
    the models whose look geometry is known, along their glimpses (a still task) or K (a video task, the frame's own looks), named as in
    the GFLOPs graph so one tick shows or hides a method in every graph; and the baselines that see a square input once."""
    out, names = [], set()
    by_model: dict[str, list[dict]] = {}
    for row in model_rows:
        by_model.setdefault(row["model_id"], []).append(row)
    for model_id, rows in by_model.items():
        geo = geometry_of.get(model_id)
        if geo is None:
            continue
        for anchor in (r for r in rows if {"best", "trained"} & set(r.get("roles") or [])):
            if key in information.TRACKING:
                points = [[100 * x, r["value"], note] for r, note in k_series_rows(rows, anchor)
                          if (x := cache.frame(key, r["policy"], budget_looks(r), geo)) is not None]
                name = f"{anchor['label']}, {anchor['policy']} {anchor['state']}"
            elif key in information.STILLS and anchor.get("curve") and anchor["policy"] in policies.MULTI:      # read once after n fixations
                points = [[100 * x, v, reading(anchor["policy"], n)] for n, v in anchor["curve"]
                          if (x := cache.still_multi(key, anchor["policy"], n, geo)) is not None]
                name = f"{anchor['label']}, {anchor['policy']} {anchor['head']}"
            elif key in information.STILLS and anchor.get("curve") and (seen := cache.still(key, anchor["policy"], geo)):
                points = [[100 * seen[n - 1], v, f"glimpse {n}"] for n, v in anchor["curve"] if 1 <= n <= len(seen)]
                name = f"{anchor['label']}, {anchor['policy']} {anchor['head']}"
            else:
                continue
            if points and name not in names:
                names.add(name)
                out.append({"name": name, "group": "model", "model_id": model_id, "points": sorted(points, key=lambda p: p[0])})
    for row in task["rows"]:
        share = information.one_pass_share(row.get("flops")) if row.get("kind") != "model" else None
        name = (row.get("flops") or {}).get("series") or row["label"]
        if share is None or name in names:
            continue
        names.add(name)
        out.append({"name": name, "group": "reference" if row.get("is_reference") else "baseline", "points": [[100 * share, row["value"], row["label"]]],
                    "note": "sees every pixel of its square input once", "teacher": row.get("teacher")})
    return out


def model_link(rec: dict, base: dict, viewer: dict) -> str | None:
    """A model's name opens the viewer at its default row (viewer_data.default_setting) in the first task it has pages for."""
    for key in base["order"]:
        entry = viewer.get(key, {}).get("models", {}).get(rec["model_key"])
        if entry and entry["default_setting"]:
            return viewer_data.viewer_url(key, rec["model_key"], entry["default_setting"])
    return None


def build() -> dict:
    """Writes site/ under BENCH_ROOT: the page files from the code folder, the viewer's folder as a link, and index.json."""
    site = config.site_dir()
    site.mkdir(parents=True, exist_ok=True)
    for path in (config.CODE_ROOT / "bench" / "web").iterdir():
        if path.is_file():
            shutil.copy2(path, site / path.name)
    recordings = site / "rrd"
    if not recordings.exists() and not recordings.is_symlink():      # a link to a viewer folder not made yet is still there
        recordings.symlink_to(config.viewer_dir(), target_is_directory=True)
    # Every model is one row, a reference model such as the released CanViT-B included: it is scored exactly as a submitted model, only
    # its heads are its authors' (record.REFERENCES, the code's declarations over the stored record).
    records = [{**rec, **record.REFERENCES.get(rec["model_id"], {})} for rec in record.all_records()]
    for rec in records:       # parameters: as declared in meta.json, else as the flops job counted them in the loaded model
        measured = config.results_dir() / rec["model_id"] / "flops" / "flops.json"
        if rec.get("params") is None and measured.exists() and json.loads(measured.read_text()).get("params"):
            rec["params"], rec["params_source"] = json.loads(measured.read_text())["params"], "counted by the flops job"
    base = baselines()
    rows = model_rows(records)
    mark_roles(rows, records, base)
    for key in base["order"]:      # the difference column of a task compares with its reference model's best row
        reference = base["tasks"][key].get("reference_model")
        for row in rows.get(key, []):
            row["is_reference"] = bool(reference) and row["model_id"] == reference and "best" in row["roles"]
    viewer = viewer_data.scan(record.all_records())
    tasks = {}
    costs = flops_table()
    timing = {device["id"]: latency_table(device["id"]) for device in LATENCY_DEVICES}
    curves_of = {key: base["curves"][base["tasks"][key].get("curves_from", key)] for key in base["order"] if base["tasks"][key].get("curves_from", key) in base["curves"]}
    geometry_of = {rec["model_id"]: information.geometry(rec) for rec in records}
    kept = information.Cache()
    for key in base["order"]:
        task = dict(base["tasks"][key])
        found = rows.get(key, [])
        task["pairs"] = same_condition_pairs(found)
        for row in found:
            row.pop("per_video", None)
            if row.get("headline") and (points := budget_points(key, row, costs)):
                row["budget_points"] = points
        found = found + first_look_rows(found, key)      # after the roles, pairs and budget readings, which the copies take no part in
        task["rows"] = found + measured_rows(key, task["rows"], found)
        task["flops_series"] = flops_series(key, task, found, costs, curves_of.get(key))
        task["latency_series"] = {device: flops_series(key, task, found, costs, curves_of.get(key), one_pass=table["one_pass"], tag_rows=False,
                                                       cost=lambda model, looks, policy=None, table=table, key=key: latency_cost(table, model, looks, policy, key))
                                  for device, table in timing.items()}      # one series per device of the Latency toggle
        task["cosine_series"] = cosine_series(key, found, costs)
        task["mse_series"] = cosine_series(key, found, costs, field="mse")
        task["information_series"] = information_series(key, task, found, geometry_of, kept)
        tasks[key] = task
    kept.save()
    models = []
    for rec in records:
        models.append({**rec, "viewer_url": model_link(rec, base, viewer), "resolution": resolution_of(rec), "teacher": teachers.of(rec).id})
    resolutions = {str(r): RESOLUTIONS[r] for r in sorted({m["resolution"] for m in models if m.get("role") != "reference"})}
    curves = {key: base["curves"][base["tasks"][key].get("curves_from", key)] for key in base["order"] if base["tasks"][key].get("curves_from", key) in base["curves"]}
    index = {"models": models, "tasks": tasks, "order": base["order"], "views": base.get("views", {}), "curves": curves, "viewer": viewer, "not_yet": viewer_data.NOT_YET,
             "latency_devices": latency_devices(timing), "resolutions": resolutions, "teachers": teacher_groups(models), "curves_teacher": CURVES_TEACHER}
    temporary = site / "index.json.tmp"
    temporary.write_text(json.dumps(index, ensure_ascii=False))
    temporary.replace(site / "index.json")
    return index
