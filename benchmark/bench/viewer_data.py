"""What the viewer can show, and the files behind it. The page asks for a recording, a layout or a side panel by URL, and the file is
built from the results the first time and rebuilt when the results or the writing code are newer. Nothing is built that nobody opens."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import re
import threading

import numpy as np

from . import config, record, view, teachers

# Each task has two views, toggled on the page: "our" sees each image's centre square, "their" the whole image (submitted models
# get it squashed to their square scene). family names the task across its views.
TASKS = {
    "davis": {"title": "Video tracking: DAVIS 2017 val", "kind": "tracking", "timeline": "frame", "higher_better": True, "family": "davis", "view": "our"},
    "davis_whole": {"title": "Video tracking: DAVIS 2017 val", "kind": "tracking", "timeline": "frame", "higher_better": True, "family": "davis", "view": "their"},
    "ytvos": {"title": "Video tracking: YouTube-VOS, 690 videos", "kind": "tracking", "timeline": "frame", "higher_better": True, "family": "ytvos", "view": "our"},
    "ytvos_whole": {"title": "Video tracking: YouTube-VOS, 690 videos", "kind": "tracking", "timeline": "frame", "higher_better": True, "family": "ytvos", "view": "their"},
    "mose": {"title": "Video tracking: MOSE, 301 videos", "kind": "tracking", "timeline": "frame", "higher_better": True, "family": "mose", "view": "our"},
    "mose_whole": {"title": "Video tracking: MOSE, 301 videos", "kind": "tracking", "timeline": "frame", "higher_better": True, "family": "mose", "view": "their"},
    "ssv2": {"title": "Action recognition: Something-Something V2 val", "kind": "action", "timeline": "frame", "higher_better": True, "family": "ssv2", "view": "our"},
    "ssv2_whole": {"title": "Action recognition: Something-Something V2 val", "kind": "action", "timeline": "frame", "higher_better": True, "family": "ssv2", "view": "their"},
    "ade_square": {"title": "Semantic segmentation: ADE20K val", "kind": "segmentation", "timeline": "glimpse", "higher_better": True, "family": "ade", "view": "our"},
    "ade": {"title": "Semantic segmentation: ADE20K val", "kind": "segmentation", "timeline": "glimpse", "higher_better": True, "family": "ade", "view": "their"},
    "imagenet": {"title": "Image classification: ImageNet-1k val", "kind": "classification", "timeline": "glimpse", "higher_better": True, "family": "imagenet", "view": "our"},
    "imagenet_whole": {"title": "Image classification: ImageNet-1k val", "kind": "classification", "timeline": "glimpse", "higher_better": True, "family": "imagenet", "view": "their"},
    "nyu": {"title": "Depth estimation: NYUv2 test", "kind": "depth", "timeline": "glimpse", "higher_better": False, "family": "nyu", "view": "our"},
    "nyu_whole": {"title": "Depth estimation: NYUv2 test", "kind": "depth", "timeline": "glimpse", "higher_better": False, "family": "nyu", "view": "their"},
    # No viewer pages yet (bench/job/points.py, correspondence.py write none), so these have no model in the viewer.
    "tapvid": {"title": "Point tracking: TAP-Vid-DAVIS", "kind": "points", "timeline": "frame", "higher_better": True, "family": "tapvid", "view": "our"},
    "tapvid_whole": {"title": "Point tracking: TAP-Vid-DAVIS", "kind": "points", "timeline": "frame", "higher_better": True, "family": "tapvid", "view": "their"},
    "navi_square": {"title": "Geometric correspondence: NAVI", "kind": "correspondence", "timeline": "glimpse", "higher_better": True, "family": "navi", "view": "our"},
    "navi": {"title": "Geometric correspondence: NAVI", "kind": "correspondence", "timeline": "glimpse", "higher_better": True, "family": "navi", "view": "their"},
    "spair_square": {"title": "Semantic correspondence: SPair-71k", "kind": "correspondence", "timeline": "glimpse", "higher_better": True, "family": "spair", "view": "our"},
    "spair": {"title": "Semantic correspondence: SPair-71k", "kind": "correspondence", "timeline": "glimpse", "higher_better": True, "family": "spair", "view": "their"},
}
VIEWS = {"our": "centre square", "their": "whole image"}
# The scene each task's protocol scores: the centre square cut at the short side, or the whole image squashed to the
# model's square scene. A result without the field predates it and was measured on the squashed scene.
SQUARE, SQUASH = "centre square", "512 squash"
# A native-aspect model's whole-image scene (record "scene_aspect": "native", bench/job/adapter.py Adapter.whole): the whole image, nothing
# cut away, at its own aspect. "Their preferable" is each method's own way to see the whole image, so it stands where the squash does.
NATIVE = "whole, aspect kept"
PROTOCOL_SCENE = {"davis": SQUARE, "ytvos": SQUARE, "mose": SQUARE, "nyu": SQUARE, "ade_square": SQUARE, "ade": SQUASH, "ssv2": SQUARE,
                  "davis_whole": SQUASH, "ytvos_whole": SQUASH, "mose_whole": SQUASH, "nyu_whole": SQUASH, "ssv2_whole": SQUASH, "imagenet_whole": SQUASH,
                  "tapvid": SQUARE, "tapvid_whole": SQUASH, "navi_square": SQUARE, "spair_square": SQUARE}
# Tracking: each object is given at the first frame it occupies a cell of the 32 x 32 grid (job/tracking.py), and
# YouTube-VOS scores its last frame. Results from before say another rule or none.
TRACKING_RULE_TASKS = ("davis", "ytvos", "mose", "davis_whole", "ytvos_whole", "mose_whole")
OBJECTS_RULE = "given at the first frame it occupies a cell of the 32 x 32 grid"
# SSv2: the model's frames are resized once from the decoded frame, and each view's probes are trained on that view.
SSV2_MODEL_SCENE = "original to scene"
SSV2_PROBE_VIEW = {"ssv2": "square", "ssv2_whole": "squash"}
# Heads trained on the model's output take their training scenes straight from the original image (job/probe.py
# TRAIN_SCENE). Before, ADE20K and NYUv2 crops were enlarged from 512 or 416 px by a bilinear filter: the same path for a 512 px bilinear
# model such as CanViT-B, so those heads stand; the SSv2 model probe changed for every model.
HEAD_TRAIN_SCENE = "original to scene"
# Every score comes from a head trained on the model's own output, over the model's own training episodes: its glimpse count and its look
# policy (the record's train_episode; the head record's "episode" must equal it). A teacher's head reading the model's output is never
# a score.
TEACHER_HEADS = ("teacher head", "teacher attentive probe", "teacher classifier", "released readout with the teacher's classifier")
# NYUv2's teacher reads the frame's centre square resized to 512 px on its own (job/depth.py TEACHER_INPUT). Before, it read
# the model's scene shrunk again, so its score, and its head's choice, depended on the model beside it.
NYU_TEACHER_INPUT = "the frame's centre square, bilinear to 512 px"


def later_objects_rule(result: dict) -> bool:
    return result.get("objects_rule") == OBJECTS_RULE
# SSv2 probes of an earlier version took crops of aspect 3:4 to 4:3 stretched to a square; their record has no train_crop.
PROBE_RECORDS = {"teacher attentive probe": "attentive_probe.json", "model attentive probe": "attentive_probe_own.json"}


# A model's own head and the record of its training.
OWN_HEAD_RECORDS = {"canvas probe": "canvas_probe.json", "per-model head": "depth_heads.json", "model attentive probe": "attentive_probe_own.json"}


def protocol_scene(task: str, measured: str) -> bool:
    """Whether a result's scene is its task's protocol scene; a native-aspect model's whole image (NATIVE) stands for the squash."""
    wanted = PROTOCOL_SCENE.get(task, measured)
    return measured == wanted or (measured == NATIVE and wanted == SQUASH)


def off_protocol(task: str, root: Path, result: dict) -> str | None:
    """Why a result lies outside its task's current protocol ("scene", "tracking rule", "model scene", "probe view", "teacher input",
    "teacher head", "released head", "stretched crops", "no head record", "head episode", "head input"), or None. root: the task's
    results folder, results/<model_id>/<task>. A baseline's heads are its authors' (record.REFERENCES): the released head it declares for
    the task is its score, and a head it lacks is trained by its authors' recipe (head_episode)."""
    model = model_record(root.parent.name)
    head_name = result.get("head") or ""
    own_release = ((model or {}).get("released_heads") or {}).get(task) == head_name
    measured = result.get("scene") or SQUASH
    if not protocol_scene(task, measured):
        return "scene"
    if task in TRACKING_RULE_TASKS and not later_objects_rule(result):
        return "tracking rule"
    if task in SSV2_PROBE_VIEW and result.get("model_scene") != SSV2_MODEL_SCENE:
        return "model scene"
    if task in SSV2_PROBE_VIEW and result.get("probe_view") != SSV2_PROBE_VIEW[task]:
        return "probe view"
    if task == "nyu" and result.get("teacher_input") != NYU_TEACHER_INPUT:
        return "teacher input"
    if head_name in TEACHER_HEADS and not own_release:
        return "teacher head"
    if head_name.startswith("released ") and not own_release:
        return "released head"
    record = PROBE_RECORDS.get(result.get("head") or "")
    if record and (root / record).exists() and "train_crop" not in json.loads((root / record).read_text()):
        return "stretched crops"
    own = OWN_HEAD_RECORDS.get(result.get("head") or "")
    if own and not (root / own).exists():
        return "no head record"
    if own:
        head = json.loads((root / own).read_text())
        expected = None
        if model is not None:
            from .policies import head_episode

            try:
                expected = head_episode(model)
            except SystemExit:
                expected = None
        if model is not None and (not expected or head.get("episode") != expected):
            return "head episode"
        same_path = model is not None and int(model.get("scene_px") or 0) == 512 and (model.get("scene_filter") or "PIL.BOX") == "PIL.BILINEAR" and own != "attentive_probe_own.json"
        if head.get("train_scene") != HEAD_TRAIN_SCENE and not same_path:
            return "head input"
    return None


def record_list() -> list[dict]:
    return record.all_records()


def model_record(model_id: str) -> dict | None:
    """The model's record; a reference model's declarations come from the code (record.REFERENCES)."""
    found = next((rec for rec in record_list() if rec["model_id"] == model_id), None)
    if model_id in record.REFERENCES:
        return {**(found or {}), **record.REFERENCES[model_id]}
    return found
PROTOCOL_HEADS = ("canvas probe", "per-model head", "model attentive probe")     # heads trained on the model's own output, as each task's paper does
NOT_YET: dict[str, str] = {}     # tasks on the site whose jobs do not exist yet
PRIVATE_TASKS = ("ssv2", "ssv2_whole")    # a research licence forbids third-party access to these files
FOLDERS = {"ssv2": ("ssv2", "ssv2_own"), "ssv2_whole": ("ssv2_whole", "ssv2_own_whole")}     # a task's results folders: one per job; ssv2_own holds the rows read through the model's own probe
NAME = re.compile(r"^[\w.\-]+$")
LOCK = threading.RLock()


class NotFound(Exception):
    pass


def safe(name: str) -> str:
    """A row's folder name as a setting name: letters, digits and underscores only."""
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def row_folder(name: str) -> str:
    """Rows scored with the model's own propagation setting share the viewer page of the default setting."""
    return name.removesuffix("_own_row")


def setting_label(result: dict) -> str:
    """Tasks with two heads name the head as well, since one rollout is read through both."""
    head = result.get("head") if result.get("task") in ("ade", "ade_square", "nyu", "nyu_whole", "ssv2", "ssv2_whole") else None
    return " ".join(str(part) for part in (result.get("policy"), result.get("budget"), result.get("state"), head) if part)


def video_score(item: dict) -> float:
    objects = item["objects"].values()
    return 50 * sum(o["j"] + o["f"] for o in objects) / max(len(objects), 1)


def sample_scores(result: dict) -> dict[str, float]:
    if "page_scores" in result:
        return result["page_scores"]
    return {video: video_score(item) for video, item in (result.get("videos") or {}).items() if item["objects"]}   # no first-frame object: nothing to show


def task_folders(model_id: str, task: str) -> list[Path]:
    return [config.results_dir() / model_id / name for name in FOLDERS.get(task, (task,))]


def default_setting(task: str, settings: dict, rec: dict) -> str | None:
    """The row a model opens at: the policy it was trained with, the head its task's protocol trains, view 0, then the best score."""
    if not settings:
        return None
    trained = set(rec.get("train_policy_names") or [])
    pool = [name for name, entry in settings.items() if entry.get("policy") in trained] or list(settings)
    pool = [name for name in pool if settings[name].get("head") in PROTOCOL_HEADS] or pool
    pool = [name for name in pool if settings[name].get("view") in (0, None)] or pool
    sign = 1 if TASKS[task]["higher_better"] else -1
    return max(sorted(pool), key=lambda name: sign * settings[name]["value"])


# What a sample's score in the viewer's list is, per kind of task. Classification and action keep the probability of the right class after
# the last glimpse, and the list says beside it whether the top-1 was right (top1_right).
SAMPLE_MEASURE = {"tracking": "J&F", "segmentation": "mIoU", "depth": "RMSE", "classification": "probability of the true class", "action": "probability of the true class",
                  "points": "<delta>avg", "correspondence": "recall"}


def top1_right(page: Path) -> bool | None:
    """Whether the first of the stored top-5 after the last glimpse is the label (ImageNet and SSv2 pages)."""
    if not page.exists():
        return None
    with np.load(page, allow_pickle=False) as data:
        return bool(int(np.asarray(data["top5_ids"]).reshape(-1, 5)[-1][0]) == int(data["label"]))


def scan(records: list[dict]) -> dict:
    """Per task: the models, their settings with viewer pages, and the samples with their scores."""
    out = {}
    for task, spec in TASKS.items():
        models, samples, right = {}, {}, {}
        for rec in records:
            key = rec["model_key"]
            settings = {}
            for result_path in sorted(path for folder in task_folders(rec["model_id"], task) for path in folder.glob("*/result.json")):
                if not (result_path.parent / "page").is_dir():
                    continue
                result = json.loads(result_path.read_text())
                if off_protocol(task, result_path.parent.parent, result):      # superseded by the current protocol: not shown
                    continue
                setting = safe(result_path.parent.name)
                trained = result.get("policy") in (rec.get("train_policy_names") or [])
                settings[setting] = {"label": setting_label(result), "folder": result_path.parent.name, "policy": result.get("policy"), "budget": result.get("budget"), "state": result.get("state"),
                                     "head": result.get("head"), "view": result.get("view"), "trained": trained, "value": result["value"]}
                for sample, value in sample_scores(result).items():
                    samples.setdefault(sample, {})[f"{key}__{setting}"] = value
                    if spec["kind"] in ("classification", "action"):
                        right.setdefault(sample, {})[f"{key}__{setting}"] = top1_right(result_path.parent / "page" / f"{sample}.npz")
            if settings:
                spec_t = teachers.of(rec)
                models[key] = {"model_id": rec["model_id"], "label": rec.get("label") or f"{rec['name']} @{rec['step']}", "settings": settings, "default_setting": default_setting(task, settings, rec),
                               "teacher": spec_t.id, "teacher_label": spec_t.label, "teacher_name": spec_t.name, "teacher_default": spec_t.id == teachers.DEFAULT,
                               "train_policy_names": rec.get("train_policy_names"), "tokens_per_look": rec.get("tokens_per_look"), "look_kind": rec.get("look_kind"), "scene_px": rec.get("scene_px")}
        out[task] = {**spec, "measure": SAMPLE_MEASURE[spec["kind"]], "models": models,
                     "samples": [{"id": sample, "scores": samples[sample], **({"right": right[sample]} if sample in right else {})} for sample in sorted(samples)]}
    return out


def viewer_url(task: str, key: str, setting: str | None = None) -> str:
    return f"viewer.html?task={task}&model={key}" + (f"&row={setting}" if setting else "")


def record_of(key: str) -> dict:
    for rec in record.all_records():
        if rec["model_key"] == key:
            return rec
    raise NotFound(key)


def result_folder(task: str, key: str, setting: str) -> Path:
    for root in task_folders(record_of(key)["model_id"], task):
        for folder in root.iterdir() if root.is_dir() else ():
            if safe(folder.name) == setting and (folder / "page").is_dir():
                return folder
    raise NotFound(f"{task} {key} {setting}")


def shared_file(task: str, sample: str, teacher: str | None = None) -> Path:
    """The clip and the teacher's side. A folder whose results follow the task's current protocol comes first, so pages of a superseded
    scene never lend their frames to current ones; then the teacher job's file, which alone holds the teacher's prediction. teacher: only
    from models with this teacher (bench/teachers.py), for anything that shows the teacher's side; None: any model (the frames)."""
    found = []
    for rec in record.all_records():
        if teacher is not None and teachers.of(rec).id != teacher:
            continue
        for root in task_folders(rec["model_id"], task):
            path = root / "shared" / f"{sample}.npz"
            if path.exists():
                first = next(root.glob("*/result.json"), None)
                current = first is not None and off_protocol(task, root, json.loads(first.read_text())) is None
                found.append((not current, len(found), path))
    if not found:
        raise NotFound(f"{task} {sample}")
    return min(found)[2]


def teacher_value(task: str, key: str) -> float | None:
    """The teacher's score on the same samples, from whichever of the task's jobs measured it."""
    for root in task_folders(record_of(key)["model_id"], task):
        for path in sorted(root.glob("*/result.json")):
            value = json.loads(path.read_text()).get("teacher_same_samples")
            if value is not None:
                return value
    return None


def page_file(task: str, key: str, setting: str, sample: str) -> Path:
    path = result_folder(task, key, setting) / "page" / f"{sample}.npz"
    if not path.exists():
        raise NotFound(str(path))
    return path


def fovea_share(rec: dict) -> float | None:
    """A model without a window has one fine region; a model with a window uses each look's own side."""
    if rec.get("look_kind") == "fixation":
        return float(rec.get("fovea_px") or 128) / float(rec["scene_px"])
    return None


def code_time() -> float:
    """The newest of the code that writes the viewer files and the FLOPs table it draws from."""
    flops = config.CODE_ROOT / "flops.json"
    return max(Path(__file__).stat().st_mtime, Path(view.__file__).stat().st_mtime, flops.stat().st_mtime if flops.exists() else 0.0)


LOADED_CODE_TIME = code_time()


class StaleCode(Exception):
    """The writing code changed on disk after this process loaded it: files built now would carry the old look as if new."""


def fresh(target: Path, *sources: Path) -> bool:
    return target.exists() and target.stat().st_mtime >= max([code_time(), *(s.stat().st_mtime for s in sources)])


def model_flops_file(key: str) -> Path:
    """The model's own FLOPs (the flops task's result), drawn in its layers' FLOPs plots: a new measurement makes them stale."""
    return config.results_dir() / record_of(key)["model_id"] / "flops" / "flops.json"


def classes_of(task: str) -> list[str]:
    for rec in record.all_records():
        for root in task_folders(rec["model_id"], task):
            path = root / "classes.json"
            if path.exists():
                return json.loads(path.read_text())
    raise NotFound(f"{task} classes")


def b64(array: np.ndarray) -> str:
    return base64.b64encode(np.asarray(array).tobytes()).decode()


def explain_payload(data, labels: np.ndarray, truth: np.ndarray) -> dict | None:
    """The cells each cell of the saved frames takes its label from, and the label there, so the page can draw and add them up."""
    frames = data["explain_frames"]
    if not len(frames):
        return None
    sources = json.loads(str(data["explain_sources"]))
    height, width = labels.shape[1:]
    grid = 32
    label_at = np.zeros(data["explain_cell"].shape, np.uint8)
    for e, frame_sources in enumerate(sources):
        picked = data["explain_context"][e]
        cells = data["explain_cell"][e]
        rows, cols = cells // grid, cells % grid
        ys = np.minimum(((rows + 0.5) * height / grid).astype(int), height - 1)
        xs = np.minimum(((cols + 0.5) * width / grid).astype(int), width - 1)
        for index, frame in enumerate(frame_sources):
            mask = picked == index
            source = truth[frame] if index == 0 else labels[frame]
            label_at[e][mask] = source[ys[mask], xs[mask]]
    return {"frames": frames.tolist(), "sources": sources, "context": b64(data["explain_context"]), "cell": b64(data["explain_cell"].astype(np.uint16)), "weight": b64(data["explain_weight"]), "label": b64(label_at)}


def tracking_summary(data) -> dict:
    j, f = json.loads(str(data["j_frames"])), json.loads(str(data["f_frames"]))
    numbers = lambda values: [v for v in values if v is not None]  # noqa: E731     # None: a frame where the object is not scored
    mean_j, mean_f = float(np.mean([np.mean(numbers(v)) for v in j.values()])), float(np.mean([np.mean(numbers(v)) for v in f.values()]))
    return {"j_frames": j, "f_frames": f, "j": 100 * mean_j, "f": 100 * mean_f, "jf": 50 * (mean_j + mean_f)}


def teacher_of(key: str) -> str:
    """The id of the teacher of the model with this key (bench/teachers.py)."""
    return teachers.of(record_of(key)).id


def build_panel(task: str, key: str, setting: str, sample: str, target: Path) -> None:
    page, shared = page_file(task, key, setting, sample), shared_file(task, sample, teacher_of(key))
    folder = result_folder(task, key, setting)
    result = json.loads((folder / "result.json").read_text())
    payload = {"task": task, "sample": sample, "label": setting_label(result), "policy": result.get("policy"), "state": result.get("state"), "budget": result.get("budget"), "head": result.get("head"),
               "value": result["value"], "n_items": result.get("n_items"), "n_expected": result.get("n_expected"), "teacher_same_samples": result.get("teacher_same_samples"),
               "scene": result.get("scene")}     # older results have none: the scene was squashed
    with np.load(page, allow_pickle=False) as data, np.load(shared, allow_pickle=False) as base:
        if TASKS[task]["kind"] == "tracking":
            truth = base["truth"]
            payload.update(values=list(range(len(truth))), frame_size=list(view.frame_geometry(base)), objects=base["object_ids"].tolist(), model=tracking_summary(data), teacher=tracking_summary(base),
                           explain=explain_payload(data, data["labels"], truth), teacher_explain=explain_payload(base, base["labels"], truth))
            own = folder.with_name(f"{folder.name}_own_row") / "result.json"
            if own.exists():
                other = json.loads(own.read_text())
                payload["own_setting"] = {"head": other["head"], "jf": video_score(other["videos"][sample]), "teacher_same_samples": other.get("teacher_same_samples")}
        elif TASKS[task]["kind"] == "depth":
            payload.update(page_size=[int(data["depth"].shape[2]), int(data["depth"].shape[1])], values=data["reads"].tolist(), rmse=np.round(data["rmse"], 4).tolist(), teacher_rmse=float(base["rmse"]), bins=b64(data["bins"]), bin_reads=data["bin_reads"].tolist(), teacher_bins=b64(base["bins"]), curve=result.get("curve"))
        elif TASKS[task]["kind"] == "action":      # ssv2 and ssv2_whole
            has_teacher = "top5_ids" in base.files     # absent while only the model's own probe has run
            payload.update(values=list(range(len(data["looks"]))), classes=classes_of(task), label_id=int(base["label"]), template=str(base["template"]), object=str(base["object"]), top5_ids=data["top5_ids"].tolist(), top5_shares=np.round(data["top5_shares"], 4).tolist(),
                           right_share=float(data["right_share"]), teacher_top5_ids=base["top5_ids"].tolist() if has_teacher else None, teacher_top5_shares=np.round(base["top5_shares"], 4).tolist() if has_teacher else None,
                           teacher_right_share=float(base["right_share"]) if has_teacher else None)
            if payload["teacher_same_samples"] is None:
                payload["teacher_same_samples"] = teacher_value(task, key)
        elif TASKS[task]["kind"] == "classification":      # imagenet and imagenet_whole
            payload.update(values=data["reads"].tolist(), classes=classes_of(task), label_id=int(base["label"]), top5_ids=data["top5_ids"].tolist(), top5_shares=np.round(data["top5_shares"], 4).tolist(),
                           right_share=np.round(data["right_share"], 4).tolist(), teacher_top5_ids=base["top5_ids"].tolist(), teacher_top5_shares=np.round(base["top5_shares"], 4).tolist(),
                           teacher_right_share=float(base["right_share"]), curve=result.get("curve"))
        else:
            payload.update(values=data["reads"].tolist(), classes=classes_of(task), counts=json.loads(str(data["counts"])), teacher_counts=json.loads(str(base["counts"])), miou=data["miou"].tolist(), teacher_miou=float(base["miou"]),
                           top5_ids=b64(data["top5_ids"]), top5_shares=b64(data["top5_shares"]), teacher_top5_ids=b64(base["top5_ids"]), teacher_top5_shares=b64(base["top5_shares"]),
                           curve=result.get("curve"), per_class=result.get("per_class"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False))


def extract_frames(task: str, sample: str, folder: Path) -> None:
    """Separate frame files, for the evidence pictures on the side panel."""
    with np.load(shared_file(task, sample), allow_pickle=False) as data:
        frames = view.unpack(data["frame_bytes"], data["frame_sizes"])
    folder.mkdir(parents=True, exist_ok=True)
    for t, frame in enumerate(frames):
        (folder / f"{t}.jpg").write_bytes(frame)


def layout_for(task: str, name: str):
    """A layout's file name names its picks: <key>__<setting>, then __and__ and a second one."""
    picks = []
    specs = name.split("__and__")
    for position, pick in enumerate(specs):
        key, setting = pick.rsplit("__", 1)
        letter = f"{'AB'[position]} " if len(specs) > 1 else ""
        picks.append((key, setting, letter + row_name(task, key, setting)))
    return {"tracking": view.tracking_layout, "segmentation": view.segmentation_layout, "classification": view.classification_layout, "depth": view.depth_layout, "action": view.action_layout}[TASKS[task]["kind"]](picks)


def row_name(task: str, key: str, setting: str) -> str:
    return setting_label(json.loads((result_folder(task, key, setting) / "result.json").read_text()))


def ensure(relative: str) -> None:
    """Makes the file a URL names, if it is missing or stale. relative: the path after the site root. Raises NotFound for what has no data."""
    parts = relative.split("/")
    if not all(NAME.match(part) and part.strip(".") for part in parts):
        raise NotFound(relative)
    if code_time() > LOADED_CODE_TIME:
        raise StaleCode("the viewer code changed after bench open started: stop it and run bench open again")
    with LOCK:
        if parts[0] == "layouts" and len(parts) == 3:
            task, name = parts[1], parts[2].removesuffix(".rbl")
            if task not in TASKS:
                raise NotFound(relative)
            target = config.site_dir() / "layouts" / task / parts[2]
            if not fresh(target):
                target.parent.mkdir(parents=True, exist_ok=True)
                layout_for(task, name).save(view.APP, str(target))
        elif parts[0] == "rrd" and len(parts) >= 4 and parts[1] in TASKS:
            ensure_viewer_file(parts[1], parts[2], parts[3:])


def ensure_viewer_file(task: str, kind: str, rest: list[str]) -> None:
    if task in PRIVATE_TASKS:
        view.dataset_dir(task).mkdir(mode=0o700, parents=True, exist_ok=True)
        view.dataset_dir(task).chmod(0o700)
    if kind == "panel" and len(rest) == 2:
        key, setting = rest[0].rsplit("__", 1)
        sample = rest[1].removesuffix(".json")
        target = view.dataset_dir(task) / "panel" / rest[0] / rest[1]
        if not fresh(target, page_file(task, key, setting, sample), shared_file(task, sample, teacher_of(key))):
            build_panel(task, key, setting, sample, target)
    if kind == "base" and len(rest) in (1, 2):      # base/<sample>.rrd: the default teacher's; base/<teacher>/<sample>.rrd: another's
        teacher = teachers.get(rest[0] if len(rest) == 2 else None).id
        sample = rest[-1].removesuffix(".rrd")
        shared = shared_file(task, sample, teacher)
        if not fresh(view.base_path(task, sample, teacher), shared):
            kind = TASKS[task]["kind"]
            if kind == "tracking":
                view.write_tracking_base(task, sample, shared, teacher=teacher)
            elif kind == "segmentation":
                view.write_segmentation_base(task, sample, shared, classes_of(task), teacher=teacher)
            elif kind == "classification":
                view.write_classification_base(task, sample, shared, list(range(1, 22)), teacher=teacher)
            elif kind == "depth":
                view.write_depth_base(task, sample, shared, list(range(1, 22)), teacher=teacher)
            else:
                view.write_action_base(task, sample, shared, teacher=teacher)
    elif kind == "layers" and len(rest) == 2:
        key, setting = rest[0].rsplit("__", 1)
        sample = rest[1].removesuffix(".rrd")
        page, shared = page_file(task, key, setting, sample), shared_file(task, sample, teacher_of(key))
        flops = model_flops_file(key)
        if not fresh(view.layer_path(task, key, setting, sample), page, shared, *([flops] if flops.exists() else [])):
            writer = {"tracking": view.write_tracking_layer, "segmentation": view.write_segmentation_layer, "classification": view.write_classification_layer, "depth": view.write_depth_layer, "action": view.write_action_layer}[TASKS[task]["kind"]]
            writer(task, key, setting, sample, page, shared, fovea_share(record_of(key)))
    elif kind == "frames" and len(rest) == 2:
        folder = view.dataset_dir(task) / "frames" / rest[0]
        if not (folder / rest[1]).exists():
            extract_frames(task, rest[0], folder)
