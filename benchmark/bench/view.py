"""Rerun recordings and layouts, one layout per task, following the five steps of the explanation pages: source, model input, model
output, task output, score. Panel titles carry the step number so the page's side panel can name them; they are in English because
the viewer's font has no Hangul.

One recording per sample holds what models share (frames, truth, teacher). Each model and setting adds a layer of its own, so a new
model never rewrites the existing files. The page opens the base, the layers it wants and a layout by URL, and same recording ids merge.
"""
from __future__ import annotations

from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import threading

import numpy as np
from PIL import Image

from . import colors, config, teachers

APP = "bench"
ADE_SCENE_PX = 512
ADE_MAP_PX = 128
FRAME_SIZE = (256, 256)       # tracking frames: the centre square the model and the scorer see. Drawing takes each page's own
                              # frame size (frame_geometry), so pages of whole squashed frames (427 x 240) still line up.
MASK_SIZE = (128, 128)
ACTION_PX = 256
FIRST, SECOND, THIRD, GRAY = (42, 120, 214), (235, 104, 52), (27, 175, 122), (137, 135, 129)
LOOK_NOW, LOOK_EARLIER = (235, 104, 52, 255), (255, 255, 255, 255)
OBJECT_COLORS = [(235, 104, 52, 255), (42, 120, 214, 255), (27, 175, 122, 255), (237, 161, 0, 255), (232, 123, 164, 255), (0, 131, 0, 255), (98, 80, 214, 255), (227, 73, 72, 255)]


def dataset_dir(task: str) -> Path:
    return config.viewer_dir() / task


def base_path(task: str, sample: str, teacher: str | None = None) -> Path:
    """The recording of what models of one teacher share (frames, truth, that teacher's side): base/<sample>.rrd for the default teacher,
    as before teachers were plural; base/<teacher>/<sample>.rrd for any other (bench/teachers.py)."""
    if teacher and teacher != teachers.DEFAULT:
        return dataset_dir(task) / "base" / teacher / f"{sample}.rrd"
    return dataset_dir(task) / "base" / f"{sample}.rrd"


def layer_path(task: str, key: str, setting: str, sample: str) -> Path:
    return dataset_dir(task) / "layers" / f"{key}__{setting}" / f"{sample}.rrd"


@contextmanager
def recording(path: Path, sample: str):
    """A recording written under a temporary name and moved into place whole, so a half-written file is never served."""
    import rerun as rr

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.{threading.get_ident()}.rrd")
    rec = rr.RecordingStream(application_id=APP, recording_id=sample)
    rec.save(str(temporary))
    yield rec
    rec.flush()
    rec.disconnect()
    temporary.replace(path)


def palette_png(picture: np.ndarray, palette: list[tuple[int, int, int]], size: tuple[int, int] | None = None) -> bytes:
    """A small picture of categories; value 0 is transparent."""
    image = Image.fromarray(picture.astype(np.uint8), "P")
    if size:
        image = image.resize(size, Image.NEAREST)
    image.putpalette([0, 0, 0, *[channel for color in palette for channel in color]])
    buffer = io.BytesIO()
    image.save(buffer, "PNG", transparency=0)
    return buffer.getvalue()


def overlap_categories(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """1 where prediction and truth name the same object, 2 where only the prediction does, 3 where only the truth does."""
    picture = np.zeros(truth.shape, np.uint8)
    picture[(truth != 0) & (prediction != truth)] = 3
    picture[(prediction != 0) & (prediction != truth)] = 2
    picture[(prediction != 0) & (prediction == truth)] = 1
    return picture


def right_and_wrong(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """On labelled pixels: 1 right class, 2 wrong class."""
    picture = np.zeros(truth.shape, np.uint8)
    picture[(truth != 0) & (prediction == truth)] = 1
    picture[(truth != 0) & (prediction != truth)] = 2
    return picture


def unpack(blob: np.ndarray, sizes: np.ndarray) -> list[bytes]:
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    return [blob[offsets[i]:offsets[i + 1]].tobytes() for i in range(len(sizes))]


def object_labels():
    import rerun as rr

    return rr.AnnotationContext([(0, "background", (0, 0, 0, 0))] + [(i, f"object {i}", color) for i, color in enumerate(OBJECT_COLORS, 1)])


def frame_geometry(data) -> tuple[int, int]:
    """(width, height) of a tracking page's frames, from its first stored frame. The looks, windows and maps are drawn in these pixels."""
    first = unpack(data["frame_bytes"], data["frame_sizes"][:1])[0]
    return Image.open(io.BytesIO(first)).size


def mask_scale(size: tuple[int, int], mask_shape: tuple[int, ...]):
    """Masks are stored smaller than the frame, to keep the files small: stretch them over the frame."""
    import rerun as rr

    return rr.Transform3D(scale=[size[0] / mask_shape[-1], size[1] / mask_shape[-2], 1.0])


def log_series(rec, prefix: str, name: str, frames, values) -> None:
    import rerun as rr

    for t, value in zip(frames, values, strict=True):
        rec.set_time("frame", sequence=int(t))
        rec.log(f"{prefix}/plots/{name}", rr.Scalars(float(value)))


def mean_over_objects(table: str) -> np.ndarray:
    """(frames) mean over the objects scored at each frame, of a JSON table {object: [value per frame, None where not scored]}."""
    values = np.array([[np.nan if v is None else v for v in row] for row in json.loads(table).values()], dtype=np.float64)
    with np.errstate(all="ignore"):
        return np.nanmean(values, axis=0) if len(values) else values


def log_page_series(rec, prefix: str, data) -> None:
    j, f = mean_over_objects(str(data["j_frames"])), mean_over_objects(str(data["f_frames"]))
    log_series(rec, prefix, "j", range(1, len(j) + 1), 100 * j)
    log_series(rec, prefix, "f", range(1, len(f) + 1), 100 * f)
    log_series(rec, prefix, "change", range(1, len(data["change"]) + 1), data["change"])


# FLOPs (flops.json, tools/measure_flops.py): cumulative GFLOPs on the timeline. A glimpse model adds its looks and one read per output; the
# teacher, a one-pass model, reads the whole scene once (a flat line on stills) or once per frame on video. Heads are not counted.
TEACHER_INPUT = {"tracking": "512x512", "segmentation": "512x512", "classification": "512x512", "depth": "512x512", "action": "256x256"}
STILL_READS = range(1, 22)


def flops_table() -> dict:
    path = config.CODE_ROOT / "flops.json"
    return json.loads(path.read_text()) if path.exists() else {"glimpse_models": {}, "one_pass": {}}


def look_total(key: str, setting: str, task: str | None, looks: int) -> float | None:
    """GFLOPs of one output after `looks` looks of the setting (record.cost_of: a MULTI policy's looks each at its own fixation count)."""
    from . import policies, record

    names = sorted(policies.GUIDED + policies.BOXED + policies.MULTI + policies.POLICIES + policies.PRIORS, key=len, reverse=True)
    policy = next((p for p in names if setting == p.replace("-", "_") or setting.startswith(p.replace("-", "_") + "_")), None)
    for rec in record.all_records():
        if rec["model_key"] == key:
            return record.cost_of(record.flops_of(rec["model_id"], policy, task), looks, policy)
    return None


def look_costs(key: str, setting: str = "", task: str | None = None) -> tuple[float, float] | None:
    """(GFLOPs per look, per read) of the model with this key, a look at the setting's look policy (its name's first part) where measured
    per policy, and on a still-image task at the model's still_passes (record.flops_of); None when not measured."""
    from . import policies, record

    names = sorted(policies.GUIDED + policies.BOXED + policies.MULTI + policies.POLICIES + policies.PRIORS, key=len, reverse=True)      # Obj-MF-Tile before Obj-MF-Overlap
    policy = next((p for p in names if setting == p.replace("-", "_") or setting.startswith(p.replace("-", "_") + "_")), None)    # settings write U-IID as U_IID
    for rec in record.all_records():
        if rec["model_key"] == key:
            entry = record.flops_of(rec["model_id"], policy, task)
            return (entry["per_look"], entry.get("read", 0.0)) if entry else None
    return None


def teacher_cost(kind: str, teacher: str | None = None) -> float | None:
    """The teacher's one pass at the task's input, from flops.json ("<label> 512x512", bench/teachers.py)."""
    return flops_table()["one_pass"].get(f"{teachers.get(teacher).label} {TEACHER_INPUT[kind]}")


def log_flops(rec, path: str, timeline: str, points) -> None:
    import rerun as rr

    for t, value in points:
        rec.set_time(timeline, sequence=int(t))
        rec.log(path, rr.Scalars(float(value)))


# Tracking.

def write_tracking_base(task: str, sample: str, shared: Path, teacher: str | None = None) -> None:
    """Shared by all models on one video: frames, truth and the teacher's whole page, on the frame timeline."""
    import rerun as rr

    with np.load(shared, allow_pickle=False) as data, recording(base_path(task, sample, teacher), sample) as rec:
        rec.send_recording_name(sample)
        rec.log("/blank", rr.TextDocument(""), static=True)      # what the grid's empty cells show
        rec.log("/", object_labels(), static=True)
        size = frame_geometry(data)
        truth, labels, rgb = data["truth"], data["labels"], data["feature_rgb"]
        rec.log("/truth", mask_scale(size, truth.shape), static=True)
        rec.log("/teacher/mask", mask_scale(size, labels.shape), static=True)
        frames = unpack(data["frame_bytes"], data["frame_sizes"])
        boundary = unpack(data["boundary_bytes"], data["boundary_sizes"])
        for t, frame in enumerate(frames):
            rec.set_time("frame", sequence=t)
            rec.log("/frame", rr.EncodedImage(contents=frame, media_type="image/jpeg"))
            rec.log("/truth", rr.SegmentationImage(truth[t], opacity=0.6))
            rec.log("/teacher/feature", rr.Image(rgb[t]))
            rec.log("/teacher/mask", rr.SegmentationImage(labels[t], opacity=0.6))
            rec.log("/teacher/boundary", rr.EncodedImage(contents=boundary[t], media_type="image/png", draw_order=1.0))
            overlap = palette_png(overlap_categories(labels[t], truth[t]), [FIRST, SECOND, THIRD], size)
            rec.log("/teacher/overlap", rr.EncodedImage(contents=overlap, media_type="image/png", draw_order=1.0, opacity=0.8))
        log_page_series(rec, "/teacher", data)
        if teacher_cost("tracking", teacher):
            log_flops(rec, "/teacher/plots/flops", "frame", [(t, (t + 1) * teacher_cost("tracking", teacher)) for t in range(len(frames))])


def write_tracking_layer(task: str, key: str, setting: str, sample: str, page: Path, shared: Path, fovea_share: float | None) -> None:
    """One model, one setting (policy, K, state) on one video. fovea_share: the fine region as a share of the scene, or None to use each look's own window."""
    import rerun as rr

    with np.load(shared, allow_pickle=False) as data:
        truth = data["truth"]
        width, height = frame_geometry(data)
    prefix = f"/{key}/{setting}"
    with np.load(page, allow_pickle=False) as data, recording(layer_path(task, key, setting, sample), sample) as rec:
        labels, rgb, looks = data["labels"], data["feature_rgb"], data["looks"]
        rec.log(f"{prefix}/mask", mask_scale((width, height), labels.shape), static=True)
        boundary = unpack(data["boundary_bytes"], data["boundary_sizes"])
        x, y = (looks[..., 1] + 1) / 2 * width, (looks[..., 0] + 1) / 2 * height
        sides = np.full(looks.shape[:2], fovea_share) if fovea_share else looks[..., 2]
        for t in range(len(labels)):
            rec.set_time("frame", sequence=t)
            rec.log(f"{prefix}/mask", rr.SegmentationImage(labels[t], opacity=0.6))
            rec.log(f"{prefix}/feature", rr.Image(rgb[t]))
            rec.log(f"{prefix}/looks", rr.Points2D(np.stack([x[t], y[t]], -1), radii=rr.Radius.ui_points(4.0), colors=LOOK_NOW))
            rec.log(f"{prefix}/fovea", rr.Boxes2D(centers=np.stack([x[t], y[t]], -1), half_sizes=np.stack([sides[t] * width / 2, sides[t] * height / 2], -1), colors=LOOK_NOW))
            overlap = palette_png(overlap_categories(labels[t], truth[t]), [FIRST, SECOND, THIRD], (width, height))
            rec.log(f"{prefix}/overlap", rr.EncodedImage(contents=overlap, media_type="image/png", draw_order=1.0, opacity=0.8))
            rec.log(f"{prefix}/boundary", rr.EncodedImage(contents=boundary[t], media_type="image/png", draw_order=1.0))
        log_page_series(rec, prefix, data)
        if look_costs(key, setting, task):
            per_look, read = look_costs(key, setting, task)
            log_flops(rec, f"{prefix}/plots/flops", "frame", [(t, (t + 1) * look_total(key, setting, task, looks.shape[1])) for t in range(len(labels))])


# Segmentation.

def write_segmentation_base(task: str, sample: str, shared: Path, classes: list[str], teacher: str | None = None) -> None:
    import rerun as rr

    with np.load(shared, allow_pickle=False) as data, recording(base_path(task, sample, teacher), sample) as rec:
        rec.send_recording_name(sample)
        rec.log("/blank", rr.TextDocument(""), static=True)      # what the grid's empty cells show
        rec.log("/", rr.AnnotationContext([(0, "unlabelled", (0, 0, 0, 0))] + [(i + 1, name) for i, name in enumerate(classes)]), static=True)
        rec.log("/original", rr.EncodedImage(contents=data["original_jpeg"].tobytes(), media_type="image/jpeg"), static=True)
        rec.log("/scene", rr.EncodedImage(contents=data["scene_jpeg"].tobytes(), media_type="image/jpeg"), static=True)
        rec.log("/truth", rr.SegmentationImage(data["truth"]), static=True)
        rec.log("/teacher/feature", rr.Image(data["feature_rgb"]), static=True)
        rec.log("/teacher/segmentation", rr.SegmentationImage(data["segmentation"]), static=True)
        rec.log("/teacher/right", rr.EncodedImage(contents=palette_png(right_and_wrong(data["segmentation"], data["truth"]), [FIRST, SECOND]), media_type="image/png"), static=True)
        for n in STILL_READS:          # the teacher reads the scene once: a flat line on the mIoU chart beside the model's
            rec.set_time("glimpse", sequence=int(n))
            rec.log("/teacher/plots/miou", rr.Scalars(float(data["miou"])))
        if teacher_cost("segmentation", teacher):
            log_flops(rec, "/teacher/plots/flops", "glimpse", [(n, teacher_cost("segmentation", teacher)) for n in STILL_READS])


def write_segmentation_layer(task: str, key: str, setting: str, sample: str, page: Path, shared: Path, fovea_share: float | None) -> None:
    import rerun as rr

    with np.load(shared, allow_pickle=False) as data:
        truth = data["truth"]
    prefix = f"/{key}/{setting}"
    with np.load(page, allow_pickle=False) as data, recording(layer_path(task, key, setting, sample), sample) as rec:
        looks, reads = data["looks"], data["reads"]
        centres = (looks[:, [1, 0]] + 1) / 2 * ADE_SCENE_PX
        half = (np.full(len(looks), fovea_share) if fovea_share else looks[:, 2]) * ADE_SCENE_PX / 2
        for r, n in enumerate(reads):
            n = int(n)
            rec.set_time("glimpse", sequence=n)
            kinds = [LOOK_EARLIER] * (n - 1) + [LOOK_NOW]
            rec.log(f"{prefix}/looks", rr.Points2D(centres[:n], radii=rr.Radius.ui_points(4.0), colors=kinds))
            rec.log(f"{prefix}/fovea", rr.Boxes2D(centers=centres[:n], half_sizes=np.stack([half[:n], half[:n]], -1), colors=kinds))
            rec.log(f"{prefix}/feature", rr.Image(data["feature_rgb"][r]))
            rec.log(f"{prefix}/cosine", rr.Image(colors.ramp_rgb(data["cosine_map"][r].astype(np.float32), 0.5, 1.0)))
            rec.log(f"{prefix}/segmentation", rr.SegmentationImage(data["segmentation"][r]))
            rec.log(f"{prefix}/right", rr.EncodedImage(contents=palette_png(right_and_wrong(data["segmentation"][r], truth), [FIRST, SECOND]), media_type="image/png"))
            rec.log(f"{prefix}/plots/cosine", rr.Scalars(float(data["cosine"][r])))
            rec.log(f"{prefix}/plots/miou", rr.Scalars(float(data["miou"][r])))
        if look_costs(key, setting, task):
            per_look, read = look_costs(key, setting, task)
            log_flops(rec, f"{prefix}/plots/flops", "glimpse", [(n, look_total(key, setting, task, int(n))) for n in reads])


# Classification.

def write_classification_base(task: str, sample: str, shared: Path, reads: list[int], teacher: str | None = None) -> None:
    import rerun as rr

    with np.load(shared, allow_pickle=False) as data, recording(base_path(task, sample, teacher), sample) as rec:
        rec.send_recording_name(sample)
        rec.log("/blank", rr.TextDocument(""), static=True)      # what the grid's empty cells show
        rec.log("/original", rr.EncodedImage(contents=data["original_jpeg"].tobytes(), media_type="image/jpeg"), static=True)
        rec.log("/scene", rr.EncodedImage(contents=data["scene_jpeg"].tobytes(), media_type="image/jpeg"), static=True)
        rec.log("/teacher/feature", rr.Image(data["feature_rgb"]), static=True)
        for n in reads:
            rec.set_time("glimpse", sequence=int(n))
            rec.log("/teacher/plots/right", rr.Scalars(100 * float(data["right_share"])))
        if teacher_cost("classification", teacher):
            log_flops(rec, "/teacher/plots/flops", "glimpse", [(n, teacher_cost("classification", teacher)) for n in reads])


def write_classification_layer(task: str, key: str, setting: str, sample: str, page: Path, shared: Path, fovea_share: float | None) -> None:
    import rerun as rr

    prefix = f"/{key}/{setting}"
    with np.load(page, allow_pickle=False) as data, recording(layer_path(task, key, setting, sample), sample) as rec:
        looks, reads = data["looks"], data["reads"]
        centres = (looks[:, [1, 0]] + 1) / 2 * ADE_SCENE_PX
        half = (np.full(len(looks), fovea_share) if fovea_share else looks[:, 2]) * ADE_SCENE_PX / 2
        for r, n in enumerate(reads):
            n = int(n)
            rec.set_time("glimpse", sequence=n)
            kinds = [LOOK_EARLIER] * (n - 1) + [LOOK_NOW]
            rec.log(f"{prefix}/looks", rr.Points2D(centres[:n], radii=rr.Radius.ui_points(4.0), colors=kinds))
            rec.log(f"{prefix}/fovea", rr.Boxes2D(centers=centres[:n], half_sizes=np.stack([half[:n], half[:n]], -1), colors=kinds))
            rec.log(f"{prefix}/feature", rr.Image(data["feature_rgb"][r]))
            rec.log(f"{prefix}/cosine", rr.Image(colors.ramp_rgb(data["cosine_map"][r].astype(np.float32), 0.5, 1.0)))
            rec.log(f"{prefix}/plots/cosine", rr.Scalars(float(data["cosine"][r])))
            rec.log(f"{prefix}/plots/cls_cosine", rr.Scalars(float(data["cls_cosine"][r])))
            rec.log(f"{prefix}/plots/right", rr.Scalars(100 * float(data["right_share"][r])))
        if look_costs(key, setting, task):
            per_look, read = look_costs(key, setting, task)
            log_flops(rec, f"{prefix}/plots/flops", "glimpse", [(n, look_total(key, setting, task, int(n))) for n in reads])


# Depth.

def depth_rgb(values: np.ndarray, top: float) -> np.ndarray:
    """Depth stored as 0-255 over 10 m; the colour scale is the scene's own, so that near and far differ. No reading stays gray."""
    picture = colors.ramp_rgb(values, 0, top)
    picture[values == 0] = (243, 243, 240)
    return picture


def error_rgb(values: np.ndarray) -> np.ndarray:
    picture = colors.ramp_rgb(values, 0, 255, colors.ORANGE)
    picture[values == 0] = (243, 243, 240)
    return picture


def write_depth_base(task: str, sample: str, shared: Path, reads: list[int], teacher: str | None = None) -> None:
    import rerun as rr

    with np.load(shared, allow_pickle=False) as data, recording(base_path(task, sample, teacher), sample) as rec:
        top = float(data["truth"].max()) * 1.03
        rec.send_recording_name(sample)
        rec.log("/blank", rr.TextDocument(""), static=True)      # what the grid's empty cells show
        rec.log("/original", rr.EncodedImage(contents=data["original_jpeg"].tobytes(), media_type="image/jpeg"), static=True)
        rec.log("/scene", rr.EncodedImage(contents=data["scene_jpeg"].tobytes(), media_type="image/jpeg"), static=True)
        rec.log("/truth", rr.Image(depth_rgb(data["truth"], top)), static=True)
        rec.log("/teacher/feature", rr.Image(data["feature_rgb"]), static=True)
        rec.log("/teacher/depth", rr.Image(depth_rgb(data["depth"], top)), static=True)
        rec.log("/teacher/error", rr.Image(error_rgb(data["error"])), static=True)
        for n in reads:
            rec.set_time("glimpse", sequence=int(n))
            rec.log("/teacher/plots/rmse", rr.Scalars(float(data["rmse"])))
        if teacher_cost("depth", teacher):
            log_flops(rec, "/teacher/plots/flops", "glimpse", [(n, teacher_cost("depth", teacher)) for n in reads])


def write_depth_layer(task: str, key: str, setting: str, sample: str, page: Path, shared: Path, fovea_share: float | None) -> None:
    import rerun as rr

    with np.load(shared, allow_pickle=False) as data:
        top = float(data["truth"].max()) * 1.03
    prefix = f"/{key}/{setting}"
    with np.load(page, allow_pickle=False) as data, recording(layer_path(task, key, setting, sample), sample) as rec:
        looks, reads = data["looks"], data["reads"]
        centres = (looks[:, [1, 0]] + 1) / 2 * ADE_SCENE_PX
        half = (np.full(len(looks), fovea_share) if fovea_share else looks[:, 2]) * ADE_SCENE_PX / 2
        for r, n in enumerate(reads):
            n = int(n)
            rec.set_time("glimpse", sequence=n)
            kinds = [LOOK_EARLIER] * (n - 1) + [LOOK_NOW]
            rec.log(f"{prefix}/looks", rr.Points2D(centres[:n], radii=rr.Radius.ui_points(4.0), colors=kinds))
            rec.log(f"{prefix}/fovea", rr.Boxes2D(centers=centres[:n], half_sizes=np.stack([half[:n], half[:n]], -1), colors=kinds))
            rec.log(f"{prefix}/feature", rr.Image(data["feature_rgb"][r]))
            rec.log(f"{prefix}/cosine", rr.Image(colors.ramp_rgb(data["cosine_map"][r].astype(np.float32), 0.5, 1.0)))
            rec.log(f"{prefix}/depth", rr.Image(depth_rgb(data["depth"][r], top)))
            rec.log(f"{prefix}/error", rr.Image(error_rgb(data["error"][r])))
            rec.log(f"{prefix}/plots/cosine", rr.Scalars(float(data["cosine"][r])))
            rec.log(f"{prefix}/plots/rmse", rr.Scalars(float(data["rmse"][r])))
        if look_costs(key, setting, task):
            per_look, read = look_costs(key, setting, task)
            log_flops(rec, f"{prefix}/plots/flops", "glimpse", [(n, look_total(key, setting, task, int(n))) for n in reads])


# Action recognition.

def attention_rgb(values: np.ndarray) -> np.ndarray:
    return colors.ramp_rgb(np.asarray(values, dtype=np.float32), 0, 1)


def write_action_base(task: str, sample: str, shared: Path, teacher: str | None = None) -> None:
    import rerun as rr

    with np.load(shared, allow_pickle=False) as data, recording(base_path(task, sample, teacher), sample) as rec:
        rec.send_recording_name(sample)
        rec.log("/blank", rr.TextDocument(""), static=True)      # what the grid's empty cells show
        frames = unpack(data["frame_bytes"], data["frame_sizes"])
        for t, frame in enumerate(frames):
            rec.set_time("frame", sequence=t)
            rec.log("/frame", rr.EncodedImage(contents=frame, media_type="image/jpeg"))
            rec.log("/teacher/feature", rr.Image(data["feature_rgb"][t]))
            if "attention" in data.files:    # absent while only the model's own probe has run
                rec.log("/teacher/attention", rr.Image(attention_rgb(data["attention"][t])))
        if teacher_cost("action", teacher):
            log_flops(rec, "/teacher/plots/flops", "frame", [(t, (t + 1) * teacher_cost("action", teacher)) for t in range(len(frames))])


def write_action_layer(task: str, key: str, setting: str, sample: str, page: Path, shared: Path, fovea_share: float | None) -> None:
    import rerun as rr

    prefix = f"/{key}/{setting}"
    side = ACTION_PX
    with np.load(page, allow_pickle=False) as data, recording(layer_path(task, key, setting, sample), sample) as rec:
        looks = data["looks"]
        x, y = (looks[..., 1] + 1) / 2 * side, (looks[..., 0] + 1) / 2 * side
        half = (np.full(looks.shape[:2], fovea_share) if fovea_share else looks[..., 2]) * side / 2
        for t in range(len(looks)):
            rec.set_time("frame", sequence=t)
            rec.log(f"{prefix}/looks", rr.Points2D(np.stack([x[t], y[t]], -1), radii=rr.Radius.ui_points(4.0), colors=LOOK_NOW))
            rec.log(f"{prefix}/fovea", rr.Boxes2D(centers=np.stack([x[t], y[t]], -1), half_sizes=np.stack([half[t], half[t]], -1), colors=LOOK_NOW))
            rec.log(f"{prefix}/feature", rr.Image(data["feature_rgb"][t]))
            rec.log(f"{prefix}/attention", rr.Image(attention_rgb(data["attention"][t])))
        if look_costs(key, setting, task):
            per_look, read = look_costs(key, setting, task)
            log_flops(rec, f"{prefix}/plots/flops", "frame", [(t, (t + 1) * look_total(key, setting, task, looks.shape[1])) for t in range(len(looks))])


# Layouts. picks: (model key, setting, what to call it), one or two.
#
# Every task is one grid of views. Tracking, segmentation and depth: a row is one source (the shared input and truth, the
# teacher, then each model), so what one source makes reads along its row, and a column is one step (input, output features, task output,
# score), so what is compared sits one above the other. ImageNet and SSv2 keep a step per row and a source per column.

PLAYBACK_FPS = 5        # glimpses or frames per second when the time panel plays: slow enough to follow the maps change


def _series_overrides(paths_and_names: list[tuple[str, str, tuple[int, int, int]]]) -> dict:
    import rerun as rr

    return {path: rr.SeriesLines.from_fields(names=[name], colors=[color]) for path, name, color in paths_and_names}


def _chart(name: str, leaf: str, picks: list[tuple[str, str, str]], teacher: bool = True):
    import rerun.blueprint as rrb

    lines = [(f"/teacher/plots/{leaf}", "teacher", GRAY)] if teacher else []
    lines += [(f"/{key}/{setting}/plots/{leaf}", label, color) for (key, setting, label), color in zip(picks, (FIRST, SECOND), strict=False)]
    return rrb.TimeSeriesView(name=name, origin="/", contents=[line[0] for line in lines], overrides=_series_overrides(lines))


def _models(picks: list[tuple[str, str, str]]) -> list[tuple[str, str]]:
    """(entity prefix, name in panel titles) per model: "model" alone, A and B side by side."""
    if len(picks) == 1:
        return [(f"/{picks[0][0]}/{picks[0][1]}", "model")]
    return [(f"/{key}/{setting}", letter) for (key, setting, _), letter in zip(picks, "AB", strict=False)]


def _grid(cells: list[list], charts, timeline: str):
    """cells: rows of views, None where a source has nothing at that step. A column or a row with nothing at all is left out; an empty
    cell keeps its place with a blank view, so the columns stay aligned."""
    import rerun.blueprint as rrb

    cells = [row for row in cells if any(cell is not None for cell in row)]
    width = max(len(row) for row in cells)
    used = [c for c in range(width) if any(c < len(row) and row[c] is not None for row in cells)]
    blank = lambda: rrb.TextDocumentView(name=" ", origin="/blank")  # noqa: E731
    rows = [rrb.Horizontal(*[row[c] if c < len(row) and row[c] is not None else blank() for c in used]) for row in cells]
    if charts is not None:
        rows.append(charts)
    shares = [3] * len(cells) + ([2] if charts is not None else [])
    return rrb.Blueprint(rrb.Vertical(*rows, row_shares=shares), rrb.TimePanel(timeline=timeline, state="collapsed", fps=PLAYBACK_FPS), rrb.BlueprintPanel(state="collapsed"), rrb.SelectionPanel(state="collapsed"))


def tracking_layout(picks: list[tuple[str, str, str]]):
    """3 x 5 (4 x 5 with a second model): rows shared, teacher, model; columns input, output, mask, J, F."""
    import rerun.blueprint as rrb

    on_frame = lambda name, *paths: rrb.Spatial2DView(name=name, origin="/", contents=["/frame", *paths])  # noqa: E731     # fits each page's frame
    view = lambda name, origin: rrb.Spatial2DView(name=name, origin=origin)  # noqa: E731
    models = _models(picks)
    cells = [
        [None, None, on_frame("4 truth", "/truth"), None, None],
        [on_frame("2 teacher input: whole frame"), view("3 teacher output", "/teacher/feature"), on_frame("4 teacher mask", "/teacher/mask"),
         on_frame("5 teacher J: overlap", "/teacher/overlap"), on_frame("5 teacher F: boundary", "/teacher/boundary")],
        *[[on_frame(f"2 {name} looks", f"{p}/looks", f"{p}/fovea"), view(f"3 {name} output", f"{p}/feature"), on_frame(f"4 {name} mask", f"{p}/mask"),
           on_frame(f"5 {name} J: overlap", f"{p}/overlap"), on_frame(f"5 {name} F: boundary", f"{p}/boundary")] for p, name in models],
    ]
    charts = rrb.Horizontal(_chart("3 change from the last frame", "change", picks), _chart("5 J by frame", "j", picks), _chart("5 F by frame", "f", picks), _chart("cumulative GFLOPs", "flops", picks))
    return _grid(cells, charts, "frame")


def _still_views(picks, scene_px: int):
    """The views every still-image task shows: the photo, each source's input and output, and each model's cosine to the teacher, the
    cosines side by side in one cell when two models are compared."""
    import rerun.blueprint as rrb

    bounds = rrb.VisualBounds2D(x_range=[0, scene_px], y_range=[0, scene_px])
    view = lambda name, origin: rrb.Spatial2DView(name=name, origin=origin)  # noqa: E731
    on_scene = lambda name, *paths: rrb.Spatial2DView(name=name, origin="/", contents=["/scene", *paths], visual_bounds=bounds)  # noqa: E731
    models = _models(picks)
    cosines = [view(f"3 {name} cosine to the teacher", f"{p}/cosine") for p, name in models]
    return {"view": view, "models": models, "photo": view("1 photo", "/original"), "cosine": cosines[0] if len(cosines) == 1 else rrb.Horizontal(*cosines),
            "teacher_input": on_scene("2 teacher input: whole scene"), "teacher_output": view("3 teacher output", "/teacher/feature"),
            "looks": [on_scene(f"2 {name} looks", f"{p}/looks", f"{p}/fovea") for p, name in models], "outputs": [view(f"3 {name} output", f"{p}/feature") for p, name in models]}


def _still_rows(picks, scene_px: int, task_steps: list[tuple[str, str | None, str | None, str]]):
    """Segmentation and depth, 3 x 4: rows shared, teacher, model; columns input, output (the model's cosine to the teacher on top, where
    the shared row has nothing), then the task's own steps. task_steps: (step and name, shared entity or None, teacher entity or None, model leaf)."""
    v = _still_views(picks, scene_px)
    view = v["view"]
    shared = [v["photo"], v["cosine"]]
    teacher = [v["teacher_input"], v["teacher_output"]]
    models = [[looks, output] for looks, output in zip(v["looks"], v["outputs"], strict=True)]
    for title, shared_entity, teacher_entity, leaf in task_steps:
        step, what = title.split(" ", 1)
        shared.append(view(f"{step} {shared_entity.strip('/')}", shared_entity) if shared_entity else None)
        teacher.append(view(f"{step} teacher {what}", teacher_entity) if teacher_entity else None)
        for row, (p, name) in zip(models, v["models"], strict=True):
            row.append(view(f"{step} {name} {what}", f"{p}/{leaf}"))
    return [shared, teacher, *models]


def segmentation_layout(picks: list[tuple[str, str, str]]):
    import rerun.blueprint as rrb

    cells = _still_rows(picks, ADE_SCENE_PX, [("4 segmentation", "/truth", "/teacher/segmentation", "segmentation"), ("5 right and wrong", None, "/teacher/right", "right")])
    charts = rrb.Horizontal(_chart("3 cosine to the teacher, this image", "cosine", picks, teacher=False), _chart("5 mIoU, this image", "miou", picks), _chart("cumulative GFLOPs", "flops", picks))
    return _grid(cells, charts, "glimpse")


def classification_layout(picks: list[tuple[str, str, str]]):
    """2 x 3: inputs above outputs, columns shared, teacher, model; the model's cosine to the teacher bottom left, under the photo."""
    import rerun.blueprint as rrb

    v = _still_views(picks, ADE_SCENE_PX)
    cells = [[v["photo"], v["teacher_input"], *v["looks"]], [v["cosine"], v["teacher_output"], *v["outputs"]]]
    charts = rrb.Horizontal(_chart("3 cells: cosine to the teacher", "cosine", picks, teacher=False), _chart("3 CLS: cosine to the teacher", "cls_cosine", picks, teacher=False), _chart("4 share of the right class, %", "right", picks), _chart("cumulative GFLOPs", "flops", picks))
    return _grid(cells, charts, "glimpse")


def depth_layout(picks: list[tuple[str, str, str]]):
    import rerun.blueprint as rrb

    cells = _still_rows(picks, ADE_SCENE_PX, [("4 depth", "/truth", "/teacher/depth", "depth"), ("5 error", None, "/teacher/error", "error")])
    charts = rrb.Horizontal(_chart("3 cosine to the teacher, this image", "cosine", picks, teacher=False), _chart("5 RMSE, this image, lower is better", "rmse", picks), _chart("cumulative GFLOPs", "flops", picks))
    return _grid(cells, charts, "glimpse")


def action_layout(picks: list[tuple[str, str, str]]):
    import rerun.blueprint as rrb

    bounds = rrb.VisualBounds2D(x_range=[0, ACTION_PX], y_range=[0, ACTION_PX])
    on_frame = lambda name, *paths: rrb.Spatial2DView(name=name, origin="/", contents=["/frame", *paths], visual_bounds=bounds)  # noqa: E731
    view = lambda name, origin: rrb.Spatial2DView(name=name, origin=origin)  # noqa: E731
    models = _models(picks)
    cells = [
        [None, on_frame("2 teacher input: whole frame"), *[on_frame(f"2 {name} looks", f"{p}/looks", f"{p}/fovea") for p, name in models]],
        [None, view("3 teacher output", "/teacher/feature"), *[view(f"3 {name} output", f"{p}/feature") for p, name in models]],
        [None, view("4 teacher attention", "/teacher/attention"), *[view(f"4 {name} attention", f"{p}/attention") for p, name in models]],
    ]
    return _grid(cells, rrb.Horizontal(_chart("cumulative GFLOPs", "flops", picks)), "frame")
