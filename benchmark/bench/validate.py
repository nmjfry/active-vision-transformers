"""Checks of an exported model folder (the layout of SUBMISSION.md, outputs/). Every sample is read.

Hard failures make no record. The thresholds were set on the first real model and a planted-error test (tests/test_plants.py):
cosine against another scene is 0.54-0.58 for raw features and under 0.01 for standardised ones; the position contrast below is
0.52 at the true place against 0.19 with row and column swapped and 0.15 at another scene's place.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from . import teachers

INDEX_COLUMNS = ["scene_id", "scene_file", "strategy", "n_glimpses", "fixations_px_xy", "features_file", "scene_index", "count_index"]
RAW_FLOOR = 0.2      # DINOv3 ViT-B/16's; a model of another teacher is held to that teacher's (bench/teachers.py, raw_floor)
STANDARDISED_CEILING = 0.1
ORDER_SHARE = 0.9
POSITION_MARGIN = 0.1
ERROR_TOLERANCE = 0.002
FOVEA_RADIUS_PX = 160


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    hard: bool = True


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (unit(a) * unit(b)).sum(-1)


def read_index(path: Path) -> list[dict]:
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["fixations"] = json.loads(row["fixations_px_xy"])
        row["n_glimpses"], row["scene_index"], row["count_index"] = int(row["n_glimpses"]), int(row["scene_index"]), int(row["count_index"])
    return rows


def readme_errors(folder: Path) -> dict[str, list[float]]:
    """The error table of the README, if it has one: strategy -> values after each count."""
    path = folder / "README.md"
    if not path.exists():
        return {}
    found = {}
    for line in path.read_text().splitlines():
        match = re.match(r"^\|\s*(\w+)\s*\|((?:\s*\d\.\d+\s*\|)+)\s*$", line)
        if match:
            found[match.group(1)] = [float(v) for v in match.group(2).strip(" |").split("|")]
    return found


def position_contrast(change: np.ndarray, place_xy, scene_px: int) -> float:
    """How much more the output changed near a place than elsewhere, relative to its mean change. change (G, G)."""
    grid = change.shape[0]
    cell = scene_px / grid
    yy, xx = np.mgrid[0:grid, 0:grid]
    near = np.hypot((xx + 0.5) * cell - place_xy[0], (yy + 0.5) * cell - place_xy[1]) <= FOVEA_RADIUS_PX
    if not near.any() or near.all():
        return float("nan")
    return float((change[near].mean() - change[~near].mean()) / max(change.mean(), 1e-9))


def validate_export(folder: Path, record: dict, stats: dict | None) -> tuple[list[Check], dict]:
    """Returns the checks, and per strategy the cosine and standardised error by scene and glimpse count."""
    checks: list[Check] = []
    outputs = folder / "outputs"
    add = lambda name, ok, detail, hard=True: checks.append(Check(name, bool(ok), detail, hard))
    if not (outputs / "index.csv").exists():      # SUBMISSION.md section 2: exported maps are optional
        add("exported maps", True, "none handed over: the cluster jobs check the model's outputs on the benchmark data", hard=False)
        return checks, {}
    meta = json.loads((outputs / "meta.json").read_text())
    S, G = int(record["scene_px"]), int(record["output_grid"])
    spec = teachers.of(record)      # the model's teacher: its width, and the floor of the raw-space check
    D, floor = spec.dim, spec.raw_floor

    # The index against the arrays.
    with open(outputs / "index.csv", newline="") as handle:
        header = next(csv.reader(handle))
    add("index columns", header == INDEX_COLUMNS, f"{header}")
    rows = read_index(outputs / "index.csv")
    strategies, counts, n_scenes = sorted(meta["strategies"]), list(meta["counts"]), int(meta["n_scenes"])
    expected = n_scenes * len(counts) * len(strategies)
    add("index rows", len(rows) == expected, f"{len(rows)} rows, expected {n_scenes} scenes x {len(counts)} counts x {len(strategies)} strategies = {expected}")
    keys = {(r["strategy"], r["scene_index"], r["count_index"]) for r in rows}
    add("index rows unique", len(keys) == len(rows), f"{len(keys)} distinct of {len(rows)}")
    add("every scene and count listed", keys == {(s, i, c) for s in strategies for i in range(n_scenes) for c in range(len(counts))}, "against meta.json")

    arrays, shape_ok = {}, True
    for strategy in strategies:
        array = np.load(outputs / f"{strategy}_features.npy", mmap_mode="r")
        wanted = (n_scenes, len(counts), G, G, D)
        if array.shape != wanted or array.dtype.str != "<f2":
            shape_ok = False
        add(f"{strategy} features shape", array.shape == wanted and array.dtype.str == "<f2", f"{array.shape} {array.dtype.str}, expected {wanted} <f2")
        arrays[strategy] = np.asarray(array, dtype=np.float32).reshape(n_scenes, len(counts), G * G, D)
        add(f"{strategy} features finite", np.isfinite(arrays[strategy]).all(), "checked on every value")
    canvas_path = outputs / f"{strategies[0]}_canvas.npy"
    if canvas_path.exists():
        canvas = np.load(canvas_path, mmap_mode="r")
        add("canvas shape", canvas.ndim == 4 and canvas.shape[:2] == (n_scenes, len(counts)), f"{canvas.shape}", hard=False)

    # Looks: the index against meta.json, inside the scene, and the two coordinate forms against each other.
    ok_prefix = ok_range = True
    for r in rows:
        declared = meta["strategies"][r["strategy"]]["fixations_px_xy"][r["scene_index"]][: r["n_glimpses"]]
        ok_prefix &= r["fixations"] == declared and r["n_glimpses"] == counts[r["count_index"]]
        ok_range &= all(0 <= v < S for place in r["fixations"] for v in place)
    add("look trajectory matches meta.json", ok_prefix, "fixations of every index row against the strategy's list")
    add("looks inside the scene", ok_range, f"0 <= x, y < {S}")
    worst = 0.0
    for strategy in strategies:
        px = np.asarray(meta["strategies"][strategy]["fixations_px_xy"], dtype=np.float64)
        rc = np.asarray(meta["strategies"][strategy].get("fixations_canvit_rowcol", np.full(px.shape, np.nan)), dtype=np.float64)
        worst = max(worst, float(np.abs(rc - np.stack([px[..., 1] / (S / 2) - 1, px[..., 0] / (S / 2) - 1], -1)).max()))
    add("row and column order", worst < 1e-4, f"largest gap between (row, col) and (x, y) {worst:.1e}")

    # Scenes.
    scene_dir = folder / "scenes"
    if scene_dir.is_dir():
        files = list(meta["scene_files"])
        missing = [f for f in files if not (scene_dir / f).exists()]
        sizes = {Image.open(scene_dir / f).size for f in files if f not in missing}
        add("scenes present", not missing and sizes == {(S, S)}, f"{len(files) - len(missing)} of {len(files)}, sizes {sorted(sizes)}")

    summary: dict = {"strategies": {}, "counts": counts, "scene_ids": [str(v) for v in meta["scene_ids"]], "n_scenes": n_scenes}
    # The teacher's own features of each scene: teacher_targets.npy, or dinov3_targets.npy, the name before teachers were plural.
    target_path = next((outputs / name for name in ("teacher_targets.npy", "dinov3_targets.npy") if (outputs / name).exists()), None)
    if target_path is None:
        add("teacher targets", False, "teacher_targets.npy is absent, so the feature checks below did not run", hard=False)
        return checks, summary
    teacher = np.asarray(np.load(target_path, mmap_mode="r"), dtype=np.float32).reshape(n_scenes, G * G, D)
    rolled = np.roll(teacher, 1, axis=0)

    for strategy in strategies:
        features = arrays[strategy]
        same = cosine(features, teacher[:, None]).mean(-1)          # (scenes, counts)
        other = cosine(features, rolled[:, None]).mean(-1)
        entry = {"cosine": same, "cosine_other_scene": other}
        last = same[:, -1]
        add(f"{strategy} scene order", (last > other[:, -1]).mean() >= ORDER_SHARE,
            f"own scene beats the next scene on {(last > other[:, -1]).mean():.0%} of scenes; cosine {last.mean():.3f} against {other[:, -1].mean():.3f}")
        level = float(other.mean())
        add(f"{strategy} raw space", level >= floor, f"cosine against another scene {level:.3f}: raw features read above {floor}, standardised ones below {STANDARDISED_CEILING}")
        if stats is not None:
            mean, std = stats["mean"], stats["std"]
            target = (teacher - mean) / std
            error = ((((features - mean) / std) - target[:, None]) ** 2).mean((-1, -2))   # (scenes, counts)
            entry["error"] = error
        summary["strategies"][strategy] = entry

    # The saved error table, recomputed.
    if stats is not None:
        declared = meta.get("loss_standardised") or {}
        table = readme_errors(folder)
        for strategy in strategies:
            ours = summary["strategies"][strategy]["error"].mean(0)
            if strategy in declared:
                theirs = np.array([declared[strategy][str(c)] for c in counts])
                add(f"{strategy} error matches meta.json", np.abs(ours - theirs).max() < ERROR_TOLERANCE, f"ours {[round(float(v), 4) for v in ours]}, meta.json {[round(float(v), 4) for v in theirs]}")
            if len(table.get(strategy, [])) == len(counts):
                theirs = np.array(table[strategy])
                add(f"{strategy} error matches README", np.abs(ours - theirs).max() < ERROR_TOLERANCE, f"ours {[round(float(v), 3) for v in ours]}, README {theirs.tolist()}")

    # The output must change where the look was: this catches swapped axes and misplaced trajectories, which no shape check sees.
    if 1 in counts and 2 in counts:
        one, two = counts.index(1), counts.index(2)
        true, swapped, elsewhere = [], [], []
        by_key = {(r["strategy"], r["scene_index"], r["count_index"]): r for r in rows}
        for strategy in strategies:
            change = np.linalg.norm(arrays[strategy][:, two] - arrays[strategy][:, one], axis=-1).reshape(n_scenes, G, G)
            for i in range(n_scenes):
                place = by_key[(strategy, i, two)]["fixations"][1]
                far = by_key[(strategy, (i + 1) % n_scenes, two)]["fixations"][1]
                true.append(position_contrast(change[i], place, S))
                swapped.append(position_contrast(change[i], place[::-1], S))
                elsewhere.append(position_contrast(change[i], far, S))
        t, s, e = np.nanmean(true), np.nanmean(swapped), np.nanmean(elsewhere)
        summary["position_contrast"] = {"true": float(t), "swapped": float(s), "elsewhere": float(e)}
        add("output changes at the look's place", t - s > POSITION_MARGIN and t - e > POSITION_MARGIN,
            f"contrast {t:.3f} at the declared place, {s:.3f} with row and column swapped, {e:.3f} at another scene's place", hard=record.get("memory") == "canvas")
    return checks, summary


def report(checks: list[Check]) -> str:
    return "\n".join(f"{'pass' if c.ok else ('FAIL' if c.hard else 'warn')}  {c.name}: {c.detail}" for c in checks)


def failed(checks: list[Check]) -> list[Check]:
    return [c for c in checks if c.hard and not c.ok]


def checks_json(checks: list[Check]) -> list[dict]:
    return [asdict(c) for c in checks]


# SUBMISSION.md section 1: the arrays a submitter extracted. They are checked where they are (shapes from the .npy headers, read on
# the cluster without copying the arrays), and every index line against the fixed look sequence.
NPY_HEADERS = r'''
import ast, json, os, sys
root = sys.argv[1]
found = {}
for here, _, names in os.walk(os.path.join(root, "benchmark")):
    for name in names:
        if name.endswith(".npy"):
            path = os.path.join(here, name)
            with open(path, "rb") as handle:
                assert handle.read(6) == b"\x93NUMPY", path
                major = handle.read(2)[0]
                size = int.from_bytes(handle.read(2 if major == 1 else 4), "little")
                header = ast.literal_eval(handle.read(size).decode("latin1"))
            found[os.path.relpath(path, root)] = {"shape": list(header["shape"]), "dtype": header["descr"]}
print(json.dumps(found))
'''


def array_headers(folder: Path) -> dict[str, dict]:
    """{benchmark/<task>/<row>/features.npy: {shape, dtype}} of a local folder."""
    import subprocess
    import sys

    reply = subprocess.run([sys.executable, "-c", NPY_HEADERS, str(folder)], capture_output=True, text=True, check=True)
    return json.loads(reply.stdout)


def validate_extracted(folder: Path, record: dict, headers: dict[str, dict]) -> list[Check]:
    """Each delivered row of each task: the index's columns, one line per stored output, the array's shape and dtype, the lines against
    the arrays, and every line's fixations against the fixed sequence (extraction.expected_fixations)."""
    from . import extraction

    checks: list[Check] = []
    add = lambda name, ok, detail, hard=True: checks.append(Check(name, bool(ok), detail, hard))  # noqa: E731
    root = folder / "benchmark"
    tasks = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    add("tasks delivered", tasks and all(t in extraction.TASKS for t in tasks), f"{tasks}; known: {sorted(extraction.TASKS)}")
    scene_px = int(record["scene_px"])
    width = teachers.of(record).dim      # outputs are in the model's teacher's space
    for task in (t for t in tasks if t in extraction.TASKS):
        spec = extraction.TASKS[task]
        wanted = {extraction.row_name(task, row) for row in extraction.rows(task)}
        delivered = sorted(p.name for p in (root / task).iterdir() if p.is_dir())
        names = {name.rsplit("_", 1)[0] if spec["kind"] == "video" else name for name in delivered}
        add(f"{task}: rows", names == wanted and (spec["kind"] != "video" or all(f"{name}_{state}" in delivered for name in wanted for state in extraction.STATES)),
            f"{len(delivered)} folders; every row of the protocol{' in keep and reset' if spec['kind'] == 'video' else ''}: {sorted(wanted)}")
        samples_of_rows = []
        for name in delivered:
            row = extraction.parse_row(task, name.rsplit("_", 1)[0] if spec["kind"] == "video" else name)
            here = root / task / name
            if not (here / "index.csv").exists():
                add(f"{task}/{name}: index", False, "index.csv missing")
                continue
            try:
                lines = extraction.read_index(here / "index.csv")
            except AssertionError as error:
                add(f"{task}/{name}: index", False, str(error))
                continue
            array_name = "cls.npy" if spec["kind"] == "cls" else "features.npy"
            header = headers.get(f"benchmark/{task}/{name}/{array_name}")
            if header is None:
                add(f"{task}/{name}: array", False, f"{array_name} missing")
                continue
            shape, dtype = header["shape"], header["dtype"]
            if spec["kind"] == "video":
                wanted_tail, wanted_dtype = [1, spec["grid"], spec["grid"], width], "<f2"
            elif spec["kind"] == "still":
                wanted_tail, wanted_dtype = [len(extraction.STILL_READS), spec["grid"], spec["grid"], width], "<f2"
            else:
                wanted_tail, wanted_dtype = [len(extraction.CLS_READS), width], "<f4"
            add(f"{task}/{name}: array", shape[1:] == wanted_tail and dtype == wanted_dtype, f"{shape} {dtype}, expected (N, {', '.join(map(str, wanted_tail))}) {wanted_dtype}")
            reads = extraction.stored_reads(task)
            keys = {(line["scene_id"], line["frame"], line["n_glimpses"]) for line in lines}
            add(f"{task}/{name}: lines unique", len(keys) == len(lines), f"{len(keys)} distinct of {len(lines)}")
            if spec["kind"] != "video":
                add(f"{task}/{name}: reads", {int(line["n_glimpses"]) for line in lines} == set(reads), f"stored glimpse counts must be {list(reads)}")
            add(f"{task}/{name}: indices in the array", all(0 <= int(line["scene_index"]) < shape[0] and 0 <= int(line["count_index"]) < shape[1] for line in lines), f"array {shape}")
            wrong = [line for line in lines if not np.array_equal(extraction.fixations(line["fixations_px_xy"]), extraction.expected_fixations(task, row, line, scene_px))]
            add(f"{task}/{name}: looks", not wrong, f"{len(wrong)} of {len(lines)} lines looked elsewhere than the fixed sequence" + (f", first {wrong[0]['scene_id']} frame {wrong[0]['frame']}" if wrong else ""))
            samples_of_rows.append({line["scene_id"] for line in lines})
        if samples_of_rows:
            add(f"{task}: same samples in every row", all(s == samples_of_rows[0] for s in samples_of_rows), f"{len(samples_of_rows[0])} scenes in the first row")
    return checks
