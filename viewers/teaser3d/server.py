"""Teaser viewer: glances of an aViT model (the model files in models/) -> its predicted DINOv3 features
after each glance -> depth (and the mask of the object at a clicked point) by the decoders of decoders.py, shown in 3D.

    python server.py [--bind 127.0.0.1] [--port 8803] [--device cpu] [--threads 16]          (run.sh)

The page (viewer.html) sends the scene, the fixations so far and the prompt point; the server runs only the glances it has
not run yet (the canvas is kept per scene, model and passes) and returns, after each glance, the decoded relative disparity
(each map minus its median, over its mean absolute deviation, x 1000 as int16), the mask (sigmoid x 255 as uint8) and the
loss of the predicted features against DINOv3's own (standardised squared error, as the model was trained; 1.0 = the mean).
The same decoders on DINOv3's own features of the whole scene give the reference ("full view"). Depth Anything V2 Small on
the scene (the depth decoder's training target) gives the depth error after each glance and of the full view: the mean
absolute difference of the scale-and-shift normalised disparities at 4G x 4G (decoders.normalise_disp), as in
eval_decoders.py. For the DAVIS examples, the mask IoU after each glance and of the full view is measured against the DAVIS 2017
annotation (frame 00000) of the object under the prompt (or, with the prompt on no annotated object, the annotated object
that overlaps the full view's mask best, if its IoU is at least 0.3; the response says which), cut and resized as the scene and area-averaged to 4G x 4G (inside
where it covers more than half a pixel); the decoded mask is inside where its probability is above 0.5. Each run's state and
numbers are also written to last_run.json.
Cost: each glance is counted as it runs (PyTorch's FlopCounterMode, a multiply-add = 2 FLOPs), split into the encoder, its
passes and the read-out of the whole canvas; DINOv3 on the whole scene is counted once. On the CPU the attention kernel is
counted with the formula the counter uses for the GPU kernels (the same count as the math kernel's matrix products). A
glance's cost depends on where it lands: tokens outside the scene are dropped.
Everything runs on the CPU unless --device cuda is given.
Zoom and several foveas: a glance in the request is [x, y] or [x, y, {"f", "c", "more"}] (look_of): a zoom
factor f of the foveation pattern (0.25 to 4; the paper's zoom, above 1 for finer boxes over a smaller field), a token set c
(tile64, tile128, dropped, separate) and up to three further foveas read in the same glance. These run through the avit
package's zoom and token sets (see "The model code" below). The response has each glance's boxes (x0, y0, side in scene px)
and token count.
Video: a DAVIS example is its whole sequence, and an uploaded video is cut into frames (save_video). A glance's
options carry its frame "t"; the id of frame t of an image is "<id>@t" (split_id). run() carries the canvas over the frames
and scores each glance against its own frame.
Feature maps (the page's Maps panel): each glance's predicted features and each frame's DINOv3 features as (G, G, 3) uint8
colours ("feat"), by the PCA of the image's or video's first frame (pca).
CanViT: with "canvit" in the request, canvit_run runs a CanViT-B of CANVIT on the same glances and returns its
feature colours, decoded depth and mask, and its windows, for the Maps panel's comparison.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import io
import json
import os
import sys
import threading
import time
import traceback
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode, sdpa_flop_count

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# The model code: the repository's own avit package, found by walking up from this folder (or an installed avit, when the
# viewer is run from elsewhere). Nothing outside this folder is changed.
sys.path[1:1] = [str(p) for p in HERE.parents if (p / "avit" / "__init__.py").exists()][:1]
import avit                                          # noqa: E402
sub = lambda name: importlib.import_module(f"avit.{name}")                # a module of that package
HALF, Fovea, Teacher = sub("fovea").HALF, sub("fovea").Fovea, sub("teacher").Teacher
from decoders import load_heads, normalise_disp      # noqa: E402

MODELS = OrderedDict([("every3_loop_720", HERE / "models/every3_loop_720.pt"),
                      ("every3_loop_512", HERE / "models/every3_loop_512.pt")])
HEADS = [HERE / "head_depth.pt", HERE / "head_mask.pt"]
# The weights and the example clips: assets/ in this folder, or the folder that the setting TEASER3D_ASSETS names, laid out
# the same way (README, "What you need"). No other place is looked in.
ASSETS = Path(os.environ.get("TEASER3D_ASSETS") or HERE / "assets").expanduser()


def asset(local):
    return ASSETS / local


DINO = asset("dinov3_vitb16")
DA = asset("depth_anything_v2_small")
PYLIB = os.environ.get("TEASER3D_PYLIB")             # a folder of packages put on the path for transformers (unset: the environment's own)
IN_MU = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IN_SD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
DAVIS = asset("davis/JPEGImages/Full-Resolution")
DAVIS_ANN = DAVIS.parents[1] / "Annotations" / "Full-Resolution"
EXAMPLES = ["car-shadow", "bear", "blackswan", "camel", "classic-car", "cows", "elephant", "flamingo", "goat", "horsejump-high",
            "koala", "rhino", "tractor-sand", "tuk-tuk", "motorbike", "dog", "train", "kite-surf"]
# CanViT-B for the comparison (the Maps panel): the two SA-V runs of the paper's comparison (512 px crop, batch 32, 100,000
# steps) and the released ImageNet-21k weights. Run with canvit/ in this folder: m2b3/CanViT at 5e13a99 under a
# package name of its own, as the repository's make_canvit_folder.py lays it out, and the benchmark's entry canvit_bench.py.
CANVIT = OrderedDict([
    ("canvit_released_sav", ("CanViT-B, released weights fine-tuned on SA-V", asset("canvit/canvit_released_sav.pt"))),
    ("canvit_dinov3_sav", ("CanViT-B from DINOv3's weights, trained on SA-V", asset("canvit/canvit_dinov3_sav.pt"))),
    ("canvit_released", ("CanViT-B, released weights (ImageNet-21k)", asset("canvit/canvit_released.safetensors"))),
])
MAX_GLANCES = 64
MAX_FRAMES = 200                                     # frames kept of an uploaded video (longer ones are subsampled evenly)
MAX_FOVEAS = 4                                       # fixations in one glance (tokensets.py: a glimpse has 1 to 4)
CASES = ("tile64", "tile128", "dropped", "separate")  # token sets a glance of several foveas can use (tokensets.py)
LOCK = threading.Lock()
DEV = "cpu"


class Cache(OrderedDict):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def put(self, k, v):
        self[k] = v
        self.move_to_end(k)
        while len(self) > self.n:
            self.popitem(last=False)
        return v


S = {"models": {}, "teachers": {}, "da": None, "heads": {}, "heads_mtime": None, "images": {}, "scenes": Cache(96), "runs": Cache(8),
     "ref": Cache(48), "light": Cache(1024), "gt": Cache(128), "frames": Cache(24), "nframes": {}, "pca": Cache(256), "canvit": {}, "cv_runs": Cache(8), "cvref": Cache(48), "cv_read": {}}


CPU_SDPA = {torch.ops.aten._scaled_dot_product_flash_attention_for_cpu:      # not in the counter's table: count it as the GPU kernels
            lambda q, k, v, *a, out_shape=None, **kw: sdpa_flop_count(q, k, v)}


def counted(fn):
    """fn() and its GFLOPs per top-level module class ("Global": all of it)."""
    with FlopCounterMode(display=False, custom_mapping=CPU_SDPA) as fc:
        out = fn()
    return out, {k: sum(v.values()) / 1e9 for k, v in fc.get_flop_counts().items() if "." not in k}


def model(name):
    if name not in S["models"]:
        S["models"][name] = avit.load(str(MODELS[name]), device=DEV)
    return S["models"][name]


def teacher(m):
    k = m.frame.name
    if k not in S["teachers"]:
        S["teachers"][k] = Teacher(DINO, DEV, frame=m.frame)
    return S["teachers"][k]


@torch.no_grad()
def depth_target(sc, P):
    """Depth Anything V2 Small's disparity of the scene (input 518 px, as extract.py), area to P x P, normalised."""
    if S["da"] is None:
        if PYLIB:
            sys.path.insert(1, str(Path(PYLIB).expanduser()))
        from transformers import AutoModelForDepthEstimation
        S["da"] = AutoModelForDepthEstimation.from_pretrained(str(DA)).to(DEV).eval()
    x = torch.nn.functional.interpolate(sc[None].float().to(DEV) / 255, size=(518, 518), mode="area")
    d = S["da"](pixel_values=(x - IN_MU.to(DEV)) / IN_SD.to(DEV)).predicted_depth.float()[:, None]
    return normalise_disp(torch.nn.functional.interpolate(d, size=(P, P), mode="area")[:, 0]).cpu()[0]


MARIGOLD = HERE / "marigold"                         # Marigold's depth of a scene, where marigold_depth.py leaves it


def marigold_file(fid, mname):
    return MARIGOLD / ("".join(c if c.isalnum() or c in "_.@-" else "_" for c in fid) + f"__{mname}.npz")


def marigold_target(path, da):
    """Marigold's depth of a scene (marigold_depth.py) as the viewer's kind of map: disparity up to scale and shift, normalised
    as the others (decoders.normalise_disp), at the size of Depth Anything's map da. A third reference for the page.
    Marigold gives affine-invariant DEPTH m (0 near .. 1 far: the true depth is a m + b, a and b unknown), so its disparity
    is known only up to one number: it is proportional to 1 / (m + s), s = b / a (the nearest depth over the depth range).
    s is taken where the normalised 1 / (m + s) is closest to Depth Anything's map (mean absolute difference, 81 values
    from 0.003 to 30). Only that one number per image comes from Depth Anything; the shape of the map is Marigold's.
    Returns (map, {"shift": s, "vs_depth_anything": the difference at s})."""
    m = torch.from_numpy(np.load(path)["depth"]).float()
    if m.shape != da.shape:
        m = torch.nn.functional.interpolate(m[None, None], size=da.shape, mode="area")[0, 0]
    best = None
    for s in np.geomspace(0.003, 30, 81):
        d = normalise_disp((1 / (m + float(s)))[None])[0]
        e = float((d - da).abs().mean())
        if best is None or e < best[0]:
            best = (e, float(s), d)
    return best[2], {"shift": round(best[1], 4), "vs_depth_anything": round(best[0], 4)}


def heads():
    """The decoders, reloaded when their files change (so that training can go on while the viewer runs)."""
    mt = tuple(p.stat().st_mtime if p.exists() else None for p in HEADS)
    if mt != S["heads_mtime"]:
        S["heads"] = load_heads([p for p in HEADS if p.exists()], DEV)
        S["heads_mtime"] = mt
        S["ref"].clear()
        S["light"].clear()
        for r in list(S["runs"].values()) + list(S["cv_runs"].values()):
            r["dec"], r["derr"], r["mdec"] = {}, [], []
    return S["heads"]


def fovea(m):
    fov = getattr(m.glimpser, "fov", None) or next(v for v in vars(m.glimpser).values() if isinstance(v, Fovea))
    keep = fov.keep.cpu()
    c, s = fov.corner.cpu()[keep] - HALF, fov.size.cpu()[keep]
    return [[int(a), int(b), int(z)] for (a, b), z in zip(c.tolist(), s.tolist())]


UPLOADS = HERE / "uploads"
SAVED = HERE / "saved"                               # the Maps panel's "Save pictures": one folder per save


def clean_name(t, n=120):
    """A file or folder name from page text: letters, digits, dot, dash and underscore only."""
    import re
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(t)).strip("._")[:n] or "unnamed"


STATES = HERE / "states"                             # states kept for short links: /#state=<name>


def save_state(body):
    """Keep a state of the page (its JSON) under a short name made from its content; -> the name."""
    json.loads(body)                                   # must be JSON
    STATES.mkdir(exist_ok=True)
    name = hashlib.sha1(body).hexdigest()[:8]
    (STATES / f"{name}.json").write_bytes(body)
    return name


def export_state(d):
    """The page state of a picture export saved/<d>/ (from its info.json), or None. Exports made before the state was
    written are rebuilt from their record: image, model, passes, glances, prompts and the CanViT choice (no camera or style)."""
    f = SAVED / clean_name(d) / "info.json"
    if not f.exists():
        return None
    j = json.load(open(f))
    if isinstance(j.get("state"), dict):
        return j["state"]
    if not j.get("image") or not j.get("glances"):
        return None
    o = {"img": j["image"], "imgName": j.get("name"), "model": j.get("model"), "passes": j.get("passes"), "fix": j["glances"],
         "prompts": j.get("prompts_by_frame") or ({"0": j["prompt"]} if j.get("prompt") else {})}
    c = j.get("canvit")
    if c:
        o["settings"] = {"cvName": c.get("name"), "cvSide": str(c.get("window")).replace(".0", "") if c.get("window") == 1 else str(c.get("window")),
                         "cvPlan": "full" if "whole scene" in str(c.get("glimpses_a_glance")) else "window"}
    return o


def list_states():
    """The states kept on the server, newest first: the short links (states/) and the picture exports (saved/)."""
    out = []
    def row(kind, name, o, when):
        fix = o.get("fix") or []
        frames = sorted({(g[2].get("t", 0) if len(g) > 2 and isinstance(g[2], dict) else 0) for g in fix})
        cv = (o.get("settings") or {})
        out.append({"kind": kind, "name": name, "time": when, "image": o.get("imgName") or o.get("img"), "model": o.get("model"),
                    "glances": len(fix), "frames": len(frames), "prompts": len(o.get("prompts") or {}),
                    "canvit": (f'{cv.get("cvName")} · window {cv.get("cvSide")}' if cv.get("cvName") else None)})
    for f in (STATES.glob("*.json") if STATES.exists() else []):
        try:
            row("link", f.stem, json.load(open(f)), f.stat().st_mtime)
        except Exception:                                # noqa: BLE001
            pass
    for d in (SAVED.iterdir() if SAVED.exists() else []):
        try:
            o = export_state(d.name)
            if o:
                row("export", d.name, o, (d / "info.json").stat().st_mtime)
        except Exception:                                # noqa: BLE001
            pass
    return sorted(out, key=lambda r: -r["time"])


def save_pictures(req):
    """Write the page's pictures (base64 PNGs) into saved/<dir>/ and merge "info" into its info.json. The first call of a
    save gives no "dir": a new folder is made from "label" and the time; later calls (one per frame) name it."""
    SAVED.mkdir(exist_ok=True)
    if req.get("dir"):
        d = SAVED / clean_name(req["dir"])
        if not d.is_dir():
            raise KeyError(f"no saved folder {req['dir']}")
    else:
        d = SAVED / f"{clean_name(req.get('label') or 'maps', 80)}_{time.strftime('%Y%m%d_%H%M%S')}"
        d.mkdir()
    for f in req.get("files", [])[:400]:
        (d / (clean_name(f["name"]).removesuffix(".png") + ".png")).write_bytes(base64.b64decode(f["data"].split(",")[-1]))
    ip = d / "info.json"
    info = json.load(open(ip)) if ip.exists() else {"frames": []}
    new = req.get("info") or {}
    info["frames"] += new.pop("frames", [])
    info.update(new)
    json.dump(info, open(ip, "w"), indent=1)
    cols = ["frame", "after_glances", "row", "model", "feature_loss", "cosine_similarity_to_dinov3", "depth_error_vs_depth_anything",
            "depth_difference_to_dinov3", "mask_iou_vs_annotation", "mask_iou_to_dinov3", "gflops_this_frame"]
    keys = ["loss", "cosine_to_dinov3", "depth_error", "depth_difference_to_dinov3", "mask_iou", "mask_iou_to_dinov3", "gflops_this_frame"]
    lines = [",".join(cols)]
    for fr in info["frames"]:
        for row, v in (fr.get("rows") or {}).items():
            num = ["" if v.get(k) is None else f"{v[k]:.4f}" for k in keys]
            lines.append(",".join([str(fr.get("frame")), str(fr.get("after_glances")), row, '"' + str(v.get("name", "")).replace('"', "'") + '"'] + num))
    (d / "metrics.csv").write_text("\n".join(lines) + "\n")
    return {"dir": d.name, "path": str(d), "files": len(list(d.glob("*.png")))}


def saved_zip(name):
    import zipfile
    d = SAVED / clean_name(name)
    if not d.is_dir():
        raise KeyError(f"no saved folder {name}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(d.iterdir()):
            if p.is_file():
                z.write(p, f"{d.name}/{p.name}")
    return buf.getvalue()


def look_of(e, Sz):
    """A glance from the page: [x, y] or [x, y, {"f": zoom factor, "c": token set, "more": [[x, y], ...]}] -> (its
    fixations, f, case, frame). frame: the video frame the glance is made on ("t" in the options; 0 for a still). f > 1
    enlarges the scene under the pattern (boxes cover 1 / f of their native side): the paper's zoom factor, which is
    Model.run's zoom and tokensets.py's f. case: None for the ordinary glance (one fixation's pattern), else a token
    set of CASES; several foveas with no token set chosen are laid out as separate patterns."""
    o = e[2] if len(e) > 2 and isinstance(e[2], dict) else {}
    cl = lambda v: min(max(int(v), 0), Sz - 1)
    pts = [(cl(e[0]), cl(e[1]))] + [(cl(a), cl(b)) for a, b in (o.get("more") or [])][:MAX_FOVEAS - 1]
    f = min(max(float(o.get("f") or 1.0), 0.25), 4.0)
    f = 1.0 if abs(f - 1.0) < 1e-6 else round(f, 6)
    c = o.get("c") if o.get("c") in CASES else None
    return (tuple(pts), f, c or ("separate" if len(pts) > 1 else None), max(0, int(o.get("t") or 0)))


def glance(m, sc, look, canvas):
    """One glance: the model's output and its boxes in scene px ((n, 3) x0, y0, side), for the overlay."""
    pts, f, case = look[:3]
    Sz = m.frame.scene
    if case is None:                                   # the ordinary glance, at zoom 1 exactly as before
        out = m.run(sc, torch.tensor([pts[0]]), canvas=canvas, return_canvas=False, zoom=None if f == 1.0 else f)
        L = m.layouts(np.array([[[pts[0]]]]), "single", f)[0][0]
        out["boxes"] = [[L.boxes.astype(np.float64) * (Sz / L.Sr)]]
    else:
        out = m.run(sc, torch.tensor([[list(pts)]]), canvas=canvas, return_canvas=False, zoom=f, case=case, return_boxes=True)
    return out


def split_id(img_id):
    """"davis:bear@12" -> ("davis:bear", 12): an image id, and with "@t" the frame t of that video (no "@": frame 0)."""
    base, _, t = img_id.partition("@")
    return base, int(t or 0)


def frame_id(base, t):
    return base if not t else f"{base}@{int(t)}"


def davis_frames(name):
    return sorted((DAVIS / name).glob("*.jpg"))


def n_frames(base):
    """How many frames an image id has: a DAVIS example its sequence, an uploaded video its kept frames, else 1."""
    if base not in S["nframes"]:
        if base.startswith("davis:"):
            n = len(davis_frames(base[6:]))
        elif base.startswith("upv:") and (UPLOADS / f"{base[4:]}.json").exists():
            n = int(json.load(open(UPLOADS / f"{base[4:]}.json")).get("frames", 1))
        else:
            n = 1
        S["nframes"][base] = max(1, n)
    return S["nframes"][base]


def image(img_id):
    """{"name", "pil"} of an image id (split_id). Stills are kept; a video's frames are read as needed (a small cache)."""
    base, t = split_id(img_id)
    if base.startswith("davis:") or base.startswith("upv:"):
        if img_id not in S["frames"]:
            if not 0 <= t < n_frames(base):
                raise KeyError(f"{base} has no frame {t}")
            if base.startswith("davis:"):
                path, name = davis_frames(base[6:])[t], base[6:]
            else:
                path = UPLOADS / f"{base[4:]}_frames" / f"{t:05d}.jpg"
                name = json.load(open(UPLOADS / f"{base[4:]}.json")).get("name", base)
            if not path.exists():
                raise KeyError(f"no image {img_id}")
            S["frames"].put(img_id, {"name": name, "pil": Image.open(path).convert("RGB")})
        return S["frames"][img_id]
    if img_id not in S["images"]:
        if img_id.startswith("up:") and (UPLOADS / f"{img_id[3:]}.bin").exists():         # kept across restarts
            meta = json.load(open(UPLOADS / f"{img_id[3:]}.json")) if (UPLOADS / f"{img_id[3:]}.json").exists() else {}
            S["images"][img_id] = {"name": meta.get("name", img_id), "pil": Image.open(UPLOADS / f"{img_id[3:]}.bin").convert("RGB")}
        else:
            raise KeyError(f"no image {img_id}")
    return S["images"][img_id]


def save_video(body, name):
    """An uploaded video -> its frames as JPEGs in uploads/<id>_frames/ (OpenCV; at most MAX_FRAMES, evenly subsampled; the
    short side reduced to 720 px, the scene's side). Returns the id "upv:<hash>" and the frame count."""
    import cv2
    vid = hashlib.sha1(body).hexdigest()[:12]
    UPLOADS.mkdir(exist_ok=True)
    meta_p, out = UPLOADS / f"{vid}.json", UPLOADS / f"{vid}_frames"
    if meta_p.exists() and out.exists():
        return "upv:" + vid, int(json.load(open(meta_p))["frames"])
    tmp = UPLOADS / f"{vid}.video"
    tmp.write_bytes(body)
    try:
        cap = cv2.VideoCapture(str(tmp))
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
            if len(frames) > 20 * MAX_FRAMES:
                break
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        cap.release()
    finally:
        tmp.unlink(missing_ok=True)
    if not frames:
        raise ValueError("the file is neither an image nor a video that OpenCV can read")
    step = -(-len(frames) // MAX_FRAMES)
    frames = frames[::step]
    out.mkdir(exist_ok=True)
    for i, fr in enumerate(frames):
        im = Image.fromarray(fr[:, :, ::-1].copy())
        k = 720 / min(im.size)
        if k < 1:
            im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        im.save(out / f"{i:05d}.jpg", quality=93)
    json.dump({"name": name, "frames": len(frames), "every": step, "fps": fps}, open(meta_p, "w"))
    S["nframes"]["upv:" + vid] = len(frames)
    return "upv:" + vid, len(frames)


def scene(img_id, mname):
    k = (img_id, mname)
    if k not in S["scenes"]:
        sc = avit.scene_from_image(image(img_id)["pil"], model(mname).frame)       # (3, S, S) uint8
        buf = io.BytesIO()
        Image.fromarray(sc.permute(1, 2, 0).numpy()).save(buf, "JPEG", quality=93)
        S["scenes"].put(k, {"t": sc, "jpeg": buf.getvalue()})
    return S["scenes"][k]


def scene_hires(img_id, mname, k):
    """The scene's picture at k times its side (JPEG), cut from the image as the scene is (the centre square; with a crop
    frame its crop), for sharper exported pictures. The model still reads the scene at its own size."""
    CROP_FROM, CROP_OFF = sub("fovea").CROP_FROM, sub("fovea").CROP_OFF
    fr = model(mname).frame
    im = image(img_id)["pil"]
    W, H = im.size
    s = min(W, H)
    x0, y0 = (W - s) // 2, (H - s) // 2
    side = (CROP_FROM if fr.crop else fr.scene) * k
    im = im.crop((x0, y0, x0 + s, y0 + s)).resize((side, side), Image.BICUBIC if s < side else Image.BOX)
    if fr.crop:
        im = im.crop((CROP_OFF * k, CROP_OFF * k, (CROP_OFF + fr.crop) * k, (CROP_OFF + fr.crop) * k))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=95)
    return buf.getvalue()


def gt_objects(img_id, mname):
    """The DAVIS annotation (frame 00000) of a DAVIS example, cut as the scene: {object: ((S, S) cover share, (4G, 4G) bool)};
    {} for other images."""
    base, t = split_id(img_id)
    ann = DAVIS_ANN / base[6:] / (davis_frames(base[6:])[t].stem + ".png") if base.startswith("davis:") and t < n_frames(base) else None
    if ann is None or not ann.exists():
        return {}
    k = (img_id, mname)
    if k not in S["gt"]:
        m = model(mname)
        P = 4 * m.frame.grid
        a = np.asarray(Image.open(ann))
        objs = {}
        for o in np.unique(a):
            if o == 0:
                continue
            sc = avit.scene_from_image(Image.fromarray(((a == o) * 255).astype(np.uint8)).convert("RGB"), m.frame)[0].float() / 255
            objs[int(o)] = (sc, (torch.nn.functional.adaptive_avg_pool2d(sc[None, None], P)[0, 0] > 0.5).numpy())
        S["gt"].put(k, objs)
    return S["gt"][k]


def gt_mask(img_id, mname, pt, full_mask=None):
    """(4G, 4G) bool, object id, how it was chosen: the annotated object under the prompt pt (scene px; at least half of the
    9 x 9 px around it), else the one whose IoU with the full view's mask (uint8) is highest, if at least 0.3; else Nones."""
    objs = gt_objects(img_id, mname)
    x, y = int(pt[0]), int(pt[1])
    cov = {o: float(sc[max(0, y - 4):y + 5, max(0, x - 4):x + 5].mean()) for o, (sc, _) in objs.items()}
    if cov and max(cov.values()) >= 0.5:
        o = max(cov, key=cov.get)
        return objs[o][1], o, "the annotated object under the prompt"
    if objs and full_mask is not None:
        ious = {o: iou(full_mask, g) for o, (_, g) in objs.items()}
        o = max(ious, key=ious.get)
        if ious[o] >= 0.3:
            return objs[o][1], o, "the prompt is on no annotated object: the one that overlaps the full view's mask best"
    return None, None, None


def iou(prob_u8, g):
    p = prob_u8 > 127
    return float((p & g).sum() / max(1, (p | g).sum()))


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


@torch.no_grad()
def decode(h, feats, pt=None):
    """feats (K, G, G, 768) -> disparity int16 (K, 4G, 4G) and, with a point, mask uint8 (K, 4G, 4G)."""
    out = {}
    if "depth" in h:
        d = torch.cat([h["depth"](feats[i:i + 8].float().to(DEV)).cpu() for i in range(0, len(feats), 8)])
        out["depth"] = (normalise_disp(d) * 1000).clamp(-32000, 32000).round().short().numpy()
    if pt is not None and "mask" in h:
        p = torch.tensor([pt], dtype=torch.float32, device=DEV)
        m = torch.cat([h["mask"](feats[i:i + 8].float().to(DEV), p.expand(len(feats[i:i + 8]), 2)).cpu()
                       for i in range(0, len(feats), 8)])
        out["mask"] = (torch.sigmoid(m) * 255).round().byte().numpy()
    return out


def reference(img_id, mname):
    k = (img_id, mname)
    if k not in S["ref"]:
        m = model(mname)
        G = m.frame.grid
        f, c = counted(lambda: teacher(m)(scene(img_id, mname)["t"][None].to(DEV)))
        f = f.cpu().view(1, G, G, 768)
        S["ref"].put(k, {"gflops": round(c.get("Global", 0.0), 2), "feats": f, "std": ((f.view(1, G * G, 768).to(DEV) - m.std.mean) / m.std.std).cpu(), "dec": {},
                         "target": depth_target(scene(img_id, mname)["t"], 4 * G)})
    return S["ref"][k]


def pca(base, mname):
    """The colours of the feature maps of an image or video: the first three principal components of DINOv3's raw features of
    its first frame, each scaled between that map's 1st and 99th percentiles (mean, directions, low, high). One fit for the
    whole video, so that a colour means the same feature on every frame; the model's predictions go through the same fit."""
    k = (base, mname)
    if k not in S["pca"]:
        x = reference(frame_id(base, 0), mname)["feats"].reshape(-1, 768).float()
        mu = x.mean(0, keepdim=True)
        V = torch.linalg.svd(x - mu, full_matrices=False)[2][:3].T
        q = (x - mu) @ V
        S["pca"].put(k, (mu, V, torch.quantile(q, 0.01, dim=0), torch.quantile(q, 0.99, dim=0)))
    return S["pca"][k]


def feat_rgb(f, P):
    """Raw features (G, G, 768) -> (G, G, 3) uint8 in the colours of P (pca)."""
    mu, V, lo, hi = P
    G = f.shape[0]
    c = (((f.reshape(-1, 768).float().cpu() - mu) @ V - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1)
    return (c * 255).round().byte().view(G, G, 3).numpy()


def canvit(name):
    """A CanViT-B of CANVIT behind canvit_bench.CanViTRun (its run(): the scene resized to 512 px, looks (x, y, side share),
    the read-out destandardised with the model's own statistics: raw DINOv3 ViT-B/16 features, 32 x 32)."""
    if name not in S["canvit"]:
        sys.path.insert(1, str(HERE / "canvit"))
        import canvit_bench as CB
        path = CANVIT[name][1]
        if path.suffix == ".safetensors":
            sd, step = sub("dinov3").read_safetensors(path), None
        else:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            sd, step = ck["model"], ck.get("step")
        R = CB.CanViTRun.__new__(CB.CanViTRun)                    # as CanViTRun.__init__, from a training checkpoint
        R.device = torch.device(DEV)
        R.grid, R.glimpse_px, R.scene_px = 32, 128, 512
        R.net = CB.CanViTForPretraining(canvit_config=CB.CanViTConfig(), teacher_dim=768, teacher_patch_grid=R.grid)
        R.net.load_state_dict(sd)
        R.net.to(R.device).eval().requires_grad_(False)
        R.registers = R.net.canvit.config.num_canvas_registers
        R.im_mean = torch.tensor(CB.IMAGENET_MEAN, device=R.device).view(1, 3, 1, 1)
        R.im_std = torch.tensor(CB.IMAGENET_STD, device=R.device).view(1, 3, 1, 1)
        R.amp, R.run_name, R.step = R.device.type == "cuda", path.parent.name, step
        S["canvit"][name] = R
    return S["canvit"][name]


def cv_reference(fid, mname):
    """What CanViT is scored against when the model's scene is not CanViT's own 512 px one (the 720 px model): DINOv3's
    features of the scene resized to 512 px (area, as CanViT sees it), standardised with the 512 px model's statistics, and
    Depth Anything's map of it at 128 x 128. With the 512 px model the scene is CanViT's own and reference() is used."""
    k = (fid, mname)
    if k not in S["cvref"]:
        m5 = model("every3_loop_512")
        x = torch.nn.functional.interpolate(scene(fid, mname)["t"][None].float(), size=(512, 512), mode="area").round().clamp(0, 255).byte()[0]
        f = teacher(m5)(x[None].to(DEV)).view(1, 32 * 32, 768)
        S["cvref"].put(k, {"std": ((f.to(DEV) - m5.std.mean) / m5.std.std).cpu(), "target": depth_target(x, 128),
                           "raw": f.cpu().view(1, 32, 32, 768), "depth": None, "mask": {}})
    return S["cvref"][k]


def cv_dino(fid, mname, own, L, h, ptn):
    """DINOv3's features of the scene as CanViT sees it, and the decoders' depth and mask on them: (raw (1, 32, 32, 768),
    depth int16 or None, mask uint8 or None). own: the model's scene is CanViT's, so the model's own reference (L)."""
    rk = rk_of(ptn)
    if own:
        return reference(fid, mname)["feats"], L["depth"], (L["mask"].get(rk) if rk is not None else None)
    c = cv_reference(fid, mname)
    if c["depth"] is None and "depth" in h:
        c["depth"] = decode({"depth": h["depth"]}, c["raw"])["depth"][0]
    if rk is not None and "mask" in h and rk not in c["mask"]:
        c["mask"] = {rk: decode({"mask": h["mask"]}, c["raw"], ptn)["mask"][0]}
    return c["raw"], c["depth"], (c["mask"].get(rk) if rk is not None else None)


def canvit_run(spec, cv_reset, base, mname, fix, tof, h, ptns, Ls, gts, gobj):
    """CanViT on the request's glances, for the Maps panel, with its state carried over the frames or (cv_reset) started
    afresh at every frame. Each fovea of each glance is one CanViT glimpse: a square window centred on it (moved inside the
    scene if it would cross the edge), its side the request's share of the scene's side divided by the glance's zoom
    factor, resampled to 128 px. With "full" in the request each glance is first one glimpse of the whole scene (side 1),
    then those windows. CanViT sees the scene resized to 512 px and predicts 32 x 32 features. Scores: the loss against
    DINOv3's features of that 512 px scene in the 512 px model's standardisation, the depth error against Depth Anything's map
    and the mask IoU against the frame's annotation, at 128 x 128 (with the 512 px model these are the model's own references;
    with the 720 px model see cv_reference). GFLOPs: each glance counted as it runs (its glimpses), and one read-out."""
    name = spec.get("name") if spec.get("name") in CANVIT else next(iter(CANVIT))
    share = min(max(float(spec.get("side") or 0.5), 0.0625), 1.0)
    full = bool(spec.get("full"))                     # two glimpses a glance: first the whole scene, then the window(s)
    cv, m = canvit(name), model(mname)
    Sz, G, P = m.frame.scene, m.frame.grid, 4 * cv.grid
    own = Sz == cv.scene_px and G == cv.grid           # the model's scene is CanViT's own: the same references
    m5 = m if own else model("every3_loop_512")
    looks = [(pts, f, t, share, full) for pts, f, _, t in fix]
    key = (base, mname, name, cv_reset)
    r = S["cv_runs"].get(key)
    if r is None:
        r = S["cv_runs"].put(key, {"looks": [], "state": [], "feats": [], "rgb": [], "win": [], "dec": {}, "gfl": [], "cos": []})
    n = next((i for i, (a, b) in enumerate(zip(r["looks"], looks)) if a != b), min(len(r["looks"]), len(looks)))
    for k in ("looks", "state", "feats", "rgb", "win", "gfl", "cos"):
        r[k] = r[k][:n]
    r["mdec"] = (r.get("mdec") or [])[:n]
    r["dec"] = {k: v[:n] for k, v in r["dec"].items()}
    S["cv_runs"].move_to_end(key)
    for pts, f, t, sh, fu in looks[n:]:
        sc = scene(frame_id(base, t), mname)["t"]
        side = min(max(sh / f, 16 / 512), 1.0)
        lk = torch.tensor([([[Sz / 2, Sz / 2, 1.0]] if fu else []) + [[x, y, side] for x, y in pts]], dtype=torch.float32)
        fresh = cv_reset and r["looks"] and r["looks"][-1][2] != t
        out, c = counted(lambda: cv.run(sc[None], lk, [lk.shape[1]], state=r["state"][-1] if r["state"] and not fresh else None, return_canvas=False))
        if name not in S["cv_read"]:                                                    # one read-out of the canvas, counted once
            S["cv_read"][name] = counted(lambda: cv.raw(out["state"]))[1].get("Global", 0.0)
        tot, ro = c.get("Global", 0.0), S["cv_read"][name]
        r["gfl"].append({"glance": round(tot - ro, 2), "readout": round(ro, 2), "total": round(tot, 2), "glimpses": int(lk.shape[1])})
        feat = out["features"][0, 0].float().cpu()                                  # (32, 32, 768) raw
        w = side * Sz
        r["win"].append([[round(min(max(x - w / 2, 0), Sz - w), 1), round(min(max(y - w / 2, 0), Sz - w), 1), round(w, 1)] for x, y in pts])
        r["state"].append(out["state"])
        r["feats"].append(feat.half())
        r["cos"].append(cos_sim(feat, reference(frame_id(base, t), mname)["feats"] if own else cv_reference(frame_id(base, t), mname)["raw"]))
        r["rgb"].append(feat_rgb(feat, pca(base, mname)))
        r["looks"].append((pts, f, t, sh, fu))
    K = len(looks)
    res = {"reset": cv_reset, "feat": [b64(x) for x in r["rgb"][:K]], "gflops": r["gfl"][:K], "depth": None, "mask": None, "loss": None,
           "depth_err": None, "mask_iou": None, "cos": r["cos"][:K], "depth_vs_dino": None, "mask_iou_vs_dino": None}
    meta = {"name": name, "label": CANVIT[name][0], "step": cv.step, "G": cv.grid, "side": share, "full": full, "windows": r["win"][:K],
            "own_scene": own}
    if not K or not h:
        return res, meta
    refs = {t: (reference(frame_id(base, t), mname)["std"], Ls[t]["target"]) if own else
            (lambda c: (c["std"], c["target"]))(cv_reference(frame_id(base, t), mname)) for t in set(tof)}
    gt = {}
    for t in set(tof):                                                               # the frame's annotated object at 128 x 128
        if t in gts:
            gt[t] = gts[t] if own else (torch.nn.functional.adaptive_avg_pool2d(
                gt_objects(frame_id(base, t), mname)[gobj[t]][0][None, None], P)[0, 0] > 0.5).numpy()
    if "depth" in h:
        dk = ("depth",)
        if dk not in r["dec"] or len(r["dec"][dk]) < K:
            have = r["dec"].get(dk, np.zeros((0, P, P), np.int16))
            r["dec"][dk] = np.concatenate([have, decode({"depth": h["depth"]}, torch.stack(r["feats"][len(have):K]))["depth"]])
        res["depth"] = [b64(x) for x in r["dec"][dk][:K]]
        res["depth_err"] = [float((torch.from_numpy(r["dec"][dk][i].astype(np.float32) / 1000) - refs[tof[i]][1]).abs().mean()) for i in range(K)]
    if "mask" in h and any(q is not None for q in ptns):
        mk = glance_masks(r, K, r["feats"], h, ptns)
        res["mask"] = [None if x is None else b64(x) for x in mk]
        if gt:
            res["mask_iou"] = [iou(mk[i], gt[tof[i]]) if mk[i] is not None and tof[i] in gt else None for i in range(K)]
    dn = {t: cv_dino(frame_id(base, t), mname, own, Ls[t], h, next(q for q, tt in zip(ptns, tof) if tt == t)) for t in set(tof)}
    res["depth_vs_dino"], res["mask_iou_vs_dino"] = vs_dino(
        r["dec"][("depth",)][:K] if ("depth",) in r["dec"] else None, [x[1] if x else None for x in r["mdec"][:K]] if r.get("mdec") else None,
        [dn[t][1] for t in tof], [dn[t][2] for t in tof])
    res["loss"] = [float(((((r["feats"][i].float().view(1, cv.grid ** 2, 768).to(DEV) - m5.std.mean) / m5.std.std).cpu()
                            - refs[tof[i]][0]) ** 2).mean()) for i in range(K)]
    return res, meta


def rk_of(ptn):
    """A prompt (normalised x, y) as a cache key, or None."""
    return None if ptn is None else tuple(round(v, 5) for v in ptn)


def glance_masks(r, K, feats, h, ptns):
    """The masks decoded from each glance's features for that glance's own prompt (ptns: one normalised prompt or None per
    glance), kept in r["mdec"] as (prompt key, mask) and decoded again only where the prompt changed. -> K masks or Nones."""
    r["mdec"] = (r.get("mdec") or [])[:K] + [None] * max(0, K - len(r.get("mdec") or []))
    for i in range(K):
        if ptns[i] is None:
            r["mdec"][i] = None
        elif r["mdec"][i] is None or r["mdec"][i][0] != rk_of(ptns[i]):
            r["mdec"][i] = (rk_of(ptns[i]), decode({"mask": h["mask"]}, feats[i][None], ptns[i])["mask"][0])
    return [x[1] if x else None for x in r["mdec"]]


def cos_sim(a, b):
    """The mean over cells of the cosine similarity between two feature maps (.., 768), raw features."""
    return float(torch.nn.functional.cosine_similarity(a.reshape(-1, 768).float().cpu(), b.reshape(-1, 768).float().cpu(), dim=-1).mean())


def vs_dino(depth, masks, dino_depth, dino_masks):
    """A model's decoded maps against the same decoders on DINOv3's own features of each glance's frame: per glance the mean
    absolute difference of the normalised disparities, and the IoU of the two masks (each inside above probability 0.5)."""
    dd = None if depth is None else [None if g is None else float(np.abs(d.astype(np.float32) - g.astype(np.float32)).mean() / 1000) for d, g in zip(depth, dino_depth)]
    mi = None if masks is None else [None if m is None or g is None else iou(m, g > 127) for m, g in zip(masks, dino_masks)]
    return dd, mi


def light(fid, mname, h, ptn=None):
    """What the page needs of a frame's full view, kept for many frames (the features themselves are in S["ref"], for fewer):
    its GFLOPs, Depth Anything's map, and the decoded depth and (for the prompt ptn) mask of DINOv3's own features."""
    k = (fid, mname)
    L = S["light"].get(k)
    if L is None:
        ref = reference(fid, mname)
        L = S["light"].put(k, {"gflops": ref.get("gflops"), "target": ref["target"], "depth": None, "mask": {},
                               "feat": feat_rgb(ref["feats"][0], pca(split_id(fid)[0], mname))})
    if L["depth"] is None and "depth" in h:
        L["depth"] = decode({"depth": h["depth"]}, reference(fid, mname)["feats"])["depth"][0]
    mg = marigold_file(fid, mname)                    # Marigold's map, if marigold_depth.py has been run for this frame (looked for each time)
    mt = mg.stat().st_mtime if mg.exists() else None
    if L.get("mg_mtime", 0) != mt:
        L["marigold"], L["marigold_info"] = marigold_target(mg, L["target"]) if mt else (None, None)
        L["mg_mtime"] = mt
    if ptn is not None and "mask" in h:
        rk = rk_of(ptn)
        if rk not in L["mask"]:
            L["mask"] = {rk: decode({"mask": h["mask"]}, reference(fid, mname)["feats"], ptn)["mask"][0]}
    return L


def avit_run(reset, base, mname, m, fix, tof, h, ptns, Ls, gts):
    """The model on the request's glances with its canvas carried over the frames or (reset) started afresh at the first
    glance of every frame: for each glance its loss, cost, boxes, feature colours, decoded depth and mask, and their errors."""
    Sz, G = m.frame.scene, m.frame.grid
    key = (base, mname, m.passes, reset)
    r = S["runs"].get(key)
    if r is None:
        r = S["runs"].put(key, {"fix": [], "last": None, "feats": [], "loss": [], "dec": {}, "gfl": [], "boxes": [], "canv": [], "rgb": [], "cos": []})
    n = next((i for i, (a, b) in enumerate(zip(r["fix"], fix)) if a != b), min(len(r["fix"]), len(fix)))
    if n < len(r["fix"]):                               # a glance changed or was removed: keep the glances before it and go on
        for k in ("fix", "feats", "loss", "gfl", "boxes", "canv", "rgb", "cos"):   # from the canvas after them (kept for each glance)
            r[k] = r[k][:n]
        r["derr"] = r.get("derr", [])[:n]
        r["mdec"] = (r.get("mdec") or [])[:n]
        r["dec"] = {k: v[:n] for k, v in r["dec"].items()}
        r["last"] = r["canv"][n - 1] if n else None
    S["runs"].move_to_end(key)
    for p in fix[len(r["fix"]):]:                                                       # one glance at a time, to count each
        fid = frame_id(base, p[3])
        sc, ref = scene(fid, mname)["t"], reference(fid, mname)
        fresh = reset and r["fix"] and r["fix"][-1][3] != p[3]                          # a new frame: no canvas carried into it
        out, c = counted(lambda: glance(m, sc, p, None if fresh else r["last"]))
        r["last"] = out["last"]
        r["canv"].append(out["last"])
        r["boxes"].append(np.round(out["boxes"][0][0], 2).tolist())
        f = out["features"][0]                                                      # (1, G, G, 768)
        fs = (f.view(1, G * G, 768).to(DEV) - m.std.mean) / m.std.std
        r["loss"] += ((fs.cpu() - ref["std"]) ** 2).mean((1, 2)).tolist()
        r["feats"] += [x.half() for x in f]
        r["cos"].append(cos_sim(f[0], ref["feats"]))
        r["rgb"].append(feat_rgb(f[0], pca(base, mname)))
        enc, ro, tot = c.get("Encoder", 0.0), c.get("Sequential", 0.0), c.get("Global", 0.0)   # the read-out: m.m.head
        r["gfl"].append({"encoder": round(enc, 2), "pass": round((tot - enc - ro) / m.passes, 2), "readout": round(ro, 2),
                         "glance": round(tot - ro, 2), "total": round(tot, 2)})
        r["fix"].append(p)
    K = len(fix)
    d = {"reset": reset, "loss": r["loss"][:K], "gflops": r["gfl"][:K], "boxes": r["boxes"][:K], "tokens": [len(b) for b in r["boxes"][:K]],
         "feat": [b64(x) for x in r["rgb"][:K]], "depth": None, "mask": None, "depth_err": None, "mask_iou": None,
         "cos": r["cos"][:K], "depth_vs_dino": None, "mask_iou_vs_dino": None}
    err = lambda a, t: float((torch.from_numpy(a.astype(np.float32) / 1000) - Ls[t]["target"]).abs().mean())
    if K and h:
        dk = ("depth",)
        if dk not in r["dec"] or len(r["dec"][dk]) < K:
            have = r["dec"].get(dk, np.zeros((0, 4 * G, 4 * G), np.int16))
            add = decode({"depth": h["depth"]}, torch.stack(r["feats"][len(have):K])).get("depth") if "depth" in h else None
            r["dec"][dk] = have if add is None else np.concatenate([have, add])
        if "depth" in h:
            d["depth"] = [b64(x) for x in r["dec"][dk][:K]]
            r["derr"] = r.get("derr", [])[:K]
            r["derr"] += [err(r["dec"][dk][i], tof[i]) for i in range(len(r["derr"]), K)]
            d["depth_err"] = r["derr"][:K]
        if "mask" in h and any(q is not None for q in ptns):
            mk = glance_masks(r, K, r["feats"], h, ptns)
            d["mask"] = [None if x is None else b64(x) for x in mk]
            if gts:
                d["mask_iou"] = [iou(mk[i], gts[tof[i]]) if mk[i] is not None and tof[i] in gts else None for i in range(K)]
        d["depth_vs_dino"], d["mask_iou_vs_dino"] = vs_dino(
            r["dec"][dk][:K] if "depth" in h else None, [x[1] if x else None for x in r["mdec"][:K]] if r.get("mdec") else None,
            [Ls[t]["depth"] for t in tof], [Ls[t]["mask"].get(rk_of(q)) if q is not None else None for t, q in zip(tof, ptns)])
    return d


def run(req):
    """The glances of the request, on a still or over the frames of a video (each glance's frame: look_of). The model's
    canvas is carried from glance to glance and from frame to frame unchanged, or, with "reset" in the request, started
    afresh at the first glance of every frame; with "avit_alt" the other of the two is run as well ("avit_alt" in the
    response), for the Maps panel's rows. "canvit" in the request: CanViT-B on the same glances, for each of its "resets"
    (false: carried, true: reset at every frame). Each glance is scored against its own frame: the feature loss against
    DINOv3's features of that frame, the depth error against Depth Anything's map of it, the mask IoU against that frame's
    annotation. "frames" in the response: for each frame with a glance and the frame shown ("t" in the request), the full
    view's maps and errors, except the frames the page says it has ("have")."""
    t0 = time.time()
    base, mname = split_id(req["img"])[0], req["model"]
    passes = int(req.get("passes") or 0)
    m = model(mname)
    Sz, G = m.frame.scene, m.frame.grid
    T = n_frames(base)
    fix = [look_of(e, Sz) for e in req.get("fix", [])[:MAX_GLANCES]]
    fix = [(p, f, c, min(t, T - 1)) for p, f, c, t in fix]
    cur = min(max(int(req.get("t") or 0), 0), T - 1)
    m.passes = passes or 3
    h = heads()
    K = len(fix)
    tof = [p[3] for p in fix]
    # the prompt of each frame: the one set on it ("prompts": {frame: [x, y]}), else the latest set on an earlier frame, else
    # the earliest set on a later one ("prompt": one point for every frame, as before)
    PR = {int(k): v for k, v in (req.get("prompts") or {}).items() if v}
    if not PR and req.get("prompt"):
        PR = {0: req["prompt"]}
    prompt_at = lambda t: None if not PR else PR[max([k for k in PR if k <= t], default=min(PR))]
    norm = lambda q: None if q is None else [(float(q[0]) + 0.5) / Sz, (float(q[1]) + 0.5) / Sz]
    pts = {t: prompt_at(t) for t in sorted(set(tof + [cur]))}
    pt, ptns = pts[cur], [norm(pts[t]) for t in tof]
    Ls = {t: light(frame_id(base, t), mname, h, norm(pts[t])) for t in pts}
    err = lambda a, t: float((torch.from_numpy(a.astype(np.float32) / 1000) - Ls[t]["target"]).abs().mean())
    res = {"model": mname, "scene": Sz, "G": G, "K": K, "passes": m.passes, "T": T, "t": cur, "t_of": tof,
           "looks": [{"fix": [list(q) for q in pts], "f": f, "case": case or "pattern", "t": t} for pts, f, case, t in fix],
           "heads": sorted(h.keys()), "frames": {}}
    # the full view of each frame, and the frame's annotated object under the prompt
    have = set(int(t) for t in req.get("have") or [])
    gts, gobj, obj = {}, {}, None
    for t, L in Ls.items():
        rk = rk_of(norm(pts[t]))
        fm = L["mask"].get(rk) if rk is not None else None
        F = {"prompt": pts[t], "gflops_full": L["gflops"], "depth_err_full": err(L["depth"], t) if L["depth"] is not None else None,
             "mask_iou_full": None, "gt": None}
        if fm is not None:
            g, o, how = gt_mask(frame_id(base, t), mname, pts[t], fm)
            if g is not None:
                gts[t], gobj[t] = g, o
                F["mask_iou_full"] = iou(fm, g)
                F["gt"] = {"object": o, "how": how, "source": f"DAVIS 2017 annotation, frame {t:05d}"}
                obj = o if t == cur else obj
        if t not in have:
            F["ref"] = {"depth": b64(L["depth"]) if L["depth"] is not None else None,
                        "target": b64((L["target"] * 1000).clamp(-32000, 32000).round().short().numpy()),
                        "marigold": b64((L["marigold"] * 1000).clamp(-32000, 32000).round().short().numpy()) if L.get("marigold") is not None else None,
                        "marigold_info": L.get("marigold_info"),
                        "mask": b64(fm) if fm is not None else None, "feat": b64(L["feat"])}
            if t in gts:
                F["gt"]["mask"] = b64(gts[t].astype(np.uint8) * 255)
        res["frames"][str(t)] = F
    reset = bool(req.get("reset"))                    # the variant the page's main views show
    res.update(avit_run(reset, base, mname, m, fix, tof, h, ptns, Ls, gts))
    res["avit_alt"] = avit_run(not reset, base, mname, m, fix, tof, h, ptns, Ls, gts) if req.get("avit_alt") else None
    if req.get("canvit"):
        spec = req["canvit"]
        want = [bool(v) for v in (spec.get("resets") if spec.get("resets") is not None else [spec.get("reset")])][:2] or [False]
        cvres = {"carried": None, "reset": None}
        for v in dict.fromkeys(want):
            d, meta = canvit_run(spec, v, base, mname, fix, tof, h, ptns, Ls, gts, gobj)
            cvres["reset" if v else "carried"] = d
        res["canvit"] = {**meta, **cvres}
    C = res["frames"][str(cur)]                                                         # the frame shown, also at the top level
    res.update(depth_err_full=C["depth_err_full"], mask_iou_full=C["mask_iou_full"], gflops_full=C["gflops_full"])
    res["ms"] = round(1000 * (time.time() - t0))
    try:
        json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "img": base, "frames": T, "frame_shown": cur, "model": mname, "passes": m.passes,
                   "canvas": "reset at every frame" if reset else "carried",
                   "fix": [{"frame": t, "fix": [list(q) for q in pts], "zoom_in": f, "token_set": case or "pattern"} for pts, f, case, t in fix],
                   "tokens": res["tokens"], "prompt": pt, "prompts_by_frame": PR, "gt_object": obj,
                   "full_view_by_frame": {t: {k: v for k, v in F.items() if k in ("depth_err_full", "mask_iou_full")} for t, F in res["frames"].items()},
                   **{k: res[k] for k in ("loss", "depth_err", "depth_err_full", "mask_iou", "mask_iou_full", "gflops", "gflops_full")}},
                  open(HERE / "last_run.json", "w"), indent=1)
    except OSError:
        pass
    return res


def info():
    out = {"models": [], "examples": [{"id": f"davis:{n}", "name": n, "frames": n_frames(f"davis:{n}")} for n in EXAMPLES if (DAVIS / n / "00000.jpg").exists()],
           "heads": {}, "canvit": [{"name": k, "label": lab} for k, (lab, p) in CANVIT.items() if p.exists()]}
    for name, p in MODELS.items():
        m = model(name)
        out["models"].append({"name": name, "scene": m.frame.scene, "grid": m.frame.grid, "passes": m.passes,
                              "pattern": fovea(m)})
    h = heads()
    for k in ("depth", "mask"):
        p = HERE / f"head_{k}.pt"
        if k in h and p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)[k]
            out["heads"][k] = {"step": ck.get("step"), "val": ck.get("val"), "val_iou": ck.get("val_iou")}
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def json(self, obj, code=200):
        self.send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self.send(200, (HERE / "viewer.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/info":
                with LOCK:
                    return self.json(info())
            if u.path == "/api/saved.zip":
                body = saved_zip(q["dir"])
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="{clean_name(q["dir"])}.zip"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                return self.wfile.write(body)
            if u.path == "/api/states":
                return self.json({"states": list_states()})
            if u.path == "/api/state" and q.get("export"):
                o = export_state(q["export"])
                return self.json(o) if o else self.json({"error": f"no state in the export {q['export']}"}, 404)
            if u.path == "/api/state":
                f = STATES / f"{clean_name(q['name'])}.json"
                if not f.exists():
                    return self.json({"error": f"no saved state {q['name']}"}, 404)
                return self.send(200, f.read_bytes(), "application/json")
            if u.path == "/api/frames":
                with LOCK:
                    image(q["img"])                                                     # 404-like error for an unknown image
                    return self.json({"frames": n_frames(split_id(q["img"])[0])})
            if u.path == "/api/scene.jpg":
                with LOCK:
                    k = min(max(int(q.get("scale") or 1), 1), 4)
                    return self.send(200, scene(q["img"], q["model"])["jpeg"] if k == 1 else scene_hires(q["img"], q["model"], k), "image/jpeg")
            if u.path == "/api/thumb.jpg":
                with LOCK:
                    im = image(q["img"])["pil"].copy()
                s = min(im.size)
                im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2))
                im.thumbnail((160, 160))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=85)
                return self.send(200, buf.getvalue(), "image/jpeg")
            self.json({"error": "not found"}, 404)
        except Exception as e:                                                          # noqa: BLE001
            traceback.print_exc()
            self.json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n)
        try:
            if u.path == "/api/upload":
                name = self.headers.get("X-Name") or "upload"
                try:
                    im = Image.open(io.BytesIO(body)).convert("RGB")
                except Exception:                                                       # noqa: BLE001  not an image: a video
                    with LOCK:
                        vid, nf = save_video(body, name)
                    return self.json({"id": vid, "name": name, "frames": nf})
                img_id = "up:" + hashlib.sha1(body).hexdigest()[:12]
                UPLOADS.mkdir(exist_ok=True)
                (UPLOADS / f"{img_id[3:]}.bin").write_bytes(body)
                json.dump({"name": name}, open(UPLOADS / f"{img_id[3:]}.json", "w"))
                with LOCK:
                    S["images"][img_id] = {"name": name, "pil": im}
                return self.json({"id": img_id, "name": S["images"][img_id]["name"], "frames": 1})
            if u.path == "/api/state":
                return self.json({"name": save_state(body)})
            if u.path == "/api/save":
                return self.json(save_pictures(json.loads(body)))
            if u.path == "/api/run":
                req = json.loads(body)
                with LOCK:
                    return self.json(run(req))
            self.json({"error": "not found"}, 404)
        except Exception as e:                                                          # noqa: BLE001
            traceback.print_exc()
            self.json({"error": f"{type(e).__name__}: {e}"}, 500)


def main():
    global DEV
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8803)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    DEV = a.device
    torch.set_num_threads(a.threads)
    need = [(p, "the model file") for p in MODELS.values()] + [(DINO / "model.safetensors", "DINOv3 ViT-B/16 (config.json and model.safetensors)"),
                                                              (DA / "model.safetensors", "Depth Anything V2 Small (config.json and model.safetensors)")]
    missing = [f"  {p}: {what}" for p, what in need if not p.exists()]
    if missing:                                                                          # say what is missing before any model loads
        sys.exit("The viewer cannot start, these files are missing (see README.md):\n" + "\n".join(missing))
    with LOCK:
        info()                                                                          # load the models before serving
    print(f"serving http://{a.bind}:{a.port}/ on {DEV}", flush=True)
    ThreadingHTTPServer((a.bind, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
