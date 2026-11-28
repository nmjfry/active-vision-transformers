"""Turn a live aViT + KV-tracker session (a Rerun .rrd) into the static files viewer.html reads.

The recording is made with Rerun 0.43.2 and has one timeline, "frame". What is read, by entity:
  /world/live/cam                  Transform3D: world-from-camera rotation (mat3x3, column-major) and translation, every frame
  /world/live/cam/image            Pinhole (intrinsics, they change from frame to frame) and EncodedImage (512 x 512 JPEG)
  /world/live/cam/image/glimpses   Boxes2D: glimpse centres (x, y px); the boxes only mark the fixation
  /world/live/points               Points3D: the frame's point cloud (every 4th pixel, the lowest-confidence 30% dropped)
  /world/map, /world/map/kfNN      keyframe list and keyframe poses, written again at every map update
  /world/map/points                Points3D: the map's point cloud at every map update
  /features                        Tensor 32 x 32 x 1024 float16: the frame's feature map, standardised
  /session, /features/info, /status, /timing/*   the session's settings (JSON), notes, per-frame status text and timings
The world frame is the first keyframe's camera with OpenCV axes (x right, y down, z forward); the scale is VGGT-Omega's.

What is written, under sessions/<name>/:
  meta.json       per frame: pose, intrinsics, glimpse centres, where each glimpse meets the frame's points, timings; the map
                  updates with their keyframes; the box the points are quantised in; the session's settings
  frames/NNNN.jpg the frames, the bytes as logged
  live/NNN.bin    the frames' point clouds, LIVE_CHUNK frames a file: all positions (uint16 x 3, quantised in the box), then
                  all colours (uint8 x 3), then for the viewer's filters each point's depth edge and depth (uint8 each, see
                  edge_depth() below), then each point's normal (int8 x 3, see pseudo_normals() below)
  map/N.bin       the map's point cloud at update N, the same layout
  pca.bin         the feature maps as colours: uint8, frames x 32 x 32 x 3 (see pca() below)
  standin/NNNN.jpg  for a frame whose picture in the recording is one flat colour: a stand-in made from the keyframes'
                  pictures (see standins() below)
and sessions/index.json lists the sessions.

A glimpse's 3D point ("hit") is the frame's point whose pixel is nearest to the glimpse centre, if within HIT_PX pixels;
otherwise there is none (the frame's points are a quarter-resolution grid with the least confident 30% removed).

The recording is downloaded data: run with -I and keep it in its own folder.
Run: env/bin/python -I extract.py download/test_run.rrd [--name test_run]
"""
import argparse
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
from PIL import Image

HERE = Path(__file__).resolve().parent
LIVE_CHUNK = 16          # frames a file of live points
HIT_PX = 8.0             # a glimpse meets a point if the point's pixel is this near to the glimpse centre
PCA_BLOCK = 24           # frames a block when the covariance of the features is accumulated
OCCLUDED = 1.10          # stand-in pictures: a point is hidden in a keyframe if it lies this many times deeper than the keyframe sees

ap = argparse.ArgumentParser()
ap.add_argument("rrd")
ap.add_argument("--name", default=None, help="the session's folder name (default: the file's name)")
ap.add_argument("--label", default=None, help="a line shown in the viewer's session list")
args = ap.parse_args()
RRD = str(Path(args.rrd).resolve())
name = args.name or Path(RRD).stem
if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
    raise SystemExit(f"session name {name!r}: letters, digits, _ . - only")
OUT = HERE / "sessions" / name
t_start = time.time()


def chunks(*content):
    """The chunks of the entities given (exact paths or /** patterns), lazily."""
    return iter(rr.chunk.RrdReader(RRD).stream().filter(content=list(content)))


def rows(entity, *columns):
    """(frame, values...) for every row of entity that has all of columns, sorted by frame. A value is the row's Arrow
    scalar: one logged batch."""
    out = []
    for c in chunks(entity):
        if c.entity_path != entity:
            continue
        rb = c.to_record_batch()
        if "frame" not in rb.schema.names or any(col not in rb.schema.names for col in columns):
            continue
        frames = rb.column("frame").to_pylist()
        cols = [rb.column(col) for col in columns]
        for i, f in enumerate(frames):
            if all(col[i].is_valid for col in cols):
                out.append((f, *[col[i] for col in cols]))
    out.sort(key=lambda r: r[0])
    return out


def static_text(entity):
    for c in chunks(entity):
        if c.entity_path == entity:
            rb = c.to_record_batch()
            if "TextDocument:text" in rb.schema.names:
                return rb.column("TextDocument:text").to_pylist()[0][0]
    return None


def vec(scalar, width):
    """A logged batch of fixed-size lists as an array (n, width)."""
    return np.asarray(scalar.values.flatten()).reshape(-1, width)


def rgb(scalar):
    """Rerun colours (uint32 0xRRGGBBAA) as uint8 (n, 3)."""
    c = np.asarray(scalar.values).astype(np.uint32)
    return np.stack([c >> 24, c >> 16, c >> 8], 1).astype(np.uint8)


def r3(a):
    return [round(float(x), 6) for x in np.asarray(a).ravel()]


# ---------------------------------------------------------------- poses, intrinsics, frames, glimpses
recs = rr.chunk.RrdReader(RRD).recordings()
print(f"{RRD}: application {recs[0].application_id!r}, Rerun SDK {rr.__version__}")
cam = rows("/world/live/cam", "Transform3D:mat3x3", "Transform3D:translation")
frame_ids = [f for f, *_ in cam]
N = len(frame_ids)
if frame_ids != list(range(N)):
    raise SystemExit(f"the frames are not 0..{N - 1} without gaps (first {frame_ids[:5]}); this script assumes they are")
R = np.stack([vec(m, 9)[0].reshape(3, 3).T for _, m, _ in cam])            # column-major -> world-from-camera, row-major
T = np.stack([vec(t, 3)[0] for _, _, t in cam])
log_ns = {}
for c in chunks("/world/live/cam"):
    if c.entity_path == "/world/live/cam":
        rb = c.to_record_batch()
        log_ns.update(zip(rb.column("frame").to_pylist(), np.asarray(rb.column("log_time").cast(pa.int64())).tolist()))
time_s = [(log_ns[f] - log_ns[0]) / 1e9 for f in frame_ids]
print(f"{N} frames, {time_s[-1]:.1f} s; rotations: largest |det - 1| {np.abs(np.linalg.det(R) - 1).max():.1e}")

pin = rows("/world/live/cam/image", "Pinhole:image_from_camera", "Pinhole:resolution")
if [f for f, *_ in pin] != frame_ids:
    raise SystemExit("not every frame has intrinsics")
Kc = np.stack([vec(k, 9)[0] for _, k, _ in pin])                               # column-major 3 x 3
K = np.stack([Kc[:, 0], Kc[:, 4], Kc[:, 6], Kc[:, 7]], 1)                      # fx, fy, cx, cy
res = vec(pin[0][2], 2)[0]
S = int(res[0])
if not (np.allclose([vec(r_, 2)[0] for _, _, r_ in pin], res) and res[0] == res[1]):
    raise SystemExit("the frames are not all the same square size")
if np.abs(Kc[:, [1, 2, 3, 5]]).max() > 1e-6:
    raise SystemExit("the intrinsics have skew or other unexpected terms")

(OUT / "frames").mkdir(parents=True, exist_ok=True)
(OUT / "live").mkdir(exist_ok=True)
(OUT / "map").mkdir(exist_ok=True)
n_img, img_bytes, blank = 0, 0, {}
for c in chunks("/world/live/cam/image"):
    rb = c.to_record_batch()
    if c.entity_path != "/world/live/cam/image" or "EncodedImage:blob" not in rb.schema.names:
        continue
    media = rb.column("EncodedImage:media_type").to_pylist()
    blob = rb.column("EncodedImage:blob")
    for i, f in enumerate(rb.column("frame").to_pylist()):
        if media[i] and media[i][0] != "image/jpeg":
            raise SystemExit(f"frame {f}: media type {media[i][0]}, expected image/jpeg")
        data = np.asarray(blob[i].values[0].values).tobytes()      # scalars, not .values.values: that ignores the row's offsets
        if data[:2] != b"\xff\xd8" or data[-2:] != b"\xff\xd9":
            raise SystemExit(f"frame {f}: the image is not one whole JPEG")
        (OUT / "frames" / f"{f:04d}.jpg").write_bytes(data)
        small = np.asarray(Image.open(io.BytesIO(data)).convert("RGB").resize((64, 64)), np.float32)
        blank[f] = bool(small.std() < 1.0)                         # one flat colour: the phone sent no picture for this frame
        n_img += 1
        img_bytes += len(data)
if n_img != N:
    raise SystemExit(f"{n_img} images for {N} frames")
blank_ids = [f for f in frame_ids if blank[f]]
print(f"frames: {N} JPEGs of {S} px, {img_bytes / 1e6:.1f} MB; {len(blank_ids)} are one flat colour (no picture)"
      + (f", frames {blank_ids[0]} to {blank_ids[-1]}" if blank_ids else ""))

glimpses = {f: (vec(c_, 2), vec(h, 2)) for f, c_, h in rows("/world/live/cam/image/glimpses", "Boxes2D:centers", "Boxes2D:half_sizes")}
mark_half = sorted({float(h) for _, hs in glimpses.values() for h in hs.ravel()})
print(f"glimpses: {np.bincount([len(glimpses.get(f, ([], []))[0]) for f in frame_ids]).tolist()} frames with 0, 1, 2, ... glimpses; "
      f"mark half-sizes {mark_half}")

# ---------------------------------------------------------------- timings and status
timing = {}
for key in ("tokens_ms", "aggregator_ms", "live_ms", "map_ms"):
    timing[key] = {f: float(np.asarray(v.values)[0]) for f, v in rows(f"/timing/{key}", "Scalars:scalars")}
status = {f: s.as_py()[0] for f, s in rows("/status", "TextDocument:text")}
cam_frame, fps = {}, {}
for f, s in status.items():
    m = re.search(r"camera frame (\d+)", s)
    if m:
        cam_frame[f] = int(m.group(1))
    m = re.search(r"([\d.]+) fps", s)
    if m:
        fps[f] = float(m.group(1))
session_text = static_text("/session")
session = None
if session_text:
    m = re.search(r"```json\s*(.*?)```", session_text, re.S)
    try:
        session = json.loads(m.group(1) if m else session_text)
    except Exception:                                              # kept as text if it is not JSON
        session = {"text": session_text}
features_info = static_text("/features/info")
STEP = int(((session or {}).get("points") or {}).get("step", 4))    # the points are those of every STEP-th pixel

# ---------------------------------------------------------------- point clouds
live = {}
for f, p, c_ in rows("/world/live/points", "Points3D:positions", "Points3D:colors"):
    live[f] = (vec(p, 3).astype(np.float32), rgb(c_))
if sorted(live) != frame_ids:
    raise SystemExit("not every frame has a point cloud")
radius = [float(np.asarray(r_.values)[0]) for _, r_ in rows("/world/live/points", "Points3D:radii")][:1]
maps = [(f, vec(p, 3).astype(np.float32), rgb(c_)) for f, p, c_ in rows("/world/map/points", "Points3D:positions", "Points3D:colors")]
for f, (p, c_) in live.items():
    if len(p) != len(c_) or not np.isfinite(p).all():
        raise SystemExit(f"frame {f}: {len(p)} points, {len(c_)} colours, or a point that is not finite")
everything = np.concatenate([p for p, _ in live.values()] + [p for _, p, _ in maps] + [T])
lo, hi = everything.min(0), everything.max(0)
pad = 0.001 * (hi - lo).max()
lo, hi = lo - pad, hi + pad
print(f"points: {sum(len(p) for p, _ in live.values()):,} live ({min(len(p) for p, _ in live.values())} to "
      f"{max(len(p) for p, _ in live.values())} a frame), map updates at frames {[f for f, *_ in maps]} with "
      f"{[len(p) for _, p, _ in maps]} points; box {lo.round(3).tolist()} to {hi.round(3).tolist()}; "
      f"quantisation step {((hi - lo) / 65535).max():.1e}")


def quantise(p):
    return np.round((p - lo) / (hi - lo) * 65535).astype(np.uint16)


def edge_depth(p, Rc, tc, Kc):
    """Two numbers for each of the points p of one camera (Rc, tc, Kc), for the viewer's filters. The recording has no
    confidence for its points (the least confident were dropped before logging), so these are from the geometry only.
    depth: along the camera's axis. edge: the largest relative step in depth, |z - z_n| / z, to a neighbour on the camera's
    grid of every STEP-th pixel, over the up to 8 neighbours that have a point; 1 for a point with fewer than 2 such
    neighbours (an isolated point) or outside the grid."""
    pc = (p.astype(np.float64) - tc) @ Rc
    z = pc[:, 2]
    n = S // STEP
    with np.errstate(invalid="ignore", divide="ignore"):
        gx = np.floor((Kc[0] * pc[:, 0] / z + Kc[2]) / STEP)
        gy = np.floor((Kc[1] * pc[:, 1] / z + Kc[3]) / STEP)
    ok = (z > 0) & (gx >= 0) & (gx < n) & (gy >= 0) & (gy < n)
    gx, gy = gx[ok].astype(np.int64), gy[ok].astype(np.int64)
    Z = np.full((n + 2, n + 2), np.nan)
    Z[gy + 1, gx + 1] = z[ok]
    c, best, cnt = Z[1:-1, 1:-1], np.zeros((n, n)), np.zeros((n, n))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                with np.errstate(invalid="ignore"):
                    d = np.abs(c - Z[1 + dy:n + 1 + dy, 1 + dx:n + 1 + dx]) / c
                valid = ~np.isnan(d)
                best = np.where(valid, np.maximum(best, d), best)
                cnt += valid
    edge = np.ones(len(p))
    edge[ok] = np.where(cnt >= 2, best, 1.0)[gy, gx]
    return np.clip(edge, 0, 1), z


def pseudo_normals(p, Rc, tc, Kc):
    """A normal for each of the points p of one camera (Rc, tc, Kc), from its depth, for drawing the points as surfels: int8
    (n, 3), the unit normal in the world x 127, or zeros where there is none. On the camera's grid of every STEP-th pixel,
    a point's normal is the cross product of the differences of its neighbours' positions along the grid's two directions
    (across both neighbours where both have a point, else to the one that has; a neighbour more than a tenth deeper or
    nearer than the point is not used, so that a normal does not span a depth edge). It is turned towards the camera and
    then averaged with the normals of the neighbours of similar depth (3 x 3)."""
    P = p.astype(np.float64)
    pc = (P - tc) @ Rc
    z = pc[:, 2]
    n = S // STEP
    with np.errstate(invalid="ignore", divide="ignore"):
        gx = np.floor((Kc[0] * pc[:, 0] / z + Kc[2]) / STEP)
        gy = np.floor((Kc[1] * pc[:, 1] / z + Kc[3]) / STEP)
    ok = (z > 0) & (gx >= 0) & (gx < n) & (gy >= 0) & (gy < n)
    gx, gy = gx[ok].astype(np.int64), gy[ok].astype(np.int64)
    G, Z = np.full((n + 2, n + 2, 3), np.nan), np.full((n + 2, n + 2), np.nan)
    G[gy + 1, gx + 1] = P[ok]
    Z[gy + 1, gx + 1] = z[ok]
    c, zc = G[1:-1, 1:-1], Z[1:-1, 1:-1]

    def near(dy, dx):
        """Is the neighbour at (dy, dx) a point of similar depth?"""
        with np.errstate(invalid="ignore"):
            return np.abs(Z[1 + dy:n + 1 + dy, 1 + dx:n + 1 + dx] - zc) <= 0.1 * zc

    def along(dy, dx):
        """The difference of positions along one direction of the grid."""
        a, b = G[1 - dy:n + 1 - dy, 1 - dx:n + 1 - dx], G[1 + dy:n + 1 + dy, 1 + dx:n + 1 + dx]
        ka, kb = near(-dy, -dx)[..., None], near(dy, dx)[..., None]
        return np.where(ka & kb, b - a, np.where(kb, b - c, np.where(ka, c - a, np.nan)))

    with np.errstate(invalid="ignore", divide="ignore"):
        nrm = np.cross(along(0, 1), along(1, 0))
        nrm = nrm / np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = np.where(np.isfinite(nrm).all(-1, keepdims=True), nrm, 0.0)
        nrm = np.where(((nrm * (tc - c)).sum(-1) < 0)[..., None], -nrm, nrm)          # towards the camera
    pad = np.zeros((n + 2, n + 2, 3))
    pad[1:-1, 1:-1] = nrm
    acc = np.zeros((n, n, 3))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            acc += np.where(near(dy, dx)[..., None], pad[1 + dy:n + 1 + dy, 1 + dx:n + 1 + dx], 0.0)
    ln = np.linalg.norm(acc, axis=-1, keepdims=True)
    acc = np.where(ln > 1e-9, acc / np.maximum(ln, 1e-9), 0.0)
    out = np.zeros((len(p), 3))
    out[ok] = acc[gy, gx]
    return np.round(out * 127).astype(np.int8)


def filter_bytes(edge, z):
    """edge and depth as bytes: edge x 255, and depth / DEPTH_SCALE x 255 (deeper points take 255)."""
    return (np.round(edge * 255).astype(np.uint8).tobytes()
            + np.round(np.clip(np.nan_to_num(z, nan=0.0) / DEPTH_SCALE, 0, 1) * 255).astype(np.uint8).tobytes())


live_ed = {f: edge_depth(live[f][0], R[f], T[f], K[f]) for f in frame_ids}
live_n = {f: pseudo_normals(live[f][0], R[f], T[f], K[f]) for f in frame_ids}
print(f"normals: {100 * np.mean([np.any(v != 0, 1).mean() for v in live_n.values()]):.1f}% of the frames' points have one")
all_z = np.concatenate([z for _, z in live_ed.values()])
DEPTH_SCALE = float(np.ceil(np.percentile(all_z, 99.9) * 20) / 20)          # depths are stored as a share of this
all_e = np.concatenate([e for e, _ in live_ed.values()])
print(f"filters: depth of the frames' points: median {np.median(all_z):.2f}, 90th percentile {np.percentile(all_z, 90):.2f}, "
      f"99.9th {np.percentile(all_z, 99.9):.2f} (stored up to {DEPTH_SCALE}); depth edge above 0.03 / 0.05 / 0.1 / 0.2: "
      + " / ".join(f"{100 * (all_e > t).mean():.1f}%" for t in (0.03, 0.05, 0.1, 0.2)) + f"; isolated: {100 * (all_e >= 1).mean():.1f}%")
for start in range(0, N, LIVE_CHUNK):
    fs = frame_ids[start:start + LIVE_CHUNK]
    with open(OUT / "live" / f"{start // LIVE_CHUNK:03d}.bin", "wb") as fh:
        fh.write(np.concatenate([quantise(live[f][0]) for f in fs]).tobytes())
        fh.write(np.concatenate([live[f][1] for f in fs]).tobytes())
        fh.write(b"".join(np.round(live_ed[f][0] * 255).astype(np.uint8).tobytes() for f in fs))
        fh.write(b"".join(filter_bytes(*live_ed[f])[len(live[f][0]):] for f in fs))
        fh.write(b"".join(live_n[f].tobytes() for f in fs))

# where each glimpse meets the frame's points
hits, hit_px = [], []
for f in frame_ids:
    p, _ = live[f]
    pc = (p - T[f]) @ R[f]                                         # camera coordinates: R^T (p - t)
    u = K[f, 0] * pc[:, 0] / pc[:, 2] + K[f, 2]
    v = K[f, 1] * pc[:, 1] / pc[:, 2] + K[f, 3]
    row = []
    for cx, cy in glimpses.get(f, (np.zeros((0, 2)), None))[0]:
        d = np.hypot(u - cx, v - cy)
        j = int(d.argmin())
        hit_px.append(float(d[j]))
        row.append(r3(p[j]) if d[j] <= HIT_PX else None)
    hits.append(row)
n_gl = sum(len(h) for h in hits)
print(f"glimpse hits: {sum(x is not None for h in hits for x in h)} of {n_gl} glimpses have a point within {HIT_PX:.0f} px "
      f"(median distance {np.median(hit_px):.1f} px)")

# ---------------------------------------------------------------- the map's keyframes
key_lists = {f: [int(x) for x in np.asarray(v.values)] for f, v in rows("/world/map", "keyframe_frames")}
kf_names = sorted({c.entity_path for c in chunks("/world/map/**") if re.fullmatch(r"/world/map/kf\d+", c.entity_path)})
kf_pose, kf_pin = {}, {}
for kf in kf_names:
    for f, m, t, fi in rows(kf, "Transform3D:mat3x3", "Transform3D:translation", "frame_index"):
        kf_pose[(kf, f)] = (vec(m, 9)[0].reshape(3, 3).T, vec(t, 3)[0], int(np.asarray(fi.values)[0]))
    for f, k_, r_ in rows(kf + "/image", "Pinhole:image_from_camera", "Pinhole:resolution"):
        kc, rs = vec(k_, 9)[0], vec(r_, 2)[0]
        kf_pin[(kf, f)] = [kc[0] / rs[0] * S, kc[4] / rs[1] * S, kc[6] / rs[0] * S, kc[7] / rs[1] * S]    # in frame pixels
updates = []
for i, (f, p, _) in enumerate(maps):
    kfs = []
    for kf in kf_names:
        if (kf, f) in kf_pose:
            Rk, tk, fi = kf_pose[(kf, f)]
            kfs.append({"name": kf.rsplit("/", 1)[1], "frame_index": fi, "R": r3(Rk), "t": r3(tk),
                        "K": r3(kf_pin.get((kf, f), K[fi] if fi < N else K[0]))})
    if f in key_lists and sorted(k["frame_index"] for k in kfs) != sorted(key_lists[f]):
        print(f"  note: map update at frame {f}: keyframes {[k['frame_index'] for k in kfs]}, but the list says {key_lists[f]}")
    # are the map's points stored keyframe by keyframe, equal blocks? Then a block's points lie on its keyframe's pixel grid
    # (every 4th pixel centre), which a point of another keyframe does with probability about a quarter
    block = len(p) // len(kfs) if kfs and len(p) % len(kfs) == 0 else None
    if block:
        for k, kf in enumerate(kfs):
            q = p[k * block:(k + 1) * block].astype(np.float64)
            pc = (q - np.array(kf["t"])) @ np.array(kf["R"]).reshape(3, 3)
            u = kf["K"][0] * pc[:, 0] / pc[:, 2] + kf["K"][2]
            if np.mean(np.abs(u / 4 - np.round(u / 4 - 0.125) - 0.125) < 0.13) < 0.9:
                block = None
                break
    updates.append({"frame": f, "points": len(p), "file": f"map/{i}.bin", "map_ms": timing["map_ms"].get(f), "keyframes": kfs,
                    "block": block})
# the map's points: positions, colours, then each point's depth edge and depth in its own keyframe (zeros, so never
# filtered, if the points are not stored keyframe by keyframe)
for i, (f, p, c_) in enumerate(maps):
    u_ = updates[i]
    edge, z, nrm = np.zeros(len(p)), np.zeros(len(p)), np.zeros((len(p), 3), np.int8)
    if u_["block"]:
        for k, kf in enumerate(u_["keyframes"]):
            sl = slice(k * u_["block"], (k + 1) * u_["block"])
            Rk, tk = np.array(kf["R"]).reshape(3, 3), np.array(kf["t"])
            edge[sl], z[sl] = edge_depth(p[sl], Rk, tk, kf["K"])
            nrm[sl] = pseudo_normals(p[sl], Rk, tk, kf["K"])
    with open(OUT / "map" / f"{i}.bin", "wb") as fh:
        fh.write(quantise(p).tobytes())
        fh.write(c_.tobytes())
        fh.write(filter_bytes(edge, z))
        fh.write(nrm.tobytes())
print(f"map: {len(updates)} updates, keyframes at frames {[k['frame_index'] for k in updates[-1]['keyframes']] if updates else []}; "
      f"points stored keyframe by keyframe: {[u['block'] is not None for u in updates]}")

# ---------------------------------------------------------------- stand-in pictures for the frames without one
def bilinear(a, x, y):
    """a (H, W) or (H, W, C) at the index coordinates x, y (arrays of one shape), clamped at the borders."""
    H, W = a.shape[:2]
    x, y = np.clip(x, 0, W - 1), np.clip(y, 0, H - 1)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    ax, ay = x - x0, y - y0
    if a.ndim == 3:
        ax, ay = ax[..., None], ay[..., None]
    return (a[y0, x0] * (1 - ax) + a[y0, x1] * ax) * (1 - ay) + (a[y1, x0] * (1 - ax) + a[y1, x1] * ax) * ay


def camera_view(p, Rc, tc, Kc):
    """World points in a camera's picture: u, v (px) and depth."""
    pc = (p - tc) @ Rc
    return Kc[0] * pc[..., 0] / pc[..., 2] + Kc[2], Kc[1] * pc[..., 1] / pc[..., 2] + Kc[3], pc[..., 2]


def depth_grid(p, Rc, tc, Kc):
    """The depth of the points p in the camera (Rc, tc, Kc) on the grid of every STEP-th pixel (the points are those of the
    pixels with centre STEP k + 0.5); a cell without a point takes the mean of its neighbours that have one, repeatedly."""
    u, v, z = camera_view(p, Rc, tc, Kc)
    n = S // STEP
    gx, gy = np.floor(u / STEP).astype(np.int64), np.floor(v / STEP).astype(np.int64)
    ok = (z > 0) & (gx >= 0) & (gx < n) & (gy >= 0) & (gy < n)
    d, have = np.zeros((n, n)), np.zeros((n, n), bool)
    d[gy[ok], gx[ok]] = z[ok]
    have[gy[ok], gx[ok]] = True
    if not have.any():
        return None
    while not have.all():
        tot, cnt = np.zeros_like(d), np.zeros_like(d)
        dm = d * have
        tot[1:] += dm[:-1]; cnt[1:] += have[:-1]
        tot[:-1] += dm[1:]; cnt[:-1] += have[1:]
        tot[:, 1:] += dm[:, :-1]; cnt[:, 1:] += have[:, :-1]
        tot[:, :-1] += dm[:, 1:]; cnt[:, :-1] += have[:, 1:]
        new = ~have & (cnt > 0)
        d[new] = tot[new] / cnt[new]
        have |= new
    return d


def standins():
    """A stand-in picture for every frame whose picture in the recording is one flat colour. The frame's own points give a
    depth for each of its pixels (their depths on the quarter-resolution grid, interpolated), so each pixel has a place in
    the world; that place is looked up in the pictures of the map's keyframes, as they are at the last map update before
    the frame. A keyframe is used for a pixel if the place falls inside its picture and is not hidden there (not more than
    OCCLUDED times deeper than the keyframe's own depth at that pixel, from its points in the map). The keyframes are tried
    in the order of how many of the frame's points they see. A pixel that no keyframe shows unhidden is then taken from
    the first keyframe whose picture its place falls in, hidden or not (the test fails mostly where the depths are poor);
    a pixel outside every keyframe's picture stays grey. The result is a picture of real pixels moved to the frame's
    viewpoint, not the picture the phone took. Returns {frame: info}."""
    out, cache = {}, {}
    (OUT / "standin").mkdir(exist_ok=True)
    for old in (OUT / "standin").glob("*.jpg"):
        old.unlink()
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float64)
    def make(f):
        ui = max((i for i, u_ in enumerate(updates) if u_["frame"] <= f), default=None)
        if ui is None or not updates[ui]["block"]:
            return None
        block, mp, views = updates[ui]["block"], maps[ui][1], []
        for k, kf in enumerate(updates[ui]["keyframes"]):
            fi = kf["frame_index"]
            if fi >= N or blank[fi]:
                continue
            if (ui, k) not in cache:
                Rk, tk = np.array(kf["R"]).reshape(3, 3), np.array(kf["t"])
                img = np.asarray(Image.open(OUT / "frames" / f"{fi:04d}.jpg").convert("RGB"), np.float64)
                cache[(ui, k)] = (Rk, tk, kf["K"], depth_grid(mp[k * block:(k + 1) * block].astype(np.float64), Rk, tk, kf["K"]), img, fi)
            if cache[(ui, k)][3] is not None:
                views.append(cache[(ui, k)])
        own = depth_grid(live[f][0].astype(np.float64), R[f], T[f], K[f])
        if own is None or not views:
            return None

        def visible(P, view, test=True):
            Rk, tk, Kk, dk, _, _ = view
            u, v, z = camera_view(P, Rk, tk, Kk)
            with np.errstate(invalid="ignore", divide="ignore"):
                ok = (z > 0.02) & (u >= 0) & (u < S) & (v >= 0) & (v < S)
            if test:
                ok &= z <= OCCLUDED * bilinear(dk, (np.nan_to_num(u) - 0.5) / STEP, (np.nan_to_num(v) - 0.5) / STEP)
            return ok, u, v

        views.sort(key=lambda view: -int(visible(live[f][0].astype(np.float64), view)[0].sum()))
        depth = bilinear(own, xx / STEP, yy / STEP)                        # grid cell k is the pixel with centre STEP k + 0.5
        rays = np.stack([(xx + 0.5 - K[f, 2]) / K[f, 0], (yy + 0.5 - K[f, 3]) / K[f, 1], np.ones_like(xx)], -1) * depth[..., None]
        P = rays @ R[f].T + T[f]
        pic, done, used = np.full((S, S, 3), 128.0), np.zeros((S, S), bool), {}
        for test in (True, False):                   # first the pixels a keyframe shows unhidden; then, for the rest, any keyframe
            for view in views:                       # whose picture the place falls in (the hidden test fails where depths are poor)
                ok, u, v = visible(P, view, test)
                take = ok & ~done
                if take.any():
                    pic[take] = bilinear(view[4], u[take] - 0.5, v[take] - 0.5)
                    done |= take
                    used[view[5]] = used.get(view[5], 0.0) + float(take.mean())
            if test:
                strict = float(done.mean())
        return np.clip(np.round(pic), 0, 255).astype(np.uint8), {
            "file": f"standin/{f:04d}.jpg", "best": views[0][5], "used": [[k_, round(v_, 4)] for k_, v_ in used.items()],
            "cover": round(float(done.mean()), 4), "cover_unhidden": round(strict, 4)}

    for f in frame_ids:
        made = make(f) if blank[f] else None
        if made:
            Image.fromarray(made[0]).save(OUT / "standin" / f"{f:04d}.jpg", quality=92)
            out[f] = made[1]
    # how good is a stand-in? The same is made for frames that have a picture and are not keyframes, after the last map
    # update, and compared with their pictures (mean absolute difference of the pixels found, of 255)
    if updates:
        keys = {k["frame_index"] for k in updates[-1]["keyframes"]}
        test = [f for f in frame_ids if not blank[f] and f > updates[-1]["frame"] and f not in keys][::4]
        diffs = []
        for f in test:
            made = make(f)
            if made:
                real = np.asarray(Image.open(OUT / "frames" / f"{f:04d}.jpg").convert("RGB"), np.float64)
                found = np.abs(made[0].astype(np.float64) - 128).sum(-1) > 0
                diffs.append(float(np.abs(made[0] - real)[found].mean()))
        if diffs:
            out["check"] = {"frames": len(diffs), "first": test[0], "last": test[-1], "mean_abs_diff": round(float(np.mean(diffs)), 2)}
            print(f"stand-in check: made for {len(diffs)} frames that have a picture (frames {test[0]} to {test[-1]}, every 4th): "
                  f"mean absolute difference from the real picture {np.mean(diffs):.1f} of 255 (lowest {min(diffs):.1f}, highest {max(diffs):.1f})")
    return out


stand = standins()
stand_check = stand.pop("check", None)
if blank_ids:
    cov = [stand[f]["cover"] for f in stand]
    print(f"stand-in pictures: {len(stand)} of {len(blank_ids)} frames without a picture"
          + (f"; share of pixels found in a keyframe: median {np.median(cov):.2f}, lowest {min(cov):.2f} (unhidden: median "
             f"{np.median([stand[f]['cover_unhidden'] for f in stand]):.2f})" if cov else ""))

# ---------------------------------------------------------------- the feature maps as colours


def pca():
    """The feature maps of the whole session projected on their first three principal components, one colour channel a
    component. The components are those of all positions of all frames together (the mean over them subtracted), so a
    colour means the same thing in every frame. Each component is scaled from its 1st..99th percentile to 0..255. The sign
    of a component is arbitrary; it is fixed so that its largest loading is positive."""
    feats, shape = None, None
    for c in chunks("/features"):
        rb = c.to_record_batch()
        if c.entity_path != "/features" or "Tensor:data" not in rb.schema.names:
            continue
        col = rb.column("Tensor:data")
        for i, f in enumerate(rb.column("frame").to_pylist()):
            st = col[i].values[0]                                  # one tensor: a struct of shape and buffer (a union by type)
            sh = [int(x) for x in st["shape"].as_py()]
            a = np.asarray(st["buffer"].value.values).reshape(sh)
            if feats is None:
                shape = sh
                feats = np.zeros((N, sh[0] * sh[1], sh[2]), a.dtype)
                seen = np.zeros(N, bool)
            if sh != shape:
                raise SystemExit(f"frame {f}: feature map of shape {sh}, the first is {shape}")
            feats[f] = a.reshape(-1, sh[2])
            seen[f] = True
    if feats is None:
        return None
    if not seen.all():
        raise SystemExit(f"{int((~seen).sum())} frames have no feature map")
    C = shape[2]
    total, cov = np.zeros(C), np.zeros((C, C))
    for s in range(0, N, PCA_BLOCK):
        x = feats[s:s + PCA_BLOCK].reshape(-1, C).astype(np.float32)
        total += x.sum(0, dtype=np.float64)
        cov += (x.T @ x).astype(np.float64)
    n = N * shape[0] * shape[1]
    mean = total / n
    cov = cov / n - np.outer(mean, mean)
    w, v = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1][:3]
    comp = v[:, order]
    comp *= np.sign(comp[np.abs(comp).argmax(0), np.arange(3)])
    proj = np.concatenate([(feats[s:s + PCA_BLOCK].reshape(-1, C).astype(np.float32) - mean.astype(np.float32)) @ comp.astype(np.float32)
                           for s in range(0, N, PCA_BLOCK)])
    p1, p99 = np.percentile(proj, 1, 0), np.percentile(proj, 99, 0)
    img = np.clip((proj - p1) / (p99 - p1), 0, 1)
    (OUT / "pca.bin").write_bytes(np.round(img * 255).astype(np.uint8).tobytes())
    values = np.unique(feats[0])
    return {"file": "pca.bin", "grid": shape[:2], "channels": C, "dtype": str(feats.dtype),
            "explained": [round(float(x), 4) for x in w[order] / w.sum()],
            "distinct_values_frame0": int(len(values)), "value_range": [float(feats.min()), float(feats.max())]}


features = pca()
if features:
    print(f"features: {features['grid'][0]} x {features['grid'][1]} x {features['channels']} {features['dtype']}, "
          f"{features['distinct_values_frame0']} distinct values in frame 0, range {features['value_range']}; the three "
          f"components explain {[round(100 * x, 1) for x in features['explained']]} % of the variance")
else:
    print("features: none in the recording")

# ---------------------------------------------------------------- meta.json
ups = -R[:, :, 1]                                                  # each camera's up (its -y axis) in the world
up_mean = ups.mean(0) / np.linalg.norm(ups.mean(0))
last_map = maps[-1][1] if maps else np.concatenate([p for p, _ in live.values()])
frames = []
for f in frame_ids:
    frames.append({"R": r3(R[f]), "t": r3(T[f]), "K": r3(K[f]), "time": round(time_s[f], 4),
                   "glimpses": [[round(float(x), 2), round(float(y), 2)] for x, y in glimpses.get(f, (np.zeros((0, 2)), None))[0]],
                   "hits": hits[f], "points": len(live[f][0]), "blank": blank[f], "standin": stand.get(f), "camera_frame": cam_frame.get(f), "fps": fps.get(f),
                   "tokens_ms": timing["tokens_ms"].get(f), "aggregator_ms": timing["aggregator_ms"].get(f),
                   "live_ms": timing["live_ms"].get(f)})
meta = {"name": name, "label": args.label or (session or {}).get("label") or name, "source": Path(RRD).name,
        "application": recs[0].application_id, "rerun_sdk": rr.__version__, "frames": N, "size": S,
        "duration_s": round(time_s[-1], 3), "live_chunk": LIVE_CHUNK, "box_min": r3(lo), "box_max": r3(hi),
        "point_radius": radius[0] if radius else None, "mark_half": mark_half[0] if mark_half else 32.0,
        "up_mean": r3(up_mean), "centre": r3(np.median(last_map, 0)),
        "extent": r3(np.percentile(last_map, 98, 0) - np.percentile(last_map, 2, 0)),
        "stamp": int(time.time()), "hit_px": HIT_PX, "point_step": STEP, "point_format": 3, "depth_scale": DEPTH_SCALE, "standin_check": stand_check, "features": features, "features_info": features_info, "session": session,
        "map_updates": updates, "frame": frames}
(OUT / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))

index_path = HERE / "sessions" / "index.json"
index = json.loads(index_path.read_text()) if index_path.exists() else []
index = [e for e in index if e["name"] != name] + [{"name": name, "label": meta["label"], "frames": N, "duration_s": meta["duration_s"]}]
index_path.write_text(json.dumps(index, indent=1))
size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
print(f"wrote {OUT} ({size / 1e6:.0f} MB) in {time.time() - t_start:.0f} s; angle between the mean camera up and the first "
      f"camera's up: {np.degrees(np.arccos(np.clip(up_mean @ np.array([0, -1.0, 0]), -1, 1))):.1f} degrees")
