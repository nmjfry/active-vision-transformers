# Live-session viewer: aViT on a phone with a 3D tracker

This viewer replays a recorded live session. In the session, aViT runs on a phone and sends its features to a PC, where a
tracker builds a 3D map. The viewer shows the phone's frame with the glimpses that aViT took, the feature map, and the
tracker's result in 3D: the map, the points of the frame, the camera, its path and the keyframes. We made it for the
paper's teaser, from a session with aViT on an iPhone 13 and VGGT-Ω with a KV-cache tracker on the PC.

**No session is included in the repository.** You need a Rerun recording (`.rrd`) of a session. The page has nothing to
show until `extract.py` has made a session from it.

## What you need

    pip install -r requirements.txt
    python -I extract.py download/NAME.rrd
    bash run.sh

Then open http://127.0.0.1:8804/ in a browser.

`extract.py` reads the recording once and writes static files to `sessions/NAME/`. The page only reads these files, so you
do not need a GPU. Use `-I` because the recording is downloaded data. three.js is included in `vendor/three/`, so the page
works without an internet connection.

The recording must be made with Rerun 0.43.2 and contain the entities listed at the top of `extract.py`: the camera poses
and images, the glimpse centres, the points of each frame, the map with its keyframes, the features and the timings. The
frames must be square and numbered from 0 without gaps. `extract.py` stops with a message if something is missing.

If you have several sessions, choose one in the Session menu or add `?session=NAME` to the address.

Set these before `bash run.sh` to change how the server starts, for example `PORT=8810 bash run.sh`:

| Setting | Default | |
|---|---|---|
| `PORT` | 8804 | port of the page |
| `BIND` | `127.0.0.1` | address to listen on. The page has no password, so only change this on a network you trust. |
| `PY` | `python3` | Python that runs the server |

## Decoded depth and masks (optional)

The viewer can also show depth and masks decoded from the recorded features. It uses the two decoders of `../teaser3d` for
this. The recorded features are in the feature space of the VGGT-Ω encoder (1024 channels), and the decoders read DINOv3
ViT-B/16 features (768 channels). `decode_fit.py` therefore first fits a linear map between the two on the frames of the
session.

1. Copy `head_depth.pt` and `head_mask.pt` from `../teaser3d` to `decoders/`.
2. Run these with a Python that has torch. `FOLDER` is the folder with the DINOv3 ViT-B/16 weights.

       python -I dump_features.py download/NAME.rrd
       CUDA_VISIBLE_DEVICES= python decode_fit.py --dinov3 FOLDER --name NAME
       CUDA_VISIBLE_DEVICES= python decode_session.py --name NAME

3. To decode a mask at a point that you click, also start the server with a Python that has torch (`PY=... bash run.sh`).

`decode_fit.py` uses the `avit` package of this repository. The scripts keep their intermediate files in `work/`.

The decoded depth and masks show what the features contain. They are illustrations, not measurements, because the linear
map is fitted on a single session and the decoders are approximate.

## Using it

| Action | What it does |
|---|---|
| Space | play or pause |
| Left and right arrows | step one frame (10 frames with Shift) |
| Home, End | first and last frame |
| Drag, wheel, right-drag in the 3D view | orbit, zoom, pan |
| C | switch between the free view and the view through the camera |
| O | reset the free view |
| S | turn on "Select points": drag to select points, Delete removes them from the view, Ctrl+Z puts them back, Esc leaves |
| Click on one of the four pictures | place a point and decode a mask there (needs the decoders) |

- **Timeline** (bottom). The ticks are map updates. A grey bar marks frames that have no picture.
- **Phone panel** (left). Four pictures: the frame with its token boxes and glimpse marks, the feature map, a depth
  picture and the masks. "Token boxes" and "Layout" set how the boxes are drawn.
- **3D panel** (right). The map, the points of the frame, the camera with its picture, the path, the keyframes and a line
  for each glimpse. "Smooth path" smooths the camera path. "Edge cut" and "Far cut" hide points at depth edges and far
  points.
- **Runtime chart.** The time per frame over the session, which you can save as SVG, PNG or CSV.
- **Saving.** "Save 3D", "Save frame" and "Save features" save pictures. "Record" saves a WebM video of the 3D view while
  the session plays. "Copy link" puts the frame, the view and the settings in the address.
- **Defaults.** The settings are kept in the browser. "Save as default" writes them to `defaults.json` on the server, so
  that every browser starts with them. Add `?builtin` to the address to ignore the saved defaults. The `defaults.json` in
  git contains the settings that we saved for our own session.

A few things to know about what the viewer shows:

- The recording only contains the glimpse centres, not the tokens. The token boxes are laid out by `layout.js` with the
  rules of `avit/tokensets.py`. The recording does not say which layout the phone used.
- If a frame has no picture in the recording, `extract.py` makes a stand-in from the keyframe pictures, and the page says
  so under the frame.
- The recording has no confidence values, so the point filters use the geometry of the points.
- The scale is the scale of the tracker, not metres.

## Files

| File | What it is |
|---|---|
| `viewer.html`, `layout.js` | the page and its token layouts |
| `server.py`, `run.sh` | the web server |
| `extract.py` | makes a session in `sessions/NAME/` from a recording |
| `dump_features.py`, `decode_fit.py`, `decode_session.py`, `decoders/` | decode the features into depth and masks |
| `defaults.json` | the saved default settings |
| `vendor/three/` | three.js 0.160.0 and the add-ons that the page uses (MIT). `OrbitControls.zoomfix.js` is the three.js file with one line changed, which fixes the wheel zoom when the browser is zoomed out. |
| `check_layout.py` | checks `layout.js` against `avit/tokensets.py` for a session (needs node) |
| `drive_test.py` | a test of the page in headless Firefox |
| `requirements.txt` | the Python packages |

Recordings (`download/`), sessions (`sessions/`), intermediate files (`work/`) and the decoder weights are not in git.
