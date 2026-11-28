# Teaser viewer: foveated glances to depth in 3D

This viewer runs aViT live on an image or a video. Click on the image to take a glance. After each glance, the predicted
DINOv3 features are decoded into a depth map and shown as a 3D point cloud. Shift-click on an object to also decode its
mask. The Maps view shows the same results as flat pictures, next to CanViT-B on the same glances and DINOv3 on the whole
frame.

We made the viewer for the paper's teaser. Two figures in the paper start from pictures saved with it (see `figures/`).

In this viewer, a glance is one update of the memory. It normally has one fixation and can have up to four.

## What you need

    pip install -r requirements.txt
    bash run.sh

Then open http://127.0.0.1:8803/ in a browser. The models run on the CPU by default and a glance takes a fraction of a
second, so you do not need a GPU. The page loads three.js and the IBM Plex fonts from the internet.

The viewer uses the `avit` package of this repository. The weights are not in git, so put them here before the first run:

| What | Where | From |
|---|---|---|
| Two aViT models, one for 720 px frames and one for 512 px frames | `models/every3_loop_720.pt`, `models/every3_loop_512.pt` | inference files written by `export.py` |
| DINOv3 ViT-B/16 | `assets/dinov3_vitb16/` | `facebook/dinov3-vitb16-pretrain-lvd1689m` (DINOv3 License) |
| Depth Anything V2 Small | `assets/depth_anything_v2_small/` | `depth-anything/Depth-Anything-V2-Small-hf` (Apache 2.0) |
| The depth and mask decoders | `head_depth.pt`, `head_mask.pt` | train them with `train_decoders.py` (see below) |
| CanViT-B weights (optional, any of the three) | `canvit_released_sav.pt`, `canvit_dinov3_sav.pt` or `canvit_released.safetensors` in `assets/canvit/` | the SA-V runs from the paper's comparison (see `baselines/`), or the released CanViT weights |
| DAVIS 2017 example clips (optional) | `assets/davis/JPEGImages/Full-Resolution/<clip>/` and `assets/davis/Annotations/Full-Resolution/<clip>/` | DAVIS 2017 trainval, full resolution (CC BY-NC 4.0) |
| Marigold weights (optional, only for `marigold_depth.py`) | `assets/marigold_depth_v1_1/` | `prs-eth/marigold-depth-v1-1` (OpenRAIL++) |

The server stops with a message if a model, DINOv3 or Depth Anything is missing. Without the decoders the page shows the
features and the loss, but no depth and no mask. Without the CanViT-B weights or the DAVIS clips, those choices are left
out. You can still upload your own images and videos.

Set these before `bash run.sh` to change how the server starts, for example `DEVICE=cuda PORT=8810 bash run.sh`:

| Setting | Default | |
|---|---|---|
| `DEVICE` | `cpu` | device for the models |
| `PORT` | 8803 | port of the page |
| `BIND` | `127.0.0.1` | address to listen on. The page has no password, so only change this on a network you trust. |
| `PY` | `python3` | Python that runs the server |
| `THREADS` | all CPU cores | number of CPU threads |
| `TEASER3D_ASSETS` | `assets/` here | folder with the weights and clips, in the same layout |
| `TEASER3D_PYLIB` | none | extra folder of packages, used to find transformers |

## Training the decoders

The decoders are small convolutional heads on DINOv3 ViT-B/16 patch features. One predicts relative depth and is trained to
match Depth Anything V2 Small. The other predicts the mask of the object at a point. They are trained on DINOv3 features of
whole frames, never on aViT's predictions, so what they decode from aViT shows how close its features are to DINOv3's.

    python extract.py --datasets DATASETS
    python train_decoders.py --task depth --out head_depth.pt
    python train_decoders.py --task mask --out head_mask.pt

`DATASETS` is a folder with YouTube-VOS 2019 and SA-1B images with object masks. The docstring of `extract.py` describes the
layout. `extract.py` reads DINOv3 and Depth Anything from `assets/`, and `train_decoders.py` reads the 720 px aViT model, so
put these in place first.

The decoders are approximate, and Depth Anything is itself a prediction. Use the depth error and the masks to compare
models, not as measurements.

## Using it

| Action | What it does |
|---|---|
| Click on the image | take a glance there |
| Shift-click, or Prompt mode (P) | set the point prompt for the mask |
| Alt-click, or "+ Fovea" mode (F) | add a fixation to the current glance |
| Right-click | remove the nearest glance |
| Z, C | undo, clear |
| Space | play the glances in order |
| Left and right arrows | step through the glances |
| `,` and `.` | previous and next frame of a video |
| M | switch between the 3D view and the Maps view |

- **Images and videos.** Choose a DAVIS example, or use Upload for your own image or video (at most 200 frames are kept).
  A video has a frame bar under the image, and a click takes a glance on the frame shown.
- **Memory across frames.** The memory is kept from glance to glance and from frame to frame. Tick "reset canvas each
  frame" to start it again at every frame.
- **Zoom and Tokens.** The Zoom slider sets the zoom of the next glances, from 0.25 to 4. Above 1 the tokens are finer and
  cover a smaller area. The Tokens menu sets how the fixations of one glance are combined (see `avit/tokensets.py`).
- **3D view.** The decoded depth as a point cloud. "DINOv3, full view" shows the same decoders on DINOv3 features of the
  whole frame, as a reference.
- **Maps view.** One row each for aViT, CanViT-B on the same glances and DINOv3 on the whole frame, with the input, the
  features, the depth and the mask. Each row shows its feature loss, depth error, mask IoU and GFLOPs.
- **The numbers.** The loss is the standardised squared error against DINOv3 features, where 1.0 is the error of predicting
  the mean. The depth error compares the decoded depth with Depth Anything's, after both are normalised for scale and
  shift. The mask IoU is only measured for the DAVIS examples.
- **Saving.** The Save buttons save the picture shown. "Save pictures to a folder" writes every picture of the Maps view to
  `saved/`, with the numbers in `metrics.csv`. "Save state", "Load state" and "Copy link" keep the image, the glances and
  the settings.

## Files

| File | What it is |
|---|---|
| `server.py`, `run.sh` | the server, which runs the models |
| `viewer.html` | the page |
| `decoders.py`, `train_decoders.py`, `extract.py` | the depth and mask decoders, their training and their training data |
| `head_depth.json`, `head_mask.json` | training records of the decoders that we used |
| `eval_decoders.py`, `eval_decoders.json` | depth and mask quality against the number of glances on held-out scenes, with our result |
| `bench_cpu.py` | CPU timings of DINOv3, Depth Anything and one glance |
| `marigold_depth.py` | optional: `python marigold_depth.py IMAGE_ID` adds Marigold depth as another reference. It needs the Marigold weights and diffusers (`MARIGOLD_PYLIB` can name a folder that contains diffusers). |
| `canvit/` | the CanViT code (MIT) and the wrapper that runs it, as written by `baselines/make_canvit_folder.py` |
| `requirements.txt`, `NOTICE.md` | the Python packages, and the licences of the third-party code, weights and data |

The viewer writes its own files to `uploads/`, `saved/`, `states/`, `marigold/` and `last_run.json` in this folder. Git
ignores them.
