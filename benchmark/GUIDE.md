# A first look at the benchmark system

This system scores active-vision models — models that see a scene through a sequence of looks — on seven tasks, and shows them beside published baselines in a table and a frame-by-frame viewer. It is not a server: each command runs and stops. Heavy work goes to the cluster (and, for SSv2, a second cluster) as batch jobs; only result files come back.

For operators, the full reference is `README.md`; for people submitting a model, `SUBMISSION.md`; a new deployment first sets `BENCH_ROOT` and the settings in `PATHS.md` (no machine's paths are in the code; `__SET_ME__` marks where one goes).

## The flow

1. **`bench add <cluster>:<folder>`** checks a submitted folder (on the cluster, where it stays) without running its code and records the model. `--fields <json>` adds fields `meta.json` lacks.
2. **`bench run <model_id>`** shows what would be sent and its cost; with `--go` it submits the jobs. By default it sends every task except SSv2, on the centre square only. `--tasks`, `--only still|video`, `--their`/`--no-our` and `--jobs` choose otherwise; `--rows` runs chosen rows and adds them to existing results.
3. **`bench open`** collects finished jobs, builds the pages and serves them at `http://127.0.0.1:8765` until Ctrl-C or `bench stop`.
4. **`bench remove <model_id> --go`** takes a model out entirely: it cancels its jobs, then deletes its records, results and files on both clusters and here. Without `--go` it only lists them.

**Before running anything, rule out a duplicate.** Check from the model information (weights hash, run and step, teacher, scene side and aspect) and the task, view, row and head whether the same experiment is already in the system: in its records, results, queued jobs or `baselines.json`, under any name or code path. If it is, do not run it; a deliberate re-measurement replaces the old result. `README.md`, "Duplicate experiments", says what counts and where to look.

There are two ways to submit. Normally the submitter hands over the model (code and checkpoint) and the jobs run it. Alternatively they extract the outputs themselves by the protocol files in `__SET_ME__/protocol/v1` on the cluster (`bench protocol --go` makes them); those arrays fill the tracking tasks only.

## Tasks and the two views

| Task | Data | Score |
|---|---|---|
| Video tracking | DAVIS 2017 val, 690 YouTube-VOS and 301 MOSE training videos | J&F, by label propagation of each object's mask from its first frame on the 32×32 grid |
| Action recognition | Something-Something V2 val | top-1, attentive probe |
| Semantic segmentation | ADE20K val | mIoU |
| Image classification | ImageNet-1k val | top-1 |
| Depth estimation | NYUv2 test | RMSE |

Every task has two tables, switched by the **View** toggle on the table and in the viewer. **Our preferable** shows each method only the centre square of each image (cut at the short side); every model and baseline is scored on that region. **Their preferable** shows the whole image: submitted models, whose scene is square, get it squashed, and every other method is resized the way it prefers. A baseline sits in the view its own method chose.

## Reading the table

- **Overview:** one row per model, the released CanViT-B included, one cell per task: the model's headline score.
- **Heads:** every value comes from a head trained on the model's own output, never a teacher's: its training's look policy, its longest training episode's glimpse count, otherwise CanViT-B's probe recipe. CanViT-B's heads are its authors'.
- **Headline rule:** a headline comes only from a full run under the current protocol (every sample, the current scene and crops, the head trained for its full length). With no qualifying run, the cell reads "no protocol result yet".
- **Task tabs:** each model shows its best row and its trained-policy row; dropdowns on those rows reach every other row. Results outside the current protocol are not shown; a partial run or short head appears once as "not a protocol result (reference)". The conditions column says how a row differs from the protocol; the source column cites the paper or job.
- **Above each table:** metric, cosine and MSE with DINOv3-B against GFLOPs, metric against latency at batch 1 on the Jetson Nano (the default) or the RTX 5090, picked with "Latency" at the top. Untick an item (legend or table) to hide it.
- **Same-condition pairs:** differences between rows on the same samples and looks, with 95% intervals from resampling whole videos.

## Reading the viewer

Choose a task, model, setting and sample at the top; a second model can be compared. The grid is rendered by Rerun: for tracking, segmentation and depth, a row is one source (input and truth, the teacher, each model) and a column one step (input, output, task output, score). The side panel explains each step and, when you click a cell, shows the evidence behind it.

## Words you will meet

- **Look / glimpse:** one fixation, or one window for window models. **K:** looks per video frame. **n:** glimpses before a read.
- **keep / reset:** whether memory carries across video frames.
- **Policies:** where looks go. R-IID is CanViT's random sampler (the window stays inside the scene, so centres crowd the middle). U-IID places each centre uniformly over the scene. A model's trained policy is the one it declares. F-IID starts with the full scene; C2F goes coarse to fine; F2C the reverse; RFS repeats the full scene. EG-C2F (tracking, for a model whose record names a probe on its canvas, `look_guide`) goes coarse to fine and, within a level, looks next where the probe is least certain. Obj and Obj-MOV (DAVIS) look around a YOLO11n + ByteTrack tracker's boxes, the objects in turn or the one that moves most.
- **Teacher:** the backbone whose features a model predicts, named in its record (`teacher`; DINOv3 ViT-B/16 by default, DINOv3 ViT-S/16, PE-Spatial-B16-512, DINOv2 ViT-B/14 with registers, iBOT ViT-B/16 or C-RADIOv3-B; `bench/teachers.py`). Everything run beside a model is its own teacher's, and the tables have one teacher row per teacher. **Teacher head:** a head trained on a teacher's features; it scores only that teacher. **Protocol head:** canvas probe (ADE20K), per-model head (NYUv2), model attentive probe (SSv2).
- **Squash:** resizing an image to a square, changing its aspect.

## Where things live

- **This machine:** `BENCH_ROOT` (`__SET_ME__`) holds `paths.json` (the settings), `models/` (records), `results/<model>/<task>/<row>/result.json`, `jobs/` (submitted jobs), `site/` and `viewer/` (built pages and recordings).
- **The cluster:** `__SET_ME__` (`cluster_root`) holds job code by hash, `heads/` (teacher heads shared by every model of a teacher: DINOv3's in `heads/` itself, another teacher's in `heads/<teacher>/`), `results/`, `logs/` and `protocol/v1/`.
- **The second cluster (optional):** `__SET_ME__` (`cluster2_root`) mirrors the datasets, models and heads, for SSv2.

## When something goes wrong

- **The cluster does not answer, or the second cluster refuses:** your login to it has probably expired. Log in to it again.
- **Viewer error after code changes:** stop `bench open` and start it again.
- **A result looks stale:** a later full run of the same task replaces earlier jobs' results, whatever order they end in.
- **SSv2** is under a research licence: its files are readable only by their owner and must never be published or copied anywhere public.
