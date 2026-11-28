# Several fixations in one glimpse: our model against STT-B on NYUv2 (`multi_fovea`)

This experiment tests what happens when one glimpse is built from several fixations. It measures the mask IoU of 5,507
objects in the NYUv2 test images, with 1, 2 and 4 fixations on each object, for our model (aViT) and for the released STT-B.
It is the comparison with STT-B on overlapping foveas and tilings in the paper (Fig. 7 and the supplement).

In the paper's terms, `separate` is the token set of the Obj-Overlap policy and the tilings (`tile64`, `tile128`) are the
token set of Obj-Tile. Here the fixations are placed on a ground-truth object, not by a tracker.

The experiment builds on `../com_glance` and uses its object list, NYUv2 helpers, mask head and single-fovea methods.

## What it needs

You need Python with torch, numpy, Pillow and scipy, and matplotlib, seaborn and pandas for the graph. `mf_run.py` runs on
the GPU by default. Set these settings (see `../README.md`, Settings):

- `NYUV2_DIR` and `EXPERIMENTS_WORK`. The mask head from `com_glance` must be in
  `$EXPERIMENTS_WORK/com_glance/head_mask_nyu.pt`. `mf_summarise.py` also reads the per-object results of `com_glance` in
  `$EXPERIMENTS_WORK/com_glance/results/` (`main.jsonl`, `ours512_p1.jsonl`).
- `STT_DIR` for STT-B: a checkout of its repository in `code/`, with the released weights `stt-b-qbkbmb5qsb4q2.pth` next to
  it. The released code and weights are used unchanged.
- The settings for our models, which `mf_run.py --ours` takes by name:

  | Name | Model | Settings |
  |---|---|---|
  | `ours512` | the 512 px model (`every3_loop_512.pt`), trained on single fixations only | `AVIT_MODELS` |
  | `src720` | the 720 px model | `AVIT_RUN_720`, `AVIT_STATS_720` |
  | `tile720` | `src720` fine-tuned on glimpses with several fixations | `AVIT_RUN_720_TILE`, `AVIT_STATS_720` |
  | `tilelv720` | the same fine-tune with level sets | `AVIT_RUN_720_TILELV`, `AVIT_STATS_720` |

Our model and the token sets for both models come from the `avit` package in this repository.

## How to run

Run these from this folder, with `W=$EXPERIMENTS_WORK/multi_fovea`:

    python -B mf_run.py --scene 512 --stt --ours ours512 --out $W/results/raw/s512.jsonl --save-preds 768,5250,3767,4671,1628
    python -B mf_flops.py --scene 512 && python -B mf_slot_diag.py --scene 512
    python -B mf_summarise.py --scene 512 --raw $W/results/raw/s512.jsonl
    python -B mf_run.py --scene 720 --stt --ours src720 --out $W/results/raw/s720_a.jsonl --save-preds 768,5250,3767,4671,1628
    python -B mf_run.py --scene 720 --ours tile720,tilelv720 --out $W/results/raw/s720_b.jsonl --save-preds 768,5250,3767,4671,1628
    python -B mf_flops.py --scene 720 && python -B mf_slot_diag.py --scene 720
    python -B mf_summarise.py --scene 720 --raw $W/results/raw/s720_a.jsonl,$W/results/raw/s720_b.jsonl
    python -B mf_checks.py --scene 512                    # -> checks/unit_checks_s512.json (CPU)

`mf_summarise.py` saves `per_object_s<S>.csv` to `$W/results/` and the other tables to `results/` in this folder.
`mf_run.py` saves the masks and boxes of the five figure objects to `$W/preds/`.

| Script | |
|---|---|
| `mf_run.py` | runs the benchmark and writes one JSON line per object, method and number of fixations |
| `mf_stt.py` | runs STT-B on any token set |
| `mf_ours.py` | runs our model through the `avit` package, with sequential glimpses or with one joint glimpse |
| `mf_common.py` | the paths, the objects, the fixations, the token sets and the IoU |
| `mf_flops.py` | fits the cost in GFLOPs against the number of tokens |
| `mf_slot_diag.py` | measures how well the position slots of STT-B match the boxes of each token set |
| `mf_summarise.py` | writes the CSV files and the tables |
| `mf_checks.py` | runs the unit checks of the two code paths, on the CPU |

## Results

| File | |
|---|---|
| `results/tables_s512.md`, `results/tables_s720.md` | all tables |
| `results/summary_s*.csv` | one row per method and number of fixations |
| `results/subsets_s*.csv` | the same by object size, and by whether the centre of mass is inside the mask |
| `results/flops_s*.json`, `results/slot_diagnostics_s*.csv` | the cost fits and the slot diagnostics |
| `results/checks_s*.json`, `results/fixations.csv`, `checks/` | the checks, and the fixations |

The main result at 512 px is the change in mean IoU from the single fovea of the same model. STT-B gets worse on every
joint token set (-0.03 to -0.13), and worse again with more fixations. Our model was not trained on these token sets and
gets slightly better on all of them (+0.007 to +0.015). It gains more from sequential glimpses on one canvas (+0.018 with
2 glimpses, +0.029 with 4). At 720 px, the two models fine-tuned on token sets gain +0.012 to +0.026 from every joint set.

## Protocol

The protocol extends the one in `../com_glance/README.md` to several fixations.

- **Scene.** The centre 480 x 480 square of each NYUv2 labelled test image, resized to 512 px (main) or 720 px (secondary).
- **Objects.** All 5,507 objects in `../com_glance/objects_test.json`, from all 654 test images.
- **Fixations.** Each object has 4 fixations (`results/fixations.csv`). The first is the centre of mass (COM) of the
  ground-truth mask. The other three are pixels drawn at random from the mask, with a fixed seed. A condition with n
  fixations uses the first n, so every method gets the same fixations.
- **Token sets.** A token set is the set of boxes that one glimpse is made of. All of them come from
  `avit.tokensets.make_layout` at zoom 1, and both models get the same boxes.

  | Token set | |
  |---|---|
  | `single` | the pattern of one fixation |
  | `separate` | the full pattern of every fixation (overlapping foveas) |
  | `dropped` | the same, without the boxes that are covered by smaller boxes of another fixation |
  | `tile64`, `tile128` | one tiling of the frame for all fixations |

  `separate` and `dropped` start at 2 fixations. The tilings are also measured with 1 fixation, because a tiling of one
  fixation is a different token set from the pattern.
- **Conditions.**

  | Condition | What runs |
  |---|---|
  | STT-B, single | the released code path with one fovea at the COM, and the best of its 3 masks by predicted IoU |
  | STT-B, independent | each fovea alone. The masks are combined by the highest predicted IoU, or by their union. |
  | STT-B, joint | all tokens of the set in one forward pass |
  | Ours, sequential | n ordinary glimpses on one canvas, the COM first |
  | Ours, joint | one glimpse of the token set from the start canvas (`Model.run(case=...)`) |

- **Our model.** Every model runs at 1 pass per glimpse. The mask head from `com_glance` is prompted at the COM in every
  condition.
- **Score.** Each predicted mask is resized to 480 px and thresholded at 0. The score is its IoU with the ground-truth mask.
- **Statistics.** ± is the standard error over the 5,507 objects. A change is the paired difference, over the same objects,
  from the single fovea of the same model.

## How STT-B is given a token set

STT-B has no native way to take these token sets, so `mf_stt.py` makes two choices. The released model is not changed.

- **Position embeddings.** STT-B has one learned position per slot of its pattern. In `separate` and `dropped`, every box
  takes its own slot. A tiling box has no slot, so it takes a slot of the nearest fixation. We ran two rules: the nearest
  slot with the same side as the box, and the nearest slot of any side.
- **Overlapping boxes.** The mask takes the logits of the smallest box that covers a pixel. The alternative is the mean of
  all covering boxes.

The any-side rule gives STT-B a higher IoU (by 0.02 to 0.03 at 512 px), so the figures use it. In the tables and the CSV
files, a tiling row without a suffix uses the same-side rule. The any-side rows are named "nearest slot of any side"
(`_nearest`), and the rows with the alternative overlap rule "overlaps by the mean" (`_mean`).

## Cost

`mf_flops.py` fits the cost in GFLOPs against the number of tokens. Note the following when you read the cost column.

- The STT-B rows drop the tokens outside the scene (14.1 GFLOPs for a single fovea at 512 px). The released code runs all
  172 tokens and costs 31.15 GFLOPs per fovea.
- `../com_glance` gives 20.3 GFLOPs for STT-B. That count is too low, because the FLOP counter does not see inside
  `torch.nn.MultiheadAttention`.
- The cost of STT-B includes its mask decoder. The cost of our model does not include the mask head (5.11 GFLOPs at
  32 x 32, 10.11 at 45 x 45).
- Compare sequential and joint glimpses at equal GFLOPs. With our 512 px model, 4 fixations cost about 73 GFLOPs as 4
  sequential glimpses and about 37 as one `tile64` glimpse.

## Figures

The rendered figures are not kept in the repository. Run the two scripts from this folder:

    python -B figures/multi_fovea_iou.py [--scene 720] [--free-y] [--stt-tile-rule side] [--out-dir DIR]
    python -B figures/make_qualitative_data.py [--scene 720] [--objs I,J,... --tag T]

`figures/multi_fovea_iou.py` draws the mean IoU against the number of fixations from `results/summary_s<S>.csv`. Use
`--free-y` to give each panel its own IoU axis, and `--stt-tile-rule side` for the same-side rule.

`figures/make_qualitative_data.py` writes the data for the qualitative figure (`figures/data/qualitative_s<S>.npz`) from the
masks that `mf_run.py --save-preds` saved. The default examples are the five objects of the qualitative figure in
`com_glance`, picked by a rule that looks at no result. To use other objects, first save their masks with
`mf_run.py --only-objs ... --save-preds ...`, then pass `--objs` and `--tag`. The script that draws the figure in the paper
is in `figures/code/multi_fovea_qualitative_pick_ref_chop_c1/`, at the top of the repository.

## Caveats

- **The fixations use the ground truth.** The extra fixations are drawn inside the mask, so n fixations give n hints about
  where the object is. STT-B can use each one as a prompt, but our mask head is only prompted at the COM. This decides the
  result on the 387 objects whose COM is outside the mask, where STT-B gains from more fixations and our model does not.
- **Compare the changes, not the absolute IoU.** The absolute IoU of our model depends on the mask head, which was
  fine-tuned on NYUv2 (see `../com_glance/README.md`).
- **The rules for STT-B are our choices.** A different position rule for the tiling boxes might lose less. We did not try
  a learned or interpolated position.
- **Neither model was trained on these token sets at 512 px.** The fine-tuned models are at 720 px only, and there is no
  fine-tuned STT-B.
- **One dataset, one machine.** We measured NYUv2 with this mask head only, and we did not check whether another GPU or
  library version gives exactly the same numbers.
