# Shared code: the depth head, the figure style and the settings

| File | |
|---|---|
| `depth_head.py` | a small head that predicts metric depth from DINOv3 ViT-B/16 patch features, with `load()` and `predict()`. It needs only torch. |
| `example_depth.py` | an example on one NYUv2 test image |
| `paperstyle.py` | the figure style of the experiments |
| `paths.py` | reads the settings that say where the data, the models and the outside code are (see `../README.md`, Settings) |

## The depth head

The head is a small convolutional network that decodes DINOv3 ViT-B/16 patch features into depth in metres, for indoor
scenes. It was trained for the `com_glance` experiment on the DINOv3 features of NYUv2 training images, and never on the
features that our model predicts. We apply it to the features from our model to see how much metric depth they carry, using
the same decoder as for DINOv3.

The weights (`depth_head.pt`, 1.42 M parameters) are not in the repository. They are a copy of
`com_glance/head_depth_nyu.pt`, which `../com_glance/train_heads.py --task depth` trains. Put the file next to
`depth_head.py` or in `$EXPERIMENTS_WORK/shared/`.

```python
import sys
sys.path.insert(0, "experiments/shared")                # this folder
import depth_head

head = depth_head.load()                                # or load(device="cuda")
d = depth_head.predict(head, feats)                     # feats (B, G, G, 768) raw -> (B, 4G, 4G) metres
d480 = depth_head.predict(head, feats, out_px=480)      # resized to 480 x 480, the NYUv2 square
```

- **Input.** Raw DINOv3 ViT-B/16 patch features, (B, G, G, 768) or (G, G, 768). Raw means the patch tokens after the final
  norm of DINOv3, not standardised. This is what `avit.teacher.Teacher` returns, and what `Model.run(...)["features"]`
  returns by default. The head standardises the features itself.
- **Grids.** We checked G = 45 (a 720 px scene) and G = 32 (a 512 px scene). The head is fully convolutional, so other
  sizes run, but we did not check them.
- **Output.** `predict()` returns depth in metres at 4G x 4G. With `out_px` it resizes the result to out_px x out_px.
- **Field of view.** The head was trained on the full-height 480 x 480 squares of the NYUv2 images, which span about 50
  degrees. The depth is metric only for a scene with about that field of view. A smaller crop or another camera gives a
  scale bias.

To try the head on one NYUv2 test image, set `NYUV2_DIR`, `DINOV3_DIR` and `AVIT_MODELS` and run:

    python experiments/shared/example_depth.py

## Training

The head was trained on 715 images of the official NYUv2 train split. The last 80 images of the split are held out for
checking. Each image gives three 480 x 480 squares, and the DINOv3 features of each square are computed at 720 px and at
512 px (`../com_glance/extract_feats.py`). The target is the filled NYUv2 depth inside the Eigen crop. The loss is L1 on
log depth, plus a term on its spatial differences.

In half of the samples, the features are blended towards the mean features of our model. This makes regions that a canvas
has not seen decode to something smooth. The features are otherwise from DINOv3. Training is 4,000 steps at batch size 16
(`../com_glance/train_heads.py --task depth`).

## Scores

The scores are AbsRel, RMSE and delta1 over the pixels of the 480 x 480 centre square inside the rows of the Eigen crop. The
depth is in metres, with no median scaling and no depth cap. This is not the usual whole-image Eigen-crop protocol, so do
not compare these numbers directly with published NYUv2 results.

| Features | Grid | Held-out train (80 centre squares) | Test (654 centre squares) |
|---|---|---|---|
| DINOv3, 720 px | 45 x 45 | AbsRel 0.108, RMSE 0.533 m, delta1 0.876 | AbsRel 0.102, RMSE 0.388 m, delta1 0.903 |
| DINOv3, 512 px | 32 x 32 | AbsRel 0.107, RMSE 0.531 m, delta1 0.881 | AbsRel 0.101, RMSE 0.384 m, delta1 0.906 |

## Caveats

- The head is light and was trained on 715 images. Use it as a common decoder for comparing features, not as a strong
  depth estimator.
- It was trained on DINOv3 features. On the features that our model predicts, the error also includes how far those
  features are from DINOv3. In regions that the canvas has not seen, the depth tends towards a smooth, average layout.
- The depth is metric only for indoor scenes like NYUv2, seen with a square field of view of about 50 degrees.
