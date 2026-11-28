# Viewers

Two web viewers that we made for the paper's teaser. Each one is self-contained in its own folder.

| Folder | What it shows | What you need |
|---|---|---|
| [`teaser3d/`](teaser3d/README.md) | aViT running live on an image or video. Click to place glances and see the predicted DINOv3 features decoded into depth and a mask, in 3D or next to CanViT-B and DINOv3 on the whole frame. | two exported aViT models, the two decoders, DINOv3 ViT-B/16 and Depth Anything V2 Small (the CanViT-B weights are optional) |
| [`teaser_live/`](teaser_live/README.md) | A replay of a recorded live session: aViT on a phone, with the 3D map, camera path and keyframes from the tracker. | a session that `extract.py` makes from a Rerun recording |

Only the code is in git. Model files, weights, example clips and recordings are not included. The README in each folder says
what to download, where to put it and how to start the viewer.

`teaser3d` calls one update of the memory a glance, which can contain several fixations. `teaser_live` calls it a glimpse, as
the paper does.
