"""Usage example of the shared depth head (CPU, 4 threads, about 10 s): one NYUv2 test image, its centre square at 720 px and 512 px,
DINOv3's own features and the canvas models' features after one glimpse at the centre, each decoded to metric depth and
scored against NYUv2's depth over the Eigen crop's rows (45 to 470) of the square.

    python experiments/shared/example_depth.py [image index, default the first test image]
Needs NYUV2_DIR, DINOV3_DIR and AVIT_MODELS, and the head's weights (depth_head.load()); the avit package is this
repository's unless AVIT_CODE names another (experiments/shared/paths.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths                                        # noqa: E402
paths.avit()
import depth_head                                   # noqa: E402
import avit                        # noqa: E402
from avit.fovea import FRAMES             # noqa: E402
from avit.teacher import Teacher          # noqa: E402

torch.set_num_threads(4)
R = paths.get("NYUV2_DIR")
k = int(sys.argv[1]) if len(sys.argv) > 1 else json.load(open(R / "splits.json"))["test"][0]
rgb = np.asarray(Image.open(R / f"rgb/{k:04d}.png").convert("RGB"))[:, 80:560]            # the centre 480 px square
gt = np.load(R / f"depth/{k:04d}.npy").astype(np.float32)[:, 80:560]
rows = slice(45, 471)                                                                    # the Eigen crop's rows


def scene(side):
    im = Image.fromarray(rgb).resize((side, side), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).contiguous()


def score(name, d):
    p, t = d[0].numpy()[rows], gt[rows]
    print(f"{name:42s} AbsRel {np.mean(np.abs(p - t) / t):.3f}  RMSE {np.sqrt(np.mean((p - t) ** 2)):.3f} m  "
          f"delta1 {np.mean(np.maximum(p / t, t / p) < 1.25):.3f}")


head = depth_head.load()
dino = paths.get("DINOV3_DIR")
for side, frame in ((720, "720"), (512, "crop512")):
    f = Teacher(dino, "cpu", frame=FRAMES[frame])(scene(side)[None]).view(1, side // 16, side // 16, 768)
    score(f"DINOv3, {side} px scene", depth_head.predict(head, f, out_px=480))
m512 = avit.load(str(paths.get("AVIT_MODELS") / "every3_loop_512.pt"), device="cpu")
m512.passes = 1                     # 1 pass a glimpse, as in the benchmark; the file defaults to 3
f = m512.run(scene(512), [(256, 256)])["features"][:, 0]                                 # (1, 32, 32, 768), raw space
score("every3_loop_512 (1 pass), 1 glimpse at the centre", depth_head.predict(head, f, out_px=480))
