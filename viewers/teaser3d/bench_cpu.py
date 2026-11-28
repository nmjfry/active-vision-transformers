"""Time on the CPU: DINOv3 ViT-B/16 on a 720 px scene, Depth Anything V2 Small at 518 px, and glances of every3_loop_720.
The weights are read from the viewer's assets folder (assets/ here, or the folder TEASER3D_ASSETS names), as server.py reads
them; TEASER3D_PYLIB may name a folder of packages for transformers."""
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path += [str(p) for p in HERE.parents if (p / "avit" / "__init__.py").exists()][:1]      # in the repository: its own avit
if os.environ.get("TEASER3D_PYLIB"):
    sys.path.insert(1, os.environ["TEASER3D_PYLIB"])
import avit                                            # noqa: E402
from avit.fovea import FRAMES                          # noqa: E402
from avit.teacher import Teacher                       # noqa: E402

ASSETS = Path(os.environ.get("TEASER3D_ASSETS") or HERE / "assets").expanduser()

torch.set_num_threads(16)
scene = torch.randint(0, 256, (1, 3, 720, 720), dtype=torch.uint8)
T = Teacher(ASSETS / "dinov3_vitb16", "cpu", frame=FRAMES["720"])
for dt in (torch.float32, torch.bfloat16):
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dt == torch.bfloat16):
        T(scene)
        t = time.time(); f = T(scene); print(f"DINOv3 720 px {dt}: {time.time() - t:.2f} s", tuple(f.shape))

from transformers import AutoModelForDepthEstimation             # noqa: E402
net = AutoModelForDepthEstimation.from_pretrained(str(ASSETS / "depth_anything_v2_small")).eval()
x = torch.rand(1, 3, 518, 518)
with torch.no_grad():
    net(pixel_values=x)
    t = time.time(); d = net(pixel_values=x).predicted_depth; print(f"DA-V2 small 518: {time.time() - t:.2f} s", tuple(d.shape))

m = avit.load(str(HERE / "models/every3_loop_720.pt"), device="cpu")
fx = torch.tensor([[[360, 360], [100, 100], [600, 200], [300, 650]]])
m.run(scene, fx[:, :1])
t = time.time(); o = m.run(scene, fx); print(f"4 glances, passes {m.passes}: {time.time() - t:.2f} s", tuple(o["features"].shape))
