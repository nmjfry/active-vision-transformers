"""Compare layout.js (the viewer's token boxes) with the avit package's layouts, for every frame of a session.

For each frame's glimpse centres and each layout (tile64, tile128, separate), the boxes of avit/tokensets.py (base_boxes at
zoom 1) and those of layout.js (run with node) must be the same set.

Run: python check_layout.py [sessions/test_run]      (needs node, and the repository's avit package, found by walking up from
this folder)
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path += [str(p) for p in HERE.parents if (p / "avit" / "__init__.py").exists()][:1]      # in the repository: its own avit
from avit import tokensets as tiling  # noqa: E402

session = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "sessions" / "test_run"
meta = json.loads((session / "meta.json").read_text())
S = meta["size"]
fixes = [f["glimpses"] for f in meta["frame"]]
KINDS = ["tile64", "tile128", "separate"]
node = subprocess.run(["node", "--input-type=module", "-e", f"""
import {{ layout }} from "{(HERE / 'layout.js').as_uri()}";
import fs from "fs";
const fixes = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify(fixes.map((f) => Object.fromEntries({json.dumps(KINDS)}.map((k) => [k, layout(k, f, {S})])))));
"""], input=json.dumps(fixes), capture_output=True, text=True)
if node.returncode:
    raise SystemExit("node failed:\n" + node.stderr)
ours = json.loads(node.stdout)
bad, counts = 0, {k: [] for k in KINDS}
for i, fix in enumerate(fixes):
    if not fix:
        continue
    fr = np.floor(np.array(fix, dtype=np.float64)).astype(np.int64)
    for k in KINDS:
        b = tiling.base_boxes(k, fr, S)
        ref = sorted(zip(b.x0.tolist(), b.y0.tolist(), b.s.tolist()))
        got = sorted(tuple(int(v) for v in box) for box in ours[i][k])
        counts[k].append(len(ref))
        if ref != got:
            bad += 1
            if bad <= 5:
                print(f"frame {i}, {k}: {len(ref)} boxes in the package, {len(got)} here; fixations {fix}")
for k in KINDS:
    c = np.array(counts[k])
    print(f"{k}: {len(c)} frames, boxes a frame {c.min()} to {c.max()}, mean {c.mean():.1f}")
print("all layouts equal to the package's" if not bad else f"{bad} layouts differ")
sys.exit(1 if bad else 0)
