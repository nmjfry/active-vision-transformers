"""Write a session's feature maps as one file: work/<name>_features.f16, float16, frames x (32 * 32) x 1024, as recorded
(standardised per position and channel, as the phone sent them). For fitting and running the decoders (decode_fit.py).

Run: python -I dump_features.py download/test_run.rrd [--name test_run]      (-I: the recording is downloaded data)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import rerun as rr

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("rrd")
ap.add_argument("--name", default=None)
args = ap.parse_args()
name = args.name or Path(args.rrd).stem
meta = json.loads((HERE / "sessions" / name / "meta.json").read_text())
N, (gh, gw), C = meta["frames"], meta["features"]["grid"], meta["features"]["channels"]
out = HERE / "work" / f"{name}_features.f16"
out.parent.mkdir(exist_ok=True)
feats = np.lib.format.open_memmap(out.with_suffix(".npy"), mode="w+", dtype=np.float16, shape=(N, gh * gw, C))
seen = np.zeros(N, bool)
for c in rr.chunk.RrdReader(str(Path(args.rrd).resolve())).stream().filter(content=["/features"]):
    rb = c.to_record_batch()
    if c.entity_path != "/features" or "Tensor:data" not in rb.schema.names:
        continue
    col = rb.column("Tensor:data")
    for i, f in enumerate(rb.column("frame").to_pylist()):
        st = col[i].values[0]
        a = np.asarray(st["buffer"].value.values).reshape([int(x) for x in st["shape"].as_py()])
        feats[f] = a.reshape(-1, C)
        seen[f] = True
feats.flush()
if not seen.all():
    raise SystemExit(f"{int((~seen).sum())} frames have no feature map")
print(f"wrote {out.with_suffix('.npy')}: {feats.shape} {feats.dtype}")
