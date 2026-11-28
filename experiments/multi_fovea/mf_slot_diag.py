"""How well STT-B's 172 pattern slots can stand for the boxes of each token set (CPU, no model pass).

For every object and token set, under each slot rule of mf_stt.STTMulti.slots_for (own for single, separate and dropped;
side and nearest for the tilings), averaged over the objects:
  tokens       the boxes of the set
  slot_dist    the mean distance in px between a box's centre and the centre of the slot whose embedding it takes (measured
               from the fixation the slot is relative to)
  side_diff    the share of boxes whose side differs from that slot's
  shared       the share of boxes that have the same fixation and slot as another box of the set
  shared_emb   the share of boxes whose position embedding (slot index) another box of the set has too

    python mf_slot_diag.py --scene 512   ->  results/slot_diagnostics_s512.csv
"""
import argparse
import csv

import numpy as np

import mf_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--scene", type=int, default=512)
a = ap.parse_args()
S = a.scene
C.setup(S)
from mf_stt import STTMulti  # noqa: E402

stt = STTMulti("cpu")
objs, _ = C.objects()
fx480 = C.fixations()
acc = {}
for i in range(len(objs)):
    for (case, n), L in C.layouts_for(C.to_scene(fx480[i], S), S).items():
        for rule in (("side", "nearest") if case.startswith("tile") else ("own",)):
            _, d = stt.slots_for(L, rule)
            acc.setdefault((case, n, rule), []).append([len(L), d["slot_dist"], d["side_diff"], d["shared"], d["shared_emb"]])
with open(C.ROOT / f"results/slot_diagnostics_s{S}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scene", "token_set", "n", "rule", "objects", "tokens", "slot_dist_px", "side_diff", "shared_same_fixation", "shared_embedding"])
    for (case, n, rule), v in acc.items():
        m = np.mean(v, 0)
        w.writerow([S, case, n, rule, len(v)] + [f"{x:.4f}" for x in m])
        print(f"{case:9s} n={n} {rule:8s} tokens {m[0]:6.1f}  slot_dist {m[1]:6.1f} px  side_diff {m[2]:.3f}  shared {m[3]:.3f}  shared_emb {m[4]:.3f}")
