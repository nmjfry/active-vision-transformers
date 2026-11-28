"""Ours against CanViT-B on ImageNet-1k validation, every glimpse policy run for both, in the paper's style (paper_fig.py).

Our model trained with the CLS loss for 20,000 iterations and the released CanViT-B, each on glimpses around YOLO11-nano boxes
(Obj), coarse to fine (C2F) and uniform random (U-IID); and the two CanViT-B variants trained by our recipe on SA-V for 20,000
iterations (from the released weights, and with a DINOv3 backbone) and the two CanViT-B runs from a random start (by its own
recipe and by ours; below 2%, so in (a) only), each on its best policy only. A model's best policy is
the one with its highest top-1 after 21 glimpses; the legend marks it. Top-1 of each model's own CLS after 1 to 21 glimpses,
read through DINOv3 ViT-B/16's ImageNet-1k linear probe; 50,000 images. (a) the whole range, (b) the top of it enlarged, with
each line's top-1 after 21 glimpses at its end. Reads imagenet_cls20k.csv and writes imagenet_best_vs_best.pdf and .png,
beside this file or into the folder given. The legend gives each model's training iterations in brackets (paper_fig.TRAINING).
    python plot_best_vs_best.py [OUTPUT_FOLDER]"""
import sys
from pathlib import Path

import paper_fig as pf
from paper_fig import ps

import matplotlib.pyplot as plt  # noqa: E402  (after the style is applied)

curve = pf.curves()
DINO = 84.948                                # DINOv3 on the whole image: teacher_same_samples of the CanViT-B rows
POLNAME = {pf.OBJ: "Obj", "C2F": "C2F", "U-IID": "U-IID"}
# (legend block, tint family, [(csv key, policy, colour, marker, hollow, dashed, drawing order, name before the policy)])
# Marker: the policy (triangle Obj, diamond C2F, circle U-IID), hollow for the policy the model was trained with.
BLOCKS = [
    (f"Ours, CLS loss ({pf.iterations('ours_cls')})", "aViT", [
        ("ours_cls", pf.OBJ, pf.AVIT_OBJ, "^", False, False, 6, ""),
        ("ours_cls", "C2F", ps.colour(pf.AVIT), "D", False, False, 5.5, ""),
        ("ours_cls", "U-IID", pf.AVIT_UIID, "o", True, False, 5, "")]),
    (f"CanViT-B, released ({pf.iterations('cvt_released')})", "CanViT-B", [
        ("cvt_released", "C2F", ps.colour(pf.CANVIT), "D", False, True, 4, ""),
        ("cvt_released", "U-IID", pf.CANVIT_IID, "o", False, True, 3.5, ""),
        ("cvt_released", pf.OBJ, pf.CANVIT_OBJ, "^", False, True, 3, "")]),
    (f"CanViT-B, trained on SA-V ({pf.iterations('cvt_rel_ours')})", "CanViT-B", [
        ("cvt_rel_ours", None, ps.colour(pf.CANVIT_REL_SAV), None, False, True, 4.5, f"released weights ({pf.iterations('cvt_released')}) + {pf.iterations('cvt_rel_ours')} our recipe, "),
        ("cvt_dv3_ours", None, ps.colour(pf.CANVIT_DV3_SAV), None, False, True, 3.2, "DINOv3 backbone, our recipe, "),
        ("cvt_rand_theirs", None, pf.CANVIT_RANDOM_OWN, "v", False, True, 2.6, "random start, its own recipe, "),
        ("cvt_rand_ours", None, pf.CANVIT_RANDOM_OURS, "X", False, True, 2.4, "random start, our recipe, ")]),
]
MARKER = {pf.OBJ: "^", "C2F": "D", "U-IID": "o"}
TRAINED = {"ours_cls": "U-IID"}              # the policy a model was trained with, where it is one of those drawn
best_of = lambda key: max((p for p in POLNAME if curve(key, p)), key=lambda p: dict(curve(key, p))[21])   # noqa: E731

W = ps.TEXT
YLIMS = ((-2, 88), (75.5, 82.3))             # (a) from zero: the runs from a random start are near it
LEFT, GAP, RIGHT, AX_H, TOP, UNDER = 0.33, 0.52, 0.035, 2.0, 0.2, 0.31
AX_W = (W - LEFT - GAP - RIGHT) / 2          # the two panels, their labels included, fill the text width
legend_h = pf.legend_height(4)
bottom = UNDER + legend_h
H = bottom + AX_H + TOP
fig = plt.figure(figsize=(W, H))
fig._ps_label = "imagenet_best_vs_best"      # ps.save then keeps the exact width (\textwidth) instead of cropping to the content
axes = [fig.add_axes([(LEFT + i * (AX_W + GAP)) / W, bottom / H, AX_W / W, AX_H / H]) for i in range(2)]
groups, ends = [], []
for block, family, members in BLOCKS:
    entries = []
    for key, pol, colour, marker, hollow, dashed, order, prefix in members:
        best = best_of(key)
        pol = pol or best                                    # a variant drawn on its best policy only
        pts = curve(key, pol)
        assert len(pts) == 21, (key, pol, len(pts))
        for ax in axes:
            line = pf.plot(ax, pts, colour, marker or MARKER[pol], hollow, dashed, order)
        note = " (best)" if pol == best else " (trained)" if TRAINED.get(key) == pol else ""
        entries.append((line, f"{prefix}{POLNAME[pol]}{note}"))
        if pts[-1][1] > YLIMS[1][0]:                         # a line that ends inside (b): its value there
            ends.append((pts[-1][1], colour))
        print(f"{block.splitlines()[0]:44s} {prefix}{POLNAME[pol]:6s}{note:10s}", " ".join(f"{dict(pts)[n]:5.1f}" for n in pf.COUNTS))
    groups.append((block, family, entries))
for ax, ylim, letter, text in zip(axes, YLIMS, "ab", ("Ours and CanViT-B by glimpse policy", "The same, enlarged")):
    pf.frame(ax, ylim)
    pf.title(ax, letter, text)
    ax.set_ylabel("ImageNet-1k top-1 (%)")
    ps.value_axis(ax, "ImageNet-1k top-1 (%)", better="higher")
ps.reference(axes[0], DINO)
axes[1].set_xlim(0.9, 30)                                    # room for the values at the lines' ends
for y, (v, colour) in zip(pf.spread([v for v, _ in ends], 0.052 * (YLIMS[1][1] - YLIMS[1][0])), ends):
    axes[1].text(23, y, f"{v:.1f}", color=ps.name_colour(hex=colour), fontsize=ps.TYPE["annotation"], va="center", ha="left")
# Two columns centred under the panels: aViT and the released CanViT-B with DINOv3-B's line under them, and the variants.
pf.legend_blocks(fig, groups, top=legend_h, left=0, right=W, gaps=(0.16, 0.36), below=(pf.reference_handle(), "DINOv3-B, one pass", 2))
out = Path(sys.argv[1]) if len(sys.argv) > 1 else pf.HERE
ps.save(fig, out, "imagenet_best_vs_best")
print(f"wrote {out}/imagenet_best_vs_best.pdf and .png")
