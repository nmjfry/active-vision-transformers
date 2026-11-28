"""Aggregate the benchmark's per-object results ($EXPERIMENTS_WORK/com_glance/results/*.jsonl, not kept in the repository)
into tables: results/summary.json, results/table.md and results/table.tex. GFLOPs from results/flops.json.

Per method: mean IoU over all objects (with the standard error of the mean), by size (0.5 to 2%, 2 to 8%, 8 to 40% of the
square), on the objects whose COM lies outside the mask and on the others; depth inside the mask (metric, no scaling:
AbsRel, RMSE in m, delta1; and with per-object median scaling), means over objects, overall, by size and by COM subset.
Paired differences for the main comparisons (the same objects): mean difference in IoU and AbsRel, its standard error, and
the share of objects where the first method is better.

    python summarise.py [--files A.jsonl,B.jsonl]       (default: every .jsonl of $EXPERIMENTS_WORK/com_glance/results/)
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np

import nyu
import paths  # experiments/shared/paths.py, put on sys.path by nyu

LABELS = {
    "ours512": "Ours, 512 px (every3_loop_512, 1 pass a glimpse), 1 glimpse at the COM",
    "ours512_p3": "Ours, 512 px, 3 passes a glimpse (the file's default; superseded), 1 glimpse at the COM",
    "ours512_teaserhead": "Ours, 512 px (1 pass), 1 glimpse at the COM; teaser's mask head (never trained on NYUv2)",
    "dino512_teaserhead": "DINOv3-B, whole scene, 512 px; teaser's mask head (never trained on NYUv2)",
    "canvit_full": "CanViT-B, 1 full view (512 px scene as one glimpse)",
    "canvit128": "CanViT-B, 1 glimpse of 128 px at the COM",
    "canvit256": "CanViT-B, 1 glimpse of 256 px at the COM",
    "canvit_full+128": "CanViT-B, 2 glimpses: full view, then 128 px at the COM (extra)",
    "dino512": "DINOv3-B, whole scene, 512 px (reference)",
    "ours720": "Ours, 720 px (100k steps, extra), 1 glimpse at the COM",
    "ours720_z0.5": "Ours, 720 px (extra), 1 glimpse at the COM, zoom 2 (scene enlarged 2x)",      # the names' numbers: the
    "ours720_z2": "Ours, 720 px (extra), 1 glimpse at the COM, zoom 0.5 (scene reduced 2x)",       # inverse of the zoom factor
    "dino720": "DINOv3-B, whole scene, 720 px (reference)",
    "stt512": "STT-B, fixation at the COM, 512 px scene",
    "stt720": "STT-B, fixation at the COM, 720 px scene",
    "stt1280": "STT-B, fixation at the COM, 1280 px scene",
    "sam_vit_h": "SAM ViT-H, point at the COM (1024 px)",
    "sam2.1_tiny": "SAM 2.1 Hiera-tiny, point at the COM (1024 px)",
}
ORDER = list(LABELS)
SHORT = {"ours512": "Ours 512", "ours512_p3": "Ours 512, 3 passes", "ours512_teaserhead": "Ours 512, teaser head",
         "dino512_teaserhead": "DINOv3-B 512 px, teaser head", "canvit_full": "CanViT-B full view", "canvit128": "CanViT-B COM 128 px",
         "canvit256": "CanViT-B COM 256 px", "canvit_full+128": "CanViT-B full + COM 128", "dino512": "DINOv3-B 512 px", "ours720": "Ours 720 (extra)",
         "ours720_z0.5": "Ours 720, zoom 2", "ours720_z2": "Ours 720, zoom 0.5", "dino720": "DINOv3-B 720 px",
         "stt512": "STT-B 512 px", "stt720": "STT-B 720 px", "stt1280": "STT-B 1280 px", "sam_vit_h": "SAM ViT-H",
         "sam2.1_tiny": "SAM 2.1 tiny"}
GRID = {"ours512": 32, "ours512_p3": 32, "canvit_full": 32, "canvit128": 32, "canvit256": 32, "canvit_full+128": 32, "dino512": 32,
        "ours720": 45, "ours720_z0.5": 45, "ours720_z2": 45, "dino720": 45}
PAIRS = [("ours512", "canvit128"), ("ours512", "canvit256"), ("ours512", "canvit_full"), ("ours512", "canvit_full+128"),
         ("ours512", "stt512"), ("ours512_teaserhead", "stt512"), ("dino512_teaserhead", "stt512"),
         ("ours512_teaserhead", "dino512_teaserhead"), ("ours512", "ours512_teaserhead"),
         ("ours512", "sam_vit_h"), ("ours512", "dino512"), ("sam_vit_h", "stt512"),
         ("ours512_p3", "ours512"), ("ours720", "ours512"), ("ours720", "dino720")]
# "ours" is every3_loop_512 at 1 pass; the 720 px model only in an appendix table. Its
# DINOv3 reference at 720 px and the superseded 3-pass row go there too.
APPENDIX = ("ours512_p3", "ours720", "ours720_z0.5", "ours720_z2", "dino720")
BINS = [("small", 0.005, 0.02), ("medium", 0.02, 0.08), ("large", 0.08, 0.4001)]
DEPTH_KEYS = ("absrel", "rmse", "delta1", "absrel_med", "rmse_med", "delta1_med")


def gflops_of(fl, m):
    """(method GFLOPs, decoder GFLOPs: mask head + depth head at the method's grid; only the mask head for a _teaserhead row,
    which has no depth) or None. The teaser's mask head has the same architecture, so the same count."""
    tagged = m.endswith("_teaserhead")
    b = m[:-len("_teaserhead")] if tagged else m
    if b not in fl:
        return None
    v = fl[b]
    if isinstance(v, dict):
        g = v["mean"] if b.startswith("ours") else v["total"]
    else:
        g = v
    dec = None
    if b in GRID:
        dec = fl[f"mask_head_G{GRID[b]}"] + (0.0 if tagged else fl[f"depth_head_G{GRID[b]}"])
    return g, dec


def stats(d, idx, sel=None):
    """Means over the objects idx[sel] of d (obj -> record): IoU and, if present, the depth metrics."""
    ids = idx if sel is None else idx[sel]
    out = {"n": int(len(ids))}
    if len(ids) == 0:
        return out
    iou = np.array([d[i]["iou"] for i in ids])
    out["iou"] = float(iou.mean())
    out["iou_se"] = float(iou.std(ddof=1) / np.sqrt(len(iou))) if len(iou) > 1 else None
    if "absrel" in d[ids[0]]:
        for k in DEPTH_KEYS:
            v = np.array([d[i][k] for i in ids])
            out[k] = float(v.mean())
            if k in ("absrel", "delta1"):
                out[k + "_se"] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="")
    a = ap.parse_args()
    files = a.files.split(",") if a.files else sorted(glob.glob(str(paths.work("com_glance", "results") / "*.jsonl")))
    objs = json.load(open(nyu.HERE / "objects_test.json"))
    R = {}
    for f in files:
        for line in open(f):
            r = json.loads(line)
            R.setdefault(r["method"], {})[r["obj"]] = r                  # a repeated (method, object) keeps the last
    try:
        fl = json.load(open(nyu.HERE / "results/flops.json"))
    except FileNotFoundError:
        fl = {}
    af = np.array([o["area_frac"] for o in objs])
    inside = np.array([o["com_inside"] for o in objs])
    out = {"n_objects": len(objs), "files": [str(f) for f in files], "methods": {}, "pairs": {}}
    for m in [x for x in ORDER if x in R] + [x for x in R if x not in ORDER]:
        d = R[m]
        idx = np.array(sorted(d))
        s = {"label": LABELS.get(m, m), **stats(d, idx)}
        for name, lo, hi in BINS:
            s[name] = stats(d, idx, (af[idx] >= lo) & (af[idx] < hi))
        s["com_outside"] = stats(d, idx, ~inside[idx])
        s["com_inside"] = stats(d, idx, inside[idx])
        g = gflops_of(fl, m) if fl else None
        if g:
            s["gflops"], s["gflops_decoders"] = g
        out["methods"][m] = s
    for p, q in PAIRS:
        if p in R and q in R:
            common = sorted(set(R[p]) & set(R[q]))
            di = np.array([R[p][i]["iou"] - R[q][i]["iou"] for i in common])
            e = {"n": len(common), "iou_diff": float(di.mean()), "iou_diff_se": float(di.std(ddof=1) / np.sqrt(len(di))),
                 "share_iou_better": float((di > 0).mean()), "share_iou_worse": float((di < 0).mean())}
            if "absrel" in R[p][common[0]] and "absrel" in R[q][common[0]]:
                dd = np.array([R[p][i]["absrel"] - R[q][i]["absrel"] for i in common])
                e.update({"absrel_diff": float(dd.mean()), "absrel_diff_se": float(dd.std(ddof=1) / np.sqrt(len(dd))),
                          "share_absrel_better": float((dd < 0).mean())})
            out["pairs"][f"{p} - {q}"] = e
    out["sub_pairs"] = {}
    if all(x in R for x in ("ours512", "ours512_teaserhead", "stt512")):
        for name, sel in (("all", lambda i: True), ("small", lambda i: af[i] < 0.02), ("medium", lambda i: 0.02 <= af[i] < 0.08),
                          ("large", lambda i: af[i] >= 0.08), ("COM outside", lambda i: not inside[i]),
                          ("COM inside", lambda i: bool(inside[i]))):
            out["sub_pairs"][name] = {}
            for p, q in (("ours512", "stt512"), ("ours512_teaserhead", "stt512")):
                ids = [i for i in sorted(set(R[p]) & set(R[q])) if sel(i)]
                d = np.array([R[p][i]["iou"] - R[q][i]["iou"] for i in ids])
                out["sub_pairs"][name][f"{p} - {q}"] = {"n": len(ids), "d": float(d.mean()),
                                                        "se": float(d.std(ddof=1) / np.sqrt(len(d))),
                                                        "better": float((d > 0).mean())}
    json.dump(out, open(nyu.HERE / "results/summary.json", "w"), indent=1)

    ALL = out["methods"]
    f3 = lambda x: "" if x is None else f"{x:.3f}"
    g1 = lambda x: "" if x is None else f"{x:.1f}"
    pm = lambda s, k: "" if s.get(k) is None else (f"{s[k]:.3f} ± {s[k + '_se']:.3f}" if s.get(k + "_se") is not None
                                                   else f"{s[k]:.3f}")
    any_m = next(iter(ALL.values()))

    def tables(M, title):
        L = [f"## {title}", "", "### Overall", "",
             "| method | GFLOPs | decoders | n | IoU | AbsRel | RMSE (m) | delta1 | AbsRel, med. | RMSE, med. | delta1, med. |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, s in M.items():
            L.append(f"| {s['label']} | {g1(s.get('gflops'))} | {g1(s.get('gflops_decoders'))} | {s['n']} | {pm(s, 'iou')} | "
                     f"{pm(s, 'absrel')} | {f3(s.get('rmse'))} | {pm(s, 'delta1')} | {f3(s.get('absrel_med'))} | "
                     f"{f3(s.get('rmse_med'))} | {f3(s.get('delta1_med'))} |")
        L += ["", "### By object size (share of the 480 px square)", "",
              "| method | IoU S | IoU M | IoU L | AbsRel S | AbsRel M | AbsRel L | RMSE S | RMSE M | RMSE L | delta1 S | delta1 M | delta1 L |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, s in M.items():
            b = [s[n] for n, _, _ in BINS]
            L.append(f"| {SHORT.get(m, m)} | " + " | ".join(f3(x.get("iou")) for x in b) + " | "
                     + " | ".join(f3(x.get("absrel")) for x in b) + " | " + " | ".join(f3(x.get("rmse")) for x in b) + " | "
                     + " | ".join(f3(x.get("delta1")) for x in b) + " |")
        L += ["", "### COM outside the mask, and inside", "",
              "| method | IoU, outside | IoU, inside | AbsRel, outside | AbsRel, inside | RMSE, outside | delta1, outside | delta1, inside |",
              "|---|---|---|---|---|---|---|---|"]
        for m, s in M.items():
            o, i = s["com_outside"], s["com_inside"]
            L.append(f"| {SHORT.get(m, m)} | {f3(o.get('iou'))} | {f3(i.get('iou'))} | {f3(o.get('absrel'))} | "
                     f"{f3(i.get('absrel'))} | {f3(o.get('rmse'))} | {f3(o.get('delta1'))} | {f3(i.get('delta1'))} |")
        return L

    def pair_table(keys):
        L = ["| pair (a - b) | n | IoU a - b | share a better (IoU) | AbsRel a - b | share a better (AbsRel) |",
             "|---|---|---|---|---|---|"]
        for k in keys:
            e = out["pairs"][k]
            L.append(f"| {k} | {e['n']} | {e['iou_diff']:+.3f} ± {e['iou_diff_se']:.3f} | {e['share_iou_better']:.2f} | "
                     + (f"{e['absrel_diff']:+.3f} ± {e['absrel_diff_se']:.3f} | {e['share_absrel_better']:.2f} |"
                        if "absrel_diff" in e else " | |"))
        return L

    head = {m: s for m, s in ALL.items() if m not in APPENDIX}
    app = {m: s for m, s in ALL.items() if m in APPENDIX}
    hp = [k for k in out["pairs"] if not any(x in APPENDIX for x in k.split(" - "))]
    apk = [k for k in out["pairs"] if k not in hp]
    L = tables(head, "Headline (512 px scene; ours = every3_loop_512 at 1 pass a glimpse)")
    L += ["", "### Paired differences (same objects)", ""] + pair_table(hp)
    L += ["", f"Objects: {any_m['n']} (small {any_m['small']['n']}, medium {any_m['medium']['n']}, large {any_m['large']['n']}; "
          f"COM outside the mask {any_m['com_outside']['n']}, inside {any_m['com_inside']['n']}). S: 0.5 to 2% of the square, "
          "M: 2 to 8%, L: 8 to 40%. ± is the standard error of the mean over objects. 'med.': the prediction scaled per object "
          "by median(gt) / median(pred) inside the mask. GFLOPs: the method itself (ours: the mean over the COM glimpses); "
          "'decoders': the shared mask and depth heads at the method's grid, counted separately.", ""]
    if all(x in ALL for x in ("ours512", "ours512_teaserhead", "stt512", "dino512", "dino512_teaserhead")):
        L += ["## Ours against STT-B at 512 px, under both mask heads", "",
              "The same 5,507 objects, 512 px scene, fixation pixel and IoU (logit > 0 at 480 px). 'NYUv2 head': head_mask_nyu.pt "
              "(fine-tuned on NYUv2 train objects); 'teaser head': the teaser's head_mask.pt (YouTube-VOS and SA-1B, never NYUv2). "
              "STT-B uses its own decoder in both columns.", "",
              "| subset | n | STT-B | Ours, NYUv2 head | Ours - STT, NYUv2 head | Ours, teaser head | Ours - STT, teaser head | "
              "DINOv3, NYUv2 head | DINOv3, teaser head |",
              "|---|---|---|---|---|---|---|---|---|"]
        subsets = [("all", None), ("small", ("small",)), ("medium", ("medium",)), ("large", ("large",)),
                   ("COM outside", ("com_outside",)), ("COM inside", ("com_inside",))]
        for name, key in subsets:
            def g(m):
                return ALL[m] if key is None else ALL[m][key[0]]
            e1, e2 = out["sub_pairs"][name]["ours512 - stt512"], out["sub_pairs"][name]["ours512_teaserhead - stt512"]
            L.append(f"| {name} | {g('stt512')['n']} | {g('stt512')['iou']:.3f} | {g('ours512')['iou']:.3f} | "
                     f"{e1['d']:+.3f} ± {e1['se']:.3f} ({e1['better']:.2f}) | {g('ours512_teaserhead')['iou']:.3f} | "
                     f"{e2['d']:+.3f} ± {e2['se']:.3f} ({e2['better']:.2f}) | {g('dino512')['iou']:.3f} | "
                     f"{g('dino512_teaserhead')['iou']:.3f} |")
        L += ["", "Differences are paired over the same objects: mean ± standard error, and in brackets the share of objects "
              "where ours is better.", ""]
    if app:
        L += tables(app, "Appendix (not headline): the 720 px model, its DINOv3 reference, and ours at 3 passes")
        L += ["", "### Paired differences (same objects)", ""] + pair_table(apk) + [""]
    open(nyu.HERE / "results/table.md", "w").write("\n".join(L) + "\n")

    tex = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
           r"Method & GFLOPs & IoU & IoU$_S$ & IoU$_M$ & IoU$_L$ & AbsRel & RMSE & $\delta_1$ \\", r"\midrule"]
    for m, s in head.items():
        tex.append(f"{SHORT.get(m, m)} & {g1(s.get('gflops'))} & {s['iou']:.3f} & {s['small']['iou']:.3f} & "
                   f"{s['medium']['iou']:.3f} & {s['large']['iou']:.3f} & {f3(s.get('absrel')) or '--'} & "
                   f"{f3(s.get('rmse')) or '--'} & {f3(s.get('delta1')) or '--'} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    open(nyu.HERE / "results/table.tex", "w").write("\n".join(tex) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
