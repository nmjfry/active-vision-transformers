"""Tables of the multi-fovea experiment from the raw per-object lines (results/raw/*.jsonl) and the cost fits
(results/flops_s<scene>.json).

    python mf_summarise.py --scene 512 --raw $EXPERIMENTS_WORK/multi_fovea/results/raw/s512.jsonl
writes, in results/ (per_object_s<S>.csv in $EXPERIMENTS_WORK/multi_fovea/results/, as it is not kept in the repository):
  per_object_s<S>.csv   every measured number: one row per object, method and n (IoU, tokens, predicted area, and the
                        method's extra fields)
  summary_s<S>.csv      one row per method and n: objects, mean IoU and its standard error, the paired difference from the
                        model's own single-fovea result (mean, standard error over objects, standard error clustered by
                        image, share of objects better / worse), mean tokens, mean GFLOPs
  subsets_s<S>.csv      the same means and paired differences by size bin and by whether the COM lies in the mask
  checks_s<S>.json      the checks on every object
  tables_s<S>.md        the result tables, in Markdown

The reference of every STT row is stt_ref (the unmodified path); of every row of one of our models, NAME_single.
Standard errors are over objects (std / sqrt(N), as com_glance); objects of one image are not independent, so the paired
difference also has a standard error clustered by image (the sum of each image's deviations, squared, summed, square root,
over N).

GFLOPs per object from the fits a + b N + c N^2 of mf_flops.py: a joint glimpse costs fit(N); n independent STT passes cost
the sum of fit(N_j); n sequential glimpses of ours cost the sum of the glimpse fits plus one read-out. stt_ref is the released
model with all 172 tokens.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import mf_common as C

SIZE_BINS = (("small", 0.005, 0.02), ("medium", 0.02, 0.08), ("large", 0.08, 0.4001))


def se(x):
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def cluster_se(d, img):
    """The standard error of mean(d) with the objects of one image as one cluster."""
    dev = d - d.mean()
    s = defaultdict(float)
    for v, k in zip(dev, img):
        s[k] += v
    return float(np.sqrt(sum(v * v for v in s.values())) / len(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, required=True)
    ap.add_argument("--raw", required=True, help="comma-separated jsonl files")
    a = ap.parse_args()
    S = a.scene
    objs, _ = C.objects()
    N = len(objs)
    rows = defaultdict(dict)                                   # (method, n) -> {obj: record}
    for f in a.raw.split(","):
        for line in open(f):
            r = json.loads(line)
            rows[(r["method"], r["n"])][r["obj"]] = r
    keys = sorted(rows, key=lambda k: (k[0].split("_")[0], k[0], k[1]))
    full = {k: v for k, v in rows.items() if len(v) == N}
    part = {k: len(v) for k, v in rows.items() if len(v) != N}
    assert not part, f"methods without all {N} objects: {part}"
    ids = np.arange(N)
    img = np.array([o["image"] for o in objs])
    area = np.array([o["area_frac"] for o in objs])
    inside = np.array([bool(o["com_inside"]) for o in objs])
    subsets = {"all": np.ones(N, bool), "com_inside": inside, "com_outside": ~inside}
    for nm, lo, hi in SIZE_BINS:
        subsets[nm] = (area >= lo) & (area < hi)
    arr = lambda k, f: np.array([rows[k][i][f] for i in ids], dtype=np.float64)
    iou = {k: arr(k, "iou") for k in keys}
    tok = {k: arr(k, "tokens") for k in keys}

    # ---- per-object CSV
    extra_fields = sorted({f for k in keys for f in rows[k][0] if f not in ("obj", "image", "scene", "method", "n", "iou", "tokens", "pred_area")})
    C.work("results").mkdir(parents=True, exist_ok=True)
    with open(C.work("results", f"per_object_s{S}.csv"), "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["obj", "image", "scene", "method", "n", "iou", "tokens", "pred_area"] + extra_fields)
        for k in keys:
            for i in ids:
                r = rows[k][i]
                w.writerow([r["obj"], r["image"], r["scene"], r["method"], r["n"], repr(r["iou"]), r["tokens"], r["pred_area"]] +
                           [json.dumps(r[f]) if isinstance(r.get(f), list) else r.get(f, "") for f in extra_fields])

    # ---- cost
    fl = json.load(open(C.ROOT / f"results/flops_s{S}.json"))
    quad = lambda c, n: c[0] + c[1] * n + c[2] * n * n
    models = sorted({k[0][:-len("_single")] for k in keys if k[0].endswith("_single") and not k[0].startswith("stt")})
    tok4 = {"stt": np.array([rows[("stt_single", 1)][i]["tok4"] for i in ids], dtype=np.float64)} if ("stt_single", 1) in rows else {}
    for nm in models:
        tok4[nm] = np.array([rows[(f"{nm}_single", 1)][i]["tok4"] for i in ids], dtype=np.float64)

    def gflops(k):
        m, n = k
        if m == "stt_ref":
            return np.full(N, fl["stt_all172"])
        if m.startswith("stt"):
            c = fl["stt"]["fit"]
            if m in ("stt_single", "stt_indep_best", "stt_indep_union", "stt_indep_oracle"):
                return quad(c, tok4["stt"][:, :n]).sum(1)
            return quad(c, tok[k])
        nm = next(x for x in models if m.startswith(x + "_"))
        if nm not in fl:
            return np.full(N, np.nan)
        c, ro = fl[nm]["fit"], fl[nm]["readout"]
        kind = m[len(nm) + 1:]
        if kind in ("single", "plain", "seq", "seq_comlast"):
            return quad(c, tok4[nm][:, :n]).sum(1) + ro
        return quad(c, tok[k]) + ro

    # the oracle pick among the independent foveas (a diagnostic, not a method): the best of the n foveas' IoUs
    if ("stt_single", 1) in rows:
        iou4 = np.array([rows[("stt_single", 1)][i]["iou4"] for i in ids])
        for n in (2, 4):
            k = ("stt_indep_oracle", n)
            iou[k], tok[k] = iou4[:, :n].max(1), tok4["stt"][:, :n].sum(1)
            keys.append(k)
        for j in (1, 2, 3):                                   # one fovea alone at a random mask pixel, not at the COM
            k = (f"stt_single_at_fix{j + 1}", 1)
            iou[k], tok[k] = iou4[:, j], tok4["stt"][:, j]
            keys.append(k)

    def ref_of(m):
        if m.startswith("stt"):
            return ("stt_ref", 1) if ("stt_ref", 1) in iou else ("stt_single", 1)
        return (next(x for x in models if m.startswith(x + "_")) + "_single", 1)

    def stats(k, sel):
        x, r = iou[k][sel], iou[ref_of(k[0])][sel]
        d = x - r
        return {"objects": int(sel.sum()), "iou": float(x.mean()), "iou_se": se(x), "d_iou": float(d.mean()), "d_se": se(d),
                "d_se_image": cluster_se(d, img[sel]), "share_better": float((d > 0).mean()), "share_worse": float((d < 0).mean())}

    summ = []
    for k in keys:
        g = gflops(k) if not k[0].startswith("stt_single_at") else quad(fl["stt"]["fit"], tok[k])
        summ.append({"scene": S, "method": k[0], "n": k[1], **stats(k, subsets["all"]), "tokens": float(tok[k].mean()),
                     "gflops": float(np.mean(g))})
    with open(C.ROOT / f"results/summary_s{S}.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    with open(C.ROOT / f"results/subsets_s{S}.csv", "w", newline="") as fo:
        w = None
        for sname, sel in subsets.items():
            for k in keys:
                row = {"scene": S, "subset": sname, "method": k[0], "n": k[1], **stats(k, sel)}
                if w is None:
                    w = csv.DictWriter(fo, fieldnames=list(row))
                    w.writeheader()
                w.writerow(row)

    # ---- checks on every object
    chk = {"scene": S, "objects": N}
    cg = defaultdict(dict)
    for f in ("results/main.jsonl", "results/ours512_p1.jsonl"):
        for line in open(C.P.work("com_glance", f)):          # com_glance's per-object results
            r = json.loads(line)
            cg[r["method"]][r["obj"]] = r["iou"]
    old = lambda m: np.array([cg[m][i] for i in ids])
    if ("stt_ref", 1) in rows:
        dp = arr(("stt_single", 1), "diff_px")
        dl = arr(("stt_single", 1), "max_dlogit")
        di = np.abs(iou[("stt_single", 1)] - iou[("stt_ref", 1)])
        chk["stt"] = {
            "iou_unmodified_path_here": float(iou[("stt_ref", 1)].mean()),
            "iou_new_path_single": float(iou[("stt_single", 1)].mean()),
            f"iou_com_glance_stt{S}": float(old(f"stt{S}").mean()),
            "unmodified_here_vs_com_glance_max_abs_diou": float(np.abs(iou[("stt_ref", 1)] - old(f"stt{S}")).max()),
            "objects_with_identical_mask": int((dp == 0).sum()), "objects_with_any_pixel_different": int((dp > 0).sum()),
            "differing_pixels_max": int(dp.max()), "differing_pixels_mean": float(dp.mean()),
            "differing_pixels_total_share": float(dp.sum() / (N * 480 * 480)),
            "max_abs_dlogit_max": float(dl.max()), "max_abs_dlogit_median": float(np.median(dl)),
            "new_vs_unmodified_max_abs_diou": float(di.max()), "new_vs_unmodified_mean_abs_diou": float(di.mean())}
    for nm in models:
        c = {"iou_single_slot_path": float(iou[(f"{nm}_single", 1)].mean()),
             "iou_single_token_path": float(iou[(f"{nm}_single_tok", 1)].mean()),
             "token_vs_slot_path_max_abs_dfeat": float(arr((f"{nm}_single_tok", 1), "max_dfeat").max()),
             "token_vs_slot_path_max_abs_diou": float(np.abs(iou[(f"{nm}_single_tok", 1)] - iou[(f"{nm}_single", 1)]).max())}
        if (f"{nm}_plain", 1) in rows:
            c["iou_com_glance_path_here"] = float(iou[(f"{nm}_plain", 1)].mean())
            c["com_glance_path_vs_slot_path_max_abs_dfeat"] = float(arr((f"{nm}_plain", 1), "max_dfeat").max())
        prev = {"ours512": "ours512", "src720": "ours720"}.get(nm)
        if prev:
            c[f"iou_com_glance_stored_{prev}"] = float(old(prev).mean())
            c["single_vs_com_glance_stored_max_abs_diou"] = float(np.abs(iou[(f"{nm}_single", 1)] - old(prev)).max())
            c["single_vs_com_glance_stored_mean_abs_diou"] = float(np.abs(iou[(f"{nm}_single", 1)] - old(prev)).mean())
        chk[nm] = c
    json.dump(chk, open(C.ROOT / f"results/checks_s{S}.json", "w"), indent=1)

    # ---- markdown tables
    by = {(r["method"], r["n"]): r for r in summ}
    L = []

    def table(title, spec, sub=None):
        L.append(f"\n**{title}**\n")
        L.append("| condition | n | tokens | GFLOPs | IoU | change from own single | better / worse |")
        L.append("|---|---|---|---|---|---|---|")
        for label, m, n in spec:
            if (m, n) not in by:
                continue
            r = by[(m, n)]
            ref = ref_of(m) == (m, n)
            L.append(f"| {label} | {n} | {r['tokens']:.0f} | {r['gflops']:.1f} | {r['iou']:.3f} ± {r['iou_se']:.3f} | " +
                     ("reference |  |" if ref else f"{r['d_iou']:+.3f} ± {r['d_se']:.3f} ({r['d_se_image']:.3f}) | "
                      f"{r['share_better']:.2f} / {r['share_worse']:.2f} |"))

    stt_main = [("STT-B, single (unmodified path)", "stt_ref", 1), ("STT-B, single (new path)", "stt_single", 1)]
    stt_main += [(f"STT-B, independent, highest predicted IoU", "stt_indep_best", n) for n in (2, 4)]
    stt_main += [(f"STT-B, independent, union", "stt_indep_union", n) for n in (2, 4)]
    for case in C.CASES:
        stt_main += [(f"STT-B, joint, {case}", f"stt_joint_{case}", n) for n in C.NFIX]
    if ("stt_ref", 1) in by:
        table(f"STT-B, {S} px scene", stt_main)
        alt = [(f"STT-B, independent, oracle pick (diagnostic)", "stt_indep_oracle", n) for n in (2, 4)]
        alt += [(f"STT-B, one fovea alone at fixation {j} (a mask pixel)", f"stt_single_at_fix{j}", 1) for j in (2, 3, 4)]
        for case in ("separate", "dropped"):
            alt += [(f"STT-B, joint, {case}, overlaps by the mean", f"stt_joint_{case}_mean", n) for n in (2, 4)]
        alt += [("STT-B, joint, separate, the first fovea's tokens alone (diagnostic)", "stt_joint_separate_first", n) for n in (2, 4)]
        for case in ("tile64", "tile128"):
            alt += [(f"STT-B, joint, {case}, nearest slot of any side", f"stt_joint_{case}_nearest", n) for n in C.NFIX]
        table(f"STT-B, {S} px scene: alternatives and diagnostics", alt)
    for nm in models:
        spec = [(f"{nm}, single", f"{nm}_single", 1)] + [(f"{nm}, sequential", f"{nm}_seq", n) for n in (2, 4)]
        for case in C.CASES:
            spec += [(f"{nm}, joint, {case}", f"{nm}_joint_{case}", n) for n in C.NFIX]
        spec += [(f"{nm}, sequential, COM last (alternative)", f"{nm}_seq_comlast", n) for n in (2, 4)]
        spec += [(f"{nm}, single through the per-token path (check)", f"{nm}_single_tok", 1)]
        table(f"{nm}, {S} px scene", spec)
    # diagnostics of the slot rules (mf_slot_diag.py: every object, CPU)
    dpath = C.ROOT / f"results/slot_diagnostics_s{S}.csv"
    if dpath.exists():
        L.append("\n**STT-B: how well the pattern's slots stand for the boxes of each token set**\n")
        L.append("| token set | n | slot rule | tokens | mean distance, box centre to slot centre (px) | boxes whose side differs "
                 "from the slot's | boxes whose position embedding another box has too |")
        L.append("|---|---|---|---|---|---|---|")
        rule_name = {"own": "own slot", "side": "nearest slot of the box's side", "nearest": "nearest slot of any side"}
        for r in csv.DictReader(open(dpath)):
            L.append(f"| {r['token_set']} | {r['n']} | {rule_name[r['rule']]} | {float(r['tokens']):.0f} | {float(r['slot_dist_px']):.1f} | "
                     f"{float(r['side_diff']):.2f} | {float(r['shared_embedding']):.2f} |")
    # subsets
    L.append("\n**Change from own single by subset (mean paired difference in IoU)**\n")
    heads = list(subsets)
    L.append("| condition | n | " + " | ".join(f"{h} ({int(subsets[h].sum())})" for h in heads) + " |")
    L.append("|---|---|" + "---|" * len(heads))
    sub_spec = []
    if ("stt_ref", 1) in by:
        sub_spec += [("stt_ref", 1), ("stt_indep_best", 2), ("stt_indep_best", 4), ("stt_indep_union", 2), ("stt_indep_union", 4)]
        sub_spec += [(f"stt_joint_{c}", n) for c in C.CASES for n in C.NFIX]
        sub_spec += [(f"stt_joint_{c}_nearest", n) for c in ("tile64", "tile128") for n in C.NFIX]
    for nm in models:
        sub_spec += [(f"{nm}_single", 1), (f"{nm}_seq", 2), (f"{nm}_seq", 4)] + [(f"{nm}_joint_{c}", n) for c in C.CASES for n in C.NFIX]
    for k in sub_spec:
        if k not in iou:
            continue
        if ref_of(k[0]) == k:
            L.append(f"| {k[0]} (IoU) | {k[1]} | " + " | ".join(f"{iou[k][subsets[h]].mean():.3f}" for h in heads) + " |")
        else:
            L.append(f"| {k[0]} | {k[1]} | " + " | ".join(f"{stats(k, subsets[h])['d_iou']:+.3f}" for h in heads) + " |")
    L.append("\n**Checks on every object**\n")
    L.append("```json\n" + json.dumps(chk, indent=1) + "\n```")
    Path(C.ROOT / f"results/tables_s{S}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
