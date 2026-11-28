"""The multi-fovea benchmark: STT-B and our model on token sets from 1, 2 and 4 fixations per object.

Protocol, fixations and token sets: mf_common.py. STT-B on token sets: mf_stt.py. Ours: mf_ours.py. One process serves one
scene side (512 or 720 px). For every object of com_glance/objects_test.json and every condition, the object's mask IoU at
480 px, the number of tokens the model was given, and the predicted area; one JSON line each in --out.

Methods written (the "method" field; n is the number of fixations):
  STT-B (--stt)
    stt_ref                 n = 1  the unmodified path (com_glance/methods.STT): the reference
    stt_single              n = 1  the same glimpse through the new multi-token path (diff_px: pixels of the 480 px mask that
                                   differ from stt_ref; max_dlogit: the largest logit difference in the scene)
    stt_indep_best          n = 2, 4  each fovea alone; the mask (each fovea's best of 3) with the highest predicted IoU
    stt_indep_union         n = 2, 4  each fovea alone; the union of the foveas' best masks
    stt_joint_<case>        all tokens of the set in one pass; separate, dropped (n = 2, 4): each token its own slot's
                            position, overlaps resolved by the finest token; tile64, tile128 (n = 1, 2, 4): the nearest slot
                            of the box's side relative to the nearest fixation
    stt_joint_<case>_mean   separate, dropped: overlaps resolved by the mean of all covering tokens (alternative)
    stt_joint_separate_first  separate: the mask pasted from the first fixation's tokens alone (diagnostic)
    stt_joint_<case>_nearest  tile64, tile128: the nearest slot of any side (alternative)
  Ours (--ours NAME, a key of mf_common.MODELS; the prefix is NAME)
    NAME_single             n = 1  the ordinary glimpse at the COM (Model.run on a fixation: the pattern's slot path)
    NAME_single_tok         n = 1  the same glimpse through the per-token path (Model.run(case="single"); max_dfeat: the
                                   largest difference of the read-out features from NAME_single's)
  stt_single also carries iou4 and piou4: the IoU and the predicted IoU of each of the 4 foveas run alone.
  stt_single and NAME_single also carry tok4: the valid tokens of each of the object's 4 single patterns (for the cost of
  the independent and sequential conditions, which is not a function of the total alone).
    NAME_plain              n = 1  512 px only: com_glance's own wrapper of the model (methods.Ours at 1 pass)
    NAME_seq                n = 2, 4  n ordinary glimpses on one canvas, the COM first
    NAME_seq_comlast        n = 2, 4  the same glimpses, the COM last (alternative order)
    NAME_joint_<case>       one glimpse of the token set; separate, dropped (n = 2, 4), tile64, tile128 (n = 1, 2, 4)

    python mf_run.py --scene 512 --stt --ours ours512 --out $EXPERIMENTS_WORK/multi_fovea/results/raw/s512.jsonl [--limit N]
        [--save-preds 768,5250]
The mask head is com_glance's, $EXPERIMENTS_WORK/com_glance/head_mask_nyu.pt; saved masks and boxes go to
$EXPERIMENTS_WORK/multi_fovea/preds/ unless --preds-dir says.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import mf_common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, required=True)
    ap.add_argument("--stt", action="store_true")
    ap.add_argument("--ours", default="", help="comma-separated names of mf_common.MODELS (of this scene side)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--images", default="")
    ap.add_argument("--only-objs", default="", help="only the images of these objects (comma-separated indices)")
    ap.add_argument("--save-preds", default="", help="object indices whose masks and boxes are saved (preds/)")
    ap.add_argument("--preds-dir", default="", help="default: $EXPERIMENTS_WORK/multi_fovea/preds")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-ref", action="store_true", help="skip the unmodified STT path")
    ap.add_argument("--only", default="", help="write only the STT methods whose name starts with one of these (comma-separated)")
    ap.add_argument("--no-tf32", action="store_true", help="no TF32 in cuDNN or matmul (a check of where rounding comes from)")
    a = ap.parse_args()
    S = a.scene
    C.setup(S)
    import torch
    import nyu
    from heads import load_head, to_px
    torch.set_num_threads(12)
    if a.no_tf32:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    dev = a.device
    objs, by_img = C.objects()
    fx480 = C.fixations()
    imgs = C.image_list(by_img, a.shard, a.limit, a.images, a.only_objs)
    save = {int(x) for x in a.save_preds.split(",") if x}
    if save:
        a.preds_dir = a.preds_dir or str(C.work("preds"))
        Path(a.preds_dir).mkdir(parents=True, exist_ok=True)
    names = [x for x in a.ours.split(",") if x]
    stt = None
    if a.stt:
        from mf_stt import STTMulti
        stt = STTMulti(dev)
    ours, plain = {}, None
    if names:
        from mf_ours import Ours
        mhead = load_head(C.P.work("com_glance", "head_mask_nyu.pt"), "mask", dev)
        for nm in names:
            sc, ck, st = C.model(nm)
            assert sc == S, (nm, sc, S)
            ours[nm] = Ours(ck, st, dev)
            print(f"{nm}: {ck} (step {ours[nm].step}, {ours[nm].m.passes} pass a glimpse)", flush=True)
        if S == 512 and "ours512" in names:
            import methods as M
            plain = M.Ours("512", dev, passes=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fo = open(a.out, "a")
    capped = {}
    t0, nobj = time.time(), 0
    for ii_, k in enumerate(imgs):
        oi = by_img[k]
        B = len(oi)
        img = nyu.rgb(k)
        inst = nyu.crop(nyu.inst(k))
        scene = nyu.scene(k, S, img=img).to(dev)
        fix = np.stack([C.to_scene(fx480[i], S) for i in oi])                    # (B, 4, 2) scene px
        pts = torch.from_numpy(fx480[oi, 0] / 480.0).float().to(dev)             # the COM: the mask head's point
        lay = [C.layouts_for(fix[b], S, capped) for b in range(B)]
        keys = list(lay[0])
        ntok = {key: [len(lay[b][key]) for b in range(B)] for key in keys}
        preds = {}                                                                # (method, n) -> (mask (B, 480, 480) bool, tokens, extra)
        px = lambda lg: (to_px(lg, 480) > 0).cpu()
        with torch.no_grad():
            if stt is not None:
                ii, W1 = stt.integral(scene)
                # each fovea alone: the 4 fixations' patterns through the new path
                sing = [C.layout("single", fix[b, j:j + 1], S) for b in range(B) for j in range(4)]
                fine, _, ious, _ = stt.run(ii, W1, S, sing, "own")
                fine, ious = fine.view(B, 4, S, S), ious.view(B, 4, 3)
                m4 = (to_px(fine.flatten(0, 1), 480) > 0).view(B, 4, 480, 480).cpu()
                best = ious.max(-1).values.cpu()                                 # (B, 4) each fovea's best predicted IoU
                n1 = np.array([[len(sing[b * 4 + j]) for j in range(4)] for b in range(B)])
                extra = {}
                if not a.no_ref:
                    hwc = scene.permute(1, 2, 0).contiguous()
                    ref = [stt.ref(hwc, fix[b, 0].tolist()) for b in range(B)]
                    rl = torch.stack([r[0] for r in ref])
                    rm = px(rl)
                    preds[("stt_ref", 1)] = (rm, [172] * B, [{"piou": float(r[1].max())} for r in ref])
                    dl = (fine[:, 0].cpu() - rl).abs().flatten(1).max(1).values
                    extra = [{"diff_px": int((m4[b, 0] != rm[b]).sum()), "max_dlogit": float(dl[b])} for b in range(B)]
                preds[("stt_single", 1)] = (m4[:, 0], n1[:, 0].tolist(),
                                            [{"piou": float(best[b, 0]), "tok4": n1[b].tolist(), **(extra[b] if extra else {})}
                                             for b in range(B)])
                for n in (2, 4):
                    pick = best[:, :n].argmax(1)
                    preds[("stt_indep_best", n)] = (m4[torch.arange(B), pick], n1[:, :n].sum(1).tolist(),
                                                    [{"piou": float(best[b, pick[b]]), "pick": int(pick[b])} for b in range(B)])
                    preds[("stt_indep_union", n)] = (m4[:, :n].any(1), n1[:, :n].sum(1).tolist(), [{}] * B)
                for (case, n) in keys:
                    if case == "single":
                        continue
                    L = [lay[b][(case, n)] for b in range(B)]
                    tile = case.startswith("tile")
                    for rule in (("side", "nearest") if tile else ("own",)):
                        r5 = stt.run(ii, W1, S, L, rule, first=n1[:, 0] if case == "separate" else None)
                        fine, mean, ious, diag = r5[:4]
                        ex = [{"piou": float(ious[b].max()), **diag[b]} for b in range(B)]
                        name = f"stt_joint_{case}" + ("_nearest" if rule == "nearest" else "")
                        preds[(name, n)] = (px(fine), ntok[(case, n)], ex)
                        if not tile:
                            preds[(f"stt_joint_{case}_mean", n)] = (px(mean), ntok[(case, n)], ex)
                        if case == "separate":
                            preds[(f"stt_joint_{case}_first", n)] = (px(r5[4]), ntok[(case, n)], ex)
                if a.only:
                    preds = {k: v for k, v in preds.items() if any(k[0].startswith(x) for x in a.only.split(","))}
            scb = scene[None].expand(B, -1, -1, -1)
            fxt = torch.from_numpy(fix).to(dev)
            for nm, o in ours.items():
                mask = lambda f: px(mhead(f, pts))
                fs, nt = o.seq(scb, fxt, counts=[1, 2, 4])
                preds[(f"{nm}_single", 1)] = (mask(fs[1]), nt[:, 0].tolist(), [{"tok4": nt[b].tolist()} for b in range(B)])
                for n in (2, 4):
                    preds[(f"{nm}_seq", n)] = (mask(fs[n]), nt[:, :n].sum(1).tolist(), [{}] * B)
                    order = list(range(1, n)) + [0]                               # the same glimpses, the COM last
                    fr, _ = o.seq(scb, fxt[:, order])
                    preds[(f"{nm}_seq_comlast", n)] = (mask(fr[n]), nt[:, :n].sum(1).tolist(), [{}] * B)
                ft = o.joint(scb, [lay[b][("single", 1)] for b in range(B)])
                df = (ft - fs[1]).abs().flatten(1).max(1).values
                preds[(f"{nm}_single_tok", 1)] = (mask(ft), ntok[("single", 1)], [{"max_dfeat": float(df[b])} for b in range(B)])
                if plain is not None and nm == "ours512":
                    fp = plain(scene.cpu(), torch.from_numpy(fix[:, 0])).to(dev)
                    df = (fp - fs[1]).abs().flatten(1).max(1).values
                    preds[(f"{nm}_plain", 1)] = (mask(fp), nt[:, 0].tolist(), [{"max_dfeat": float(df[b])} for b in range(B)])
                for (case, n) in keys:
                    if case != "single":
                        f = o.joint(scb, [lay[b][(case, n)] for b in range(B)])
                        preds[(f"{nm}_joint_{case}", n)] = (mask(f), ntok[(case, n)], [{}] * B)
        for b, i in enumerate(oi):
            gt = inst == objs[i]["id"]
            for (name, n), (pm, tk, ex) in preds.items():
                p = pm[b].numpy()
                rec = {"obj": i, "image": k, "scene": S, "method": name, "n": n, "iou": C.iou(p, gt), "tokens": int(tk[b]),
                       "pred_area": int(p.sum()), **ex[b]}
                if name == "stt_single":                                          # each fovea alone, scored (for an oracle pick)
                    rec["iou4"] = [C.iou(m4[b, j].numpy(), gt) for j in range(4)]
                    rec["piou4"] = best[b].tolist()
                fo.write(json.dumps(rec) + "\n")
            if i in save:
                f = Path(a.preds_dir) / f"obj{i:05d}_s{S}.npz"
                old = dict(np.load(f)) if f.exists() else {}
                old.update({f"mask|{name}|{n}": np.packbits(pm[b].numpy()) for (name, n), (pm, _, _) in preds.items()})
                old.update({f"boxes|{case}|{n}": lay[b][(case, n)].boxes for (case, n) in keys})
                old["fix"] = fix[b]
                np.savez_compressed(f, **old)
        fo.flush()
        nobj += B
        if ii_ % 20 == 0 or ii_ == len(imgs) - 1:
            el = time.time() - t0
            print(f"image {ii_ + 1}/{len(imgs)} ({nobj} objects), {el / 60:.1f} min, {el / nobj:.3f} s an object, about "
                  f"{el / (ii_ + 1) * (len(imgs) - ii_ - 1) / 60:.0f} min left", flush=True)
    fo.close()
    print("capped layouts:", capped.get("capped", 0))
    print("done", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
