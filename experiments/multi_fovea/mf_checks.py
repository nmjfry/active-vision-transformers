"""Unit checks of the two new paths, in float32 on the CPU (no autocast, no TF32), on a few objects.
The checks on every object (masks against the unmodified STT path, IoU against com_glance's stored results) are part of
mf_run.py's output and are summarised by mf_summarise.py.

STT-B (mf_stt.py)
  a  tokens: the new integral-image rule against Foveator.extract_foveated_image on get_centered_crop's crop, for the
     pattern boxes that have some part in the scene (uint8, exact)
  b  assembly: the unmodified model's 3 masks pasted by assemble() against Foveator.generate_foveated_visualization, inside
     the scene (exact)
     (c and d also include a sensitivity line: wrong slot indices, and a pattern moved by 1 px, must give a visible
     difference, so a zero difference above is not an artefact of the comparison)
  c  forward: the new path (tokens outside the scene dropped, positions looked up per token) against
     SegmentThisThing.forward (all 172 tokens, the outside ones masked): the largest difference of the valid tokens' logits
     and of the predicted IoUs; and the explicit-attention variant used for FLOP counting against the fast path
  e  a two-fixation separate set with the second fovea's tokens masked: the first fovea's logits against the single
     pass's (the indexing, slots and mask of a multi-fixation set are right if they agree); and, for scale, with the second
     fovea's tokens present: how far the first fovea's logits then move (the effect the experiment measures)
Ours (mf_ours.py)
  d  one pattern through the per-token path (Model.run(case="single"): avit.tokensets.tokens, TokenSetGlimpser) against the
     ordinary glimpse (Model.run on a fixation: Glimpser, the slot path) and against com_glance's wrapper of the model
     (methods.Ours at 1 pass): the largest difference of the read-out features (raw DINOv3 space; their typical size is
     given for scale)

    python mf_checks.py [--scene 512] [--n 12]   ->  checks/unit_checks_s<scene>.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import mf_common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, default=512)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--model", default="")
    a = ap.parse_args()
    S = a.scene
    C.setup(S)
    import torch
    import nyu
    from mf_stt import STTMulti
    from mf_ours import Ours
    torch.set_num_threads(12)
    torch.backends.cudnn.allow_tf32 = False
    objs, by_img = C.objects()
    fx480 = C.fixations()
    rng = np.random.default_rng(1)
    pick = sorted(rng.choice(len(objs), a.n, replace=False).tolist())
    stt = STTMulti("cpu")
    get_centered_crop, get_crop_bounds, _, _ = stt.ref.u
    out = {"scene": S, "objects": pick, "tokens_equal": [], "assembly_max_diff": [], "fwd_max_dlogit": [], "fwd_max_diou": [],
           "explicit_max_dlogit": [], "logit_abs_mean": [], "wrong_slot_dlogit": [], "masked_second_fovea_dlogit": [],
           "unmasked_second_fovea_dlogit": []}
    cases = []                                             # (object, fixation): the 4 fixations, and the scene's corners
    for i in pick:
        cases += [(i, C.to_scene(fx480[i, j], S)) for j in range(4)]
    cases += [(pick[0], np.array(p)) for p in ((0, 0), (S - 1, 0), (0, S - 1), (S - 1, S - 1))]
    with torch.no_grad():
        for i, f in cases:
            scene = nyu.scene(objs[i]["image"], S)
            hwc = scene.permute(1, 2, 0).contiguous()
            L = C.layout("single", f[None], S, rng)
            slot, _ = stt.slots_for(L, "own")
            ii, W1 = stt.integral(scene)
            bx = torch.from_numpy(L.boxes)
            tok = stt.tokens(ii, W1, bx)
            # the unmodified path, step by step (SegmentThisThingPredictor.get_prediction)
            bounds = get_crop_bounds(torch.tensor([int(f[0]), int(f[1])]), 1280)
            crop = get_centered_crop(hwc, bounds)
            valid = stt.fov.get_in_bounds_tokens(torch.tensor([S, S]), bounds)
            fovt = stt.fov.extract_foveated_image(crop.permute(2, 0, 1))
            assert np.array_equal(np.nonzero(valid.numpy())[0], slot)
            out["tokens_equal"].append(bool(torch.equal(fovt[valid], tok)))
            x = (fovt.unsqueeze(0) - stt.mean255[0]) / stt.std255[0]
            masks, ious = stt.model(x, valid.unsqueeze(0))                    # (1, 3, 172, 16, 16), (1, 3)
            lx, ly = int(bounds[0, 0]), int(bounds[0, 1])
            d_asm = 0.0
            for k in range(3):
                rec = stt.fov.generate_foveated_visualization(masks[0, k].unsqueeze(1))[0]
                ref = torch.full((S, S), -20.0)
                xs0, ys0, xs1, ys1 = max(0, lx), max(0, ly), min(S, lx + 1280), min(S, ly + 1280)
                ref[ys0:ys1, xs0:xs1] = rec[ys0 - ly:ys1 - ly, xs0 - lx:xs1 - lx]
                fine, mean = stt.assemble(masks[0, k][valid], bx, S)
                d_asm = max(d_asm, float((fine - ref).abs().max()), float((mean - ref).abs().max()))
            out["assembly_max_diff"].append(d_asm)
            sl = torch.from_numpy(slot)[None]
            v1 = torch.ones(1, len(slot), dtype=torch.bool)
            m2, io2 = stt.forward(tok[None], sl, v1, all_masks=True)
            m3, io3 = stt.forward(tok[None], sl, v1, explicit=True, all_masks=True)
            out["fwd_max_dlogit"].append(float((m2[0] - masks[0][:, valid]).abs().max()))
            out["fwd_max_diou"].append(float((io2 - ious).abs().max()))
            out["explicit_max_dlogit"].append(float((m3 - m2).abs().max()))
            m4_, _ = stt.forward(tok[None], (sl + 1) % 172, v1, all_masks=True)   # wrong positions: the check must see it
            out["wrong_slot_dlogit"].append(float((m4_[0] - masks[0][:, valid]).abs().max()))
            out["logit_abs_mean"].append(float(masks[0][:, valid].abs().mean()))
            # e: a separate set of this fixation and another, the other's tokens masked: the first fovea's tokens must give
            # the single pass's logits (the token indexing, slots and mask of a multi-fixation set)
            f2 = C.to_scene(fx480[i, (1 if not np.array_equal(f, C.to_scene(fx480[i, 1], S)) else 2)], S)
            L2 = C.layout("separate", np.stack([f, f2]), S, rng)
            s2, _ = stt.slots_for(L2, "own")
            n1 = len(slot)
            assert np.array_equal(L2.boxes[:n1], L.boxes) and np.array_equal(s2[:n1], slot)
            v2 = torch.arange(len(L2))[None] < n1
            m5, io5 = stt.forward(stt.tokens(ii, W1, torch.from_numpy(L2.boxes))[None], torch.from_numpy(s2)[None], v2, all_masks=True)
            out["masked_second_fovea_dlogit"].append(float((m5[0][:, :n1] - m2[0]).abs().max()))
            m6, _ = stt.forward(stt.tokens(ii, W1, torch.from_numpy(L2.boxes))[None], torch.from_numpy(s2)[None],
                                torch.ones(1, len(L2), dtype=torch.bool), all_masks=True)
            out["unmasked_second_fovea_dlogit"].append(float((m6[0][:, :n1] - m2[0]).abs().max()))
    names = [a.model] if a.model else [k for k, v in C.MODELS.items() if v[0] == S][:1]
    for nm in names:
        _, ck, st = C.model(nm)
        o = Ours(ck, st, "cpu")
        plain = None
        if nm == "ours512":
            import methods as M
            plain = M.Ours("512", "cpu", passes=1)
        d_tok, d_plain, scale, d_moved = [], [], [], []
        with torch.no_grad():
            for i, f in cases:
                scene = nyu.scene(objs[i]["image"], S)
                fs, _ = o.seq(scene[None], torch.from_numpy(f)[None, None])
                ft = o.joint(scene[None], [C.layout("single", f[None], S, rng)])
                d_tok.append(float((ft - fs[1]).abs().max()))
                scale.append(float(fs[1].abs().mean()))
                f1 = np.clip(f + 1, 0, S - 1)                                     # the pattern moved by 1 px: must differ
                d_moved.append(float((o.joint(scene[None], [C.layout("single", f1[None], S, rng)]) - fs[1]).abs().max()))
                if plain is not None:
                    d_plain.append(float((plain(scene, torch.from_numpy(f)[None]) - fs[1]).abs().max()))
        out[nm] = {"token_path_max_dfeat": d_tok, "plain_package_max_dfeat": d_plain, "feature_abs_mean": scale,
                   "moved_1px_max_dfeat": d_moved}
    summ = {"scene": S, "glances": len(cases),
            "a_tokens_equal": bool(all(out["tokens_equal"])),
            "b_assembly_max_diff": max(out["assembly_max_diff"]),
            "c_forward_max_dlogit": max(out["fwd_max_dlogit"]), "c_forward_max_dpiou": max(out["fwd_max_diou"]),
            "c_explicit_vs_fast_max_dlogit": max(out["explicit_max_dlogit"]),
            "c_logit_abs_mean": float(np.mean(out["logit_abs_mean"])),
            "c_sensitivity_wrong_slot_min_dlogit": min(out["wrong_slot_dlogit"]),
            "e_two_foveas_second_masked_max_dlogit": max(out["masked_second_fovea_dlogit"]),
            "e_two_foveas_second_present_median_dlogit": float(np.median(out["unmasked_second_fovea_dlogit"]))}
    for nm in names:
        summ[f"d_{nm}_token_path_max_dfeat"] = max(out[nm]["token_path_max_dfeat"])
        if out[nm]["plain_package_max_dfeat"]:
            summ[f"d_{nm}_plain_package_max_dfeat"] = max(out[nm]["plain_package_max_dfeat"])
        summ[f"d_{nm}_feature_abs_mean"] = float(np.mean(out[nm]["feature_abs_mean"]))
        summ[f"d_{nm}_sensitivity_moved_1px_min_dfeat"] = min(out[nm]["moved_1px_max_dfeat"][:-4])   # not the clipped corners
    out["summary"] = summ
    json.dump(out, open(C.ROOT / f"checks/unit_checks_s{S}.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
