"""GFLOPs of both models as a function of the number of tokens (CPU, float32; multi-fovea experiment).

Counter: torch.utils.flop_counter.FlopCounterMode, a multiply-add as 2 FLOPs, with the CPU attention kernel mapped so that it
is counted (com_glance/methods.counted; without the mapping the counter skips it).

STT-B. The released blocks call torch.nn.MultiheadAttention, whose inference fast path is a single operator
(aten::_native_multi_head_attention) that the counter does not know, so neither the q/k/v and output projections nor the
attention product of its 12 encoder blocks are counted. com_glance's 20.25 GFLOPs for STT-B was counted that way
(reproduced here as "stt_released_counter"). Here the same weights are run with explicit operations (mf_stt.STTMulti with
explicit=True; equal outputs to rounding, mf_checks.py), and the count is taken for several token counts N. It is fitted by
a quadratic in N, which is exact in form: every term is linear in N (patch embedding, MLPs, projections, decoder
upsampling) or quadratic (self-attention). "stt_all172" is the released model's true cost with all 172 tokens (it masks
the tokens outside the scene; the new path drops them).

Ours. One glimpse of a token set through the per-token path (mf_ours.Ours.joint, Model.run(case=...): encoder and canvas,
1 pass; the count of the call less the read-out it ends with), and the read-out of the whole canvas once (counted
separately; a sequence of n glimpses costs n glimpse terms and one read-out). The glimpse is counted for layouts of several
sizes, taken from real objects, and fitted by a quadratic in N; held-out layouts of other cases check that the cost depends
on N alone. The ordinary glimpse (slot path) is counted at one N for comparison.
The mask head on our features is not included (5.11 GFLOPs at 32 x 32, 10.11 at 45 x 45; com_glance/results/flops.json), as
in com_glance, while STT's count includes its decoder.

    python mf_flops.py --scene 512 [--model ours512]   ->  results/flops_s<scene>.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import mf_common as C


def quad_fit(n, y):
    A = np.stack([np.ones_like(n), n, n * n], 1).astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, np.asarray(y, dtype=np.float64), rcond=None)
    return coef, A @ coef


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, default=512)
    ap.add_argument("--model", default="")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    S = a.scene
    C.setup(S)
    import torch
    import nyu
    import methods as M
    from mf_stt import STTMulti
    from mf_ours import Ours
    torch.set_num_threads(a.threads)
    objs, by_img = C.objects()
    fx480 = C.fixations()
    out = {"note": "GFLOPs; multiply-add = 2 FLOPs; CPU attention kernel counted; fits are a + b N + c N^2 in the token count N",
           "scene": S}
    rng = np.random.default_rng(0)
    scene = nyu.scene(objs[0]["image"], S)

    # ---------------- STT-B
    stt = STTMulti("cpu")
    hwc = scene.permute(1, 2, 0).contiguous()
    out["stt_released_counter"] = stt.ref.gflops(hwc, (S // 2, S // 2))      # com_glance's number: attention blocks not counted
    Ns = [16, 40, 80, 120, 172, 250, 344, 500, 688]
    tot, enc = [], []
    with torch.no_grad():
        for N in Ns:
            tok = torch.randint(0, 255, (1, N, 3, 16, 16), dtype=torch.uint8)
            slot = torch.arange(N)[None] % 172
            valid = torch.ones(1, N, dtype=torch.bool)
            _, c = M.counted(lambda: stt.forward(tok, slot, valid, explicit=True))
            _, c0 = M.counted(lambda: stt.forward(tok, slot, valid, explicit=False))
            tot.append(c["Global"])
            enc.append(c0["Global"])
    coef, pred = quad_fit(np.array(Ns, dtype=np.float64), tot)
    out["stt"] = {"N": Ns, "gflops": tot, "gflops_fast_path_counter": enc, "fit": coef.tolist(),
                  "fit_max_abs_residual": float(np.abs(pred - np.array(tot)).max())}
    out["stt_all172"] = tot[Ns.index(172)]
    print("STT-B: released counter", out["stt_released_counter"], "| explicit, all 172 tokens", out["stt_all172"],
          "| fit", coef.tolist(), "max residual", out["stt"]["fit_max_abs_residual"], flush=True)

    # ---------------- ours
    names = [a.model] if a.model else [k for k, v in C.MODELS.items() if v[0] == S]
    # layouts of many sizes from real objects: the fit set, and a held-out set
    cand = {}
    for i in rng.choice(len(objs), 400, replace=False).tolist():
        fix = C.to_scene(fx480[i], S)
        for key, L in C.layouts_for(fix, S).items():
            cand.setdefault(len(L), (i, key, L))
    sizes = sorted(cand)
    fit_n = [sizes[j] for j in np.linspace(0, len(sizes) - 1, 12).round().astype(int)]
    held = [n for n in sizes if n not in fit_n]
    held_n = [held[j] for j in np.linspace(0, len(held) - 1, 8).round().astype(int)]
    for nm in names:
        _, ck, st = C.model(nm)
        o = Ours(ck, st, "cpu")
        with torch.no_grad():
            _, r = M.counted(o.readout)
        r = {"Global": r.get("Global", 0.0)}             # a read-out with no counted operation (the 720 px runs' LayerNorm only)

        less_readout = lambda g: round((g - r["Global"]) * 1e9) / 1e9      # a count is a whole number of FLOPs

        def glimpse(i, L):
            """GFLOPs of one glimpse of the token set L of object i: the call's count less the read-out it ends with."""
            sc = nyu.scene(objs[i]["image"], S)[None]
            _, c = M.counted(lambda: o.joint(sc, [L]))
            return less_readout(c["Global"])
        with torch.no_grad():
            g_fit = [glimpse(cand[n][0], cand[n][2]) for n in fit_n]
            g_held = [glimpse(cand[n][0], cand[n][2]) for n in held_n]
            coef, pred = quad_fit(np.array(fit_n, dtype=np.float64), g_fit)
            hp = coef[0] + coef[1] * np.array(held_n) + coef[2] * np.array(held_n) ** 2
            # the ordinary glimpse (slot path) at the COM of the first fit object, against the per-token path at the same N
            i0 = cand[fit_n[0]][0]
            f0 = torch.from_numpy(C.to_scene(fx480[i0, :1], S))[None]
            sc0 = nyu.scene(objs[i0]["image"], S)[None]
            (_, nt0), c_slot = M.counted(lambda: o.seq(sc0, f0))
            n0 = int(nt0.sum())
            c_tok = glimpse(i0, C.layout("single", f0[0].numpy(), S, rng))
        out[nm] = {"readout": r["Global"], "N_fit": fit_n, "glance_fit": g_fit, "fit": coef.tolist(),
                   "fit_max_abs_residual": float(np.abs(pred - np.array(g_fit)).max()),
                   "N_held": held_n, "held_cases": [f"{cand[n][1][0]}_n{cand[n][1][1]}" for n in held_n], "glance_held": g_held,
                   "held_max_abs_residual": float(np.abs(hp - np.array(g_held)).max()),
                   "slot_path": {"N": n0, "glance": less_readout(c_slot["Global"]), "token_path_glance": c_tok}}
        print(nm, "read-out", r["Global"], "| fit", coef.tolist(), "max residual", out[nm]["fit_max_abs_residual"],
              "held-out", out[nm]["held_max_abs_residual"], "| slot path", out[nm]["slot_path"], flush=True)
    path = C.ROOT / f"results/flops_s{S}.json"
    old = json.load(open(path)) if path.exists() else {}
    old.update(out)
    json.dump(old, open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
