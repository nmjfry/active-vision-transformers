#!/usr/bin/env python3
"""Colour science for the figure style: CIELAB and LCh, the colour difference CIEDE2000, perceptually uniform colormaps,
and the palettes extracted from a colormap. numpy only.

Two palettes come from one colormap:
- sequential(rows, n): n colours at equal perceptual steps along the colormap (for ordered things: glimpse counts,
  zooms, errors). The colormap must be perceptually uniform for the steps to look equal; uniformity() says how close.
- categorical(rows, ...): the model colours (the categorical palette): the colormap's own colours at three evenly
  spaced places along it, in its order, one per family of models: aViT, ours, on the darkest, CanViT-B on the middle,
  Learned on the last; the widest grid whose colours pass the palette checks as they are. CanViT-B's variants are its
  colour and two lighter versions of it. Only a muted colormap, with no such grid, has a colour moved, as little as
  passes.

lch_palette() reproduces Learn UI Design's data color picker ("Palette" mode, https://www.learnui.design/tools/data-color-picker.html:
culori's interpolation in CIE LCh (D50) between two colours, the shorter way round the hue circle), checked against its
culori (python colours.py --check). The model colours were first made with it.

uniform_cmap(anchors): a colormap through anchor colours (dark to light), interpolated in CIE LCh like the tool, kept in
the sRGB gamut by lowering chroma, then re-spaced so that every step has the same CIEDE2000 difference: perceptually
uniform by construction, with lightness rising when the anchors' does.
"""
from __future__ import annotations

import functools

import numpy as np

# ---------------------------------------------------------------------------------------------------------- spaces
D65 = np.array([0.95047, 1.0, 1.08883])
D50 = np.array([0.3457 / 0.3585, 1.0, (1 - 0.3457 - 0.3585) / 0.3585])    # culori's D50 white
M65 = np.array([[0.4123907992659595, 0.357584339383878, 0.1804807884018343],
                [0.21263900587151036, 0.715168678767756, 0.07219231536073371],
                [0.01933081871559185, 0.11919477979462599, 0.9505321522496606]])
M50 = np.array([[0.436065742824811, 0.3851514688337912, 0.14307845442264197],          # sRGB -> XYZ D50 (Bradford), culori
                [0.22249319175623702, 0.7168870538238823, 0.06061979053616537],
                [0.013923904500943465, 0.09708128566574634, 0.7140993584005155]])
K, E = 24389 / 27, 216 / 24389


def hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def rgb2hex(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return "#" + "".join(f"{int(round(v * 255)):02x}" for v in c)


def lin(c):
    c = np.asarray(c, float)
    return np.where(np.abs(c) <= 0.04045, c / 12.92, np.sign(c) * ((np.abs(c) + 0.055) / 1.055) ** 2.4)


def unlin(c):
    c = np.asarray(c, float)
    return np.where(np.abs(c) <= 0.0031308, c * 12.92, np.sign(c) * (1.055 * np.abs(c) ** (1 / 2.4) - 0.055))


def rgb2lab(rgb, white="D65"):
    """sRGB in [0, 1] (..., 3) -> CIELAB, D65 (CIEDE2000, lightness) or D50 (culori's lch, the tool's)."""
    M, W = (M65, D65) if white == "D65" else (M50, D50)
    xyz = lin(rgb) @ M.T / W
    f = np.where(xyz > E, np.cbrt(xyz), (K * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab2rgb(lab, white="D65"):
    """CIELAB -> sRGB, unclipped (out of [0, 1] when out of gamut)."""
    M, W = (M65, D65) if white == "D65" else (M50, D50)
    lab = np.asarray(lab, float)
    fy = (lab[..., 0] + 16) / 116
    fx, fz = fy + lab[..., 1] / 500, fy - lab[..., 2] / 200
    inv = lambda f: np.where(f ** 3 > E, f ** 3, (116 * f - 16) / K)      # noqa: E731
    xyz = np.stack([inv(fx), np.where(lab[..., 0] > K * E, fy ** 3, lab[..., 0] / K), inv(fz)], -1) * W
    return unlin(xyz @ np.linalg.inv(M).T)


def lab2lch(lab):
    lab = np.asarray(lab, float)
    return np.stack([lab[..., 0], np.hypot(lab[..., 1], lab[..., 2]), np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360], -1)


def lch2lab(lch):
    lch = np.asarray(lch, float)
    h = np.radians(lch[..., 2])
    return np.stack([lch[..., 0], lch[..., 1] * np.cos(h), lch[..., 1] * np.sin(h)], -1)


def hex2lch(h, white="D50"):
    return lab2lch(rgb2lab(hex2rgb(h), white))


def in_gamut(rgb, eps=1e-4):
    return bool(np.all(rgb >= -eps) and np.all(rgb <= 1 + eps))


def lch2rgb_fit(lch, white="D50"):
    """LCh -> sRGB, lowering chroma (same lightness and hue) until it fits in the sRGB gamut."""
    L, C, h = lch
    rgb = lab2rgb(lch2lab([L, C, h]), white)
    if in_gamut(rgb):
        return np.clip(rgb, 0, 1)
    lo, hi = 0.0, C
    for _ in range(30):
        mid = (lo + hi) / 2
        if in_gamut(lab2rgb(lch2lab([L, mid, h]), white)):
            lo = mid
        else:
            hi = mid
    return np.clip(lab2rgb(lch2lab([L, lo, h]), white), 0, 1)


# ---------------------------------------------------------------------------------------------------------- difference
def ciede2000(lab1, lab2):
    """CIEDE2000 colour difference (Sharma et al. 2005), D65 CIELAB arrays (..., 3)."""
    L1, a1, b1 = np.moveaxis(np.asarray(lab1, float), -1, 0)
    L2, a2, b2 = np.moveaxis(np.asarray(lab2, float), -1, 0)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = np.where(C1p * C2p == 0, 0, np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh)))
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lpm, Cpm = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1p + h2p
    hpm = np.where(C1p * C2p == 0, hs, np.where(np.abs(h1p - h2p) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hpm - 30)) + 0.24 * np.cos(np.radians(2 * hpm))
         + 0.32 * np.cos(np.radians(3 * hpm + 6)) - 0.20 * np.cos(np.radians(4 * hpm - 63)))
    dtheta = 30 * np.exp(-(((hpm - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lpm - 50) ** 2 / np.sqrt(20 + (Lpm - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cpm, 1 + 0.015 * Cpm * T
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def de(h1, h2):
    """CIEDE2000 between two hex colours."""
    return float(ciede2000(rgb2lab(hex2rgb(h1)), rgb2lab(hex2rgb(h2))))


DEUTAN = np.array([[0.367322, 0.860646, -0.227968],            # Machado, Oliveira and Fernandes (2009), severity 1.0,
                   [0.280085, 0.672501, 0.047413],              # in linear RGB
                   [-0.011820, 0.042940, 0.968881]])


def deutan(rgb):
    """sRGB as seen with deuteranopia (red-green colour blindness, the most common)."""
    return np.clip(unlin(lin(np.asarray(rgb, float)) @ DEUTAN.T), 0, 1)


# ---------------------------------------------------------------------------------------------------------- validation
# The data-visualisation skill's palette validator (scripts/validate_palette.js), ported: OKLab distances x100 between
# colours seen normally and with protanopia / deuteranopia (Machado et al. 2009), on the pairs that share a figure.
MACHADO = {"protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
           "deutan": DEUTAN,
           "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.3039]])}
BAND = (0.43, 0.77)          # OKLCh lightness of a series colour on a light surface
CHROMA_FLOOR = 0.10          # OKLCh chroma: below it a colour reads grey
CVD_TARGET, CVD_FLOOR = 8.0, 6.0   # OKLab x100, min(protan, deutan); 6 to 8 only with a second encoding (markers, labels)
NORMAL_FLOOR = 15.0          # OKLab x100, unsimulated: below it full-colour readers cannot tell two apart
CONTRAST_MIN = 3.0


def oklab_lin(c):
    c = np.asarray(c, float)
    l = np.cbrt(c @ np.array([0.4122214708, 0.5363325363, 0.0514459929]))
    m = np.cbrt(c @ np.array([0.2119034982, 0.6806995451, 0.1073969566]))
    s_ = np.cbrt(c @ np.array([0.0883024619, 0.2817188376, 0.6299787005]))
    return np.stack([0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s_,
                     1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s_,
                     0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s_], -1)


def oklab_to_lin(lab):
    L, a, b = np.asarray(lab, float)
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (L - 0.0894841775 * a - 1.291485548 * b) ** 3
    return np.array([4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s_,
                     -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s_,
                     -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s_])


@functools.lru_cache(maxsize=1 << 16)            # pure: the palette search asks for the same colours often
def okhue(h):
    _, a, b = oklab_lin(lin(hex2rgb(h)))
    return float(np.degrees(np.arctan2(b, a)) % 360)


def oklch_hex(L, C, h):
    """OKLCh -> hex, lowering chroma (same lightness and hue) until it fits in sRGB."""
    def rgb(c):
        hr = np.radians(h)
        return oklab_to_lin([L, c * np.cos(hr), c * np.sin(hr)])
    lo, hi = 0.0, C
    if np.all(rgb(C) >= -1e-5) and np.all(rgb(C) <= 1 + 1e-5):
        lo = C
    else:
        for _ in range(30):
            mid = (lo + hi) / 2
            r = rgb(mid)
            lo, hi = (mid, hi) if np.all(r >= -1e-5) and np.all(r <= 1 + 1e-5) else (lo, mid)
    return rgb2hex(unlin(np.clip(rgb(lo), 0, 1)))


@functools.lru_cache(maxsize=1 << 16)            # pure: the palette search asks for the same colours often
def oklch(h):
    L, a, b = oklab_lin(lin(hex2rgb(h)))
    return float(L), float(np.hypot(a, b))


@functools.lru_cache(maxsize=1 << 16)            # pure: the palette search asks for the same colours often
def de_ok(h1, h2, kind=None):
    """OKLab distance x100 between two hex colours, seen normally or with kind = protan | deutan | tritan."""
    c1, c2 = lin(hex2rgb(h1)), lin(hex2rgb(h2))
    if kind:
        c1, c2 = np.clip(MACHADO[kind] @ c1, 0, 1), np.clip(MACHADO[kind] @ c2, 0, 1)
    return float(100 * np.linalg.norm(oklab_lin(c1) - oklab_lin(c2)))


def validate(hexes, pairs=None):
    """The skill's checks on a categorical palette; pairs: the index pairs to compare (default: neighbours in order).
    Returns {ok, checks: {name: (status, detail)}} with status pass | warn | fail, as validate_palette.js reports."""
    pairs = pairs if pairs is not None else [(i, i + 1) for i in range(len(hexes) - 1)]
    out = {}
    lc = [oklch(h) for h in hexes]
    off = [h for h, (L, _) in zip(hexes, lc) if not BAND[0] <= L <= BAND[1]]
    out["lightness band"] = ("fail" if off else "pass", f"outside L {BAND[0]}-{BAND[1]}: {off}" if off else "all inside")
    grey = [h for h, (_, C) in zip(hexes, lc) if C < CHROMA_FLOOR]
    out["chroma floor"] = ("fail" if grey else "pass", f"reads grey: {grey}" if grey else f"all >= {CHROMA_FLOOR}")
    if pairs:
        cvd = min((min(de_ok(hexes[i], hexes[j], "protan"), de_ok(hexes[i], hexes[j], "deutan")), i, j) for i, j in pairs)
        normal = min((de_ok(hexes[i], hexes[j]), i, j) for i, j in pairs)
        out["CVD separation"] = ("pass" if cvd[0] >= CVD_TARGET else "warn" if cvd[0] >= CVD_FLOOR else "fail",
                                 f"worst {hexes[cvd[1]]}/{hexes[cvd[2]]} {cvd[0]:.1f}")
        out["normal-vision floor"] = ("pass" if normal[0] >= NORMAL_FLOOR else "fail", f"worst {hexes[normal[1]]}/{hexes[normal[2]]} {normal[0]:.1f}")
    low = [(h, round(contrast_on_white(h), 2)) for h in hexes if contrast_on_white(h) < CONTRAST_MIN]
    out["contrast"] = ("warn" if low else "pass", f"below 3:1: {low}" if low else "all >= 3:1")
    return {"ok": all(v[0] != "fail" for v in out.values()), "checks": out}


def contrast_on_white(h):
    y = float(lin(hex2rgb(h)) @ M65[1])
    return 1.05 / (y + 0.05)


# ---------------------------------------------------------------------------------------------------------- the tool's palette
def _lerp_hue(h1, h2, t, longer=False):
    """Hue from h1 to h2 at t: the shorter way round the circle, or the longer one (culori's fixupHueShorter / Longer)."""
    d = (h2 - h1) % 360                              # in [0, 360)
    if not longer and d > 180:
        d -= 360
    elif longer and 0 < d < 180:
        d -= 360
    return (h1 + d * t) % 360


def lch_palette(first, last, n, longer=False):
    """Learn UI Design's data color picker, "Palette" mode: n colours interpolated in CIE LCh (D50) from `first` to `last`
    (hex), the shorter (or longer) way round the hue circle, as culori.samples(n).map(culori.interpolate(..., "lch"))."""
    a, b = hex2lch(first), hex2lch(last)
    if a[1] < 1e-4:
        a[2] = b[2]                       # achromatic: no hue of its own (culori: the other's)
    if b[1] < 1e-4:
        b[2] = a[2]
    out = []
    for t in (np.linspace(0, 1, n) if n > 1 else [0.5]):
        L, C = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        h = _lerp_hue(a[2], b[2], t, longer)
        out.append(rgb2hex(lab2rgb(lch2lab([L, C, h]), "D50")))
    return out


# ---------------------------------------------------------------------------------------------------------- colormaps
def uniform_cmap(anchors, n=256, per_segment=200):
    """A perceptually uniform colormap through hex anchors (in order): LCh (D50) interpolation between neighbours, the
    shorter way round, chroma lowered to stay in sRGB, then re-spaced to equal CIEDE2000 steps. Returns (n, 3) sRGB."""
    lchs = [hex2lch(h) for h in anchors]
    dense = []
    for a, b in zip(lchs[:-1], lchs[1:]):
        for t in np.linspace(0, 1, per_segment, endpoint=False):
            L, C = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            dense.append(lch2rgb_fit([L, C, _lerp_hue(a[2], b[2], t)]))
    dense.append(lch2rgb_fit(lchs[-1]))
    dense = np.array(dense)
    lab = rgb2lab(dense)
    step = ciede2000(lab[:-1], lab[1:])
    s = np.concatenate([[0], np.cumsum(step)])
    s /= s[-1]
    target = np.linspace(0, 1, n)
    labs = np.stack([np.interp(target, s, lab[:, i]) for i in range(3)], 1)            # dense, so linear in Lab is fine
    return np.clip(lab2rgb(labs), 0, 1)


def uniform_cmap_linear(anchors, L_ends=None, n=256, dense=4096, place="lightness", respace=1.0, chroma_cap=None,
                        chroma_smooth=0.0, longer=()):
    """A perceptually uniform colormap with lightness on a straight line: CIE LCh (D65) through hex anchors (in order of
    lightness), each anchor placed at its own lightness; L* rises linearly from L_ends[0] to L_ends[1] (default: the
    first and last anchors'), chroma and hue are interpolated between neighbouring anchors (the shorter way round), chroma
    lowered where sRGB needs it; then re-spaced to equal CIEDE2000 steps. longer: the segments (index k: anchor k to k + 1)
    whose hue goes the longer way round. Returns (n, 3) sRGB."""
    lch = np.array([lab2lch(rgb2lab(hex2rgb(h))) for h in anchors])
    L0, L1 = (lch[0, 0], lch[-1, 0]) if L_ends is None else L_ends
    if place == "even":                    # anchors evenly along the colormap: hue changes spread evenly, lightness follows
        t_anchor = np.linspace(0, 1, len(anchors))
    elif place == "arc":                   # anchors placed by how much colour (hue and chroma) changes between them, so
        seg = []                           # that with lightness on a straight line, colour also changes at a steady rate
        for j, (a_, b_) in enumerate(zip(lch[:-1], lch[1:])):
            us = np.linspace(0, 1, 64)
            ab = np.array([[ (a_[1] + (b_[1] - a_[1]) * u) * np.cos(np.radians(_lerp_hue(a_[2], b_[2], u, j in longer))),
                             (a_[1] + (b_[1] - a_[1]) * u) * np.sin(np.radians(_lerp_hue(a_[2], b_[2], u, j in longer)))] for u in us])
            dL = abs(b_[0] - a_[0]) * 0                      # lightness is set by the straight line, not by the anchors
            seg.append(np.hypot(np.diff(ab[:, 0]), np.diff(ab[:, 1])).sum() + dL)
        seg = np.asarray(seg) + 1e-6
        t_anchor = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
    else:                                  # each anchor at its own lightness
        t_anchor = (lch[:, 0] - L0) / (L1 - L0)
        t_anchor[0], t_anchor[-1] = 0.0, 1.0
    ts = np.linspace(0, 1, dense)
    path = []
    for t in ts:
        k = int(np.clip(np.searchsorted(t_anchor, t, side="right") - 1, 0, len(anchors) - 2))
        u = (t - t_anchor[k]) / max(t_anchor[k + 1] - t_anchor[k], 1e-9)
        path.append([L0 + (L1 - L0) * t, lch[k, 1] + (lch[k + 1, 1] - lch[k, 1]) * u, _lerp_hue(lch[k, 2], lch[k + 1, 2], u, k in longer)])
    path = np.array(path)
    if chroma_cap is not None:             # a very saturated anchor makes the colour change surge around it
        path[:, 1] = np.minimum(path[:, 1], chroma_cap)
    if chroma_smooth > 0:                  # chroma changing gently along the colormap: steadier perceptual steps
        w = max(3, int(chroma_smooth * dense) | 1)
        pad = np.pad(path[:, 1], w // 2, mode="edge")
        path[:, 1] = np.convolve(pad, np.ones(w) / w, mode="valid")
    rgb = np.array([lch2rgb_fit(p_, "D65") for p_ in path])
    lab = rgb2lab(rgb)
    st = ciede2000(lab[:-1], lab[1:])
    s_ = np.concatenate([[0], np.cumsum(st)])
    s_ /= s_[-1]
    s_ = respace * s_ + (1 - respace) * np.linspace(0, 1, dense)   # 1: equal CIEDE2000 steps; 0: lightness on the line
    target = np.linspace(0, 1, n)
    labs = np.stack([np.interp(target, s_, lab[:, i]) for i in range(3)], 1)
    return np.clip(lab2rgb(labs), 0, 1)


def _even(rows, n):
    """n colours evenly placed along a colormap's rows, interpolated (not rounded to a row, which makes uneven steps)."""
    rows = np.asarray(rows, float)
    x, t = np.linspace(0, 1, len(rows)), np.linspace(0, 1, n)
    return np.stack([np.interp(t, x, rows[:, k]) for k in range(3)], -1)


def respace_uniform(rows, n=256):
    """A colormap (rows of sRGB, in order) re-spaced to equal CIEDE2000 steps: the same colours in the same order, each
    step between neighbours the same perceptual size. Returns (n, 3) sRGB."""
    rows = np.asarray(rows, float)
    lab = rgb2lab(rows)
    step = ciede2000(lab[:-1], lab[1:])
    s = np.concatenate([[0], np.cumsum(step)])
    s /= s[-1]
    t = np.linspace(0, 1, n)
    return np.stack([np.interp(t, s, rows[:, k]) for k in range(3)], -1)


def curves(rows, n=64):
    """The perceptual curves of a colormap: lightness L* at n evenly placed colours, and the CIEDE2000 step between
    neighbours (flat when the colormap is perceptually uniform)."""
    lab = rgb2lab(_even(rows, n))
    return {"L": [round(float(v), 2) for v in lab[:, 0]],
            "step": [round(float(v), 3) for v in ciede2000(lab[:-1], lab[1:])]}


def uniformity(rows, n=64):
    """How perceptually uniform a colormap (rows of sRGB) is: the CIEDE2000 step between n evenly placed colours (mean,
    and the coefficient of variation: 0 is perfectly even), whether lightness only rises (or only falls), and its range."""
    pick = _even(rows, n)
    lab = rgb2lab(pick)
    st = ciede2000(lab[:-1], lab[1:])
    dL = np.diff(lab[:, 0])
    t = np.linspace(0, 1, n)
    fitL = np.polyval(np.polyfit(t, lab[:, 0], 1), t)
    return {"step_mean": float(st.mean()), "step_cv": float(st.std() / st.mean()),
            "lightness_monotonic": bool(np.all(dL >= -0.5) or np.all(dL <= 0.5)),
            "L_min": float(lab[:, 0].min()), "L_max": float(lab[:, 0].max()),
            "L_straight": float(np.abs(lab[:, 0] - fitL).max())}     # largest gap (L*) to a straight line


def sequential(rows, n=7, lo=0.0, hi=1.0):
    """n colours of a colormap at equal steps between lo and hi (equal perceptual steps when the colormap is uniform)."""
    rows = np.asarray(rows, float)
    idx = np.linspace(lo, hi, n) * (len(rows) - 1)
    return [rgb2hex(np.array([np.interp(i, np.arange(len(rows)), rows[:, k]) for k in range(3)])) for i in idx]


def readable(h, min_contrast=3.0):
    """The colour itself if it has min_contrast on white (3:1: lines and markers), else the same hue and chroma made darker
    (CIE LCh, chroma lowered only if the gamut needs it) until it has."""
    if contrast_on_white(h) >= min_contrast:
        return h
    L, C, hue = hex2lch(h)
    lo, hi = 0.0, L
    for _ in range(30):
        mid = (lo + hi) / 2
        if contrast_on_white(rgb2hex(lch2rgb_fit([mid, C, hue]))) >= min_contrast:
            lo = mid
        else:
            hi = mid
    return rgb2hex(lch2rgb_fit([lo, C, hue]))


def hue_gap(h1, h2):
    d = abs(h1 - h2) % 360
    return min(d, 360 - d)


SERIES_L = (0.45, 0.66)      # OKLCh lightness a series colour is moved into when it is outside: the band and 3:1 on white
CHROMA_MIN = 0.105           # OKLCh chroma a greyish colour is raised to (just above the chroma floor)


@functools.lru_cache(maxsize=1 << 16)            # pure: the palette search asks for the same colours often
def max_chroma(L, h):
    """The highest OKLCh chroma in sRGB at lightness L and hue h."""
    lo, hi = 0.0, 0.4
    for _ in range(24):
        mid = (lo + hi) / 2
        hr = np.radians(h)
        r = oklab_to_lin([L, mid * np.cos(hr), mid * np.sin(hr)])
        lo, hi = (mid, hi) if np.all(r >= -1e-5) and np.all(r <= 1 + 1e-5) else (lo, mid)
    return lo


def colour_change(h1, h2):
    """How much two colours differ in colour alone, hue and chroma (OKLab a, b distance x100); a change of lightness only,
    a darker or lighter version of the same colour, is not counted."""
    a, b = oklab_lin(lin(hex2rgb(h1))), oklab_lin(lin(hex2rgb(h2)))
    return float(100 * np.hypot(a[1] - b[1], a[2] - b[2]))


def adjust(h):
    """A colormap colour made a valid series colour, as a darker (or lighter) version of the same colour: lightness into
    SERIES_L when outside it (darker for 3:1 on white), the hue kept, and the chroma kept as vivid as it was relative to
    what sRGB allows at its lightness (so a pale colour darkened does not turn dull), at least CHROMA_MIN (the
    light end of a colormap is used, darkened, not skipped). Returns (colour, colour_change from the original):
    0 when only the lightness changed."""
    L, C = oklch(h)
    hue = okhue(h)
    L2 = min(max(L, SERIES_L[0]), SERIES_L[1])
    rel = C / max(max_chroma(L, hue), 1e-6)
    C2 = max(C, CHROMA_MIN, rel * max_chroma(L2, hue))
    out = h if (L2 == L and C2 == C) else oklch_hex(L2, C2, hue)
    out = readable(out)
    return out, colour_change(h, out)


# Our model stands out: aViT is the darkest colour, every other model lighter.
DARK_MARGIN = 0.08                 # OKLCh lightness: every other model at least this much lighter than aViT


def hue_span(hexes):
    """The largest hue difference (OKLCh, degrees) between any two of the colours."""
    hs = [okhue(h) for h in hexes]
    return max((hue_gap(a, b) for i, a in enumerate(hs) for b in hs[i + 1:]), default=0.0)


# ---------------------------------------------------------------------------------------------------------- the model colours
# An earlier rule (the one in use is categorical_boxes, below; this one stays for the palette's root and step). The colormap's own colours (the categorical colours come from the palette, not colours made from its
# hues), one per family of models, its variants lighter versions of it. Three families, so three
# colours: the colours of the colormap at three evenly spaced places along it, in its order, taken as they are: aViT,
# ours, on the darkest place (ours the darkest), CanViT-B on the middle one, Learned (STT's learned
# position embedding, STT-B) on the last. The places are the widest grid whose colours pass the palette checks as they
# are (validate: the lightness band, the chroma floor, apart for normal vision and for colour blindness), so the ends of
# a colormap too dark or too pale for a line on white are left out. A muted colormap (lipari, batlow, navia, viridis) has
# no such grid: there a colour that fails is moved as little as passes, its lightness into the band and its chroma up to
# a floor (CHROMA_FLOORS, the lowest that passes), its hue kept; `moved` says how far.
# CanViT-B's three variants (slots 1-3) are its colour and two lighter versions of it (tint: mixed with white in OKLab,
# its hue kept): the colormap's colour for the released checkpoint (the CanViT-B of most of the paper's figures), the
# lightest for its released weights fine-tuned on SA-V, VARIANT_DE apart (the two share the pentagon figure), and the
# DINOv3 backbone trained on SA-V half-way between (only in the figures outside the paper, which tell the three apart
# by marker too).
FAMILY_SLOTS = {"aViT": (0,), "CanViT-B": (3, 1, 2), "Learned": (4,)}    # the slots of paperstyle.MODELS, darkest first
FAMILIES = ("aViT", "CanViT-B", "Learned")                                 # on the three places, dark to light
FAMILY_PAIRS = [(0, 1), (0, 2), (1, 2)]                                     # aViT, CanViT-B, Learned: all apart
CHROMA_FLOORS = (CHROMA_FLOOR, 0.12, 0.135, 0.15, 0.17, 0.19)               # OKLCh: tried in order, the first that passes
VARIANT_DE = 15.5                  # OKLab x100 from CanViT-B's colour to its farthest variant (the pentagon figure's pair)


def place(rows, t):
    """The colour of a colormap (rows of sRGB, in order) at place t in [0, 1], interpolated between its rows."""
    rows = np.asarray(rows, float)
    x = float(np.clip(t, 0, 1)) * (len(rows) - 1)
    return rgb2hex([np.interp(x, np.arange(len(rows)), rows[:, k]) for k in range(3)])


def fitted(h, floor=CHROMA_FLOOR):
    """The colour itself when it is a series colour (OKLCh lightness inside BAND, chroma at least floor), else the nearest
    that is: the lightness into the band, the chroma raised to floor (as far as sRGB allows), the hue kept."""
    L, C = oklch(h)
    L2 = min(max(L, BAND[0] + 0.005), BAND[1] - 0.005)
    if L2 == L and C >= floor:
        return h
    return oklch_hex(L2, max(C, floor), okhue(h))


def tint(h, t):
    """The light shade of a colour: mixed with white by t in OKLab (lightness towards 1, chroma towards 0), its hue kept."""
    L, a, b = oklab_lin(lin(hex2rgb(h)))
    return rgb2hex(unlin(np.clip(oklab_to_lin([L + (1 - L) * t, a * (1 - t), b * (1 - t)]), 0, 1)))


def variant_tint(h):
    """How far towards white CanViT-B's lightest variant is: VARIANT_DE from its colour, or as far as the lightness band
    lets it, never under NORMAL_FLOOR."""
    ts = [round(t, 2) for t in np.arange(0.01, 0.81, 0.01)]
    far = next((t for t in ts if de_ok(h, tint(h, t)) >= VARIANT_DE), ts[-1])
    inside = max((t for t in ts if oklch(tint(h, t))[0] <= BAND[1]), default=0.0)
    least = next((t for t in ts if de_ok(h, tint(h, t)) >= NORMAL_FLOOR), ts[-1])
    return max(min(far, inside), least)


def categorical(rows, root=None, spread=None, grid=0.01):
    """The model colours from a colormap (rows of sRGB, in order), as set out above: the colormap's colours at three evenly
    spaced places for the three families, CanViT-B's variants lighter versions of its colour. root (CanViT-B's place)
    and spread (the step between places), in [0, 1], are searched when not given: the grid chosen passes the checks with
    the colours as they are (or moved least), and is the widest (the most of the colormap). Returns {slots (one colour per
    slot of paperstyle.MODELS), categorical (the three family colours dark to light: the categorical palette), positions
    (each slot's place, the grid, the root, aViT's and Learned's), spread, arrangement, chroma_floor, moved (each slot's
    change of colour from its place, hue and chroma: colour_change, lightness alone counts 0), family_span, family_de
    (CanViT-B's variants: their hue span and the least OKLab x100 between two), validation, method}."""
    rows = np.asarray(rows, float)
    flip = oklch(rgb2hex(rows[0]))[0] > oklch(rgb2hex(rows[-1]))[0]      # lightness falls: read it from the dark end
    if flip:
        rows, root = rows[::-1], None if root is None else 1 - float(root)
    cands = []                                                           # places dark to light
    if root is None and spread is None:
        cands = [np.linspace(lo, hi, 3) for lo in np.arange(0, 0.5 + 1e-9, grid) for hi in np.arange(1, lo + 0.2 - 1e-9, -grid)]
    else:
        for r in [float(root)] if root is not None else np.arange(0, 1 + 1e-9, grid):
            for s in [min(float(spread), 0.5)] if spread is not None else np.arange(0.1, 0.5 + 1e-9, grid):
                places = r + (np.arange(3) - 1) * s
                places = places - min(places[0], 0) - max(places[-1] - 1, 0)   # past an end: slid back inside
                cands.append(np.clip(places, 0, 1))
    best = None
    for places in cands:
        src = [place(rows, t) for t in places]                                   # the colormap's colours, dark to light
        for fi, floor in enumerate(CHROMA_FLOORS):
            fams = [fitted(h, floor) for h in src]
            v = validate(fams, FAMILY_PAIRS)
            fails = sum(st == "fail" for st, _ in v["checks"].values())
            fails += sum(oklch(x)[0] < oklch(fams[0])[0] + DARK_MARGIN - 1e-3 for x in fams[1:])   # ours the darkest
            warns = sum(st == "warn" for st, _ in v["checks"].values())
            moved = sum(de_ok(a, b) for a, b in zip(src, fams))
            key = (fails, fi, round(moved / 2), -round(places[-1] - places[0], 3), warns)
            if best is None or key < best[0]:
                best = (key, places, src, fams, floor, v)
            if fails == 0:
                break
    key, places, src, fams, floor, v = best
    fam = dict(zip(FAMILIES, fams))
    t = variant_tint(fam["CanViT-B"])
    slots = [fam["aViT"], tint(fam["CanViT-B"], t), tint(fam["CanViT-B"], t / 2), fam["CanViT-B"], fam["Learned"]]
    places = [round(float(1 - x) if flip else float(x), 4) for x in places]
    at = dict(zip(FAMILIES, places))
    of = [next(f for f, ss in FAMILY_SLOTS.items() if s in ss) for s in range(5)]       # slot -> family
    variants = [slots[s] for s in FAMILY_SLOTS["CanViT-B"]]
    step = abs(places[1] - places[0])
    n_moved = sum(de_ok(a, b) >= 1 for a, b in zip(src, fams))                      # a visible change (OKLab x100)
    return dict(slots=slots, categorical=list(fams),
                positions={"slots": [at[f] for f in of], "grid": places, "root": at["CanViT-B"], "avit": at["aViT"],
                           "learned": at["Learned"]},
                spread=round(step, 3), arrangement="aViT, CanViT-B, Learned", chroma_floor=floor,
                moved=[colour_change(dict(zip(FAMILIES, src))[f], c) for f, c in zip(of, slots)],
                family_span=round(hue_span(variants), 1),
                family_de=min(de_ok(a, b) for i, a in enumerate(variants) for b in variants[i + 1:]),
                validation=v,
                method=(f"the colormap's colours at three even places, {min(places):.2f} to {max(places):.2f} (steps of "
                        f"{step:.2f}): aViT, CanViT-B, Learned; CanViT-B's variants lighter versions of its colour"
                        + ("" if n_moved == 0 else f"; {n_moved} of the 3 moved into the checks"
                           + ("" if floor == CHROMA_FLOOR else f" (chroma at least {floor})"))
                        + ("" if key[0] == 0 else "; no grid passes every check")))


# ---------------------------------------------------------------------------------------------------------- the model colours,
# from the token box colours. The two main models take two of the colours the
# glimpse pictures already show: CanViT-B the 32 px box colour as it is, aViT the 128 px box colour made lighter (its
# hue and chroma, OKLCh lightness raised to AVIT_L_MAX, or less so that ours stays the darkest by DARK_MARGIN). Learned
# (STT-B, which shares figures with aViT only) takes the colormap's own colour, as it is, that passes the palette checks
# with the two (validate, the three pairs) and is the farthest from both. CanViT-B's variants are lighter versions of its
# colour when VARIANT_DE fits inside the lightness band, else darker versions (the 32 px colour is light: lighter ones
# would be too close), the released checkpoint the colour itself.
AVIT_L_MAX = 0.50                 # OKLCh lightness aViT's blue is raised to at most (the 128 px box colour: 0.35 in thermal)


def variant_shades(h):
    """CanViT-B's two other variants from its colour h: (+ SA-V, DINOv3 backbone), VARIANT_DE and half of it from h; lighter
    versions (tint) when the lightest stays inside the band, else darker versions (OKLCh lightness lowered, hue and chroma
    kept)."""
    t = variant_tint(h)
    if de_ok(h, tint(h, t)) >= VARIANT_DE and oklch(tint(h, t))[0] <= BAND[1]:
        return tint(h, t), tint(h, t / 2)
    L0, C = oklch(h)
    hue = okhue(h)
    Ls = np.arange(L0, BAND[0], -0.005)
    L = next((x for x in Ls if de_ok(h, oklch_hex(x, C, hue)) >= VARIANT_DE), Ls[-1])
    return oklch_hex(L, C, hue), oklch_hex((L0 + L) / 2, C, hue)


def categorical_boxes(rows, places, root=None, step=0.01):
    """The model colours from the token box colours (set out above). rows: the colormap (sRGB, in order); places: where
    the 128 px and the 32 px box colours sit along it ({"aViT": t, "CanViT-B": t}); root: CanViT-B's place instead.
    Returns the same keys as categorical()."""
    rows = np.asarray(rows, float)
    t_f, t_c = float(places["aViT"]), float(places["CanViT-B"] if root is None else root)
    navy, can = place(rows, t_f), place(rows, t_c)
    sa, half = variant_shades(can)
    L0, C = oklch(navy)
    L_f = max(BAND[0] + 0.005, min(AVIT_L_MAX, min(oklch(x)[0] for x in (can, sa, half)) - DARK_MARGIN))
    fov = oklch_hex(L_f, C, okhue(navy)) if L_f > L0 else navy
    best = None
    for t in np.arange(0, 1 + 1e-9, step):
        src = place(rows, t)
        for fi, c in enumerate((src, fitted(src))):                       # as it is; else moved into the band
            v = validate([fov, can, c], FAMILY_PAIRS)
            fails = sum(st == "fail" for st, _ in v["checks"].values()) + (oklch(c)[0] < L_f + DARK_MARGIN - 1e-3)
            warns = sum(st == "warn" for st, _ in v["checks"].values())
            key = (fails, fi, warns, -round(min(de_ok(c, fov), de_ok(c, can)), 1))
            if best is None or key < best[0]:
                best = (key, round(float(t), 4), src, c, v)
    key, t_l, src_l, learned, v = best
    slots = [fov, sa, half, can, learned]
    at = {"aViT": round(t_f, 4), "CanViT-B": round(t_c, 4), "Learned": t_l}
    of = ["aViT", "CanViT-B", "CanViT-B", "CanViT-B", "Learned"]
    src = {"aViT": navy, "CanViT-B": can, "Learned": src_l}
    variants = [can, half, sa]
    lighter = oklch(sa)[0] > oklch(can)[0]
    return dict(slots=slots, categorical=[fov, can, learned],
                positions={"slots": [at[f] for f in of], "grid": [at["aViT"], at["CanViT-B"], at["Learned"]],
                           "root": at["CanViT-B"], "avit": at["aViT"], "learned": at["Learned"]},
                spread=round(abs(t_c - t_f), 3), arrangement="token boxes: aViT 128 px, CanViT-B 32 px",
                chroma_floor=CHROMA_FLOOR, moved=[colour_change(src[f], c) for f, c in zip(of, slots)],
                family_span=round(hue_span(variants), 1),
                family_de=min(de_ok(a, b) for i, a in enumerate(variants) for b in variants[i + 1:]),
                validation=v,
                method=(f"the token box colours: aViT the 128 px one ({t_f:.2f}) made lighter, CanViT-B the 32 px one "
                        f"({t_c:.2f}); Learned the colormap's colour at {t_l:.2f}"
                        + ("" if src_l == learned else ", moved into the band")
                        + f"; CanViT-B's variants {'lighter' if lighter else 'darker'} versions of its colour"
                        + ("" if key[0] == 0 else "; no colour for Learned passes every check")))


def _check():
    """lch_palette against the tool's own culori (outputs recorded from culori.min.js of learnui.design)."""
    ref = {("#004c6d", "#ffa600", 7, False): ["#004c6d", "#00657c", "#007d74", "#009359", "#53a42e", "#a8ac00", "#ffa600"],
           ("#b65fc1", "#ee7d56", 3, False): ["#b65fc1", "#ea5c8c", "#ee7d56"],
           ("#1461ef", "#ef9b5b", 5, True): ["#1461ef", "#0091db", "#00a679", "#84aa2e", "#ef9b5b"]}
    bad = 0
    for (a, b, n, longer), want in ref.items():
        got = lch_palette(a, b, n, longer)
        same = got == want
        bad += not same
        print(("same " if same else "DIFFERENT ") + f"{a} -> {b}, {n}{' long' if longer else ''}: {got}" + ("" if same else f" (tool: {want})"))
    return bad


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare lch_palette with the tool's culori outputs")
    a = ap.parse_args()
    raise SystemExit(_check() if a.check else 0)
