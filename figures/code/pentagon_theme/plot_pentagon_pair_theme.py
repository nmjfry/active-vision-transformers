"""The paper's pentagons: each model's recovery (its score as a share of its own teacher's; RMSE: teacher / model) on DAVIS,
YT-VOS, MOSE, ADE20K and NYUv2, in two settings:
- after 16 glimpses: on video, each model's best strategy (ours: the BOX-MFO series, fine-tuned checkpoints included; CanViT:
  EG-C2F) at K = 16; on the stills, CanViT's EG-C2F and our U-IID after 16 glimpses;
- FLOPs matched to teacher: on video, the best policy and K whose frame costs no more than DINOv3-B's one pass on the 512 px scene
  (215 GFLOPs; the DINOv2-B and PE-Spatial-B passes cost 214.8 and 214.1); on the stills, the same policies at the best glimpse
  within it.
Models: ours on DINOv3, DINOv2 and PE-Spatial, in the blue and purple of the paper's bar graph (DINOv3 the theme's navy), and
the released CanViT-B (DINOv3) in coral; the teacher's 100 % in the style's reference grey and dash. Data, beside this file:
graph_data.json (the teachers' scores) and best_candidates.json (each model's video and still rows).

    python plot_pentagon_pair_theme.py carry [OUTPUT_FOLDER]     # pentagon_carry_theme.pdf (main paper): the canvas carried
    python plot_pentagon_pair_theme.py reset [OUTPUT_FOLDER]     # pentagon_reset_theme.pdf (supplementary): the canvas reset

Each writes the figure as .pdf and .png and the numbers drawn as recovery_<state>_theme.csv, beside this file or into the
folder given. Without carry or reset: four pentagons in a row, carry and reset in each setting (pentagon_pair). A model with a
task missing is drawn as its markers and the sides between two tasks it has, with no fill."""
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))     # the style sheet
import paperstyle as ps  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

ps.use()          # the theme: font, sizes, axes in grey with no grid, no top or right spine
AVIT, CANVIT = "aViT-20k", "released CanViT-B"      # the style's model slots: aViT 0 (navy), the released CanViT-B 3 (coral)
HERE = Path(__file__).resolve().parent
OUTDIR = next((Path(a) for a in sys.argv[1:] if a not in ("carry", "reset")), HERE)     # where the figure is written
data = json.load(open(HERE / "graph_data.json"))
T, TEACHER_OF = data["tasks"], data["teacher_of"]
CANDIDATES = json.load(open(HERE / "best_candidates.json"))
CAP = T["davis"]["teachers"]["dinov3_vitb16"]["gflops"]
paired = sns.color_palette("Paired")
TASKS = ("davis", "ytvos", "mose", "ade_square", "nyu")
AXIS = {"davis": "DAVIS", "ytvos": "YT-VOS", "mose": "MOSE", "ade_square": "ADE20K", "nyu": "NYUv2"}
LABEL_AT = [(106, "center", "bottom"), (110, "left", "center"), (110, "left", "top"), (110, "right", "top"), (110, "right", "center")]
# (model as graph_data.json names it, name shown, colour, marker), the first drawn in front
# Ours on its three teachers in the bar graph's blue and purple families: DINOv3 the theme's navy, DINOv2 the deepened
# periwinkle, PE-Spatial plum; CanViT-B coral. Markers edged in their own colour (the style's white edge hid the small ones).
_F = ["#32519b", "#7f93cc", "#9d5988"]                  # aViT's teachers: DINOv3, DINOv2, PE-Spatial
# The first entry of each tuple is the key in graph_data.json; the second is the name drawn.
MODELS = [("aViT plain, DINOv3", "Ours, DINOv3", _F[0], "o"), ("aViT, DINOv2", "Ours, DINOv2", _F[1], "v"),
          ("aViT plain, PE-Spatial", "Ours, PE-Spatial", _F[2], "*"), ("CanViT-B", "CanViT-B", ps.colour(CANVIT), "D")]
# With the argument reset, the reset pentagons in the carry figure's layout; CARRY means "one state's two pentagons side
# by side".
STATE = "reset" if "reset" in sys.argv[1:] else "carry"
CARRY = "carry" in sys.argv[1:] or "reset" in sys.argv[1:]
SETTINGS = {"k16": "After 16 glimpses", "flops": "FLOPs matched to teacher"}
ms = lambda marker: 5.5 if marker == "*" else 3      # noqa: E731
CHOSEN = {}


def recovery(model, task, state, setting):
    d = T[task]
    t = d["teachers"][TEACHER_OF[model]]["value"]
    share = (lambda v: 100 * v / t) if d["higher_better"] else (lambda v: 100 * t / v)
    if d["video"]:
        pts = [x for x in CANDIDATES[model][task] if x["state"] == ("keep" if state == "carry" else "reset")]
    else:
        pts = CANDIDATES[model][task]
    if setting == "k16":
        pts = [x for x in pts if x.get("K", x.get("n")) == 16]
    else:
        pts = [x for x in pts if x["gflops"] <= CAP + 1e-9]
    if not pts:
        CHOSEN[(model, task, state, setting)] = ("", float("nan"), "no result yet")
        return None
    p = max(pts, key=lambda x: share(x["value"]))
    CHOSEN[(model, task, state, setting)] = (p.get("K", p.get("n")), p["gflops"],
                                             (p["policy"] + (" (fine-tuned)" if p["checkpoint"] == "fine-tuned" else "")) if "policy" in p else "U-IID")
    return share(p["value"])


angles = [2 * math.pi * i / len(TASKS) for i in range(len(TASKS))]
closed = angles + angles[:1]
RINGS = (20, 40, 60, 80, 100)


def pentagon(ax, state, setting, shift):
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 108)
    ax.grid(False)
    ax.spines["polar"].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks(angles)
    ax.set_xticklabels([])
    for a, t, (r, ha, va) in zip(angles, TASKS, LABEL_AT):
        ax.annotate(AXIS[t], xy=(a, r), xytext=(0, shift.get(t, 0)), textcoords="offset points", fontsize=10, ha=ha, va=va,
                    annotation_clip=False)
    for r in RINGS:
        ax.plot(closed, [r] * len(closed), color="0.88", lw=0.6, zorder=0)
    for a in angles:
        ax.plot([a, a], [0, 100], color="0.88", lw=0.6, zorder=0)
    mid = math.pi / len(TASKS)
    for r in RINGS[:-1]:
        ax.text(mid, r * math.cos(mid), str(r), fontsize=5.5, color="0.45", ha="center", va="center", zorder=1.5)
    ax.plot(closed, [100] * len(closed), color=ps.REFERENCE, ls=ps.REFERENCE_LS, lw=ps.LW)
    for i, (model, _, colour, marker) in enumerate(MODELS):
        r = [recovery(model, t, state, setting) for t in TASKS]
        z = 3 + len(MODELS) - i
        if None not in r:
            ax.plot(closed, r + r[:1], color=colour, marker=marker, markersize=ms(marker), mec=colour, lw=1.1, zorder=z)
            ax.fill(closed, r + r[:1], color=colour, alpha=0.08, zorder=2)
            continue
        for j in range(len(TASKS)):          # a model with tasks missing: its markers, and the sides between two tasks it has
            k = (j + 1) % len(TASKS)
            if r[j] is not None and r[k] is not None:
                ax.plot([angles[j], angles[k] if k else 2 * math.pi], [r[j], r[k]], color=colour, lw=1.1, zorder=z)
        have = [j for j in range(len(TASKS)) if r[j] is not None]
        ax.plot([angles[j] for j in have], [r[j] for j in have], ls="none", color=colour, marker=marker, markersize=ms(marker), mec=colour, zorder=z)
    if not CARRY:
        ax.text(-0.06, 1.03, state.capitalize(), transform=ax.transAxes, fontsize=13.5, ha="left", va="top")   # the empty upper left


if not CARRY:
    # layout in inches: square axes of side SQ; centres D apart within a setting, D2 apart between the two settings; within a setting the
    # names between the two pentagons (carry's YT-VOS, reset's NYUv2) sit at the same height, so one goes up and the other down
    SQ, D, D2, LEFT_C, LEG_H, GAP, TOP = 2.2, 2.8, 3.45, 1.72, 0.36, 0.08, 0.55
    centres = [LEFT_C, LEFT_C + D, LEFT_C + D + D2, LEFT_C + 2 * D + D2]
    W, H = centres[-1] + LEFT_C, LEG_H + GAP + SQ + TOP
    fig = plt.figure(figsize=(W, H))
    panels = [("carry", "k16", {"ytvos": 6.5}), ("reset", "k16", {"nyu": -13}), ("carry", "flops", {"ytvos": 6.5}), ("reset", "flops", {"nyu": -13})]
    for cx, (state, setting, shift) in zip(centres, panels):
        ax = fig.add_axes([(cx - SQ / 2) / W, (LEG_H + GAP) / H, SQ / W, SQ / H], projection="polar")
        pentagon(ax, state, setting, shift)
    for k, setting in enumerate(SETTINGS):
        x = (centres[2 * k] + centres[2 * k + 1]) / 2
        fig.text(x / W, (LEG_H + GAP + SQ + 0.24) / H, SETTINGS[setting], fontsize=13.5, ha="center", va="bottom")
    handles = [plt.Line2D([], [], color=c, marker=mk, markersize=ms(mk) * 1.4, mec=c, lw=1.4) for _, _, c, mk in MODELS]
    handles.append(plt.Line2D([], [], color="0.2", ls=":", lw=1.2))
    x0, x1 = 0.25 / W, 1 - 0.25 / W
    fig.legend(handles, [n for _, n, _, _ in MODELS] + ["Teacher (100%)"], loc="lower left", ncol=len(handles), mode="expand",
               frameon=False, fontsize=11, handlelength=2.4, bbox_to_anchor=(x0, 0.0, x1 - x0, LEG_H / H))
    OUT = "pair"
    fig.savefig(OUTDIR / "pentagon_pair.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUTDIR / "pentagon_pair.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

else:
    # the two carry pentagons, centres D apart; between them carry's YT-VOS goes up and carry's NYUv2 down; each setting's title over
    # its pentagon; a legend of two rows under them
    SQ, D, LEFT_C, LEG_H, GAP, TOP = 2.2, 3.0, 1.72, 0.5, 0.06, 0.62
    centres = [LEFT_C, LEFT_C + D]
    W, H = centres[-1] + LEFT_C, LEG_H + GAP + SQ + TOP
    fig = plt.figure(figsize=(W, H))
    for cx, setting, shift in zip(centres, SETTINGS, ({"ytvos": 6.5}, {"nyu": -13})):
        ax = fig.add_axes([(cx - SQ / 2) / W, (LEG_H + GAP) / H, SQ / W, SQ / H], projection="polar")
        pentagon(ax, STATE, setting, shift)
        fig.text(cx / W, (LEG_H + GAP + SQ + 0.24) / H, SETTINGS[setting], fontsize=13.5, ha="center", va="bottom")
    handles = [plt.Line2D([], [], color=c, marker=mk, markersize=ms(mk) * 1.4, mec=c, lw=1.4) for _, _, c, mk in MODELS]
    handles.append(plt.Line2D([], [], color=ps.REFERENCE, ls=ps.REFERENCE_LS, lw=ps.LW))
    x0, x1 = 0.2 / W, 1 - 0.2 / W
    fig.legend(handles, [n for _, n, _, _ in MODELS] + ["Teacher (100%)"], loc="lower left", ncol=3, mode="expand", frameon=False,
               fontsize=11, handlelength=2.4, bbox_to_anchor=(x0, 0.0, x1 - x0, LEG_H / H))
    OUT = STATE
    fig.savefig(OUTDIR / f"pentagon_{STATE}_theme.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUTDIR / f"pentagon_{STATE}_theme.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

with open(OUTDIR / f"recovery_{OUT}_theme.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["setting", "model", "state (video)"] + [AXIS[t] for t in TASKS] + [f"{AXIS[t]}: K or glimpses, GFLOPs, policy" for t in TASKS])
    for setting, title in SETTINGS.items():
        for model, name, _, _ in MODELS:
            for state in (STATE,) if CARRY else ("carry", "reset"):
                vals = [("" if v is None else f"{v:.1f}") for v in (recovery(model, t, state, setting) for t in TASKS)]
                w.writerow([title, name, state] + vals + ["{}, {:.0f}, {}".format(*CHOSEN[(model, t, state, setting)]) for t in TASKS])
print((OUTDIR / f"recovery_{OUT}_theme.csv").read_text())
