"""FLOPs of a handed-over model, part of the submission protocol: every model gets its compute measured, as every model
gets its scores. GFLOPs of one look and of one read, counted by torch.utils.flop_counter.FlopCounterMode on CPU with attention on the
plain-math backend (the fused CPU kernel counts 0). FLOPs = 2 x multiply-adds, as CanViT and DINOv3 count. The charts multiply: an image
after n glimpses costs n looks and one read, a frame after K looks K looks and one read.

A look's cost may depend on where it falls (a model computes only the tokens inside the scene, SUBMISSION.md section 2), so a look is
averaged per look policy: for each policy, COST_SEQUENCES fixed sequences of COST_LOOKS looks, each run with one read after the last,
give per look = (mean total - read) / COST_LOOKS. The read is measured on its own: one sequence run with a read after every look against
the same run with one read, (difference) / (COST_LOOKS - 1). Each table row is charged at its own policy's per-look cost
(cost_places, used by job/latency.py too).

Counted: every matrix product and convolution PyTorch dispatches. Not counted: custom CUDA or Triton kernels outside PyTorch's operators,
which is why SUBMISSION.md asks models to run attention through torch.nn.functional.scaled_dot_product_attention or plain products."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .. import policies
from .adapter import Adapter, takes_case

COST_LOOKS = 17           # looks per sequence
COST_SEQUENCES = 8        # sequences per look policy


def cost_places(adapter: Adapter, policy: str, index: int) -> torch.Tensor:
    """(1, COST_LOOKS, 2 or 3) looks of the policy's fixed sequence `index`, in what run() takes, on the CPU."""
    looks = box_cost_looks(policy, index) if policy in policies.BOXED else policies.sequence(policy, COST_LOOKS, "cost", "scene", index)
    size = adapter.reference_size() if adapter.native else None     # a native-aspect model's reference frame (Adapter.reference_size)
    return torch.as_tensor(adapter.places(looks[None], size), dtype=torch.float32 if adapter.window else torch.long)


def counted(fn):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode

    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as mode:
        out = fn()
    operators = {str(op): int(n) for op, n in mode.get_flop_counts().get("Global", {}).items()}
    return out, int(mode.get_total_flops()), operators


def parameter_count(model) -> int | None:
    """Parameters of every torch.nn.Module the loaded model holds (itself, its attributes, and theirs), each counted once."""
    seen_objects, seen_parameters, total, stack = set(), set(), 0, [model]
    while stack and len(seen_objects) < 100_000:
        item = stack.pop()
        if id(item) in seen_objects or isinstance(item, (str, bytes, int, float, bool, type, torch.Tensor)) or item is None:
            continue
        seen_objects.add(id(item))
        if isinstance(item, torch.nn.Module):
            for parameter in item.parameters():
                if id(parameter) not in seen_parameters:
                    seen_parameters.add(id(parameter))
                    total += parameter.numel()
        elif isinstance(item, (list, tuple, set)):
            stack.extend(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif hasattr(item, "__dict__"):
            stack.extend(vars(item).values())
    return total or None


@torch.no_grad()
def measure_run(adapter: Adapter) -> dict:
    """GFLOPs per read, and per look for every look policy (module docstring). The top-level per_look is R-IID's."""
    width, height = adapter.reference_size()      # the square scene, or a native-aspect model's 16:9 frame at its short side
    scene = torch.randint(0, 256, (1, 3, height, width), dtype=torch.uint8)

    def count(places, counts):
        return counted(lambda: adapter.model.run(scene, places, counts, state=None, return_canvas=False))

    first = cost_places(adapter, "R-IID", 0)
    _, every, _ = count(first, list(range(1, COST_LOOKS + 1)))
    _, last, operators = count(first, [COST_LOOKS])
    read = max((every - last) / (COST_LOOKS - 1), 0.0)
    by_policy = {}
    for policy in cost_policies():
        totals = [last if (policy, i) == ("R-IID", 0) else count(cost_places(adapter, policy, i), [COST_LOOKS])[1] for i in range(COST_SEQUENCES)]
        looks = [(t - read) / COST_LOOKS / 1e9 for t in totals]
        assert min(looks) > 0, "no FLOPs counted for a look: the model runs outside PyTorch's operators (see SUBMISSION.md, Compute)"
        by_policy[policy] = {"per_look": round(float(np.mean(looks)), 3), "read": round(read / 1e9, 3), "per_sequence": [round(v, 3) for v in looks]}
    by_policy.update(guided_costs(adapter, scene, first, read / 1e9, by_policy))
    by_policy.update(multi_costs(adapter, scene, read / 1e9))
    add_tracker(by_policy, "read", "gflops_per_frame")
    return {"per_look": by_policy["R-IID"]["per_look"], "read": round(read / 1e9, 3), "start": 0.0, "policies": by_policy,
            "method": f"per look policy, {COST_SEQUENCES} fixed sequences of {COST_LOOKS} looks with one read: (mean - read) / {COST_LOOKS}; "
                      f"read from one sequence with a read after every look against one read, / {COST_LOOKS - 1}",
            "operators_run": operators, "scene_px": adapter.scene_px, **({"scene_wh": [width, height]} if adapter.native else {}),
            "counter": "torch.utils.flop_counter.FlopCounterMode on CPU, math attention", "unit": "GFLOPs, 2 x multiply-adds"}


def guided_costs(adapter: Adapter, scene: torch.Tensor, places: torch.Tensor, read: float, by_policy: dict) -> dict:
    """A guided policy's look (policies.GUIDED, for a record with a look_guide): its looks fall on C2F's tiles, and every look after the
    first of an episode reads the canvas through the look_guide probe once. A frame of K looks (an image after n glimpses) then costs K
    looks, K - 1 probe reads and one read, which the charts' K x per_look + read gives with per_look = look + probe and read = read - probe."""
    guide = adapter.record.get("look_guide") or {}
    if not guide.get("probe"):
        return {}
    out = adapter.model.run(scene, places[:, :1], [1], state=None, return_canvas=True)
    grid = adapter.grid
    cells = out["canvas"][:, -1][:, -grid * grid:].float().view(1, grid, grid, -1)
    _, probe, _ = counted(lambda: adapter.guide_logits(cells))
    probe /= 1e9
    base = by_policy["C2F"]
    return {guide["policy"]: {"per_look": round(base["per_look"] + probe, 3), "read": round(read - probe, 3), "guide_probe": round(probe, 3),
                              "per_sequence": base["per_sequence"], "method": "C2F's look plus one read of the look_guide probe; the read less one"}}


def tracker_data() -> dict | None:
    """The box policies' tracker boxes (bench/items/boxes, tools/track_boxes.py), the first set's; None without any."""
    found = sorted((Path(__file__).resolve().parents[1] / "items" / "boxes").glob("*.json"))
    return json.loads(found[0].read_text()) if found else None


def cost_policies() -> tuple[str, ...]:
    """The look policies a look is counted for: the fixed ones (the prior's included), and the box policies where tracker boxes are at hand."""
    return policies.POLICIES + policies.PRIORS + (policies.BOXED if tracker_data() is not None else ())


def box_cost_looks(policy: str, index: int) -> np.ndarray:
    """(COST_LOOKS, 3) looks of a box policy on one frame of the tracker boxes, frame `index` of a fixed draw over the frames with a box:
    its looks fall where the policy puts them on real frames (box centres, Gaussians around boxes, uniform places)."""
    data = tracker_data()
    rng = policies.rng_for("cost", policies.seed_name(policy), index)
    videos = sorted(data["videos"])
    video = videos[int(rng.integers(len(videos)))]
    found = data["videos"][video]
    frames = [t for t in range(found["frames"]) if any(boxes[t] is not None for boxes in found["boxes"].values())]
    frame = frames[int(rng.integers(len(frames)))]
    return policies.box_looks(policy, COST_LOOKS, {int(o): boxes[frame] for o, boxes in found["boxes"].items()}, found["mover"], frame, "cost", video, index)


def add_tracker(by_policy: dict, read_key: str, tracker_key: str) -> None:
    """A box policy's frame also runs the tracker's detector once: its cost goes on the read, so a frame of K looks costs K of the policy's
    own looks (measured as every policy's), one read and the detector. read_key, tracker_key: GFLOPs here, milliseconds in job/latency.py."""
    data = tracker_data()
    for policy in policies.BOXED + policies.MULTI:
        if policy in by_policy and data is not None and data.get(tracker_key) is not None:
            entry = by_policy[policy]
            entry.update({read_key: round(entry[read_key] + data[tracker_key], 4), "tracker": data[tracker_key], "detector": data["detector"],
                          "looks_from": f"{COST_SEQUENCES} frames of the {data['task']} tracker boxes"})


def takes_token_sets(adapter: Adapter) -> bool:
    """Whether the model's entry takes the optional token-set arguments (run(..., case=...)) that the MULTI policies need."""
    return takes_case(adapter.model.run)


def multi_cost_places(adapter: Adapter, fixations: int, index: int, policy: str = "Obj-MF-Overlap") -> torch.Tensor:
    """(1, 1, fixations, 2) of a MULTI policy's look on frame `index` of a fixed draw over the tracker boxes' frames with a box."""
    data = tracker_data()
    rng = policies.rng_for("cost", policies.seed_name(policy), fixations, index)
    videos = sorted(data["videos"])
    video = videos[int(rng.integers(len(videos)))]
    found = data["videos"][video]
    frames = [t for t in range(found["frames"]) if any(boxes[t] is not None for boxes in found["boxes"].values())]
    frame = frames[int(rng.integers(len(frames)))]
    looks = policies.box_layout(fixations, {int(o): boxes[frame] for o, boxes in found["boxes"].items()}, frame, "cost", video, index,
                                policy=policy)
    return torch.as_tensor(adapter.places(looks[None]), dtype=torch.long)[:, None]


def multi_costs(adapter: Adapter, scene: torch.Tensor, read: float) -> dict:
    """A MULTI policy's look, per fixation: a look of F fixations (one token set, policies.MULTI_CASE) less the read, over F, on
    COST_SEQUENCES layouts of real frames for each F of 1, 2 and MAX_FIXATIONS (per_fixation_by_count). A frame of K fixations is charged
    each of its looks (policies.fixation_groups) at its own F, plus one read and the tracker (record.cost_of); per_look, the dearest F,
    is charged only where a look holds a count not measured here."""
    if tracker_data() is None or not takes_token_sets(adapter):
        return {}
    out = {}
    for policy in policies.MULTI:      # each on its own layouts: where the fixations fall decides how many tokens are inside the scene
        per = {}
        for f in sorted({1, 2, policies.MAX_FIXATIONS}):
            totals = [counted(lambda f=f, i=i: adapter.model.run(scene, multi_cost_places(adapter, f, i, policy), [1], state=None,
                                                                 return_canvas=False, case=policies.multi_case(policy)))[1] for i in range(COST_SEQUENCES)]
            per[f] = float(np.mean([(t / 1e9 - read) / f for t in totals]))
        out[policy] = {"per_look": round(max(per.values()), 3), "read": round(read, 3), "per_fixation_by_count": {str(f): round(v, 3) for f, v in per.items()},
                       "method": f"a look of F fixations ({policies.multi_case(policy)}) less the read, over F, F in {sorted(per)}; the dearest F"}
    return out


def measure(adapter: Adapter) -> dict:
    return measure_run(adapter)


def run(record: dict, folder: Path, out: Path, passes: int | None = None) -> dict:
    """flops.json: the model as its folder runs it (or at `passes` canvas updates a look). A model with still_passes (record.py) also
    gets flops_still.json, measured at that number: what a look costs on the still-image tasks."""
    adapter = Adapter(folder, record, "cpu")
    torch.set_num_threads(16)
    out.mkdir(parents=True, exist_ok=True)
    runs = [("flops.json", passes)] + ([("flops_still.json", int(record["still_passes"]))] if record.get("still_passes") and not passes else [])
    for name, count in runs:
        if count:
            adapter.set_passes(count)
        found = {"task": "flops", "model_id": record["model_id"], **measure(adapter), "params": parameter_count(adapter.model), "tokens": adapter.tokens}
        if count:
            found["passes"] = count
        (out / name).write_text(json.dumps(found, indent=1))
        print(f"flops {record['model_id']} ({name}): {found['per_look']} GFLOPs per look, {found['read']} per read, {found['params']} parameters", flush=True)
    return json.loads((out / "flops.json").read_text())
