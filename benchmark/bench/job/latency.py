"""Latency on this machine's GPU (bench latency), the time axis of the task graphs. A model is timed as its FLOPs are counted
(job/flops.py): per look policy, the mean over its fixed sequences of COST_LOOKS looks run with one read gives per look = (mean - read) /
COST_LOOKS, and the read is one sequence run with a read after every look against the same run with one read, / (COST_LOOKS - 1); time(n)
= n x look (of the row's policy) + read. The policies are those of the model's flops.json (beside latency.json in its results), each
timed as flops.py counts it: a guided policy as C2F's look plus the probe's read, a box policy on its own looks with the tracker's time on
the read, Obj-MF-Overlap per fixation from looks of 1, 2 and MAX_FIXATIONS fixations (the dearest charged). A model with still_passes (record.py)
is also timed at that number of canvas updates a look, in latency_still.json beside it, as flops_still.json is counted. DINOv3-B, the
teacher, is timed over one forward at the sizes the baseline rows name (flops.json one_pass: "DINOv3-B <h>x<w>", and "DINOv3-B ADE whole
<short>", the mean over the ADE20K validation images at that short side, each distinct input size timed once and weighted by its number
of images, bench/items/ade_val_sizes.json), under bfloat16 autocast.

Compiled code may differ only by model, look policy (strategy) and the number of fixations a look holds: everything else a look
changes at run time (where it falls, how many of its tokens lie in the scene, a token set's layout) runs through the same code. A
model whose looks keep one shape (the teacher, CanViT-B) is captured as a CUDA graph, which then serves every input of that shape. A
model whose looks take a token count that changes with where they fall (avit models: only the tokens inside the scene are
computed, so the tokens outside take no part in attention) cannot be: a CUDA graph fixes every shape, so it would be made for each
input or computed at the largest count. Its encoder, canvas update and read are compiled once with dynamic shapes instead
(torch.compile, Inductor, no CUDA graph; measure_dynamic), the token count a symbolic size, and each strategy's first input may
compile what it needs while every other input must run the same compiled code (torch.compiler stance fail_on_recompile: a recompile
stops the measurement). The kernels the compiled code launches and the eager steps between them (the look's token cut, counted on
the host from the looks given on the CPU, and a token set's layout) are all in the time.

For a model captured as a CUDA graph, the time is the GPU's: each call (one run() over n looks, its looks in order as the model takes
them, or the teacher's forward) is captured once as a CUDA graph and replayed, so Python's launching of kernels one by one, about half the eager time of both CanViT-B and
a 40-GFLOP foveated model at batch 1, is not counted; a deployment gets the same with CUDA graphs. run() must therefore be capturable
(SUBMISSION.md section 2): no copy to the CPU or read of a GPU value in Python (int(t), .item()) inside it. A copy of a CPU tensor to the
GPU is captured as the same copy without the host's wait (host_copies): the looks come on the CPU in pinned memory, and anything else
copied from the CPU goes through pinned memory kept as long as the graph. avit code that reads GPU values to drop the tokens
outside the scene runs with the same steps taking them from the host (tokens.capturable); the replay's output is checked against the
model's own eager output (replay_vs_eager_max_diff). The eager time of the first R-IID sequence is kept beside it (wall_clock). Each value
is the median of REPEATS calls (REPEATS_LONG for the COST_LOOKS-look calls), between CUDA events, after at least WARMUP calls and
WARMUP_SECONDS of them for the process's first measurement and WARMUP_LATER for the next ones (an idle GPU's clock rises over that time:
with ten calls of warm-up the same model measured 1.62 to 1.90 ms per look from one run to the next), on a GPU this process has to
itself."""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from .. import policies
from . import tokens
from .adapter import Adapter
from .flops import COST_LOOKS, COST_SEQUENCES, add_tracker, cost_places, cost_policies, multi_cost_places, takes_token_sets, tracker_data

WARMUP = 10
WARMUP_SECONDS = 2.0      # an idle GPU starts at a low clock and needs time, not a number of short calls, to reach its working clock
WARMUP_LATER = 0.5        # the next measurements follow at once, the clock already up
REPEATS = 200
REPEATS_LONG = 50         # a COST_LOOKS-look call is long, and replays of one graph spread by under 0.5%
_warmed = [False]
from .. import teachers as teacher_table

LABELS = {t.label: t for t in teacher_table.TEACHERS.values()}      # a one_pass name: "<teacher label> <h>x<w>"
SIZE = re.compile(r"^(" + "|".join(re.escape(label) for label in LABELS) + r") (\d+)x(\d+)$")
WHOLE = re.compile(r"^DINOv3-B ADE whole (\d+)$")
ADE_SIZES = Path(__file__).resolve().parents[1] / "items" / "ade_val_sizes.json"


def median_ms(fn, repeats: int = REPEATS) -> float:
    began, calls = time.perf_counter(), 0
    warm = WARMUP_LATER if _warmed[0] else WARMUP_SECONDS
    _warmed[0] = True
    while calls < WARMUP or time.perf_counter() - began < warm:
        fn()
        calls += 1
        if calls % 10 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return float(np.median(times))


def timed(fn, repeats: int = REPEATS) -> float:
    """Median milliseconds of fn() run eagerly (Python launching its kernels)."""
    return median_ms(fn, repeats)


@contextlib.contextmanager
def host_copies(kept: list):
    """Inside (a call's warm-up and capture): a copy of a CPU tensor to the GPU through torch.Tensor.to, torch.as_tensor or torch.tensor
    is made with non_blocking=True, the same copy on the GPU without the host's wait, which a CUDA graph cannot hold (a blocking copy
    synchronises the stream). The looks are given in pinned memory and copied from there; any other CPU tensor (a constant a model keeps
    on the CPU, a table it makes on the host from the looks) is first copied to pinned memory, appended to kept, which the caller holds
    as long as it replays the graph: a replay repeats the captured call, its inputs and all."""
    plain_to, plain_as_tensor, plain_tensor = torch.Tensor.to, torch.as_tensor, torch.tensor

    def on_gpu(device) -> bool:
        return device is not None and torch.device(device).type == "cuda"

    def to(self, *args, **kwargs):
        if self.device.type != "cpu":
            return plain_to(self, *args, **kwargs)
        device, dtype, _, memory_format = torch._C._nn._parse_to(*args, **kwargs)
        if not on_gpu(device):
            return plain_to(self, *args, **kwargs)
        source = self
        if not source.is_pinned():
            kept.append(source.pin_memory())
            source = kept[-1]
        return plain_to(source, device=device, dtype=dtype, non_blocking=True, memory_format=memory_format or torch.preserve_format)

    def as_tensor(data, dtype=None, device=None):
        if on_gpu(device) and not (torch.is_tensor(data) and data.device.type == "cuda"):
            return to(plain_as_tensor(data, dtype=dtype), device)
        return plain_as_tensor(data, dtype=dtype, device=device)

    def tensor(data, *args, device=None, **kwargs):
        if on_gpu(device):
            return to(plain_tensor(data, *args, **kwargs), device)
        return plain_tensor(data, *args, device=device, **kwargs)

    torch.Tensor.to, torch.as_tensor, torch.tensor = to, as_tensor, tensor
    try:
        yield kept
    finally:
        torch.Tensor.to, torch.as_tensor, torch.tensor = plain_to, plain_as_tensor, plain_tensor


def captured(fn, repeats: int = REPEATS):
    """fn() captured as a CUDA graph: (median milliseconds of a replay, fn's output as the replay leaves it). Warm-up runs on a side
    stream first, as torch.cuda.graph asks; both under host_copies, whose pinned copies live as long as the graph."""
    kept = []
    with host_copies(kept):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = fn()
    return median_ms(graph.replay, repeats), output


def frozen(obj, seen=None, depth=0) -> None:
    """requires_grad off for every torch.nn.Module reachable from obj (itself, its attributes and theirs), so autocast keeps no cached
    weight casts across the capture."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 3:
        return
    seen.add(id(obj))
    if isinstance(obj, torch.nn.Module):
        obj.requires_grad_(False)
        return
    for value in getattr(obj, "__dict__", {}).values():
        frozen(value, seen, depth + 1)


def flops_policies(out: Path, still: bool) -> set[str] | None:
    """The look policies of the model's FLOPs measurement (flops.json, or flops_still.json for the still-image passes), whose set the
    latency measures; None without one (then every policy flops.py would count now)."""
    path = out.parent.parent / "flops" / ("flops_still.json" if still else "flops.json")
    return set(json.loads(path.read_text()).get("policies") or {}) if path.exists() else None


@torch.no_grad()
def measure_run(adapter: Adapter, wanted: set[str] | None = None) -> dict:
    """GPU milliseconds per read, and per look for each look policy of wanted (flops_policies; None: all that flops.py counts)."""
    width, height = adapter.reference_size()      # the square scene, or a native-aspect model's 16:9 frame at its short side
    scene = torch.randint(0, 256, (1, 3, height, width), dtype=torch.uint8, device=adapter.device)
    frozen(adapter.model)
    variable = variable_shape_model(adapter)
    if variable is not None:      # looks whose shape changes with where they fall: compiled once with dynamic shapes, no CUDA graph
        return measure_dynamic(adapter, variable, scene, wanted)
    want = lambda policy: wanted is None or policy in wanted
    guide = adapter.record.get("look_guide") or {}
    multi = tracker_data() is not None and takes_token_sets(adapter) and any(want(p) for p in policies.MULTI)

    def call(places, counts, **token_sets):
        return lambda: adapter.model.run(scene, places, counts, state=None, return_canvas=False, **token_sets)

    def looks(policy, index):       # on the CPU as every job gives them, pinned as host_copies takes them
        return cost_places(adapter, policy, index).pin_memory()

    first = looks("R-IID", 0)
    every, last = call(first, list(range(1, COST_LOOKS + 1))), call(first, [COST_LOOKS])
    eager_every, eager_last = timed(every, REPEATS_LONG), timed(last, REPEATS_LONG)
    eager_read = max((eager_every - eager_last) / (COST_LOOKS - 1), 0.0)
    found = {"wall_clock": {"per_look_ms": round((eager_last - eager_read) / COST_LOOKS, 4), "read_ms": round(eager_read, 4),
                            "method": f"R-IID's first sequence run eagerly, median of {REPEATS_LONG} calls"}}
    expected = last()["features"].float()        # the model's own code, eagerly
    multi_first = multi_cost_places(adapter, policies.MAX_FIXATIONS, 0).pin_memory() if multi else None
    expected_multi = call(multi_first, [1], case=policies.MULTI_CASE)()["features"].float() if multi else None
    with tokens.capturable(adapter) as aids:
        try:        # last: a failed capture can leave the CUDA context unusable
            every_ms, _ = captured(every, REPEATS_LONG)
            last_ms, output = captured(last, REPEATS_LONG)
            differs = float((output["features"].float() - expected).abs().max())
            read = max((every_ms - last_ms) / (COST_LOOKS - 1), 0.0)
            by_policy = {}
            for policy in cost_policies():
                if not want(policy):
                    continue
                totals = [last_ms if (policy, i) == ("R-IID", 0) else captured(call(looks(policy, i), [COST_LOOKS]), REPEATS_LONG)[0] for i in range(COST_SEQUENCES)]
                per = [(t - read) / COST_LOOKS for t in totals]
                by_policy[policy] = {"per_look_ms": round(float(np.mean(per)), 4), "read_ms": round(read, 4), "per_sequence_ms": [round(v, 4) for v in per]}
            if guide.get("probe") and want(guide["policy"]):     # as flops.guided_costs: C2F's look plus one read of the probe and its entropy; the read less one
                grid = adapter.grid
                cells = adapter.model.run(scene, first[:, :1], [1], state=None, return_canvas=True)["canvas"][:, -1][:, -grid * grid:].float().view(1, grid, grid, -1)
                adapter.guide_logits(cells)      # loads the probe before the capture
                probe_ms, _ = captured(lambda: policies.predictive_entropy(adapter.guide_logits(cells)), REPEATS)
                base = by_policy["C2F"]
                by_policy[guide["policy"]] = {"per_look_ms": round(base["per_look_ms"] + probe_ms, 4), "read_ms": round(read - probe_ms, 4), "guide_probe_ms": round(probe_ms, 4),
                                              "per_sequence_ms": base["per_sequence_ms"]}
            if multi:
                by_policy.update(multi_times(adapter, call, read, multi_first, expected_multi, want))
            add_tracker(by_policy, "read_ms", "ms_per_frame")      # the tracker timed by tools/track_boxes.py on this machine
        except Exception as error:      # noqa: BLE001 - any failure to capture is reported as such
            found["capture_error"] = f"{type(error).__name__}: {str(error).splitlines()[0]}"
            return found
    missing = sorted((wanted or set()) - set(by_policy))
    return {"per_look_ms": (by_policy.get("R-IID") or {}).get("per_look_ms"), "read_ms": round(read, 4), "policies": by_policy, "replay_vs_eager_max_diff": differs,
            "method": f"GPU time at batch 1, each call captured as a CUDA graph: per look policy, {COST_SEQUENCES} fixed sequences of {COST_LOOKS} looks "
                      f"with one read, (mean - read) / {COST_LOOKS}; read from one sequence with a read after every look against one read, / {COST_LOOKS - 1}; "
                      f"median of {REPEATS_LONG} replays per call",
            **({"capture_aids": aids} if aids else {}), **({"policies_not_timed": missing} if missing else {}), **found}


DYNAMIC_METHOD = ("torch.compile (Inductor) with dynamic shapes, no CUDA graph: the encoder, canvas update and read compiled once, the "
                  "look's token count a symbolic size; each strategy's first input may compile, every other input runs the same compiled code "
                  "(a recompile stops the measurement); only the tokens inside the scene computed")


def variable_shape_model(adapter: Adapter):
    """The avit Model behind the adapter, whose looks take a token count that changes with where they fall (its encoder holds
    the tokens inside the scene only), or None for a model whose looks keep one shape."""
    if isinstance(adapter.model, tokens.TokenCut):
        return adapter.model.glimpser.model
    model = tokens.avit_model(adapter.model) or tokens.glimpser_model(adapter.model)
    if model is None or not hasattr(model, "m"):
        return None
    encoder = getattr(model, "enc", None) or getattr(model.glimpser, "encoder", None)
    return model if encoder is not None else None


@contextlib.contextmanager
def compiled_dynamic(model):
    """Inside: the model's encoder (every glimpser's, the token sets' included), canvas update and read compiled with dynamic shapes
    (torch.compile, Inductor's default mode: no CUDA graph); the model's own methods again after."""
    import torch._dynamo

    import torch._dynamo.config as dynamo_config

    encoder = getattr(model, "enc", None) or model.glimpser.encoder
    undo = []

    def put(obj, name):
        undo.append((obj, name, name in vars(obj), vars(obj).get(name)))
        setattr(obj, name, torch.compile(getattr(obj, name), dynamic=True))

    # The benchmark's token cut (tokens.ValidGlimpser) sets the backbone's per-token tables (its RoPE rows, ...) to the kept tokens'
    # rows before each look: module buffers and parameters take symbolic sizes too, else each token count compiles anew (with the
    # parameters' shapes fixed, a model whose tables count as parameters compiled once per count; the times are the same either way).
    # A frame that reaches the recompile limit raises instead of running eagerly from then on.
    settings = {"force_nn_module_property_static_shapes": False, "force_parameter_static_shapes": False, "fail_on_recompile_limit_hit": True}
    before = {key: getattr(dynamo_config, key) for key in settings}
    for key, value in settings.items():
        setattr(dynamo_config, key, value)
    torch._dynamo.reset()
    put(encoder, "forward")
    for name in ("glimpse", "predict", "predict_cls"):
        if hasattr(model.m, name):
            put(model.m, name)
    sets = getattr(model, "token_glimpser", None)
    if isinstance(sets, tokens.HostTokenSets):      # the token sets' tokens and geometry (tokens.device_tokens)
        put(sets, "make")
    COMPILED[0] = len(undo)
    try:
        yield
    finally:
        for key, value in before.items():
            setattr(dynamo_config, key, value)
        torch.compiler.set_stance("default")
        for obj, name, own, value in reversed(undo):
            if own:
                setattr(obj, name, value)
            else:
                delattr(obj, name)


COMPILED = [0]      # how many functions compiled_dynamic compiles: the most graphs one strategy's first call may add


def compiled_graphs() -> int:
    import torch._dynamo.utils

    return int(torch._dynamo.utils.counters["stats"]["unique_graphs"])


def strategy_times(calls: list, repeats: int, graphs: dict, key: str) -> list[float]:
    """Median milliseconds of each call of one strategy (a look policy, or a token-set policy at one number of fixations a look). The
    first call may compile what the strategy needs (graphs[key]: how many graphs it added); every other call must run the same
    compiled code, a recompile raising (torch.compiler stance fail_on_recompile)."""
    torch.compiler.set_stance("default")
    before = compiled_graphs()
    calls[0]()
    torch.cuda.synchronize()
    graphs[key] = compiled_graphs() - before
    if graphs[key] > COMPILED[0]:      # more graphs than compiled functions: some were specialised to the call's own looks
        raise RuntimeError(f"{key}: its first call compiled {graphs[key]} graphs for {COMPILED[0]} compiled functions, so some were "
                           "specialised to that call's looks")
    torch.compiler.set_stance("fail_on_recompile")
    try:
        return [timed(call, repeats) for call in calls]
    finally:
        torch.compiler.set_stance("default")


def token_sets_exact(adapter: Adapter, model, scene: torch.Tensor, want) -> dict:
    """tokens.device_tokens against the package's own tokensets.tokens on every layout the token-set policies are timed on: tokens,
    geometry and positions must be equal (the tokens are integers). Raises otherwise; returns the number of layouts checked per policy."""
    glimpser = model.token_glimpser
    sets_module = glimpser.sets
    checked = {}
    for policy in policies.MULTI:
        if not want(policy):
            continue
        n = 0
        for f in sorted({1, 2, policies.MAX_FIXATIONS}):
            for i in range(COST_SEQUENCES):
                layouts = model.layouts(multi_cost_places(adapter, f, i, policy), policies.multi_case(policy))[0]
                ref = sets_module.tokens(scene, layouts)
                got = glimpser.tokens(scene, layouts)
                same = torch.equal(got[0], ref[0]) and all(torch.equal(got[1][k], ref[1][k]) for k in ref[1]) and torch.equal(got[2], ref[2]) and torch.equal(got[3], ref[3])
                if not same:
                    raise RuntimeError(f"{policy} F={f} layout {i}: the device's token-set tokens differ from the package's")
                n += 1
        checked[policy] = n
    return checked


def measure_dynamic(adapter: Adapter, model, scene: torch.Tensor, wanted: set[str] | None) -> dict:
    """measure_run for a model whose looks change shape (variable_shape_model): the same calls (COST_SEQUENCES sequences of COST_LOOKS
    looks per look policy; the read from R-IID's first sequence with a read after every look against one read; each token-set policy
    per number of fixations a look on its COST_SEQUENCES layouts), timed through the code compiled once (compiled_dynamic), each
    call's median over REPEATS_LONG (sequences) or REPEATS (token-set looks) calls. Each strategy's first call is checked against the
    model's own eager output (eager_vs_compiled_max_rel)."""
    want = lambda policy: wanted is None or policy in wanted
    multi = tracker_data() is not None and takes_token_sets(adapter) and any(want(p) for p in policies.MULTI)

    def call(places, counts, **token_sets):
        return lambda: adapter.model.run(scene, places, counts, state=None, return_canvas=False, **token_sets)

    def looks(policy, index):
        return cost_places(adapter, policy, index).pin_memory()

    first = looks("R-IID", 0)
    every, last = call(first, list(range(1, COST_LOOKS + 1))), call(first, [COST_LOOKS])
    groups = {policy: [call(looks(policy, i), [COST_LOOKS]) for i in range(COST_SEQUENCES)] for policy in cost_policies() if want(policy)}
    groups["R-IID"] = [last, every] + [call(looks("R-IID", i), [COST_LOOKS]) for i in range(1, COST_SEQUENCES)]   # the read's two calls first
    if multi:
        for policy in policies.MULTI:
            if want(policy):
                for f in sorted({1, 2, policies.MAX_FIXATIONS}):
                    groups[f"{policy} F={f}"] = [call(multi_cost_places(adapter, f, i, policy).pin_memory(), [1], case=policies.multi_case(policy))
                                                 for i in range(COST_SEQUENCES)]
    reference = {key: fns[0]()["features"].float() for key, fns in groups.items()}      # the model's own code, eagerly
    eager_every, eager_last = timed(every, REPEATS_LONG), timed(last, REPEATS_LONG)
    eager_read = max((eager_every - eager_last) / (COST_LOOKS - 1), 0.0)
    with tokens.capturable(adapter) as aids:      # counts on the host; a token set's tokens on the device from its packed layout
        exact = token_sets_exact(adapter, model, scene, want) if multi else {}
        graphs, times, rel = {}, {}, {}
        with compiled_dynamic(model):
            for key, fns in groups.items():
                times[key] = strategy_times(fns, REPEATS_LONG if " F=" not in key else REPEATS, graphs, key)
                got = fns[0]()["features"].float()
                rel[key] = float((got - reference[key]).abs().max() / reference[key].abs().max())
    last_ms, every_ms = times["R-IID"][0], times["R-IID"][1]
    read = max((every_ms - last_ms) / (COST_LOOKS - 1), 0.0)
    by_policy = {}
    for policy in cost_policies():
        if want(policy):
            totals = [last_ms] + times["R-IID"][2:] if policy == "R-IID" else times[policy]
            per = [(t - read) / COST_LOOKS for t in totals]
            by_policy[policy] = {"per_look_ms": round(float(np.mean(per)), 4), "read_ms": round(read, 4), "per_sequence_ms": [round(v, 4) for v in per]}
    for policy in policies.MULTI if multi else ():
        if not want(policy):
            continue
        per = {f: float(np.mean([(t - read) / f for t in times[f"{policy} F={f}"]])) for f in sorted({1, 2, policies.MAX_FIXATIONS})}
        by_policy[policy] = {"per_look_ms": round(max(per.values()), 4), "read_ms": round(read, 4), "per_fixation_by_count": {str(f): round(v, 4) for f, v in per.items()},
                             "method": f"a look of F fixations ({policies.multi_case(policy)}) less the read, over F, F in {sorted(per)}; the dearest F; "
                                       f"median of {REPEATS} calls per look"}
    add_tracker(by_policy, "read_ms", "ms_per_frame")
    missing = sorted((wanted or set()) - set(by_policy))
    return {"per_look_ms": (by_policy.get("R-IID") or {}).get("per_look_ms"), "read_ms": round(read, 4), "policies": by_policy,
            "method": f"{DYNAMIC_METHOD}; per look policy, {COST_SEQUENCES} fixed sequences of {COST_LOOKS} looks with one read, (mean - read) / "
                      f"{COST_LOOKS}; read from one sequence with a read after every look against one read, / {COST_LOOKS - 1}; median of "
                      f"{REPEATS_LONG} calls per sequence, between CUDA events",
            "compiled": {"graphs_by_strategy": graphs, "graphs": sum(graphs.values()), "recompiles": 0,
                         "eager_vs_compiled_max_rel": {k: round(v, 6) for k, v in rel.items()},
                         **({"token_sets_device_vs_package": exact} if exact else {})},
            "wall_clock": {"per_look_ms": round((eager_last - eager_read) / COST_LOOKS, 4), "read_ms": round(eager_read, 4),
                           "method": f"R-IID's first sequence run eagerly, median of {REPEATS_LONG} calls"},
            **({"capture_aids": aids} if aids else {}), **({"policies_not_timed": missing} if missing else {})}


def multi_times(adapter: Adapter, call, read: float, first: torch.Tensor, expected: torch.Tensor, want=lambda policy: True) -> dict:
    """As flops.multi_costs: a MULTI policy's look, per fixation, is a look of F fixations (one token set, policies.MULTI_CASE) less the
    read, over F, on COST_SEQUENCES layouts of real frames for each F of 1, 2 and MAX_FIXATIONS, each look charged at its own F
    (record.cost_of; per_look_ms, the dearest F, where a look holds a count not timed here); each wanted policy on its own layouts. Each look is one call, timed over REPEATS replays. first, expected: Obj-MF-Overlap's first look of
    MAX_FIXATIONS fixations and its eager output, against which its replay is checked."""
    out = {}
    for policy in policies.MULTI:
        if not want(policy):
            continue
        per, differs = {}, None
        for f in sorted({1, 2, policies.MAX_FIXATIONS}):
            totals = []
            for i in range(COST_SEQUENCES):
                reuse = policy == "Obj-MF-Overlap" and (f, i) == (policies.MAX_FIXATIONS, 0)
                places = first if reuse else multi_cost_places(adapter, f, i, policy).pin_memory()
                ms, output = captured(call(places, [1], case=policies.multi_case(policy)), REPEATS)
                totals.append(ms)
                if reuse:
                    differs = float((output["features"].float() - expected).abs().max())
            per[f] = float(np.mean([(t - read) / f for t in totals]))
        out[policy] = {"per_look_ms": round(max(per.values()), 4), "read_ms": round(read, 4), "per_fixation_by_count": {str(f): round(v, 4) for f, v in per.items()},
                       **({"replay_vs_eager_max_diff": differs} if differs is not None else {}),
                       "method": f"a look of F fixations ({policies.multi_case(policy)}) less the read, over F, F in {sorted(per)}; the dearest F; median of {REPEATS} replays per look"}
    return out


def ade_whole_inputs(short: int) -> dict[tuple[int, int], int]:
    """(H, W) -> number of images: DINOv3-B's input for each ADE20K validation image in the whole-image rows at this short side, as
    tools/canvit_paper_ade.py makes it (short side to `short`, aspect kept, both sides rounded to a multiple of 16 px), from the image
    sizes in bench/items/ade_val_sizes.json."""
    found: dict[tuple[int, int], int] = {}
    for width, height, images in json.loads(ADE_SIZES.read_text())["sizes"]:
        scale = short / min(width, height)
        key = (max(16, int(round(height * scale / 16)) * 16), max(16, int(round(width * scale / 16)) * 16))
        found[key] = found.get(key, 0) + images
    return found


def teacher_inputs(name: str) -> dict[tuple[int, int], int] | None:
    """(H, W) -> weight of the inputs a one_pass name stands for: one size ("<teacher label> <h>x<w>", any teacher of bench/teachers.py),
    or the ADE20K whole-image mean ("DINOv3-B ADE whole <short>"); None for any other name (SAM 2.1's)."""
    size, whole = SIZE.match(name), WHOLE.match(name)
    if size:
        return {(int(size.group(2)), int(size.group(3))): 1}
    return ade_whole_inputs(int(whole.group(1))) if whole else None


def teacher_label(name: str) -> str | None:
    """The teacher label a one_pass name times (teacher_inputs), else None."""
    size = SIZE.match(name)
    return size.group(1) if size else ("DINOv3-B" if WHOLE.match(name) else None)


def load_teacher_for(label: str, device: str):
    """The teacher of a label, as the jobs load it (bench/job/teacher.py), frozen."""
    spec = LABELS[label]
    if spec.id == "dinov3_vitb16":
        from canvit_pytorch.teacher import TEACHER_REPO, load_teacher

        return load_teacher(TEACHER_REPO, torch.device(device))
    from .teacher import load

    return load(spec, device)


def measure_teacher(names: list[str], device: str) -> tuple[dict, dict, dict]:
    """GPU time and eager time of a teacher's one forward for each name (teacher_inputs: DINOv3-B, PE-Spatial-B or DINOv2-B at a size, as
    the jobs call each), each distinct input size of a teacher timed once; a name of several sizes gets their mean weighted by the number of
    images of each. Also returns the sizes behind each ADE20K mean."""
    loaded: dict[str, object] = {}
    times: dict[tuple[str, int, int], tuple[float, float]] = {}

    def time_at(label: str, height: int, width: int) -> tuple[float, float]:
        if label not in loaded:
            loaded[label] = load_teacher_for(label, device)
            frozen(loaded[label])
        teacher = loaded[label]
        if (label, height, width) not in times:
            image = torch.randn(1, 3, height, width, device=device)
            def forward(image=image):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return teacher(image)
            times[label, height, width] = (captured(forward)[0], timed(forward))
        return times[label, height, width]

    found, wall, detail = {}, {}, {}
    for name in names:
        inputs = teacher_inputs(name)
        if not inputs:
            continue
        label = teacher_label(name)
        total = sum(inputs.values())
        for column, out in ((0, found), (1, wall)):
            out[name] = round(sum(time_at(label, h, w)[column] * n for (h, w), n in inputs.items()) / total, 4)
        if len(inputs) > 1:
            detail[name] = {"images": total, "inputs": {f"{h}x{w}": {"images": n, "ms": round(times[label, h, w][0], 4), "eager_ms": round(times[label, h, w][1], 4)}
                                                        for (h, w), n in sorted(inputs.items(), key=lambda item: -item[1])}}
    return found, wall, detail


def device_name() -> dict:
    return {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "batch": 1}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", help="the model's record (model.json); without it only the teacher is timed")
    parser.add_argument("--model-folder", default="")
    parser.add_argument("--out", help="the model's latency.json (latency_still.json goes beside it for a model with still_passes)")
    parser.add_argument("--teacher", default="", help="comma-separated one_pass names of flops.json to time DINOv3-B at")
    parser.add_argument("--teacher-out", help="where the teacher's latencies go (latency_baselines.json)")
    parser.add_argument("--policies", default="", help="comma-separated look policies to time alone, added to the model's latency.json")
    parser.add_argument("--still-policies", default="", help="with --policies: the policies of the still-image passes (latency_still.json)")
    args = parser.parse_args(argv)
    assert torch.cuda.is_available(), "bench latency needs this machine's CUDA GPU"
    if args.record:
        record = json.loads(Path(args.record).read_text())
        adapter = Adapter(Path(args.model_folder), record, "cuda")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        # As flops.run: latency.json as the folder runs, and for a model with still_passes latency_still.json at that number of passes.
        runs = [("latency.json", None)] + ([("latency_still.json", int(record["still_passes"]))] if record.get("still_passes") else [])
        only = {p for p in args.policies.split(",") if p}
        still_only = {p for p in args.still_policies.split(",") if p}
        if only and not still_only and only <= set(policies.BOXED + policies.MULTI):      # box policies are video policies: no still passes
            runs = runs[:1]
        for name, passes in runs:
            if passes:
                adapter.set_passes(passes)
            wanted = (still_only or only) if passes else only
            found = {"model_id": record["model_id"], **measure_run(adapter, wanted or flops_policies(out, bool(passes))), **device_name(),
                     "scene_px": adapter.scene_px, "tokens": adapter.tokens, **({"passes": passes} if passes else {})}
            if wanted and out.with_name(name).exists() and "capture_error" not in found:      # added to the policies timed before
                kept = json.loads(out.with_name(name).read_text())
                kept.setdefault("policies", {}).update(found["policies"])
                kept["policies_added_alone"] = sorted(set(kept.get("policies_added_alone", [])) | set(found["policies"]))
                found = kept
            out.with_name(name).write_text(json.dumps(found, indent=1))
            if "capture_error" in found:
                print(f"latency {record['model_id']} ({name}): run() could not be captured as a CUDA graph ({found['capture_error']}), so it has no GPU "
                      f"time and stays out of the latency graphs; eager {found['wall_clock']['per_look_ms']} ms per look. SUBMISSION.md section 2 says "
                      "what run() must avoid", flush=True)
                return 1
            print(f"latency {record['model_id']} ({name}): {'compiled once, dynamic shapes' if 'compiled' in found else 'CUDA graph'}, "
                  f"{found['per_look_ms']} ms per look, {found['read_ms']} ms per read on "
                  f"{found['device']} (eager {found['wall_clock']['per_look_ms']} and {found['wall_clock']['read_ms']}); policies "
                  f"{', '.join(found['policies'])}" + (f"; not timed: {', '.join(found['policies_not_timed'])}" if found.get("policies_not_timed") else ""), flush=True)
    if args.teacher:
        gpu, wall, detail = measure_teacher(args.teacher.split(","), "cuda")
        found = {"one_pass": gpu, **device_name(),
                 "method": f"GPU time: one forward at batch 1 under bfloat16 autocast, captured as a CUDA graph, median of {REPEATS} replays after "
                           f"{WARMUP_SECONDS:g} s of warm-up replays; an ADE20K whole-image row is the mean over the validation images of the time "
                           "at each image's input size (ade_whole)",
                 "wall_clock": {"one_pass": wall, "method": "the same forward run eagerly"},
                 **({"ade_whole": {**detail, "sizes_from": "bench/items/ade_val_sizes.json"}} if detail else {})}
        Path(args.teacher_out).write_text(json.dumps(found, indent=1))
        print(f"teacher latency: {found['one_pass']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
