"""bench latency on the Jetson Nano (Python 3.6, TensorRT 8.2): build a TensorRT engine from an ONNX graph.

usage: build_engine.py <onnx> <engine> [--shape NAME:MIN,OPT,MAX ...] [--workspace MB] [--tactics CUBLAS] [--cache FILE] [--plugin LIB]
       build_engine.py <onnx> <engine with {}> --each "NAME:DIMS;..." --values N1,N2,... [...]: one engine per N, the graph parsed once,
       each input NAME given the one-point profile DIMS with {} replaced by N (dims joined by x, e.g. "nsel:{};features:1x{}x768"),
       written to the engine path with {} replaced by N.

--shape NAME:MIN,OPT,MAX: an optimisation profile for a dynamic input, each a dims list joined by x (nsel:74,74,74 builds the look
of a model that computes only the tokens inside the scene at exactly 74 tokens). The engines are float32: the Nano's TensorRT runs
these transformers as one fused (Myelin) node that stays float32 under the FP16 flag, so FP16 does not speed a look up there.
--fp16 and --pin REGEX (layers kept float32 in an FP16 engine) remain for trials."""
import argparse, re, sys, time
import tensorrt as trt

ap = argparse.ArgumentParser()
ap.add_argument("onnx"); ap.add_argument("engine")
ap.add_argument("--fp16", action="store_true")
ap.add_argument("--pin", nargs="*", default=[])
ap.add_argument("--shape", nargs="*", default=[])
ap.add_argument("--tactics", default=None, help="tactic sources to keep, comma separated from CUBLAS,CUBLAS_LT,CUDNN (none: TensorRT kernels only)")
ap.add_argument("--cache", default=None, help="a timing cache file to load and update (shared by the engines of one graph and precision)")
ap.add_argument("--static", nargs="*", default=[], help="NAME:DIMS: fix a dynamic input's shape in the network (e.g. nsel:74)")
ap.add_argument("--workspace", type=int, default=1024)
ap.add_argument("--plugin", default=None, help="a plugin library to load first (libfieldintegral.so)")
ap.add_argument("--each", default=None, help="NAME:DIMS;...: the inputs' one-point profiles, {} standing for each of --values")
ap.add_argument("--values", default="", help="N1,N2,...: one engine per value")
ap.add_argument("--verbose", action="store_true", help="TensorRT's INFO messages too")
a = ap.parse_args()
if a.plugin:
    import ctypes
    ctypes.CDLL(a.plugin)

import glob
import os


def evict(path):
    """Drops a file's pages from the page cache (posix_fadvise, no root needed). On the Jetson the GPU allocates from the same memory,
    and the CUDA driver counts cached pages as taken: a written engine (about 800 MB) left in the cache made builds fail for want of
    device memory."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


for old in glob.glob("*.onnx") + glob.glob("engines/*.plan") + glob.glob("cases/*"):
    evict(old)
logger = trt.Logger(trt.Logger.INFO if a.verbose else trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)
t0 = time.time()
if not parser.parse_from_file(a.onnx):
    for i in range(parser.num_errors):
        print("PARSE ERROR:", parser.get_error(i))
    sys.exit(1)
print("parsed %s: %d layers, %d inputs, %d outputs (%.0f s)" % (a.onnx, network.num_layers, network.num_inputs, network.num_outputs, time.time() - t0), flush=True)
evict(a.onnx)
for i in range(network.num_inputs):
    t = network.get_input(i); print("  input", t.name, t.shape, t.dtype)
for i in range(network.num_outputs):
    t = network.get_output(i); print("  output", t.name, t.shape, t.dtype)

for spec in a.static:
    name, dims = spec.split(":")
    for i in range(network.num_inputs):
        if network.get_input(i).name == name:
            network.get_input(i).shape = tuple(int(d) for d in dims.split("x"))
            print("  static", name, network.get_input(i).shape)
config = builder.create_builder_config()
config.max_workspace_size = a.workspace << 20
config.clear_flag(trt.BuilderFlag.TF32)
mask = None
if a.tactics is not None:
    mask = 0
    for t in [t for t in a.tactics.split(",") if t and t != "none"]:
        mask |= 1 << int(getattr(trt.TacticSource, t))
    config.set_tactic_sources(mask)
    print("tactic sources", a.tactics, mask)
if a.fp16:
    config.set_flag(trt.BuilderFlag.FP16)
pinned = 0
if a.pin:
    pats = [re.compile(p) for p in a.pin]
    floats = (trt.float32, trt.float16)
    for i in range(network.num_layers):
        L = network.get_layer(i)
        if not any(p.search(L.name) for p in pats):
            continue
        if L.type == trt.LayerType.CONSTANT:
            continue
        outs = [L.get_output(j) for j in range(L.num_outputs)]
        if any(o.is_shape_tensor for o in outs) or not any(o.dtype in floats for o in outs):
            continue                   # index and shape computations stay as they are (int32)
        ins = [L.get_input(j) for j in range(L.num_inputs) if L.get_input(j) is not None]
        if all(t.dtype in floats for t in ins):    # a cast from int32 takes no precision, only its output type
            L.precision = trt.float32
        for j, o in enumerate(outs):
            if o.dtype in floats:
                L.set_output_type(j, trt.float32)
        pinned += 1
    if a.fp16:
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    print("pinned %d layers to float32" % pinned, flush=True)
def timing_cache():
    if not a.cache:
        return
    blob = open(a.cache, "rb").read() if os.path.exists(a.cache) else b""
    config.set_timing_cache(config.create_timing_cache(blob), False)


def build(path, profiles):
    """profiles: [(name, min, opt, max)]; writes the engine to path. Returns True when built."""
    if profiles:
        prof = builder.create_optimization_profile()
        for name, mn, op, mx in profiles:
            prof.set_shape(name, mn, op, mx)
            print("profile", name, mn, op, mx)
        config.add_optimization_profile(prof)
    t0 = time.time()
    plan = builder.build_serialized_network(network, config)
    if plan is not None and a.cache:
        with open(a.cache, "wb") as f:
            f.write(config.get_timing_cache().serialize())
    if plan is None:
        print("BUILD FAILED %s" % path, flush=True)
        return False
    with open(path, "wb") as f:
        f.write(plan)
        f.flush()
        os.fsync(f.fileno())
    evict(path)
    print("built %s in %.0f s, %.1f MB" % (path, time.time() - t0, plan.nbytes / 2**20), flush=True)
    del plan
    return True


timing_cache()
specs = []
for spec in a.shape:
    name, dims = spec.split(":")
    mn, op, mx = [tuple(int(d) for d in x.split("x")) for x in dims.split(",")]
    specs.append((name, mn, op, mx))
if a.each:
    failed = 0
    for v in a.values.split(","):
        config = builder.create_builder_config()        # a fresh config per engine: one profile each
        config.max_workspace_size = a.workspace << 20
        config.clear_flag(trt.BuilderFlag.TF32)
        if a.tactics is not None:
            config.set_tactic_sources(mask)
        if a.fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        timing_cache()
        each = []
        for item in a.each.split(";"):
            name, dims = item.split(":")
            shape = tuple(int(d) for d in dims.replace("{}", v).split("x"))
            each.append((name, shape, shape, shape))
        failed += not build(a.engine.replace("{}", v), specs + each)
    sys.exit(1 if failed else 0)
sys.exit(0 if build(a.engine, specs) else 1)
