"""One way to drive any handed-over model: load, start a state, look, read, all through the model's run() of SUBMISSION.md section 2."""
from __future__ import annotations

import importlib
import inspect
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from .. import policies

FILTERS = {"PIL.BOX": Image.BOX, "PIL.BICUBIC": Image.BICUBIC, "PIL.BILINEAR": Image.BILINEAR}


def centre_box(width: int, height: int) -> tuple[int, int, int, int]:
    """The largest centred square (left, top, right, bottom): the scene of every task scored on the centre square."""
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    return left, top, left + side, top + side


def takes_case(run) -> bool:
    """Whether an entry's run() takes avit's token-set arguments: a case parameter, or **token_sets as the entry of
    make_bench_folder.py writes it."""
    parameters = inspect.signature(run).parameters
    return "case" in parameters or any(p.kind is p.VAR_KEYWORD and p.name == "token_sets" for p in parameters.values())


def passes_holder(obj, seen=None, depth=0):
    """The part of a loaded model that holds avit's canvas updates a look (inference.Model: an int `passes` it reads at each
    look, beside its glimpser), searched through the entry's attributes; None if there is none."""
    seen = set() if seen is None else seen
    if obj is None or id(obj) in seen or depth > 3 or isinstance(obj, (str, bytes, int, float, bool, torch.Tensor)) or not hasattr(obj, "__dict__"):
        return None
    seen.add(id(obj))
    if type(vars(obj).get("passes")) is int and "glimpser" in vars(obj):
        return obj
    for value in vars(obj).values():
        found = passes_holder(value, seen, depth + 1)
        if found is not None:
            return found
    return None


class Adapter:
    def set_passes(self, passes: int) -> None:
        """Every look of this job runs `passes` canvas updates instead of the number in the folder's checkpoint: the record's still_passes
        on the still-image tasks, or bench run --passes (bench/job/run.py puts it in the record as job_passes, applied at load). Only
        for a avit model."""
        holder = passes_holder(getattr(self.model, "inner", self.model))      # tokens.TokenCut keeps the entry as `inner`
        if holder is None:
            raise SystemExit("--passes: the loaded model holds no avit passes per look (only a avit folder can run another number)")
        print(f"passes: {passes} canvas updates a look in this job (the checkpoint's: {holder.passes})", flush=True)
        holder.passes = int(passes)

    def __init__(self, folder: Path, record: dict, device: str):
        self.folder, self.record, self.device = Path(folder), record, device
        self.scene_px = int(record["scene_px"])
        self.grid = int(record["output_grid"])
        self.filter_name = record.get("scene_filter") or "PIL.BOX"
        if self.filter_name not in FILTERS:
            raise SystemExit(f"scene_filter {self.filter_name!r}: use one of {', '.join(FILTERS)}")
        self.filter = FILTERS[self.filter_name]
        self.window = record.get("look_kind") == "window"      # SUBMISSION.md: window models take (x, y, half_side)
        # A native-aspect model (record "scene_aspect": "native"): the whole-image tasks give it the image at its own aspect, short side
        # scene_px, both sides whole cells of scene_px / output_grid px (whole); its output has a cell per that many px.
        self.native = record.get("scene_aspect") == "native"
        if record.get("scene_aspect") not in (None, "square", "native"):
            raise SystemExit(f"scene_aspect {record.get('scene_aspect')!r}: use square or native")
        self.cell = self.scene_px // self.grid
        if self.native and self.cell * self.grid != self.scene_px:
            raise SystemExit(f"scene_aspect native: scene_px {self.scene_px} must be output_grid {self.grid} whole cells")
        self.head_train, self.head_select = policies.head_policies(record)    # the looks the model's own heads train and are selected on
        sys.path.insert(0, str(self.folder / "code"))
        module = importlib.import_module(record["entry"])
        self.model = module.load(str(self.folder / "model" / "checkpoint.pt"), device=device)
        parameters = inspect.signature(self.model.run).parameters
        if "state" not in parameters and not any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
            raise SystemExit("the model's run() takes no state argument: SUBMISSION.md section 2 asks for run(scenes, fixations, counts, state=None, ...)")
        from . import tokens      # SUBMISSION.md section 2, enforced: masked tokens are cut by the benchmark or stop the job

        self.tokens = tokens.enforce(self)
        if record.get("job_passes"):      # bench/job/run.py --passes, in the record so that a worker's own Adapter applies it too
            self.set_passes(int(record["job_passes"]))
        self.keep_canvas = False
        self.features = self.cls_now = self.last_canvas = None

    # Scenes: the task's protocol decides the crop, the model only its size and filter.
    def squash(self, image: Image.Image) -> torch.Tensor:
        if self.native:
            raise SystemExit("this model takes whole images at their own aspect (scene_aspect native), and this task squashes them: "
                             "run it on the tasks that give it native scenes (Adapter.whole: davis_whole, ytvos_whole, mose_whole, ade, nyu_whole)")
        return self._tensor(image.convert("RGB").resize((self.scene_px, self.scene_px), self.filter))

    def native_size(self, width: int, height: int) -> tuple[int, int]:
        """(W, H) of a native scene for a width x height image: the short side at scene_px, the long side at the nearest whole number
        of cells to the image's aspect (so the aspect changes by at most half a cell over the long side, under 0.7% at 720 px)."""
        short, long = (width, height) if width <= height else (height, width)
        side = max(1, round(long * self.scene_px / short / self.cell)) * self.cell
        return (self.scene_px, side) if width <= height else (side, self.scene_px)

    def whole(self, image: Image.Image) -> torch.Tensor:
        """The whole image as the model's scene in the whole-image tasks: squashed to the square scene, or for a native-aspect model the
        image at its own aspect (native_size)."""
        if not self.native:
            return self.squash(image)
        image = image.convert("RGB")
        return self._tensor(image.resize(self.native_size(*image.size), self.filter))

    def reference_size(self) -> tuple[int, int]:
        """(W, H) of the scene compute is measured on (FLOPs, latency, the token check): the square scene, or for a native-aspect model a
        16:9 frame, short side scene_px (1280 x 720 at 720 px: DAVIS, YouTube-VOS and the model's own training frames)."""
        return self.native_size(16, 9) if self.native else (self.scene_px, self.scene_px)

    def centre_square(self, image: Image.Image) -> torch.Tensor:
        image = image.convert("RGB")
        return self._tensor(image.crop(centre_box(*image.size)).resize((self.scene_px, self.scene_px), self.filter))

    def _tensor(self, image: Image.Image) -> torch.Tensor:
        return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).contiguous()

    def places(self, looks: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
        """(..., 3) looks -> what look() takes: integer pixels (x, y), and for a window model also the window side as a share of the scene.
        size: (W, H) of a scene that is not the square one (a native scene); a look's row and column then span its height and width."""
        pixels = policies.to_pixels(looks, size or self.scene_px)
        if not self.window:
            return pixels
        return np.concatenate([pixels.astype(np.float32), np.asarray(looks, dtype=np.float32)[..., 2:3]], -1)

    def start(self, batch: int):
        """A fresh state: run() starts empty from state=None."""
        return None

    @torch.no_grad()
    def look(self, state, scenes: torch.Tensor, fixations: np.ndarray):
        """One glimpse per scene: scenes (B, 3, S, S) uint8, fixations (B, 2) pixels (x, y). The looks go to run() on the CPU
        (SUBMISSION.md section 2), so a model can count in Python which of a look's tokens lie in the scene without reading a GPU value."""
        places = torch.as_tensor(fixations, dtype=torch.float32 if self.window else torch.long)
        scenes = scenes.to(self.device)
        out = self.model.run(scenes, places[:, None], [1], state=state, return_canvas=self.keep_canvas)
        self.features = out["features"][:, -1] if out.get("features") is not None else None      # ImageNet needs only out["cls"]
        self.cls_now = out["cls"][:, -1] if out.get("cls") is not None else None
        self.last_canvas = out.get("canvas")
        return out["state"]

    @torch.no_grad()
    def look_multi(self, state, scenes: torch.Tensor, fixations: np.ndarray, case: str):
        """One look of several fixations per scene (policies.MULTI): fixations (B, F, 2) pixels (x, y), run as one token set of the
        given case through the entry's optional token-set arguments (avit token sets; make_bench_folder.py's entry)."""
        if not takes_case(self.model.run):
            raise SystemExit(f"{self.record.get('model_id')}: its entry's run() takes no token-set arguments (case=...), which a look of several "
                             "fixations needs (make_bench_folder.py's entry with avit token sets)")
        places = torch.as_tensor(fixations, dtype=torch.long)[:, None]      # (B, 1, F, 2): one look of F fixations
        out = self.model.run(scenes.to(self.device), places, [1], state=state, return_canvas=self.keep_canvas, case=case)
        self.features = out["features"][:, -1] if out.get("features") is not None else None
        self.cls_now = out["cls"][:, -1] if out.get("cls") is not None else None
        self.last_canvas = out.get("canvas")
        return out["state"]

    @torch.no_grad()
    def read(self, state) -> torch.Tensor:
        """The output now: (B, G, G, 768), raw DINOv3 space, passed through float16 as the stored form is."""
        if self.features is None:
            raise SystemExit("the model returns no features: every task but ImageNet reads out['features'] (SUBMISSION.md section 2)")
        return self.features.half().float()

    @torch.no_grad()
    def read_cls(self, state) -> torch.Tensor:
        """The CLS now: (B, 768), raw DINOv3 space (SUBMISSION.md section 2, out["cls"]). ImageNet reads it."""
        cls = self.cls_now
        if cls is None:
            raise SystemExit("the model returns no CLS: ImageNet needs out['cls'] from run() (SUBMISSION.md section 2); set has_cls to false in meta.json")
        return cls.float()

    def guide_logits(self, cells: torch.Tensor) -> torch.Tensor:
        """(B, classes, G, G) logits of the segmentation probe the record's look_guide names, on canvas cells (B, G, G, channels): what a
        guided policy reads (policies.GUIDED). The probe loads on first use; look() must return the canvas (keep_canvas)."""
        guide = self.record.get("look_guide") or {}
        if not guide.get("probe"):
            raise SystemExit(f"{self.record.get('model_id')}: the record declares no look_guide probe, which {', '.join(policies.GUIDED)} reads")
        if getattr(self, "_guide_probe", None) is None:
            from canvit_pytorch.probes import SegmentationProbe

            if guide.get("file"):      # the model's own canvas probe (bench/job/run.py --guide-probe), as bench/job/probe.py trains it
                from canvit_pytorch.benchmarks import ade20k

                probe = SegmentationProbe(embed_dim=cells.shape[-1], num_classes=ade20k.NUM_CLASSES, dropout=0.1, use_ln=True)
                probe.load_state_dict(torch.load(guide["file"], map_location="cpu"))
            else:
                probe = SegmentationProbe.from_pretrained(guide["probe"])
            self._guide_probe = probe.to(self.device).eval().requires_grad_(False)
        return self._guide_probe(cells.to(self.device).float())

    @torch.no_grad()
    def guide_entropy(self, state) -> torch.Tensor:
        """(G, G) entropy, in nats, of the look_guide probe's class distribution on the canvas now (one scene)."""
        return policies.predictive_entropy(self.guide_logits(self.canvas(state)))[0]

    @torch.no_grad()
    def canvas(self, state) -> torch.Tensor:
        """The canvas cells now: (B, G, G, channels), for a head trained on the canvas. Register cells come first and are left out."""
        if self.last_canvas is None:
            raise SystemExit("the model returns no canvas: the ADE20K canvas probe reads out['canvas'] (SUBMISSION.md section 2)")
        cells = self.last_canvas[:, -1]
        rows, cols = self.features.shape[1:3] if self.features is not None else (self.grid, self.grid)     # a native scene: its own cells
        return cells[:, -rows * cols:].float().view(-1, rows, cols, cells.shape[-1])
