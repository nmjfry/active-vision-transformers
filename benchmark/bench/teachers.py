"""The teachers. A submitted model predicts the raw patch features of a frozen backbone, its teacher, and the benchmark runs that
teacher beside it: the teacher's own scores (the teacher rows), the heads trained once on its features and kept, the checks of the
model's outputs (raw rather than standardised, frame 0 equal between keep and reset) and the viewer's teacher panels all use the
model's own teacher. A model's record names it (`teacher`, SUBMISSION.md section 2); a record without one is a DINOv3 ViT-B/16
model.

Every teacher is seen through the protocol's grids, which do not change with the teacher: 32 x 32 cells for still images and tracking
(the 512 px scenes, 16 px a cell) and 16 x 16 for SSv2 (256 px). A teacher with another patch size runs at grid x patch px (448 px for
patch 14), the scene resized the way its models were trained to see it (`resize`), so its map has the protocol's cells; a model's
output is (G, G, dim) in its teacher's space. Adding a teacher: an entry
below, its network and loading in bench/job/teacher.py, its weights in the cluster's Hugging Face cache (PATHS.md, cluster_hf_home) or, for
weights not on Hugging Face, in its own folder of the shared heads store (weights/, checked by sha256; bench/job/teacher.py, FILES), and its
one-pass FLOPs in flops.json (tools/measure_flops.py --teacher). Heads it has no released version of are trained by the
benchmark on its features the first time a job needs them and kept in its own folder of the shared heads store.

No torch here: the local side reads this module too, and bench run ships it to the cluster with the job code (dispatch.code_files)."""
from __future__ import annotations

from dataclasses import dataclass

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)      # OpenAI CLIP's


@dataclass(frozen=True)
class Teacher:
    id: str                     # the record's value
    label: str                  # short, in table rows and in the FLOPs keys of flops.json ("<label> 512x512")
    name: str                   # in full
    dim: int                    # features per cell (and so the model's output width)
    patch: int                  # px per patch at the teacher's input
    mean: tuple                 # its pixel normalisation, on pixels in [0, 1]
    std: tuple
    has_cls: bool
    weights: str                # where a job finds the weights: Hugging Face repo [file at revision] in the cluster's offline cache, or a
                                # release kept in its heads folder (weights/)
    ade_probe: str = ""         # the released ADE20K probe on its features at 512 px; "": one trained by the benchmark, kept (probe.py)
    imagenet_classifier: str = ""   # the released ImageNet-1k classifier on its CLS; "": none, and the ImageNet tasks do not run
    heads: str = ""             # its folder in the shared heads store (dispatch.HEADS); "" is the store itself (DINOv3's, kept before)
    raw_floor: float = 0.2      # bench/job/checks.raw_space: lowest cosine of raw outputs with the teacher on another video. 0.2 is
                                # DINOv3-B's; a teacher whose own features fall below it (a weaker shared mean) has half its own lowest
                                # per-video value on DAVIS, YouTube-VOS and MOSE val, rounded down to 0.01 (standardised outputs sit
                                # around 0, so they still fail on many videos)
    reference: str = ""         # the paper or card its weights come from
    resize: str = "bilinear"    # how the scene is resized to grid x patch px when patch is not 16: "bilinear" (antialiased) or "area"

    def px(self, grid: int) -> int:
        """Its input side for a map of grid x grid cells."""
        return grid * self.patch

    @property
    def normalisation(self) -> str:
        return "ImageNet mean and std" if (self.mean, self.std) == (IMAGENET_MEAN, IMAGENET_STD) else f"mean {self.mean[0]:g}, std {self.std[0]:g}"


DINOV3_VITB16 = Teacher(
    id="dinov3_vitb16", label="DINOv3-B", name="DINOv3 ViT-B/16", dim=768, patch=16, mean=IMAGENET_MEAN, std=IMAGENET_STD, has_cls=True,
    weights="facebook/dinov3-vitb16-pretrain-lvd1689m", ade_probe="canvit/probe-ade20k-40k-dv3b-512px",
    imagenet_classifier="canvit/dinov3-vitb16-lvd1689m-in1k-512x512-linear-clf-probe", heads="", reference="DINOv3, arXiv 2508.10104")

DINOV3_VITS16 = Teacher(
    id="dinov3_vits16", label="DINOv3-S", name="DINOv3 ViT-S/16", dim=384, patch=16, mean=IMAGENET_MEAN, std=IMAGENET_STD, has_cls=True,
    weights="facebook/dinov3-vits16-pretrain-lvd1689m at 114c1379950215c8b35dfcd4e90a5c251dde0d32", heads="dinov3_vits16",
    reference="DINOv3, arXiv 2508.10104: the ViT-S/16 distilled from its 7B model; its features are its final norm's output")

PE_SPATIAL_B16 = Teacher(
    id="pe_spatial_b16", label="PE-Spatial-B", name="PE-Spatial-B16-512", dim=768, patch=16, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
    has_cls=True, weights="facebook/PE-Spatial-B16-512 PE-Spatial-B16-512.pt at 9ea59c16f2d31b1bac766e9b54d94e78bb03ee93",
    heads="pe_spatial_b16", reference="Perception Encoder, arXiv 2504.13181 (Apache 2.0); its features are its last layer's output")

DINOV2_VITB14_REG = Teacher(
    id="dinov2_vitb14_reg", label="DINOv2-B", name="DINOv2 ViT-B/14 with registers", dim=768, patch=14, mean=IMAGENET_MEAN,
    std=IMAGENET_STD, has_cls=True,
    weights="facebook/dinov2-with-registers-base model.safetensors at a1d738ccfa7ae170945f210395d99dde8adb1805",
    heads="dinov2_vitb14_reg", resize="area", raw_floor=0.01,      # its own features: 0.037 at lowest (YouTube-VOS)
    reference="DINOv2, arXiv 2304.07193, with registers, arXiv 2309.16588 (Apache 2.0); its features are its final norm's output, "
              "the scene seen at 14 px a cell (448 px for 512) by area averaging, as the avit package trains with it")

IBOT_VITB16 = Teacher(
    id="ibot_vitb16", label="iBOT-B", name="iBOT ViT-B/16 (ImageNet-1K)", dim=768, patch=16, mean=IMAGENET_MEAN, std=IMAGENET_STD,
    has_cls=True,
    weights="bytedance/ibot's release vitb_16/checkpoint_teacher.pth (not on Hugging Face), kept in the teacher's heads folder (weights/)",
    heads="ibot_vitb16", raw_floor=0.03,      # its own features: 0.060 at lowest (MOSE)
    reference="iBOT, arXiv 2111.07832 (Apache 2.0): the ImageNet-1K ViT-B/16 with block masks, its teacher weights (the paper's ViT-B/16); "
              "its features are its final norm's output")

CRADIO_V3_B = Teacher(
    id="cradio_v3_b", label="C-RADIOv3-B", name="C-RADIOv3-B", dim=768, patch=16, mean=CLIP_MEAN, std=CLIP_STD, has_cls=False,
    weights="nvidia/C-RADIOv3-B model.safetensors at 44653a0482cf460bb4f12595fc3cc3dfecc403d1", heads="cradio_v3_b",
    raw_floor=0.01,      # its own features: 0.027 at lowest (YouTube-VOS)
    reference="AM-RADIO, arXiv 2312.06709; C-RADIOv3 (NVIDIA Open Model License): its features are the last block's patch tokens, the "
              "model's spatial features (no final norm); its 4 summary tokens are its teachers' summaries, not a CLS")

TEACHERS = {t.id: t for t in (DINOV3_VITB16, DINOV3_VITS16, PE_SPATIAL_B16, DINOV2_VITB14_REG, IBOT_VITB16, CRADIO_V3_B)}
DEFAULT = DINOV3_VITB16.id


def get(teacher_id: str | None) -> Teacher:
    """A teacher by its id; None or "" is the default."""
    key = teacher_id or DEFAULT
    if key not in TEACHERS:
        raise SystemExit(f"unknown teacher {key!r}: this benchmark has {sorted(TEACHERS)} (bench/teachers.py)")
    return TEACHERS[key]


def of(record: dict | None) -> Teacher:
    """A model's teacher, from its record."""
    return get((record or {}).get("teacher"))


def label(text: str, teacher: Teacher) -> str:
    """A row's text with {teacher} filled in (baselines.json rows that apply to every teacher)."""
    return text.replace("{teacher}", teacher.label) if isinstance(text, str) else text
