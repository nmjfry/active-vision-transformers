"""The backbones: the vision foundation models aViT can be built on (README, "Other backbones").

In aViT one model does two jobs. As the encoder, each foveated box becomes one patch token and the model's own layers,
started from its weights, run on the glimpse's tokens. As the teacher, the same model, frozen, runs on the whole scene, and its
patch features (one per 16 px patch) are the target. One switch, --backbone NAME (train_canvas.py, evaluate.py, fit_stats.py,
export.py, make_bench_folder.py; avit.load(..., backbone=NAME)), sets both from one entry of REGISTRY below. The default,
dinov3_vitb16, is DINOv3 ViT-B/16. A run records its backbone in its arguments ("backbone"; a run without one is
dinov3_vitb16), and a checkpoint asked to run with another backbone is refused.

Each entry (Backbone) says:
  name, label        the name for --backbone, and the model's name in text
  family             the code that builds it: "dinov3" (avit/dinov3.py) or "pe", "siglip2", "radio", "dinov2",
                     "ibot" (avit/vit.py)
  repo, weights      the Hugging Face repository and the file in the weights folder that holds the weights (the folder is
                     given to the trainer with --weights, also spelt --dinov3); url: where the file is, when it is not on
                     Hugging Face
  licence, gated     the licence of the weights, and whether Hugging Face asks the user to accept it before downloading
  width, depth, heads, mlp, act
                     feature width D (the target's width), layers, attention heads, the MLP's hidden width and activation
  prefix             tokens before the patch tokens (CLS, registers, summary tokens); prefix_kind says which
  mean, std          the image normalisation, on RGB in [0, 1]
  rope, rope_theta   the model's own rotary position encoding: "dinov3" (coordinates in [-1, 1] over the image, each head's
                     dimensions paired by halves), "pe" (coordinates in patches, dimensions paired as neighbours), or ""
  table, table_resize, table_cls
                     the learned absolute position table: its side in patches (0: none), how the model resizes it to an
                     image's grid ("bilinear", "bicubic", "bicubic_antialias", "bilinear_corners": align_corners=True, or
                     "bicubic_offset": bicubic by the scale factor (side + 0.1) / table side, as DINO and iBOT resize it),
                     and whether its first row belongs to the CLS token
  ln_pre, final_norm a LayerNorm after the embedding, and one after the last layer
  layerscale, patch_bias, eps
                     per-channel scales on each branch, a bias in the patch embedding, the LayerNorms' epsilon
  target             which output of the model is the target
  package            what the official implementation needs, for the check of the teacher against it (DOWNLOADS.md)
  config             DINOv3 only: the Hugging Face config the weights folder's config.json must match
  patch              px a patch at the model's input: 16, or 14 (DINOv2). A 14 px model sees everything at 14 px for 16: the
                     teacher the scene at 14 px a cell (448 px for the 32 x 32 cells of the 512 px crop) and the encoder each
                     16 px box resized to 14 px, both by area averaging (teacher.py, encoder.py), so the cells, the target's
                     grid and the position field are those of the 16 px models
The canvas follows the backbone: the cells are D wide with the LayerNorm-only read-out (train_canvas.py's defaults); the
read and the write keep 8 heads (D / 8 wide, divisible by 4 for the axial RoPE: 48, 96, 128, 160 for D = 384, 768, 1024,
1280), and the core's token block is D wide with the backbone's own head count (head width 64 for every entry here).

Position routes (encoder.py, "Other backbones"): a glimpse's tokens get their places from a square field of FIELD = 1280 px (the
glimpse's whole field) centred on the fixation, which the backbone sees as its whole image at 16 px a patch (80 x 80 patches).
For DINOv3 the positions are then in units of 640 px. RoPE backbones give each box's centre the
coordinate the model gives that point of such an image; backbones with a learned table add the table, resized to 80 x 80 by
the model's own method, sampled (bilinearly) at the box's centre. In the paper's model the box's size is not given to the
encoder: boxes of different sizes lie at different distances from the fixation, and the encoder infers the size from that. As
an option the size reaches the model through the size rotation on every third pair of each head (RoPE backbones,
--enc-rope-size --enc-rope-size-pairs every3) or through the learned size term added before the first layer (--size-term
--size-in-encoder; for the backbones with a table only). With the field set to the
scene and the fixation at the scene's centre, the encoder's coordinates are the teacher's (the route check).

    python -c "from avit import backbones; backbones.main()"                        # the list
    python -c "from avit.backbones import backbone_options; print(backbone_options('NAME'))"   # train_canvas.py's
                                                                                  # options for NAME (slurm/train.sbatch)
"""
from __future__ import annotations

from dataclasses import dataclass, field

from pathlib import Path

from . import dinov3, vggt_omega

DEFAULT = "dinov3_vitb16"
VGGT_OMEGA = "vggt_omega_enc"
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))   # OpenAI CLIP's, as timm's constants


@dataclass(frozen=True)
class Backbone:
    name: str
    label: str
    family: str
    repo: str
    weights: str
    licence: str
    gated: bool
    width: int
    depth: int
    heads: int
    mlp: int
    act: str
    prefix: int
    prefix_kind: str
    mean: tuple
    std: tuple
    rope: str
    rope_theta: float
    table: int
    table_resize: str
    table_cls: bool
    ln_pre: bool
    final_norm: bool
    layerscale: bool
    patch_bias: bool
    eps: float
    target: str
    package: str
    config: dict = field(default=None, compare=False, hash=False)
    patch: int = 16
    cheads: int = 8
    url: str = ""

    @property
    def head_dim(self):
        return self.width // self.heads


def _dinov3(name, label, width, depth, heads, mlp, gated, size_mb):
    c = dinov3.VITB16 if width == 768 else dict(dinov3.VITB16, hidden_size=width, intermediate_size=mlp,
                                                num_attention_heads=heads, num_hidden_layers=depth, use_gated_mlp=gated,
                                                hidden_act="silu" if gated else "gelu")
    return Backbone(
        name=name, label=label, family="dinov3", repo=f"facebook/{name.replace('_', '-')}-pretrain-lvd1689m",
        weights="model.safetensors", licence="DINOv3 License (Meta)", gated=True, width=width, depth=depth, heads=heads,
        mlp=mlp, act="silu, gated (SwiGLU)" if gated else "gelu", prefix=5, prefix_kind="CLS and 4 registers",
        mean=IMAGENET[0], std=IMAGENET[1], rope="dinov3", rope_theta=100.0, table=0, table_resize="", table_cls=False,
        ln_pre=False, final_norm=True, layerscale=True, patch_bias=True, eps=1e-5,
        target="the patch tokens after the final LayerNorm (transformers' DINOv3ViTModel: last_hidden_state without the CLS "
               "and the 4 registers)",
        package=f"transformers >= 4.56 (DINOv3ViTModel); weights {size_mb} MB", config=c)


def _ibot(name, label, path, which, size_mb):
    """iBOT ViT-B/16 (bytedance/ibot): a DINO-style ViT, CLS only, a 14 x 14 table (224 px) with the CLS's row, resized for
    another grid by DINO's scale factor (side + 0.1) / 14; no layer scales, a final LayerNorm, eps 1e-6. path: the file in the
    release (the weights folder holds it under its own name); which: the released model it is."""
    return Backbone(
        name=name, label=label, family="ibot", repo="bytedance/ibot (GitHub; not on Hugging Face)",
        weights=path.split("/")[-1], licence="Apache 2.0", gated=False, width=768, depth=12, heads=12, mlp=3072,
        act="gelu", prefix=1, prefix_kind="CLS", mean=IMAGENET[0], std=IMAGENET[1], rope="", rope_theta=0.0, table=14,
        table_resize="bicubic_offset", table_cls=True, ln_pre=False, final_norm=True, layerscale=False, patch_bias=True,
        eps=1e-6,
        target=f"the patch tokens after the final LayerNorm (iBOT's VisionTransformer, return_all_tokens=True, without the "
               f"CLS); {which}",
        package=f"the ibot repository's models/vision_transformer.py (vit_base), or timm's VisionTransformer at 224 px; "
                f"weights {size_mb} MB",
        url=f"https://lf3-nlp-opensource.bytetos.com/obj/nlp-opensource/archive/2022/ibot/{path}")


REGISTRY = {b.name: b for b in [
    _dinov3("dinov3_vits16", "DINOv3 ViT-S/16", 384, 12, 6, 1536, False, 86),
    _dinov3("dinov3_vitb16", "DINOv3 ViT-B/16", 768, 12, 12, 3072, False, 343),
    _dinov3("dinov3_vitl16", "DINOv3 ViT-L/16", 1024, 24, 16, 4096, False, 1213),
    _dinov3("dinov3_vith16plus", "DINOv3 ViT-H+/16", 1280, 32, 20, 5120, True, 3362),
    Backbone(
        name="pe_spatial_b16", label="Perception Encoder PE-Spatial-B16-512", family="pe",
        repo="facebook/PE-Spatial-B16-512", weights="PE-Spatial-B16-512.pt", licence="Apache 2.0", gated=False,
        width=768, depth=12, heads=12, mlp=3072, act="gelu", prefix=1, prefix_kind="CLS",
        mean=HALF[0], std=HALF[1], rope="pe", rope_theta=10000.0, table=32, table_resize="bilinear", table_cls=True,
        ln_pre=True, final_norm=False, layerscale=False, patch_bias=False, eps=1e-5,
        target="the last layer's patch tokens; the model has no final norm (VisionTransformer.forward_features(x, "
               "strip_cls_token=True), as the Perception Models README reads dense features)",
        package="the perception_models repository (core/vision_encoder; with einops, timm); weights 346 MB"),
    Backbone(
        name="siglip2_b16", label="SigLIP 2 B/16 (512 px)", family="siglip2",
        repo="google/siglip2-base-patch16-512", weights="model.safetensors", licence="Apache 2.0", gated=False,
        width=768, depth=12, heads=12, mlp=3072, act="gelu, tanh approximation", prefix=0, prefix_kind="none",
        mean=HALF[0], std=HALF[1], rope="", rope_theta=0.0, table=32, table_resize="bicubic", table_cls=False,
        ln_pre=False, final_norm=True, layerscale=False, patch_bias=True, eps=1e-6,
        target="the patch tokens after the final LayerNorm (transformers' SiglipVisionModel: last_hidden_state, with "
               "interpolate_pos_encoding=True away from 512 px); the attention-pooling head is not used",
        package="transformers >= 4.49 (SiglipVisionModel); weights 1,503 MB (the text model included)"),
    Backbone(
        name="cradio_v3_b", label="C-RADIOv3-B", family="radio",
        repo="nvidia/C-RADIOv3-B", weights="model.safetensors", licence="NVIDIA Open Model License", gated=False,
        width=768, depth=12, heads=12, mlp=3072, act="gelu", prefix=8,
        prefix_kind="4 summary tokens (one per teacher: CLIP, SigLIP 2, DINOv2, SAM) and 4 registers",
        mean=CLIP[0], std=CLIP[1], rope="", rope_theta=0.0, table=128, table_resize="bilinear_corners", table_cls=False,
        ln_pre=False, final_norm=False, layerscale=True, patch_bias=False, eps=1e-6,
        target="the last block's patch tokens, the model's spatial features (RADIOModel's second output; C-RADIO replaces "
               "the backbone's final norm by an identity and has no feature normaliser in this release)",
        package="transformers with trust_remote_code (the repository's own code; with timm, einops); weights 393 MB"),
    Backbone(
        name=VGGT_OMEGA, label="VGGT-Omega's encoder (DINOv3 ViT-L/16)", family="dinov3",
        repo="facebook/VGGT-Omega", weights="vggt_omega_1b_512.pt", licence="FAIR Noncommercial Research License", gated=True,
        width=1024, depth=24, heads=16, mlp=4096, act="gelu", prefix=5, prefix_kind="CLS and 4 registers",
        mean=IMAGENET[0], std=IMAGENET[1], rope="dinov3", rope_theta=100.0, table=0, table_resize="", table_cls=False,
        ln_pre=False, final_norm=True, layerscale=True, patch_bias=True, eps=1e-5,
        target="the encoder's patch tokens after its final LayerNorm (VGGT-Omega's aggregator.patch_embed: x_norm_patchtokens)",
        package="the vggt-omega repository; weights 4,577 MB (the whole model; vggt_omega.py writes an extract of the encoder, "
                "1,213 MB)", config=vggt_omega.CONFIG),
    Backbone(
        name="dinov2_vitb14_reg", label="DINOv2 ViT-B/14 with registers", family="dinov2",
        repo="facebook/dinov2-with-registers-base", weights="dinov2_vitb14_reg4_pretrain.pth", licence="Apache 2.0",
        gated=False, width=768, depth=12, heads=12, mlp=3072, act="gelu", prefix=5, prefix_kind="CLS and 4 registers",
        mean=IMAGENET[0], std=IMAGENET[1], rope="", rope_theta=0.0, table=37, table_resize="bicubic_antialias",
        table_cls=True, ln_pre=False, final_norm=True, layerscale=True, patch_bias=True, eps=1e-6,
        target="the patch tokens after the final LayerNorm (facebookresearch/dinov2's forward_features: x_norm_patchtokens)",
        package="the dinov2 repository's hub model dinov2_vitb14_reg (or timm's vit_base_patch14_reg4_dinov2); weights 346 MB",
        patch=14, url="https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth"),
    _ibot("ibot_vitb16", "iBOT ViT-B/16 (ImageNet-1K)", "vitb_16/checkpoint_teacher.pth",
          "the ImageNet-1K model with block masks, the teacher (the paper's ViT-B/16)", 377),
    _ibot("ibot_vitb16_in22k", "iBOT ViT-B/16 (ImageNet-22K)", "vitb_16_pt22k/checkpoint_student.pth",
          "the ImageNet-22K model, the student (the only backbone released for it)", 343),
]}


def get(name=None):
    """The entry of a backbone name (None: the default)."""
    name = name or DEFAULT
    if name not in REGISTRY:
        raise SystemExit(f"backbone {name!r}: not one of {', '.join(REGISTRY)}")
    return REGISTRY[name]


def of_args(args):
    """A run's backbone from its arguments; older checkpoints have none and are DINOv3 ViT-B/16."""
    return get((args or {}).get("backbone") or DEFAULT)


def check_same(asked, args, what):
    """Refuse to run a checkpoint (args: its arguments) with another backbone than its own. asked: a name, or None."""
    own = of_args(args).name
    if asked:
        get(asked)                                       # an unknown name is refused as such
    if asked and asked != own:
        raise SystemExit(f"{what} was trained with the backbone {own}; it cannot run with {asked} (its encoder, canvas width "
                         f"and statistics are {own}'s). Leave --backbone out, or give {own}.")
    return get(own)


def check_stats(st, bb, what):
    """Refuse statistics fitted for another backbone or of another width. Older files have no "backbone" and are DINOv3
    ViT-B/16's."""
    have = st.get("backbone") or DEFAULT
    if have != bb.name:
        raise SystemExit(f"{what}: statistics of the backbone {have}, the run's is {bb.name}: fit them with "
                         f"fit_stats.py --backbone {bb.name}")
    if st["mean"].shape[-1] != bb.width:
        raise SystemExit(f"{what}: statistics {st['mean'].shape[-1]} wide, {bb.name}'s features are {bb.width} wide")


def check_dinov3_config(bb, c, folder):
    """Refuse a DINOv3 weights folder whose config.json is another model than the entry's."""
    keys = ("hidden_size", "intermediate_size", "num_attention_heads", "num_hidden_layers", "num_register_tokens",
            "patch_size", "use_gated_mlp")
    bad = {k: (c.get(k), bb.config.get(k)) for k in keys if c.get(k) != bb.config.get(k)}
    if bad:
        raise SystemExit(f"{folder}: its config.json is not {bb.label} (" +
                         ", ".join(f"{k} {x}, need {y}" for k, (x, y) in bad.items()) + f"); give the folder of {bb.repo}")


def load_dinov3(bb, folder):
    """A backbone of DINOv3's architecture from its weights, frozen and in eval mode: DINOv3's folder (config.json and
    model.safetensors), or for VGGT-Omega's encoder its checkpoint or an extract of it (vggt_omega.py), given as the file or
    as the folder that holds vggt_omega_1b_512.pt."""
    if bb.name == VGGT_OMEGA:
        path = Path(folder)
        return vggt_omega.load(path if path.is_file() else path / bb.weights)
    check = None if bb.name == DEFAULT else (lambda c: check_dinov3_config(bb, c, folder))
    return dinov3.load(folder, check)


def size_route(bb):
    """The options that give a glimpse's box sizes to the encoder (off by default: module docstring): the size rotation for
    RoPE backbones, else the learned size term before the first layer."""
    return "--enc-rope-size --enc-rope-size-pairs every3" if bb.rope else "--no-enc-rope-size --size-term --size-in-encoder"


def backbone_options(name):
    """train_canvas.py's options for backbone NAME. The canvas follows the backbone's width by default (cells D wide, the
    LayerNorm-only read-out), and the encoder is given each box's place from the fixation and no size of its own, whatever the
    backbone, so the backbone's name is all there is to give (size_route: the options that add the size)."""
    return f"--backbone {get(name).name}"


def main():
    """Print the registry, one line per backbone."""
    for b in REGISTRY.values():
        pos = {"dinov3": "RoPE (DINOv3)", "pe": "RoPE (patch units) and a table", "": "table"}[b.rope]
        print(f"{b.name:18s} {b.label:40s} D {b.width:4d}, {b.depth} layers, {b.heads} heads, prefix {b.prefix}, {pos}; "
              f"{b.licence}{', gated' if b.gated else ''}; {b.repo}")
