"""The supported backbones: the pretrained ViTs that aViT can start from (README, "Other backbones").

A backbone is used twice. As the encoder, its layers start from the pretrained weights and are fine-tuned on the tokens of a
glimpse, one token per box. As the teacher, the same model is frozen and run on the whole scene, and its patch features are
the target. Use --backbone NAME to set both from one entry of REGISTRY. train_canvas.py, evaluate.py, fit_stats.py, export.py
and make_bench_folder.py take this option, and so does avit.load(..., backbone=NAME). The default is dinov3_vitb16. A run
saves its backbone in its arguments, and a checkpoint cannot be used with a different backbone.

    python -c "from avit import backbones; backbones.main()"      # list the backbones

The weights. Use --weights to give the folder with the released weights of the backbone (--dinov3 is the same option). The
folder must contain:
    dinov3_*              config.json and model.safetensors
    pe_spatial_b16        PE-Spatial-B16-512.pt
    siglip2_b16           model.safetensors
    cradio_v3_b           model.safetensors
    dinov2_vitb14_reg     dinov2_vitb14_reg4_pretrain.pth
    ibot_vitb16           checkpoint_teacher.pth
    ibot_vitb16_in22k     checkpoint_student.pth
    vggt_omega_enc        vggt_omega_1b_512.pt (--weights can also be that file, or an extract of it, see vggt_omega.py)
The repo field of an entry says where the file is published. The url field is used when the file is not on Hugging Face.

The fields of an entry (Backbone):
  name, label         the name for --backbone, and the name of the model in text
  family              the code that builds the model: "dinov3" (dinov3.py), or "pe", "siglip2", "radio", "dinov2", "ibot"
                      (vit.py)
  repo, weights, url  the Hugging Face repository, the name of the weights file, and the address of the file when it is not
                      on Hugging Face
  licence, gated      the licence of the weights, and whether you have to accept it on Hugging Face before the download
  width, depth, heads, mlp, act
                      the feature width D (also the width of the target), the number of layers and of attention heads, and
                      the hidden width and activation of the MLP
  prefix, prefix_kind the number of tokens before the patch tokens (CLS, registers, summary tokens), and what they are
  mean, std           the pixel normalisation, for RGB values in [0, 1]
  rope, rope_theta    the rotary position encoding of the model, and its base. "dinov3": coordinates in [-1, 1] over the
                      image, with the dimensions of each head paired by halves. "pe": coordinates in patches, with
                      neighbouring dimensions paired. "": none.
  table               the side of the learned absolute position table, in patches (0: none)
  table_resize        how the model resizes the table to the grid of an image: "bilinear", "bicubic", "bicubic_antialias",
                      "bilinear_corners" (align_corners=True) or "bicubic_offset" (bicubic by the scale factor
                      (side + 0.1) / table side, as in DINO and iBOT)
  table_cls           whether the first row of the table belongs to the CLS token
  ln_pre, final_norm  whether the model has a LayerNorm after the embedding, and one after the last layer
  layerscale, patch_bias, eps
                      per-channel scales on each branch, a bias in the patch embedding, and the epsilon of the LayerNorms
  target              text: which output of the model is the target
  package             text: what the official implementation needs, for checking the teacher against it
  config              "dinov3" family only: the model configuration, which config.json in the weights folder must match
  patch               the patch size in px at the input of the model: 16, or 14 for DINOv2

A model with 14 px patches gets 14 px for every 16 px. The teacher is run on the scene at 14 px per canvas cell (448 px for
the 32 x 32 cells of a 512 px scene), and the encoder gets each 16 px box resized to 14 px, both by area averaging
(teacher.py, encoder.py). The canvas cells, the target grid and the position field are then the same as for a 16 px model.

The canvas follows the backbone. Its cells are D wide, with the LayerNorm read-out that train_canvas.py uses by default. The
read and the write always have 8 heads of width D / 8, which must be divisible by 4 for the axial RoPE. The token block is D
wide and has as many heads as the backbone.

Positions (encoder.py). The tokens of a glimpse are placed in a square field of FIELD = 1280 px, centred on the fixation. This
is the whole field of a glimpse. The backbone treats the field as a whole image at 16 px per patch (80 x 80 patches). With a
RoPE backbone, the centre of each box gets the coordinate that the model gives to that point of such an image. For DINOv3 the
positions are then in units of 640 px. A backbone with a learned table resizes the table to 80 x 80 with its own method, and
the table is sampled bilinearly at the centre of each box. If the field is set to the scene and the fixation is at the centre
of the scene, the encoder coordinates are the same as the teacher's. Use this to check a new backbone.

By default the encoder is not told the size of a box. Boxes of different sizes are at different distances from the fixation,
and the encoder infers the size from that. Two options give the size to the encoder (size_route). For a RoPE backbone, use
--enc-rope-size --enc-rope-size-pairs every3, which adds a size rotation on every third pair of each head. For a backbone
without RoPE, use --size-term --size-in-encoder, which adds a learned size term before the first layer.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from pathlib import Path

from . import dinov3, vggt_omega

DEFAULT = "dinov3_vitb16"
VGGT_OMEGA = "vggt_omega_enc"
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))   # the OpenAI CLIP values, as in timm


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
    """Make an entry for iBOT ViT-B/16 (bytedance/ibot), a ViT in the style of DINO. path: the path of the file in the
    release. The weights folder must contain it under the same name. which: text saying which released model it is."""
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
    """Return the entry for a backbone name. None gives the default."""
    name = name or DEFAULT
    if name not in REGISTRY:
        raise SystemExit(f"backbone {name!r}: not one of {', '.join(REGISTRY)}")
    return REGISTRY[name]


def of_args(args):
    """Return the entry for the backbone of a run, from its arguments. A run with no backbone saved is DINOv3 ViT-B/16."""
    return get((args or {}).get("backbone") or DEFAULT)


def check_same(asked, args, what):
    """Refuse to run a checkpoint with a backbone other than its own, and return its entry. asked: the name asked for, or
    None. args: the arguments saved in the checkpoint. what: the name of the checkpoint in the error message."""
    own = of_args(args).name
    if asked:
        get(asked)                                       # an unknown name is refused first
    if asked and asked != own:
        raise SystemExit(f"{what} was trained with the backbone {own}; it cannot run with {asked} (its encoder, canvas width "
                         f"and statistics are {own}'s). Leave --backbone out, or give {own}.")
    return get(own)


def check_stats(st, bb, what):
    """Refuse statistics that were fitted for another backbone or have a different width. A file with no backbone saved is
    treated as DINOv3 ViT-B/16."""
    have = st.get("backbone") or DEFAULT
    if have != bb.name:
        raise SystemExit(f"{what}: statistics of the backbone {have}, the run's is {bb.name}: fit them with "
                         f"fit_stats.py --backbone {bb.name}")
    if st["mean"].shape[-1] != bb.width:
        raise SystemExit(f"{what}: statistics {st['mean'].shape[-1]} wide, {bb.name}'s features are {bb.width} wide")


def check_dinov3_config(bb, c, folder):
    """Refuse a DINOv3 weights folder if its config.json describes a different model from the entry."""
    keys = ("hidden_size", "intermediate_size", "num_attention_heads", "num_hidden_layers", "num_register_tokens",
            "patch_size", "use_gated_mlp")
    bad = {k: (c.get(k), bb.config.get(k)) for k in keys if c.get(k) != bb.config.get(k)}
    if bad:
        raise SystemExit(f"{folder}: its config.json is not {bb.label} (" +
                         ", ".join(f"{k} {x}, need {y}" for k, (x, y) in bad.items()) + f"); give the folder of {bb.repo}")


def load_dinov3(bb, folder):
    """Load a backbone with the DINOv3 architecture, frozen and in eval mode. For DINOv3, folder must contain config.json and
    model.safetensors. For the VGGT-Omega encoder, folder is the checkpoint, an extract of it (vggt_omega.py), or the folder
    that contains vggt_omega_1b_512.pt."""
    if bb.name == VGGT_OMEGA:
        path = Path(folder)
        return vggt_omega.load(path if path.is_file() else path / bb.weights)
    check = None if bb.name == DEFAULT else (lambda c: check_dinov3_config(bb, c, folder))
    return dinov3.load(folder, check)


def size_route(bb):
    """Return the training options that give the box sizes of a glimpse to the encoder (off by default, see the module
    docstring). A RoPE backbone uses the size rotation. Any other backbone uses the learned size term before the first layer."""
    return "--enc-rope-size --enc-rope-size-pairs every3" if bb.rope else "--no-enc-rope-size --size-term --size-in-encoder"


def backbone_options(name):
    """Return the train_canvas.py options for a backbone. By default the canvas follows the backbone width, and the encoder
    gets the position of each box but not its size, for every backbone. The name is therefore the only option. Use size_route
    for the options that add the size."""
    return f"--backbone {get(name).name}"


def main():
    """Print the registry, one line per backbone."""
    for b in REGISTRY.values():
        pos = {"dinov3": "RoPE (DINOv3)", "pe": "RoPE (patch units) and a table", "": "table"}[b.rope]
        print(f"{b.name:18s} {b.label:40s} D {b.width:4d}, {b.depth} layers, {b.heads} heads, prefix {b.prefix}, {pos}; "
              f"{b.licence}{', gated' if b.gated else ''}; {b.repo}")
