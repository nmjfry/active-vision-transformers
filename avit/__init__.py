"""aViT: Active Vision Transformers.

This package turns a pretrained ViT into an active one. The model looks at a scene through a sequence of foveated glimpses.
The encoder is a pretrained ViT (DINOv3 ViT-B/16 by default), fine-tuned to work on the glimpses. A memory, the canvas,
accumulates the feature map of that ViT for the whole scene. See the README for how to run and train a model.

    inference   load a model and run it (avit.load, Model.run)
    fovea       frames, the glimpse pattern, zoom and the canvas grid
    tokensets   glimpses with several fixations, level sets, tilings, splits and merges
    encoder     the foveated encoder, which runs the backbone layers on the tokens of a glimpse
    canvas      the canvas model, and reading the arguments of a run
    teacher     the backbone on the whole scene, which gives the target, and the standardisation
    backbones   the backbones that aViT can start from
    dinov3      DINOv3 in plain PyTorch
    vit         Perception Encoder, SigLIP 2, C-RADIO, DINOv2 and iBOT in plain PyTorch
    vggt_omega  the VGGT-Omega encoder
    rope        the 2D RoPE from CanViT
    data        SA-V frames and clips, and the held-out split (avit.scene_from_image)
    validate    losses on held-out data
"""
from .data import scene_from_image
from .inference import Model, load

__all__ = ["Model", "load", "scene_from_image"]
