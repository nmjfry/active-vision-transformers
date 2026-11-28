"""avit: aViT, a foveated vision transformer that builds a backbone's feature map of a scene (DINOv3 ViT-B/16's by
default) in a canvas memory from a sequence of glimpses (README).

    inference  load a model and run it (avit.load, Model.run, avit.scene_from_image)
    fovea      the frames, the foveation pattern, the zoom and the canvas grid
    encoder    the foveated encoder (the backbone's layers on a glimpse's tokens) and the glimpsers
    canvas     the canvas model (read, token block, write, rescale, read-out) and the reading of a run's arguments
    teacher    the backbone on the whole scene (the target) and the standardisation
    backbones  the backbones aViT can be built on (the encoder and the teacher together)
    dinov3     DINOv3 ViT in plain PyTorch
    vit        Perception Encoder, SigLIP 2, C-RADIO, DINOv2 and iBOT in plain PyTorch
    tokensets  glimpses made of several fixations, level sets, tilings, splits and merges
    rope       CanViT's 2D RoPE
    data       SA-V frames and clips, the held-out split
    validate   the held-out numbers
"""
from .data import scene_from_image
from .inference import Model, load

__all__ = ["Model", "load", "scene_from_image"]
