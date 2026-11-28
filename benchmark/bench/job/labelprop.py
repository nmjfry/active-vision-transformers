"""Label propagation on per-frame feature maps: DAVIS-2017 semi-supervised VOS as DINO v1 scores it and DINOv3 (arXiv 2508.10104,
App. D.5) runs it, used by bench/job/tracking.py.

The propagation is DINO v1's eval_video_segmentation.py (facebookresearch/dino @7c446df, Apache-2.0; the parts it takes from
Liusifei/UVC), copied with its data loading and model calls removed: label_propagation, restrict_neighborhood, norm_mask, to_one_hot
and the per-video loop of eval_video_tracking_davis (the first frame's one-hot segmentation plus the n_last_frames previous soft
predictions as context, affinities exp(cos / T) of L2-normalised features restricted to a spatial neighbourhood, top-k sparsification
over all context patches, column normalisation). Numerics-only changes, each equal to the original where the original is finite: the
exponent is shifted by each query's largest in-neighbourhood logit before exp (a per-query factor the column normalisation cancels),
so low temperatures do not overflow float32; the neighbourhood mask is built vectorised instead of four nested loops; tensors stay on
the features' device. DINOv3's extra settings: the temperature, a 'circle' neighbourhood (DINOv3 notebooks/segmentation_tracking.ipynb
make_neighborhood_mask: Euclidean distance <= size) and no neighbourhood restriction (None). native_labels is D.5's 'mask
probabilities bilinearly resized to the native resolution', then norm_mask and argmax."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import queue

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


@dataclass(frozen=True)
class Row:
    """One hyperparameter setting. size_mask_neighborhood None = no restriction (DINOv3 Table 27 'inf')."""

    n_last_frames: int = 7
    size_mask_neighborhood: int | None = 12
    shape: str = "square"
    topk: int = 5
    temperature: float = 0.1

    @property
    def name(self) -> str:
        size = "inf" if self.size_mask_neighborhood is None else str(self.size_mask_neighborhood)
        shape = "" if self.size_mask_neighborhood is None else self.shape[0]
        return f"ctx{self.n_last_frames}_nb{size}{shape}_k{self.topk}_T{self.temperature:g}"



def restrict_neighborhood(h: int, w: int, size: int | None, shape: str = "square",
                          device: torch.device | None = None) -> torch.Tensor | None:
    """[h*w, h*w] float mask: 1 where source (p, q) is within `size` of query (i, j). DINO v1 lines 85-99 (square:
    |p - i| <= size and |q - j| <= size), vectorised; 'circle' per the DINOv3 notebook; None for no restriction."""
    if size is None or size <= 0:  # DINO v1 skips the mask when size_mask_neighborhood is 0
        return None
    ii = torch.arange(h, device=device, dtype=torch.float32)
    jj = torch.arange(w, device=device, dtype=torch.float32)
    di = (ii[:, None] - ii[None, :]).abs()  # [h(query), h(source)]
    dj = (jj[:, None] - jj[None, :]).abs()
    if shape == "square":
        mask = (di[:, None, :, None] <= size) & (dj[None, :, None, :] <= size)
    elif shape == "circle":
        mask = di[:, None, :, None] ** 2 + dj[None, :, None, :] ** 2 <= size**2
    else:
        raise ValueError(f"Invalid shape={shape!r}")
    return mask.reshape(h * w, h * w).float()


def norm_mask(mask: torch.Tensor) -> torch.Tensor:
    """DINO v1 lines 102-110, verbatim."""
    c, h, w = mask.size()
    for cnt in range(c):
        mask_cnt = mask[cnt, :, :]
        if mask_cnt.max() > 0:
            mask_cnt = mask_cnt - mask_cnt.min()
            mask_cnt = mask_cnt / mask_cnt.max()
            mask[cnt, :, :] = mask_cnt
    return mask


def label_propagation(
    feat_tar: torch.Tensor, h: int, w: int, list_frame_feats: list[torch.Tensor], list_segs: list[torch.Tensor], *,
    topk: int, temperature: float, mask_neighborhood: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DINO v1 lines 113-150: propagate segs of the context frames to the target frame.

    feat_tar [h*w, dim] (the target frame's features, extract_feature's output); list_frame_feats: [dim, h*w] each;
    list_segs: [1, C, h, w] each. Returns (seg_tar [1, C, h, w], feat_tar.T [dim, h*w])."""
    return_feat_tar = feat_tar.T  # dim x h*w
    ncontext = len(list_frame_feats)
    feat_sources = torch.stack(list_frame_feats)  # nmb_context x dim x h*w

    feat_tar = F.normalize(feat_tar, dim=1, p=2)
    feat_sources = F.normalize(feat_sources, dim=1, p=2)

    feat_tar = feat_tar.unsqueeze(0).repeat(ncontext, 1, 1)
    logits = torch.bmm(feat_tar, feat_sources) / temperature  # nmb_context x h*w (tar: query) x h*w (source: keys)
    # DINO v1: aff = exp(logits). Shifted by each query's largest in-neighbourhood logit (cancels in the normalisation).
    allowed = logits if mask_neighborhood is None else logits.masked_fill(mask_neighborhood == 0, float("-inf"))
    shift = allowed.amax(dim=(0, 2), keepdim=True)
    aff = torch.exp(logits - shift)

    if mask_neighborhood is not None:
        aff *= mask_neighborhood

    aff = aff.transpose(2, 1).reshape(-1, h * w)  # nmb_context*h*w (source: keys) x h*w (tar: queries)
    tk_val, _ = torch.topk(aff, dim=0, k=topk)
    tk_val_min, _ = torch.min(tk_val, dim=0)
    aff[aff < tk_val_min] = 0

    aff = aff / torch.sum(aff, keepdim=True, axis=0)

    segs = torch.cat(list_segs)
    nmb_context, C, h, w = segs.shape
    segs = segs.reshape(nmb_context, C, -1).transpose(2, 1).reshape(-1, C).T  # C x nmb_context*h*w
    seg_tar = torch.mm(segs, aff)
    seg_tar = seg_tar.reshape(1, C, h, w)
    return seg_tar, return_feat_tar


def to_one_hot(y_tensor: torch.Tensor, n_dims: int | None = None) -> torch.Tensor:
    """DINO v1 lines 176-188, verbatim: integer [1, h, w] -> one-hot [1, n_dims, h, w]."""
    if n_dims is None:
        n_dims = int(y_tensor.max() + 1)
    _, h, w = y_tensor.size()
    y_tensor = y_tensor.type(torch.LongTensor).view(-1, 1)
    n_dims = n_dims if n_dims is not None else int(torch.max(y_tensor)) + 1
    y_one_hot = torch.zeros(y_tensor.size()[0], n_dims).scatter_(1, y_tensor, 1)
    y_one_hot = y_one_hot.view(h, w, n_dims)
    return y_one_hot.permute(2, 0, 1).unsqueeze(0)


def first_segmentation(annotation: Image.Image, h: int, w: int) -> torch.Tensor:
    """DINO v1 read_seg (lines 224-241) with the feature grid given: PIL nearest resize to (w, h), then one-hot."""
    small_seg = np.array(annotation.resize((w, h), 0))
    small_seg = torch.from_numpy(small_seg.copy()).contiguous().float().unsqueeze(0)
    return to_one_hot(small_seg)


class OnlinePropagation:
    """DINO v1 eval_video_tracking_davis (lines 38-82) without IO, one frame at a time: the first frame's features
    and one-hot segmentation, then step(features of frame cnt) -> its soft segmentation frame_tar_avg [1, C, h, w]."""

    def __init__(self, first_feat: torch.Tensor, first_seg: torch.Tensor, row: Row) -> None:
        self.h, self.w, _ = first_feat.shape
        self.row = row
        device = first_feat.device
        self.first_seg = first_seg.to(device)
        mask = restrict_neighborhood(self.h, self.w, row.size_mask_neighborhood, row.shape, device=device)
        self.mask = None if mask is None else mask.unsqueeze(0)
        self.que: queue.Queue = queue.Queue(row.n_last_frames)  # the n preceding frames
        self.frame1_feat = first_feat.reshape(self.h * self.w, -1).T  # dim x h*w

    def step(self, feat: torch.Tensor) -> torch.Tensor:
        # we use the first segmentation and the n previous ones
        used_frame_feats = [self.frame1_feat] + [pair[0] for pair in list(self.que.queue)]
        used_segs = [self.first_seg] + [pair[1] for pair in list(self.que.queue)]
        frame_tar_avg, feat_tar = label_propagation(
            feat.reshape(self.h * self.w, -1), self.h, self.w, used_frame_feats, used_segs,
            topk=self.row.topk, temperature=self.row.temperature, mask_neighborhood=self.mask,
        )
        # pop out oldest frame if necessary
        if self.que.qsize() == self.row.n_last_frames:
            self.que.get()
        # push current results into queue
        seg = copy.deepcopy(frame_tar_avg)
        self.que.put([feat_tar, seg])
        return frame_tar_avg


def propagate_video(feats: list[torch.Tensor], first_seg: torch.Tensor, row: Row) -> list[torch.Tensor]:
    """feats[i] [h, w, D] per frame -> the soft segmentation [1, C, h, w] of every frame from 1 on."""
    propagation = OnlinePropagation(feats[0], first_seg, row)
    return [propagation.step(feat) for feat in feats[1:]]


def native_labels(frame_tar_avg: torch.Tensor, *, ori_h: int, ori_w: int) -> torch.Tensor:
    """DINOv3 App. D.5 on the device: probabilities bilinearly resized to the native size, norm_mask, argmax."""
    x = F.interpolate(frame_tar_avg, size=(ori_h, ori_w), mode="bilinear", align_corners=False)[0]
    return torch.max(norm_mask(x), dim=0)[1]
