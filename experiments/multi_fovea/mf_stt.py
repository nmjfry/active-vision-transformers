"""Segment This Thing B on token sets other than one fixation's pattern (multi-fovea experiment).

The released model (STT_DIR, read only) is not changed. Its forward pass is
repeated here with its own modules, with three things generalised:

1. Tokens from any boxes. A box (x0, y0, side) of the scene gives a 16 x 16 token, each pixel the floor of the mean of a
   side/16 square of pixels, by an integral image, with pixels outside the scene set to the rounded ImageNet mean colour:
   STT's own rule (Foveator.extract_foveated_image on get_centered_crop's padded crop), so a pattern box gives exactly the
   token STT cuts for it (checked: equal uint8 values).
2. A position embedding per token. STT adds a learned vector per pattern slot to each token in the encoder
   (image_encoder.pos_enc, 172 x 768) and again in the decoder (mask_decoder.pos_enc, 172 x 256). Here every token carries a
   slot index and takes that slot's two vectors; several tokens may share a slot. Rules for the index (slots_for):
     own      the token is a pattern box of some fixation: that slot (single, separate, dropped). Of two identical boxes
              of different fixations, the first fixation's slot (dropped keeps one of them, the first fixation's).
     side     (tilings, main) the fixation nearest to the box's centre (Chebyshev distance, the metric of the pattern's
              square rings and of the tiling's side rule; ties: the earlier fixation), then, among that pattern's slots of
              the box's own side, the slot whose centre is nearest (Euclidean) to the box's centre relative to that fixation.
              Tiling boxes are 16, 32, 64 or 128 px, each a side the pattern has.
     nearest  (tilings, alternative) the same fixation, then the slot with the nearest centre among all 172, whatever its
              side: the position is kept as well as the pattern allows, the box side is not.
3. Any number of tokens. Tokens with no part in the scene are never made (STT masks them; a masked token cannot reach a valid
   one, so dropping it gives the same outputs up to rounding); a batch is padded to its largest count with masked tokens.

The decoder returns 3 masks of 16 x 16 logits per token and 3 predicted IoUs. As in com_glance, the mask with the highest
predicted IoU is kept. assemble() pastes each token's logits into the scene at its box, enlarged by side/16 with nearest
neighbour (as Foveator.generate_foveated_visualization does for the pattern). Where boxes overlap (separate, dropped):
     finest   (main) the tokens of the smallest side covering the pixel; several of that side: the mean of their logits
     mean     (alternative) the mean of the logits of every token covering the pixel
     first    (diagnostic, separate only) the first fixation's tokens alone: the mask the COM fovea's own tokens give when
              the other foveas' tokens are in the same pass (it separates what the joint pass does to the tokens' outputs
              from how overlapping outputs are combined)
Pixels that no token covers get -20 (background), as com_glance's wrapper gives pixels outside STT's field.

GFLOPs. STT's blocks use torch.nn.MultiheadAttention, whose inference fast path is one opaque operator that
torch.utils.flop_counter does not count at all (neither its projections nor the attention product). explicit=True runs every
block with the same weights through F.linear and F.scaled_dot_product_attention, which the counter sees (the CPU attention
kernel through com_glance's mapping); outputs agree with the fast path to rounding (checked in mf_checks.py).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

PAD = 640                    # a pattern box starts at most 640 px before the scene and ends at most 640 px after it


class STTMulti:
    def __init__(self, device="cuda"):
        import methods as M                                   # com_glance/methods.py: the unmodified path, for reference
        self.ref = M.STT(device)
        self.model, self.fov, self.dev = self.ref.model, self.ref.fov, device
        co = self.fov.token_corner_indices.long().cpu().numpy().astype(np.int64)
        sd = self.fov.token_strides.long().cpu().numpy().astype(np.int64)
        self.dx, self.dy, self.side = co[:, 0] - 640, co[:, 1] - 640, 16 * sd      # each slot's corner from the fixation
        self.cx, self.cy = self.dx + self.side / 2.0, self.dy + self.side / 2.0    # and its centre
        mean = torch.tensor([0.485, 0.456, 0.406], device=device)
        std = torch.tensor([0.229, 0.224, 0.225], device=device)
        self.mean255, self.std255 = (255.0 * mean).view(1, 1, 3, 1, 1), (255.0 * std).view(1, 1, 3, 1, 1)
        self.filler = (255.0 * mean).round().to(torch.uint8)                       # get_centered_crop's filler
        self.ar17 = torch.arange(17, device=device)

    # ------------------------------------------------------------------------------------------ slots
    def pattern_slots(self, fr, S):
        """The pattern boxes of fixation fr (2,) that have some part in the scene: boxes (k, 3), slot index (k,)."""
        x0, y0, s = fr[0] + self.dx, fr[1] + self.dy, self.side
        ok = ((np.minimum(x0 + s, S) - np.maximum(x0, 0)) > 0) & ((np.minimum(y0 + s, S) - np.maximum(y0, 0)) > 0)
        return np.stack([x0, y0, s], 1)[ok], np.nonzero(ok)[0]

    def slots_for(self, L, rule):
        """The slot index of every box of the layout L (avit.tokensets.Layout, zoom 1) under rule, and diagnostics:
        slot_dist, the mean distance in px between a box's centre and its slot's centre (0 for own); side_diff, the share of
        boxes whose side differs from the slot's; shared, the share of boxes that share their (fixation, slot) with another
        box; shared_emb, the share of boxes whose slot index, and so whose position embedding, another box of the set has
        too (whatever fixation it is relative to; mf_slot_diag.py computes all four for every object)."""
        bx, fr, S = L.boxes, L.fr, L.Sr
        n = len(bx)
        if rule == "own":
            first = {}
            for j in range(len(fr)):
                pb, ps = self.pattern_slots(fr[j], S)
                for b, i in zip(map(tuple, pb.tolist()), ps.tolist()):
                    first.setdefault(b, (j, i))
            if L.case in ("single", "separate"):              # the layout is the patterns in order: read the slots off directly
                parts = [self.pattern_slots(fr[j], S) for j in range(len(fr))]
                assert np.array_equal(np.concatenate([p[0] for p in parts]), bx), L.case
                slot = np.concatenate([p[1] for p in parts])
                gid = np.concatenate([np.full(len(p[1]), j) for j, p in enumerate(parts)])
            else:
                gs = np.array([first[tuple(b)] for b in bx.tolist()], dtype=np.int64).reshape(n, 2)
                gid, slot = gs[:, 0], gs[:, 1]
            dist, side_diff = np.zeros(n), np.zeros(n, bool)
        else:
            cx, cy = bx[:, 0] + bx[:, 2] / 2.0, bx[:, 1] + bx[:, 2] / 2.0
            cheb = np.maximum(np.abs(cx[:, None] - fr[None, :, 0]), np.abs(cy[:, None] - fr[None, :, 1]))
            gid = cheb.argmin(1)
            rx, ry = cx - fr[gid, 0], cy - fr[gid, 1]
            d = np.sqrt((rx[:, None] - self.cx[None]) ** 2 + (ry[:, None] - self.cy[None]) ** 2)       # (n, 172)
            if rule == "side":
                same = bx[:, 2][:, None] == self.side[None]
                assert same.any(1).all(), "a box side that the pattern does not have"
                d = np.where(same, d, np.inf)
            else:
                assert rule == "nearest", rule
            slot = d.argmin(1)
            dist, side_diff = d[np.arange(n), slot], bx[:, 2] != self.side[slot]
        key = gid * 1000 + slot
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        _, inv2, cnt2 = np.unique(slot, return_inverse=True, return_counts=True)
        diag = {"slot_dist": float(dist.mean()), "side_diff": float(side_diff.mean()), "shared": float((cnt[inv] > 1).mean()),
                "shared_emb": float((cnt2[inv2] > 1).mean())}
        return slot.astype(np.int64), diag

    # ------------------------------------------------------------------------------------------ tokens
    def integral(self, scene):
        """scene (3, S, S) uint8 on the device -> the integral image of the scene padded by PAD px of filler, flat."""
        S = scene.shape[-1]
        W = S + 2 * PAD
        pad = self.filler.view(3, 1, 1).expand(3, W, W).clone()
        pad[:, PAD:PAD + S, PAD:PAD + S] = scene
        ii = F.pad(pad, (1, 0, 1, 0)).cumsum(-1, dtype=torch.int64).cumsum(-2, dtype=torch.int64)
        return ii.flatten(1), W + 1

    def tokens(self, ii, W1, boxes):
        """boxes (..., 3) long on the device -> (..., 3, 16, 16) uint8 tokens (STT's integral-image rule)."""
        shp = boxes.shape[:-1]
        b = boxes.reshape(-1, 3)
        st = b[:, 2] // 16
        xs = (b[:, 0] + PAD)[:, None] + st[:, None] * self.ar17[None]                 # (n, 17)
        ys = (b[:, 1] + PAD)[:, None] + st[:, None] * self.ar17[None]
        assert int(xs.min()) >= 0 and int(ys.min()) >= 0 and int(xs.max()) < W1 and int(ys.max()) < W1
        idx = lambda r, c: (r[:, :, None] * W1 + c[:, None, :]).flatten()
        a, b_, c, d = (ii[:, idx(r, cc)] for r, cc in ((ys[:, 1:], xs[:, 1:]), (ys[:, 1:], xs[:, :-1]),
                                                      (ys[:, :-1], xs[:, 1:]), (ys[:, :-1], xs[:, :-1])))
        n = b.shape[0]
        t = (a - b_ - c + d).view(3, n, 16, 16).floor_divide((st * st).view(1, n, 1, 1)).to(torch.uint8)
        return t.permute(1, 0, 2, 3).reshape(*shp, 3, 16, 16)

    # ------------------------------------------------------------------------------------------ the model
    @staticmethod
    def _mha(a, x, key_mask):
        """torch.nn.MultiheadAttention a (batch_first, self-attention) with explicit operations: x (B, T, D), key_mask
        (B, T) bool, True = ignore the key."""
        B, T, D = x.shape
        H = a.num_heads
        q, k, v = F.linear(x, a.in_proj_weight, a.in_proj_bias).chunk(3, -1)
        q, k, v = (t.view(B, T, H, D // H).transpose(1, 2) for t in (q, k, v))
        m = None if key_mask is None else ~key_mask[:, None, None, :]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        return a.out_proj(o.transpose(1, 2).reshape(B, T, D))

    def _block(self, blk, x, inv, explicit):
        if not explicit:
            return blk(x, inv)
        x = x + self._mha(blk.attn, blk.norm1(x), inv)
        return x + blk.mlp(blk.norm2(x))

    def _two_way(self, tr, q, c, vm, explicit):
        if not explicit:
            return tr(q, c, vm)
        for L in tr.layers:
            sc = q + self._mha(L.self_attn, L.norm1(q), None)
            sc = sc + L.cross_attn_token_to_image(L.norm2(sc), c, attn_mask=vm.unsqueeze(1))
            q = sc + L.mlp(L.norm3(sc))
            c = c + L.cross_attn_image_to_token(L.norm4(c), q)
        q = q + tr.final_attn_token_to_image(tr.final_norm(q), c, attn_mask=vm.unsqueeze(1))
        return q, c

    @torch.no_grad()
    def forward(self, tok, slot, valid, explicit=False, all_masks=False):
        """tok (B, M, 3, 16, 16) uint8; slot (B, M) long, each token's pattern slot; valid (B, M) bool (False: padding).
        -> logits (B, M, 16, 16) of the mask with the highest predicted IoU (all_masks: (B, 3, M, 16, 16)), the predicted
        IoUs (B, 3). SegmentThisThing.forward with a position embedding per token (module docstring)."""
        e, d = self.model.image_encoder, self.model.mask_decoder
        B, M = valid.shape
        x = (tok.float() - self.mean255) / self.std255
        t = e.patch_emb(x.flatten(2)) + e.pos_enc[slot]
        R = e.reg_tokens.shape[0]
        t = torch.cat([t, e.reg_tokens.unsqueeze(0).expand(B, -1, -1)], 1)
        vm = torch.cat([valid, torch.ones(B, R, dtype=torch.bool, device=valid.device)], 1)
        inv = vm.logical_not()
        for blk in e.blocks:
            t = self._block(blk, t, inv, explicit)
        f = e.neck(t)
        img, reg = f[:, :M], f[:, M:]
        q = torch.cat([d.iou_token.unsqueeze(0), d.mask_tokens], 0).unsqueeze(0).expand(B, -1, -1)
        c = torch.cat([img + d.pos_enc[slot], reg + d.reg_enc.unsqueeze(0)], 1)
        q, c = self._two_way(d.transformer, q, c, vm, explicit)
        up = d.output_upscaling(c[:, :M].reshape(B * M, -1, 1, 1)).unflatten(0, (B, M))      # (B, M, E, 16, 16)
        mh = d.mask_heads(q[:, 1:, :])                                                        # (B, 3, E)
        ious = d.iou_prediction_head(q[:, 0, :])
        if all_masks:
            return torch.einsum("bke,bnehw->bknhw", mh, up), ious
        k = ious.argmax(1)
        return torch.einsum("be,bnehw->bnhw", mh[torch.arange(B, device=mh.device), k], up), ious

    # ------------------------------------------------------------------------------------------ the mask in the scene
    @staticmethod
    def assemble(logits, boxes, S):
        """logits (n, 16, 16), boxes (n, 3) long on the device (valid tokens only) -> the scene's logits (S, S) under the two
        overlap rules: finest, mean (module docstring)."""
        dev = logits.device
        fine = torch.full((S * S,), -20.0, device=dev)
        tot, cnt = torch.zeros(S * S, device=dev), torch.zeros(S * S, device=dev)
        for s in sorted(set(boxes[:, 2].tolist()), reverse=True):
            sel = boxes[:, 2] == s
            b, lg = boxes[sel], logits[sel]
            ar = torch.arange(s, device=dev)
            X, Y = b[:, 0, None] + ar[None], b[:, 1, None] + ar[None]                     # (k, s)
            ti = ar // (s // 16)
            vals = lg[:, ti][:, :, ti]                                                    # (k, s, s) rows y, columns x
            ok = ((Y >= 0) & (Y < S))[:, :, None] & ((X >= 0) & (X < S))[:, None, :]
            pos = (Y.clamp(0, S - 1)[:, :, None] * S + X.clamp(0, S - 1)[:, None, :])[ok]
            ls = torch.zeros(S * S, device=dev).index_add_(0, pos, vals[ok].float())
            lc = torch.zeros(S * S, device=dev).index_add_(0, pos, torch.ones(pos.shape[0], device=dev))
            fine = torch.where(lc > 0, ls / lc.clamp(min=1), fine)
            tot += ls
            cnt += lc
        mean = torch.where(cnt > 0, tot / cnt.clamp(min=1), torch.full_like(tot, -20.0))
        return fine.view(S, S), mean.view(S, S)

    @torch.no_grad()
    def run(self, ii, W1, S, layouts, rule, explicit=False, max_tokens=8192, first=None):
        """One token set per object of an image: layouts (a list of avit.tokensets.Layout), the slot rule -> the scene's logits
        (B, S, S) under the finest and the mean overlap rule, the predicted IoUs (B, 3), and the rule's diagnostics.
        first (a count per object): also the scene's logits pasted from each object's first `first` tokens alone (the first
        fixation's pattern in a separate set: what the model says through those tokens when the others are in the pass too),
        returned as a fifth value."""
        B = len(layouts)
        slots, diags = zip(*(self.slots_for(L, rule) for L in layouts))
        fine, mean, ious = [], [], []
        order = np.argsort([len(L) for L in layouts], kind="stable")
        out = [None] * B
        i = 0
        while i < B:                                              # chunks of similar size, at most max_tokens with padding
            M = len(layouts[order[i]])
            j = i + 1
            while j < B and (j - i + 1) * len(layouts[order[j]]) <= max_tokens:
                j += 1
            ids = order[i:j]
            M = max(len(layouts[b]) for b in ids)
            bx = np.stack([np.concatenate([layouts[b].boxes, np.repeat(layouts[b].boxes[:1], M - len(layouts[b]), 0)]) for b in ids])
            sl = np.stack([np.concatenate([slots[b], np.zeros(M - len(slots[b]), np.int64)]) for b in ids])
            n = torch.tensor([len(layouts[b]) for b in ids], device=self.dev)
            valid = torch.arange(M, device=self.dev)[None] < n[:, None]
            bxt = torch.from_numpy(bx).to(self.dev)
            lg, io = self.forward(self.tokens(ii, W1, bxt), torch.from_numpy(sl).to(self.dev), valid, explicit)
            for r, b in enumerate(ids):
                out[b] = (*self.assemble(lg[r, :int(n[r])], bxt[r, :int(n[r])], S), io[r])
                if first is not None:
                    out[b] += (self.assemble(lg[r, :int(first[b])], bxt[r, :int(first[b])], S)[0],)
            i = j
        fine, mean, ious = (torch.stack([o[k] for o in out]) for k in range(3))
        if first is not None:
            return fine, mean, ious, list(diags), torch.stack([o[3] for o in out])
        return fine, mean, ious, list(diags)
