"""The canvas and how each glimpse updates it. The canvas is the model's memory (README).

The canvas has one cell for each 16 px patch of the scene, plus 16 register cells. Each glimpse updates it. A read-out turns
each cell into the backbone feature of its patch (DINOv3 ViT-B/16 by default).

The update. This is the model described in the paper, which is Cfg.core with the default options of train_canvas.py. Let C be
the canvas left by the last pass, glimpse or frame. Let x be the token features of the glimpse. They are the encoder's output,
with D values per token (768 for DINOv3 ViT-B/16), and 0 for the tokens outside the scene. One pass is
    h = B(x + read(C, queried by x))
    C = rescale(C + write(queried by C, from h))
A glimpse runs one or more passes. Each further pass repeats both lines from the new C and uses x again. h is not carried over.
Model.run runs model.passes passes (1 by default), and training draws 1 to 3. C is carried from glimpse to glimpse and from
frame to frame.
  read      Every valid token queries the canvas. This is attention from every token over every cell and register, with 8 heads
            of D / 8. Both sides have a LayerNorm. The token side has a linear map for the queries (r_q) and one for the output
            (r_o). The canvas side has no learned map, as in CanViT's canvas attention:
                q = r_q(LN(tokens)), k = LN(C), v = LN(C), out = r_o(.) for each valid token
  B         The token block. It has 2 pre-LN transformer layers, D wide, with the same number of heads as the backbone (12 heads
            of 64 for DINOv3 ViT-B/16). Each head's queries and keys have a LayerNorm. Learned per-channel gates, started at 1,
            scale the attention branch, the MLP branch and the layer's output (Solv3R's block details). Invalid tokens are
            masked as keys.
  write     Every cell and register queries the tokens, with q = LN(C), k = w_k(LN(h)), v = w_v(LN(h)). The result is added to
            C. There is no null slot, so every cell takes a share of the token values.
  rescale   Every cell and register is scaled to RMS rho_c (1.0).
  read-out  Only a LayerNorm of each cell (head, with its learned scale and shift). The D values of a cell are its prediction of
            the standardised feature of its patch.

Positions are given by 2D RoPE (rope.py, CanViT's axial RoPE, with periods 100^(k / n)).
  read and write   CanViT's scene-relative RoPE (SR-RoPE). Each token's box centre and each cell's centre are (row, col) in [-1,
                   1] over the scene, times rope_scale (8). The registers are not rotated. There are no position-only terms
                   (loc_terms False).
  token block      2D RoPE on each token's place relative to the fixation, in the glimpse's own frame (tb_rope "2d",
                   tb_glimpse). The place is the offset of the box centre from the fixation in px of the pattern, divided by
                   half the scene, times rope_scale. It is the same at every zoom.
  encoder          DINOv3's own 2D RoPE on each token's place relative to the fixation, in units of 640 px (encoder.py).

The canvas starts from learned values. These are one start cell repeated over the grid (c0_cell) and the 16 registers (c0_reg).

dmap is Linear(D -> cdim), a map from teacher features into canvas cells. It is trained only so that head(rescale(dmap(t)))
gives back t, with the head held fixed. It does not change the model's predictions. It is kept because its loss is part of
training and its gradients count in the gradient clipping.

The options (Cfg). cfg_from_args reads them from the arguments of a run.
  cdim, head_ln     The cells are D wide with the LayerNorm-only read-out, or 1024 wide with a linear read-out (head is
                    LayerNorm + Linear(1024 -> D)).
  rope_scale        The positions of the read and the write are multiplied by this. It is 8 by default, and 1 in CanViT.
  loc_terms, rope_loc, rope_loc_fixed
                    Learned position-only query and key terms in the read and the write (r_qc, r_kc, w_qc, w_kc), so that
                    attention can depend on position alone. They start at rope_loc (0.8). With rope_loc_fixed they are held at
                    rope_loc, as buffers under the same names. With --rope-loc 0 there are none.
  tb_rope           RoPE in the token block.
                      ""        None.
                      "2d"      Each token's (row, col) times rope_scale, in the axial table of the heads of B.
                      "every3"  As "2d", but the pairs m % 3 == 2 are rotated by 2 pi l / P in place of position. Here l =
                                log2(side / 16) of the token's box in scene px (with the zoom), and P is log-spaced from 2 to 32
                                over those pairs.
                    Rows before the tokens (the CLS state) are not rotated.
  tb_glimpse        With tb_rope, the positions in the token block are in the glimpse's own frame (g["pos_gl"],
                    fovea.glimpse_positions), not the places of the tokens in the scene. The two differ only under zoom.
  null              The null slot of the write (off by default). It is a learned key with a zero value, so that a cell can take
                    nothing.
  size_term, size_in_enc
                    Each token's box side in scene px, as nine numbers (size_feats). A linear layer sz (9 -> D, started at 0)
                    maps them, and the result is added to the token features before the read and B. With size_in_enc it is added
                    to the token's patch embedding before the encoder instead. Backbones without RoPE get the size in this way.
  rw_size           Every third pair of the table of the read and the write is rotated by 2 pi l / P, with P from 2 to 32 over
                    those pairs. For a cell, l is log2(cell side / 16), which is 0 for 16 px cells.
  rw_rope_dv3       (older checkpoints) The positions of the read, the write and the token block are in units of 640 px, the
                    encoder's unit, in place of half the scene. cfg_from_args sets rope_scale to (scene / 2) / 640.
  no_rescale, global_rescale
                    The rescaling ablations. With no_rescale the canvas is never rescaled, including the start canvas, as in
                    CanViT. Every reader of the canvas applies a LayerNorm first. With global_rescale there is one factor per
                    scene, so that the RMS over all registers, cells and channels is rho_c, as Solv3R rescales its whole state.
                    dmap_loss keeps the per-cell rescaling (norm_cells), and so does dino_canvas except with global_rescale.
  grid              The side of the canvas in cells (fovea.py, "Frames").
  width, heads, tok_in, tdim
                    D and the number of heads of the backbone (backbones.py). The tokens, the token block and the target are D
                    wide. The read and the write keep 8 heads of D / 8, which must be divisible by 4 for the axial RoPE.
  cls_out           (ClsReadout, train_canvas.py --cls-out) A CLS read-out beside the model. After every glimpse it predicts the
                    teacher's CLS token of the scene.
                      "glimpse"  From the encoder's CLS of the glimpse.
                      "canvas"   From the canvas, pooled by a learned query.
                      "both"     From both.
                    With "canvas" or "both" it also gives the CLS of any box of the scene, pooled from the cells of the box. The
                    model does not read it back, so the canvas and the features are the same with and without it. It is not the
                    CLS state below (cls), which takes part in the token block.
  cls_acc           (--cls-acc) With cls_out, the read-out keeps a memory of the evidence from the glimpses and reads the CLS
                    from it. The memory is a weighted running mean with learned forgetting, carried beside the canvas.
check_args refuses a checkpoint if its run used an option that this code does not have.

Earlier models that still load:
  The first model (Cfg.core False). An input map, LayerNorm(Linear(768 -> 384)), is applied to each token's features, and the
      result is rescaled to RMS rho. A provisional write comes before the read. Each write is added to the canvas from before
      the glimpse, so it replaces the provisional one. The token block is 384 wide (6 heads). It was started from the block of
      an earlier model and keeps the conditioning shape of that block (cond). The cells are 1024 wide with a linear read-out.
      The model has the null slot, learned position-only terms, and a direct path from the encoder features into the write
      values (w_skip). Its update is in FeatCanvas.glimpse.
  The CLS state (Cfg.cls, with the core). One state c of D values is carried from glimpse to glimpse and from frame to frame,
      like the canvas. It starts from a learned vector. Each pass runs on [c, x]. c reads the canvas without a position, as the
      registers do, and takes part in the attention of B. The output of B for c, rescaled to RMS 1, is the new c. The write
      takes only the tokens. c is kept as the first row of the canvas tensor (its first D values, the rest 0), so a canvas that
      is passed back in carries it. There are then npre = 17 rows before the cells. cls_head (LayerNorm + Linear(D -> D)) reads
      c out as the teacher's standardised CLS token of the whole scene (cls_stats in its checkpoints).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import backbones
from .fovea import GRID, HALF, cell_positions, frame_of
from .rope import RoPE, apply_2d_rope, compute_2d_rope, make_rope_periods


@dataclass
class Cfg:
    """The configuration of the canvas model. The defaults are those of the first model. cfg_from_args sets the rest from the
    arguments of a run. The module docstring describes the options."""
    width: int = 384            # width of the token stream
    heads: int = 6              # heads of B
    mlp: float = 4.0
    depth: int = 2              # layers of B
    qknorm: bool = True         # a LayerNorm on the queries and keys of each head of B
    gates: bool = True          # learned per-channel gates of B. False: the gates are fixed at 1
    read: bool = True           # with the core: the tokens read the canvas before B. False (an ablation): B takes the encoder
                                # tokens as they are (at depth 0, the write does)
    tok_in: int = 768           # input features of the tokens (the output of the encoder head, or pooled DINOv3 features)
    cdim: int = 1024            # canvas cell width
    head_ln: bool = False       # the read-out is the LayerNorm only, with no linear map (cdim = tdim)
    cheads: int = 8             # heads of the read and the write
    grid: int = GRID
    regs: int = 16              # register cells (no position)
    tdim: int = 768             # feature width of the target: D of the backbone (768 for DINOv3 ViT-B/16)
    rho: float = 2.71           # RMS of the token stream
    rho_c: float = 1.0          # RMS of every canvas cell
    rope_scale: float = 8.0     # positions multiplied by this before RoPE (CanViT: 1, whose shortest period is half the scene)
    rope_loc: float = 0.8       # start value of the learned position-only query and key terms
    rope_base: float = 100.0
    core: bool = False          # the core (module docstring). It needs width = tok_in = tdim
    cls: bool = False           # with core: the carried CLS state (module docstring)
    size_term: bool = False     # with core: the box side of each token as a learned term added to its features (module docstring)
    size_in_enc: bool = False   # the size term added before DINOv3 instead (docstring of encoder.py)
    null: bool = True           # the null slot of the write
    rope_loc_fixed: bool = False   # the position-only terms held at rope_loc, not learned
    loc_terms: bool = True      # False: no position-only terms at all (--rope-loc 0)
    tb_rope: str = ""           # with core: RoPE in the token block, "" none, "2d" or "every3" (module docstring)
    tb_glimpse: bool = False    # with tb_rope: token block positions in the glimpse's own frame (g["pos_gl"])
    rw_size: bool = False       # with core: every third pair of the RoPE of the read and the write is rotated by the box size
    cell_px: float = 16.0       # side of the cells in scene px (rw_size: their l = log2(cell_px / 16))
    no_rescale: bool = False    # with core: the canvas is never rescaled (module docstring)
    global_rescale: bool = False   # with core: one rescaling factor per scene, as Solv3R, not each cell on its own
    write_plain: bool = False   # with core (an ablation): the write is a textbook pre-LN cross-attention layer. The cells
                                # ask the tokens through query, key, value and output maps, with a residual and an MLP
                                # (mlp x cdim). The canvas is then rescaled as usual. There is no null slot
    write_mlp: bool = True      # with write_plain: the MLP after the attention. False: only the attention, its four maps and the
                                # residual, then the rescaling. This is about the full model's compute
    write_gate: bool = False    # with core: content-aware per-cell forget & write gate on [LN(C), LN(u), LN(C)*LN(u)]
    cls_out: str = ""           # with core: the CLS read-out beside the model (ClsReadout), "" none, "glimpse",
                                # "canvas" or "both"
    cls_acc: bool = False       # with cls_out: the read-out keeps a memory of the glimpse evidence and reads the CLS from it
                                # (ClsReadout, "Accumulating")


class Layer(nn.Module):
    """A pre-LN transformer layer with a key mask, a LayerNorm on each head's queries and keys, and gates on the attention
    branch, the MLP branch and the output. The scale and shift of the LayerNorms come from cond[0] (1 + gain, bias)."""

    def __init__(self, d, heads, mlp_ratio, n_cond=7, qknorm=True, gates=True):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.cond = nn.Parameter(torch.zeros(n_cond, 4, d))
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, int(d * mlp_ratio)), nn.GELU(), nn.Linear(int(d * mlp_ratio), d))
        if qknorm:
            self.q_norm, self.k_norm = nn.LayerNorm(d // heads), nn.LayerNorm(d // heads)
        else:                                            # Cfg.qknorm False: queries and keys as they are
            self.q_norm, self.k_norm = nn.Identity(), nn.Identity()
        if gates:
            self.gate = nn.Parameter(torch.ones(3, d))
        else:                                            # Cfg.gates False: fixed at 1, not trained and not saved
            self.register_buffer("gate", torch.ones(3, d), persistent=False)

    def forward(self, x, keep, rope=None):
        g1, b1, g2, b2 = self.cond[0]
        B, T, D = x.shape
        y = self.ln1(x) * (1 + g1) + b1
        q, k, v = self.qkv(y).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        if rope is not None:                             # tb_rope: the table of the tokens (rows before them are not rotated)
            q, k = apply_2d_rope(q, rope).to(v.dtype), apply_2d_rope(k, rope).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :]).transpose(1, 2).reshape(B, T, D)
        ga, gm, go = self.gate
        x = x + ga * self.proj(a)
        x = x + gm * self.mlp(self.ln2(x) * (1 + g2) + b2)
        return go * x


class Block(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.layers = nn.ModuleList([Layer(c.width, c.heads, c.mlp, qknorm=c.qknorm, gates=c.gates) for _ in range(c.depth)])

    def forward(self, x, keep, rope=None):
        for L in self.layers:
            x = L(x, keep, rope)
        return x


def heads(x, n):
    B, N, D = x.shape
    return x.view(B, N, n, D // n).transpose(1, 2)


def unheads(x):
    B, H, N, d = x.shape
    return x.transpose(1, 2).reshape(B, N, H * d)


class ClsReadout(nn.Module):
    """The CLS read-out (Cfg.cls_out, train_canvas.py --cls-out).

    It predicts the teacher's CLS token, standardised per channel, from what a glimpse has already computed. The model never
    reads it back, so the canvas, the tokens and the features are the same with and without it. With D the width of the target:
        h   = g_map(LN(g))                               "glimpse", "both": g is the encoder's CLS of the glimpse, (B, D)
                                                         (encoder.py, "The glimpse's CLS")
            + c_map(pool(LN(C), queried by q_scene))     "canvas", "both": C is the canvas after the glimpse, registers and cells
        cls = h + mlp(LN(h))                             mlp: D -> 2 D -> D

    The pool has `heads` heads. In each head a learned query is compared with the part of every row of LN(C) that belongs to the
    head. The head's value is the softmax-weighted mean of those same parts. The canvas side has a LayerNorm and no learned map,
    as in the read, so the read-out costs a LayerNorm and one dot product per row. The queries start at 0, where the pool is the
    mean of the rows.

    The CLS of a box ("canvas", "both"), for several objects in one canvas. The same pool runs over the cells whose centres are
    inside the box, with a second query (q_box). It has no registers and no glimpse term, and it goes through the same c_map and
    mlp. It is scored against the teacher's CLS of the box crop.

    Accumulating (Cfg.cls_acc, --cls-acc). h above is the evidence e_k of one glimpse. The CLS is read from a memory of the
    evidence so far. The memory is a weighted running mean with learned forgetting, kept per channel:
        w_k = softplus(w_map(LN(e_k)))                        the weight of this glimpse (started at 1)
        f_k = sigmoid(f_map([LN(s_k-1), LN(e_k)]))            how much of the memory is kept (started at 0.9975)
        A_k = f_k A_k-1 + w_k e_k        B_k = f_k B_k-1 + w_k        s_k = A_k / B_k        cls = s_k + mlp(LN(s_k))
    The memory is the pair (A, B), a tensor of shape (batch, 2, D). It is empty before the first glimpse, so s_1 = e_1. It is
    carried from glimpse to glimpse and from frame to frame beside the canvas (step). At the start of training it is the mean
    evidence of the glimpses. w lets a glimpse count for more or less, and f lets the memory fade when the scene changes. The
    CLS of a box is not accumulated, because the canvas it reads already is.

    Everything runs in float32, outside autocast."""

    def __init__(self, D, cdim, mode, heads=8, acc=False):
        super().__init__()
        assert mode in ("glimpse", "canvas", "both"), f"cls_out {mode!r}: glimpse, canvas or both"
        self.use_g, self.use_c, self.h = mode in ("glimpse", "both"), mode in ("canvas", "both"), heads
        if self.use_g:
            self.ln_g, self.g_map = nn.LayerNorm(D), nn.Linear(D, D)
        if self.use_c:
            self.ln_c, self.c_map = nn.LayerNorm(cdim), nn.Linear(cdim, D)
            self.q_scene = nn.Parameter(torch.zeros(1, 1, cdim))
            self.q_box = nn.Parameter(torch.zeros(1, 1, cdim))
        self.ln_h = nn.LayerNorm(D)
        self.mlp = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
        self.acc = acc
        if acc:                                          # made last, so that the parts above start as they do without it
            self.ln_e, self.ln_s = nn.LayerNorm(D), nn.LayerNorm(D)
            self.w_map, self.f_map = nn.Linear(D, D), nn.Linear(2 * D, D)
            nn.init.zeros_(self.w_map.weight); nn.init.constant_(self.w_map.bias, math.log(math.e - 1))   # softplus: 1
            nn.init.zeros_(self.f_map.weight); nn.init.constant_(self.f_map.bias, 6.0)                    # sigmoid: 0.9975

    def pool(self, rows, q, keep=None):
        """Return the pooled rows, (B, n, cdim). rows (B, M, cdim). q (1, 1, cdim): a learned query. keep (B, n, M) bool: the
        rows of each of the n pools, or None to use every row (n = 1)."""
        B, n = rows.shape[0], (1 if keep is None else keep.shape[1])
        x = heads(self.ln_c(rows), self.h)                                         # (B, H, M, cdim / H)
        o = F.scaled_dot_product_attention(heads(q.expand(B, n, -1), self.h), x, x, attn_mask=None if keep is None else keep[:, None])
        return unheads(o)

    def evidence(self, rows, g=None):
        """Return (B, D), the evidence of one glimpse for the CLS of the scene (h in the class docstring). It runs in float32,
        so call it outside autocast."""
        h = 0
        if self.use_g:
            assert g is not None, "cls_out glimpse or both: the glimpse's CLS is needed (Glimpser.cls = True gives g['cls'])"
            h = h + self.g_map(self.ln_g(g.float()))
        if self.use_c:
            h = h + self.c_map(self.pool(rows.float(), self.q_scene)[:, 0])
        return h

    def forward(self, rows, g=None):
        """Return (B, D), the CLS of the scene from this glimpse alone. rows (B, M, cdim): the registers and cells of the
        canvas. g (B, D): the CLS of the glimpse."""
        with torch.autocast(rows.device.type, enabled=False):
            h = self.evidence(rows, g)
            return h + self.mlp(self.ln_h(h))

    def step(self, rows, g=None, mem=None):
        """Run one glimpse. Returns the CLS of the scene (B, D) and the memory after the glimpse. Without acc the CLS comes from
        forward and the memory is None. With acc (class docstring, "Accumulating"), mem (B, 2, D) is the memory before the
        glimpse, or None when it is empty. It is updated with the evidence of the glimpse, and the CLS is read from it."""
        if not self.acc:
            return self.forward(rows, g), None
        with torch.autocast(rows.device.type, enabled=False):
            e = self.evidence(rows, g)
            le = self.ln_e(e)
            w = F.softplus(self.w_map(le))
            if mem is None:
                A, Bw = w * e, w
            else:
                A0, B0 = mem[:, 0].float(), mem[:, 1].float()
                f = torch.sigmoid(self.f_map(torch.cat([self.ln_s(A0 / (B0 + 1e-6)), le], -1)))
                A, Bw = f * A0 + w * e, f * B0 + w
            s = A / (Bw + 1e-6)
            return s + self.mlp(self.ln_h(s)), torch.stack([A, Bw], 1)

    def boxes(self, rows, keep):
        """Return (B, n, D), the CLS of each box. rows (B, M, cdim). keep (B, n, M) bool: the rows of each of the n boxes."""
        assert self.use_c, "a box's CLS: with cls_out canvas or both"
        with torch.autocast(rows.device.type, enabled=False):
            h = self.c_map(self.pool(rows.float(), self.q_box, keep))
            return h + self.mlp(self.ln_h(h))


class FeatCanvas(nn.Module):
    def __init__(self, c: Cfg = Cfg()):
        super().__init__()
        self.c = c
        d, D = c.width, c.cdim
        H, hd = c.cheads, D // c.cheads
        assert D % H == 0 and hd % 4 == 0, f"cdim {D}: the read and write's {H} heads must be a multiple of 4 wide"
        if c.core:                                                                 # the core: the features go in as they are
            assert c.tok_in == d == c.tdim and d % c.heads == 0, "the core: width = the token features = the target's width"
            self.inp = nn.Identity()
        else:
            self.inp = nn.Sequential(nn.Linear(c.tok_in, d), nn.LayerNorm(d))     # the input map
        if c.size_term:                                  # made here, so that the random weights drawn after it are
            assert c.core, "the size term: with the core"                         # those of earlier runs
            self.sz = nn.Linear(9, c.tok_in)                                      # the size term (module docstring), started at 0
            nn.init.zeros_(self.sz.weight); nn.init.zeros_(self.sz.bias)
        self.B = Block(c)                                                          # the token block
        assert c.read or c.core, "no read: with the core"
        if c.read:
            self.r_ln_q, self.r_ln_kv = nn.LayerNorm(d), nn.LayerNorm(D)           # the read
            self.r_q, self.r_o = nn.Linear(d, D), nn.Linear(D, d)
        self.w_ln_q, self.w_ln_kv = nn.LayerNorm(D), nn.LayerNorm(d)               # the write
        self.w_k, self.w_v = nn.Linear(d, D), nn.Linear(d, D)
        if not c.core:
            self.w_skip = nn.Sequential(nn.LayerNorm(c.tok_in), nn.Linear(c.tok_in, D))   # the direct path into the write values
            nn.init.zeros_(self.w_skip[1].weight); nn.init.zeros_(self.w_skip[1].bias)
        if c.null:
            self.w_null = nn.Parameter(torch.zeros(1, H, 1, hd))                  # null slot key (no rotation). Its value is 0
        if c.write_plain:                                                          # the textbook write (Cfg.write_plain)
            assert c.core and not c.null, "write_plain: with the core and without the null slot"
            self.w_q, self.w_o = nn.Linear(D, D), nn.Linear(D, D)
            if c.write_mlp:
                self.w_ln_m = nn.LayerNorm(D)
                self.w_mlp = nn.Sequential(nn.Linear(D, int(c.mlp * D)), nn.GELU(), nn.Linear(int(c.mlp * D), D))
        for n in (("r_qc", "r_kc") if c.read else ()) + ("w_qc", "w_kc") if c.loc_terms else ():   # position-only terms (none with loc_terms False)
            if c.rope_loc_fixed:                                                  # held at rope_loc: buffers, kept in checkpoints
                self.register_buffer(n, torch.full((1, H, 1, hd), c.rope_loc))
            else:
                setattr(self, n, nn.Parameter(torch.full((1, H, 1, hd), c.rope_loc)))
        self.c0_reg = nn.Parameter(torch.randn(1, c.regs, D))                     # the start canvas
        self.c0_cell = nn.Parameter(torch.randn(1, 1, D))
        if c.head_ln:                                                              # the read-out: the LayerNorm only
            assert D == c.tdim, f"head_ln: the canvas as wide as the target ({c.tdim}), not {D}"
            self.head = nn.Sequential(nn.LayerNorm(D))
        else:
            self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, c.tdim))       # the read-out
        self.dmap = nn.Linear(c.tdim, D)
        self.register_buffer("periods", make_rope_periods(head_dim=hd, base=c.rope_base, device="cpu"), persistent=False)
        self.register_buffer("cell_pos", cell_positions(grid=c.grid), persistent=False)   # (G*G, 2)
        assert c.tb_rope in ("", "2d", "every3"), f"tb_rope {c.tb_rope!r}: none, 2d or every3"
        assert c.core or not (c.tb_rope or c.rw_size or not c.loc_terms), "tb_rope, rw_size, no position-only terms: with the core"

        def every3(n_pairs):                             # the pairs m % 3 == 2, and their periods from 2 to 32 (1 elsewhere)
            pick = torch.arange(n_pairs) % 3 == 2
            ns = int(pick.sum())
            per = torch.ones(n_pairs)
            per[pick] = 2.0 * (32.0 / 2.0) ** (torch.arange(ns, dtype=torch.float32) / (ns - 1))
            return pick, per
        if c.rw_size:                                    # the read and the write (module docstring)
            pick, per = every3(hd // 2)
            self.register_buffer("rw_pick", pick, persistent=False)
            self.register_buffer("rw_per", per, persistent=False)
        if c.tb_rope:                                    # the token block
            hb = c.width // c.heads
            self.register_buffer("tb_periods", make_rope_periods(head_dim=hb, base=c.rope_base, device="cpu"), persistent=False)
            if c.tb_rope == "every3":
                pick, per = every3(hb // 2)
                self.register_buffer("tb_pick", pick, persistent=False)
                self.register_buffer("tb_per", per, persistent=False)
        self.npre = c.regs + (1 if c.cls else 0)                                  # rows before the cells: the CLS state, the registers
        if c.cls:
            assert c.core, "the CLS state: with the core"
            self.cls0 = nn.Parameter(torch.randn(1, 1, c.tdim))                   # the CLS state before the first glimpse
            self.cls_head = nn.Sequential(nn.LayerNorm(c.tdim), nn.Linear(c.tdim, c.tdim))   # its read-out
        if c.cls_out:                                    # the CLS read-out: made last, so that every other weight starts with
            assert c.core and not c.cls, "cls_out: with the core, not with the CLS state"   # the values it has without it
            self.clsr = ClsReadout(c.tdim, D, c.cls_out, c.cheads, acc=c.cls_acc)
        assert c.cls_out or not c.cls_acc, "cls_acc: with cls_out"
        if c.write_gate:                                 # made last so all existing weights keep identical init
            assert c.core and not c.write_plain, "write_gate: with the core and not write_plain"
            self.wg_ln_c = nn.LayerNorm(D)
            self.wg_ln_u = nn.LayerNorm(D)
            self.wg_in = nn.Linear(3 * D, 64)
            self.wg_out = nn.Linear(64, 2 * D)
            nn.init.zeros_(self.wg_out.weight)
            with torch.no_grad():
                self.wg_out.bias[:D].fill_(-4.0)         # keep_g = 1 - sigmoid(-4) ~= 0.982 at step 0
                self.wg_out.bias[D:].fill_(0.0)          # write_g = 2 * sigmoid(0) = 1.000 at step 0

    # -------------------------------------------------------------------------------------------- pieces
    def norm_cells(self, C):
        """Scale every cell and register to RMS rho_c."""
        return C * (self.c.rho_c * torch.rsqrt(C.float().pow(2).mean(-1, keepdim=True).clamp(min=1e-12))).to(C.dtype)

    def rescale(self, C):
        """Rescale the canvas, with every cell and register scaled to RMS rho_c. With global_rescale there is one factor per
        scene, so that the RMS over every row and channel is rho_c. With no_rescale the canvas is returned unchanged."""
        if self.c.no_rescale:
            return C
        if self.c.global_rescale:
            return C * (self.c.rho_c * torch.rsqrt(C.float().pow(2).mean((1, 2), keepdim=True).clamp(min=1e-12))).to(C.dtype)
        return self.norm_cells(C)

    def start(self, B):
        """Return (B, R + G*G, D), the canvas before any glimpse (one learned cell repeated, and the learned registers)."""
        G2 = self.c.grid * self.c.grid
        C = self.rescale(torch.cat([self.c0_reg.expand(B, -1, -1), self.c0_cell.expand(B, G2, -1)], 1))
        if self.c.cls:                                                             # the CLS state first, at RMS 1 over its values
            c0 = self.cls0 * torch.rsqrt(self.cls0.float().pow(2).mean(-1, keepdim=True).clamp(min=1e-12)).to(self.cls0.dtype)
            C = torch.cat([F.pad(c0, (0, C.shape[-1] - c0.shape[-1])).expand(B, 1, -1).to(C.dtype), C], 1)
        return C

    def cells(self, C):
        return C[:, self.npre:]

    def predict_cls(self, C):
        """Return (B, D), the read-out of the CLS state (Cfg.cls). Its target is the standardised DINOv3 CLS token."""
        return self.cls_head(C[:, 0, :self.c.tdim])

    def predict(self, C):
        """Return (B, G*G, D), the read-out of every cell. Its target is the standardised teacher feature of the cell's patch."""
        return self.head(self.cells(C))

    def predict_cls_out(self, C, g=None, detach=True):
        """Return (B, D), the CLS read-out after a glimpse (Cfg.cls_out, ClsReadout). It predicts the teacher's standardised CLS
        of the scene. C: the canvas left by the glimpse. g: the geometry of the glimpse. Its "cls" is the encoder's CLS of
        the glimpse. detach: detach the inputs of the read-out, so that a loss on it trains only the read-out
        (train_canvas.py without --cls-grad)."""
        gc = None if g is None else g.get("cls")
        if detach:
            C, gc = C.detach(), (None if gc is None else gc.detach())
        return self.clsr(C, gc)

    def cls_step(self, C, g=None, mem=None, detach=True):
        """Run one glimpse of the CLS read-out. Returns the standardised CLS of the scene (B, D) and the memory of the read-out
        after the glimpse.

        C: the canvas left by the glimpse. g: its geometry (g["cls"]). mem: the memory before the glimpse, (B, 2, D), or None
        before the first glimpse. Without Cfg.cls_acc the CLS comes from predict_cls_out and the memory stays None. With it, you
        carry the memory from glimpse to glimpse and from frame to frame, as you carry the canvas. detach: as in
        predict_cls_out. The memory itself is not detached, so a loss on a later glimpse reaches the read-out through the
        earlier ones."""
        gc = None if g is None else g.get("cls")
        if detach:
            C, gc = C.detach(), (None if gc is None else gc.detach())
        return self.clsr.step(C, gc, mem)

    def box_rows(self, boxes):
        """Return (B, n, R + G*G) bool, the cells whose centres are inside each box, and no register. When no centre is inside a
        box, the cell nearest to the centre of the box is used. boxes (B, n, 4): x0, y0, x1, y1 in scene px."""
        S = self.c.cell_px * self.c.grid
        cy, cx = ((self.cell_pos + 1) * (S / 2)).unbind(-1)                        # (G*G,) cell centres in scene px
        b = boxes.float()
        inside = (cx >= b[..., 0:1]) & (cx < b[..., 2:3]) & (cy >= b[..., 1:2]) & (cy < b[..., 3:4])    # (B, n, G*G)
        mid = torch.stack([(b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2], -1)                 # (B, n, 2)
        near = ((cx - mid[..., 0:1]).pow(2) + (cy - mid[..., 1:2]).pow(2)).argmin(-1, keepdim=True)
        inside = inside | (~inside.any(-1, keepdim=True) & (torch.arange(cx.shape[0], device=cx.device) == near))
        return F.pad(inside, (self.npre, 0))

    def predict_box_cls(self, C, boxes, detach=True):
        """Return (B, n, D), the CLS read-out of n boxes of the scene (ClsReadout.boxes). Each one predicts the teacher's
        standardised CLS of the box crop, from the cells of the canvas C inside the box. boxes (B, n, 4): x0, y0, x1, y1 in
        scene px."""
        return self.clsr.boxes(C.detach() if detach else C, self.box_rows(boxes))

    def dino_canvas(self, t_std, C_regs):
        """Make a canvas directly from the teacher features. The cells are dmap(t), rescaled per cell, and the registers are the
        given ones. With global_rescale the registers and dmap(t) are rescaled together by the one factor of the scene, as
        the start canvas and the writes are."""
        if self.c.global_rescale:
            return self.rescale(torch.cat([C_regs[:, :self.npre], self.dmap(t_std)], 1))
        return torch.cat([C_regs[:, :self.npre], self.norm_cells(self.dmap(t_std))], 1)

    def dmap_loss(self, t_std):
        """Return the loss that makes head(rescale(dmap(t))) give back t. The head is held fixed for this loss."""
        z = self.norm_cells(self.dmap(t_std))
        ln = self.head[0]
        y = F.layer_norm(z, ln.normalized_shape, ln.weight.detach(), ln.bias.detach(), ln.eps)
        if len(self.head) > 1:                                                     # not with head_ln
            lin = self.head[1]
            y = F.linear(y, lin.weight.detach(), lin.bias.detach())
        return (y.float() - t_std).pow(2).mean()

    def _rms_valid(self, x, vm):
        n = vm.sum((1, 2), keepdim=True).clamp(min=1) * x.shape[-1]
        return torch.sqrt((x.float().pow(2) * vm).sum((1, 2), keepdim=True) / n).clamp(min=1e-6)

    @staticmethod
    def _rope_every3(pos, l, periods, pick, per):
        """Return the axial table for pos (B, n, 2), which is (row, col), already scaled. The pairs in pick are rotated by the
        size angle 2 pi l / per in place of position. l is (B, n)."""
        ang = (2 * math.pi * pos.unsqueeze(-1) / periods).flatten(-2, -1)               # (B, n, hd / 2), as compute_2d_rope
        ang = torch.where(pick, 2 * math.pi * l.float()[..., None] / per, ang).tile((2,))
        return RoPE(sin=torch.sin(ang).unsqueeze(1), cos=torch.cos(ang).unsqueeze(1))

    def _geom(self, g):
        """Build the RoPE tables of the tokens and of the cells, and the token keep mask, once per glimpse. With tb_rope the
        result also holds the table of the tokens for the token block ("rope_b")."""
        c = self.c
        if not (c.rw_size or c.tb_rope):
            return {"keep": g["valid"],
                    "rope_t": compute_2d_rope(positions=g["pos"] * c.rope_scale, periods=self.periods),
                    "rope_c": compute_2d_rope(positions=self.cell_pos[None] * c.rope_scale, periods=self.periods)}
        pt, pc = g["pos"] * c.rope_scale, self.cell_pos[None] * c.rope_scale
        out = {"keep": g["valid"]}
        if c.rw_size:                                    # every third pair: the size, the rest the position
            lt = torch.log2(g["size"].float() / 16)                                                  # (B, N)
            lc = torch.full(pc.shape[:2], math.log2(c.cell_px / 16), device=pc.device)               # the cells: 0 at 16 px
            out["rope_t"] = self._rope_every3(pt, lt, self.periods, self.rw_pick, self.rw_per)
            out["rope_c"] = self._rope_every3(pc, lc, self.periods, self.rw_pick, self.rw_per)
        else:
            out["rope_t"] = compute_2d_rope(positions=pt, periods=self.periods)
            out["rope_c"] = compute_2d_rope(positions=pc, periods=self.periods)
        pb = g["pos_gl"] * c.rope_scale if c.tb_glimpse else pt   # the token block in the glimpse's own frame
        if c.tb_rope == "2d":
            out["rope_b"] = compute_2d_rope(positions=pb, periods=self.tb_periods)
        elif c.tb_rope == "every3":
            out["rope_b"] = self._rope_every3(pb, torch.log2(g["size"].float() / 16), self.tb_periods, self.tb_pick, self.tb_per)
        return out

    def write(self, C_in, h, geo, Cq, raw):
        """Return rescale(C_in + the write). The cells and registers of Cq query the tokens h (B, N, width). raw (B, N, tok_in):
        the input features of the tokens, for the direct path into the write values. It is None in the core, which has no
        direct path."""
        c = self.c
        if c.write_plain:
            return self._write_plain(C_in, h, geo, Cq)
        q = heads(self.w_ln_q(Cq), c.cheads)                                     # (B, H, R+G2, 128)
        kv = self.w_ln_kv(h)
        k, v = self.w_k(kv), self.w_v(kv)
        if raw is not None:
            v = v + self.w_skip(raw).to(v.dtype)
        k, v = heads(k, c.cheads), heads(v, c.cheads)
        if c.loc_terms:
            q, k = q + self.w_qc.to(q.dtype), k + self.w_kc.to(k.dtype)
        keep = geo["keep"][:, None, None, :]                                     # (B, 1, 1, N)
        if c.null:
            k = torch.cat([self.w_null.expand(k.shape[0], -1, -1, -1).to(k.dtype), k], 2)   # the null slot first: not rotated
            v = torch.cat([torch.zeros_like(v[:, :, :1]), v], 2)
            keep = torch.cat([torch.ones_like(keep[..., :1]), keep], -1)
        q, k = apply_2d_rope(q, geo["rope_c"]), apply_2d_rope(k, geo["rope_t"])
        o = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), attn_mask=keep)
        u = unheads(o)
        if c.write_gate:
            cn, un = self.wg_ln_c(C_in), self.wg_ln_u(u)
            hg = F.gelu(self.wg_in(torch.cat([cn, un, cn * un], -1)))
            f_logit, w_logit = self.wg_out(hg).chunk(2, dim=-1)
            keep_g = (1.0 - torch.sigmoid(f_logit.float())).to(C_in.dtype)
            write_g = (2.0 * torch.sigmoid(w_logit.float())).to(u.dtype)
            return self.rescale(keep_g * C_in + write_g * u)
        return self.rescale(C_in + u)

    def _write_plain(self, C_in, h, geo, Cq):
        """Run the write of Cfg.write_plain. With x = C_in + W_o attn(W_q LN(Cq), W_k LN(h), W_v LN(h)), returns rescale(x +
        MLP(LN(x))), or rescale(x) without Cfg.write_mlp. The queries and keys carry the RoPE of the cells and of the tokens,
        as in the write. The registers are not rotated, and the invalid tokens are masked."""
        c = self.c
        q = heads(self.w_q(self.w_ln_q(Cq)), c.cheads)
        kv = self.w_ln_kv(h)
        k, v = heads(self.w_k(kv), c.cheads), heads(self.w_v(kv), c.cheads)
        if c.loc_terms:
            q, k = q + self.w_qc.to(q.dtype), k + self.w_kc.to(k.dtype)
        keep = geo["keep"][:, None, None, :]
        q, k = apply_2d_rope(q, geo["rope_c"]), apply_2d_rope(k, geo["rope_t"])
        o = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), attn_mask=keep)
        x = C_in + self.w_o(unheads(o))
        if c.write_mlp:
            x = x + self.w_mlp(self.w_ln_m(x))
        return self.rescale(x)

    def read(self, C, h, geo, vm):
        """Return (B, N, width), what each valid token reads from the canvas C (0 for invalid tokens)."""
        c = self.c
        q = heads(self.r_q(self.r_ln_q(h)), c.cheads)
        kv = heads(self.r_ln_kv(C), c.cheads)
        k = kv
        if c.loc_terms:
            q, k = q + self.r_qc.to(q.dtype), kv + self.r_kc.to(kv.dtype)
        q, k = apply_2d_rope(q, geo["rope_t"]), apply_2d_rope(k, geo["rope_c"])
        o = F.scaled_dot_product_attention(q, k.to(q.dtype), kv.to(q.dtype))
        return self.r_o(unheads(o)) * vm

    # -------------------------------------------------------------------------------------------- one glimpse
    def glimpse(self, C_in, feats, g, passes=1, pass_out=None):
        """Run one glimpse. Returns the canvas after the glimpse and the final state of the tokens.

        C_in (B, R+G2, D): the canvas before the glimpse. feats (B, N, tok_in): the token features of the glimpse. g: the
        geometry of the glimpse (fovea.geometry: valid, pos). pass_out (the core): a list that receives the canvas after each
        pass, for a loss on every pass."""
        c = self.c
        if c.core:
            return self._glimpse_core(C_in, feats, g, passes, pass_out)
        vm = g["valid"].float()[..., None]
        u = self.inp(feats) * vm
        geo = self._geom(g)
        h = c.rho * u / self._rms_valid(u, vm)
        C = C_in
        for _ in range(passes):
            C = self.write(C_in, h, geo, Cq=C, raw=feats)
            x = u + self.read(C, h, geo, vm)
            y = self.B(h + x, geo["keep"]) * vm
            h = c.rho * y / self._rms_valid(y, vm)
        return self.write(C_in, h, geo, Cq=C, raw=feats), h

    def _glimpse_core(self, C, feats, g, passes, pass_out=None):
        """Run the core (module docstring). It does `passes` rounds of read, B, write and rescale, each starting from the canvas
        left by the one before."""
        vm = g["valid"].float()[..., None]
        if self.c.size_term and not self.c.size_in_enc:                            # the size term (module docstring)
            x = (feats + self.sz(size_feats(g["size"]).to(self.sz.weight.dtype))) * vm
        else:
            x = feats * vm
        geo = self._geom(g)
        if self.c.cls:
            return self._glimpse_core_cls(C, x, geo, vm, passes, pass_out)
        h = x
        for _ in range(passes):
            r = self.read(C, x, geo, vm) if self.c.read else 0                    # Cfg.read False: no read
            h = self.B(x + r, geo["keep"], geo.get("rope_b")) * vm
            C = self.write(C, h, geo, Cq=C, raw=None)
            if pass_out is not None:
                pass_out.append(C)
        return C, h

    def _glimpse_core_cls(self, C, x, geo, vm, passes, pass_out=None):
        """Run the core with the CLS state: split off the first row, run the passes on [c, x], and put c back."""
        D, T = C.shape[-1], self.c.tdim
        cv, C = C[:, 0, :T], C[:, 1:]
        join = lambda C, cv: torch.cat([F.pad(cv, (0, D - T))[:, None].to(C.dtype), C], 1)
        vmc = torch.cat([torch.ones_like(vm[:, :1]), vm], 1)
        keep = torch.cat([torch.ones_like(geo["keep"][:, :1]), geo["keep"]], 1)
        h = x
        for _ in range(passes):
            xc = torch.cat([cv[:, None].to(x.dtype), x], 1)                       # c has no position, so its row is not rotated
            r = self.read(C, xc, geo, vmc) if self.c.read else 0
            y = self.B(xc + r, keep, geo.get("rope_b")) * vmc                     # tb_rope: the row of c is not rotated
            cv = y[:, 0] * torch.rsqrt(y[:, 0].float().pow(2).mean(-1, keepdim=True).clamp(min=1e-12)).to(y.dtype)
            h = y[:, 1:]
            C = self.write(C, h, geo, Cq=C, raw=None)
            if pass_out is not None:
                pass_out.append(join(C, cv))
        return join(C, cv), h


def size_feats(side):
    """Map box sides (B, N) in scene px to (B, N, 9): l = log2(side / 16), and sin and cos of pi l / k for k = 1, 2, 4, 8."""
    l = torch.log2(side.float() / 16)
    return torch.cat([l[..., None]] + [f(math.pi * l / k)[..., None] for k in (1, 2, 4, 8) for f in (torch.sin, torch.cos)], -1)


# Training arguments that do not change what a trained model computes: the training data, schedule, losses, optimiser,
# glimpse sampling, validation and logging. Fine-tuning on token sets belongs here too, because it trains the same model
# on other token sets. check_args lets these arguments have any value. Every other argument is read or checked below, or
# refused when it is on. An option that this code does not have is therefore refused, not ignored.
TRAINING_ONLY = {
    "name", "seed", "steps", "batch", "workers", "glances", "glimpses", "warm_max", "p_stay", "p_return", "p_rep", "rep_max",
    "p_cut", "ng_min", "ng_max", "nd", "dinostart", "order", "enc", "lr", "lr_pre", "lr_enc", "wd", "wd_norms", "warmup",
    "clip", "dmap_w", "pass_loss", "pass_weights", "perturb", "video", "video_mix", "vid_frames", "vid_warm", "vid_speeds",
    "vid_steps", "vid_p", "vid_glances", "vid_glimpses", "loops", "loops_last", "fp", "no_ac_cache", "damage", "cls_w",
    "ckpt_passes", "canvas_from", "inp_first", "init", "init_block", "encoder_from", "stats", "fit_stats",
    "fit_stats_if_missing", "val_every", "depth_every", "val_scenes", "small", "log_every", "eval_only", "data", "data_kind",
    "dinov3", "out_root", "stage", "frame", "fill_centre", "teach_px", "finetune_from", "ft_lr_scale", "finetune_src_step",
    "tile", "tile_probs", "tile_zoom1", "tile_cap", "tile_levels", "tile_plain",
    "cls_grad", "cls_boxes", "cls_only",                              # training of the CLS read-out (cls_out, cls_acc: read below)
    "recipe",                                                          # named defaults of older runs (the options are recorded)
    "rescale_mode", "enc_pos", "damage_kinds", "damage_kind_ids",      # the train_canvas.py names of options recorded as
                                                                       # no_rescale, global_rescale, enc_pos_scene, enc_pos_corner
                                                                       # (read below), and the kinds of damage (training only)
    "lr_lora",                                                         # a learning rate of LoRA runs (enc_lora is refused)
    "zoom_in_out",                                                     # the name in this code for zoom = inout2 (read below)
    "box_soft", "cmix_r", "cs_rope_mixed", "pre_loss",                 # used only with an option refused below (box, cmix,
}                                                                      # core_cs, motion)
ZOOM_TRAINED = ("", "out2", "in2", "inout2")     # the training zoom settings that this code can load (fovea.py)


def check_args(args, what):
    """Refuse a checkpoint if its run used options that this code does not have. Every argument of a run is read, checked here
    or listed in TRAINING_ONLY. Any other argument is refused when it is on."""
    args = args or {}
    core = bool(args.get("core"))
    plain = core and bool(args.get("enc_dv3"))           # the one-stage model: the tokens are the backbone features, with no head
    bname = args.get("backbone") or backbones.DEFAULT    # another backbone (avit/backbones.py), D wide
    if bname not in backbones.REGISTRY:
        raise SystemExit(f"{what} was trained with the backbone {bname!r}, which this code does not have "
                         f"({', '.join(backbones.REGISTRY)})")
    bb = backbones.get(bname)
    D = bb.width
    want = {"rw": "rope", "rope_mixed": False, "level": False, "cself": False, "token_loop": False,
            "block_qknorm": True, "block_gates": True, "write_skip": not core, "box": False, "acc": False, "ctx": 0,
            "enc_reads": "", "cmix": False, "tok768": plain, "strides": [1, 2, 4, 6, 8], "grids": [4, 4, 6, 8, 10],
            "inp_ln": False, "no_prov": False, "enc_glob": False, "c0_grid": False, "motion": "none",
            "core_cs": False, "cs_rope_scale": 0.0, "rescale_after": False,
            "rho_pass": False, "rho_c": 1.0, "rope_size": False, "rope_values": False, "squash": False,
            "loss_weight": "none", "gram": 0.0, "ema": 0.0, "enc_rope_size_learn": False, "no_tok_lin": False}
    if not core:
        want.update({"no_null": False, "rope_loc_fixed": False})
    if plain:                                            # no head
        want["tok_head"] = False
    if core:                                             # token block of the core: any depth, qk-norm and gates on or off
        want.pop("block_qknorm"), want.pop("block_gates")
    bad = {k: (args[k], v) for k, v in want.items() if k in args and args[k] not in (v, None)}
    read = {"core", "enc_dv3", "width", "cdim", "head_ln", "cls", "size_term", "size_in_encoder", "no_null", "rope_loc_fixed",
            "rope_scale", "rope_loc", "enc_rope_size", "enc_rope_size_pairs", "enc_rope_size_pmin", "enc_rope_size_pmax",
            "enc_rope_size_ramp", "enc_pos_learned", "drop_levels", "fill", "scene", "canvas_grid", "crop", "zoom",
            "oracle_tokens", "encoder_kind", "unf", "passes", "pass1", "test_passes", "tok_head", "backbone",
            "tb_rope", "rw_rope_size", "enc_rope_size_strength", "rw_rope_dv3", "no_rescale", "global_rescale",
            "enc_pos_scene", "enc_pos_corner", "tb_pos_glimpse", "block_depth", "block_qknorm", "block_gates",
            "canvas_read", "write_plain", "write_plain_mlp", "write_gate", "cls_out", "cls_acc"}   # read or checked
    off = (None, False, 0, 0.0, "", "none", [])
    for k in sorted(set(args) - set(want) - read - TRAINING_ONLY):
        if args[k] not in off:
            bad[k] = (args[k], "off: an option this code does not know")
    if (args.get("zoom") or "") not in ZOOM_TRAINED:     # any other zoom setting of training: not in this code
        bad["zoom"] = (args.get("zoom"), " or ".join(repr(z) for z in ZOOM_TRAINED))
    if args.get("encoder_kind") not in (None, "dv3"):    # STT-B as the encoder: not here (FoveatedDINOv3 only)
        bad["encoder_kind"] = (args.get("encoder_kind"), "dv3")
    if plain and "unf" in args and not args["unf"]:      # an encoder held at DINOv3's weights is not in the checkpoint
        bad["unf"] = (args["unf"], "above 0 (a trained encoder, saved in the checkpoint)")
    if args.get("enc_pos_learned") and (not plain or args.get("enc_rope_size")):
        bad["enc_pos_learned"] = (True, "with the one-stage model, not with enc_rope_size")
    if args.get("enc_pos_scene") and (not plain or args.get("enc_pos_learned") or args.get("enc_rope_size_ramp")):
        bad["enc_pos_scene"] = (True, "with the one-stage model, not with STT's learned positions or the ramp")
    if args.get("tb_pos_glimpse") and (args.get("tb_rope") or "") not in ("2d", "every3"):
        bad["tb_pos_glimpse"] = (True, "with tb_rope 2d or every3")
    if args.get("enc_pos_corner") and not args.get("enc_pos_scene"):
        bad["enc_pos_corner"] = (True, "with enc_pos_scene")
    frame_of(args)                                       # one of the frames here (fovea.py)
    if int(args.get("cdim") or 1024) not in ((1024, D) if core else (1024,)):
        bad["cdim"] = (args.get("cdim"), f"1024, or {D} with the core")
    if args.get("head_ln") and int(args.get("cdim") or 1024) != D:
        bad["head_ln"] = (True, f"with cdim {D}")
    w = args.get("width") or 0
    if w not in ((D,) if core else (0, 384)):
        bad["width"] = (w, D if core else 384)
    if bname != backbones.DEFAULT:                       # another backbone: the one-stage model only
        if not plain:
            bad["backbone"] = (bname, "with the core in one stage")
        if args.get("cls") or args.get("enc_pos_learned") or args.get("enc_rope_size_ramp"):
            bad["backbone"] = (bname, "not with the CLS state, STT's learned positions or the ramp (DINOv3 ViT-B/16 only)")
        if args.get("enc_rope_size") and (not bb.rope or (bb.family != "dinov3" and args.get("enc_rope_size_pairs") != "every3")):
            bad["enc_rope_size"] = (True, f"with a RoPE backbone ({bname}: {'every3 only' if bb.rope else 'none'})")
    if args.get("cls") and not core:
        bad["cls"] = (True, "with the core only")
    if (args.get("cls_out") or "") not in ("", "glimpse", "canvas", "both"):       # the CLS read-out (ClsReadout)
        bad["cls_out"] = (args.get("cls_out"), "none, glimpse, canvas or both")
    elif args.get("cls_out") and (not plain or args.get("cls") or bb.family != "dinov3"):
        bad["cls_out"] = (args.get("cls_out"), "with the one-stage model and a DINOv3 backbone, not with the CLS state")
    if args.get("cls_acc") and not args.get("cls_out"):                            # the memory of the read-out
        bad["cls_acc"] = (True, "with cls_out")
    if args.get("size_term") and not core:
        bad["size_term"] = (True, "with the core only")
    if args.get("enc_dv3") and not core:
        bad["enc_dv3"] = (True, "with the core only")
    if (args.get("size_in_encoder") or args.get("enc_rope_size")) and not plain:
        bad["size_in_encoder / enc_rope_size"] = (True, "with the one-stage model only")
    if args.get("enc_rope_size") and (args.get("enc_rope_size_pairs") or "add") not in ("add", "every3", "slow"):
        bad["enc_rope_size_pairs"] = (args.get("enc_rope_size_pairs"), "add, every3 or slow")
    if (args.get("tb_rope") or "") not in ("", "2d", "every3"):       # the token block's RoPE
        bad["tb_rope"] = (args.get("tb_rope"), "none, 2d or every3")
    if (args.get("tb_rope") or args.get("rw_rope_size")) and not core:
        bad["tb_rope / rw_rope_size"] = (True, "with the core only")
    if args.get("rw_rope_dv3") and not core:                          # positions in DINOv3's units (cfg_from_args)
        bad["rw_rope_dv3"] = (True, "with the core only")
    if args.get("canvas_read") is False and not core:                 # no read (Cfg.read)
        bad["canvas_read"] = (False, "with the core only")
    if int(2 if args.get("block_depth") is None else args["block_depth"]) < 0:
        bad["block_depth"] = (args["block_depth"], "0 or more")
    if args.get("no_rescale") or args.get("global_rescale"):          # the rescaling ablations (module docstring)
        if not core or args.get("cls") or (args.get("no_rescale") and args.get("global_rescale")):
            bad["no_rescale / global_rescale"] = (True, "one of them, with the core and without the CLS state")
    if args.get("enc_rope_size_strength") not in (None, 1.0):         # another strength of the size rotation: not in this code
        bad["enc_rope_size_strength"] = (args.get("enc_rope_size_strength"), "1.0 (the encoder's size rotation at another strength is not in this code)")
    if (args.get("drop_levels") or "") != ("0" if args.get("fill") else ""):
        bad["drop_levels"] = (args.get("drop_levels"), "0 with the filled centre, else none")
    if bad:
        raise SystemExit(f"{what} was trained with options this code does not have: " +
                         ", ".join(f"{k}={x} (need {y})" for k, (x, y) in bad.items()))


def cfg_from_args(args, state=None):
    """Return the configuration of the model from the args of a run, as stored in its checkpoints. state: the canvas model
    weights of the run (the "model" of a checkpoint). With them, a run trained with --rope-loc 0 is built with the
    position-only terms when its weights hold them, and without the terms when they do not."""
    args = args or {}
    bb = backbones.of_args(args)
    rl = float(args.get("rope_loc", 0.8))               # position-only terms: with rope_loc > 0.
    loc = rl > 0 if state is None else (rl != 0 or "r_qc" in state)   # With the weights given: whatever they hold
    core = dict(core=True, width=bb.width, heads=bb.heads, tok_in=bb.width, tdim=bb.width, cls=bool(args.get("cls")),
                size_term=bool(args.get("size_term")),
                size_in_enc=bool(args.get("size_in_encoder")),
                null=not args.get("no_null"), rope_loc_fixed=bool(args.get("rope_loc_fixed")),
                cdim=int(args.get("cdim") or 1024), head_ln=bool(args.get("head_ln")),
                depth=int(2 if args.get("block_depth") is None else args["block_depth"]), qknorm=args.get("block_qknorm", True) is not False,
                gates=args.get("block_gates", True) is not False, read=args.get("canvas_read", True) is not False,
                tb_rope=args.get("tb_rope") or "", tb_glimpse=bool(args.get("tb_pos_glimpse")), rw_size=bool(args.get("rw_rope_size")), loc_terms=loc,
                cell_px=float(frame_of(args).cell), no_rescale=bool(args.get("no_rescale")),
                global_rescale=bool(args.get("global_rescale")), write_plain=bool(args.get("write_plain")),
                write_mlp=args.get("write_plain_mlp", True) is not False,
                write_gate=bool(args.get("write_gate")),
                cls_out=args.get("cls_out") or "", cls_acc=bool(args.get("cls_acc"))) if args.get("core") else {}
    scale = float(args.get("rope_scale", 8.0))
    if args.get("rw_rope_dv3"):                          # DINOv3 units (module docstring). rope_scale is not used
        scale = (frame_of(args).scene / 2) / HALF
    return Cfg(rope_scale=scale, rope_loc=float(args.get("rope_loc", 0.8)), grid=frame_of(args).grid, **core)


def enc_rope_of(args):
    """Return the position options of the encoder from the args of a run, as keyword arguments for encoder.Encoder: the size
    rotation, STT's learned positions, and the backbone when it is not the default."""
    args = args or {}
    bb = {"backbone": args["backbone"]} if args.get("backbone") not in (None, backbones.DEFAULT) else {}
    if args.get("enc_pos_learned"):
        return dict(pos_learned=True, **bb)
    if args.get("enc_pos_scene"):                        # positions in the scene (encoder.Encoder, pos_scene)
        bb = dict(bb, pos_scene=True, pos_corner=bool(args.get("enc_pos_corner")))
    if not args.get("enc_rope_size"):
        return bb
    return dict(rope_size=args.get("enc_rope_size_pairs") or "add", rope_pmin=float(args.get("enc_rope_size_pmin") or 2.0),
                rope_pmax=float(args.get("enc_rope_size_pmax") or 32.0), rope_ramp=bool(args.get("enc_rope_size_ramp")), **bb)


def ramp_of(args, step):
    """Return r of the ramp at the step of a checkpoint (1 without a ramp)."""
    n = int((args or {}).get("enc_rope_size_ramp") or 0)
    return min(1.0, int(step or 0) / n) if n else 1.0


def fill_of(args):
    """Return whether the glimpses of a run have the filled centre (fovea.Fovea(fill=...), encoder.Encoder(fill=...))."""
    return bool((args or {}).get("fill"))


def passes_of(ck):
    """Return the passes per glimpse of a checkpoint: "passes" of an export, --passes of a run, or the setting of an older
    checkpoint (1 with pass1)."""
    args = ck.get("args") or {}
    return int(ck.get("passes") or args.get("passes") or (1 if args.get("pass1", True) else args.get("test_passes", 1)))


__all__ = ["Cfg", "ClsReadout", "FeatCanvas", "asdict", "cfg_from_args", "check_args", "enc_rope_of", "fill_of", "passes_of",
           "ramp_of"]
