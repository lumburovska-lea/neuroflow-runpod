"""Conditional velocity network v_theta(z_t, t, x0, c) for the bridge.

The paper uses a 12-block 3D DiT on MAISI latents (4x64^3). Here we operate
on the 2 mm image grid (1x96x112x96), where a 3D UNet with FiLM conditioning
and a global self-attention bottleneck is far cheaper and trains in minutes
on one Runpod GPU. What the paper requires of the backbone is kept:

  * x0 is concatenated with z_t at the input (voxel-level access to the
    baseline -> the net predicts a residual change, not an image),
  * time t and covariates c are embedded and modulate every block
    (AdaLN-style scale/shift, here FiLM after GroupNorm),
  * classifier-free guidance via a learned null covariate token
    (dropped with p=0.1), distinct from the per-field "unknown" tokens.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

COV_DIM = 14
CDR_LEVELS = (0.0, 0.5, 1.0, 2.0)


def encode_covariates(age, sex, cdr, mmse, dt_months) -> torch.Tensor:
    """Paper Table 1 analogue. Continuous fields with validity masks,
    categoricals one-hot with an explicit unknown token.

    All args are 1-D tensors (B,). NaN = missing; sex -1 = unknown.
    Returns (B, 14).
    """
    def cont(x, scale):
        valid = ~torch.isnan(x)
        return torch.where(valid, x / scale, torch.zeros_like(x)), valid.float()

    a, am = cont(age, 100.0)
    m, mm = cont(mmse, 30.0)
    d, dm = cont(dt_months, 60.0)
    sex_oh = F.one_hot(torch.where(sex < 0, torch.full_like(sex, 2), sex).long(), 3).float()
    cdr_idx = torch.full_like(cdr, len(CDR_LEVELS)).long()
    for i, lv in enumerate(CDR_LEVELS):
        cdr_idx = torch.where((cdr - lv).abs() < 0.26, torch.full_like(cdr_idx, i), cdr_idx)
    cdr_oh = F.one_hot(cdr_idx, len(CDR_LEVELS) + 1).float()
    return torch.cat([torch.stack([a, am, m, mm, d, dm], 1), sex_oh, cdr_oh], 1)


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None] * 1000.0 * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv3d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(8, cout)
        self.film = nn.Linear(emb_dim, 2 * cout)
        self.c2 = nn.Conv3d(cout, cout, 3, padding=1)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.film(emb)[:, :, None, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + scale) + shift
        h = self.c2(F.silu(h))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, c)
        self.qkv = nn.Linear(c, 3 * c)
        self.proj = nn.Linear(c, c)
        self.heads = heads
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, D, H, W = x.shape
        h = self.norm(x).flatten(2).transpose(1, 2)            # B, N, C
        q, k, v = self.qkv(h).chunk(3, -1)
        sh = lambda z: z.view(B, -1, self.heads, C // self.heads).transpose(1, 2)
        o = F.scaled_dot_product_attention(sh(q), sh(k), sh(v))
        o = o.transpose(1, 2).reshape(B, -1, C)
        return x + self.proj(o).transpose(1, 2).view(B, C, D, H, W)


class BridgeUNet(nn.Module):
    def __init__(self, base=32, mults=(1, 2, 4, 8), emb_dim=256, p_uncond=0.1):
        super().__init__()
        self.p_uncond = p_uncond
        self.emb_dim = emb_dim
        self.t_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(),
                                   nn.Linear(emb_dim, emb_dim))
        self.c_mlp = nn.Sequential(nn.Linear(COV_DIM, emb_dim), nn.SiLU(),
                                   nn.Linear(emb_dim, emb_dim))
        self.null_c = nn.Parameter(torch.zeros(emb_dim))   # CFG null token
        chans = [base * m for m in mults]
        self.inp = nn.Conv3d(2, chans[0], 3, padding=1)
        self.down, self.pools = nn.ModuleList(), nn.ModuleList()
        c = chans[0]
        for i, ch in enumerate(chans):
            self.down.append(nn.ModuleList([ResBlock(c, ch, emb_dim), ResBlock(ch, ch, emb_dim)]))
            c = ch
            if i < len(chans) - 1:
                self.pools.append(nn.Conv3d(ch, ch, 3, stride=2, padding=1))
        self.mid1 = ResBlock(c, c, emb_dim)
        self.attn = AttnBlock(c)
        self.mid2 = ResBlock(c, c, emb_dim)
        self.up, self.ups = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(len(chans))):
            ch = chans[i]
            self.up.append(nn.ModuleList([ResBlock(c + ch, ch, emb_dim), ResBlock(ch, ch, emb_dim)]))
            c = ch
            if i > 0:
                self.ups.append(nn.ConvTranspose3d(ch, chans[i - 1], 2, stride=2))
                c = chans[i - 1]
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv3d(c, 1, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def embed(self, t, cov, drop_mask=None):
        e_t = self.t_mlp(timestep_embedding(t, self.emb_dim))
        e_c = self.c_mlp(cov)
        if drop_mask is not None:
            e_c = torch.where(drop_mask[:, None], self.null_c.expand_as(e_c), e_c)
        return F.silu(e_t + e_c)

    def forward(self, zt, x0, t, cov, drop_mask=None):
        emb = self.embed(t, cov, drop_mask)
        h = self.inp(torch.cat([zt, x0], 1))
        skips = []
        for i, (r1, r2) in enumerate(self.down):
            h = r2(r1(h, emb), emb)
            skips.append(h)
            if i < len(self.pools):
                h = self.pools[i](h)
        h = self.mid2(self.attn(self.mid1(h, emb)), emb)
        for i, (r1, r2) in enumerate(self.up):
            h = torch.cat([h, skips.pop()], 1)
            h = r2(r1(h, emb), emb)
            if i < len(self.ups):
                h = self.ups[i](h)
        return self.out(h)
