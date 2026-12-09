"""Synthetic longitudinal atrophy pairs (paper Step 3), batched on GPU.

Given a baseline volume x0 and clinical covariates, we sample a stationary
*tissue* velocity field v that encodes literature AD atrophy priors

    * hippocampus (L/R):         inward radial flow      (shrinkage)
    * lateral ventricles (L/R):  outward radial flow     (CSF expansion)
    * medial-temporal cortex, posterior cingulate: inward shell (thinning)
    * whole brain:               uniform slow contraction
    * subject-specific smooth random drift (unpredictable from covariates)

integrate it with scaling-and-squaring into a diffeomorphism, and resample
x1(x) = x0(phi^{-1}(x)) with phi^{-1} = exp(-v), so tissue moves *along* v
(structures under inward flow genuinely shrink).

The disease-rate model that maps covariates to a deformation magnitude is the
known ground truth of this simulator:

    m = stage(CDR) * age_factor * mmse_factor * (dt / 12)

so a conditional model can only beat the identity floor if it learns to read
CDR / MMSE / age / dt. Per-sample jitter of ROI centres and strengths plus the
random drift make the target stochastic: the optimum is a population-
conditional expectation, exactly the regime the paper targets.

Adapted from NeuroFlow `src/neuroflow/synth/atrophy_warp.py` (pre-existing
personal code, disclosed in README) -- rewritten for batched GPU sampling on
the 2 mm OASIS grid, with an explicit forward/inverse convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

# ROI priors on the 96x112x96 2 mm OASIS-T88 grid.
# axis0 = left->right, axis1 = posterior->anterior, axis2 = inferior->superior.
# strengths are in voxels / year at stage 1 (paper priors in mm / 2).
ROIS = (
    # name,            centre (i,j,k),     radius, mode,     strength
    ("hippocampus_L", (34.0, 50.0, 32.0), 5.0, "shrink", 0.20),
    ("hippocampus_R", (62.0, 50.0, 32.0), 5.0, "shrink", 0.20),
    ("ventricle_L",   (41.0, 58.0, 50.0), 9.0, "expand", 0.60),
    ("ventricle_R",   (55.0, 58.0, 50.0), 9.0, "expand", 0.60),
    ("mtl_cortex_L",  (28.0, 52.0, 30.0), 7.0, "thin",   0.25),
    ("mtl_cortex_R",  (68.0, 52.0, 30.0), 7.0, "thin",   0.25),
    ("pcc",           (48.0, 44.0, 58.0), 7.0, "thin",   0.25),
)
BRAIN_CENTRE = (48.0, 56.0, 46.0)
GLOBAL_RATE = 0.003      # fractional linear contraction / year at stage 1
STAGE = {0.0: 0.3, 0.5: 1.0, 1.0: 1.7, 2.0: 2.2}
STAGE_UNKNOWN = 0.2      # OASIS subjects < 60 y have no CDR: young, healthy


VENT_BOX = (slice(30, 66), slice(38, 82), slice(40, 66))


def ventricle_centres(seg) -> list[list[float]]:
    """Subject-specific L/R lateral-ventricle centroids from FAST CSF labels."""
    import numpy as np
    seg = np.asarray(seg)
    box = np.zeros(seg.shape, bool)
    box[VENT_BOX] = True
    csf = (seg == 1) & box
    out = []
    for half in (slice(0, 48), slice(48, None)):
        m = np.zeros_like(csf)
        m[half] = csf[half]
        idx = np.argwhere(m)
        default = [c for n, c, *_ in ROIS if n.startswith("ventricle")][len(out)]
        out.append(idx.mean(0).tolist() if len(idx) > 20 else list(default))
    return out


def disease_rate(cdr: float, mmse: float, age: float) -> float:
    """Ground-truth progression speed of the simulator (per year)."""
    if cdr != cdr:  # NaN
        stage = STAGE_UNKNOWN
    else:
        stage = STAGE[min(STAGE, key=lambda k: abs(k - cdr))]
    age_f = 1.0 if age != age else min(1.6, max(0.6, 1.0 + 0.02 * (age - 70.0)))
    mmse_f = 1.0 if mmse != mmse else min(1.6, max(0.7, 1.0 + 0.04 * (27.0 - mmse)))
    return stage * age_f * mmse_f


@dataclass
class SynthConfig:
    shape: tuple = (96, 112, 96)
    centre_jitter: float = 1.5     # voxels
    strength_jitter: float = 0.25  # relative (uniform +-)
    noise_std: float = 0.6         # voxels, before smoothing
    noise_sigma: float = 4.0       # voxels
    final_sigma: float = 1.0
    ss_steps: int = 6


def _grid(shape, device):
    axes = [torch.arange(s, device=device, dtype=torch.float32) for s in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)  # D,H,W,3


def _gauss_kernel(sigma, device):
    r = max(1, int(3 * sigma))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def smooth3d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian smoothing of (B, C, D, H, W)."""
    if sigma <= 0:
        return x
    k = _gauss_kernel(sigma, x.device)
    r = k.numel() // 2
    C = x.shape[1]
    for dim in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + dim] = k.numel()
        pad = [0, 0, 0]
        pad[dim] = r
        x = F.conv3d(x, k.view(shape).repeat(C, 1, 1, 1, 1),
                     padding=tuple(pad), groups=C)
    return x


class AtrophySimulator:
    def __init__(self, cfg: SynthConfig | None = None, device="cpu"):
        self.cfg = cfg or SynthConfig()
        self.device = torch.device(device)
        self.grid = _grid(self.cfg.shape, self.device)
        D, H, W = self.cfg.shape
        axes = [torch.linspace(-1, 1, s, device=self.device) for s in (D, H, W)]
        gz, gy, gx = torch.meshgrid(*axes, indexing="ij")
        self.ident = torch.stack([gx, gy, gz], dim=-1)  # grid_sample order
        self.vox2norm = torch.tensor([2 / (W - 1), 2 / (H - 1), 2 / (D - 1)],
                                     device=self.device)

    # ------------------------------------------------------------------ field
    def velocity(self, rates: torch.Tensor, dt_months: torch.Tensor,
                 generator: torch.Generator | None = None,
                 deterministic: bool = False,
                 vent_centres: torch.Tensor | None = None) -> torch.Tensor:
        """Tissue velocity (B, D, H, W, 3) in voxels, already scaled by time.

        rates: (B,) disease_rate per subject; dt_months: (B,).
        deterministic=True drops jitter and drift (the expected field).
        vent_centres: optional (B, 2, 3) subject ventricle centroids.
        """
        cfg, g = self.cfg, self.grid
        B = rates.shape[0]
        dev = self.device
        v = torch.zeros((B,) + g.shape, device=dev)

        def rnd(*shape):
            return torch.rand(*shape, device=dev, generator=generator)

        years = dt_months.to(dev) / 12.0
        scale = (rates.to(dev) * years).view(B, 1, 1, 1, 1)
        for name, centre, radius, mode, strength in ROIS:
            c = torch.tensor(centre, device=dev).expand(B, 3)
            if vent_centres is not None and name.startswith("ventricle"):
                c = vent_centres[:, 0 if name.endswith("L") else 1].to(dev)
            s = torch.full((B,), strength, device=dev)
            if not deterministic:
                c = c + (rnd(B, 3) * 2 - 1) * cfg.centre_jitter
                s = s * (1 + (rnd(B) * 2 - 1) * cfg.strength_jitter)
            d = g.unsqueeze(0) - c.view(B, 1, 1, 1, 3)
            r = d.norm(dim=-1, keepdim=True).clamp_min(1.0)
            r2 = (d ** 2).sum(-1, keepdim=True)
            w = torch.exp(-r2 / (2 * radius ** 2))
            if mode == "thin":
                w = (r / radius) * w
                w = w / w.amax(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
            sign = 1.0 if mode == "expand" else -1.0
            v = v + sign * s.view(B, 1, 1, 1, 1) * w * d / r
        # whole-brain contraction toward the centre
        bc = torch.tensor(BRAIN_CENTRE, device=dev)
        v = v - GLOBAL_RATE * (g - bc).unsqueeze(0)
        v = v * scale
        if not deterministic:
            noise = torch.randn((B, 3) + tuple(cfg.shape), device=dev,
                                generator=generator) * cfg.noise_std
            noise = smooth3d(noise, cfg.noise_sigma).permute(0, 2, 3, 4, 1)
            v = v + noise * years.view(B, 1, 1, 1, 1).sqrt()
        if cfg.final_sigma > 0:
            v = smooth3d(v.permute(0, 4, 1, 2, 3), cfg.final_sigma).permute(0, 2, 3, 4, 1)
        return v

    # ------------------------------------------------------- diffeomorphism
    def exp_map(self, v: torch.Tensor) -> torch.Tensor:
        """Scaling-and-squaring: (B,D,H,W,3) voxel velocity -> sampling grid."""
        disp = torch.stack([v[..., 2], v[..., 1], v[..., 0]], -1) * self.vox2norm
        disp = disp / (2 ** self.cfg.ss_steps)
        for _ in range(self.cfg.ss_steps):
            # disp <- disp + disp o (id + disp)
            warped = F.grid_sample(disp.permute(0, 4, 1, 2, 3), self.ident + disp,
                                   mode="bilinear", padding_mode="border",
                                   align_corners=True)
            disp = disp + warped.permute(0, 2, 3, 4, 1)
        return self.ident.unsqueeze(0) + disp

    def warp(self, x: torch.Tensor, grid: torch.Tensor, mode="bilinear"):
        return F.grid_sample(x, grid, mode=mode, padding_mode="zeros",
                             align_corners=True)

    @torch.no_grad()
    def sample(self, x0: torch.Tensor, rates: torch.Tensor,
               dt_months: torch.Tensor, generator=None,
               deterministic=False, vent_centres=None) -> torch.Tensor:
        """x0 (B,1,D,H,W) -> x1 (B,1,D,H,W). Tissue moves along v."""
        v = self.velocity(rates, dt_months, generator, deterministic, vent_centres)
        inv = self.exp_map(-v)   # phi^{-1} = exp(-v)
        return self.warp(x0, inv)
