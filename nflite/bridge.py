"""Conditional Image-to-Image Schroedinger Bridge (paper Step 2) + Step-4 losses.

Stochastic interpolant between baseline x0 and follow-up x1:
    z_t ~ N((1-t) x0 + t x1, sigma_max^2 t (1-t) I)
Bridge objective (paper Eq. bridge):
    L = E || v_theta(z_t, t, x0, c) - (x1 - x0) ||^2
Inference: Heun integration of dz/dt = v_theta from z(0)=x0 to t=1, with
classifier-free guidance v_null + s (v_c - v_null).
sigma_max = 0 recovers the deterministic flow-matching baseline.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .biomarkers import roi_volumes

DELTA_SCALE = 5.0  # network predicts 5 x (x1 - x0) to keep outputs O(1)


def bridge_loss(model, x0, x1, cov, sigma_max=0.5, anti_identity=None):
    B = x0.shape[0]
    t = torch.rand(B, device=x0.device) * 0.98 + 0.01
    tt = t.view(B, 1, 1, 1, 1)
    zt = (1 - tt) * x0 + tt * x1 + sigma_max * (tt * (1 - tt)).sqrt() * torch.randn_like(x0)
    drop = torch.rand(B, device=x0.device) < model.p_uncond
    u = model(zt, x0, t, cov, drop_mask=drop)
    target = (x1 - x0) * DELTA_SCALE
    loss = F.mse_loss(u, target)
    logs = {"bridge": loss.item()}
    if anti_identity is not None:
        # Step 4: biomarker consistency + identity hinge on x1_hat = x0 + v
        tissue, masks, e_norm, w = anti_identity
        x1_hat = x0 + u / DELTA_SCALE
        vp, vt = roi_volumes(x1_hat, tissue, masks), roi_volumes(x1, tissue, masks)
        bio = sum(((vp[k] - vt[k]).abs() / vt[k]).mean() for k in ("hippocampus", "ventricles"))
        pred_norm = (u / DELTA_SCALE).flatten(1).norm(dim=1)
        hinge = (F.relu(e_norm - pred_norm) ** 2).mean()
        loss = loss + w * (bio + hinge)
        logs.update(bio=bio.item(), hinge=hinge.item())
    return loss, logs


@torch.no_grad()
def sample(model, x0, cov, steps=20, guidance=1.0):
    """Heun ODE solver from z(0)=x0 to z(1)."""
    B = x0.shape[0]
    z = x0.clone()
    ts = torch.linspace(0, 1, steps + 1, device=x0.device)

    def vel(z, t):
        tv = torch.full((B,), float(t), device=x0.device)
        v_c = model(z, x0, tv, cov) / DELTA_SCALE
        if guidance == 1.0:
            return v_c
        null = torch.ones(B, dtype=torch.bool, device=x0.device)
        v_n = model(z, x0, tv, cov, drop_mask=null) / DELTA_SCALE
        return v_n + guidance * (v_c - v_n)

    for i in range(steps):
        t0, t1 = ts[i], ts[i + 1]
        h = t1 - t0
        d0 = vel(z, t0)
        z_e = z + h * d0
        if i < steps - 1:
            d1 = vel(z_e, t1)
            z = z + h * 0.5 * (d0 + d1)
        else:
            z = z_e
    return z
