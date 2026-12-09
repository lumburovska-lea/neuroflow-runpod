"""Differentiable ROI biomarker volumes (paper: FastSurfer ROI volumes).

We cannot run FastSurfer inside a hackathon loop, so ROI volumes are measured
with a soft tissue classifier calibrated per subject on the baseline scan and
its FSL-FAST labels: p(class | I) from 1-D Gaussians fitted to the CSF / GM /
WM intensities of x0. The *same* calibrated operator is applied to x0, the
true follow-up and every prediction, so the identity floor, the bridge and the
ground truth are measured identically (the paper's key protocol requirement).

Hippocampal volume is proxied by brain tissue (GM+WM) within 6 mm of each
hippocampal centroid: as the structure atrophies, CSF replaces tissue in its
core. (A grey-matter-only count in a larger ball is non-monotone because
neighbouring cortex flows into a fixed ROI.)

Being differentiable, it also serves as the biomarker-consistency loss of the
anti-identity stage (paper Step 4, term 1).
"""

from __future__ import annotations

import torch

from .data import VOXEL_MM3
from .synth import ROIS, VENT_BOX

ROI_NAMES = ("hippocampus", "ventricles", "whole_brain")


def _ball(shape, centres, radius, device):
    axes = [torch.arange(s, device=device, dtype=torch.float32) for s in shape]
    g = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    m = torch.zeros(shape, device=device)
    for c in centres:
        d2 = ((g - torch.tensor(c, device=device)) ** 2).sum(-1)
        m = torch.maximum(m, (d2 <= radius ** 2).float())
    return m


def roi_masks(shape=(96, 112, 96), device="cpu") -> dict[str, torch.Tensor]:
    hip = [c for n, c, *_ in ROIS if n.startswith("hippocampus")]
    m_h = _ball(shape, hip, 3.0, device)   # 6 mm core around each centroid
    m_v = torch.zeros(shape, device=device)
    m_v[VENT_BOX] = 1.0                     # lateral-ventricle box
    m_v = m_v * (1 - _ball(shape, hip, 8.0, device))
    return {"hippocampus": m_h, "ventricles": m_v}


class TissueModel:
    """Per-subject Gaussian intensity model for CSF / GM / WM."""

    def __init__(self, img: torch.Tensor, seg: torch.Tensor):
        # img, seg: (B, D, H, W)
        mus, sds = [], []
        for c in (1, 2, 3):
            m = (seg == c).float()
            n = m.sum(dim=(1, 2, 3)).clamp_min(1)
            mu = (img * m).sum(dim=(1, 2, 3)) / n
            var = ((img - mu.view(-1, 1, 1, 1)) ** 2 * m).sum(dim=(1, 2, 3)) / n
            mus.append(mu)
            sds.append(var.sqrt().clamp_min(0.02))
        self.mu = torch.stack(mus, 1)   # (B, 3)
        self.sd = torch.stack(sds, 1)
        self.bg_thr = 0.5 * self.mu[:, 0]  # below half the CSF mean: background

    def probs(self, x: torch.Tensor) -> torch.Tensor:
        """x (B,D,H,W) -> (B,3,D,H,W) soft CSF/GM/WM inside the head."""
        mu = self.mu.view(-1, 3, 1, 1, 1)
        sd = self.sd.view(-1, 3, 1, 1, 1)
        logit = -0.5 * ((x.unsqueeze(1) - mu) / sd) ** 2 - sd.log()
        p = torch.softmax(logit, dim=1)
        inside = torch.sigmoid((x - self.bg_thr.view(-1, 1, 1, 1)) / 0.02)
        return p * inside.unsqueeze(1)


def roi_volumes(x: torch.Tensor, tissue: TissueModel,
                masks: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """ROI volumes in mm^3 for a batch (B,1,D,H,W) or (B,D,H,W)."""
    if x.dim() == 5:
        x = x[:, 0]
    p = tissue.probs(x)
    csf, gm, wm = p[:, 0], p[:, 1], p[:, 2]
    return {
        "hippocampus": ((gm + wm) * masks["hippocampus"]).sum(dim=(1, 2, 3)) * VOXEL_MM3,
        "ventricles": (csf * masks["ventricles"]).sum(dim=(1, 2, 3)) * VOXEL_MM3,
        "whole_brain": (gm + wm).sum(dim=(1, 2, 3)) * VOXEL_MM3,
    }
