"""Training-only distillation losses: foreground Gaussian P2->P3 alignment & O2M->O2O soft matching."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ForegroundFeatureAlignLoss(nn.Module):
    """Align high-res teacher P2 features into compact student P3 features (zero inference cost).

    Downsamples teacher feature map (or projects channels via a training-only 1x1 conv) and
    weights squared error by a foreground Gaussian mask emphasizing tiny objects.
    """

    def __init__(self, student_ch: int, teacher_ch: int, fg_boost: float = 4.0) -> None:
        super().__init__()
        self.adapter = nn.Conv2d(student_ch, teacher_ch, kernel_size=1, bias=False)
        self.fg_boost = float(fg_boost)

    def forward(
        self,
        student_feat: torch.Tensor,  # [B, Cs, Hs, Ws]
        teacher_feat: torch.Tensor,  # [B, Ct, Ht, Wt]
        fg_mask: torch.Tensor,       # [B, 1, Hm, Wm] in [0, 1]
    ) -> torch.Tensor:
        s_proj = self.adapter(student_feat)
        t_res = F.interpolate(teacher_feat.detach(), size=s_proj.shape[-2:], mode="bilinear", align_corners=False)
        m = F.interpolate(fg_mask.detach(), size=s_proj.shape[-2:], mode="bilinear", align_corners=False)
        weight = 1.0 + self.fg_boost * m
        # Channel-normalized L2 prevents magnitude mismatch across architectures
        s_norm = F.normalize(s_proj, dim=1)
        t_norm = F.normalize(t_res, dim=1)
        mse = (s_norm - t_norm).pow(2).mean(dim=1, keepdim=True)
        return (mse * weight).sum() / weight.sum().clamp_min(1e-6)


class O2MToO2OConsistencyLoss(nn.Module):
    """Soft KL consistency transferring dense one-to-many class supervision to O2O head."""

    def __init__(self, temperature: float = 2.0, min_conf_weight: float = 0.05) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.min_conf_weight = float(min_conf_weight)

    def forward(
        self,
        student_o2o_logits: torch.Tensor,  # [..., C]
        teacher_o2m_logits: torch.Tensor,  # [..., C]
        fg_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t = self.temperature
        s_logp = F.log_softmax(student_o2o_logits / t, dim=-1)
        t_p = F.softmax(teacher_o2m_logits.detach() / t, dim=-1)
        kl = F.kl_div(s_logp, t_p, reduction="none").sum(dim=-1) * (t * t)
        if fg_weights is not None:
            w = fg_weights.detach().clamp_min(self.min_conf_weight)
            return (kl * w).sum() / w.sum().clamp_min(1e-6)
        return kl.mean()
