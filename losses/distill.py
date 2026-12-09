import torch
import torch.nn as nn
import torch.nn.functional as F


class PriorCosineDistillLoss(nn.Module):
    """Teacher-agnostic prior distillation loss.

    Aligns a student feature map [B, C_s, h, w] with a frozen prior map
    [B, C_t, hp, wp] by the mean per-location cosine distance between
    channel vectors (``mean(1 - cos)``). The prior is interpolated to the
    student grid when spatial sizes differ. Priors are data tensors —
    gradients only flow into the student path.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    @staticmethod
    def project(feat: torch.Tensor, projector: nn.Module) -> torch.Tensor:
        """Channel-wise Linear projection [B,C_in,h,w] -> [B,C_out,h,w]."""
        b, c, h, w = feat.shape
        return projector(feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def forward(
        self, feat: torch.Tensor, prior: torch.Tensor, projector: nn.Module = None
    ) -> torch.Tensor:
        if projector is not None:
            feat = self.project(feat, projector)
        c_s, c_t = feat.shape[1], prior.shape[1]
        if c_s != c_t:
            raise ValueError(
                f"feature map channel dimensions do not match: student {c_s} vs teacher {c_t}"
            )
        if prior.shape[-2:] != feat.shape[-2:]:
            prior = F.interpolate(
                prior, size=feat.shape[-2:], mode="bilinear", align_corners=False
            )
        student_flat = feat.flatten(2).permute(0, 2, 1)  # [B,HW,C]
        teacher_flat = prior.flatten(2).permute(0, 2, 1)
        cos_sim = F.cosine_similarity(
            student_flat.float(), teacher_flat.float(), dim=-1
        )
        return (1 - cos_sim).mean()


class PriorDistiller(nn.Module):
    """Owns the student->teacher projector and applies the distillation loss.

    This is the decoupling seam between students and teachers: the student
    model provides raw feature maps (via a ``utils.distillation`` adapter),
    the teacher only exists as frozen priors on disk, and this module is the
    only place that knows how to map between them. Being an nn.Module, its
    projector parameters join the optimizer's param group like any model.
    """

    def __init__(self, student_dim: int, teacher_dim: int = 256, eps: float = 1e-6):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(student_dim, teacher_dim),
            # nn.GELU(),
        )
        self.loss = PriorCosineDistillLoss(eps=eps)

    def forward(self, feat: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        return self.loss(feat, prior, self.projector)


# Backward-compatible name (pre-refactor code called it SamPriorDistillLoss
# with (feat, prior, projector)).
SamPriorDistillLoss = PriorCosineDistillLoss
