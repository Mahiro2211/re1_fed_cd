import torch
import torch.nn as nn
import torch.nn.functional as F


class SamPriorDistillLoss(nn.Module):
    """Distill frozen SAM image-embedding priors into BIT stride-4 features.

    The student's 32-dim stride-4 map [B,32,h,w] is projected to the teacher
    dim (default 256) via the model's ``feature_projector`` and aligned with the
    prior [B,256,64,64] by the mean per-location cosine distance between
    channel vectors. Priors are data tensors — gradients only flow into the
    student path.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, feat: torch.Tensor, prior: torch.Tensor, projector: nn.Module) -> torch.Tensor:
        b, c, h, w = feat.shape
        proj = projector(feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)  # [B,teacher_dim,h,w]

        if proj.shape[1] != prior.shape[1]:
            raise ValueError(f"Feature map channel dimensions do not match: "
                             f"student {proj.shape[1]} vs teacher {prior.shape[1]}")
        if prior.shape[-2:] != (h, w):
            prior = F.interpolate(prior, size=(h, w), mode="bilinear", align_corners=False)

        # per-location cosine distance over the channel dim: [B,HW,C], compare C-vectors
        student_flat = proj.flatten(2).permute(0, 2, 1)
        teacher_flat = prior.flatten(2).permute(0, 2, 1)
        cos_sim = F.cosine_similarity(student_flat.float(), teacher_flat.float(), dim=-1)
        return (1 - cos_sim).mean()
