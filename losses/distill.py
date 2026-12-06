import torch
import torch.nn as nn
import torch.nn.functional as F


class SamPriorDistillLoss(nn.Module):
    """Distill frozen SAM image-embedding priors into BIT stride-4 features.

    The student's 32-dim stride-4 map [B,32,h,w] is projected to the teacher
    dim (default 256) via the model's ``feature_projector`` and aligned with the
    prior [B,256,64,64] by channel-wise MSE on L2-normalized maps (squared
    cosine distance). Priors are data tensors — gradients only flow into the
    student path.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, feat: torch.Tensor, prior: torch.Tensor, projector: nn.Module) -> torch.Tensor:
        b, c, h, w = feat.shape
        proj = projector(feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)  # [B,teacher_dim,h,w]

        student_feature_map = proj
        teacher_feature_map = prior

        if student_feature_map.shape[1] != teacher_feature_map.shape[1]:
            raise ValueError(f"Feature map channel dimensions do not match: "
                             f"student {student_feature_map.shape[1]} vs teacher {teacher_feature_map.shape[1]}")
        H_s, W_s = student_feature_map.shape[2:]
        H_t, W_t = teacher_feature_map.shape[2:]

        target_h, target_w = H_s, W_s

        assert (H_s, W_s) != (H_t, W_t), "Feature maps must have different spatial dimensions for distillation."
        student_output_flat = student_feature_map.flatten(2).permute(0, 2, 1)
        teacher_output_flat = teacher_feature_map.flatten(2).permute(0, 2, 1)

        student_output_norm = F.normalize(student_output_flat, p=2, dim=-1)
        teacher_output_norm = F.normalize(teacher_output_flat, p=2, dim=-1)

        cos_sim = F.cosine_similarity(student_output_norm, teacher_output_norm, dim=-1)
        loss_distill = (1 - cos_sim).mean()

        return  loss_distill
