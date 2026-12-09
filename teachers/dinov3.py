"""DINOv3 (satellite/web-pretrained ViT) teachers via HF transformers.

Weights live in HF-format directories (``config.json`` + ``model.safetensors``,
downloaded from ModelScope) — the official torch.hub repo is NOT needed.
``AutoModel.from_pretrained`` requires ``transformers>=4.56`` (first release
with ``dinov3_vit``).

Registered variants (see ``_DINOV3_DIRS``):
  dinov3_vitl16  ViT-L/16 SAT-493M satellite pretrain  (dinov3_weight/)
  dinov3_vitb16  ViT-B/16 LVD-1689M web pretrain       (dinov3_vitb_weight/)
Meta never released a ViT-B satellite checkpoint — SAT-493M exists only for
ViT-L and ViT-7B — so the ViT-B teacher is web-pretrained; its normalization
uses ImageNet stats, which each variant reads from its own
``preprocessor_config.json`` at build time (falling back to the satellite
stats when absent), so swapping in another HF DINOv3 dir just works.

A variant is registered only when its ``config.json`` is present, so the
registry stays importable before all weights are downloaded. VPT-prompted
versions (``dinov3_vitl16_vpt`` etc.) are added by ``teachers/vpt_dinov3.py``.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import torch

from teachers import REPO_ROOT, TeacherSpec, register

# Fallback when a checkpoint dir has no preprocessor_config.json (SAT-493M).
_SAT_MEAN = (0.430, 0.411, 0.296)
_SAT_STD = (0.213, 0.156, 0.143)

_DINOV3_DIRS = {
    "dinov3_vitl16": (REPO_ROOT / "dinov3_weight", "SAT-493M satellite pretrain"),
    "dinov3_vitb16": (REPO_ROOT / "dinov3_vitb_weight", "LVD-1689M web pretrain"),
}


def load_config(checkpoint: Path) -> dict:
    """HF config.json of a DINOv3 checkpoint dir."""
    return json.loads((checkpoint / "config.json").read_text())


def load_norm_stats(checkpoint: Path):
    """(mean, std) tuples from preprocessor_config.json, satellite fallback."""
    preproc = checkpoint / "preprocessor_config.json"
    if preproc.exists():
        cfg = json.loads(preproc.read_text())
        return cfg["image_mean"], cfg["image_std"]
    return _SAT_MEAN, _SAT_STD


def _pad_to_patch(x: torch.Tensor, patch: int) -> torch.Tensor:
    """Replicate-pad [B,3,H,W] so H, W are divisible by the patch size."""
    ph = (patch - x.shape[-2] % patch) % patch
    pw = (patch - x.shape[-1] % patch) % patch
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate")
    return x


def _build_encoder(checkpoint):
    def build(device):
        from transformers import AutoModel

        # local_files_only: this is a local HF dir; avoids transformers'
        # flaky kernels hub-trust check going out to the network
        model = AutoModel.from_pretrained(
            str(checkpoint), local_files_only=True
        ).to(device).eval()
        for p in model.parameters():
            p.requires_grad = False

        mean, std = load_norm_stats(checkpoint)
        mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        std = torch.tensor(std, device=device).view(1, 3, 1, 1)

        patch = model.config.patch_size

        class DinoEncoder:
            """encode(img_uint8_rgb) -> [1, dim, H/patch, W/patch]; drops the
            CLS + register tokens, keeps patch tokens reshaped to a grid."""

            last_input_size = None

            def __call__(self, img):
                x = torch.from_numpy(img).to(device).permute(2, 0, 1).unsqueeze(0)
                x = _pad_to_patch((x.float() / 255.0 - mean) / std, patch)

                with torch.no_grad():
                    tokens = model(pixel_values=x).last_hidden_state
                n_prefix = 1 + getattr(model.config, "num_register_tokens", 0)
                tokens = tokens[:, n_prefix:, :]  # drop CLS + registers
                b, n, c = tokens.shape
                h, w = x.shape[-2] // patch, x.shape[-1] // patch
                self.last_input_size = (h, w)
                return tokens.permute(0, 2, 1).reshape(b, c, h, w).detach()

        return DinoEncoder()

    return build


for _name, (_dir, _pretrain) in _DINOV3_DIRS.items():
    if not (_dir / "config.json").exists():
        warnings.warn(
            f"teachers.dinov3: skipping '{_name}' — config.json missing in "
            f"{_dir} (weights not downloaded yet)",
            stacklevel=1,
        )
        continue
    register(
        TeacherSpec(
            name=_name,
            feature_dim=load_config(_dir)["hidden_size"],
            checkpoint=_dir,
            build_encoder=_build_encoder(_dir),
            description=f"DINOv3 ViT-{'L' if 'vitl' in _name else 'B'}/16, {_pretrain} "
            f"(HF dir in {_dir.name}/)",
        )
    )
