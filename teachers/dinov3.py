"""DINOv3 (satellite-pretrained ViT) teacher via HF transformers.

The weights live in ``dinov3_weight/`` as a HuggingFace-format directory
(``config.json`` + ``model.safetensors``, downloaded from ModelScope) —
the official torch.hub repo is NOT needed. ``AutoModel.from_pretrained``
requires ``transformers>=4.56`` (first release with ``dinov3_vit``).

The bundled checkpoint is ViT-L/16 trained on SAT-493M, so features are
[1, 1024, h/16, w/16] (stride 16 w.r.t. the input) and normalization uses
the satellite stats stored in that directory's ``preprocessor_config.json``
(read at build time, so swapping in another HF DINOv3 dir just works).
"""
import json

import numpy as np
import torch

from teachers import REPO_ROOT, TeacherSpec, register

# Fallback when the checkpoint dir has no preprocessor_config.json.
_SAT_MEAN = (0.430, 0.411, 0.296)
_SAT_STD = (0.213, 0.156, 0.143)

CHECKPOINT_DIR = REPO_ROOT / "dinov3_weight"


def _build_encoder(checkpoint):
    def build(device):
        from transformers import AutoModel

        model = AutoModel.from_pretrained(str(checkpoint)).to(device).eval()
        for p in model.parameters():
            p.requires_grad = False

        preproc = checkpoint / "preprocessor_config.json"
        if preproc.exists():
            cfg = json.loads(preproc.read_text())
            mean, std = cfg["image_mean"], cfg["image_std"]
        else:
            mean, std = _SAT_MEAN, _SAT_STD
        mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        std = torch.tensor(std, device=device).view(1, 3, 1, 1)

        patch = model.config.patch_size
        n_register = getattr(model.config, "num_register_tokens", 0)
        dim = model.config.hidden_size

        class DinoEncoder:
            """encode(img_uint8_rgb) -> [1, dim, H/patch, W/patch]; drops the
            CLS + register tokens, keeps patch tokens reshaped to a grid."""

            last_input_size = None

            def __call__(self, img):
                x = torch.from_numpy(img).to(device).permute(2, 0, 1).unsqueeze(0)
                x = (x.float() / 255.0 - mean) / std
                ph = (patch - x.shape[-2] % patch) % patch
                pw = (patch - x.shape[-1] % patch) % patch
                if ph or pw:
                    x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate")

                with torch.no_grad():
                    tokens = model(pixel_values=x).last_hidden_state
                tokens = tokens[:, 1 + n_register:, :]  # drop CLS + registers
                b, n, c = tokens.shape
                h, w = x.shape[-2] // patch, x.shape[-1] // patch
                self.last_input_size = (h, w)
                return tokens.permute(0, 2, 1).reshape(b, c, h, w).detach()

        return DinoEncoder()

    return build


register(
    TeacherSpec(
        name="dinov3_vitl16",
        feature_dim=1024,
        checkpoint=CHECKPOINT_DIR,
        build_encoder=_build_encoder(CHECKPOINT_DIR),
        description="DINOv3 ViT-L/16, SAT-493M satellite pretrain (HF dir in dinov3_weight/)",
    )
)
