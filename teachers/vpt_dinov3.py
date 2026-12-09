"""VPT (visual prompt tuning) versions of the DINOv3 teachers.

Wraps a frozen HF DINOv3 with learnable prompt tokens (VPT, Jia et al.
ECCV 2022 — the ``prepend`` + deep-splice scheme of /home/dhm/vpt):

  * a shallow prompt tensor is inserted right after the position-free prefix
    (CLS + register tokens) and before the patch tokens;
  * at every later transformer layer the prompt slots are re-filled from a
    per-layer ``deep_prompts`` tensor (official VPT-Deep), so the frozen
    backbone is steered at all depths while only the prompts train.

DINOv3's rotary positions come from the patch grid, and
``apply_rotary_pos_emb`` splits prefix vs patches by *counting from the
tail*, so inserted prompt tokens simply join the position-free prefix group
and the patch tokens keep their exact pretrained grid positions — no model
changes needed (verified: 415/415 backbone tensors stay frozen, 23/23 deep
prompt tensors receive grads).

Artifact contract (produced by ``analysis/train_vpt_prompts.py``):
    vpt_ckpts/{base_name}.safetensors
        'prefix_prompt'  fp32 [num_tokens, D]   (inserted once, at the input)
        'deep_prompts'   fp32 [num_layers-1, num_tokens, D]  (0-size if none)
    vpt_ckpts/{base_name}.json
        {"base_teacher": ..., "num_tokens": ..., "hidden_size": ..., ...}

Registered teachers: ``{base}_vpt`` for every registered ``dinov3_vit*``
teacher, e.g. ``dinov3_vitl16_vpt`` / ``dinov3_vitb16_vpt``. Precompute
priors with ``analysis/precompute_priors.py --teacher dinov3_vitl16_vpt``
(feature_dim matches the base variant; prior format is unchanged).
"""

import json
import math
from functools import reduce
from operator import mul
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from teachers import REPO_ROOT, TeacherSpec, get_teacher, register, available_teachers

VPT_CKPT_DIR = REPO_ROOT / "vpt_ckpts"


def vpt_ckpt_paths(base_name: str):
    """(tensors, meta json) paths of the prompt artifact for a base teacher."""
    return VPT_CKPT_DIR / f"{base_name}.safetensors", VPT_CKPT_DIR / f"{base_name}.json"


def _init_prompt(num_tokens: int, dim: int, patch: int) -> torch.Tensor:
    """Xavier-uniform init from the official VPT implementation."""
    val = math.sqrt(6.0 / float(3 * reduce(mul, (patch, patch), 1) + dim))
    p = torch.empty(num_tokens, dim)
    nn.init.uniform_(p, -val, val)
    return p


class PromptedDINOv3(nn.Module):
    """Frozen HF DINOv3 + VPT prompts. ``forward`` takes normalized, padded
    pixel_values [B, 3, H, W] and returns patch-token grids [B, C, H/p, W/p];
    gradients reach only the prompt parameters. ``encode(img_uint8_rgb)`` is
    the teachers/ registry contract (single image, .last_input_size mirror)."""

    def __init__(
        self,
        hf_model,
        num_tokens: int,
        checkpoint_dir: Path,
        prefix_prompt: torch.Tensor | None = None,
        deep_prompts: torch.Tensor | None = None,
        grad_ckpt: bool = False,
    ):
        super().__init__()
        self.hf = hf_model
        for p in self.hf.parameters():
            p.requires_grad = False
        self.hf.eval()

        cfg = self.hf.config
        self.patch = cfg.patch_size
        self.prefix_len = 1 + getattr(cfg, "num_register_tokens", 0)
        self.num_layers = cfg.num_hidden_layers
        self.num_tokens = num_tokens
        self.feature_dim = cfg.hidden_size
        self.grad_ckpt = grad_ckpt
        self.checkpoint_dir = Path(checkpoint_dir)
        self.last_input_size = None

        shallow = prefix_prompt if prefix_prompt is not None else torch.zeros(
            num_tokens, self.feature_dim
        )
        if not isinstance(shallow, nn.Parameter):
            shallow = nn.Parameter(shallow.clone(), requires_grad=False)
        self.prefix_prompt = shallow

        n_deep = self.num_layers - 1
        if deep_prompts is None:
            deep_prompts = torch.zeros(0, num_tokens, self.feature_dim)
        if not isinstance(deep_prompts, nn.Parameter):
            deep_prompts = nn.Parameter(deep_prompts.clone(), requires_grad=False)
        self.deep_prompts = deep_prompts  # [num_layers-1, num_tokens, D]

    # -- parameter bookkeeping ------------------------------------------------

    def train(self, mode=True):
        """Like the official VPT: the wrapped HF backbone stays in eval mode
        in every state (DINOv3's rotary_emb jitters positions in train mode,
        which priors — computed in eval — must not see)."""
        super().train(mode)
        self.hf.eval()
        return self

    def prompt_parameters(self):
        """Trainable prompt tensors (skips zero-sized / requires_grad=False)."""
        return [p for p in (self.prefix_prompt, self.deep_prompts)
                if p.requires_grad and p.numel() > 0]

    def trainable_state(self) -> dict:
        """How the prompts are configured (shallow and/or deep)."""
        return {
            "shallow": bool(self.prefix_prompt.requires_grad
                            and self.prefix_prompt.numel() > 0),
            "deep": bool(self.deep_prompts.requires_grad
                         and self.deep_prompts.numel() > 0),
        }

    # -- forward --------------------------------------------------------------

    def preprocess(self, imgs_uint8: torch.Tensor) -> torch.Tensor:
        """[B, H, W, 3] uint8 -> normalized, replicate-padded pixel_values.

        Normalization stats come from the HF dir the model was loaded from
        (same fallback chain as teachers.dinov3)."""
        from teachers.dinov3 import _pad_to_patch, load_norm_stats

        device = self.prefix_prompt.device
        mean, std = load_norm_stats(self.checkpoint_dir)
        x = imgs_uint8.to(device).permute(0, 3, 1, 2).float() / 255.0
        mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        std = torch.tensor(std, device=device).view(1, 3, 1, 1)
        return _pad_to_patch((x - mean) / std, self.patch)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b = pixel_values.shape[0]
        n = self.num_tokens
        emb = self.hf.embeddings(pixel_values)
        # occupy the prompt slots right after CLS + registers
        hs = torch.cat([
            emb[:, : self.prefix_len],
            self.prefix_prompt.unsqueeze(0).expand(b, -1, -1).to(emb.dtype),
            emb[:, self.prefix_len:],
        ], dim=1)
        pe = self.hf.rotary_emb(pixel_values)

        for i, layer in enumerate(self.hf.model.layer):
            if i > 0 and self.deep_prompts.numel() > 0:
                dp = self.deep_prompts[i - 1].unsqueeze(0).expand(b, -1, -1)
                # replace the previous layer's prompt tokens (official VPT-Deep)
                hs = torch.cat([
                    hs[:, : self.prefix_len], dp, hs[:, self.prefix_len + n:]
                ], dim=1)
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                # keyword-form wrapper: positional args would land in
                # layer(hidden, attention_mask, position_embeddings)
                hs = torch.utils.checkpoint.checkpoint(
                    lambda h, p: layer(h, position_embeddings=p),
                    hs, pe, use_reentrant=False,
                )
            else:
                hs = layer(hs, position_embeddings=pe)
        hs = self.hf.norm(hs)
        tokens = hs[:, self.prefix_len + n:, :]  # drop prefix + prompts
        h, w = pixel_values.shape[-2] // self.patch, pixel_values.shape[-1] // self.patch
        return tokens.permute(0, 2, 1).reshape(b, self.feature_dim, h, w)

    # -- teachers/ contract ---------------------------------------------------

    def encode(self, img) -> torch.Tensor:
        """encode(img_uint8_rgb [H,W,3]) -> [1, C, h, w] (frozen inference)."""
        x = self.preprocess(torch.from_numpy(img).unsqueeze(0))
        with torch.no_grad():
            out = self(x)
        self.last_input_size = (out.shape[-2], out.shape[-1])
        return out.detach()


# -----------------------------------------------------------------------------
# Build / save / load
# -----------------------------------------------------------------------------


def build_prompted_model(
    base_teacher: str,
    device,
    num_tokens: int = 8,
    requires_grad: bool = True,
    grad_ckpt: bool = False,
    ckpt: Path | None = None,
) -> PromptedDINOv3:
    """PromptedDINOv3 for a base dinov3 teacher. With ``ckpt`` (the tensors
    file written by train_vpt_prompts.py) prompts are loaded from disk —
    shapes and metadata are validated against the HF model. Otherwise fresh
    prompts are initialized for training."""
    from teachers.dinov3 import load_config

    spec = get_teacher(base_teacher)
    assert base_teacher.startswith("dinov3_vit"), (
        f"VPT wrapper targets DINOv3 teachers, got '{base_teacher}'"
    )
    from transformers import AutoModel

    # local_files_only: local HF dir; avoids the kernels hub-trust network check
    hf = AutoModel.from_pretrained(
        str(spec.checkpoint), local_files_only=True
    ).to(device)
    cfg = load_config(spec.checkpoint)

    prefix_prompt = deep_prompts = None
    if ckpt is not None:
        if not ckpt.exists():
            raise FileNotFoundError(
                f"VPT prompt checkpoint not found: {ckpt}\n"
                f"train prompts first: python analysis/train_vpt_prompts.py "
                f"--teacher {base_teacher}"
            )
        tensors = load_file(str(ckpt))
        meta = json.loads(ckpt.with_suffix(".json").read_text())
        num_tokens = meta["num_tokens"]
        assert num_tokens > 0 and tensors["deep_prompts"].shape[-1] == cfg["hidden_size"]
        assert tensors["deep_prompts"].shape[0] in (0, cfg["num_hidden_layers"] - 1), (
            f"deep_prompts layers {tensors['deep_prompts'].shape[0]} does not match "
            f"model depth {cfg['num_hidden_layers']}"
        )
        prefix_prompt = tensors["prefix_prompt"]
        deep_prompts = tensors["deep_prompts"]

    model = PromptedDINOv3(
        hf,
        num_tokens=num_tokens,
        checkpoint_dir=spec.checkpoint,
        prefix_prompt=prefix_prompt,
        deep_prompts=deep_prompts,
        grad_ckpt=grad_ckpt,
    ).to(device)
    if requires_grad:
        if model.prefix_prompt.numel() > 0:
            model.prefix_prompt.requires_grad_(True)
        if model.deep_prompts.numel() > 0:
            model.deep_prompts.requires_grad_(True)
    return model


def save_prompt_ckpt(
    model: PromptedDINOv3, base_teacher: str, out_dir: Path = VPT_CKPT_DIR,
    extra_meta: dict | None = None,
):
    """Write {base}.safetensors (prompt tensors) + {base}.json (metadata)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors_path, meta_path = vpt_ckpt_paths(base_teacher)
    save_file(
        {
            "prefix_prompt": model.prefix_prompt.detach().cpu().float().contiguous(),
            "deep_prompts": model.deep_prompts.detach().cpu().float().contiguous(),
        },
        str(tensors_path),
    )
    meta = {
        "base_teacher": base_teacher,
        "num_tokens": model.num_tokens,
        "hidden_size": model.feature_dim,
        "num_layers": model.num_layers,
        "prefix_len": model.prefix_len,
        **(extra_meta or {}),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return tensors_path, meta_path


# -----------------------------------------------------------------------------
# Registry: {base}_vpt for every registered dinov3_vit* teacher
# -----------------------------------------------------------------------------


class _VPTContractEncoder:
    """Adapts PromptedDINOv3 (an nn.Module whose __call__ is forward on
    pixel_values) to the teachers/ registry contract: a callable taking a
    uint8 RGB image, with a .last_input_size mirror."""

    def __init__(self, model: PromptedDINOv3):
        self.model = model

    def __call__(self, img):
        return self.model.encode(img)

    @property
    def last_input_size(self):
        return self.model.last_input_size


def _build_vpt_encoder(base_name: str):
    def build(device):
        model = build_prompted_model(
            base_name, device, requires_grad=False, grad_ckpt=False,
            ckpt=vpt_ckpt_paths(base_name)[0],
        )
        return _VPTContractEncoder(model)

    return build


for _name in [n for n in available_teachers() if n.startswith("dinov3_vit")]:
    _base = get_teacher(_name)
    register(
        TeacherSpec(
            name=f"{_name}_vpt",
            feature_dim=_base.feature_dim,
            checkpoint=_base.checkpoint,
            build_encoder=_build_vpt_encoder(_name),
            description=f"{_name} + VPT prompts (frozen backbone, prompts in "
            f"vpt_ckpts/{_name}.safetensors; run analysis/train_vpt_prompts.py first)",
        )
    )
