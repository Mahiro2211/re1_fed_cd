# Train VPT (visual prompt) tokens for a frozen DINOv3 teacher on CD pairs.
#
# Only the prompts (plus a throwaway 2-layer change head that provides the
# training signal) receive gradients; the 303M/86M backbone stays frozen.
# The saved artifact (vpt_ckpts/{teacher}.safetensors + .json) is picked up by
# the ``{teacher}_vpt`` entry in the teachers/ registry — recompute priors
# with ``analysis/precompute_priors.py --teacher {teacher}_vpt`` afterwards.
#
# Usage (from repo root):
#   python analysis/train_vpt_prompts.py --teacher dinov3_vitl16 \
#       --datasets NJDS LEVIR_CD CDD --data_root /home/dhm/dataset/cliped_ds/ \
#       --epochs 1 --batch_size 16 --amp --grad_ckpt
#
# Signal design: f1/f2 are the prompted feature grids of the two phases;
# a 1x1-conv head on their concatenation predicts the 2-class change mask,
# reusing the same BCE + Dice losses as the student trainers. The head is
# training scaffolding only — it is saved separately for diagnostics and is
# NOT part of the teacher artifact.

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from skimage.io import imread
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_preprocessing import set_seed
from losses.bce import BceLoss
from losses.dice import DiceLoss
from teachers import get_teacher
from teachers.dinov3 import load_config
from teachers.vpt_dinov3 import (
    VPT_CKPT_DIR,
    build_prompted_model,
    save_prompt_ckpt,
)
from utils.dataloaders import resolve_label_name, validate_dataset_files

IMG_EXTS = {".jpg", ".png", ".jpeg", ".bmp", ".tif", ".tiff"}


class CDPairsRaw(Dataset):
    """Yields (img1_uint8 [H,W,3], img2_uint8 [H,W,3], label_long [1,H,W])
    straight from the CDD directory layout — no dataset-side normalization
    or augmentation: the teacher normalizes with its own stats and the
    prompted encoder must see the images at their native grid."""

    def __init__(self, data_root, dataset, phase="train", max_pairs=0):
        self.data_dir = str(Path(data_root) / dataset)
        self.phase = phase
        self.names = validate_dataset_files(self.data_dir, phase)
        if max_pairs:
            self.names = self.names[:max_pairs]
        print(f"{dataset}/{phase}: {len(self.names)} pairs")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        root = Path(self.data_dir) / self.phase
        img1 = imread(root / "A" / name)
        img2 = imread(root / "B" / name)
        label_name = resolve_label_name(name, str(root / "label"))
        label = imread(root / "label" / label_name)
        return img1, img2, (label > 127).astype(np.int64)[None, :, :]


class ChangeHead(nn.Module):
    """1x1-conv head on concat(f1, f2) -> 2-class change logits at the
    feature grid; bilinear-upscaled to label resolution outside."""

    def __init__(self, teacher_dim, hidden=None):
        super().__init__()
        hidden = hidden or teacher_dim // 2
        self.net = nn.Sequential(
            nn.Conv2d(2 * teacher_dim, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, 2, 1),
        )

    def forward(self, f1, f2):
        return self.net(torch.cat([f1, f2], dim=1))


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def main():
    ap = argparse.ArgumentParser(description="VPT prompt training for a DINOv3 teacher")
    ap.add_argument("--teacher", default="dinov3_vitl16",
                    help="base dinov3 teacher name (NOT the _vpt variant)")
    ap.add_argument("--datasets", nargs="+", default=["NJDS", "LEVIR_CD", "CDD"])
    ap.add_argument("--data_root", default="/home/dhm/dataset/cliped_ds/")
    ap.add_argument("--phase", default="train", choices=["train", "test"])
    ap.add_argument("--num_tokens", type=int, default=8, help="VPT prompt tokens per layer")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=16, help="pairs per step")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast for the encoder")
    ap.add_argument("--grad_ckpt", action="store_true",
                    help="gradient checkpointing per transformer layer (slower, ~4x "
                    "less activation memory; needed for ViT-L on a 12GB GPU)")
    ap.add_argument("--max_pairs", type=int, default=0,
                    help="cap total pairs (0 = all); useful for smoke runs")
    ap.add_argument("--out_dir", type=str, default=str(VPT_CKPT_DIR))
    opt = ap.parse_args()

    set_seed(opt.seed)
    device = torch.device(opt.device)
    feature_dim = load_config(get_teacher(opt.teacher).checkpoint)["hidden_size"]

    model = build_prompted_model(
        opt.teacher, device, num_tokens=opt.num_tokens,
        requires_grad=True, grad_ckpt=opt.grad_ckpt,
    )
    head = ChangeHead(feature_dim).to(device)
    params = model.prompt_parameters() + list(head.parameters())
    n_train = sum(p.numel() for p in params)
    n_frozen = sum(p.numel() for p in model.hf.parameters())
    print(f"teacher={opt.teacher} dim={feature_dim} | trainable={n_train/1e3:.0f}K "
          f"(prompts+head) vs frozen backbone {n_frozen/1e6:.0f}M | "
          f"prompts: {model.trainable_state()}")

    dataset = ConcatDataset(
        [CDPairsRaw(opt.data_root, ds, opt.phase, opt.max_pairs) for ds in opt.datasets]
    )
    print(f"total pairs: {len(dataset)}")
    loader = DataLoader(dataset, batch_size=opt.batch_size, shuffle=True,
                        num_workers=opt.num_workers, pin_memory=True)

    bce, dice = BceLoss(), DiceLoss()
    optimizer = torch.optim.AdamW(params, lr=opt.lr, weight_decay=opt.weight_decay)
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if opt.amp and device.type == "cuda"
        else torch.autocast("cpu", dtype=torch.bfloat16, enabled=False)
    )

    t0 = time.time()
    for epoch in range(1, opt.epochs + 1):
        model.train()  # keeps the frozen HF stack in eval mode via PromptedDINOv3
        sums = torch.zeros(3, device=device)
        steps = 0
        for img1, img2, label in tqdm(loader, desc=f"vpt [{epoch}/{opt.epochs}]", unit="batch"):
            label = label.to(device, non_blocking=True).squeeze(1)  # [B,H,W] long
            with amp_ctx:
                f1 = model(model.preprocess(img1))
                f2 = model(model.preprocess(img2))
                logits = head(f1, f2)
                logits = F.interpolate(
                    logits, size=label.shape[-2:], mode="bilinear", align_corners=False
                )
                loss = bce(logits, label) + dice(logits, label)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                pred = logits.argmax(1)  # [B,H,W]
                inter = (pred & label.bool()).sum()
                union = (pred | label.bool()).sum()
            sums += torch.stack([loss.detach(), inter, union])
            steps += 1
        loss_avg, inter, union = (s / steps for s in sums)
        print(f"epoch {epoch}: loss={loss_avg.item():.4f} IoU={inter / union.item():.4f} "
              f"({time.time() - t0:.0f}s)")

    tensors_path, meta_path = save_prompt_ckpt(
        model, opt.teacher, Path(opt.out_dir),
        extra_meta={"trained_on": opt.datasets, "phase": opt.phase,
                    "epochs": opt.epochs, "lr": opt.lr},
    )
    head_path = Path(opt.out_dir) / f"{opt.teacher}.head.safetensors"
    save_file({k: v.cpu().contiguous() for k, v in head.state_dict().items()},
              str(head_path))
    print(f"saved prompts: {tensors_path} (+ {meta_path})")
    print(f"head (diagnostics only): {head_path}")
    print(f"next: python analysis/precompute_priors.py --dataset <ds> --phase train "
          f"--out_dir emb_cache_dinov3/<ds>_vpt --teacher {opt.teacher}_vpt --amp")


if __name__ == "__main__":
    main()
