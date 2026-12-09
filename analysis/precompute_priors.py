# Precompute frozen teacher priors for a CD dataset split.
# Output: {out_dir}/{stem}.safetensors with fp16 t1/t2 [1,C,h,w] + size metadata.
# Teachers come from the teachers/ registry (--teacher); the on-disk format is
# teacher-agnostic, so priors computed once work for any training code.
# Usage (from repo root):
#   python analysis/precompute_priors.py --dataset clcd_mini --phase train \
#       --data_root /home/dhm/dataset/cliped_ds/ --out_dir emb_cache/clcd_mini_train \
#       --teacher sam_vit_h
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from skimage.io import imread
from safetensors.torch import save_file
from tqdm import tqdm

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teachers import get_teacher

IMG_EXTS = {".jpg", ".png", ".jpeg", ".bmp", ".tif", ".tiff"}


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="/home/dhm/dataset/cliped_ds/")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--phase", default="train", choices=["train", "test"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument(
        "--teacher",
        default="sam_vit_h",
        help="teacher name from the teachers/ registry",
    )
    ap.add_argument(
        "--checkpoint",
        default=None,
        help="override the teacher spec's default checkpoint path",
    )
    ap.add_argument(
        "--amp",
        action="store_true",
        help="bf16 autocast around the teacher forward on cuda "
        "(priors are stored fp16 either way; small numeric drift)",
    )
    args = ap.parse_args()

    spec = get_teacher(args.teacher)
    ckpt = Path(args.checkpoint) if args.checkpoint else spec.checkpoint
    if not ckpt.exists():
        raise FileNotFoundError(
            f"checkpoint for teacher '{spec.name}' not found: {ckpt}\n"
            f"see teachers/README.md for download instructions"
        )

    a_dir = Path(args.data_root) / args.dataset / args.phase / "A"
    b_dir = Path(args.data_root) / args.dataset / args.phase / "B"
    names = sorted(
        n for n in os.listdir(a_dir) if os.path.splitext(n)[1].lower() in IMG_EXTS
    )
    print(f"{len(names)} pairs in {a_dir}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [
        n
        for n in names
        if not (out_dir / (os.path.splitext(n)[0] + ".safetensors")).exists()
    ]
    if not todo:
        print("all priors already exist, nothing to do")
        return

    device = pick_device()
    print(f"teacher: {spec.name} (dim={spec.feature_dim}), checkpoint: {ckpt}")
    print(f"device: {device}")
    encode = spec.build_encoder(device)

    from contextlib import nullcontext

    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if args.amp and device.type == "cuda"
        else nullcontext()
    )

    t0 = time.time()
    for name in tqdm(todo, desc=f"priors [{args.dataset}/{args.phase}]", unit="pair"):
        stem = os.path.splitext(name)[0]
        img1 = imread(a_dir / name)
        img2 = imread(b_dir / name)
        with torch.no_grad(), amp_ctx:
            e1 = encode(img1)
            e2 = encode(img2)
        record = {
            "t1": e1.half().cpu().contiguous(),
            "t2": e2.half().cpu().contiguous(),
            "original_size": torch.tensor(img1.shape[:2]),
            # informational encoder-side grid; -1 when the teacher has none
            "input_size": torch.tensor(
                getattr(encode, "last_input_size", None) or [-1, -1]
            ),
        }
        save_file(record, out_dir / f"{stem}.safetensors")
    print(f"done: {len(todo)} priors in {out_dir} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
