# Precompute frozen SAM image-embedding priors for a CD dataset split.
# Output: {out_dir}/{stem}.safetensors with fp16 t1/t2 [1,256,64,64] + size metadata.
# Usage (from repo root):
#   python analysis/precompute_sam_priors.py --dataset clcd_mini --phase train \
#       --data_root /Users/douhuanmin/dataset/ --out_dir emb_cache/clcd_mini_train
import argparse
import os
import time
from pathlib import Path

import torch
import numpy as np
from skimage.io import imread
from safetensors.torch import save_file

from torchange.models.segment_any_change.segment_anything import sam_model_registry
from torchange.models.segment_any_change.segment_anything.predictor import SamPredictor

IMG_EXTS = {".jpg", ".png", ".jpeg", ".bmp", ".tif", ".tiff"}


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="/Users/douhuanmin/dataset/")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--phase", default="train", choices=["train", "test"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--sam_checkpoint",
                    default=str(Path(__file__).resolve().parents[1] / "sam_vit_h_4b8939.pth"))
    ap.add_argument("--model_type", default="vit_h", choices=["vit_h", "vit_l", "vit_b"])
    args = ap.parse_args()

    a_dir = Path(args.data_root) / args.dataset / args.phase / "A"
    b_dir = Path(args.data_root) / args.dataset / args.phase / "B"
    names = sorted(n for n in os.listdir(a_dir) if os.path.splitext(n)[1].lower() in IMG_EXTS)
    print(f"{len(names)} pairs in {a_dir}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not (out_dir / (os.path.splitext(n)[0] + ".safetensors")).exists()]
    if not todo:
        print("all priors already exist, nothing to do")
        return

    device = pick_device()
    print(f"device: {device}")
    sam = sam_model_registry[args.model_type](checkpoint=args.sam_checkpoint).to(device)
    predictor = SamPredictor(sam)

    t0 = time.time()
    for k, name in enumerate(todo, 1):
        stem = os.path.splitext(name)[0]
        img1 = imread(a_dir / name)
        img2 = imread(b_dir / name)
        with torch.no_grad():
            predictor.set_image(img1)
            e1 = predictor.get_image_embedding()
            predictor.set_image(img2)
            e2 = predictor.get_image_embedding()
        save_file(
            {
                "t1": e1.half().cpu().contiguous(),
                "t2": e2.half().cpu().contiguous(),
                "original_size": torch.tensor(img1.shape[:2]),
                "input_size": torch.tensor(predictor.input_size),
            },
            out_dir / f"{stem}.safetensors",
        )
        print(f"[{k}/{len(todo)}] {stem} ({time.time() - t0:.0f}s elapsed)", flush=True)
    print(f"done: {len(todo)} priors in {out_dir} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
