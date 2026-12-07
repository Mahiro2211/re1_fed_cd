"""Zero-shot evaluation of Segment Any Change (AnyChange) on CD datasets.

No training involved — AnyChange is a training-free SAM-based change
detector. Per image pair it returns instance-level change masks (RLE +
confidence); the predicted change map is the union of all returned masks,
compared against the threshold-128 label with the project's
MetricsAccumulator (P/R/F1/mIoU/IoU/OA/Kappa — same code as training eval).
The SAM checkpoint auto-downloads from a ModelScope mirror (resumable) when
missing or incomplete.

Per-pair results stream into ``{out_dir}/{dataset}_{phase}.jsonl``; reruns
skip pairs already present (resume) and re-aggregate over the full file,
so partial runs and crashes are safe.

Usage (server, full sets — dir names must match <data_root>/<name>):
  python analysis/anychange_zeroshot_eval.py \
      --data_root /root/autodl-tmp/data --datasets SYSU NJDS LEVIR_CD WHU

Quick local smoke (Mac CPU ~1 min/pair with vit_h; mps is not usable —
torchange's mask generation hits a float64 op MPS doesn't support):
  python analysis/anychange_zeroshot_eval.py \
      --data_root /Users/douhuanmin/dataset --datasets levircd_mini \
      --phase test --limit 2
"""
import argparse
import csv
import json
import os
import socket
import time
import urllib.request
from pathlib import Path
from urllib.error import URLError

import numpy as np
import torch
from skimage.io import imread
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.tools import MetricsAccumulator

IMG_EXTS = {".jpg", ".png", ".jpeg", ".bmp", ".tif", ".tiff"}

ROOT = Path(__file__).resolve().parents[1]

# ModelScope mirror (works from CN networks where dl.fbaipublicfiles.com is
# blocked); exact byte sizes gate resume/verify. Sizes from the official SAM
# release, vit_h content-verified via torch.load on 2026-12-06.
MODELSCOPE_URL = ("https://modelscope.cn/api/v1/models/"
                  "yatengLG/ISAT_with_segment_anything_checkpoints/repo"
                  "?Revision=master&FilePath=checkpoints%2F{fname}")
SAM_SIZES = {
    "vit_h": 2564550879,
    "vit_l": 1244184278,
    "vit_b": 375042383,
}


def ensure_sam_checkpoint(path: Path, model_type: str) -> None:
    """Download the SAM checkpoint from the ModelScope mirror if missing/incomplete.

    Single-stream with resume (a ``.part`` file continues where it stopped);
    final size must match the official release or an error is raised with a
    manual fallback command.
    """
    expected = SAM_SIZES[model_type]
    if path.exists() and path.stat().st_size == expected:
        return
    if path.exists():
        print(f"{path.name}: wrong size ({path.stat().st_size} != {expected}), redownloading")
        path.unlink()

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    url = MODELSCOPE_URL.format(fname=path.name)
    print(f"downloading {path.name} ({expected / 1e9:.2f} GB) from ModelScope mirror")
    print("tip (AutoDL): `source /etc/network_turbo` first for a faster route")

    from tqdm import tqdm
    for attempt in range(1, 4):
        try:
            start = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 206:  # server ignored Range -> start over
                    start = 0
                mode = "ab" if start else "wb"
                total = expected
                with open(part, mode) as f, tqdm(total=total, initial=start,
                                                 unit="B", unit_scale=True,
                                                 desc=path.name) as bar:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        bar.update(len(chunk))
            if part.stat().st_size != expected:
                raise IOError(f"incomplete download: {part.stat().st_size} != {expected}")
            part.replace(path)
            print(f"checkpoint ready: {path}")
            return
        except (URLError, socket.timeout, ConnectionError, IOError) as e:
            kept = part.stat().st_size if part.exists() else 0
            print(f"attempt {attempt}/3 failed ({e}); "
                  f"{'resuming from %d bytes' % kept if kept else 'restarting'}")
            time.sleep(5)
    raise RuntimeError(
        f"could not download {path.name} after 3 attempts; download it manually:\n"
        f"  curl -L -o {path} \"{url}\""
    )


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    # mirror torchange's own choice; mps opt-in only (see --device help)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_rgb(path: Path) -> np.ndarray:
    img = imread(path)
    if img.ndim == 3 and img.shape[2] == 4:  # drop alpha if present
        img = img[..., :3]
    return img


def rasterize(changemasks, shape) -> np.ndarray:
    """Union of the returned change masks -> binary map [H, W] (bool)."""
    from torchange.models.segment_any_change.segment_anything.utils.amg import rle_to_mask

    pred = np.zeros(shape, dtype=bool)
    for rle in changemasks["rles"]:
        pred |= rle_to_mask(rle).astype(bool)
    return pred


def build_model(opt, device: torch.device):
    from torchange.models.segment_any_change import AnyChange

    m = AnyChange(opt.model, sam_checkpoint=str(opt.sam_ckpt))
    if str(m.device) != str(device):  # torchange picks cuda/cpu on its own
        m.device = device
        m.sam = m.sam.to(device)
    m.make_mask_generator(points_per_side=opt.points_per_side,
                          stability_score_thresh=opt.stability)
    # demo.ipynb / anychange_cached_demo.py hyperparameters
    m.set_hyperparameters(change_confidence_threshold=opt.conf_thresh,
                          auto_threshold=opt.auto_threshold,
                          use_normalized_feature=not opt.no_normalized_feature,
                          match_hist=opt.match_hist,
                          bitemporal_match=not opt.no_bitemporal_match)
    return m


def eval_dataset(opt, ds: str, device: torch.device) -> dict:
    phase = opt.phase
    a_dir = Path(opt.data_root) / ds / phase / "A"
    b_dir = Path(opt.data_root) / ds / phase / "B"
    l_dir = Path(opt.data_root) / ds / phase / "label"
    for d in (a_dir, b_dir, l_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"missing {d} — expected <data_root>/{ds}/{phase}/{{A,B,label}}")

    names = sorted(n for n in os.listdir(a_dir) if Path(n).suffix.lower() in IMG_EXTS)
    if opt.limit:
        names = names[:opt.limit]

    out_dir = Path(opt.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / f"{ds}_{phase}.jsonl"
    done = set()
    records = []
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            r = json.loads(line)
            records.append(r)
            done.add(r["stem"])

    todo = [n for n in names if Path(n).stem not in done]
    if not todo:
        print(f"[{ds}/{phase}] all {len(names)} pairs already evaluated, aggregating only")

    model = None
    if todo:
        model = build_model(opt, device)

    acc = MetricsAccumulator()  # running stats over pairs done in THIS process
    with jsonl.open("a") as f:
        for name in tqdm(todo, desc=f"anychange [{ds}/{phase}]", unit="pair"):
            stem = Path(name).stem
            im1 = load_rgb(a_dir / name)
            im2 = load_rgb(b_dir / name)

            t0 = time.time()
            model.clear_cached_embedding()  # forward() reuses embed_data across calls!
            changemasks, _, _ = model.forward(im1, im2)
            sec = time.time() - t0

            gt = imread(l_dir / name)
            if gt.ndim == 3:
                gt = gt[..., 0]
            pred = rasterize(changemasks, gt.shape)
            if pred.shape != gt.shape:  # defensive; masks should match label size
                raise ValueError(f"{ds}/{stem}: pred {pred.shape} != label {gt.shape}")

            acc.update(gt >= 128, pred)
            f.write(json.dumps({
                "stem": stem,
                "n_masks": int(len(changemasks["rles"])),
                "sec": round(sec, 2),
                **per_pair_counts(gt >= 128, pred),
            }) + "\n")
            f.flush()

    # aggregate over the FULL jsonl (resume-safe: includes earlier runs)
    records = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    total = MetricsAccumulator()
    total.tn = sum(r["tn"] for r in records)
    total.fp = sum(r["fp"] for r in records)
    total.fn = sum(r["fn"] for r in records)
    total.tp = sum(r["tp"] for r in records)
    metrics = total.metrics_dict()
    metrics["n_pairs"] = len(records)
    metrics["masks_per_pair"] = round(float(np.mean([r["n_masks"] for r in records])), 2) if records else 0.0
    metrics["sec_per_pair"] = round(float(np.mean([r["sec"] for r in records])), 2) if records else 0.0

    summary = {"dataset": ds, "phase": phase, "device": str(device),
               "model": opt.model, **metrics}
    (out_dir / f"{ds}_{phase}.json").write_text(json.dumps(summary, indent=2))
    return summary


def per_pair_counts(gt: np.ndarray, pred: np.ndarray) -> dict:
    gt_b, pred_b = gt.ravel(), pred.ravel()
    return {
        "tn": int(np.count_nonzero(~gt_b & ~pred_b)),
        "fp": int(np.count_nonzero(~gt_b & pred_b)),
        "fn": int(np.count_nonzero(gt_b & ~pred_b)),
        "tp": int(np.count_nonzero(gt_b & pred_b)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data_root", default="/Users/douhuanmin/dataset/")
    ap.add_argument("--datasets", nargs="+", required=True,
                    help="dataset dir names under data_root (e.g. SYSU NJDS LEVIR_CD WHU)")
    ap.add_argument("--phase", default="test", choices=["train", "test", "val"])
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N pairs")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
                    help="auto = cuda if available else cpu (matches torchange). "
                         "mps currently breaks in torchange mask generation (float64)")
    ap.add_argument("--model", default="vit_h", choices=["vit_h", "vit_l", "vit_b"])
    ap.add_argument("--sam_ckpt", type=Path, default=ROOT / "sam_vit_h_4b8939.pth")
    ap.add_argument("--points_per_side", type=int, default=32)
    ap.add_argument("--stability", type=float, default=0.95)
    ap.add_argument("--conf_thresh", type=float, default=145,
                    help="change_confidence_threshold (angle in degrees)")
    ap.add_argument("--auto_threshold", action="store_true")
    ap.add_argument("--no_normalized_feature", action="store_true")
    ap.add_argument("--no_bitemporal_match", action="store_true")
    ap.add_argument("--match_hist", action="store_true",
                    help="histogram-match t2 to t1 before matching")
    ap.add_argument("--out_dir", default="results/anychange_zeroshot")
    opt = ap.parse_args()

    device = pick_device(opt.device)
    print(f"device: {device} | model: {opt.model} | ckpt: {opt.sam_ckpt}")
    ensure_sam_checkpoint(opt.sam_ckpt, opt.model)

    rows = []
    for ds in opt.datasets:
        summary = eval_dataset(opt, ds, device)
        rows.append(summary)
        print(f"[{ds}/{opt.phase}] pairs={summary['n_pairs']} "
              f"P={summary['precision']:.4f} R={summary['recall']:.4f} F1={summary['f1']:.4f} "
              f"IoU={summary['iou']:.4f} mIoU={summary['miou']:.4f} OA={summary['oa']:.4f} "
              f"Kappa={summary['kappa']:.4f} ({summary['sec_per_pair']}s/pair)")

    out_dir = Path(opt.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"summary_{opt.phase}.csv"
    fields = ["dataset", "phase", "model", "device", "n_pairs", "masks_per_pair",
              "precision", "recall", "f1", "iou", "miou", "oa", "kappa", "sec_per_pair"]
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerows(rows)
    print(f"summary -> {csv_path}")


if __name__ == "__main__":
    main()
