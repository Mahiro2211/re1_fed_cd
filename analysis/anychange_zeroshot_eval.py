"""Zero-shot evaluation of Segment Any Change (AnyChange) on CD datasets.

No training involved — AnyChange is a training-free SAM-based change
detector. Per image pair it returns instance-level change masks (RLE +
confidence); the predicted change map is the union of all returned masks,
compared against the threshold-128 label with the project's
MetricsAccumulator (P/R/F1/mIoU/IoU/OA/Kappa — same code as training eval).
The SAM checkpoint auto-downloads from a ModelScope mirror (resumable) when
missing or incomplete.

Per-pair results stream into ``{out_dir}/{dataset}_{phase}_{model}.jsonl``
(model-qualified, so vit_h and vit_b runs can share one out_dir); reruns
skip pairs already present (resume) and re-aggregate over the full file,
so partial runs and crashes are safe.

Usage (server, full sets — dir names must match <data_root>/<name>):
  python analysis/anychange_zeroshot_eval.py \
      --data_root /root/autodl-tmp/data --datasets SYSU NJDS LEVIR_CD WHU \
      --embed_cache emb_cache/anychange_zs --points_per_batch 512

Speed notes (GPU): the SAM mask decoder dominates, not the encoder —
``--points_per_batch`` (torchange default 64) is the biggest safe lever;
``--embed_cache`` batches + persists encoder outputs across reruns/sweeps;
``--amp`` adds bf16. Per-dataset jsonl files are independent, so running
each dataset as its own process (tmux panes) parallelizes for free.

Quick local smoke (Mac CPU ~1 min/pair with vit_h; mps is not usable —
torchange's mask generation hits a float64 op MPS doesn't support):
  python analysis/anychange_zeroshot_eval.py \
      --data_root /home/dhm/dataset --datasets levircd_mini \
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
from PIL import Image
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
MODELSCOPE_URL = (
    "https://modelscope.cn/api/v1/models/"
    "yatengLG/ISAT_with_segment_anything_checkpoints/repo"
    "?Revision=master&FilePath=checkpoints%2F{fname}"
)
SAM_SIZES = {
    "vit_h": 2564550879,
    "vit_l": 1244184278,
    "vit_b": 375042383,
}
SAM_FILES = {
    "vit_h": "sam_vit_h_4b8939.pth",
    "vit_l": "sam_vit_l_0b3195.pth",
    "vit_b": "sam_vit_b_01ec64.pth",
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
        print(
            f"{path.name}: wrong size ({path.stat().st_size} != {expected}), redownloading"
        )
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
                with (
                    open(part, mode) as f,
                    tqdm(
                        total=total,
                        initial=start,
                        unit="B",
                        unit_scale=True,
                        desc=path.name,
                    ) as bar,
                ):
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        bar.update(len(chunk))
            if part.stat().st_size != expected:
                raise IOError(
                    f"incomplete download: {part.stat().st_size} != {expected}"
                )
            part.replace(path)
            print(f"checkpoint ready: {path}")
            return
        except (URLError, socket.timeout, ConnectionError, IOError) as e:
            kept = part.stat().st_size if part.exists() else 0
            print(
                f"attempt {attempt}/3 failed ({e}); "
                f"{'resuming from %d bytes' % kept if kept else 'restarting'}"
            )
            time.sleep(5)
    raise RuntimeError(
        f"could not download {path.name} after 3 attempts; download it manually:\n"
        f'  curl -L -o {path} "{url}"'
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
    from torchange.models.segment_any_change.segment_anything.utils.amg import (
        rle_to_mask,
    )

    pred = np.zeros(shape, dtype=bool)
    for rle in changemasks["rles"]:
        pred |= rle_to_mask(rle).astype(bool)
    return pred


def _import_anychange():
    """Import AnyChange without requiring a working ``datasets`` package.

    torchange's package __init__ eagerly imports its HF data builder, which
    hard-imports ``datasets``; a version clash there (e.g. old datasets vs
    huggingface_hub>=1.0 which dropped BucketNotFoundError) blocks model
    loading even though the eval path never touches that builder. If
    ``datasets`` is unimportable, slip a stub module in so the real import
    succeeds — actual ``datasets`` users in the process still see the stub
    fail loudly at call time instead of silently.
    """
    import sys
    import types

    try:
        import datasets  # noqa: F401
    except Exception:
        if "datasets" not in sys.modules:
            stub = types.ModuleType("datasets")

            def _missing(*_a, **_k):
                raise RuntimeError(
                    "torchange's HF data builder needs a working 'datasets' "
                    "install (pip install -U datasets huggingface_hub), "
                    "but it is broken in this env; the eval path never uses it"
                )

            stub.load_dataset = _missing
            stub.concatenate_datasets = _missing
            sys.modules["datasets"] = stub
    from torchange.models.segment_any_change import AnyChange

    return AnyChange


def build_model(opt, device: torch.device):
    AnyChange = _import_anychange()

    m = AnyChange(opt.model, sam_checkpoint=str(opt.sam_ckpt))
    if str(m.device) != str(device):  # torchange picks cuda/cpu on its own
        m.device = device
        m.sam = m.sam.to(device)
    m.make_mask_generator(
        points_per_side=opt.points_per_side,
        points_per_batch=opt.points_per_batch,
        stability_score_thresh=opt.stability,
    )
    # demo.ipynb / anychange_cached_demo.py hyperparameters
    m.set_hyperparameters(
        change_confidence_threshold=opt.conf_thresh,
        auto_threshold=opt.auto_threshold,
        use_normalized_feature=not opt.no_normalized_feature,
        match_hist=opt.match_hist,
        bitemporal_match=not opt.no_bitemporal_match,
    )
    return m


def _amp_ctx(opt, device):
    from contextlib import nullcontext

    if opt.amp and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def batched_encode(model, imgs):
    """Batched SAM encoder over HWC uint8 images.

    Replicates SamPredictor.set_image per image (longest-side resize to the
    encoder's img_size, pad bottom/right) but runs one batched ViT forward —
    much better GPU utilization than per-image set_image calls. Returns a
    list of {'image_embedding': cpu fp16 [1,256,64,64], 'original_size': tuple}.
    """
    predictor = model.maskgen.predictor
    size = predictor.model.image_encoder.img_size
    canvases = []
    for img in imgs:
        r = predictor.transform.apply_image(img)
        t = torch.as_tensor(np.ascontiguousarray(r)).permute(2, 0, 1).float()
        h, w = t.shape[-2:]
        canvas = torch.zeros(3, size, size)
        canvas[:, :h, :w] = t
        canvases.append(canvas)
    x = predictor.model.preprocess(torch.stack(canvases).to(model.device))
    with torch.no_grad():
        emb = predictor.model.image_encoder(x)
    return [
        {
            "image_embedding": emb[i : i + 1].half().cpu(),
            "original_size": tuple(img.shape[:2]),
        }
        for i, img in enumerate(imgs)
    ]


def ensure_embeddings(model, opt, device, todo_names, a_dir, b_dir, cache_dir):
    """Precompute missing pair-embedding caches with the batched encoder.

    Cache format == anychange_cached_demo / SAM prior format: per pair
    {t1, t2, original_size, input_size} fp16 safetensors, so caches are
    reusable across reruns and hyperparameter sweeps. Returns {stem: path}.
    """
    paths = {}
    missing = []
    for name in todo_names:
        stem = Path(name).stem
        p = cache_dir / f"{stem}.safetensors"
        paths[stem] = p
        if not p.exists():
            missing.append(name)
    if not missing:
        return paths

    cache_dir.mkdir(parents=True, exist_ok=True)
    # CPU matrix ops don't benefit from batching (measured 8x slower); batch on GPU only
    half = 1 if device.type == "cpu" else max(opt.enc_batch // 2, 1)
    from safetensors.torch import save_file

    img_size = model.maskgen.predictor.model.image_encoder.img_size
    side = img_size if isinstance(img_size, int) else img_size[0]
    input_size = (side, side)
    for i in tqdm(
        range(0, len(missing), half),
        desc=f"embed precompute [{cache_dir.name}]",
        unit="batch",
    ):
        chunk = missing[i : i + half]
        imgs = [load_rgb(a_dir / n) for n in chunk] + [
            load_rgb(b_dir / n) for n in chunk
        ]
        with _amp_ctx(opt, device):
            embs = batched_encode(model, imgs)
        k = len(chunk)
        for j, n in enumerate(chunk):
            save_file(
                {
                    "t1": embs[j]["image_embedding"],
                    "t2": embs[k + j]["image_embedding"],
                    "original_size": torch.tensor(embs[j]["original_size"]),
                    "input_size": torch.tensor(input_size),
                },
                paths[Path(n).stem],
            )
    return paths


def forward_postprocess(model, changemasks):
    """Replicate SegmentAnyChange.forward's postprocessing (NMS + top-1000)."""
    from torchvision.ops.boxes import batched_nms

    keep = batched_nms(
        changemasks["boxes"].float(),
        changemasks["iou_preds"],
        torch.zeros_like(changemasks["boxes"][:, 0]),
        iou_threshold=model.maskgen.box_nms_thresh,
    )
    changemasks.filter(keep)
    if len(changemasks["rles"]) > 1000:
        scores = changemasks["change_confidence"]
        sorted_scores, _ = torch.sort(scores, descending=True, stable=True)
        changemasks.filter(scores > sorted_scores[1000])
    return changemasks


def predict_pair(model, im1, im2, cache_file=None):
    """Embed (cached or fresh) + proposal + match + forward's postprocess.

    Returns (changemasks, embed_sec, match_sec). Mirrors
    SegmentAnyChange.forward exactly; the caller must clear_cached_embedding
    around batch loops (handled here via set_cached_embedding/extract).
    """
    from safetensors.torch import load_file, save_file

    t0 = time.time()
    if cache_file is not None and Path(cache_file).exists():
        d = load_file(str(cache_file))
        model.set_cached_embedding(
            {k: v.float() if k in ("t1", "t2") else v for k, v in d.items()}
        )
    else:
        model.extract_image_embedding(im1, im2)
        if cache_file is not None:
            save_file(
                {
                    "t1": model.embed_data1["image_embedding"].float().half().cpu(),
                    "t2": model.embed_data2["image_embedding"].float().half().cpu(),
                    "original_size": torch.tensor(model.embed_data1["original_size"]),
                    "input_size": torch.tensor(
                        tuple(model.maskgen.predictor.input_size)
                    ),
                },
                str(cache_file),
            )
    embed_sec = time.time() - t0

    t1 = time.time()
    data = model.proposal(im1, im2)
    cm = forward_postprocess(model, model.bitemporal_match(**data))
    return cm, embed_sec, time.time() - t1


def eval_dataset(opt, ds: str, device: torch.device) -> dict:
    phase = opt.phase
    a_dir = Path(opt.data_root) / ds / phase / "A"
    b_dir = Path(opt.data_root) / ds / phase / "B"
    l_dir = Path(opt.data_root) / ds / phase / "label"
    for d in (a_dir, b_dir, l_dir):
        if not d.is_dir():
            raise FileNotFoundError(
                f"missing {d} — expected <data_root>/{ds}/{phase}/{{A,B,label}}"
            )

    names = sorted(n for n in os.listdir(a_dir) if Path(n).suffix.lower() in IMG_EXTS)
    if opt.limit:
        names = names[: opt.limit]

    out_dir = Path(opt.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # model-qualified: vit_h/vit_b runs sharing an out_dir must not see each
    # other's records as "done" (a shared file would skip-all and mix metrics)
    jsonl = out_dir / f"{ds}_{phase}_{opt.model}.jsonl"
    done = set()
    records = []
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            r = json.loads(line)
            records.append(r)
            done.add(r["stem"])

    todo = [n for n in names if Path(n).stem not in done]
    if not todo:
        print(
            f"[{ds}/{phase}] all {len(names)} pairs already evaluated, aggregating only"
        )

    mask_dir = None
    if opt.save_masks and todo:
        # pseudo-labels: binarized union prediction per pair, label size, 0/255
        mask_dir = out_dir / f"masks_{ds}_{phase}_{opt.model}"
        mask_dir.mkdir(parents=True, exist_ok=True)

    model = None
    cache_dir = None
    cache_paths = {}
    if todo:
        model = build_model(opt, device)
        if opt.embed_cache:
            # model-qualified: vit_b/vit_h embeddings have the same shape, a shared
            # cache would silently feed one model's features to the other
            cache_dir = Path(opt.embed_cache) / f"{ds}_{phase}_{opt.model}"
            cache_paths = ensure_embeddings(
                model, opt, device, todo, a_dir, b_dir, cache_dir
            )

    acc = MetricsAccumulator()  # running stats over pairs done in THIS process
    embed_total = match_total = 0.0
    with jsonl.open("a") as f:
        for name in tqdm(todo, desc=f"anychange [{ds}/{phase}]", unit="pair"):
            stem = Path(name).stem
            im1 = load_rgb(a_dir / name)
            im2 = load_rgb(b_dir / name)

            t0 = time.time()
            model.clear_cached_embedding()  # forward() reuses embed_data across calls!
            with _amp_ctx(opt, device):
                changemasks, embed_sec, match_sec = predict_pair(
                    model, im1, im2, cache_paths.get(stem)
                )
            sec = time.time() - t0
            embed_total += embed_sec
            match_total += match_sec

            gt = imread(l_dir / name)
            if gt.ndim == 3:
                gt = gt[..., 0]
            pred = rasterize(changemasks, gt.shape)
            if pred.shape != gt.shape:  # defensive; masks should match label size
                raise ValueError(f"{ds}/{stem}: pred {pred.shape} != label {gt.shape}")

            acc.update(gt >= 128, pred)
            if mask_dir is not None:
                Image.fromarray(pred.astype(np.uint8) * 255).save(
                    mask_dir / f"{stem}.png"
                )
            f.write(
                json.dumps(
                    {
                        "stem": stem,
                        "n_masks": int(len(changemasks["rles"])),
                        "sec": round(sec, 2),
                        "embed_sec": round(embed_sec, 2),
                        "match_sec": round(match_sec, 2),
                        **per_pair_counts(gt >= 128, pred),
                    }
                )
                + "\n"
            )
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
    metrics["masks_per_pair"] = (
        round(float(np.mean([r["n_masks"] for r in records])), 2) if records else 0.0
    )
    metrics["sec_per_pair"] = (
        round(float(np.mean([r["sec"] for r in records])), 2) if records else 0.0
    )
    staged = [r for r in records if "embed_sec" in r]
    metrics["embed_sec_per_pair"] = (
        round(float(np.mean([r["embed_sec"] for r in staged])), 2) if staged else 0.0
    )
    metrics["match_sec_per_pair"] = (
        round(float(np.mean([r["match_sec"] for r in staged])), 2) if staged else 0.0
    )

    summary = {
        "dataset": ds,
        "phase": phase,
        "device": str(device),
        "model": opt.model,
        **metrics,
    }
    (out_dir / f"{ds}_{phase}_{opt.model}.json").write_text(
        json.dumps(summary, indent=2)
    )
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
    ap.add_argument("--data_root", default="/home/dhm/dataset/cliped_ds/")
    ap.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="dataset dir names under data_root (e.g. SYSU NJDS LEVIR_CD WHU)",
    )
    ap.add_argument("--phase", default="test", choices=["train", "test", "val"])
    ap.add_argument(
        "--limit", type=int, default=None, help="evaluate only the first N pairs"
    )
    ap.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="auto = cuda if available else cpu (matches torchange). "
        "mps currently breaks in torchange mask generation (float64)",
    )
    ap.add_argument("--model", default="vit_h", choices=["vit_h", "vit_l", "vit_b"])
    ap.add_argument(
        "--sam_ckpt",
        type=Path,
        default=None,
        help="SAM checkpoint path; defaults to <repo root>/<sam_<model> file>",
    )
    ap.add_argument("--points_per_side", type=int, default=32)
    ap.add_argument(
        "--points_per_batch",
        type=int,
        default=64,
        help="decoder point prompts per forward; default is torchange's 64 "
        "(=16 decoder calls per image at pps=32). Raise to 256-1024 on "
        "GPU for a large speedup, same masks",
    )
    ap.add_argument("--stability", type=float, default=0.95)
    ap.add_argument(
        "--conf_thresh",
        type=float,
        default=145,
        help="change_confidence_threshold (angle in degrees)",
    )
    ap.add_argument(
        "--embed_cache",
        default=None,
        help="dir for per-pair SAM embedding caches (batched-encoder "
        "precompute; reused across reruns/sweeps). Same format as "
        "the SAM priors",
    )
    ap.add_argument(
        "--enc_batch",
        type=int,
        default=8,
        help="images per batched encoder forward during precompute",
    )
    ap.add_argument(
        "--amp",
        action="store_true",
        help="bf16 autocast on cuda (encoder+decoder); small numeric drift",
    )
    ap.add_argument("--auto_threshold", action="store_true")
    ap.add_argument("--no_normalized_feature", action="store_true")
    ap.add_argument("--no_bitemporal_match", action="store_true")
    ap.add_argument(
        "--match_hist",
        action="store_true",
        help="histogram-match t2 to t1 before matching",
    )
    ap.add_argument("--out_dir", default="results/anychange_zeroshot")
    ap.add_argument(
        "--save_masks",
        action="store_true",
        help="write each pair's binarized union prediction as PNG "
        "(0/255, label size) into masks_{ds}_{phase}_{model}/ under "
        "--out_dir — pseudo-labels for the co-training experiments",
    )
    opt = ap.parse_args()

    if opt.sam_ckpt is None:  # per-model default filename; auto-download fills it
        opt.sam_ckpt = ROOT / SAM_FILES[opt.model]

    device = pick_device(opt.device)
    print(f"device: {device} | model: {opt.model} | ckpt: {opt.sam_ckpt}")
    ensure_sam_checkpoint(opt.sam_ckpt, opt.model)

    rows = []
    for ds in opt.datasets:
        summary = eval_dataset(opt, ds, device)
        rows.append(summary)
        print(
            f"[{ds}/{opt.phase}] pairs={summary['n_pairs']} "
            f"P={summary['precision']:.4f} R={summary['recall']:.4f} F1={summary['f1']:.4f} "
            f"IoU={summary['iou']:.4f} mIoU={summary['miou']:.4f} OA={summary['oa']:.4f} "
            f"Kappa={summary['kappa']:.4f} ({summary['sec_per_pair']}s/pair)"
        )

    out_dir = Path(opt.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"summary_{opt.phase}.csv"
    fields = [
        "dataset",
        "phase",
        "model",
        "device",
        "n_pairs",
        "masks_per_pair",
        "precision",
        "recall",
        "f1",
        "iou",
        "miou",
        "oa",
        "kappa",
        "sec_per_pair",
        "embed_sec_per_pair",
        "match_sec_per_pair",
    ]
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerows(rows)
    print(f"summary -> {csv_path}")


if __name__ == "__main__":
    main()
