import os

from PIL import Image

from utils.dataloaders import (
    CDDloader,
    is_img,
    resolve_label_name,
    compute_image_statistics,
)
from utils.distillation import resolve_prior_dir
import torch
import argparse
import random
import numpy as np


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _ensure_norm_stats(opt: argparse.Namespace):
    """Populate opt.image_mean/std before CDDloader construction (Ours recipe).

    Stats are pooled exactly over all source datasets, so single-source runs match
    compute_image_statistics on that dataset alone. Skipped when stats were already
    set (e.g. restored from a checkpoint) or when opt.no_norm_stats is truthy.
    """
    if getattr(opt, "image_mean", None) is not None:
        return
    if getattr(opt, "no_norm_stats", False):
        opt.image_mean = opt.image_std = None
        print("Normalization disabled (no_norm_stats); inputs stay in [0,1].")
        return
    source_dirs = [str(opt.data_root) + str(d) for d in opt.source_ds]
    opt.image_mean, opt.image_std = compute_image_statistics(source_dirs)
    mean = np.asarray(opt.image_mean).round(4).tolist()
    std = np.asarray(opt.image_std).round(4).tolist()
    print(
        f"Pooled norm stats over {len(source_dirs)} source dataset(s): mean={mean} std={std}"
    )


def _make_loader(dataset, opt, shuffle):
    # Images are decoded in CDDloader.__getitem__, so the worker count decides whether
    # data loading overlaps with GPU compute; --num_workers must reach the DataLoader here.
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=opt.batch_size,
        shuffle=shuffle,
        num_workers=getattr(opt, "num_workers", 0),
        pin_memory=torch.cuda.is_available(),
    )


def get_loaders(
    opt: argparse.Namespace,
) -> tuple[list[list[torch.utils.data.DataLoader]], list[int]]:
    _ensure_norm_stats(opt)
    source_ds_list = [
        CDDloader(
            opt, dataset, phase="train", aug=True, prior_dir=resolve_prior_dir(opt)
        )
        for dataset in opt.source_ds
    ]
    # target domain is only used for evaluation: use the test split, no augmentation
    target_ds_list = [CDDloader(opt, opt.target_ds, phase="test", aug=False)]

    client_lens = [len(ds) for ds in source_ds_list]
    source_ds_loader_list = [
        _make_loader(ds, opt, shuffle=True) for ds in source_ds_list
    ]
    target_ds_loader_list = [
        _make_loader(ds, opt, shuffle=False) for ds in target_ds_list
    ]

    return [source_ds_loader_list, target_ds_loader_list], client_lens


def get_centralized_loaders(opt: argparse.Namespace):
    _ensure_norm_stats(opt)
    source_ds_list = [
        CDDloader(
            opt, dataset, phase="train", aug=True, prior_dir=resolve_prior_dir(opt)
        )
        for dataset in opt.source_ds
    ]
    for index, i in enumerate(source_ds_list):
        print(f"{index} th source dataset: lens: {len(i)}")
    target_ds_list = [CDDloader(opt, opt.target_ds, phase="test", aug=False)]

    centralized_source_ds = torch.utils.data.ConcatDataset(source_ds_list)

    source_ds_loader = _make_loader(centralized_source_ds, opt, shuffle=True)
    target_ds_loader = _make_loader(target_ds_list[0], opt, shuffle=False)

    print(f"ConcatDataset lens: {len(centralized_source_ds)}")
    return [source_ds_loader, target_ds_loader]
