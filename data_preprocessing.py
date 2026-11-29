from utils.dataloaders import CDDloader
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

def get_loaders(
    opt: argparse.Namespace,
) -> tuple[list[list[torch.utils.data.DataLoader]], list[int]]:
    source_ds_list = [CDDloader(opt, dataset, phase="train", aug=True) for dataset in opt.source_ds]
    # target domain is only used for evaluation: use the test split, no augmentation
    target_ds_list = [CDDloader(opt, opt.target_ds, phase="test", aug=False)]

    client_lens = [len(ds) for ds in source_ds_list]
    source_ds_loader_list = [torch.utils.data.DataLoader(ds, batch_size=opt.batch_size, shuffle=True) for ds in source_ds_list]
    target_ds_loader_list = [torch.utils.data.DataLoader(ds, batch_size=opt.batch_size, shuffle=False) for ds in target_ds_list]

    return [source_ds_loader_list, target_ds_loader_list], client_lens