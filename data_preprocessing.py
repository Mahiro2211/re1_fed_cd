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

def get_centralized_loaders(
    opt: argparse.Namespace
) :
    source_ds_list = [CDDloader(opt, dataset, phase="train", aug=True) for dataset in opt.source_ds]
    for index, i in enumerate(source_ds_list):
        print(f"{index} th source dataset: lens: {len(i)}")
    target_ds_list = [CDDloader(opt, opt.target_ds, phase="test", aug=False)]

    centralized_source_ds = torch.utils.data.ConcatDataset(source_ds_list)

    source_ds_loader = torch.utils.data.DataLoader(centralized_source_ds, batch_size=opt.batch_size, shuffle=True)
    target_ds_loader = torch.utils.data.DataLoader(target_ds_list[0], batch_size=opt.batch_size, shuffle=False)

    print(f"ConcatDataset lens: {len(centralized_source_ds)}")
    return [source_ds_loader, target_ds_loader]