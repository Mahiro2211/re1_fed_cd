import os
import sys

# Running this file directly puts BIT/ (not the project root) on sys.path.
# Add the parent directory so top-level packages (models, utils, losses, ...)
# are importable regardless of the current working directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.bit_cd import build_bit_cd_model
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import argparse
import copy
def _train_fedavg(opt, logger):
    set_seed(opt.seed)
    loaders, client_lens = get_loaders(opt)
    # loaders == [source_ds_loader_list, target_ds_loader_list]
    source_loaders, target_loaders = loaders[0], loaders[1]
    logger.info(f"Federated clients: {len(source_loaders)}, local dataset sizes: {client_lens}")

    model = build_bit_cd_model(net_name=opt.net_name).to(opt.device) # came from the paper above
    global_model_weight = model.state_dict()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    # calculate the number of trainable parameters
    num_trainable_params = sum(p.numel() for p in trainable_params)
    logger.info(f"Trainable params: {num_trainable_params / 1e6:.2f}M")

    bceLoss = BceLoss()
    diceLoss = DiceLoss()
    amp_cfg = resolve_amp(
        getattr(opt, "fp16", False),
        opt.device,
        getattr(opt, "amp_dtype", "float16"),
        logger,
    )

    # training loop
    for epoch in range(1, opt.epochs + 1):
        logger.info(f"Epoch {epoch}/{opt.epochs}")
        # Simulate training on each client
        client_weights = []
        client_dataset_lens = []
        for client_loader in source_loaders:
            # Simulate training on the client
            local_model = copy.deepcopy(model)
            local_model.train()
            optimizer = torch.optim.SGD(local_model.parameters(), lr=opt.lr, momentum=opt.momentum)
            scaler = new_scaler(amp_cfg)
            for _ in range(opt.local_epochs):
                for im1, im2, label, _, name in client_loader:
                    im1, im2, label = im1.to(opt.device, non_blocking=True),\
                          im2.to(opt.device, non_blocking=True), label.to(opt.device, non_blocking=True)
                    label = label.to(torch.long)
                    optimizer.zero_grad(set_to_none=True)
                    with autocast_context(amp_cfg):
                        output = local_model(im1, im2)
                        loss = bceLoss(output, label) + diceLoss(output, label)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
            client_weights.append(local_model.state_dict())
            client_dataset_lens.append(len(cast(Sized, client_loader.dataset)))
        
        # Aggregate weights
        global_model_weight = weighted_average_weights(client_weights, client_dataset_lens)
        model.load_state_dict(global_model_weight)
        if epoch % opt.interval == 0 or epoch == opt.epochs:
            metrics = evaluate_model(model, opt, target_loaders[0], amp_cfg=amp_cfg)
            logger.log_metrics(epoch, metrics)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')
from typing import Sized, cast

from data_preprocessing import get_loaders, set_seed
from federated_algorithms import weighted_average_weights
from utils.tools import evaluate_model
from utils.run_logger import RunLogger
from utils.amp import resolve_amp, autocast_context, new_scaler
from losses.bce import BceLoss
from losses.dice import DiceLoss

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CD training config')

    parser.add_argument('--source_ds',   nargs='+',  default=['levircd_mini', 'whucd_mini'])
    parser.add_argument('--target_ds',   type=str,   default='clcd_mini')
    parser.add_argument('--batch_size',  type=int,   default=4)
    parser.add_argument('--data_root',   type=str,   default='/Users/douhuanmin/dataset/')
    parser.add_argument('--dual_label',  type=str2bool, default=False)
    parser.add_argument('--epochs',      type=int,   default=2)
    parser.add_argument('--device',      type=str,   default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--lr',          type=float, default=0.001)
    parser.add_argument('--momentum',    type=float, default=0.9)
    parser.add_argument('--num_workers', type=int,   default=0)
    parser.add_argument('--seed',        type=int,   default=42)
    parser.add_argument('--net_name',    type=str,   default='base_transformer_pos_s4', \
                        choices=['base_transformer_pos_s4', \
                                'base_resnet18', \
                                'base_transformer_pos_s4_dd8', \
                                'base_transformer_pos_s4_dd8_dedim8'])
    parser.add_argument('--interval',    type=int,   default=10)
    parser.add_argument('--local_epochs', type=int,  default=1,
                        help='number of local passes over each client dataset per round')
    parser.add_argument('--fp16',        type=str2bool, default=False,
                        help='enable mixed-precision (half precision) training')
    parser.add_argument('--amp_dtype',   type=str,   default='float16',
                        choices=['float16', 'bfloat16'],
                        help='autocast dtype when --fp16 is enabled')
    opt = parser.parse_args()

    with RunLogger(name="fedprox", opt=opt) as logger:
        logger.log_args(opt)  # 全部 argparse 参数
        _train_fedavg(opt, logger)


