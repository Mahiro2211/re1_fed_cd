import os
import sys

# Running this file directly puts ChangeRWKV/ (not the project root) on sys.path.
# Add the parent directory so top-level packages (models, utils, losses, ...)
# are importable regardless of the current working directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from CDDGNet.models.main_model import ChangeDetection
from CDDGNet.models.block.Drop import dropblock_step
from losses.delf import DELFLoss
from utils.common import CosOneCycle

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import argparse
import copy


def _train_fedprox(opt, logger):
    set_seed(opt.seed)
    loaders, client_lens = get_loaders(opt)
    # loaders == [source_ds_loader_list, target_ds_loader_list]
    source_loaders, target_loaders = loaders[0], loaders[1]
    logger.info(
        f"Federated clients: {len(source_loaders)}, local dataset sizes: {client_lens}"
    )

    # model = build_bit_cd_model(net_name=opt.net_name).to(opt.device) # came from the paper above
    model = ChangeDetection(opt=opt).to(opt.device)
    global_model_weight = model.state_dict()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    # calculate the number of trainable parameters
    num_trainable_params = sum(p.numel() for p in trainable_params)
    logger.info(f"Trainable params: {num_trainable_params / 1e6:.2f}M")

    bceLoss = BceLoss()
    diceLoss = DiceLoss()
    delf_criterion = DELFLoss().to(opt.device)

    amp_cfg = resolve_amp(
        getattr(opt, "fp16", False),
        opt.device,
        getattr(opt, "amp_dtype", "float16"),
        logger,
    )

    # Ours recipe knobs, shared with centralized_train.py. The cosine schedule runs
    # over the communication-round horizon; it is bound to a carrier optimizer over
    # the global model (never stepped) and each round reads scheduler.new_lr as the
    # local lr handed to every client's freshly created optimizer.
    if opt.scheduler == "cosine":
        scheduler = CosOneCycle(
            torch.optim.AdamW(model.parameters(), lr=opt.lr),
            max_lr=opt.lr,
            epochs=opt.epochs,
            up_rate=0,
        )
    else:
        scheduler = None
    # Gradient accumulation within each client: step once accumulate_iter batches
    # are gathered so the effective local batch size reaches eff_batch (Ours: 64).
    accumulate_iter = max(round(opt.eff_batch / opt.batch_size), 1)
    logger.info(
        f"accumulate_iter={accumulate_iter} (eff_batch={opt.eff_batch}, batch_size={opt.batch_size})"
    )

    # training loop
    for epoch in range(1, opt.epochs + 1):
        if scheduler is not None:
            scheduler.step()
            round_lr = scheduler.new_lr
        else:
            round_lr = opt.lr
        logger.info(f"Epoch {epoch}/{opt.epochs} round_lr={round_lr:.6g}")
        # FedProx: snapshot the trainable global parameters once per round; every
        # client's proximal term pulls toward this fixed reference during local updates.
        global_params = [p.detach().clone() for p in trainable_params]
        # Simulate training on each client
        client_weights = []
        client_dataset_lens = []
        for client_loader in source_loaders:
            # Simulate training on the client
            local_model = copy.deepcopy(model)
            local_model.train()
            local_params = [p for p in local_model.parameters() if p.requires_grad]
            if opt.local_optimizer == "adamw":
                optimizer = torch.optim.AdamW(
                    local_model.parameters(), lr=round_lr, weight_decay=opt.weight_decay
                )
            else:
                optimizer = torch.optim.SGD(
                    local_model.parameters(),
                    lr=round_lr,
                )
            scaler = new_scaler(amp_cfg)
            optimizer.zero_grad(set_to_none=True)
            for _ in range(opt.local_epochs):
                for i, (im1, im2, label, _, name) in enumerate(client_loader):
                    im1, im2, label = (
                        im1.to(opt.device, non_blocking=True),
                        im2.to(opt.device, non_blocking=True),
                        label.to(opt.device, non_blocking=True),
                    )
                    label = label.to(torch.long)
                    with autocast_context(amp_cfg):
                        output, diff1, diff2, diff3, diff4 = local_model(im1, im2)

                        input1_logits = (
                            output[0] if isinstance(output, tuple) else output
                        )
                        delf_loss = delf_criterion(diff1, input1_logits, label)
                        loss = (
                            bceLoss(output, label)
                            + diceLoss(output, label)
                            + 0.5 * delf_loss
                        )
                        ## Adapt FedProx: add proximal term to the loss. Only trainable
                        ## parameters enter the sum -- BN buffers (running_mean/var,
                        ## num_batches_tracked) receive no gradient and would only
                        ## pollute the logged loss value.
                        if opt.fedprox_mu > 0:
                            prox = sum(
                                torch.sum((lp - gp) ** 2)
                                for lp, gp in zip(local_params, global_params)
                            )
                            loss = loss + (opt.fedprox_mu / 2) * prox
                    scaler.scale(loss).backward()
                    if ((i + 1) % accumulate_iter) == 0:
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                if len(client_loader) % accumulate_iter != 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            client_weights.append(local_model.state_dict())
            client_dataset_lens.append(len(cast(Sized, client_loader.dataset)))

        # Aggregate weights
        global_model_weight = weighted_average_weights(
            client_weights, client_dataset_lens
        )
        model.load_state_dict(global_model_weight)
        dropblock_step(
            model
        )  # ramp DropBlock once per round; locals inherit current drop_prob via deepcopy
        if epoch % opt.interval == 0 or epoch == opt.epochs:
            metrics = evaluate_model(model, opt, target_loaders[0], amp_cfg=amp_cfg)
            logger.log_metrics(epoch, metrics)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


from typing import Sized, cast

from data_preprocessing import get_loaders, set_seed
from federated_algorithms import weighted_average_weights
from utils.tools import evaluate_model
from utils.run_logger import RunLogger
from utils.amp import resolve_amp, autocast_context, new_scaler
from losses.bce import BceLoss
from losses.dice import DiceLoss

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CD training config")

    parser.add_argument(
        "--source_ds", nargs="+", default=["levircd_mini", "whucd_mini"]
    )
    parser.add_argument("--target_ds", type=str, default="clcd_mini")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--data_root", type=str, default="/home/dhm/dataset/cliped_ds/")
    parser.add_argument("--dual_label", type=str2bool, default=False)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument(
        "--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--lr", type=float, default=0.001)

    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--local-optimizer",
        type=str,
        default="adamw",
        choices=["adamw", "sgd"],
        help="local optimizer per client (Ours recipe: adamw; sgd keeps legacy behavior)",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=["cosine", "none"],
        help="per-round CosOneCycle (Ours recipe) or constant lr",
    )
    parser.add_argument(
        "--eff-batch",
        type=int,
        default=64,
        help="gradient accumulation target total batch size per client (Ours: 64)",
    )
    parser.add_argument(
        "--no-norm-stats",
        action="store_true",
        help="disable per-run dataset normalization; inputs stay in [0,1]",
    )

    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--net_name",
        type=str,
        default="base_transformer_pos_s4",
        choices=[
            "base_transformer_pos_s4",
            "base_resnet18",
            "base_transformer_pos_s4_dd8",
            "base_transformer_pos_s4_dd8_dedim8",
        ],
    )
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument(
        "--local_epochs",
        type=int,
        default=1,
        help="number of local passes over each client dataset per round",
    )
    parser.add_argument(
        "--fp16",
        type=str2bool,
        default=False,
        help="enable mixed-precision (half precision) training",
    )
    parser.add_argument(
        "--amp_dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16"],
        help="autocast dtype when --fp16 is enabled",
    )

    # for ChangeRWKV (AAAI 2026)
    parser.add_argument(
        "--backbone",
        type=str,
        default="changerwkv",
        help="Backbone name; resnet50 is retained only as a legacy alias.",
    )
    parser.add_argument(
        "--frequency-strategy",
        type=str,
        default="all_stages",
        choices=["all_stages", "middle_stages", "semantic_stage", "no_frequency"],
        help="Enable frequency modules in all, middle, or semantic stages, or disable them in the backbone and neck.",
    )
    parser.add_argument(
        "--base-channels",
        type=int,
        default=32,
        help="Base channel count of the first backbone stage.",
    )
    parser.add_argument(
        "--wavelet-bottleneck-ratio",
        type=int,
        default=4,
        help="Bottleneck compression ratio for wavelet refinement and fusion convolutions.",
    )
    parser.add_argument(
        "--neck",
        type=str,
        default="fpn+aspp+fuse+drop",
        help="Neck configuration: FPN, ASPP, multiscale fusion, and DropBlock.",
    )
    parser.add_argument(
        "--head", type=str, default="fcn", help="Segmentation prediction head."
    )
    parser.add_argument(
        "--vrwkv-size",
        type=str,
        default="tiny",
        choices=["tiny", "small", "base"],
        help="VRWKV encoder size (depths and embed dims); only used when --backbone changerwkv.",
    )
    parser.add_argument(
        "--vrwkv-drop-path",
        type=float,
        default=0.05,
        help="Stochastic depth rate of the VRWKV encoder; only used when --backbone changerwkv.",
    )

    ## FedProx
    parser.add_argument(
        "--fedprox_mu",
        type=float,
        default=0.2,
        help="FedProx proximal term constant; 0 disables it (reverts to FedAvg)",
    )

    opt = parser.parse_args()

    with RunLogger(name="fedprox", opt=opt) as logger:
        logger.log_args(opt)  # 全部 argparse 参数
        _train_fedprox(opt, logger)
