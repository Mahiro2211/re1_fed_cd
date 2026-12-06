import os
import sys

# Running this file directly puts BIT/ (not the project root) on sys.path.
# Add the parent directory so top-level packages (models, utils, losses, ...)
# are importable regardless of the current working directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.bit_cd import build_bit_cd_model
from utils.common import CosOneCycle
from data_preprocessing import get_centralized_loaders
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import argparse
import copy

def  _train_centralized(opt, logger):
    set_seed(opt.seed)

    source_laoder, target_loader = get_centralized_loaders(opt=opt)
    logger.info(f"centralized training samples: {len(source_laoder)}, target source samples: {len(target_loader)}")

    # Prior distillation is fully decoupled from the student class:
    # teacher = frozen priors on disk (teachers/ registry), student features
    # come from a utils.distillation adapter, the projector lives in the
    # PriorDistiller. All three are None/plain when --prior_dir is unset.
    model = build_bit_cd_model(net_name=opt.net_name).to(opt.device) # came from the paper above
    global_model_weight = model.state_dict()
    adapter = get_distill_adapter(opt)
    distiller = build_distiller(opt, logger=logger)
    if distiller is not None:
        distiller = distiller.to(opt.device)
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
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + (list(distiller.parameters()) if distiller is not None else []),
        lr=opt.lr, weight_decay=opt.weight_decay)
    if opt.scheduler == "cosine":
        # Ours recipe: per-epoch CosOneCycle without warmup (up_rate=0)
        scheduler = CosOneCycle(optimizer, max_lr=opt.lr, epochs=opt.epochs, up_rate=0)
    else:
        scheduler = None
    # Gradient accumulation: step once accumulate_iter batches are gathered so the
    # effective batch size reaches eff_batch (Ours: 64) regardless of --batch_size.
    accumulate_iter = max(round(opt.eff_batch / opt.batch_size), 1)
    logger.info(f"accumulate_iter={accumulate_iter} (eff_batch={opt.eff_batch}, batch_size={opt.batch_size})")

    # training loop
    scaler = new_scaler(amp_cfg)
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, opt.epochs + 1):
        logger.info(f"Epoch {epoch}/{opt.epochs}")
        epoch_distill = []
        for i, batch in enumerate(source_laoder):
            if distiller is not None:
                im1, im2, label, _, t1_prior, t2_prior, _ = batch
            else:
                im1, im2, label, _, _ = batch
            im1, im2, label = im1.to(opt.device, non_blocking=True),\
                    im2.to(opt.device, non_blocking=True), label.to(opt.device, non_blocking=True)
            label = label.to(torch.long)
            with autocast_context(amp_cfg):
                if distiller is not None:
                    t1_prior = t1_prior.to(opt.device, non_blocking=True)
                    t2_prior = t2_prior.to(opt.device, non_blocking=True)
                    output, f1, f2 = adapter.features(model, im1, im2)
                    loss = bceLoss(output, label) + diceLoss(output, label)
                    d_loss = (distiller(f1, t1_prior) + distiller(f2, t2_prior)) / 2
                    loss = loss + opt.distill_weight * d_loss
                    epoch_distill.append(d_loss.item())
                else:
                    output = model(im1, im2)
                    loss = bceLoss(output, label) + diceLoss(output, label)
            scaler.scale(loss).backward()
            if ((i + 1) % accumulate_iter) == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        if len(source_laoder) % accumulate_iter != 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        if distiller is not None and epoch_distill:
            logger.info(f"distill loss (avg): {sum(epoch_distill) / len(epoch_distill):.4f}")
        if scheduler is not None:
            scheduler.step()
        if epoch % opt.interval == 0 or epoch == opt.epochs:
            metrics = evaluate_model(model, opt, target_loader, amp_cfg=amp_cfg)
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
from utils.distillation import get_distill_adapter, build_distiller

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CD training config')

    parser.add_argument('--source_ds',   nargs='+',  default=['clcd_mini',])
    parser.add_argument('--target_ds',   type=str,   default='clcd_mini')
    parser.add_argument('--batch_size',  type=int,   default=4)
    parser.add_argument('--data_root',   type=str,   default='/Users/douhuanmin/dataset/')
    parser.add_argument('--dual_label',  type=str2bool, default=False)
    parser.add_argument('--epochs',      type=int,   default=2)
    parser.add_argument('--device',      type=str,   default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--lr',          type=float, default=0.001)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--scheduler',   type=str,   default='cosine', choices=['cosine', 'none'],
                        help='per-epoch CosOneCycle (Ours recipe) or constant lr')
    parser.add_argument('--eff-batch',   type=int,   default=64,
                        help='gradient accumulation target total batch size (Ours: 64)')
    parser.add_argument('--no-norm-stats', action='store_true',
                        help='disable per-run dataset normalization; inputs stay in [0,1]')
    parser.add_argument('--prior_dir', type=str, default=None,
                        help='dir of {stem}.safetensors teacher priors; enables spatial-aug-free '
                             'loading and prior distillation when set')
    parser.add_argument('--teacher', type=str, default='sam_vit_h',
                        help='teacher name in the teachers/ registry (metadata/validation only; '
                             'the actual teacher is the frozen prior files)')
    parser.add_argument('--sam_prior_dir', type=str, default=None,
                        help='DEPRECATED alias for --prior_dir (kept so old commands work)')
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
    parser.add_argument('--fp16',        type=str2bool, default=True,
                        help='enable mixed-precision (half precision) training')
    parser.add_argument('--amp_dtype',   type=str,   default='float16',
                        choices=['float16', 'bfloat16'],
                        help='autocast dtype when --fp16 is enabled')

    # for teacher distillation
    parser.add_argument('--distill-weight', type=float, default=0.5,
                        help='weight lambda for the SAM-prior distillation loss')
    parser.add_argument('--teacher_dim', type=int, default=256,
                        help='teacher model dimension for distillation (SAM embedding = 256)')
    opt = parser.parse_args()

    with RunLogger(name="centralized", opt=opt) as logger:
        logger.log_args(opt)  # 全部 argparse 参数
        _train_centralized(opt=opt, logger=logger)

