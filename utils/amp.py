"""混合精度（半精度）训练配置工具。

用法：
    cfg = resolve_amp(opt.fp16, opt.device, opt.amp_dtype, logger)
    with autocast_context(cfg):
        output = model(x1, x2)
        loss = criterion(output, target)
    scaler = new_scaler(cfg)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

策略：
- CUDA + float16：autocast + GradScaler 动态损失缩放（默认半精度方案）
- CUDA + bfloat16：autocast，不需要 GradScaler
- CPU：PyTorch 只支持 bfloat16 autocast，float16 请求自动回退，且不需要 GradScaler
"""

from contextlib import nullcontext
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AmpConfig:
    enabled: bool
    device_type: str
    dtype: torch.dtype | None
    use_scaler: bool
    requested_dtype: str
    note: str = ""


def resolve_amp(use_fp16, device, dtype="float16", logger=None):
    """根据参数与设备解析出可用的 AMP 配置；任何不支持的组合都安全降级。"""
    device_type = torch.device(device).type

    if not use_fp16:
        cfg = AmpConfig(False, device_type, None, False, dtype)
        if logger is not None:
            logger.info("AMP disabled (--fp16=False)")
        return cfg

    if device_type == "cuda":
        amp_dtype = torch.float16 if dtype == "float16" else torch.bfloat16
        use_scaler = dtype == "float16"
        note = ""
    elif device_type == "cpu":
        amp_dtype = torch.bfloat16
        use_scaler = False
        note = (
            "float16 autocast is CUDA-only; using bfloat16 on CPU"
            if dtype == "float16"
            else ""
        )
    else:
        cfg = AmpConfig(
            False,
            device_type,
            None,
            False,
            dtype,
            f"AMP is not supported on device type '{device_type}'; disabled",
        )
        if logger is not None:
            logger.info(cfg.note)
        return cfg

    cfg = AmpConfig(True, device_type, amp_dtype, use_scaler, dtype, note)
    if logger is not None:
        logger.info(
            f"AMP enabled: {device_type} {dtype} "
            f"(grad scaler: {'on' if use_scaler else 'off'})"
        )
        if note:
            logger.info(note)
    return cfg


def autocast_context(cfg):
    """返回 autocast 上下文；未启用 AMP 时返回空上下文。"""
    if not cfg.enabled:
        return nullcontext()
    return torch.autocast(device_type=cfg.device_type, dtype=cfg.dtype)


def new_scaler(cfg):
    """为当前优化器创建 GradScaler；不需要缩放时返回 disabled 的 scaler。"""
    return torch.amp.GradScaler(cfg.device_type, enabled=cfg.use_scaler)
