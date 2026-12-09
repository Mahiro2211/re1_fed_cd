import os
import re
import torch
import numpy as np

from utils.amp import resolve_amp, autocast_context


def _safe_div(num, den):
    return float(num / den) if den else 0.0


class MetricsAccumulator:
    """增量累计二值 mask 的 TN/FP/FN/TP，一次派生全部指标。

    替代对每个 batch 调用多次 sklearn 指标函数：不写盘、不拼接大数组，
    numpy 数组/张量只在内存中做 4 次布尔计数；CUDA 张量只在 GPU 上计数并同步 4 个标量。
    """

    __slots__ = ("tn", "fp", "fn", "tp", "pos_label")

    def __init__(self, pos_label=1):
        if pos_label not in (0, 1):
            raise ValueError("pos_label must be 0 or 1")
        self.pos_label = pos_label
        self.reset()

    def reset(self):
        self.tn = self.fp = self.fn = self.tp = 0

    def update(self, gt, pred):
        """累计一个 batch 的混淆矩阵，gt/pred 可为 numpy 数组或 torch 张量（0/1、0/255 或 bool）。"""
        if (
            isinstance(gt, torch.Tensor)
            and gt.is_cuda
            and isinstance(pred, torch.Tensor)
            and pred.is_cuda
        ):
            gt_b, pred_b = gt > 0, pred > 0
            tp = int(torch.count_nonzero(gt_b & pred_b).item())
            fp = int(torch.count_nonzero(~gt_b & pred_b).item())
            fn = int(torch.count_nonzero(gt_b & ~pred_b).item())
            tn = int(torch.count_nonzero(~gt_b & ~pred_b).item())
        else:
            gt_arr = (
                gt.detach().cpu().numpy()
                if isinstance(gt, torch.Tensor)
                else np.asarray(gt)
            )
            pred_arr = (
                pred.detach().cpu().numpy()
                if isinstance(pred, torch.Tensor)
                else np.asarray(pred)
            )
            gt_b, pred_b = gt_arr.ravel() > 0, pred_arr.ravel() > 0
            tp = int(np.count_nonzero(gt_b & pred_b))
            fp = int(np.count_nonzero(~gt_b & pred_b))
            fn = int(np.count_nonzero(gt_b & ~pred_b))
            tn = int(np.count_nonzero(~gt_b & ~pred_b))

        if self.pos_label == 0:
            self.tn += tp
            self.fp += fn
            self.fn += fp
            self.tp += tn
        else:
            self.tn += tn
            self.fp += fp
            self.fn += fn
            self.tp += tp
        return self

    @property
    def total(self):
        return self.tn + self.fp + self.fn + self.tp

    def counts(self):
        return self.tn, self.fp, self.fn, self.tp

    def _values(self):
        """返回 (precision, recall, f1, mIoU, IoU, OA, kappa)。"""
        tn, fp, fn, tp = self.counts()
        total = self.total
        p = _safe_div(tp, tp + fp)
        r = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * p * r, p + r)
        iou = _safe_div(tp, tp + fp + fn)  # 正类 IoU
        oa = _safe_div(tp + tn, total)
        iou0 = _safe_div(tn, tn + fp + fn)  # 负类 IoU
        ious = [v for d, v in ((tn + fp + fn, iou0), (tp + fp + fn, iou)) if d]
        miou = sum(ious) / len(ious) if ious else 0.0
        pred_pos = _safe_div(tp + fp, total)
        true_pos = _safe_div(tp + fn, total)
        pe = true_pos * pred_pos + (1 - true_pos) * (1 - pred_pos)
        # 只有一个类别时 Kappa 未定义，与 sklearn 的 nan 行为保持一致
        kappa = float((oa - pe) / (1 - pe)) if 1 - pe > 0 else float("nan")
        return p, r, f1, miou, iou, oa, kappa

    def metrics(self):
        """与旧版 metrics_from_mask 相同的 6 元组：(P, R, F1, mIoU, IoU, kappa)。"""
        p, r, f1, miou, iou, _, kappa = self._values()
        return p, r, f1, miou, iou, kappa

    def metrics_dict(self):
        p, r, f1, miou, iou, oa, kappa = self._values()
        return dict(
            precision=p, recall=r, f1=f1, miou=miou, iou=iou, oa=oa, kappa=kappa
        )


def metrics_from_mask(gt, pred, pos_label=1):
    """单次计算指标；与旧版接口兼容，但只做一次混淆矩阵统计。"""
    return MetricsAccumulator(pos_label=pos_label).update(gt, pred).metrics()


def evaluate_model(model, opt, target_loader, amp_cfg=None):
    if amp_cfg is None:
        amp_cfg = resolve_amp(
            getattr(opt, "fp16", False),
            opt.device,
            getattr(opt, "amp_dtype", "float16"),
        )
    was_training = model.training
    model.eval()  # DropBlock/BN must not run in train mode during evaluation
    with torch.no_grad():
        acc = MetricsAccumulator()
        n_pixels, max_label = 0, 0
        for im1, im2, label, _, name in target_loader:
            im1, im2, label = (
                im1.to(opt.device),
                im2.to(opt.device),
                label.to(opt.device),
            )
            label = label.to(torch.long)
            with autocast_context(amp_cfg):
                if getattr(opt, "backbone", None) in (
                    "siamese_wavelet_resnet18",
                    "changerwkv",
                ):  # CDDGNet(AAAI 2026)
                    output, diff1, diff2, diff3, diff4 = model(im1, im2)
                else:
                    output = model(im1, im2)
            _, predicted = torch.max(output.data, 1)
            n_pixels += label.numel()
            if label.numel():
                max_label = max(max_label, int(label.max()))
            acc.update(label, predicted)  # 逐 batch 累计，不再拼接/复制全部 mask
        print(f"Predicted: ({n_pixels},), Label: ({n_pixels},)")
        print(max_label)
        metrics = acc.metrics()
        precision, recall, f1, miou, iou, kappa = metrics
        print(
            f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, mIoU: {miou:.4f}, IoU: {iou:.4f}, Kappa: {kappa:.4f}"
        )
        if was_training:
            model.train()
        return metrics  # 供 RunLogger 写入 CSV


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def get_delf_weight(epoch, step, total_steps, max_weight, warmup_epochs, ramp_epochs):
    if total_steps <= 0:
        return max_weight

    progress = epoch + (step + 1) / total_steps

    if progress < warmup_epochs:
        return 0.0

    if ramp_epochs <= 0:
        return max_weight

    ratio = (progress - warmup_epochs) / ramp_epochs
    ratio = max(0.0, min(1.0, ratio))
    return max_weight * ratio


def save_checkpoint(model, path, opt, epoch, metric):

    torch.save(
        {
            "model_state_dict": unwrap_model(model).state_dict(),
            "epoch": epoch,
            "metric": float(metric),
            "model_config": {
                "net_name": getattr(opt, "net_name", None),
                "backbone": getattr(opt, "backbone", None),
                "frequency_strategy": getattr(opt, "frequency_strategy", None),
                "vrwkv_size": getattr(opt, "vrwkv_size", "small"),
                "vrwkv_drop_path": getattr(opt, "vrwkv_drop_path", 0.05),
                "base_channels": getattr(opt, "base_channels", None),
                "wavelet_bottleneck_ratio": getattr(
                    opt, "wavelet_bottleneck_ratio", None
                ),
                "neck": getattr(opt, "neck", None),
                "head": getattr(opt, "head", None),
                "dual_label": getattr(opt, "dual_label", False),
            },
            "image_mean": np.asarray(opt.image_mean).tolist()
            if getattr(opt, "image_mean", None) is not None
            else [],
            "image_std": np.asarray(opt.image_std).tolist()
            if getattr(opt, "image_std", None) is not None
            else [],
        },
        path,
    )


def find_best_checkpoint(path):  # pyright: ignore[reportRedeclaration]

    if not path:
        return ""
    if os.path.isfile(path):
        return path
    if not os.path.isdir(path):
        raise FileNotFoundError("Pretrained path does not exist: {}".format(path))

    candidates = []
    for name in os.listdir(path):
        if not name.endswith(".pt"):
            continue
        match = re.search(r"_([-+]?[0-9]*\.?[0-9]+)\.pt$", name)
        score = float(match.group(1)) if match else float("-inf")
        candidates.append((score, os.path.getmtime(os.path.join(path, name)), name))
    if not candidates:
        raise FileNotFoundError("No .pt checkpoint found in {}".format(path))
    _, _, best_name = max(candidates)
    return os.path.join(path, best_name)


def find_best_checkpoint(path):

    if not path:
        return ""
    if os.path.isfile(path):
        return path
    if not os.path.isdir(path):
        raise FileNotFoundError("Pretrained path does not exist: {}".format(path))

    candidates = []
    for name in os.listdir(path):
        if not name.endswith(".pt"):
            continue
        match = re.search(r"_([-+]?[0-9]*\.?[0-9]+)\.pt$", name)
        score = float(match.group(1)) if match else float("-inf")
        candidates.append((score, os.path.getmtime(os.path.join(path, name)), name))
    if not candidates:
        raise FileNotFoundError("No .pt checkpoint found in {}".format(path))
    _, _, best_name = max(candidates)
    return os.path.join(path, best_name)
