import os
import re
import torch
import numpy as np
from sklearn.metrics import f1_score, jaccard_score, cohen_kappa_score, precision_score, recall_score, accuracy_score

def metrics_from_mask(gt, pred, pos_label=1):
    y_true, y_pred = gt.ravel(), pred.ravel()   # H×W 展平
    return (
        precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        jaccard_score(y_true, y_pred, average='macro', pos_label=pos_label, zero_division=0), # mIoU
        jaccard_score(y_true, y_pred, pos_label=pos_label, zero_division=0), # IoU
        cohen_kappa_score(y_true, y_pred)
    )

def evaluate_model(model, opt, target_loader):
    with torch.no_grad():
        predicted_list = []
        label_list = []
        for im1, im2, label, _, name in target_loader:
            im1, im2, label = im1.to(opt.device), im2.to(opt.device), label.to(opt.device)
            label = label.to(torch.long)
            output = model(im1, im2)
            _, predicted = torch.max(output.data, 1)
            predicted_list.append(predicted.cpu().numpy())
            label_list.append(label.cpu().numpy())
        print(f"Predicted: {np.concatenate(predicted_list).shape}, Label: {np.concatenate(label_list).shape}")
        print(np.concatenate(label_list).max())
        # calculate mF1 score, IoU score, and Kappa score
        precision, recall, f1, miou, iou, kappa = metrics_from_mask(np.concatenate(label_list), np.concatenate(predicted_list))
        print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, mIoU: {miou:.4f}, IoU: {iou:.4f}, Kappa: {kappa:.4f}")  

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
                "backbone": opt.backbone,
                "frequency_strategy": opt.frequency_strategy,
                "vrwkv_size": getattr(opt, "vrwkv_size", "small"),
                "vrwkv_drop_path": getattr(opt, "vrwkv_drop_path", 0.05),
                "base_channels": opt.base_channels,
                "wavelet_bottleneck_ratio": opt.wavelet_bottleneck_ratio,
                "neck": opt.neck,
                "head": opt.head,
                "dual_label": opt.dual_label,
            },
            "image_mean": np.asarray(opt.image_mean).tolist(),
            "image_std": np.asarray(opt.image_std).tolist(),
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
