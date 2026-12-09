"""Aim-based offline experiment logging for the change detection project.

The logger records scalars (losses, learning rate, P/R/F1/IoU/OA plus kappa,
balanced accuracy, FPR/FNR, PR/ROC AUC), change-detection-specific visuals
(fixed-sample galleries, wavelet difference features, confusion matrices,
calibration and change-ratio scatter plots), probability distributions and
system metrics into a local ``.aim`` repository that ``aim up`` renders.

Every public method degrades to a no-op when aim is missing or disabled, so
training never breaks because of logging.  The logger is also careful to use
only private RNG streams so the global numpy random state of the training
process is never touched.
"""

import io
import logging
import os
import warnings

import numpy as np

# matplotlib->plotly conversion warnings on every Figure track are just noise
logging.getLogger("aim").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", module="plotly.matplotlylib")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - matplotlib is a project dependency
    plt = None

try:
    from aim import Distribution, Figure, Image, Run, Text

    AIM_AVAILABLE = True
except ImportError:
    AIM_AVAILABLE = False


def _as_numpy(value):
    if hasattr(value, "detach"):  # torch tensor (any device)
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _to_float(value):
    """Convert scalars / tensors / per-head tuples into one python float."""
    if isinstance(value, (int, float)):
        return float(value)
    array = _as_numpy(value).astype(np.float64)
    return float(array.reshape(-1).mean())


def denormalize(tensor, mean, std):
    """Undo the ``(x/255 - mean)/std`` normalization applied by transforms."""
    if mean is None or std is None:
        return np.clip(_as_numpy(tensor).astype(np.float32), 0.0, 1.0)
    mean = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1)
    img = _as_numpy(tensor).astype(np.float32) * std + mean
    return np.clip(img, 0.0, 1.0)


def error_overlay(pred, gt):
    """Color-coded per-pixel error map: TP white, FP red, FN green, TN black.

    Same convention as the save_visuals path in eval.py, but vectorized.
    """
    pred = _as_numpy(pred).astype(bool)
    gt = _as_numpy(gt).astype(bool)
    h, w = pred.shape[-2], pred.shape[-1]
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    overlay[pred & gt] = (255, 255, 255)
    overlay[pred & ~gt] = (255, 0, 0)
    overlay[~pred & gt] = (0, 255, 0)
    return overlay


def foreground_probability(x, tta=False):
    """Extract P(change) maps (B, H, W) from 2-channel logits or probabilities.

    Returns None when the tensor shape is not usable as a probability source.
    """
    if x is None:
        return None
    if isinstance(x, (tuple, list)):
        x = x[0]
    if x.dim() != 4 or x.size(1) != 2:
        return None
    probs = x if tta else torch_softmax(x)
    return probs[:, 1]


def torch_softmax(logits):
    """Numerically stable softmax that also works on half precision inputs."""
    import torch

    return torch.softmax(logits.float(), dim=1)


def _diff_to_map(diff):
    """Collapse a difference feature tensor of any shape to a 2-D heatmap.

    The neck returns diff1..4 as (B, C, H, W), (B, H, W) or (B, 1, H, W);
    take the first sample and average over leading channels.
    """
    if diff is None:
        return None
    arr = _as_numpy(diff[0]).astype(np.float32)
    while arr.ndim > 2:
        arr = arr.mean(axis=0)
    return arr


def _figure_to_image(fig):
    """Render a matplotlib figure to an aim.Image (pixel-perfect fallback)."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)

    from PIL import Image as PILImage

    return Image(np.array(PILImage.open(buffer).convert("RGB")))


class CurveAccumulator:
    """O(1)-memory accumulation of curve/calibration statistics for one eval pass.

    - 101-threshold sweep of tp/fp/fn/tp counts -> PR and ROC curves
    - 10-bin probability calibration counts -> reliability diagram
    - per-image (gt change ratio, predicted change ratio) pairs -> scatter
    - reservoir sample of foreground probabilities -> aim.Distribution
    """

    N_THRESHOLDS = 101
    N_BINS = 10

    def __init__(
        self,
        max_pixels_per_batch=100_000,
        max_reservoir=100_000,
        max_scatter=4096,
        pixels_per_batch_reservoir=4096,
    ):
        self.thresholds = np.linspace(0.0, 1.0, self.N_THRESHOLDS)
        self.counts = np.zeros((self.N_THRESHOLDS, 4), dtype=np.int64)
        self.bin_count = np.zeros(self.N_BINS, dtype=np.int64)
        self.bin_conf = np.zeros(self.N_BINS, dtype=np.float64)
        self.bin_acc = np.zeros(self.N_BINS, dtype=np.float64)
        self.ratio_gt = []
        self.ratio_pred = []
        self.reservoir = []
        self._n_seen = 0
        self._rng = np.random.default_rng(42)
        self.max_pixels_per_batch = max_pixels_per_batch
        self.max_reservoir = max_reservoir
        self.max_scatter = max_scatter
        self.pixels_per_batch_reservoir = pixels_per_batch_reservoir

    @property
    def has_data(self):
        return self.counts.sum() > 0

    def update(self, prob, label):
        """prob: (B, H, W) float probabilities, label: (B, 1, H, W)-like 0/1."""
        prob = _as_numpy(prob).astype(np.float32)
        label = _as_numpy(label).astype(bool)
        flat_prob = prob.reshape(-1)
        flat_label = label.reshape(-1)

        # unbiased pixel subsampling keeps the sweep cheap on large batches
        if flat_prob.size > self.max_pixels_per_batch:
            idx = self._rng.choice(
                flat_prob.size, self.max_pixels_per_batch, replace=False
            )
            idx.sort()
            p, l = flat_prob[idx], flat_label[idx]
        else:
            p, l = flat_prob, flat_label

        preds = p[None, :] >= self.thresholds[:, None]  # (T, N)
        lbl = l[None, :]
        self.counts[:, 0] += (preds & lbl).sum(axis=1)
        self.counts[:, 1] += (preds & ~lbl).sum(axis=1)
        self.counts[:, 2] += (~preds & lbl).sum(axis=1)
        self.counts[:, 3] += (~preds & ~lbl).sum(axis=1)

        bins = np.clip((p * self.N_BINS).astype(np.int64), 0, self.N_BINS - 1)
        np.add.at(self.bin_count, bins, 1)
        np.add.at(self.bin_conf, bins, p.astype(np.float64))
        np.add.at(self.bin_acc, bins, l.astype(np.float64))

        if len(self.ratio_gt) < self.max_scatter:
            keep = min(self.max_scatter - len(self.ratio_gt), prob.shape[0])
            label_map = label[:keep].reshape(prob[:keep].shape).astype(bool)
            self.ratio_gt.extend(label_map.mean(axis=(1, 2)).tolist())
            self.ratio_pred.extend((prob[:keep] >= 0.5).mean(axis=(1, 2)).tolist())

        take = min(self.pixels_per_batch_reservoir, p.size)
        for value in self._rng.choice(p, take, replace=False):
            if len(self.reservoir) < self.max_reservoir:
                self.reservoir.append(value)
            else:
                j = int(self._rng.integers(0, self._n_seen))
                if j < self.max_reservoir:
                    self.reservoir[j] = float(value)
            self._n_seen += 1

    def pr_curve(self):
        tp, fp, fn = (self.counts[:, k].astype(np.float64) for k in range(3))
        precision = tp / np.maximum(tp + fp, 1e-12)
        recall = tp / np.maximum(tp + fn, 1e-12)
        return precision, recall

    def roc_curve(self):
        fp, tn = (
            self.counts[:, 1].astype(np.float64),
            self.counts[:, 3].astype(np.float64),
        )
        _, recall = self.pr_curve()
        return fp / np.maximum(fp + tn, 1e-12), recall


def _sanitize_params(params):
    """Aim cannot serialize numpy values; convert them to native python types."""
    clean = {}
    for key, value in params.items():
        if isinstance(value, np.ndarray):
            clean[key] = value.tolist()
        elif isinstance(value, np.generic):
            clean[key] = value.item()
        else:
            clean[key] = value
    return clean


class AimLogger:
    """Aim experiment logger with change-detection specific visuals.

    Typical flow inside eval_for_metric / train:
        stash_val_batch(...)   every batch: the first pass picks the fixed
                               samples, later passes refresh their preds
        track_scalar(...)      per-batch validation loss etc.
        log_val_summary(...)   once after the loop: metrics + curves + figures
        flush_panels(...)      gallery now or later (e.g. when a new best F1)
    """

    def __init__(
        self, opt=None, run_dir=None, enabled=True, experiment=None, repo=None
    ):
        self.enabled = bool(enabled) and AIM_AVAILABLE and plt is not None
        if self.enabled and getattr(opt, "disable_aim", False):
            self.enabled = False
        self.run = None
        self.opt = opt
        self.run_dir = run_dir
        self.global_step = 0
        self._stash = None
        self._stash_batches = 0
        self._stash_done = False
        self._stash_index = {}
        self._diff_name = None
        self._stash_max_batches = 8
        self._warned = set()

        if not self.enabled:
            if enabled and not AIM_AVAILABLE:
                print("[AimLogger] aim is not installed; logging disabled.")
            return

        self.image_mean = getattr(opt, "image_mean", None)
        self.image_std = getattr(opt, "image_std", None)
        self.dual_label = bool(getattr(opt, "dual_label", False))
        self.vis_interval = int(getattr(opt, "aim_vis_interval", 5))
        self.vis_samples = int(getattr(opt, "aim_vis_samples", 4))
        self.curves_enabled = bool(getattr(opt, "aim_curves", True))

        exp = experiment or (getattr(opt, "run_name", "") or "").strip() or "train"
        try:
            self.run = Run(
                experiment=exp,
                repo=repo or ".",
                system_tracking_interval=30,
                log_system_params=True,
            )
        except Exception as exc:
            print("[AimLogger] failed to init aim Run: {}".format(exc))
            self.enabled = False
            return

        params = dict(vars(opt)) if opt is not None else {}
        params["aim_run_dir"] = str(run_dir) if run_dir else ""
        try:
            self.run["hparams"] = _sanitize_params(params)
            self.run["run_dir"] = params["aim_run_dir"]
        except Exception as exc:
            self._warn(exc)
        self.log_text(str(opt), "text/config")
        print("[AimLogger] run {} -> experiment '{}'".format(self.run.hash, exp))

    # ------------------------------------------------------------------ #
    # generic primitives                                                  #
    # ------------------------------------------------------------------ #

    def _warn(self, exc):
        message = str(exc)
        if message not in self._warned:
            self._warned.add(message)
            print("[AimLogger] warning: {}".format(message))

    def track_scalar(self, name, value, step, epoch=None, context=None):
        if not self.enabled:
            return
        try:
            self.run.track(
                _to_float(value),
                name=name,
                step=int(step),
                epoch=epoch,
                context=context or {},
            )
        except Exception as exc:
            self._warn(exc)

    def track_train_step(self, losses, epoch, grad_norm=None):
        if not self.enabled:
            return
        step = self.global_step
        self.global_step += 1
        context = {"subset": "train"}
        for key, value in losses.items():
            self.track_scalar(
                "loss/{}".format(key), value, step=step, epoch=epoch, context=context
            )
        if grad_norm is not None:
            self.track_scalar(
                "grad/norm", grad_norm, step=step, epoch=epoch, context=context
            )

    def track_epoch_scalars(self, metrics, epoch, context=None):
        for key, value in metrics.items():
            self.track_scalar(
                key, value, step=epoch, epoch=epoch, context=context or {}
            )

    def log_text(self, text, name, step=0, epoch=None):
        if not self.enabled:
            return
        try:
            self.run.track(Text(str(text)), name=name, step=int(step), epoch=epoch)
        except Exception as exc:
            self._warn(exc)

    def log_file_image(self, path, name, epoch):
        if not self.enabled or not os.path.isfile(path):
            return
        try:
            from PIL import Image as PILImage

            with PILImage.open(path) as img:
                array = np.array(img.convert("RGB"))
            self.run.track(Image(array), name=name, step=int(epoch), epoch=epoch)
        except Exception as exc:
            self._warn(exc)

    def log_best_checkpoint(self, path, metric, epoch):
        if not self.enabled:
            return
        self.track_scalar("metrics/best", metric, step=epoch, epoch=epoch)
        try:
            self.run.track(
                Text("{}\nF1: {:.5f}".format(path, _to_float(metric))),
                name="text/best_checkpoint",
                step=int(epoch),
                epoch=epoch,
            )
            self.run["best_checkpoint"] = str(path)
        except Exception as exc:
            self._warn(exc)

    def new_curve_accumulator(self):
        if not self.enabled or not self.curves_enabled:
            return None
        return CurveAccumulator()

    # ------------------------------------------------------------------ #
    # validation visuals                                                  #
    # ------------------------------------------------------------------ #

    @property
    def stash_done(self):
        return self._stash_done

    def stash_val_batch(self, img1, img2, labels, preds, probs, names, diffs=None):
        """Cache validation batches for panel figures.

        The first validation pass selects the gallery: the first batch is
        kept whole and further batches contribute only their
        change-containing samples until the quota is filled (bounded by
        ``_stash_max_batches``), so panels show informative samples even
        when positives are rare at the start of the val split.

        Every later validation pass only refreshes ``pred``/``prob`` (and
        the diff feature maps) of those fixed samples, so panels always
        show the current model while inputs and ground truth stay fixed.
        """
        if not self.enabled:
            return
        try:
            if self._stash_done and self._stash is not None:
                self._refresh_val_batch(preds, probs, names, diffs)
                return

            batch = labels[0].shape[0]
            if batch <= 0:
                return

            def trim(t, dtype):
                return None if t is None else _as_numpy(t).astype(dtype)

            if self._stash is None:
                self._stash = {
                    "img1": _as_numpy(img1).astype(np.float32),
                    "img2": _as_numpy(img2).astype(np.float32),
                    "gt": [trim(label, np.uint8) for label in labels],
                    "pred": [trim(pred, np.uint8) for pred in preds],
                    "prob": [trim(prob, np.float32) for prob in probs],
                    "names": [str(name) for name in (names or [""] * batch)],
                    "diffs": [_diff_to_map(diff) for diff in diffs] if diffs else None,
                }
            else:
                have = int(
                    np.count_nonzero(
                        [g.astype(bool).any() for g in self._stash["gt"][0]]
                    )
                )
                need = self.vis_samples - have
                if need > 0:
                    sel = [
                        i
                        for i in range(batch)
                        if bool(labels[0][i].detach().cpu().numpy().astype(bool).any())
                    ][:need]
                    if sel:
                        idx = np.asarray(sel)

                        def take(t, dtype):
                            return (
                                None if t is None else _as_numpy(t[idx]).astype(dtype)
                            )

                        self._stash["img1"] = np.concatenate(
                            [
                                self._stash["img1"],
                                _as_numpy(img1[idx]).astype(np.float32),
                            ]
                        )
                        self._stash["img2"] = np.concatenate(
                            [
                                self._stash["img2"],
                                _as_numpy(img2[idx]).astype(np.float32),
                            ]
                        )
                        for h in range(len(self._stash["gt"])):
                            self._stash["gt"][h] = np.concatenate(
                                [self._stash["gt"][h], take(labels[h], np.uint8)]
                            )
                            self._stash["pred"][h] = np.concatenate(
                                [self._stash["pred"][h], take(preds[h], np.uint8)]
                            )
                            if (
                                self._stash["prob"][h] is not None
                                and probs[h] is not None
                            ):
                                self._stash["prob"][h] = np.concatenate(
                                    [self._stash["prob"][h], take(probs[h], np.float32)]
                                )
                        self._stash["names"].extend(
                            str(names[i]) for i in sel if names is not None
                        )
            self._stash_batches += 1
            have = int(
                np.count_nonzero([g.astype(bool).any() for g in self._stash["gt"][0]])
            )
            if (
                have >= self.vis_samples
                or self._stash_batches >= self._stash_max_batches
            ):
                self._finalize_stash_selection()
        except Exception as exc:
            self._warn(exc)
            self._finalize_stash_selection()

    def _finalize_stash_selection(self):
        """Freeze the gallery sample set and index it by sample name."""
        self._stash_done = True
        self._diff_idx = 0
        self._diff_name = None
        if self._stash is None:
            return
        self._stash_index = {
            str(name): i for i, name in enumerate(self._stash["names"])
        }
        if self._stash["names"]:
            # the diff panel is more informative on a change-containing sample
            head0 = self._stash["gt"][0] if self._stash["gt"] else None
            if head0 is not None:
                self._diff_idx = next(
                    (i for i, g in enumerate(head0) if g.astype(bool).any()), 0
                )
            self._diff_name = self._stash["names"][self._diff_idx]

    def _refresh_val_batch(self, preds, probs, names, diffs=None):
        """Overwrite stashed predictions for the fixed samples in this batch."""
        if not self._stash_index:
            return
        hits = [
            (i, self._stash_index[str(name)])
            for i, name in enumerate(names or [])
            if str(name) in self._stash_index
        ]
        if not hits:
            return
        src = [i for i, _ in hits]
        rows = [row for _, row in hits]

        def overwrite(target, source, dtype):
            if source is not None and target is not None:
                target[rows] = _as_numpy(source[src]).astype(dtype)

        for h in range(len(self._stash["pred"])):
            overwrite(self._stash["pred"][h], preds[h], np.uint8)
            if probs is not None:
                overwrite(self._stash["prob"][h], probs[h], np.float32)

        if diffs is not None and self._diff_name is not None:
            i = next(
                (
                    k
                    for k, name in enumerate(names or [])
                    if str(name) == self._diff_name
                ),
                None,
            )
            if i is not None:
                self._stash["diffs"] = [
                    None if d is None else _diff_to_map(d[i : i + 1]) for d in diffs
                ]

    def flush_panels(self, epoch, dataset, force=False):
        """Track the fixed-sample gallery if due (interval / forced e.g. new best).

        The stash persists across epochs and is refreshed by stash_val_batch,
        so every flush renders the same samples with current predictions.
        """
        if not self.enabled or self._stash is None:
            return
        if epoch is not None and not force:
            if self.vis_interval <= 0 or int(epoch) % self.vis_interval != 0:
                return
        try:
            step = int(epoch) if epoch is not None else 0
            heads = (0, 1) if self.dual_label else (0,)
            for head in heads:
                fig = self._figure_panels(self._stash, head, epoch, dataset)
                self._track_raster(
                    fig,
                    "viz/sample_panels",
                    step,
                    epoch,
                    {"subset": dataset, "head": "label{}".format(head + 1)},
                )
            if self._stash["diffs"] and any(
                d is not None for d in self._stash["diffs"]
            ):
                gt = None
                if self._stash["gt"] and self._stash["gt"][0] is not None:
                    gt = self._stash["gt"][0][getattr(self, "_diff_idx", 0)]
                fig = self._figure_diffs(
                    self._stash["diffs"], gt=gt, name=self._diff_name
                )
                self._track_raster(
                    fig, "viz/diff_features", step, epoch, {"subset": dataset}
                )
        except Exception as exc:
            self._warn(exc)

    def log_val_summary(self, tn_fp_fn_tp, curve_acc, epoch, dataset):
        """Metrics, curves and figures for one finished validation pass."""
        if not self.enabled:
            return
        try:
            self._log_val_summary_impl(tn_fp_fn_tp, curve_acc, epoch, dataset)
        except Exception as exc:
            self._warn(exc)

    def _log_val_summary_impl(self, tn_fp_fn_tp, curve_acc, epoch, dataset):
        step = int(epoch) if epoch is not None else 0
        per_head = []
        heads = (
            (0, 1) if self.dual_label else (0,)
        )  # head 2 duplicates head 1 otherwise
        for head in heads:
            tn, fp, fn, tp = (float(x) for x in tn_fp_fn_tp[head])
            values = _derived_metrics(tn, fp, fn, tp)
            per_head.append(values)
            context = {"subset": dataset, "head": "label{}".format(head + 1)}
            for name, value in values.items():
                self.track_scalar(
                    "metrics/{}".format(name),
                    value,
                    step=step,
                    epoch=epoch,
                    context=context,
                )
            self._log_confusion_matrix(tn, fp, fn, tp, step, epoch, context)

        mean_context = {"subset": dataset, "head": "mean"}
        for name in per_head[0]:
            value = float(np.mean([values[name] for values in per_head]))
            self.track_scalar(
                "metrics/{}".format(name),
                value,
                step=step,
                epoch=epoch,
                context=mean_context,
            )

        if curve_acc is None or not curve_acc.has_data:
            return
        self._log_curve_figures(curve_acc, step, epoch, mean_context)

    # ------------------------------------------------------------------ #
    # figure builders                                                     #
    # ------------------------------------------------------------------ #

    def _track_raster(self, fig, name, step, epoch, context):
        """Track a complex matplotlib figure as a pixel-perfect aim.Image."""
        if fig is None:
            return
        try:
            self.run.track(
                _figure_to_image(fig),
                name=name,
                step=int(step),
                epoch=epoch,
                context=context,
            )
        except Exception as exc:
            self._warn(exc)

    def _track_plotly(self, fig, name, step, epoch, context):
        """Track a simple line/scatter figure as an interactive aim.Figure."""
        if fig is None:
            return
        try:
            self.run.track(
                Figure(fig), name=name, step=int(step), epoch=epoch, context=context
            )
        except Exception as exc:
            self._warn(exc)
            try:
                self.run.track(
                    _figure_to_image(fig),
                    name=name,
                    step=int(step),
                    epoch=epoch,
                    context=context,
                )
            except Exception as exc2:
                self._warn(exc2)

    @staticmethod
    def _select_panel_rows(stash, head, want):
        """Prefer samples whose GT contains change; fill up with no-change ones."""
        total = stash["img1"].shape[0]
        has_change = [
            i for i in range(total) if bool(stash["gt"][head][i].astype(bool).any())
        ]
        rest = [i for i in range(total) if i not in set(has_change)]
        return (has_change + rest)[:want]

    def _figure_panels(self, stash, head, epoch, dataset):
        """Rows = fixed samples, columns = A | B | GT | Pred | prob | error."""
        rows = self._select_panel_rows(stash, head, self.vis_samples)
        n = len(rows)
        columns = ["A (t1)", "B (t2)", "GT", "Pred", "P(change)", "Error"]
        fig, axes = plt.subplots(n, 6, figsize=(15, 2.55 * n + 0.6), squeeze=False)
        for row, idx in enumerate(rows):
            img_a = denormalize(stash["img1"][idx], self.image_mean, self.image_std)
            img_b = denormalize(stash["img2"][idx], self.image_mean, self.image_std)
            gt = stash["gt"][head][idx].squeeze()
            pred = stash["pred"][head][idx].squeeze()
            prob = (
                stash["prob"][head][idx].squeeze()
                if stash["prob"][head] is not None
                else None
            )
            overlay = error_overlay(pred, gt)

            tp = int(np.count_nonzero(pred.astype(bool) & gt.astype(bool)))
            fp = int(np.count_nonzero(pred.astype(bool) & ~gt.astype(bool)))
            fn = int(np.count_nonzero(~pred.astype(bool) & gt.astype(bool)))
            if tp + fp + fn == 0:
                stats = "no change | correct"
            else:
                p = tp / max(tp + fp, 1)
                r = tp / max(tp + fn, 1)
                f1 = 2 * p * r / max(p + r, 1e-12)
                stats = "P {:.3f} R {:.3f} F1 {:.3f} | FP {} FN {}".format(
                    p, r, f1, fp, fn
                )

            for col in range(6):
                ax = axes[row][col]
                if col == 0:
                    ax.imshow(img_a.transpose(1, 2, 0), vmin=0, vmax=1)
                elif col == 1:
                    ax.imshow(img_b.transpose(1, 2, 0), vmin=0, vmax=1)
                elif col == 2:
                    ax.imshow(gt, cmap="gray", vmin=0, vmax=1)
                elif col == 3:
                    ax.imshow(pred, cmap="gray", vmin=0, vmax=1)
                elif col == 4:
                    if prob is not None:
                        ax.imshow(prob, cmap="jet", vmin=0, vmax=1)
                    else:
                        ax.imshow(pred, cmap="gray", vmin=0, vmax=1)
                else:
                    ax.imshow(overlay)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(columns[col], fontsize=9)
            axes[row][5].set_xlabel(
                "{}\n{}".format(stash["names"][idx], stats),
                fontsize=6.5,
            )
        head_label = "label{}".format(head + 1)
        fig.suptitle(
            "{} | epoch {} | {} | error: TP white, FP red, FN green".format(
                dataset, epoch, head_label
            ),
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        return fig

    def _figure_diffs(self, diffs, gt=None, name=None):
        """Ground truth plus channel-mean wavelet difference feature heatmaps."""
        maps = [(i, d) for i, d in enumerate(diffs) if d is not None]
        n_cols = len(maps) + (1 if gt is not None else 0)
        fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 3.8), squeeze=False)
        col = 0
        if gt is not None:
            ax = axes[0][col]
            ax.imshow(np.squeeze(gt), cmap="gray", vmin=0, vmax=1)
            ax.set_title("GT", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            col += 1
        for i, diff in maps:
            ax = axes[0][col]
            im = ax.imshow(diff, cmap="jet")
            ax.set_title("|A-B| diff{} (1/{})".format(i + 1, 2 ** (i + 2)), fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            col += 1
        fig.suptitle(
            "Wavelet difference features (sample 0{})".format(
                ": {}".format(name) if name else ""
            ),
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        return fig

    def _log_confusion_matrix(self, tn, fp, fn, tp, step, epoch, context):
        matrix = np.array([[tn, fp], [fn, tp]], dtype=np.float64)
        norm = matrix / max(matrix.sum(), 1.0)
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                "{:.3f}\n({:.0f})".format(norm[i, j], value),
                ha="center",
                va="center",
                fontsize=9,
            )
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["gt 0", "gt 1"])
        ax.set_xlabel("Prediction")
        ax.set_ylabel("Ground truth")
        ax.set_title("Confusion matrix (normalized)", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        self._track_raster(fig, "viz/confusion_matrix", step, epoch, context)

    def _log_curve_figures(self, acc, step, epoch, context):
        precision, recall = acc.pr_curve()
        fpr, tpr = acc.roc_curve()
        f1s = np.where(
            precision + recall > 0,
            2 * precision * recall / (precision + recall + 1e-12),
            0.0,
        )
        best_idx = int(np.argmax(f1s))
        auc_pr = float(np.trapz(precision[::-1], recall[::-1]))
        auc_roc = float(np.trapz(tpr[::-1], fpr[::-1]))
        self.track_scalar(
            "metrics/auc_pr", auc_pr, step=step, epoch=epoch, context=context
        )
        self.track_scalar(
            "metrics/auc_roc", auc_roc, step=step, epoch=epoch, context=context
        )
        self.track_scalar(
            "metrics/best_threshold",
            float(acc.thresholds[best_idx]),
            step=step,
            epoch=epoch,
            context=context,
        )

        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        ax.plot(
            recall, precision, linewidth=1.8, label="PR (AUC {:.4f})".format(auc_pr)
        )
        ax.plot(
            recall[best_idx],
            precision[best_idx],
            "r*",
            label="F1-opt t={:.2f} F1={:.4f}".format(
                acc.thresholds[best_idx], f1s[best_idx]
            ),
        )
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax.set_title("Precision-Recall", fontsize=9)
        fig.tight_layout()
        self._track_plotly(fig, "viz/pr_curve", step, epoch, context)

        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        ax.plot(fpr, tpr, linewidth=1.8, label="ROC (AUC {:.4f})".format(auc_roc))
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax.set_title("ROC", fontsize=9)
        fig.tight_layout()
        self._track_plotly(fig, "viz/roc_curve", step, epoch, context)

        # reliability diagram
        counts = acc.bin_count
        valid = counts > 0
        centers = (np.arange(CurveAccumulator.N_BINS) + 0.5) / CurveAccumulator.N_BINS
        conf = np.divide(
            acc.bin_conf, counts, out=np.zeros_like(acc.bin_conf), where=valid
        )
        accu = np.divide(
            acc.bin_acc, counts, out=np.zeros_like(acc.bin_acc), where=valid
        )
        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        width = 0.9 / CurveAccumulator.N_BINS
        ax.bar(centers[valid], accu[valid], width=width, alpha=0.6, label="accuracy")
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="perfect")
        ax.set_xlabel("Predicted confidence (P(change))")
        ax.set_ylabel("Empirical accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax.set_title("Reliability / calibration", fontsize=9)
        fig.tight_layout()
        self._track_raster(fig, "viz/calibration", step, epoch, context)

        # change-ratio scatter: systematic over/under-detection at a glance
        if len(acc.ratio_gt) >= 2:
            x = np.asarray(acc.ratio_gt)
            y = np.asarray(acc.ratio_pred)
            fig, ax = plt.subplots(figsize=(4.6, 3.8))
            ax.scatter(x, y, s=6, alpha=0.5, edgecolors="none")
            ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
            ax.set_xlabel("GT change ratio")
            ax.set_ylabel("Predicted change ratio")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
            corr = float(np.corrcoef(x, y)[0, 1])
            ax.set_title("Change-ratio scatter (r={:.3f})".format(corr), fontsize=9)
            fig.tight_layout()
            self._track_plotly(fig, "viz/change_ratio_scatter", step, epoch, context)
            self.track_scalar(
                "metrics/change_ratio_corr",
                corr,
                step=step,
                epoch=epoch,
                context=context,
            )

        # foreground probability distribution (calibration over time)
        if acc.reservoir:
            try:
                self.run.track(
                    Distribution(np.asarray(acc.reservoir, dtype=np.float32)),
                    name="dist/prob_foreground",
                    step=int(step),
                    epoch=epoch,
                    context=context,
                )
            except Exception as exc:
                self._warn(exc)

    def close(self):
        if not self.enabled:
            return
        try:
            self.run.close()
        except Exception as exc:
            self._warn(exc)
        self.enabled = False


def _derived_metrics(tn, fp, fn, tp):
    """P/R/F1/IoU/OA plus kappa, balanced accuracy, FPR, FNR from raw counts."""
    total = max(tn + fp + fn + tp, 1.0)
    p = tp / max(tp + fp, 1.0)
    r = tp / max(tp + fn, 1.0)
    f1 = 2 * p * r / max(p + r, 1e-12)
    iou = tp / max(tp + fp + fn, 1.0)
    oa = (tp + tn) / total
    specificity = tn / max(tn + fp, 1.0)
    po = oa
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (total * total)
    kappa = (po - pe) / max(1.0 - pe, 1e-12)
    return {
        "P": p,
        "R": r,
        "F1": f1,
        "IoU": iou,
        "OA": oa,
        "kappa": kappa,
        "balanced_acc": (r + specificity) / 2.0,
        "FPR": 1.0 - specificity,
        "FNR": fn / max(fn + tp, 1.0),
    }
