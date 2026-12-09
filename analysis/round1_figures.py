#!/usr/bin/env python3
"""对比实验（BIT vs. CDDGNet）的指标汇总与 IEEE TGRS 风格配图。

读取 utils/run_logger.py 生成的 ``*_metrics.csv`` / ``*_args.txt`` / ``*.log``，
按 ``模型 × 联邦算法 × 目标域`` 组织成网格，输出到 ``--out``：

* ``bars_<metric>_<protocol>``    分组柱状图（protocol = last 末轮 / best 最优轮）
* ``curves_<metric>``             收敛曲线，每个目标域一个子图
* ``radar_<protocol>``            雷达图，每个范式（FedAvg / Centralized）一个子图
* ``heatmap_<protocol>``          目标域 × 方法 的 F1 热力图
* ``summary_<protocol>.csv/.tex`` 六指标 CSV 与论文用 LaTeX 表（每个目标域 F1 / IoU / Kappa）
* ``RESULTS_round1.md``           现有结果汇总（运行状态 + 两种口径的指标表）

每个格子的状态：``complete``（评估轮数 == --epochs）、``partial``（有指标但没跑完，
图中半透明并加 †）、``missing``（还没跑，图表中标空 –）。雷达图和 Avg. 列只用
complete 的格子，且同一范式内取各模型共同跑完的目标域做平均。

收敛曲线的标记：细线为逐轮原始值，粗线为滑动平均；○ 末轮，★ best 轮，
× 未跑完（中断或仍在训练）。

用法（项目根目录）::

    python -I analysis/round1_figures.py --logs logs/server --out figures/round1

服务器日志只读同步到本地后重跑一遍即可刷新全部图表::

    rsync -az --include '*.log' --include '*.csv' --include '*_args.txt' --exclude '*' \\
        -e "ssh -p 17445" root@connect.westb.seetacloud.com:/root/re1_fed_cd/logs/ logs/server/
"""

import argparse
import csv
import glob
import math
import os
import re
from datetime import datetime

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib import rcParams
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

# IEEE 版心：单栏 3.5 in，双栏 7.16 in
SINGLE_COL = 3.5
DOUBLE_COL = 7.16

METRICS = ("precision", "recall", "f1", "iou", "kappa", "miou")
METRIC_LABELS = {
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1 score",
    "iou": "IoU",
    "kappa": "Kappa",
    "miou": "mIoU",
}
BAR_METRICS = ("f1", "iou", "kappa", "precision", "recall")
CURVE_METRICS = ("f1", "iou")
PROTOCOLS = ("last", "best")

TARGET_ORDER = ("WHU", "NJDS", "SYSU", "LEVIR_CD")
TARGET_LABELS = {"WHU": "WHU", "NJDS": "NJDS", "SYSU": "SYSU", "LEVIR_CD": "LEVIR-CD"}
ALGO_ORDER = ("fedavg", "fedprox", "fednova", "centralized")
ALGO_LABELS = {
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "fednova": "FedNova",
    "centralized": "Centralized",
}
# 颜色区分模型，线型 / 填充图案区分范式（黑白打印时仍可分辨）
ALGO_LINESTYLE = {"fedavg": "-", "fedprox": ":", "fednova": "-.", "centralized": "--"}
ALGO_HATCH = {"fedavg": "", "fedprox": "xxxx", "fednova": "....", "centralized": "////"}

# net_name / backbone -> 方法名（论文里的叫法）
NET_MODELS = {
    "base_transformer_pos_s4": "BIT",
    "siamese_wavelet_resnet18": "CDDGNet",
    "changerwkv": "ChangeRWKV",
}
MODEL_ORDER = ("BIT", "CDDGNet", "ChangeRWKV")
MODEL_LABELS = {"BIT": "BIT", "CDDGNet": "CDDGNet", "ChangeRWKV": "ChangeRWKV"}
MODEL_COLORS = {"BIT": "#0072B2", "CDDGNet": "#D55E00", "ChangeRWKV": "#009E73"}
MODEL_LINESTYLE = {"BIT": "-", "CDDGNet": "--", "ChangeRWKV": "-."}


def parse_args_file(path):
    """解析 ``_args.txt``，返回 (算法名, {参数: 值})。"""
    algo, args = None, {}
    try:
        fh = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return algo, args
    with fh:
        for line in fh:
            if line.startswith("Run: "):
                algo = line[5:].strip()
            m = re.match(r"^(\S+) = (.*)$", line.rstrip("\n"))
            if m:
                args[m.group(1)] = m.group(2)
    return algo, args


def read_metrics(path):
    """读取 ``_metrics.csv``，返回按轮次排列的指标列表（正在写入的残行会被跳过）。"""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in csv.DictReader(fh):
            try:
                rows.append(
                    {
                        k: float(v)
                        for k, v in raw.items()
                        if k in METRICS or k == "epoch"
                    }
                )
            except (TypeError, ValueError):
                break
    return rows


def parse_log(path):
    """从运行日志取是否正常结束，以及平均每轮耗时（分钟）。"""
    info = {"finished": False, "min_per_epoch": None}
    try:
        fh = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return info
    with fh:
        text = fh.read()
    info["finished"] = "Run finished" in text
    stamps = [
        datetime.strptime(t, "%Y-%m-%d %H:%M")
        for t in re.findall(
            r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2})\] Epoch \d+ metrics", text, re.M
        )
    ]
    if len(stamps) > 1:
        info["min_per_epoch"] = (
            (stamps[-1] - stamps[0]).total_seconds() / 60 / (len(stamps) - 1)
        )
    return info


def load_runs(log_dir, keep_algos):
    """把 logs 目录（不递归）下的 run 整理成 {(model, algo, target): cell}。

    同一格有多条 run 时保留跑完的那条，否则保留最新的一条。
    """
    cells, skipped = {}, []
    for csv_path in sorted(glob.glob(os.path.join(log_dir, "*_metrics.csv"))):
        base = csv_path[: -len("_metrics.csv")]
        name = os.path.basename(base)
        algo, args = parse_args_file(base + "_args.txt")
        if algo not in keep_algos:
            skipped.append(name)
            continue
        model = NET_MODELS.get(
            args.get("backbone") or args.get("net_name"), args.get("net_name")
        )
        target = args.get("target_ds")
        rows = read_metrics(csv_path)
        planned = int(args.get("epochs", 0))
        last_epoch = int(rows[-1]["epoch"]) if rows else 0
        if planned and len(rows) == planned and last_epoch == planned:
            status = "complete"
        elif rows:
            status = "partial"
        else:
            status = "missing"
        if not (model and target and rows):
            continue
        info = parse_log(base + ".log")
        best = max(rows, key=lambda r: r["f1"])
        tail = [r["f1"] for r in rows[-10:]]
        cell = dict(
            model=model,
            algo=algo,
            target=target,
            status=status,
            planned=planned,
            rows=rows,
            last=rows[-1],
            best=best,
            best_epoch=int(best["epoch"]),
            run=name.split("_", 2)[0],
            args=args,
            f1_mean_last10=sum(tail) / len(tail),
            f1_std_last10=math.sqrt(
                sum((v - sum(tail) / len(tail)) ** 2 for v in tail) / len(tail)
            ),
            **info,
        )
        key = (model, algo, target)
        if key not in cells or (status == "complete", cell["run"]) >= (
            cells[key]["status"] == "complete",
            cells[key]["run"],
        ):
            cells[key] = cell
    return cells, skipped


def series_list(models, algos):
    """柱状图 / 图例里的方法顺序：同一范式下的各模型相邻。"""
    return [(model, algo) for algo in algos for model in models]


def legend_label(model, algo):
    return f"{MODEL_LABELS.get(model, model)}-{ALGO_LABELS.get(algo, algo)}"


def target_label(target):
    return TARGET_LABELS.get(target, target)


def rolling_mean(values, window):
    """居中滑动平均，两端窗口不足时按实际长度平均。"""
    if window <= 1:
        return values
    half = window // 2
    return [
        sum(values[max(0, i - half) : i + half + 1])
        / len(values[max(0, i - half) : i + half + 1])
        for i in range(len(values))
    ]


def set_style():
    """IEEE TGRS 配图规范：Times New Roman 8pt、刻度朝内、四边框、Type 42 字体嵌入。"""
    rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.size": 1.5,
            "ytick.minor.size": 1.5,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "legend.frameon": False,
            "legend.handlelength": 1.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
        }
    )


def save_figure(fig, path_stem, formats, dpi):
    """PDF 等矢量格式直接保存；位图统一转成不带 alpha 的 RGB（白底）。"""
    for fmt in formats:
        path = f"{path_stem}.{fmt}"
        if fmt == "tif":
            fig.savefig(
                path, format=fmt, dpi=dpi, pil_kwargs={"compression": "tiff_lzw"}
            )
        else:
            fig.savefig(path, format=fmt, dpi=dpi)
        if fmt in ("tif", "png"):
            with Image.open(path) as im:
                im.convert("RGB").save(
                    path,
                    dpi=(dpi, dpi),
                    **({"compression": "tiff_lzw"} if fmt == "tif" else {}),
                )
    plt.close(fig)


def plot_bars(cells, models, algos, targets, metric, protocol, path_stem, formats, dpi):
    series = series_list(models, algos)
    x = np.arange(len(targets))
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 2.5), layout="constrained")

    def value(model, algo, target):
        cell = cells.get((model, algo, target))
        return cell[protocol][metric] if cell else 0.0

    def status(model, algo, target):
        cell = cells.get((model, algo, target))
        return cell["status"] if cell else "missing"

    ymax = min(
        1.0,
        math.ceil(
            max([value(m, a, t) for m, a in series for t in targets] + [1e-9])
            * 1.32
            * 20
        )
        / 20,
    )
    handles = []
    for i, (model, algo) in enumerate(series):
        xs = x + (i - (len(series) - 1) / 2) * width
        bars = ax.bar(
            xs,
            [value(model, algo, t) for t in targets],
            width * 0.92,
            color=MODEL_COLORS.get(model, "0.5"),
            hatch=ALGO_HATCH.get(algo, ""),
            edgecolor="black",
            linewidth=0.4,
            zorder=3,
        )
        for bar, xpos, target in zip(bars, xs, targets):
            ypos, state = bar.get_height(), status(model, algo, target)
            if state == "missing":
                # 没跑的格子：虚线空框 + –，和“数值为 0”区分开
                bar.set_visible(False)
                ax.add_patch(
                    Rectangle(
                        (xpos - width * 0.46, 0),
                        width * 0.92,
                        0.05 * ymax,
                        facecolor="none",
                        edgecolor="0.6",
                        linewidth=0.5,
                        linestyle=(0, (2, 2)),
                        zorder=3,
                    )
                )
                ax.text(xpos, 0.025 * ymax, "–", ha="center", va="center", color="0.4")
                continue
            if state == "partial":
                bar.set_alpha(0.6)
            top = [
                value(m, a, target)
                for m, a in series
                if status(m, a, target) == "complete"
            ]
            best = state == "complete" and ypos >= max(top) - 1e-12
            # 柱子太高、顶上放不下竖排数值时，把数值写进柱子内部
            inside = ypos + 0.18 * ymax > ymax
            ax.text(
                xpos,
                ypos + (-0.012 if inside else 0.012) * ymax,
                f"{ypos:.3f}" + ("†" if state == "partial" else ""),
                ha="center",
                va="top" if inside else "bottom",
                rotation=90,
                color="white" if inside and state == "complete" else "black",
                fontweight="bold" if best else "normal",
            )
        handles.append(
            Patch(
                facecolor=MODEL_COLORS.get(model, "0.5"),
                edgecolor="black",
                linewidth=0.4,
                hatch=ALGO_HATCH.get(algo, ""),
                label=legend_label(model, algo),
            )
        )
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(series),
        columnspacing=1.4,
        handletextpad=0.5,
        borderaxespad=0.1,
    )
    ax.set_xticks(x, [target_label(t) for t in targets])
    ax.set_xlim(-0.6, len(targets) - 0.4)
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.grid(axis="y", color="0.9", linewidth=0.4, zorder=0)
    ax.set_xlabel("Target domain (unseen during training)")
    ax.set_ylabel(f"{METRIC_LABELS[metric]} on target domain")
    save_figure(fig, path_stem, formats, dpi)


def plot_curves(cells, models, algos, targets, metric, path_stem, formats, dpi, smooth):
    series = series_list(models, algos)
    nrows = math.ceil(len(targets) / 2)
    fig, axes = plt.subplots(
        nrows,
        2,
        figsize=(DOUBLE_COL, 2.45 * nrows),
        layout="constrained",
        squeeze=False,
    )
    for idx, (ax, target) in enumerate(zip(axes.flat, targets)):
        ymax, xmax = 0.0, 0
        for model, algo in series:
            cell = cells.get((model, algo, target))
            if not cell:
                continue
            epochs = [int(r["epoch"]) for r in cell["rows"]]
            raw = [r[metric] for r in cell["rows"]]
            style = dict(
                color=MODEL_COLORS.get(model, "0.5"),
                linestyle=ALGO_LINESTYLE.get(algo, "-"),
            )
            ax.plot(epochs, raw, linewidth=0.5, alpha=0.25, **style)
            ax.plot(epochs, rolling_mean(raw, smooth), linewidth=1.2, **style)
            # 末轮 / best 轮打标；未跑完的 run 在最后一个点打 ×
            end = dict(
                marker="o" if cell["status"] == "complete" else "x",
                markersize=3.5,
                linestyle="none",
                color=style["color"],
            )
            ax.plot(epochs[-1], raw[-1], **end)
            if cell["status"] == "complete":
                ax.plot(
                    cell["best_epoch"],
                    cell["best"][metric],
                    marker="*",
                    markersize=5,
                    linestyle="none",
                    color=style["color"],
                )
            ymax, xmax = max(ymax, max(raw)), max(xmax, epochs[-1])
        ax.set_xlim(0, xmax * 1.04)
        ax.set_ylim(0, ymax * 1.08)
        ax.xaxis.set_major_locator(MultipleLocator(20))
        ax.xaxis.set_minor_locator(MultipleLocator(10))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_title(
            f"({chr(ord('a') + idx)}) {target_label(target)}",
            loc="left",
            fontweight="bold",
        )
    for ax in list(axes.flat)[len(targets) :]:
        ax.set_visible(False)
    handles = [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS.get(m, "0.5"),
            linestyle=ALGO_LINESTYLE.get(a, "-"),
            linewidth=1.2,
        )
        for m, a in series
    ]
    fig.legend(
        handles,
        [legend_label(m, a) for m, a in series],
        loc="outside upper center",
        ncol=len(series),
        columnspacing=1.4,
        handlelength=2.2,
    )
    fig.supxlabel("Epoch (communication round for federated settings)")
    fig.supylabel(f"{METRIC_LABELS[metric]} on target domain")
    save_figure(fig, path_stem, formats, dpi)


def plot_radar(cells, models, algos, targets, protocol, path_stem, formats, dpi):
    angles = np.linspace(0, 2 * np.pi, len(METRICS), endpoint=False)
    closed = np.r_[angles, angles[0]]
    fig, axes = plt.subplots(
        1,
        len(algos),
        figsize=(DOUBLE_COL, 3.0),
        layout="constrained",
        squeeze=False,
        subplot_kw=dict(polar=True),
    )
    for idx, (ax, algo) in enumerate(zip(axes.flat, algos)):
        # 只在各模型都跑完的目标域上平均，保证不同方法之间可比
        common = [
            t
            for t in targets
            if all(
                cells.get((m, algo, t), {}).get("status") == "complete" for m in models
            )
        ]
        values = {
            m: [
                np.mean([cells[(m, algo, t)][protocol][k] for t in common])
                if common
                else 0.0
                for k in METRICS
            ]
            for m in models
        }
        rmax = max([0.2, math.ceil(max(max(v) for v in values.values()) * 10) / 10])
        for model, vals in values.items():
            style = dict(
                color=MODEL_COLORS.get(model, "0.5"),
                linestyle=MODEL_LINESTYLE.get(model, "-"),
            )
            pts = np.r_[vals, vals[0]]
            ax.plot(closed, pts, linewidth=1.1, marker="o", markersize=2.5, **style)
            ax.fill(closed, pts, alpha=0.1, color=style["color"])
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles, [METRIC_LABELS[k] for k in METRICS])
        ax.set_ylim(0, rmax)
        rticks = np.arange(0.2, rmax + 1e-9, 0.2)
        ax.set_yticks(rticks, [f"{v:.1f}" for v in rticks], fontsize=7)
        # 径向刻度放到数值较小的象限，并垫白底，避免压在多边形上
        ax.set_rlabel_position(150)
        for label in ax.get_yticklabels():
            label.set_bbox(
                dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.5)
            )
        ax.grid(color="0.85", linewidth=0.4)
        ax.spines["polar"].set_color("0.6")
        ax.spines["polar"].set_linewidth(0.5)
        title = f"({chr(ord('a') + idx)}) {ALGO_LABELS.get(algo, algo)}"
        if len(common) < len(targets):
            title += f" ({len(common)} of {len(targets)} targets)"
        ax.set_title(title, fontweight="bold", pad=12)
    handles = [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS.get(m, "0.5"),
            linestyle=MODEL_LINESTYLE.get(m, "-"),
            linewidth=1.1,
        )
        for m in models
    ]
    fig.legend(
        handles,
        [MODEL_LABELS.get(m, m) for m in models],
        loc="outside upper center",
        ncol=len(models),
        columnspacing=1.6,
        handlelength=2.2,
    )
    save_figure(fig, path_stem, formats, dpi)


def plot_heatmap(
    cells, models, algos, targets, metric, protocol, path_stem, formats, dpi
):
    series = series_list(models, algos)
    mat = np.full((len(series), len(targets)), np.nan)
    states = [["missing"] * len(targets) for _ in series]
    for i, (model, algo) in enumerate(series):
        for j, target in enumerate(targets):
            cell = cells.get((model, algo, target))
            if cell:
                mat[i, j], states[i][j] = cell[protocol][metric], cell["status"]
    fig, ax = plt.subplots(
        figsize=(SINGLE_COL, 0.34 * len(series) + 1.05), layout="constrained"
    )
    cmap = matplotlib.colormaps["Blues"].copy()
    cmap.set_bad("#ebebeb")
    vmax = max([0.2, math.ceil(np.nan_to_num(mat).max() * 5) / 5])
    im = ax.imshow(
        np.ma.masked_invalid(mat), cmap=cmap, vmin=0, vmax=vmax, aspect="auto"
    )
    for i in range(len(series)):
        for j, target in enumerate(targets):
            state = states[i][j]
            if state == "missing":
                ax.text(j, i, "–", ha="center", va="center", color="0.35")
                continue
            top = [mat[k, j] for k in range(len(series)) if states[k][j] == "complete"]
            best = state == "complete" and mat[i, j] >= max(top) - 1e-12
            ax.text(
                j,
                i,
                f"{mat[i, j]:.3f}" + ("†" if state == "partial" else ""),
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if mat[i, j] > 0.6 * vmax else "black",
                fontweight="bold" if best else "normal",
            )
    ax.set_xticks(range(len(targets)), [target_label(t) for t in targets])
    ax.set_yticks(range(len(series)), [legend_label(m, a) for m, a in series])
    ax.tick_params(length=0)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label(METRIC_LABELS[metric])
    cbar.ax.tick_params(labelsize=7)
    cbar.outline.set_linewidth(0.5)
    save_figure(fig, path_stem, formats, dpi)


def complete_values(cells, series, target, protocol, key):
    """某一目标域 / 指标下，各方法里已经跑完的取值。"""
    return [
        cells[(m, a, target)][protocol][key]
        for m, a in series
        if cells.get((m, a, target), {}).get("status") == "complete"
    ]


def write_tables(cells, models, algos, targets, protocol, out_dir):
    """某一口径（last / best）的六指标 CSV 与论文用 LaTeX 表（每个目标域 F1 / IoU / Kappa）。"""
    series = series_list(models, algos)
    columns = [
        "model",
        "algorithm",
        "target",
        "status",
        "epoch",
        "epochs_planned",
        *METRICS,
        "best_f1",
        "best_f1_epoch",
        "f1_mean_last10",
        "f1_std_last10",
        "min_per_epoch",
        "run",
    ]
    with open(
        os.path.join(out_dir, f"summary_{protocol}.csv"),
        "w",
        newline="",
        encoding="utf-8",
    ) as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        for model, algo in series:
            for target in targets:
                cell = cells.get((model, algo, target))
                if not cell:
                    writer.writerow([model, algo, target, "missing"])
                    continue
                writer.writerow(
                    [
                        model,
                        algo,
                        target,
                        cell["status"],
                        int(cell[protocol]["epoch"]),
                        cell["planned"],
                        *[cell[protocol][k] for k in METRICS],
                        cell["best"]["f1"],
                        cell["best_epoch"],
                        cell["f1_mean_last10"],
                        cell["f1_std_last10"],
                        cell["min_per_epoch"],
                        cell["run"],
                    ]
                )

    keys = (("f1", "F1"), ("iou", "IoU"), ("kappa", "Kappa"))
    last_col = len(targets) * len(keys) + 1
    lines = [
        f"% {protocol}-epoch protocol; generated by analysis/round1_figures.py",
        "% -- = not run yet; $^\\dagger$ = incomplete run; bold = best complete run in the column;",
        "% Avg. is reported only when every target is complete",
        "\\begin{tabular}{l" + "c" * last_col + "}",
        "\\hline",
        " & "
        + " & ".join(
            f"\\multicolumn{{{len(keys)}}}{{c}}{{{target_label(t)}}}" for t in targets
        )
        + " & \\\\",
        f"\\cline{{2-{last_col}}}",
        "Method & "
        + " & ".join(label for _ in targets for _, label in keys)
        + " & Avg. F1 \\\\",
        "\\hline",
    ]
    for model, algo in series:
        cols, f1_done = [], []
        for target in targets:
            cell = cells.get((model, algo, target))
            for key, _ in keys:
                if not cell:
                    cols.append("--")
                    continue
                value = cell[protocol][key]
                text = f"{value:.3f}" + (
                    "$^{\\dagger}$" if cell["status"] == "partial" else ""
                )
                if (
                    cell["status"] == "complete"
                    and value
                    >= max(complete_values(cells, series, target, protocol, key))
                    - 1e-12
                ):
                    text = f"\\textbf{{{value:.3f}}}"
                cols.append(text)
            if cell and cell["status"] == "complete":
                f1_done.append(cell[protocol]["f1"])
        avg = (
            f"{sum(f1_done) / len(f1_done):.3f}"
            if len(f1_done) == len(targets)
            else "--"
        )
        lines.append(
            legend_label(model, algo) + " & " + " & ".join(cols) + f" & {avg} \\\\"
        )
    lines += ["\\hline", "\\end{tabular}"]
    with open(
        os.path.join(out_dir, f"summary_{protocol}.tex"), "w", encoding="utf-8"
    ) as fh:
        fh.write("\n".join(lines) + "\n")


def write_markdown(cells, models, algos, targets, logs_dir, out_dir):
    """把现有结果整理成一份 Markdown：运行状态，以及 last / best 两种口径的指标表。"""
    series = series_list(models, algos)
    labels = [target_label(t) for t in targets]
    lines = [
        f"# Round-1 results: {', '.join(MODEL_LABELS.get(m, m) for m in models)}",
        "",
        f"Generated by `analysis/round1_figures.py` on {datetime.now():%Y-%m-%d %H:%M} from `{logs_dir}`.",
        "",
        "Last epoch = metrics of the final round (main protocol); best = metrics at the round with the "
        "highest F1 (reference). – marks a setting that has not been run; † marks an incomplete run. "
        "Avg. is the mean over targets and is shown only when every target of the row is complete.",
        "",
        "## Run status",
        "",
        "| Method | " + " | ".join(labels) + " |",
        "|---|" + "---|" * len(targets),
    ]
    for model, algo in series:
        row = []
        for target in targets:
            cell = cells.get((model, algo, target))
            row.append(
                "–"
                if not cell
                else "done"
                if cell["status"] == "complete"
                else f"† {len(cell['rows'])}/{cell['planned']} rounds"
            )
        lines.append(f"| {legend_label(model, algo)} | " + " | ".join(row) + " |")
    for protocol, title in (("last", "last epoch"), ("best", "best-F1 epoch")):
        lines += [
            "",
            f"## F1 score ({title})",
            "",
            "| Method | " + " | ".join(labels) + " | Avg. |",
            "|---|" + "---|" * (len(targets) + 1),
        ]
        for model, algo in series:
            row, done = [], []
            for target in targets:
                cell = cells.get((model, algo, target))
                if not cell:
                    row.append("–")
                elif cell["status"] == "partial":
                    row.append(f"{cell[protocol]['f1']:.3f}†")
                else:
                    f1 = cell[protocol]["f1"]
                    top = max(complete_values(cells, series, target, protocol, "f1"))
                    row.append(f"**{f1:.3f}**" if f1 >= top - 1e-12 else f"{f1:.3f}")
                    done.append(f1)
            avg = f"{sum(done) / len(done):.3f}" if len(done) == len(targets) else "–"
            lines.append(
                f"| {legend_label(model, algo)} | " + " | ".join(row) + f" | {avg} |"
            )
        lines += [
            "",
            f"## All metrics ({title})",
            "",
            "| Method | Target | Round | Precision | Recall | F1 | IoU | Kappa | mIoU |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for model, algo in series:
            for target in targets:
                cell = cells.get((model, algo, target))
                head = f"| {legend_label(model, algo)} | {target_label(target)} | "
                if not cell:
                    lines.append(head + "– | – | – | – | – | – | – |")
                    continue
                mark = "†" if cell["status"] == "partial" else ""
                lines.append(
                    head
                    + f"{int(cell[protocol]['epoch'])}{mark} | "
                    + " | ".join(f"{cell[protocol][k]:.4f}" for k in METRICS)
                    + " |"
                )
    with open(os.path.join(out_dir, "RESULTS_round1.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def print_report(cells, models, algos, targets):
    series = series_list(models, algos)
    print(f"{'run':<44}{'status':<18}{'min/ep':>7}")
    for model, algo in series:
        for target in targets:
            cell = cells.get((model, algo, target))
            if not cell:
                continue
            name = f"{cell['run']} {algo}/{model}->{target}"
            state = (
                cell["status"]
                if cell["status"] != "partial"
                else f"partial {len(cell['rows'])}/{cell['planned']}"
            )
            speed = (
                f"{cell['min_per_epoch']:7.1f}"
                if cell["min_per_epoch"]
                else f"{'--':>7}"
            )
            print(f"{name:<44}{state:<18}{speed}")
    for protocol, title in (("last", "last epoch"), ("best", "best-F1 epoch")):
        print(f"\nF1 ({title}); * = incomplete run")
        print(f"{'method':<24}" + "".join(f"{target_label(t):>10}" for t in targets))
        for model, algo in series:
            row = []
            for target in targets:
                cell = cells.get((model, algo, target))
                row.append(
                    "--"
                    if not cell
                    else f"{cell[protocol]['f1']:.4f}"
                    + ("*" if cell["status"] != "complete" else "")
                )
            print(f"{legend_label(model, algo):<24}" + "".join(f"{v:>10}" for v in row))


def main():
    parser = argparse.ArgumentParser(
        description="Comparison figures in IEEE TGRS style"
    )
    parser.add_argument(
        "--logs",
        default=os.path.join("logs", "server"),
        help="RunLogger output dir (not recursive)",
    )
    parser.add_argument(
        "--out",
        default=os.path.join("figures", "round1"),
        help="output dir for figures and tables",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="methods to show (default: every method found in --logs)",
    )
    parser.add_argument(
        "--algos",
        nargs="+",
        help="federated algorithms to show (default: every one found)",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=list(TARGET_ORDER),
        help="target datasets, in display order",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=5,
        help="moving-average window (rounds) for the curves",
    )
    parser.add_argument(
        "--dpi", type=int, default=600, help="resolution of bitmap exports"
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["pdf", "tif", "png"],
        choices=["pdf", "eps", "tif", "png", "svg"],
        help="export formats",
    )
    opt = parser.parse_args()

    cells, skipped = load_runs(opt.logs, ALGO_ORDER)
    found_models = [m for m in MODEL_ORDER if any(k[0] == m for k in cells)]
    found_algos = [a for a in ALGO_ORDER if any(k[1] == a for k in cells)]
    models, algos, targets = (
        opt.models or found_models,
        opt.algos or found_algos,
        opt.targets,
    )
    set_style()
    os.makedirs(opt.out, exist_ok=True)

    for protocol in PROTOCOLS:
        for metric in BAR_METRICS:
            plot_bars(
                cells,
                models,
                algos,
                targets,
                metric,
                protocol,
                os.path.join(opt.out, f"bars_{metric}_{protocol}"),
                opt.formats,
                opt.dpi,
            )
        plot_radar(
            cells,
            models,
            algos,
            targets,
            protocol,
            os.path.join(opt.out, f"radar_{protocol}"),
            opt.formats,
            opt.dpi,
        )
        plot_heatmap(
            cells,
            models,
            algos,
            targets,
            "f1",
            protocol,
            os.path.join(opt.out, f"heatmap_f1_{protocol}"),
            opt.formats,
            opt.dpi,
        )
        write_tables(cells, models, algos, targets, protocol, opt.out)
    for metric in CURVE_METRICS:
        plot_curves(
            cells,
            models,
            algos,
            targets,
            metric,
            os.path.join(opt.out, f"curves_{metric}"),
            opt.formats,
            opt.dpi,
            opt.smooth,
        )
    write_markdown(cells, models, algos, targets, opt.logs, opt.out)

    if skipped:
        print(
            f"ignored {len(skipped)} run(s) outside {list(ALGO_ORDER)}: {', '.join(skipped)}"
        )
    print_report(cells, models, algos, targets)
    print(f"\nfigures and tables written to {opt.out}")


if __name__ == "__main__":
    main()
