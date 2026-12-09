"""轻量运行日志：分钟级时间戳前缀、argparse 关键信息命名、完整参数 txt、六指标 CSV。

日志、CSV、args txt 都写到项目根的 ``logs/`` 目录（已被 .gitignore 忽略），
文件名以 ``YYYYMMDD_HHMM`` 开头，后接算法名与 argparse 关键信息 slug，
同一分钟内重复启动会自动加序号。
"""

import csv
import os
from datetime import datetime

METRIC_COLUMNS = ("precision", "recall", "f1", "miou", "iou", "kappa")

# 文件名 slug 中使用的 argparse 关键字段（按序取第一个存在的）
_SLUG_KEYS = ("backbone", "net_name")
_SLUG_MAX_LEN = 100

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LOG_DIR = os.path.join(_ROOT, "logs")


class RunLogger:
    """把运行过程、命令行参数和评估指标同时写入日志、args txt 与 CSV。"""

    def __init__(self, name="run", log_dir=DEFAULT_LOG_DIR, timestamp=None, opt=None):
        os.makedirs(log_dir, exist_ok=True)
        label = f"{name}_{self._arg_slug(opt)}" if opt is not None else name
        base = (timestamp or datetime.now()).strftime("%Y%m%d_%H%M")
        stamp, suffix = base, 1
        while self._paths_exist(log_dir, stamp, label):
            stamp = f"{base}_{suffix:02d}"
            suffix += 1

        self.stamp = stamp
        self.name = name
        self.log_path = os.path.join(log_dir, f"{stamp}_{label}.log")
        self.args_path = os.path.join(log_dir, f"{stamp}_{label}_args.txt")
        self.csv_path = os.path.join(log_dir, f"{stamp}_{label}_metrics.csv")
        self._fh = open(self.log_path, "a", encoding="utf-8", buffering=1)
        with open(self.csv_path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(["timestamp", "epoch", *METRIC_COLUMNS])
        self.info(f"Run started: {label}")

    @staticmethod
    def _arg_slug(opt):
        """从 argparse Namespace/dict 提取关键信息构造文件名 slug。"""
        items = opt.items() if isinstance(opt, dict) else vars(opt).items()
        lookup = dict(items)
        parts = []
        for key in _SLUG_KEYS:
            value = lookup.get(key)
            if value:
                parts.append(str(value))
                break
        source = lookup.get("source_ds")
        target = lookup.get("target_ds")
        if source:
            joined = (
                "-".join(str(s) for s in source)
                if isinstance(source, (list, tuple))
                else str(source)
            )
            parts.append(f"{joined}2{target}" if target else joined)
        slug = "_".join(parts).replace("/", "-")
        return slug[:_SLUG_MAX_LEN]

    @staticmethod
    def _paths_exist(log_dir, stamp, label):
        return os.path.exists(
            os.path.join(log_dir, f"{stamp}_{label}.log")
        ) or os.path.exists(os.path.join(log_dir, f"{stamp}_{label}_metrics.csv"))

    @staticmethod
    def _prefix():
        return datetime.now().strftime("[%Y-%m-%d %H:%M]")

    def info(self, message):
        """写一行带 [YYYY-MM-DD HH:MM] 前缀的日志，并同步打印到终端。"""
        line = f"{self._prefix()} {message}"
        print(line)
        self._fh.write(line + "\n")
        return line

    def log_args(self, opt):
        """记录全部 argparse 参数：写独立 args txt，并同步到运行日志。"""
        items = opt.items() if isinstance(opt, dict) else vars(opt).items()
        with open(self.args_path, "w", encoding="utf-8") as fh:
            fh.write(f"Run: {self.name}\nStarted: {self.stamp}\n\n")
            for key, value in sorted(items):
                fh.write(f"{key} = {value}\n")
        self.info("Arguments:")
        for key, value in sorted(items):
            self.info(f"  {key} = {value!r}")

    def log_metrics(self, epoch, metrics):
        """把一次评估的六指标追加到 CSV；metrics 可为 6 元组或同名 dict。"""
        if isinstance(metrics, dict):
            values = [metrics[column] for column in METRIC_COLUMNS]
        else:
            values = list(metrics)
        if len(values) != len(METRIC_COLUMNS):
            raise ValueError(
                f"Expected {len(METRIC_COLUMNS)} metrics, got {len(values)}"
            )

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        with open(self.csv_path, "a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow([timestamp, epoch, *values])
        summary = " ".join(
            f"{column}={float(value):.6f}"
            for column, value in zip(METRIC_COLUMNS, values)
        )
        self.info(f"Epoch {epoch} metrics: {summary}")

    def close(self):
        if not self._fh.closed:
            self.info("Run finished")
            self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
