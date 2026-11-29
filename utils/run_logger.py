"""轻量运行日志：分钟级时间戳前缀、完整 argparse 参数、六指标 CSV。

日志与 CSV 都写到项目根的 ``logs/`` 目录（已被 .gitignore 忽略），
文件名以 ``YYYYMMDD_HHMM`` 开头，同一分钟内重复启动会自动加序号。
"""

import csv
import os
from datetime import datetime

METRIC_COLUMNS = ("precision", "recall", "f1", "miou", "iou", "kappa")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LOG_DIR = os.path.join(_ROOT, "logs")


class RunLogger:
    """把运行过程、命令行参数和评估指标同时写入日志与 CSV。"""

    def __init__(self, name="run", log_dir=DEFAULT_LOG_DIR, timestamp=None):
        os.makedirs(log_dir, exist_ok=True)
        base = (timestamp or datetime.now()).strftime("%Y%m%d_%H%M")
        stamp, suffix = base, 1
        while self._paths_exist(log_dir, stamp, name):
            stamp = f"{base}_{suffix:02d}"
            suffix += 1

        self.stamp = stamp
        self.name = name
        self.log_path = os.path.join(log_dir, f"{stamp}_{name}.log")
        self.csv_path = os.path.join(log_dir, f"{stamp}_{name}_metrics.csv")
        self._fh = open(self.log_path, "a", encoding="utf-8", buffering=1)
        with open(self.csv_path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(["timestamp", "epoch", *METRIC_COLUMNS])
        self.info(f"Run started: {name}")

    @staticmethod
    def _paths_exist(log_dir, stamp, name):
        return os.path.exists(os.path.join(log_dir, f"{stamp}_{name}.log")) or os.path.exists(
            os.path.join(log_dir, f"{stamp}_{name}_metrics.csv")
        )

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
        """记录全部 argparse 参数（argparse.Namespace 或 dict）。"""
        items = opt.items() if isinstance(opt, dict) else vars(opt).items()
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
            raise ValueError(f"Expected {len(METRIC_COLUMNS)} metrics, got {len(values)}")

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
