"""把 TRL 每步日志里的数值写进 output_dir/train_log.csv（续训时追加，列名沿用第一次的表头）。"""
import csv, os

from transformers import TrainerCallback


class CSVLogger(TrainerCallback):
    def __init__(self, path):
        self.path, self.keys = path, None

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs or not state.is_world_process_zero:
            return
        row = {"step": state.global_step, **{k: v for k, v in logs.items() if isinstance(v, (int, float))}}
        new = not os.path.exists(self.path)
        if self.keys is None:
            self.keys = list(row) if new else open(self.path, encoding="utf-8").readline().strip().split(",")
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.keys, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
