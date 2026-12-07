import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from data_profile_metrics import (
    build_windows,
    lag_corr,
    spectral_metrics,
    split_borders,
    seasonal_strength,
    trend_strength,
)


def parse_ints(text):
    return [int(x) for x in text.split(",") if x]


def parse_floats(text):
    return [float(x) for x in text.split(",") if x]


def mse(pred, true):
    return float(np.mean((pred - true) ** 2))


def period_baselines(test_values, seq_len, pred_len, period, max_windows):
    if period > seq_len:
        return None
    x, y = build_windows(test_values, seq_len, pred_len, max_windows)
    horizon = np.arange(pred_len)
    repeat = x[:, -period + (horizon % period), :]
    same_phase = np.zeros_like(y)
    for h in range(pred_len):
        phase = h % period
        same_phase[:, h, :] = x[:, phase::period, :].mean(axis=1)
    return {
        "repeat_period_mse": mse(repeat, y),
        "same_phase_mse": mse(same_phase, y),
    }


def add_row(rows, args, profile_type, param, metrics):
    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "data": args.data,
        "data_path": args.data_path,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "profile_type": profile_type,
        "param": param,
    }
    row.update(metrics)
    rows.append(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", default="./dataset/ETT-small/")
    parser.add_argument("--data_path", default="ETTm1.csv")
    parser.add_argument("--data", default="ETTm1")
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--periods", default="12,24,48,96,144,168,288")
    parser.add_argument("--trend_kernels", default="7,13,25,49,97,193")
    parser.add_argument("--fft_ratios", default="0.05,0.1,0.2,0.4")
    parser.add_argument("--max_windows", type=int, default=640)
    parser.add_argument("--output", default="results/order_sensitivity/data_profile_multiscale.csv")
    args = parser.parse_args()

    df = pd.read_csv(Path(args.root_path) / args.data_path)
    values = df.drop(columns=["date"]).values.astype("float64")
    border1s, border2s = split_borders(args.data, len(values), args.seq_len)
    scaler = StandardScaler().fit(values[border1s[0]:border2s[0]])
    scaled = scaler.transform(values)
    train = scaled[border1s[0]:border2s[0]]
    test = scaled[border1s[2]:border2s[2]]

    rows = []
    periods = [p for p in parse_ints(args.periods) if p <= args.seq_len]
    for period in periods:
        metrics = {
            "seasonal_strength": seasonal_strength(train, period),
            "acf": lag_corr(train, period),
        }
        metrics.update(period_baselines(test, args.seq_len, args.pred_len, period, args.max_windows))
        add_row(rows, args, "period", period, metrics)

    for kernel in parse_ints(args.trend_kernels):
        if kernel <= len(train):
            add_row(rows, args, "trend_kernel", kernel, {"trend_strength": trend_strength(train, kernel)})

    for ratio in parse_floats(args.fft_ratios):
        low_freq, entropy = spectral_metrics(train, ratio)
        add_row(rows, args, "fft_ratio", ratio, {
            "low_freq_energy_ratio": low_freq,
            "spectral_entropy": entropy,
        })

    fieldnames = [
        "time", "data", "data_path", "seq_len", "pred_len", "profile_type", "param",
        "seasonal_strength", "acf", "repeat_period_mse", "same_phase_mse",
        "trend_strength", "low_freq_energy_ratio", "spectral_entropy",
    ]
    for row in rows:
        print(row)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exists = out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
