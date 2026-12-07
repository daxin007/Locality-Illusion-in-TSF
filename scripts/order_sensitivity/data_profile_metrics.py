import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def split_borders(data_name, total_len, seq_len):
    if data_name in ["ETTh1", "ETTh2"]:
        border1s = [0, 12 * 30 * 24 - seq_len, 12 * 30 * 24 + 4 * 30 * 24 - seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        return border1s, border2s
    if data_name in ["ETTm1", "ETTm2"]:
        border1s = [0, 12 * 30 * 24 * 4 - seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        return border1s, border2s
    num_train = int(total_len * 0.7)
    num_test = int(total_len * 0.2)
    num_val = total_len - num_train - num_test
    return [0, num_train - seq_len, total_len - num_test - seq_len], [num_train, num_train + num_val, total_len]


def build_windows(data, seq_len, pred_len, max_windows):
    n = len(data) - seq_len - pred_len + 1
    if max_windows:
        n = min(n, max_windows)
    x = np.stack([data[i:i + seq_len] for i in range(n)])
    y = np.stack([data[i + seq_len:i + seq_len + pred_len] for i in range(n)])
    return x, y


def safe_mean(values):
    values = np.asarray(values, dtype="float64")
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else float("nan")


def mean_channel_corr(a, b):
    cors = []
    for c in range(a.shape[1]):
        x = a[:, c]
        y = b[:, c]
        if np.std(x) < 1e-8 or np.std(y) < 1e-8:
            continue
        cors.append(np.corrcoef(x, y)[0, 1])
    return safe_mean(cors)


def lag_corr(values, lag):
    if lag <= 0 or lag >= len(values):
        return float("nan")
    return mean_channel_corr(values[:-lag], values[lag:])


def phase_template(values, period):
    phases = []
    for phase in range(period):
        phases.append(values[phase::period].mean(axis=0))
    return np.stack(phases, axis=0)


def seasonal_strength(values, period):
    phases = np.arange(len(values)) % period
    template = phase_template(values, period)
    fitted = template[phases]
    total_var = np.var(values, axis=0)
    resid_var = np.var(values - fitted, axis=0)
    score = 1.0 - resid_var / (total_var + 1e-8)
    return safe_mean(np.clip(score, 0.0, 1.0))


def trend_strength(values, kernel):
    kernel = max(3, int(kernel))
    if kernel % 2 == 0:
        kernel += 1
    pad = kernel // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    weights = np.ones(kernel, dtype="float64") / kernel
    trend = np.apply_along_axis(lambda x: np.convolve(x, weights, mode="valid"), 0, padded)
    total_var = np.var(values, axis=0)
    resid_var = np.var(values - trend, axis=0)
    score = 1.0 - resid_var / (total_var + 1e-8)
    return safe_mean(np.clip(score, 0.0, 1.0))


def spectral_metrics(values, low_ratio):
    demeaned = values - values.mean(axis=0, keepdims=True)
    fft = np.fft.rfft(demeaned, axis=0)
    power = np.abs(fft) ** 2
    if power.shape[0] > 1:
        power = power[1:]
    total = power.sum(axis=0) + 1e-12
    keep = max(1, int(np.ceil(power.shape[0] * low_ratio)))
    low_ratio_values = power[:keep].sum(axis=0) / total
    probs = power / total[None, :]
    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=0)
    entropy = entropy / np.log(max(power.shape[0], 2))
    return safe_mean(low_ratio_values), safe_mean(entropy)


def mse(pred, true):
    return float(np.mean((pred - true) ** 2))


def naive_metrics(test_values, seq_len, pred_len, period, max_windows):
    x, y = build_windows(test_values, seq_len, pred_len, max_windows)
    horizon = np.arange(pred_len)
    same_phase = np.zeros_like(y)
    for h in range(pred_len):
        phase = h % period
        same_phase[:, h, :] = x[:, phase::period, :].mean(axis=1)
    preds = {
        "hist_mean": np.repeat(x.mean(axis=1, keepdims=True), pred_len, axis=1),
        "last": np.repeat(x[:, -1:, :], pred_len, axis=1),
        "repeat_period": x[:, -period + (horizon % period), :],
        "same_phase_mean": same_phase,
    }
    return {f"{name}_mse": mse(pred, y) for name, pred in preds.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", default="./dataset/ETT-small/")
    parser.add_argument("--data_path", default="ETTm1.csv")
    parser.add_argument("--data", default="ETTm1")
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--period", type=int, default=24)
    parser.add_argument("--trend_kernel", type=int, default=25)
    parser.add_argument("--low_ratio", type=float, default=0.2)
    parser.add_argument("--max_windows", type=int, default=640)
    parser.add_argument("--output", default="results/order_sensitivity/data_profile_metrics.csv")
    args = parser.parse_args()

    df = pd.read_csv(Path(args.root_path) / args.data_path)
    values = df.drop(columns=["date"]).values.astype("float64")
    border1s, border2s = split_borders(args.data, len(values), args.seq_len)
    scaler = StandardScaler().fit(values[border1s[0]:border2s[0]])
    scaled = scaler.transform(values)
    train = scaled[border1s[0]:border2s[0]]
    test = scaled[border1s[2]:border2s[2]]
    train_template = phase_template(train, args.period)
    test_template = phase_template(test, args.period)
    low_freq, spectral_entropy = spectral_metrics(train, args.low_ratio)

    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "data": args.data,
        "data_path": args.data_path,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "period": args.period,
        "trend_kernel": args.trend_kernel,
        "low_ratio": args.low_ratio,
        "seasonal_strength": seasonal_strength(train, args.period),
        "trend_strength": trend_strength(train, args.trend_kernel),
        "low_freq_energy_ratio": low_freq,
        "spectral_entropy": spectral_entropy,
        "acf_period": lag_corr(train, args.period),
        "acf_pred_len": lag_corr(train, args.pred_len),
        "train_test_phase_corr": mean_channel_corr(train_template, test_template),
    }
    row.update(naive_metrics(test, args.seq_len, args.pred_len, args.period, args.max_windows))
    row["best_naive_mse"] = min(row[k] for k in row if k.endswith("_mse"))

    for key, value in row.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exists = out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
