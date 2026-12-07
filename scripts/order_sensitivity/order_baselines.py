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
    num_train = int(total_len * 0.7)
    num_test = int(total_len * 0.2)
    num_val = total_len - num_train - num_test
    border1s = [0, num_train - seq_len, total_len - num_test - seq_len]
    border2s = [num_train, num_train + num_val, total_len]
    return border1s, border2s


def build_windows(data, seq_len, pred_len, max_windows):
    n = len(data) - seq_len - pred_len + 1
    if max_windows:
        n = min(n, max_windows)
    xs = np.stack([data[i:i + seq_len] for i in range(n)])
    ys = np.stack([data[i + seq_len:i + seq_len + pred_len] for i in range(n)])
    return xs, ys


def metrics(pred, true):
    return np.mean((pred - true) ** 2), np.mean(np.abs(pred - true))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", default="./dataset/ETT-small/")
    parser.add_argument("--data_path", default="ETTh1.csv")
    parser.add_argument("--data", default="ETTh1")
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_eval_batches", type=int, default=10)
    parser.add_argument("--period", type=int, default=24)
    parser.add_argument("--output_dir", default="results/order_sensitivity")
    args = parser.parse_args()

    df = pd.read_csv(Path(args.root_path) / args.data_path)
    values = df.drop(columns=["date"]).values.astype("float64")
    border1s, border2s = split_borders(args.data, len(values), args.seq_len)

    scaler = StandardScaler().fit(values[border1s[0]:border2s[0]])
    scaled = scaler.transform(values)
    test_data = scaled[border1s[2]:border2s[2]]
    max_windows = args.batch_size * args.max_eval_batches if args.max_eval_batches else 0
    xs, ys = build_windows(test_data, args.seq_len, args.pred_len, max_windows)

    horizon = np.arange(args.pred_len)
    rows = []

    preds = {
        "hist_mean": np.repeat(xs.mean(axis=1, keepdims=True), args.pred_len, axis=1),
        "last": np.repeat(xs[:, -1:, :], args.pred_len, axis=1),
        f"repeat_last_{args.period}": xs[:, -args.period + (horizon % args.period), :],
        "repeat_last_96": xs[:, horizon % args.seq_len, :],
    }

    same_phase = np.zeros_like(ys)
    for h in range(args.pred_len):
        phase = h % args.period
        same_phase[:, h, :] = xs[:, phase::args.period, :].mean(axis=1)
    preds[f"same_phase_mean_period_{args.period}"] = same_phase

    sorted_hist = np.sort(xs, axis=1)
    quantile_idx = np.round(np.linspace(0, args.seq_len - 1, args.pred_len)).astype(int)
    preds["sorted_quantile_path"] = sorted_hist[:, quantile_idx, :]

    for name, pred in preds.items():
        mse, mae = metrics(pred, ys)
        rows.append({
            "time": datetime.now().isoformat(timespec="seconds"),
            "data": args.data,
            "data_path": args.data_path,
            "seq_len": args.seq_len,
            "pred_len": args.pred_len,
            "period": args.period,
            "baseline": name,
            "mse": mse,
            "mae": mae,
        })
        print(f"{name:22s} mse={mse:.6f} mae={mae:.6f}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "baseline_summary_detailed.csv"
    exists = out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["time", "data", "data_path", "seq_len", "pred_len", "period", "baseline", "mse", "mae"],
        )
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
    print(f"[summary] {out_path}")


if __name__ == "__main__":
    main()
