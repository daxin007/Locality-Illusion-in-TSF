import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.multioutput import MultiOutputRegressor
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


def build_windows(data, seq_len, pred_len, max_windows, rng=None, sample=False):
    n = len(data) - seq_len - pred_len + 1
    indices = np.arange(n)
    if max_windows and max_windows < n:
        if sample:
            if rng is None:
                rng = np.random.default_rng(0)
            indices = np.sort(rng.choice(indices, size=max_windows, replace=False))
        else:
            indices = indices[:max_windows]
    x = np.stack([data[i:i + seq_len] for i in indices])
    y = np.stack([data[i + seq_len:i + seq_len + pred_len] for i in indices])
    return x, y


def parse_horizons(text, pred_len):
    if text == "all":
        return list(range(pred_len))
    values = []
    for item in text.split(","):
        if not item:
            continue
        h = int(item)
        if h < 0:
            h = pred_len + h
        values.append(h)
    return values


def perturb_windows(x, mode, permutation, rng):
    if mode == "none":
        return x
    if mode == "fixed_shuffle":
        return x[:, permutation, :]
    if mode == "sample_shuffle":
        order = np.argsort(rng.random((x.shape[0], x.shape[1])), axis=1)
        return np.take_along_axis(x, order[:, :, None], axis=1)
    raise ValueError(mode)


def same_phase_features(x, period):
    phase_mean = []
    phase_std = []
    for phase in range(min(period, x.shape[1])):
        vals = x[:, phase::period, :]
        phase_mean.append(vals.mean(axis=1))
        phase_std.append(vals.std(axis=1))
    return np.concatenate(phase_mean + phase_std, axis=1)


def make_features(x, feature_set, period):
    parts = [x.reshape(x.shape[0], -1)]
    if feature_set in ["stats", "all"]:
        parts.extend([
            x.mean(axis=1),
            x.std(axis=1),
            x[:, -1, :],
            x[:, -min(period, x.shape[1]), :],
        ])
    if feature_set in ["same_phase", "all"]:
        parts.append(same_phase_features(x, period))
    return np.concatenate(parts, axis=1)


def make_model(kind, seed):
    if kind == "lightgbm":
        from lightgbm import LGBMRegressor
        base = LGBMRegressor(
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
    elif kind == "xgboost":
        from xgboost import XGBRegressor
        base = XGBRegressor(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
        )
    else:
        raise ValueError(kind)
    return MultiOutputRegressor(base, n_jobs=1)


def evaluate(pred, true):
    return mean_squared_error(true.reshape(-1), pred.reshape(-1)), mean_absolute_error(true.reshape(-1), pred.reshape(-1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", default="./dataset/ETT-small/")
    parser.add_argument("--data_path", default="ETTm1.csv")
    parser.add_argument("--data", default="ETTm1")
    parser.add_argument("--seq_len", type=int, default=192)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--period", type=int, default=96)
    parser.add_argument("--model", choices=["lightgbm", "xgboost"], default="lightgbm")
    parser.add_argument("--feature_set", choices=["lags", "stats", "same_phase", "all"], default="lags")
    parser.add_argument("--target_mode", choices=["all", "last"], default="all")
    parser.add_argument("--horizons", default="all", help="all or comma-separated 0-based horizon ids")
    parser.add_argument("--train_perturbation", default="none", choices=["none", "fixed_shuffle", "sample_shuffle"])
    parser.add_argument("--test_perturbation", default=None, choices=["none", "fixed_shuffle", "sample_shuffle"])
    parser.add_argument("--max_train_windows", type=int, default=2000)
    parser.add_argument("--max_test_windows", type=int, default=640)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--output", default="results/order_sensitivity/tabular_lag_summary.csv")
    args = parser.parse_args()

    test_perturbation = args.test_perturbation or args.train_perturbation
    rng = np.random.default_rng(args.seed)
    df = pd.read_csv(Path(args.root_path) / args.data_path)
    values = df.drop(columns=["date"]).values.astype("float64")
    border1s, border2s = split_borders(args.data, len(values), args.seq_len)
    scaler = StandardScaler().fit(values[border1s[0]:border2s[0]])
    scaled = scaler.transform(values)

    train_data = scaled[border1s[0]:border2s[0]]
    test_data = scaled[border1s[2]:border2s[2]]
    train_x, train_y = build_windows(
        train_data, args.seq_len, args.pred_len, args.max_train_windows, rng=rng, sample=True
    )
    test_x, test_y = build_windows(test_data, args.seq_len, args.pred_len, args.max_test_windows)

    permutation = np.random.default_rng(args.seed).permutation(args.seq_len)
    train_x = perturb_windows(train_x, args.train_perturbation, permutation, rng)
    test_x = perturb_windows(test_x, test_perturbation, permutation, rng)

    x_train = make_features(train_x, args.feature_set, args.period)
    x_test = make_features(test_x, args.feature_set, args.period)
    channels = [-1] if args.target_mode == "last" else list(range(train_y.shape[-1]))
    horizons = parse_horizons(args.horizons, args.pred_len)
    train_y = train_y[:, horizons, :][:, :, channels]
    test_y = test_y[:, horizons, :][:, :, channels]
    y_train = train_y.reshape(train_y.shape[0], -1)

    model = make_model(args.model, args.seed)
    model.fit(x_train, y_train)
    pred = model.predict(x_test).reshape(test_y.shape)
    mse, mae = evaluate(pred, test_y)

    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "data": args.data,
        "data_path": args.data_path,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "period": args.period,
        "feature_set": args.feature_set,
        "target_mode": args.target_mode,
        "horizons": args.horizons,
        "train_perturbation": args.train_perturbation,
        "test_perturbation": test_perturbation,
        "max_train_windows": args.max_train_windows,
        "max_test_windows": args.max_test_windows,
        "mse": mse,
        "mae": mae,
    }
    print(row)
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
