import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def m4_lengths(seasonal_pattern):
    pred_lens = {
        "Yearly": 6,
        "Quarterly": 8,
        "Monthly": 18,
        "Weekly": 13,
        "Daily": 14,
        "Hourly": 48,
    }
    pred_len = pred_lens[seasonal_pattern]
    return 2 * pred_len, pred_len


def load_m4_windows(path, seq_len, pred_len, max_series, windows_per_series, seed):
    rng = np.random.default_rng(seed)
    df = pd.read_csv(path)
    values = df.iloc[:, 1:].to_numpy(dtype=np.float32)

    train_x, train_y, val_x, val_y, test_x, test_y = [], [], [], [], [], []
    usable = 0
    for row in values:
        series = row[~np.isnan(row)]
        if series.size < seq_len + 3 * pred_len + 8:
            continue

        test_start = series.size - seq_len - pred_len
        val_start = max(0, test_start - pred_len)
        train_cut = max(1, val_start - pred_len)
        if train_cut < 1:
            continue

        prefix = series[: test_start + seq_len]
        mean = float(prefix.mean())
        std = float(prefix.std())
        if std < 1e-6:
            continue
        series = (series - mean) / std

        candidates = np.arange(0, train_cut, dtype=np.int64)
        if candidates.size <= windows_per_series:
            starts = candidates
        else:
            starts = np.sort(rng.choice(candidates, size=windows_per_series, replace=False))

        for start in starts:
            train_x.append(series[start : start + seq_len])
            train_y.append(series[start + seq_len : start + seq_len + pred_len])

        val_x.append(series[val_start : val_start + seq_len])
        val_y.append(series[val_start + seq_len : val_start + seq_len + pred_len])
        test_x.append(series[test_start : test_start + seq_len])
        test_y.append(series[test_start + seq_len : test_start + seq_len + pred_len])
        usable += 1
        if usable >= max_series:
            break

    if not train_x:
        raise RuntimeError(f"No usable M4 windows found in {path}")

    def to_tensor(items):
        return torch.from_numpy(np.asarray(items, dtype=np.float32)).unsqueeze(-1)

    return (
        TensorDataset(to_tensor(train_x), to_tensor(train_y)),
        TensorDataset(to_tensor(val_x), to_tensor(val_y)),
        TensorDataset(to_tensor(test_x), to_tensor(test_y)),
        usable,
    )


def fixed_permutation(seq_len, seed):
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.permutation(seq_len)).long()


def within_block_permutation(seq_len, block_size, seed):
    rng = np.random.default_rng(seed)
    perm = np.arange(seq_len)
    for start in range(0, seq_len, block_size):
        end = min(seq_len, start + block_size)
        perm[start:end] = perm[start:end][rng.permutation(end - start)]
    return torch.from_numpy(perm).long()


def perturb(x, mode, fixed_perm, block_perm, generator):
    if mode == "none":
        return x
    if mode == "fixed_shuffle":
        return x[:, fixed_perm.to(x.device), :]
    if mode == "within_block_shuffle":
        return x[:, block_perm.to(x.device), :]
    if mode == "sample_shuffle":
        order = torch.rand(x.size(0), x.size(1), generator=generator, device=x.device).argsort(dim=1)
        return torch.gather(x, 1, order.unsqueeze(-1).expand_as(x))
    raise ValueError(mode)


class LinearForecaster(nn.Module):
    def __init__(self, seq_len, pred_len):
        super().__init__()
        self.net = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        return self.net(x.squeeze(-1)).unsqueeze(-1)


class ConvForecaster(nn.Module):
    def __init__(self, seq_len, pred_len, kernel_size):
        super().__init__()
        out_len = seq_len - kernel_size + 1
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=kernel_size),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=1),
            nn.GELU(),
            nn.Flatten(start_dim=1),
            nn.Linear(32 * out_len, pred_len),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2)).unsqueeze(-1)


class PatchForecaster(nn.Module):
    def __init__(self, seq_len, pred_len, patch_len, d_model=32):
        super().__init__()
        if seq_len % patch_len != 0:
            raise ValueError("seq_len must be divisible by patch_len")
        self.patch_len = patch_len
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear((seq_len // patch_len) * d_model, pred_len),
        )

    def forward(self, x):
        patches = x.squeeze(-1).unfold(dimension=1, size=self.patch_len, step=self.patch_len)
        z = self.patch_proj(patches)
        return self.head(z).unsqueeze(-1)


def build_model(name, seq_len, pred_len):
    if name == "linear":
        return LinearForecaster(seq_len, pred_len)
    if name == "conv1":
        return ConvForecaster(seq_len, pred_len, kernel_size=1)
    if name == "conv8":
        return ConvForecaster(seq_len, pred_len, kernel_size=8)
    if name == "patch1":
        return PatchForecaster(seq_len, pred_len, patch_len=1)
    if name == "patch8":
        return PatchForecaster(seq_len, pred_len, patch_len=8)
    raise ValueError(name)


def evaluate(model, loader, mode, fixed_perm, block_perm, generator, device):
    criterion = nn.MSELoss(reduction="sum")
    model.eval()
    total_loss = 0.0
    total_abs = 0.0
    total_count = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            x = perturb(x, mode, fixed_perm, block_perm, generator)
            pred = model(x)
            total_loss += criterion(pred, y).item()
            total_abs += torch.abs(pred - y).sum().item()
            total_count += y.numel()
    return total_loss / total_count, total_abs / total_count


def train_one(model, train_loader, val_loader, train_mode, fixed_perm, block_perm, args, device):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    criterion = nn.MSELoss()
    best_state = None
    best_val = float("inf")
    stale = 0
    train_gen = torch.Generator(device=device).manual_seed(args.seed + 111)
    eval_gen = torch.Generator(device=device).manual_seed(args.seed + 222)

    for _ in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            x = perturb(x, train_mode, fixed_perm, block_perm, train_gen)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()

        val_mse, _ = evaluate(model, val_loader, train_mode, fixed_perm, block_perm, eval_gen, device)
        if val_mse + 1e-7 < best_val:
            best_val = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "time",
                "task",
                "dataset",
                "model",
                "seq_len",
                "pred_len",
                "train_mode",
                "test_mode",
                "mse",
                "mae",
                "usable_series",
                "seed",
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", default="dataset/m4")
    parser.add_argument("--seasonal_patterns", default="Hourly")
    parser.add_argument("--models", default="linear,conv8,patch8,patch1")
    parser.add_argument("--max_series", type=int, default=400)
    parser.add_argument("--windows_per_series", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--block_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", default="results/order_sensitivity/short_term_task_order_sensitivity.csv")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    now = datetime.now().isoformat(timespec="seconds")

    for seasonal_pattern in [x for x in args.seasonal_patterns.split(",") if x]:
        seq_len, pred_len = m4_lengths(seasonal_pattern)
        data_path = Path(args.root_path) / f"{seasonal_pattern}-train.csv"
        train_set, val_set, test_set, usable = load_m4_windows(
            data_path, seq_len, pred_len, args.max_series, args.windows_per_series, args.seed
        )
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
        fixed_perm = fixed_permutation(seq_len, args.seed + 7)
        block_perm = within_block_permutation(seq_len, args.block_size, args.seed + 13)

        for model_name in [x for x in args.models.split(",") if x]:
            trained = {}
            for train_mode in ["none", "fixed_shuffle", "sample_shuffle", "within_block_shuffle"]:
                set_seed(args.seed)
                model = build_model(model_name, seq_len, pred_len)
                trained[train_mode] = train_one(
                    model, train_loader, val_loader, train_mode, fixed_perm, block_perm, args, device
                )

            eval_plan = [
                ("none", "none"),
                ("fixed_shuffle", "fixed_shuffle"),
                ("sample_shuffle", "sample_shuffle"),
                ("within_block_shuffle", "within_block_shuffle"),
                ("none", "fixed_shuffle"),
                ("none", "sample_shuffle"),
                ("none", "within_block_shuffle"),
            ]
            for train_mode, test_mode in eval_plan:
                eval_gen = torch.Generator(device=device).manual_seed(args.seed + 333)
                mse, mae = evaluate(trained[train_mode], test_loader, test_mode, fixed_perm, block_perm, eval_gen, device)
                row = {
                    "time": now,
                    "task": "short_term_forecast",
                    "dataset": f"M4-{seasonal_pattern}",
                    "model": model_name,
                    "seq_len": seq_len,
                    "pred_len": pred_len,
                    "train_mode": train_mode,
                    "test_mode": test_mode,
                    "mse": mse,
                    "mae": mae,
                    "usable_series": usable,
                    "seed": args.seed,
                }
                rows.append(row)
                print(
                    f"{row['dataset']} {model_name:7s} train={train_mode:20s} "
                    f"test={test_mode:20s} mse={mse:.4f} mae={mae:.4f}"
                )

    write_rows(Path(args.output), rows)
    print(f"[saved] {args.output}")


if __name__ == "__main__":
    main()
