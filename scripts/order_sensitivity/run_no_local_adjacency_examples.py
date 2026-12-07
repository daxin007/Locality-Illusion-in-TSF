import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def response_wave(pred_len):
    t = np.linspace(0, np.pi, pred_len)
    return (np.sin(t) ** 1.5).astype(np.float32)


def make_dataset(task, n_samples, seq_len, pred_len, noise_std, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_samples, seq_len)).astype(np.float32)

    if task == "sparse_lag":
        lags = np.array([7, 19, 43, 71, 88])
        weights = np.array([0.9, -0.7, 0.6, -0.5, 0.4], dtype=np.float32)
        score = (x[:, lags] * weights[None, :]).sum(axis=1)
    elif task == "parity_coordinate":
        even_lags = np.arange(0, seq_len, 4)
        odd_lags = np.arange(2, seq_len, 4)
        score = x[:, even_lags].mean(axis=1) - x[:, odd_lags].mean(axis=1)
        score *= 4.0
    elif task == "coordinate_interaction":
        # Pure coordinate interaction: no local shape is useful. Two of the
        # interacting coordinates live in the same 8-wide block, so compressing
        # that block to one scalar loses information needed for the product.
        score = (
            1.2 * x[:, 18] * x[:, 22]
            - 0.9 * x[:, 47] * x[:, 83]
            + 0.5 * x[:, 5]
        )
    elif task == "anti_smooth":
        # Alternating high-frequency coordinate statistic. Local averaging or
        # local block bottlenecks cancel useful signal.
        signs = np.where(np.arange(seq_len) % 2 == 0, 1.0, -1.0).astype(np.float32)
        score = (x * signs[None, :]).mean(axis=1) * 6.0
    else:
        raise ValueError(task)

    score = score + rng.normal(0.0, noise_std, size=n_samples).astype(np.float32)
    wave = response_wave(pred_len)
    y = score[:, None] * wave[None, :]
    return torch.from_numpy(x[:, :, None]), torch.from_numpy(y[:, :, None])


class PatchBottleneckForecaster(nn.Module):
    def __init__(self, seq_len, pred_len, patch_len, bottleneck=1, hidden=96):
        super().__init__()
        if seq_len % patch_len != 0:
            raise ValueError("seq_len must be divisible by patch_len")
        self.patch_len = patch_len
        self.patch_proj = nn.Linear(patch_len, bottleneck)
        self.net = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear((seq_len // patch_len) * bottleneck, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, pred_len),
        )

    def forward(self, x):
        patches = x.squeeze(-1).unfold(dimension=1, size=self.patch_len, step=self.patch_len)
        z = self.patch_proj(patches)
        return self.net(z).unsqueeze(-1)


class ConvBottleneckForecaster(nn.Module):
    def __init__(self, seq_len, pred_len, kernel_size, bottleneck=1, hidden=96):
        super().__init__()
        if seq_len % kernel_size != 0:
            raise ValueError("seq_len must be divisible by kernel_size")
        self.conv = nn.Conv1d(1, bottleneck, kernel_size=kernel_size, stride=kernel_size)
        self.net = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear((seq_len // kernel_size) * bottleneck, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, pred_len),
        )

    def forward(self, x):
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.net(z).unsqueeze(-1)


def build_model(name, seq_len, pred_len, bottleneck):
    kind, value = name.split("_")
    size = int(value[1:])
    if kind == "patch":
        return PatchBottleneckForecaster(seq_len, pred_len, patch_len=size, bottleneck=bottleneck)
    if kind == "conv":
        return ConvBottleneckForecaster(seq_len, pred_len, kernel_size=size, bottleneck=bottleneck)
    raise ValueError(name)


def evaluate(model, loader, device):
    model.eval()
    losses = []
    loss_fn = nn.MSELoss(reduction="none")
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            losses.append(loss_fn(pred, y).mean(dim=(1, 2)).cpu())
    return torch.cat(losses).mean().item()


def train_case(args, task, model_name, seed, device):
    torch.manual_seed(seed)
    train_data = make_dataset(task, args.train_samples, args.seq_len, args.pred_len, args.noise_std, seed)
    test_data = make_dataset(task, args.test_samples, args.seq_len, args.pred_len, args.noise_std, seed + 1)
    train_loader = DataLoader(TensorDataset(*train_data), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(*test_data), batch_size=args.batch_size, shuffle=False)

    model = build_model(model_name, args.seq_len, args.pred_len, args.bottleneck).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.MSELoss()
    for _ in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
    return evaluate(model, test_loader, device)


def append_row(path, row):
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exists = out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="sparse_lag,parity_coordinate,coordinate_interaction,anti_smooth")
    parser.add_argument("--models", default="patch_p1,patch_p8,patch_p16,conv_k1,conv_k8,conv_k16")
    parser.add_argument("--seeds", default="2081,2082,2083")
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--pred_len", type=int, default=48)
    parser.add_argument("--train_samples", type=int, default=4000)
    parser.add_argument("--test_samples", type=int, default=1200)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--noise_std", type=float, default=0.05)
    parser.add_argument("--bottleneck", type=int, default=1)
    parser.add_argument("--output", default="results/order_sensitivity/no_local_adjacency_examples.csv")
    parser.add_argument("--continue_on_error", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for task in [t for t in args.tasks.split(",") if t]:
        for seed in [int(s) for s in args.seeds.split(",") if s]:
            for model_name in [m for m in args.models.split(",") if m]:
                row = {
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "task": task,
                    "seed": seed,
                    "model": model_name,
                    "bottleneck": args.bottleneck,
                    "mse": "",
                }
                try:
                    mse = train_case(args, task, model_name, seed, device)
                    row["mse"] = mse
                    print(f"{task:22s} seed={seed} {model_name:10s} mse={mse:.6f}")
                except Exception as exc:
                    if not args.continue_on_error:
                        raise
                    row["mse"] = "ERROR"
                    print(f"{task:22s} seed={seed} {model_name:10s} ERROR: {exc}")
                append_row(args.output, row)
    print(f"[summary] {args.output}")


if __name__ == "__main__":
    main()
