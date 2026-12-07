import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def make_dataset(n_samples, seq_len, pred_len, noise_std, seed):
    rng = np.random.default_rng(seed)
    motif = np.array([-0.7, -0.35, -0.05, 0.35, 0.85, 0.45, 0.05, -0.25], dtype=np.float32)
    wave = (np.sin(np.linspace(0, np.pi, pred_len)) ** 1.5).astype(np.float32)

    x = rng.normal(0.0, noise_std, size=(n_samples, seq_len)).astype(np.float32)
    y = np.zeros((n_samples, pred_len), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.float32)
    for i in range(n_samples):
        sign = 1.0 if rng.random() < 0.5 else -1.0
        start = int(rng.integers(0, seq_len - len(motif) + 1))
        x[i, start:start + len(motif)] += motif if sign > 0 else motif[::-1]
        y[i] = sign * wave
        labels[i] = sign
    return torch.from_numpy(x[:, :, None]), torch.from_numpy(y[:, :, None]), torch.from_numpy(labels)


def perturb(x, mode, permutation, generator):
    if mode == "none":
        return x
    if mode == "fixed_shuffle":
        return x[:, permutation, :]
    if mode == "sample_shuffle":
        order = torch.rand(x.size(0), x.size(1), generator=generator).argsort(dim=1)
        return torch.gather(x, 1, order.unsqueeze(-1).expand_as(x))
    raise ValueError(mode)


class LinearForecaster(nn.Module):
    def __init__(self, seq_len, pred_len):
        super().__init__()
        self.net = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        return self.net(x.squeeze(-1)).unsqueeze(-1)


class MLPForecaster(nn.Module):
    def __init__(self, seq_len, pred_len):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(seq_len, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, pred_len),
        )

    def forward(self, x):
        return self.net(x.squeeze(-1)).unsqueeze(-1)


class ConvForecaster(nn.Module):
    def __init__(self, pred_len, kernel_size=8):
        super().__init__()
        self.detector = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=kernel_size),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(32, pred_len)

    def forward(self, x):
        features = self.detector(x.transpose(1, 2))
        return self.head(features).unsqueeze(-1)


class PatchForecaster(nn.Module):
    def __init__(self, seq_len, pred_len, patch_len=8, stride=1, d_model=32):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.score = nn.Sequential(
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x):
        patches = x.squeeze(-1).unfold(dimension=1, size=self.patch_len, step=self.stride)
        z = self.patch_proj(patches)
        weights = torch.softmax(self.score(z), dim=1)
        pooled = (z * weights).sum(dim=1)
        return self.head(pooled).unsqueeze(-1)


def build_model(name, seq_len, pred_len):
    if name == "linear":
        return LinearForecaster(seq_len, pred_len)
    if name == "mlp":
        return MLPForecaster(seq_len, pred_len)
    if name == "conv":
        return ConvForecaster(pred_len)
    if name == "patch":
        return PatchForecaster(seq_len, pred_len)
    raise ValueError(name)


def evaluate(model, loader, mode, permutation, generator, device):
    model.eval()
    losses = []
    correct = 0
    total = 0
    loss_fn = nn.MSELoss(reduction="none")
    with torch.no_grad():
        for x, y, labels in loader:
            x = perturb(x, mode, permutation, generator).to(device)
            y = y.to(device)
            labels = labels.to(device)
            pred = model(x)
            losses.append(loss_fn(pred, y).mean(dim=(1, 2)).cpu())
            pred_label = torch.where(pred.mean(dim=(1, 2)) >= 0, 1.0, -1.0)
            correct += (pred_label == labels).sum().item()
            total += labels.numel()
    return torch.cat(losses).mean().item(), correct / total


def train_case(args, model_name, train_mode, test_mode, train_data, test_data, permutation, device):
    train_x, train_y, train_labels = train_data
    test_x, test_y, test_labels = test_data
    model = build_model(model_name, args.seq_len, args.pred_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.MSELoss()
    train_loader = DataLoader(TensorDataset(train_x, train_y, train_labels), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(test_x, test_y, test_labels), batch_size=args.batch_size, shuffle=False)
    generator = torch.Generator().manual_seed(args.seed + 1000)

    for _ in range(args.epochs):
        model.train()
        for x, y, _ in train_loader:
            x = perturb(x, train_mode, permutation, generator).to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

    return evaluate(model, test_loader, test_mode, permutation, generator, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--pred_len", type=int, default=48)
    parser.add_argument("--train_samples", type=int, default=8000)
    parser.add_argument("--test_samples", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--noise_std", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument("--models", default="linear,mlp,conv")
    parser.add_argument("--output", default="results/order_sensitivity/local_motif_supervised.csv")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = make_dataset(args.train_samples, args.seq_len, args.pred_len, args.noise_std, args.seed)
    test_data = make_dataset(args.test_samples, args.seq_len, args.pred_len, args.noise_std, args.seed + 1)
    permutation = torch.randperm(args.seq_len, generator=torch.Generator().manual_seed(args.seed + 2))

    cases = [
        ("train_all", "none", "none"),
        ("train_all", "fixed_shuffle", "fixed_shuffle"),
        ("train_all", "sample_shuffle", "sample_shuffle"),
        ("test_time", "none", "fixed_shuffle"),
        ("test_time", "none", "sample_shuffle"),
    ]
    rows = []
    for model_name in [name for name in args.models.split(",") if name]:
        for run_type, train_mode, test_mode in cases:
            mse, sign_acc = train_case(
                args, model_name, train_mode, test_mode, train_data, test_data, permutation, device
            )
            row = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "model": model_name,
                "run_type": run_type,
                "train_perturbation": train_mode,
                "test_perturbation": test_mode,
                "mse": mse,
                "sign_acc": sign_acc,
            }
            rows.append(row)
            print(
                f"{model_name:6s} {run_type:9s} train={train_mode:14s} "
                f"test={test_mode:14s} mse={mse:.6f} sign_acc={sign_acc:.3f}"
            )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exists = out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["time", "model", "run_type", "train_perturbation", "test_perturbation", "mse", "sign_acc"],
        )
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
    print(f"[summary] {out_path}")


if __name__ == "__main__":
    main()
