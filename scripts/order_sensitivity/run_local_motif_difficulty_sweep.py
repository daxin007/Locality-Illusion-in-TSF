import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.order_sensitivity.run_synthetic_profile_supervised import build_model, response_wave


CONFIGS = {
    "standard": {"motif_len": 8, "motif_scale": 1.0, "noise_std": 0.08, "position_mode": "random"},
    "hard_noise": {"motif_len": 8, "motif_scale": 0.7, "noise_std": 0.16, "position_mode": "random"},
    "short_motif": {"motif_len": 4, "motif_scale": 1.0, "noise_std": 0.08, "position_mode": "random"},
    "fixed_position": {"motif_len": 8, "motif_scale": 1.0, "noise_std": 0.08, "position_mode": "fixed"},
}


def make_motif(motif_len, motif_scale):
    base = np.array([-0.7, -0.35, -0.05, 0.35, 0.85, 0.45, 0.05, -0.25], dtype=np.float32)
    if motif_len != len(base):
        old_x = np.linspace(0.0, 1.0, len(base))
        new_x = np.linspace(0.0, 1.0, motif_len)
        base = np.interp(new_x, old_x, base).astype(np.float32)
    base = base / max(np.max(np.abs(base)), 1e-6)
    return (motif_scale * base).astype(np.float32)


def sample_start(rng, seq_len, motif_len, position_mode):
    if position_mode == "fixed":
        return (seq_len - motif_len) // 2
    if position_mode == "early":
        return int(rng.integers(0, max(1, seq_len // 3 - motif_len + 1)))
    if position_mode == "late":
        lo = max(0, seq_len * 2 // 3)
        return int(rng.integers(lo, seq_len - motif_len + 1))
    return int(rng.integers(0, seq_len - motif_len + 1))


def make_dataset(n_samples, seq_len, pred_len, seed, motif_len, motif_scale, noise_std, position_mode):
    rng = np.random.default_rng(seed)
    motif = make_motif(motif_len, motif_scale)
    wave = response_wave(pred_len)
    x = rng.normal(0.0, noise_std, size=(n_samples, seq_len)).astype(np.float32)
    y = np.zeros((n_samples, pred_len), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.float32)
    for i in range(n_samples):
        sign = 1.0 if rng.random() < 0.5 else -1.0
        start = sample_start(rng, seq_len, motif_len, position_mode)
        x[i, start:start + motif_len] += motif if sign > 0 else motif[::-1]
        y[i] = sign * wave
        labels[i] = sign
    return torch.from_numpy(x[:, :, None]), torch.from_numpy(y[:, :, None]), torch.from_numpy(labels)


def fixed_block_index(seq_len, mode, block_size, seed, device):
    blocks = []
    gen = torch.Generator().manual_seed(seed)
    for start in range(0, seq_len, block_size):
        block = torch.arange(start, min(start + block_size, seq_len))
        if mode == "within_block_shuffle":
            order = torch.randperm(block.numel(), generator=gen)
            block = block[order]
        elif mode == "within_block_reverse":
            block = torch.flip(block, dims=[0])
        blocks.append(block)
    return torch.cat(blocks).to(device)


def perturb(x, mode, permutation, generator, block_size, seed):
    if mode == "none":
        return x
    if mode == "fixed_shuffle":
        return x[:, permutation, :]
    if mode == "sample_shuffle":
        order = torch.rand(x.size(0), x.size(1), generator=generator).argsort(dim=1)
        return torch.gather(x, 1, order.unsqueeze(-1).expand_as(x))
    if mode in ["within_block_shuffle", "within_block_reverse"]:
        index = fixed_block_index(x.size(1), mode, block_size, seed, x.device)
        return x[:, index, :]
    raise ValueError(mode)


def evaluate(model, loader, mode, permutation, generator, device, block_size, seed):
    model.eval()
    losses = []
    correct = 0
    total = 0
    loss_fn = nn.MSELoss(reduction="none")
    with torch.no_grad():
        for x, y, labels in loader:
            x = perturb(x, mode, permutation, generator, block_size, seed).to(device)
            y = y.to(device)
            labels = labels.to(device)
            pred = model(x)
            losses.append(loss_fn(pred, y).mean(dim=(1, 2)).cpu())
            pred_label = torch.where(pred.mean(dim=(1, 2)) >= 0, 1.0, -1.0)
            correct += (pred_label == labels).sum().item()
            total += labels.numel()
    return torch.cat(losses).mean().item(), correct / total


def train_case(args, model_name, mode, train_data, test_data, permutation, device, seed):
    train_x, train_y, train_labels = train_data
    test_x, test_y, test_labels = test_data
    model = build_model(model_name, args.seq_len, args.pred_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.MSELoss()
    train_loader = DataLoader(TensorDataset(train_x, train_y, train_labels), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(test_x, test_y, test_labels), batch_size=args.batch_size, shuffle=False)
    generator = torch.Generator().manual_seed(seed + 10_000)

    for _ in range(args.epochs):
        model.train()
        for x, y, _ in train_loader:
            x = perturb(x, mode, permutation, generator, args.block_size, seed + 20_000).to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

    return evaluate(model, test_loader, mode, permutation, generator, device, args.block_size, seed + 20_000)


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
    parser.add_argument("--configs", default="standard,hard_noise,short_motif")
    parser.add_argument("--models", default="patch_local,conv_local,ts_patchtst,tsl_tsmixer,tsl_frets")
    parser.add_argument("--cases", default="none,fixed_shuffle")
    parser.add_argument("--seeds", default="2051,2052,2053")
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--pred_len", type=int, default=48)
    parser.add_argument("--train_samples", type=int, default=2500)
    parser.add_argument("--test_samples", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--block_size", type=int, default=8)
    parser.add_argument("--output", default="results/order_sensitivity/local_motif_difficulty_sweep.csv")
    parser.add_argument("--continue_on_error", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for config_name in [c for c in args.configs.split(",") if c]:
        config = CONFIGS[config_name]
        for seed in [int(s) for s in args.seeds.split(",") if s]:
            torch.manual_seed(seed)
            train_data = make_dataset(args.train_samples, args.seq_len, args.pred_len, seed=seed, **config)
            test_data = make_dataset(args.test_samples, args.seq_len, args.pred_len, seed=seed + 1, **config)
            permutation = torch.randperm(args.seq_len, generator=torch.Generator().manual_seed(seed + 2))
            for model_name in [m for m in args.models.split(",") if m]:
                for mode in [m for m in args.cases.split(",") if m]:
                    row = {
                        "time": datetime.now().isoformat(timespec="seconds"),
                        "config": config_name,
                        "seed": seed,
                        "model": model_name,
                        "perturbation": mode,
                        "motif_len": config["motif_len"],
                        "motif_scale": config["motif_scale"],
                        "noise_std": config["noise_std"],
                        "position_mode": config["position_mode"],
                        "mse": "",
                        "sign_acc": "",
                    }
                    try:
                        mse, sign_acc = train_case(args, model_name, mode, train_data, test_data, permutation, device, seed)
                        row["mse"] = mse
                        row["sign_acc"] = sign_acc
                        print(f"{config_name:12s} seed={seed} {model_name:14s} {mode:20s} mse={mse:.6f} acc={sign_acc:.3f}")
                    except Exception as exc:
                        if not args.continue_on_error:
                            raise
                        row["mse"] = "ERROR"
                        row["sign_acc"] = str(exc)
                        print(f"{config_name:12s} seed={seed} {model_name:14s} {mode:20s} ERROR: {exc}")
                    append_row(args.output, row)
    print(f"[summary] {args.output}")


if __name__ == "__main__":
    main()
