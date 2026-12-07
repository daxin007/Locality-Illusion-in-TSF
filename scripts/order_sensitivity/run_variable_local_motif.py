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

from scripts.order_sensitivity.run_synthetic_profile_supervised import build_model


BASE_MOTIF = np.array(
    [-0.70, -0.35, -0.05, 0.35, 0.85, 0.45, 0.05, -0.25],
    dtype=np.float32,
)
SHAPE_DIRECTION = np.array(
    [-0.10, -0.05, 0.10, 0.25, 0.25, 0.10, -0.05, -0.10],
    dtype=np.float32,
)
CASES = {
    "clean": ("none", "none"),
    "fixed": ("fixed_shuffle", "fixed_shuffle"),
}
RESULT_FIELDS = [
    "time",
    "seed",
    "task",
    "model",
    "clean_mse",
    "fixed_mse",
    "fixed_clean_ratio",
    "zero_mse",
]


def variable_motif(amplitude, shape):
    return (amplitude * (BASE_MOTIF + shape * SHAPE_DIRECTION)).astype(np.float32)


def variable_response(sign, amplitude, shape, pred_len):
    phase = np.linspace(0.0, np.pi, pred_len, dtype=np.float32)
    exponent = 1.5 + 0.8 * shape
    envelope = np.clip(np.sin(phase), 0.0, None) ** exponent
    return (sign * amplitude * envelope).astype(np.float32)


def make_dataset(n_samples, seq_len, pred_len, noise_std, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, noise_std, size=(n_samples, seq_len)).astype(np.float32)
    y = np.zeros((n_samples, pred_len), dtype=np.float32)

    for sample_idx in range(n_samples):
        sign = 1.0 if rng.random() < 0.5 else -1.0
        amplitude = float(rng.uniform(0.7, 1.3))
        shape = float(rng.uniform(-0.5, 0.5))
        motif = variable_motif(amplitude, shape)
        start = int(rng.integers(0, seq_len - len(motif) + 1))

        x[sample_idx, start : start + len(motif)] += motif if sign > 0 else motif[::-1]
        y[sample_idx] = variable_response(sign, amplitude, shape, pred_len)

    return torch.from_numpy(x[:, :, None]), torch.from_numpy(y[:, :, None])


def perturb(x, mode, permutation):
    if mode == "none":
        return x
    if mode == "fixed_shuffle":
        return x[:, permutation, :]
    raise ValueError(mode)


def evaluate(model, loader, test_mode, permutation, device):
    model.eval()
    losses = []
    loss_fn = nn.MSELoss(reduction="none")
    with torch.no_grad():
        for x, y in loader:
            x = perturb(x, test_mode, permutation).to(device)
            y = y.to(device)
            losses.append(loss_fn(model(x), y).mean(dim=(1, 2)).cpu())
    return torch.cat(losses).mean().item()


def train_case(args, model_name, train_mode, test_mode, train_data, test_data, permutation, device):
    torch.manual_seed(args.seed)
    model = build_model(model_name, args.seq_len, args.pred_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.MSELoss()
    train_loader = DataLoader(TensorDataset(*train_data), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(*test_data), batch_size=args.batch_size, shuffle=False)

    for _ in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x = perturb(x, train_mode, permutation).to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

    return evaluate(model, test_loader, test_mode, permutation, device)


def append_row(path, row):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    exists = output_path.exists()
    with output_path.open("a", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=RESULT_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--pred_len", type=int, default=48)
    parser.add_argument("--train_samples", type=int, default=6000)
    parser.add_argument("--test_samples", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--noise_std", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=2031)
    parser.add_argument(
        "--models",
        default="conv_local,patch_local,ts_dlinear,tsl_itransformer,ts_patchtst",
    )
    parser.add_argument(
        "--output",
        default="results/order_sensitivity/variable_local_motif.csv",
    )
    parser.add_argument("--continue_on_error", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = make_dataset(
        args.train_samples, args.seq_len, args.pred_len, args.noise_std, args.seed
    )
    test_data = make_dataset(
        args.test_samples, args.seq_len, args.pred_len, args.noise_std, args.seed + 1
    )
    permutation = torch.randperm(
        args.seq_len, generator=torch.Generator().manual_seed(args.seed + 2)
    )
    zero_mse = test_data[1].square().mean().item()

    for model_name in [name for name in args.models.split(",") if name]:
        try:
            clean_mse = train_case(
                args, model_name, *CASES["clean"], train_data, test_data, permutation, device
            )
            fixed_mse = train_case(
                args, model_name, *CASES["fixed"], train_data, test_data, permutation, device
            )
            ratio = fixed_mse / clean_mse
            row = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "seed": args.seed,
                "task": "variable_local_motif",
                "model": model_name,
                "clean_mse": clean_mse,
                "fixed_mse": fixed_mse,
                "fixed_clean_ratio": ratio,
                "zero_mse": zero_mse,
            }
            print(
                f"{model_name:18s} clean={clean_mse:.6f} fixed={fixed_mse:.6f} "
                f"ratio={ratio:.1f}x zero={zero_mse:.6f}"
            )
        except Exception as exc:
            if not args.continue_on_error:
                raise
            row = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "seed": args.seed,
                "task": "variable_local_motif",
                "model": model_name,
                "clean_mse": "ERROR",
                "fixed_mse": "ERROR",
                "fixed_clean_ratio": "ERROR",
                "zero_mse": zero_mse,
            }
            print(f"{model_name:18s} ERROR: {exc}")
        append_row(args.output, row)

    print(f"[summary] {args.output}")


if __name__ == "__main__":
    main()
