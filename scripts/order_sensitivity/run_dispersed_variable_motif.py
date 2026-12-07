import argparse
import csv
import importlib
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.order_sensitivity.run_variable_local_motif import (
    variable_motif,
    variable_response,
)
from scripts.order_sensitivity.run_no_local_adjacency_examples import (
    ConvBottleneckForecaster,
    PatchBottleneckForecaster,
)
from scripts.order_sensitivity.run_synthetic_profile_supervised import build_model


DISPERSED_ANCHORS = np.array([8, 17, 26, 35, 44, 53, 62, 71], dtype=np.int64)
PAIRED_MODELS = {
    "conv": {"off": "conv_k1", "on": "conv_k8"},
    "patch": {"off": "patch_p1", "on": "patch_p8"},
    "patchtst": {"off": "patchtst_p1", "on": "patchtst_p8"},
    "pattn": {"off": "pattn_p1", "on": "pattn_p8"},
}
REFERENCE_MODELS = ["dlinear", "itransformer"]
RESULT_FIELDS = [
    "time",
    "seed",
    "task",
    "family",
    "locality",
    "model",
    "mse",
    "zero_mse",
]


def place_dispersed_motif(background, sign, amplitude, shape):
    history = np.asarray(background, dtype=np.float32).copy()
    motif = variable_motif(amplitude, shape)
    history[DISPERSED_ANCHORS] += motif if sign > 0 else motif[::-1]
    return history


def make_dataset(n_samples, seq_len, pred_len, noise_std, seed):
    if seq_len <= int(DISPERSED_ANCHORS[-1]):
        raise ValueError("seq_len is too short for the dispersed anchors")

    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, noise_std, size=(n_samples, seq_len)).astype(np.float32)
    y = np.zeros((n_samples, pred_len), dtype=np.float32)

    for sample_idx in range(n_samples):
        sign = 1.0 if rng.random() < 0.5 else -1.0
        amplitude = float(rng.uniform(0.7, 1.3))
        shape = float(rng.uniform(-0.5, 0.5))
        x[sample_idx] = place_dispersed_motif(
            x[sample_idx], sign=sign, amplitude=amplitude, shape=shape
        )
        y[sample_idx] = variable_response(sign, amplitude, shape, pred_len)

    return torch.from_numpy(x[:, :, None]), torch.from_numpy(y[:, :, None])


def make_patch_configs(seq_len, pred_len):
    return SimpleNamespace(
        task_name="long_term_forecast",
        seq_len=seq_len,
        label_len=seq_len,
        pred_len=pred_len,
        features="M",
        enc_in=1,
        dec_in=1,
        c_out=1,
        d_model=32,
        n_heads=4,
        e_layers=1,
        d_layers=1,
        d_ff=64,
        dropout=0.1,
        factor=3,
        activation="gelu",
        embed="timeF",
        freq="h",
        num_class=2,
    )


class RepositoryPatchForecaster(nn.Module):
    def __init__(self, model_name, seq_len, pred_len, patch_len):
        super().__init__()
        module = importlib.import_module(f"models.{model_name}")
        configs = make_patch_configs(seq_len, pred_len)
        self.model = module.Model(configs, patch_len=patch_len, stride=1)

    def forward(self, x):
        return self.model(x, None, None, None)


def build_experiment_model(name, seq_len, pred_len):
    if name == "conv_k1":
        return ConvBottleneckForecaster(seq_len, pred_len, kernel_size=1)
    if name == "conv_k8":
        return ConvBottleneckForecaster(seq_len, pred_len, kernel_size=8)
    if name == "patch_p1":
        return PatchBottleneckForecaster(seq_len, pred_len, patch_len=1)
    if name == "patch_p8":
        return PatchBottleneckForecaster(seq_len, pred_len, patch_len=8)
    if name == "patchtst_p1":
        return RepositoryPatchForecaster("PatchTST", seq_len, pred_len, patch_len=1)
    if name == "patchtst_p8":
        return RepositoryPatchForecaster("PatchTST", seq_len, pred_len, patch_len=8)
    if name == "pattn_p1":
        return RepositoryPatchForecaster("PAttn", seq_len, pred_len, patch_len=1)
    if name == "pattn_p8":
        return RepositoryPatchForecaster("PAttn", seq_len, pred_len, patch_len=8)
    if name == "dlinear":
        return build_model("ts_dlinear", seq_len, pred_len)
    if name == "itransformer":
        return build_model("tsl_itransformer", seq_len, pred_len)
    raise ValueError(name)


def evaluate(model, loader, device):
    model.eval()
    losses = []
    loss_fn = nn.MSELoss(reduction="none")
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            losses.append(loss_fn(model(x), y).mean(dim=(1, 2)).cpu())
    return torch.cat(losses).mean().item()


def train_case(args, model_name, train_data, test_data, device):
    torch.manual_seed(args.seed)
    model = build_experiment_model(model_name, args.seq_len, args.pred_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.MSELoss()
    train_loader = DataLoader(TensorDataset(*train_data), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(*test_data), batch_size=args.batch_size, shuffle=False)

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
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    exists = output_path.exists()
    with output_path.open("a", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=RESULT_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def iter_model_specs():
    for family, pair in PAIRED_MODELS.items():
        for locality, model_name in pair.items():
            yield family, locality, model_name
    for model_name in REFERENCE_MODELS:
        yield model_name, "reference", model_name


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
    parser.add_argument("--models", default="all")
    parser.add_argument(
        "--output",
        default="results/order_sensitivity/dispersed_variable_motif.csv",
    )
    parser.add_argument("--continue_on_error", action="store_true")
    args = parser.parse_args()

    selected = None if args.models == "all" else set(args.models.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = make_dataset(
        args.train_samples, args.seq_len, args.pred_len, args.noise_std, args.seed
    )
    test_data = make_dataset(
        args.test_samples, args.seq_len, args.pred_len, args.noise_std, args.seed + 1
    )
    zero_mse = test_data[1].square().mean().item()

    for family, locality, model_name in iter_model_specs():
        if selected is not None and model_name not in selected:
            continue
        try:
            mse = train_case(args, model_name, train_data, test_data, device)
            row = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "seed": args.seed,
                "task": "dispersed_variable_motif",
                "family": family,
                "locality": locality,
                "model": model_name,
                "mse": mse,
                "zero_mse": zero_mse,
            }
            print(
                f"{family:12s} {locality:9s} {model_name:14s} "
                f"mse={mse:.6f} zero={zero_mse:.6f}"
            )
        except Exception as exc:
            if not args.continue_on_error:
                raise
            row = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "seed": args.seed,
                "task": "dispersed_variable_motif",
                "family": family,
                "locality": locality,
                "model": model_name,
                "mse": "ERROR",
                "zero_mse": zero_mse,
            }
            print(f"{family:12s} {locality:9s} {model_name:14s} ERROR: {exc}")
        append_row(args.output, row)

    print(f"[summary] {args.output}")


if __name__ == "__main__":
    main()
