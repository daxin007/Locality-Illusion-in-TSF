import argparse
import csv
import importlib
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def response_wave(pred_len):
    t = np.linspace(0, np.pi, pred_len)
    return (np.sin(t) ** 1.5).astype(np.float32)


def make_coordinate_dataset(n_samples, seq_len, pred_len, noise_std, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_samples, seq_len)).astype(np.float32)
    smooth = np.cumsum(rng.normal(0.0, 0.04, size=(n_samples, seq_len)), axis=1).astype(np.float32)
    periodic = np.sin(2 * np.pi * np.arange(seq_len, dtype=np.float32)[None, :] / 24.0)
    phase_scale = rng.normal(1.0, 0.1, size=(n_samples, 1)).astype(np.float32)
    x = 0.35 * x + smooth + phase_scale * periodic

    score = (
        0.55 * x[:, -1]
        + 0.35 * x[:, -24]
        - 0.20 * x[:, -48]
        + 0.20 * x.mean(axis=1)
        + rng.normal(0.0, noise_std, size=n_samples).astype(np.float32)
    )
    wave = response_wave(pred_len)
    y = score[:, None] * wave[None, :]
    labels = np.where(score >= 0, 1.0, -1.0).astype(np.float32)
    return torch.from_numpy(x[:, :, None]), torch.from_numpy(y[:, :, None]), torch.from_numpy(labels)


def make_local_order_dataset(n_samples, seq_len, pred_len, noise_std, seed):
    rng = np.random.default_rng(seed)
    motif = np.array([-0.7, -0.35, -0.05, 0.35, 0.85, 0.45, 0.05, -0.25], dtype=np.float32)
    wave = response_wave(pred_len)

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


def make_dataset(task, n_samples, seq_len, pred_len, noise_std, seed):
    if task == "coordinate":
        return make_coordinate_dataset(n_samples, seq_len, pred_len, noise_std, seed)
    if task == "local_order":
        return make_local_order_dataset(n_samples, seq_len, pred_len, noise_std, seed)
    raise ValueError(task)


def perturb(x, mode, permutation, generator):
    if mode == "none":
        return x
    if mode == "fixed_shuffle":
        return x[:, permutation, :]
    if mode == "sample_shuffle":
        order = torch.rand(x.size(0), x.size(1), generator=generator).argsort(dim=1)
        return torch.gather(x, 1, order.unsqueeze(-1).expand_as(x))
    if mode == "reverse":
        return torch.flip(x, dims=[1])
    raise ValueError(mode)


class LinearForecaster(nn.Module):
    def __init__(self, seq_len, pred_len):
        super().__init__()
        self.net = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        return self.net(x.squeeze(-1)).unsqueeze(-1)


class MLPForecaster(nn.Module):
    def __init__(self, seq_len, pred_len, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(seq_len, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, pred_len),
        )

    def forward(self, x):
        return self.net(x.squeeze(-1)).unsqueeze(-1)


class ConvLocalForecaster(nn.Module):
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
        z = self.detector(x.transpose(1, 2))
        return self.head(z).unsqueeze(-1)


class PatchLocalForecaster(nn.Module):
    def __init__(self, seq_len, pred_len, patch_len=8, stride=1, d_model=32):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.score = nn.Sequential(nn.GELU(), nn.Linear(d_model, 1))
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x):
        patches = x.squeeze(-1).unfold(dimension=1, size=self.patch_len, step=self.stride)
        z = self.patch_proj(patches)
        weights = torch.softmax(self.score(z), dim=1)
        pooled = (z * weights).sum(dim=1)
        return self.head(pooled).unsqueeze(-1)


class PatchFlatForecaster(nn.Module):
    def __init__(self, seq_len, pred_len, patch_len=8, stride=4, d_model=16):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        patch_num = (seq_len - patch_len) // stride + 1
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.position = nn.Parameter(torch.zeros(1, patch_num, d_model))
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(patch_num * d_model, pred_len),
        )

    def forward(self, x):
        patches = x.squeeze(-1).unfold(dimension=1, size=self.patch_len, step=self.stride)
        z = self.patch_proj(patches) + self.position
        return self.head(z).unsqueeze(-1)


class TSDLinearForecaster(nn.Module):
    def __init__(self, seq_len, pred_len):
        super().__init__()
        from models.DLinear import Model

        configs = SimpleNamespace(
            task_name="long_term_forecast",
            seq_len=seq_len,
            pred_len=pred_len,
            moving_avg=25,
            enc_in=1,
            num_class=2,
        )
        self.model = Model(configs)

    def forward(self, x):
        return self.model(x, None, None, None)


class TSPatchTSTForecaster(nn.Module):
    def __init__(self, seq_len, pred_len):
        super().__init__()
        from models.PatchTST import Model

        configs = SimpleNamespace(
            task_name="long_term_forecast",
            seq_len=seq_len,
            pred_len=pred_len,
            enc_in=1,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            dropout=0.1,
            factor=3,
            activation="gelu",
        )
        self.model = Model(configs)

    def forward(self, x):
        return self.model(x, None, None, None)


class TSLForecaster(nn.Module):
    def __init__(self, model_name, seq_len, pred_len):
        super().__init__()
        module = importlib.import_module(f"models.{model_name}")
        self.model_name = model_name
        self.pred_len = pred_len
        self.label_len = seq_len
        configs = SimpleNamespace(
            task_name="long_term_forecast",
            seq_len=seq_len,
            label_len=self.label_len,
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
            distil=True,
            activation="gelu",
            embed="timeF",
            freq="h",
            moving_avg=25,
            top_k=3,
            num_kernels=3,
            patch_len=8,
            seg_len=8,
            channel_independence=1,
            decomp_method="moving_avg",
            use_norm=1,
            down_sampling_layers=1,
            down_sampling_method="avg",
            down_sampling_window=2,
            alpha=0.1,
            top_p=0.5,
            pos=1,
            num_class=2,
            expand=2,
            d_conv=4,
            node_dim=10,
            gcn_depth=2,
            gcn_dropout=0.3,
            propalpha=0.3,
            conv_channel=32,
            skip_channel=32,
            individual=False,
        )
        if model_name in ["PatchTST", "PAttn"]:
            self.model = module.Model(configs, patch_len=8, stride=1)
        elif model_name == "MICN":
            self.model = module.Model(configs, conv_kernel=[8, 12])
        else:
            self.model = module.Model(configs)

    def forward(self, x):
        x_dec = torch.zeros(
            x.size(0), self.label_len + self.pred_len, x.size(-1),
            device=x.device, dtype=x.dtype
        )
        out = self.model(x, None, x_dec, None)
        return out[:, -self.pred_len:, :]


TSL_NAME_MAP = {
    "tsl_autoformer": "Autoformer",
    "tsl_crossformer": "Crossformer",
    "tsl_dlinear": "DLinear",
    "tsl_fedformer": "FEDformer",
    "tsl_film": "FiLM",
    "tsl_frets": "FreTS",
    "tsl_itransformer": "iTransformer",
    "tsl_informer": "Informer",
    "tsl_lightts": "LightTS",
    "tsl_micn": "MICN",
    "tsl_pattn": "PAttn",
    "tsl_patchtst": "PatchTST",
    "tsl_scinet": "SCINet",
    "tsl_segrnn": "SegRNN",
    "tsl_tide": "TiDE",
    "tsl_timefilter": "TimeFilter",
    "tsl_timemixer": "TimeMixer",
    "tsl_timexer": "TimeXer",
    "tsl_timesnet": "TimesNet",
    "tsl_transformer": "Transformer",
    "tsl_tsmixer": "TSMixer",
}


def build_model(name, seq_len, pred_len):
    if name == "linear":
        return LinearForecaster(seq_len, pred_len)
    if name == "mlp":
        return MLPForecaster(seq_len, pred_len)
    if name == "conv_local":
        return ConvLocalForecaster(pred_len)
    if name == "patch_local":
        return PatchLocalForecaster(seq_len, pred_len)
    if name == "patch_flat":
        return PatchFlatForecaster(seq_len, pred_len)
    if name == "ts_dlinear":
        return TSDLinearForecaster(seq_len, pred_len)
    if name == "ts_patchtst":
        return TSPatchTSTForecaster(seq_len, pred_len)
    if name in TSL_NAME_MAP:
        return TSLForecaster(TSL_NAME_MAP[name], seq_len, pred_len)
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
    generator = torch.Generator().manual_seed(args.seed + 10_000)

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


def append_rows(path, rows):
    if not rows:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exists = out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "time", "task", "model", "run_type", "train_perturbation",
                "test_perturbation", "mse", "sign_acc",
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["coordinate", "local_order"], default="coordinate")
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--pred_len", type=int, default=48)
    parser.add_argument("--train_samples", type=int, default=6000)
    parser.add_argument("--test_samples", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--noise_std", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--models", default="linear,mlp,patch_flat,patch_local,conv_local")
    parser.add_argument("--cases", default="none,fixed_shuffle,sample_shuffle,test_fixed")
    parser.add_argument("--output", default="results/order_sensitivity/synthetic_profile_supervised.csv")
    parser.add_argument("--continue_on_error", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = make_dataset(args.task, args.train_samples, args.seq_len, args.pred_len, args.noise_std, args.seed)
    test_data = make_dataset(args.task, args.test_samples, args.seq_len, args.pred_len, args.noise_std, args.seed + 1)
    permutation = torch.randperm(args.seq_len, generator=torch.Generator().manual_seed(args.seed + 2))

    case_defs = {
        "none": ("train_all", "none", "none"),
        "fixed_shuffle": ("train_all", "fixed_shuffle", "fixed_shuffle"),
        "sample_shuffle": ("train_all", "sample_shuffle", "sample_shuffle"),
        "test_fixed": ("test_time", "none", "fixed_shuffle"),
        "test_reverse": ("test_time", "none", "reverse"),
    }
    rows = []
    for model_name in [name for name in args.models.split(",") if name]:
        for case in [name for name in args.cases.split(",") if name]:
            run_type, train_mode, test_mode = case_defs[case]
            try:
                mse, sign_acc = train_case(
                    args, model_name, train_mode, test_mode, train_data, test_data, permutation, device
                )
            except Exception as exc:
                if not args.continue_on_error:
                    raise
                row = {
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "task": args.task,
                    "model": model_name,
                    "run_type": run_type,
                    "train_perturbation": train_mode,
                    "test_perturbation": test_mode,
                    "mse": "ERROR",
                    "sign_acc": str(exc),
                }
                rows.append(row)
                append_rows(args.output, [row])
                print(f"{args.task:12s} {model_name:12s} {case:14s} ERROR: {exc}")
                continue
            row = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "task": args.task,
                "model": model_name,
                "run_type": run_type,
                "train_perturbation": train_mode,
                "test_perturbation": test_mode,
                "mse": mse,
                "sign_acc": sign_acc,
            }
            rows.append(row)
            print(
                f"{args.task:12s} {model_name:12s} {case:14s} "
                f"mse={mse:.6f} sign_acc={sign_acc:.3f}"
            )
            append_rows(args.output, [row])

    print(f"[summary] {args.output}")


if __name__ == "__main__":
    main()
