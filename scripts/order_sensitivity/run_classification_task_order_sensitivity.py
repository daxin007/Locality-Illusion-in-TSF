import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_ts_file(path):
    records = []
    labels = []
    in_data = False
    with Path(path).open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if not in_data:
                if line.lower() == "@data":
                    in_data = True
                continue

            parts = line.split(":")
            label = parts[-1].strip()
            dims = []
            for part in parts[:-1]:
                values = np.fromstring(part, sep=",", dtype=np.float32)
                if values.size == 0:
                    raise RuntimeError(f"Failed to parse a dimension in {path}")
                dims.append(values)
            length = dims[0].size
            if any(dim.size != length for dim in dims):
                raise RuntimeError(f"Unequal dimension length in {path}")
            records.append(np.stack(dims, axis=-1))
            labels.append(label)

    if not records:
        raise RuntimeError(f"No records parsed from {path}")
    return np.stack(records).astype(np.float32), np.asarray(labels)


def stratified_subsample(x, y, max_samples, seed):
    if max_samples <= 0 or x.shape[0] <= max_samples:
        return x, y
    rng = np.random.default_rng(seed)
    indices = []
    classes = np.unique(y)
    base = max(1, max_samples // len(classes))
    for label in classes:
        cls_idx = np.flatnonzero(y == label)
        take = min(cls_idx.size, base)
        indices.extend(rng.choice(cls_idx, size=take, replace=False).tolist())
    remaining = max_samples - len(indices)
    if remaining > 0:
        rest = np.setdiff1d(np.arange(x.shape[0]), np.asarray(indices), assume_unique=False)
        if rest.size > 0:
            indices.extend(rng.choice(rest, size=min(remaining, rest.size), replace=False).tolist())
    indices = np.asarray(indices, dtype=np.int64)
    rng.shuffle(indices)
    return x[indices], y[indices]


def load_dataset(root, name, max_train, max_test, seed):
    train_x, train_labels = parse_ts_file(Path(root) / name / f"{name}_TRAIN.ts")
    test_x, test_labels = parse_ts_file(Path(root) / name / f"{name}_TEST.ts")
    label_values = sorted(set(train_labels.tolist()) | set(test_labels.tolist()))
    label_map = {label: i for i, label in enumerate(label_values)}
    train_y = np.asarray([label_map[x] for x in train_labels], dtype=np.int64)
    test_y = np.asarray([label_map[x] for x in test_labels], dtype=np.int64)

    train_x, train_y = stratified_subsample(train_x, train_y, max_train, seed)
    test_x, test_y = stratified_subsample(test_x, test_y, max_test, seed + 1)

    mean = train_x.mean(axis=(0, 1), keepdims=True)
    std = train_x.std(axis=(0, 1), keepdims=True)
    train_x = (train_x - mean) / (std + 1e-6)
    test_x = (test_x - mean) / (std + 1e-6)

    return (
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        TensorDataset(torch.from_numpy(test_x), torch.from_numpy(test_y)),
        train_x.shape[1],
        train_x.shape[2],
        len(label_values),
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


class MLPClassifier(nn.Module):
    def __init__(self, seq_len, channels, num_classes, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(seq_len * channels, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class ConvClassifier(nn.Module):
    def __init__(self, channels, num_classes, kernel_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, 64, kernel_size=kernel_size),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=1),
            nn.GELU(),
            nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2))


class PatchClassifier(nn.Module):
    def __init__(self, seq_len, channels, num_classes, patch_len, d_model=64):
        super().__init__()
        if seq_len < patch_len:
            raise ValueError("seq_len must be >= patch_len")
        self.patch_len = patch_len
        self.patch_proj = nn.Linear(patch_len * channels, d_model)
        self.score = nn.Sequential(nn.GELU(), nn.Linear(d_model, 1))
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.patch_len)
        patches = patches.permute(0, 1, 3, 2).flatten(start_dim=2)
        z = self.patch_proj(patches)
        weights = torch.softmax(self.score(z), dim=1)
        pooled = (z * weights).sum(dim=1)
        return self.head(pooled)


def build_model(name, seq_len, channels, num_classes):
    if name == "mlp":
        return MLPClassifier(seq_len, channels, num_classes)
    if name == "conv1":
        return ConvClassifier(channels, num_classes, kernel_size=1)
    if name == "conv8":
        return ConvClassifier(channels, num_classes, kernel_size=8)
    if name == "patch1":
        return PatchClassifier(seq_len, channels, num_classes, patch_len=1)
    if name == "patch8":
        return PatchClassifier(seq_len, channels, num_classes, patch_len=8)
    raise ValueError(name)


def evaluate(model, loader, mode, fixed_perm, block_perm, generator, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            x = perturb(x, mode, fixed_perm, block_perm, generator)
            logits = model(x)
            loss_sum += criterion(logits, y).item()
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.numel()
    return correct / total, loss_sum / total


def train_one(model, train_loader, train_mode, fixed_perm, block_perm, args, device):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    train_gen = torch.Generator(device=device).manual_seed(args.seed + 111)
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
                "channels",
                "num_classes",
                "train_mode",
                "test_mode",
                "accuracy",
                "loss",
                "seed",
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", default="dataset")
    parser.add_argument("--datasets", default="FordA,Heartbeat")
    parser.add_argument("--models", default="mlp,conv8,patch8,patch1")
    parser.add_argument("--max_train", type=int, default=1000)
    parser.add_argument("--max_test", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--block_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", default="results/order_sensitivity/classification_task_order_sensitivity.csv")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    now = datetime.now().isoformat(timespec="seconds")
    rows = []

    for dataset in [x for x in args.datasets.split(",") if x]:
        train_set, test_set, seq_len, channels, num_classes = load_dataset(
            args.root_path, dataset, args.max_train, args.max_test, args.seed
        )
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
        fixed_perm = fixed_permutation(seq_len, args.seed + 7)
        block_perm = within_block_permutation(seq_len, args.block_size, args.seed + 13)

        for model_name in [x for x in args.models.split(",") if x]:
            trained = {}
            for train_mode in ["none", "fixed_shuffle", "sample_shuffle", "within_block_shuffle"]:
                set_seed(args.seed)
                model = build_model(model_name, seq_len, channels, num_classes)
                trained[train_mode] = train_one(model, train_loader, train_mode, fixed_perm, block_perm, args, device)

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
                acc, loss = evaluate(trained[train_mode], test_loader, test_mode, fixed_perm, block_perm, eval_gen, device)
                row = {
                    "time": now,
                    "task": "classification",
                    "dataset": dataset,
                    "model": model_name,
                    "seq_len": seq_len,
                    "channels": channels,
                    "num_classes": num_classes,
                    "train_mode": train_mode,
                    "test_mode": test_mode,
                    "accuracy": acc,
                    "loss": loss,
                    "seed": args.seed,
                }
                rows.append(row)
                print(
                    f"{dataset:9s} {model_name:7s} train={train_mode:20s} "
                    f"test={test_mode:20s} acc={acc:.4f} loss={loss:.4f}"
                )

    write_rows(Path(args.output), rows)
    print(f"[saved] {args.output}")


if __name__ == "__main__":
    main()
