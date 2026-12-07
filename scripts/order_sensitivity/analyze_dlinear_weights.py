import argparse
from pathlib import Path

import torch


def load_state(path):
    return torch.load(path, map_location="cpu")


def pearson(a, b):
    a = a.flatten().float()
    b = b.flatten().float()
    a = a - a.mean()
    b = b - b.mean()
    denom = torch.linalg.norm(a) * torch.linalg.norm(b)
    if denom.item() == 0:
        return float("nan")
    return (a @ b / denom).item()


def mse(a, b):
    return torch.mean((a.float() - b.float()) ** 2).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", required=True, help="checkpoint.pth for clean-order DLinear")
    parser.add_argument("--shuffled", required=True, help="checkpoint.pth for fixed-shuffle DLinear")
    parser.add_argument("--seq_len", type=int, required=True)
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()

    clean = load_state(Path(args.clean))
    shuffled = load_state(Path(args.shuffled))
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    permutation = torch.randperm(args.seq_len, generator=generator)
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(args.seq_len)

    keys = ["Linear_Seasonal.weight", "Linear_Trend.weight"]
    for key in keys:
        clean_w = clean[key]
        shuffled_w = shuffled[key]

        # A model trained on x[:, permutation, :] sees original lag permutation[j] at column j.
        # Reordering columns by inverse maps fixed-shuffle columns back to original lag ids.
        restored = shuffled_w[:, inverse]

        print(f"{key}")
        print(f"  raw_corr={pearson(clean_w, shuffled_w):.6f} raw_mse={mse(clean_w, shuffled_w):.8f}")
        print(f"  restored_corr={pearson(clean_w, restored):.6f} restored_mse={mse(clean_w, restored):.8f}")


if __name__ == "__main__":
    main()
