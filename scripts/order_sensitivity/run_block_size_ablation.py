"""
Experiment G: Block size ablation.

Configurations:
- ETTh1 + PatchTST + 96: block_permute & within_block_shuffle, B=8,16,32
- ECL + DLinear + 96: block_permute & within_block_shuffle, B=8,16,32
- Weather + SCINet + 96: block_permute & within_block_shuffle, B=8,16,32

Each configuration also needs a clean baseline (none mode).
"""
import argparse
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd


CONFIGS = [
    ("ETTh1", "PatchTST", 96),
    ("ECL", "DLinear", 96),
    ("Weather", "SCINet", 96),
]

BLOCK_SIZES = [8, 16, 32]
PERTURBATIONS = ["block_permute", "within_block_shuffle"]
OUTPUT_DIR = "results/order_sensitivity/block_size_ablation"


def parse_metrics(output):
    import re
    matches = re.findall(r"mse:([0-9.eE+-]+), mae:([0-9.eE+-]+)", output)
    if not matches:
        return None, None
    mse, mae = matches[-1]
    return float(mse), float(mae)


PYTHON_EXE = r"C:\ProgramData\anaconda3\python.exe"


def run_main_script(args, dataset, model, pred_len, mode, block_size, extra_des=""):
    """Run the main experiment script with specific parameters."""
    cmd = [
        PYTHON_EXE, "-u",
        "scripts/order_sensitivity/run_ltsf_fixed_shuffle_matrix.py",
        "--repo_root", ".",
        "--output_dir", OUTPUT_DIR,
        "--model_id_prefix", "block_ablation",
        "--datasets", dataset,
        "--models", model,
        "--pred_lens", str(pred_len),
        "--seq_len", "96",
        "--label_len", "48",
        "--train_epochs", "10",
        "--patience", "3",
        "--block_size", str(block_size),
        "--seed", "2025",
        "--num_workers", "4",
        "--train_modes", mode,
        "--test_modes", "none",
        "--use_gpu", "--gpu", "0",
    ]
    print(f"\n[RUN] {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=args.repo_root, capture_output=True, text=True)
    print(proc.stdout[-2000:] if len(proc.stdout) > 2000 else proc.stdout)
    if proc.returncode != 0:
        print(f"[ERROR] {proc.stderr[-500:]}")
        return None, None
    mse, mae = parse_metrics(proc.stdout)
    return mse, mae


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", default=".")
    parser.add_argument("--skip_done", action="store_true")
    args = parser.parse_args()

    summary_path = Path(OUTPUT_DIR) / "block_size_ablation.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    existing_keys = set()
    if args.skip_done and summary_path.exists():
        df = pd.read_csv(summary_path)
        for _, row in df.iterrows():
            existing_keys.add((str(row["dataset"]), str(row["model"]),
                               int(row["pred_len"]), str(row["perturbation"]),
                               int(row["block_size"])))

    rows = []
    for dataset, model, pred_len in CONFIGS:
        # Clean baseline
        key = (dataset, model, pred_len, "none", 0)
        if key not in existing_keys:
            print(f"\n====== Clean baseline: {dataset} {model} {pred_len} ======")
            mse, mae = run_main_script(args, dataset, model, pred_len, "none", 16)
            if mse is not None:
                rows.append({"dataset": dataset, "model": model, "pred_len": pred_len,
                             "perturbation": "none", "block_size": 0,
                             "mse": mse, "mae": mae})
                existing_keys.add(key)

        for block_size in BLOCK_SIZES:
            for pert in PERTURBATIONS:
                key = (dataset, model, pred_len, pert, block_size)
                if key in existing_keys:
                    print(f"[SKIP] {dataset} {model} {pred_len} {pert} B={block_size}")
                    continue
                print(f"\n====== {dataset} {model} {pred_len} {pert} B={block_size} ======")
                mse, mae = run_main_script(args, dataset, model, pred_len, pert, block_size)
                if mse is not None:
                    rows.append({"dataset": dataset, "model": model, "pred_len": pred_len,
                                 "perturbation": pert, "block_size": block_size,
                                 "mse": mse, "mae": mae})
                    existing_keys.add(key)

    if rows:
        write_csv(summary_path, list(rows[0].keys()), rows)
        print(f"\nResults saved to {summary_path}")


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()