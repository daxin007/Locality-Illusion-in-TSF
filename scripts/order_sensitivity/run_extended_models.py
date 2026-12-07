"""
Experiment H: Extended model coverage with FEDformer and TimesFM.

FEDformer: standard training with fixed_shuffle and sample_shuffle
TimesFM: zero-shot evaluation with perturbation applied to input

Datasets: ETTh1, ECL, Weather
Horizon: 96
"""
import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


DATASETS = ["ETTh1", "ECL", "Weather"]
MODELS = ["FEDformer", "TimesFM"]
HORIZON = 96
OUTPUT_DIR = "results/order_sensitivity/extended_models"
SEED = 2025


def parse_metrics(output):
    matches = re.findall(r"mse:([0-9.eE+-]+), mae:([0-9.eE+-]+)", output)
    if not matches:
        return None, None
    mse, mae = matches[-1]
    return float(mse), float(mae)


PYTHON_EXE = r"C:\ProgramData\anaconda3\python.exe"


def run_fedformer(args, dataset, mode):
    """Run FEDformer with the main experiment script."""
    cmd = [
        PYTHON_EXE, "-u",
        "scripts/order_sensitivity/run_ltsf_fixed_shuffle_matrix.py",
        "--repo_root", ".",
        "--output_dir", OUTPUT_DIR,
        "--model_id_prefix", "extended_models",
        "--datasets", dataset,
        "--models", "FEDformer",
        "--pred_lens", str(HORIZON),
        "--seq_len", "96",
        "--label_len", "48",
        "--train_epochs", "10",
        "--patience", "3",
        "--block_size", "16",
        "--seed", str(SEED),
        "--num_workers", "4",
        "--train_modes", mode,
        "--test_modes", "none",
        "--use_gpu", "--gpu", "0",
    ]
    print(f"\n[RUN FEDformer] dataset={dataset} mode={mode}")
    print(" ".join(cmd))
    proc = subprocess.run(cmd, cwd=args.repo_root, capture_output=True, text=True)
    print(proc.stdout[-2000:] if len(proc.stdout) > 2000 else proc.stdout)
    if proc.returncode != 0:
        print(f"[ERROR] {proc.stderr[-500:]}")
        return None, None
    return parse_metrics(proc.stdout)


def apply_fixed_shuffle(x, seed, seq_len):
    """Apply a fixed permutation to the input tensor."""
    g = torch.Generator()
    g.manual_seed(seed)
    perm = torch.randperm(seq_len, generator=g)
    return x[:, perm, :]


def apply_sample_shuffle(x, seed, seq_len):
    """Apply per-sample permutation to the input tensor."""
    batch_size = x.shape[0]
    g = torch.Generator()
    g.manual_seed(seed)
    rows = []
    for _ in range(batch_size):
        perm = torch.randperm(seq_len, generator=g)
        rows.append(x[[_], perm, :])
    return torch.cat(rows, dim=0)


def run_timesfm(args, dataset, mode):
    """Run TimesFM zero-shot with perturbation."""
    from data_provider.data_factory import data_provider
    from models.TimesFM import Model
    from utils.tools import dotdict

    # Load data
    data_config = dotdict({
        "data": "custom" if dataset in ["ECL", "Weather"] else dataset,
        "root_path": {
            "ETTh1": "./dataset/ETT-small/",
            "ECL": "./dataset/electricity/",
            "Weather": "./dataset/weather/",
        }[dataset],
        "data_path": {
            "ETTh1": "ETTh1.csv",
            "ECL": "electricity.csv",
            "Weather": "weather.csv",
        }[dataset],
        "features": "M",
        "target": "OT",
        "freq": "h" if dataset != "Weather" else "t",
        "seq_len": 96,
        "label_len": 48,
        "pred_len": HORIZON,
        "enc_in": {"ETTh1": 7, "ECL": 321, "Weather": 21}[dataset],
        "dec_in": {"ETTh1": 7, "ECL": 321, "Weather": 21}[dataset],
        "c_out": {"ETTh1": 7, "ECL": 321, "Weather": 21}[dataset],
        "batch_size": 16,
        "num_workers": 0,
        "scale": True,
        "inverse": False,
        "embed": "timeF",
        "task_name": "zero_shot_forecast",
        "model": "TimesFM",
        "use_gpu": True,
        "gpu": 0,
    })

    # Load TimesFM model
    model = Model(data_config).float()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    # Get test data
    _, test_loader = data_provider(data_config, "test")

    preds = []
    trues = []
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in test_loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)

            # Apply perturbation
            if mode == "fixed_shuffle":
                batch_x = apply_fixed_shuffle(batch_x, SEED, batch_x.shape[1])
            elif mode == "sample_shuffle":
                batch_x = apply_sample_shuffle(batch_x, SEED, batch_x.shape[1])

            dec_inp = torch.zeros_like(batch_y[:, -data_config.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :data_config.label_len, :], dec_inp], dim=1).float().to(device)

            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            outputs = outputs[:, -data_config.pred_len:, :]
            batch_y = batch_y[:, -data_config.pred_len:, :].to(device)

            preds.append(outputs.detach().cpu().numpy())
            trues.append(batch_y.detach().cpu().numpy())

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)

    mse = np.mean((preds - trues) ** 2)
    mae = np.mean(np.abs(preds - trues))
    return mse, mae


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", default=".")
    parser.add_argument("--skip_done", action="store_true")
    args = parser.parse_args()

    summary_path = Path(OUTPUT_DIR) / "extended_models.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    existing_keys = set()
    if args.skip_done and summary_path.exists():
        df = pd.read_csv(summary_path)
        for _, row in df.iterrows():
            existing_keys.add((str(row["model"]), str(row["dataset"]), str(row["mode"])))

    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            for mode in ["none", "fixed_shuffle", "sample_shuffle"]:
                key = (model, dataset, mode)
                if key in existing_keys:
                    print(f"[SKIP] {model} {dataset} {mode}")
                    continue

                print(f"\n====== {model} {dataset} {mode} ======")
                if model == "FEDformer":
                    mse, mae = run_fedformer(args, dataset, mode)
                else:  # TimesFM
                    mse, mae = run_timesfm(args, dataset, mode)

                if mse is not None:
                    rows.append({"model": model, "dataset": dataset, "mode": mode,
                                 "mse": mse, "mae": mae})
                    existing_keys.add(key)
                    print(f"  MSE={mse:.6f} MAE={mae:.6f}")

    if rows:
        fieldnames = list(rows[0].keys())
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        exists = summary_path.exists()
        with summary_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            writer.writerows(rows)
        print(f"\nResults saved to {summary_path}")


if __name__ == "__main__":
    main()