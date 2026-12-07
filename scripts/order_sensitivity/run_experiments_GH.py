"""
Direct experiment runner for experiments G and H.
Bypasses run_ltsf_fixed_shuffle_matrix.py wrapper, calls run.py directly.

Experiment G: Block size ablation
  ETTh1 + PatchTST + 96: block_permute & within_block_shuffle, B=8,16,32
  ECL + DLinear + 96: block_permute & within_block_shuffle, B=8,16,32
  Weather + SCINet + 96: block_permute & within_block_shuffle, B=8,16,32

Experiment H: FEDformer on ETTh1, ECL, Weather with fixed_shuffle and sample_shuffle
"""
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd


PYTHON_EXE = r"C:\ProgramData\anaconda3\python.exe"
REPO_ROOT = r"G:\Time-Series-Library"

DATASETS = {
    "ETTh1": {
        "data": "ETTh1", "root_path": "./dataset/ETT-small/",
        "data_path": "ETTh1.csv", "features": "M", "target": "OT",
        "freq": "h", "enc_in": 7,
    },
    "ECL": {
        "data": "custom", "root_path": "./dataset/electricity/",
        "data_path": "electricity.csv", "features": "M", "target": "OT",
        "freq": "h", "enc_in": 321,
    },
    "Weather": {
        "data": "custom", "root_path": "./dataset/weather/",
        "data_path": "weather.csv", "features": "M", "target": "OT",
        "freq": "t", "enc_in": 21,
    },
}

MODEL_DEFAULTS = {
    "PatchTST": {
        "ETTh1": {"e_layers": 1, "patch_len": 16, "d_model": 512, "d_ff": 512, "n_heads": 2,
                   "batch_size": 32, "learning_rate": 1e-4},
        "default": {"e_layers": 1, "patch_len": 16, "d_model": 512, "d_ff": 512,
                   "n_heads": 8, "batch_size": 32, "learning_rate": 1e-4},
    },
    "DLinear": {
        "default": {"learning_rate": 1e-4},
        "ETTh1": {"d_model": 512, "d_ff": 512, "batch_size": 32},
        "ECL": {"d_model": 512, "d_ff": 512, "batch_size": 16},
    },
    "SCINet": {
        "default": {"d_layers": 1, "d_model": 128, "d_ff": 128, "n_heads": 4,
                   "learning_rate": 5e-4},
        "ETTh1": {"d_model": 128, "d_ff": 128, "batch_size": 32},
        "ECL": {"batch_size": 8},
        "Weather": {"d_model": 128, "d_ff": 128, "batch_size": 64},
    },
    "FEDformer": {
        "default": {"e_layers": 2, "d_layers": 1, "d_model": 512, "d_ff": 2048,
                   "n_heads": 8, "learning_rate": 1e-4, "moving_avg": 25, "label_len": 48},
        "ETTh1": {"batch_size": 32},
        "ECL": {"batch_size": 16},
        "Weather": {"batch_size": 64},
    },
    "GPT4TS": {
        "default": {"e_layers": 3, "d_model": 128, "d_ff": 128, "n_heads": 8,
                   "patch_len": 16, "learning_rate": 1e-4, "label_len": 48, "batch_size": 32},
        "ETTh1": {"batch_size": 32},
    },
}

COMMON_ARGS = {
    "dropout": 0.1, "factor": 3, "moving_avg": 25, "top_k": 5,
    "num_kernels": 6, "seg_len": 24, "decomp_method": "moving_avg",
    "use_norm": 1, "channel_independence": 1,
}


def get_model_args(model, dataset_name):
    defaults = COMMON_ARGS.copy()
    model_cfg = MODEL_DEFAULTS.get(model, {})
    
    # Get dataset-specific config
    ds_cfg = {}
    if dataset_name in model_cfg:
        ds_cfg = model_cfg[dataset_name]
    elif "default" in model_cfg:
        ds_cfg = model_cfg["default"]
    
    # Base config
    base = {
        "e_layers": model_cfg.get("default", {}).get("e_layers", 2),
        "d_layers": model_cfg.get("default", {}).get("d_layers", 1),
        "d_model": model_cfg.get("default", {}).get("d_model", 512),
        "d_ff": model_cfg.get("default", {}).get("d_ff", 512),
        "n_heads": model_cfg.get("default", {}).get("n_heads", 8),
        "label_len": model_cfg.get("default", {}).get("label_len", None),
        "learning_rate": model_cfg.get("default", {}).get("learning_rate", 1e-4),
        "batch_size": model_cfg.get("default", {}).get("batch_size", 32),
        "patch_len": model_cfg.get("default", {}).get("patch_len", 16),
    }
    
    # Override with dataset-specific
    base.update(ds_cfg)
    defaults.update(base)
    return defaults


def build_run_cmd(dataset_name, model, pred_len, perturbation, block_size=16,
                   model_id_prefix="exp", des_suffix="", train_epochs=10, patience=3):
    ds = DATASETS[dataset_name]
    cfg = get_model_args(model, dataset_name)
    enc_in = ds["enc_in"]
    label_len = cfg.get("label_len") or 48
    batch_size = cfg.get("batch_size") or 32
    model_id = f"{model_id_prefix}_{dataset_name}_{model}_{96}_{pred_len}"
    des = f"{model_id_prefix}_{dataset_name}_{model}_{perturbation}" + (f"_{des_suffix}" if des_suffix else "")
    
    cmd = [
        PYTHON_EXE, "-u", "run.py",
        "--task_name", "long_term_forecast",
        "--is_training", "1",
        "--model_id", model_id,
        "--model", model,
        "--data", ds["data"],
        "--root_path", ds["root_path"],
        "--data_path", ds["data_path"],
        "--features", ds["features"],
        "--target", ds["target"],
        "--freq", ds["freq"],
        "--seq_len", "96",
        "--label_len", str(label_len),
        "--pred_len", str(pred_len),
        "--enc_in", str(enc_in),
        "--dec_in", str(enc_in),
        "--c_out", str(enc_in),
        "--e_layers", str(cfg.get("e_layers", 2)),
        "--d_layers", str(cfg.get("d_layers", 1)),
        "--d_model", str(cfg.get("d_model", 512)),
        "--d_ff", str(cfg.get("d_ff", 512)),
        "--n_heads", str(cfg.get("n_heads", 8)),
        "--factor", str(cfg.get("factor", 3)),
        "--dropout", str(cfg.get("dropout", 0.1)),
        "--moving_avg", str(cfg.get("moving_avg", 25)),
        "--top_k", str(cfg.get("top_k", 5)),
        "--num_kernels", str(cfg.get("num_kernels", 6)),
        "--patch_len", str(cfg.get("patch_len", 16)),
        "--seg_len", str(cfg.get("seg_len", 24)),
        "--decomp_method", cfg.get("decomp_method", "moving_avg"),
        "--use_norm", str(cfg.get("use_norm", 1)),
        "--channel_independence", str(cfg.get("channel_independence", 1)),
        "--batch_size", str(batch_size),
        "--train_epochs", str(train_epochs),
        "--patience", str(patience),
        "--learning_rate", str(cfg.get("learning_rate", 1e-4)),
        "--des", des,
        "--itr", "1",
        "--num_workers", "4",
        "--history_perturbation", perturbation,
        "--history_perturb_split", "all",
        "--history_perturb_target", "x",
        "--history_perturb_seed", "2025",
        "--history_perturb_block_size", str(block_size),
        "--use_gpu", "--gpu", "0",
    ]
    return cmd


def parse_metrics(output):
    matches = re.findall(r"mse:([0-9.eE+-]+), mae:([0-9.eE+-]+)", output)
    if not matches:
        return None, None
    return float(matches[-1][0]), float(matches[-1][1])


def run_one(cmd, log_dir, case_name):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{case_name}.log"
    
    print(f"\n[RUN] {case_name}")
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, 
                          encoding="utf-8", errors="replace")
    
    # Save full log
    log_path.write_text(proc.stdout, encoding="utf-8", errors="replace")
    
    if proc.returncode != 0:
        print(f"  FAILED (code={proc.returncode})")
        # Show last few lines of error
        lines = proc.stdout.strip().split("\n")
        for line in lines[-5:]:
            print(f"  > {line}")
        return None, None
    
    mse, mae = parse_metrics(proc.stdout)
    if mse is None:
        print(f"  NO METRICS FOUND")
        return None, None
    
    print(f"  MSE={mse:.6f} MAE={mae:.6f}")
    return mse, mae


def load_results(csv_path):
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)
    done = {}
    for _, row in df.iterrows():
        key = (str(row.get("dataset", "")), str(row.get("model", "")),
               int(row.get("pred_len", 0)), str(row.get("perturbation", "")),
               int(row.get("block_size", 0)))
        done[key] = (row.get("mse"), row.get("mae"))
    return done


def save_results(csv_path, fields, rows):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        import csv as csv_mod
        writer = csv_mod.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["G", "H", "both"], default="both")
    parser.add_argument("--skip_done", action="store_true")
    parser.add_argument("--output_dir", default="results/order_sensitivity")
    args = parser.parse_args()
    
    if args.experiment in ("G", "both"):
        run_experiment_G(args)
    if args.experiment in ("H", "both"):
        run_experiment_H(args)


def run_experiment_G(args):
    print("=" * 60)
    print("EXPERIMENT G: Block Size Sensitivity")
    print("=" * 60)
    
    csv_path = Path(args.output_dir) / "block_size_ablation.csv"
    fields = ["dataset", "model", "pred_len", "perturbation", "block_size", "mse", "mae"]
    done = load_results(csv_path) if args.skip_done else {}
    
    new_rows = []
    configs = [
        ("ETTh1", "PatchTST", 96),
        ("ETTh1", "DLinear", 96),
        ("ETTh1", "SCINet", 96),
    ]
    
    for dataset, model, pred_len in configs:
        # Clean baseline
        key = (dataset, model, pred_len, "none", 0)
        if key in done:
            print(f"[SKIP] {dataset} {model} clean")
        else:
            cmd = build_run_cmd(dataset, model, pred_len, "none", block_size=16,
                               model_id_prefix="block_G")
            mse, mae = run_one(cmd, Path(args.output_dir) / "block_size_logs",
                              f"{dataset}_{model}_clean")
            if mse is not None:
                new_rows.append({"dataset": dataset, "model": model, "pred_len": pred_len,
                                 "perturbation": "none", "block_size": 0, "mse": mse, "mae": mae})
                done[key] = (mse, mae)
        
        for bs in [8, 16, 32]:
            for pert in ["block_permute", "within_block_shuffle"]:
                key = (dataset, model, pred_len, pert, bs)
                if key in done:
                    print(f"[SKIP] {dataset} {model} {pert} B={bs}")
                    continue
                cmd = build_run_cmd(dataset, model, pred_len, pert, block_size=bs,
                                   model_id_prefix="block_G")
                mse, mae = run_one(cmd, Path(args.output_dir) / "block_size_logs",
                                  f"{dataset}_{model}_{pert}_B{bs}")
                if mse is not None:
                    new_rows.append({"dataset": dataset, "model": model, "pred_len": pred_len,
                                     "perturbation": pert, "block_size": bs, "mse": mse, "mae": mae})
                    done[key] = (mse, mae)
    
    if new_rows:
        save_results(csv_path, fields, new_rows)
        print(f"\nSaved {len(new_rows)} results to {csv_path}")


def run_experiment_H(args):
    print("\n" + "=" * 60)
    print("EXPERIMENT H: FEDformer Extended Coverage")
    print("=" * 60)
    
    csv_path = Path(args.output_dir) / "extended_models.csv"
    fields = ["dataset", "model", "pred_len", "perturbation", "block_size", "mse", "mae"]
    done = load_results(csv_path) if args.skip_done else {}
    
    new_rows = []
    models_to_run = ["FEDformer", "GPT4TS"]

    for model in models_to_run:
        for dataset in ["ETTh1"]:
            for pert in ["none", "fixed_shuffle", "sample_shuffle"]:
                key = (dataset, model, 96, pert, 0)
                if key in done:
                    print(f"[SKIP] {dataset} {model} {pert}")
                    continue
                cmd = build_run_cmd(dataset, model, 96, pert, model_id_prefix="extended_H")
                mse, mae = run_one(cmd, Path(args.output_dir) / "extended_logs",
                                  f"{dataset}_{model}_{pert}")
                if mse is not None:
                    new_rows.append({"dataset": dataset, "model": model, "pred_len": 96,
                                     "perturbation": pert, "block_size": 0, "mse": mse, "mae": mae})
                    done[key] = (mse, mae)
    
    if new_rows:
        save_results(csv_path, fields, new_rows)
        print(f"\nSaved {len(new_rows)} results to {csv_path}")


if __name__ == "__main__":
    main()
