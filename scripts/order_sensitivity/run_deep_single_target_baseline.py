import argparse
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


def parse_horizons(text, pred_len):
    if text == "all":
        return list(range(pred_len))
    horizons = []
    for item in text.split(","):
        if not item:
            continue
        value = int(item)
        if value < 0:
            value = pred_len + value
        horizons.append(value)
    return horizons


def setting_name(args):
    return "{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}".format(
        "long_term_forecast",
        args.model_id,
        args.model,
        args.data,
        args.features,
        args.seq_len,
        args.label_len,
        args.pred_len,
        args.d_model,
        args.n_heads,
        args.e_layers,
        1,
        args.d_ff,
        2,
        4,
        3,
        "timeF",
        True,
        args.des,
        0,
    )


def metric(pred, true):
    return float(np.mean((pred - true) ** 2)), float(np.mean(np.abs(pred - true)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", default=".")
    parser.add_argument("--output", default="results/order_sensitivity/deep_single_target_summary.csv")
    parser.add_argument("--model", choices=["DLinear", "PatchTST", "iTransformer"], default="DLinear")
    parser.add_argument("--data", default="ETTm1")
    parser.add_argument("--root_path", default="./dataset/ETT-small/")
    parser.add_argument("--data_path", default="ETTm1.csv")
    parser.add_argument("--target", default="OT")
    parser.add_argument("--features", choices=["S", "MS"], default="S")
    parser.add_argument("--enc_in", type=int, default=1)
    parser.add_argument("--dec_in", type=int, default=1)
    parser.add_argument("--c_out", type=int, default=1)
    parser.add_argument("--model_id", default="ETTm1_single_target")
    parser.add_argument("--des", default="single_target")
    parser.add_argument("--seq_len", type=int, default=192)
    parser.add_argument("--label_len", type=int, default=48)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--horizons", default="95")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--train_epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--max_train_batches", type=int, default=40)
    parser.add_argument("--max_eval_batches", type=int, default=20)
    parser.add_argument("--e_layers", type=int, default=1)
    parser.add_argument("--d_model", type=int, default=32)
    parser.add_argument("--d_ff", type=int, default=32)
    parser.add_argument("--n_heads", type=int, default=4)
    args = parser.parse_args()

    cmd = [
        sys.executable, "-u", "run.py",
        "--task_name", "long_term_forecast",
        "--is_training", "1",
        "--root_path", args.root_path,
        "--data_path", args.data_path,
        "--model_id", args.model_id,
        "--model", args.model,
        "--data", args.data,
        "--features", args.features,
        "--target", args.target,
        "--seq_len", str(args.seq_len),
        "--label_len", str(args.label_len),
        "--pred_len", str(args.pred_len),
        "--e_layers", str(args.e_layers),
        "--d_layers", "1",
        "--factor", "3",
        "--enc_in", str(args.enc_in),
        "--dec_in", str(args.dec_in),
        "--c_out", str(args.c_out),
        "--des", args.des,
        "--itr", "1",
        "--batch_size", str(args.batch_size),
        "--train_epochs", str(args.train_epochs),
        "--patience", str(args.patience),
        "--learning_rate", str(args.learning_rate),
        "--num_workers", "0",
        "--max_train_batches", str(args.max_train_batches),
        "--max_eval_batches", str(args.max_eval_batches),
        "--d_model", str(args.d_model),
        "--d_ff", str(args.d_ff),
        "--n_heads", str(args.n_heads),
        "--no_use_gpu",
    ]
    print(" ".join(cmd))
    proc = subprocess.run(cmd, cwd=args.repo_root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log_dir = Path(args.repo_root) / "results/order_sensitivity/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{args.model_id}_{args.model}_{args.des}.log"
    log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"deep run failed with code {proc.returncode}. See {log_path}")

    setting = setting_name(args)
    result_dir = Path(args.repo_root) / "results" / setting
    pred = np.load(result_dir / "pred.npy")
    true = np.load(result_dir / "true.npy")
    full_mse, full_mae = metric(pred, true)
    horizons = parse_horizons(args.horizons, args.pred_len)
    h_pred = pred[:, horizons, :]
    h_true = true[:, horizons, :]
    horizon_mse, horizon_mae = metric(h_pred, h_true)
    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "data": args.data,
        "data_path": args.data_path,
        "target": args.target,
        "features": args.features,
        "enc_in": args.enc_in,
        "dec_in": args.dec_in,
        "c_out": args.c_out,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "horizons": args.horizons,
        "max_train_batches": args.max_train_batches,
        "max_eval_batches": args.max_eval_batches,
        "full_mse": full_mse,
        "full_mae": full_mae,
        "horizon_mse": horizon_mse,
        "horizon_mae": horizon_mae,
        "setting": setting,
        "log": str(log_path),
    }
    print(row)

    out_path = Path(args.repo_root) / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exists = out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
