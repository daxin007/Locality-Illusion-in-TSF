import argparse
import csv
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def parse_metrics(output):
    matches = re.findall(r"mse:([0-9.eE+-]+), mae:([0-9.eE+-]+)", output)
    if not matches:
        return None, None
    mse, mae = matches[-1]
    return float(mse), float(mae)


def base_command(args, is_training, des):
    cmd = [
        sys.executable, "-u", "run.py",
        "--task_name", "long_term_forecast",
        "--is_training", str(is_training),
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
        "--d_layers", str(args.d_layers),
        "--factor", str(args.factor),
        "--enc_in", str(args.enc_in),
        "--dec_in", str(args.dec_in),
        "--c_out", str(args.c_out),
        "--des", des,
        "--itr", "1",
        "--batch_size", str(args.batch_size),
        "--train_epochs", str(args.train_epochs),
        "--patience", str(args.patience),
        "--learning_rate", str(args.learning_rate),
        "--dropout", str(args.dropout),
        "--num_workers", "0",
        "--max_train_batches", str(args.max_train_batches),
        "--max_eval_batches", str(args.max_eval_batches),
        "--history_perturb_block_size", str(args.history_perturb_block_size),
        "--no_use_gpu",
    ]

    cmd += [
        "--d_model", str(args.d_model),
        "--d_ff", str(args.d_ff),
        "--n_heads", str(args.n_heads),
        "--moving_avg", str(args.moving_avg),
        "--top_k", str(args.top_k),
        "--num_kernels", str(args.num_kernels),
        "--patch_len", str(args.patch_len),
        "--seg_len", str(args.seg_len),
        "--channel_independence", str(args.channel_independence),
        "--decomp_method", args.decomp_method,
        "--use_norm", str(args.use_norm),
    ]
    if args.down_sampling_method:
        cmd += [
            "--down_sampling_layers", str(args.down_sampling_layers),
            "--down_sampling_method", args.down_sampling_method,
            "--down_sampling_window", str(args.down_sampling_window),
        ]
    return cmd


def run_case(args, case, cmd):
    log_dir = Path(args.output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[case] {case}")
    print(" ".join(cmd))
    log_path = log_dir / f"{case}.log"
    try:
        proc = subprocess.run(
            cmd,
            cwd=args.repo_root,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=args.timeout_sec if args.timeout_sec > 0 else None,
        )
    except subprocess.TimeoutExpired as exc:
        log_path.write_text(exc.stdout or "", encoding="utf-8")
        raise RuntimeError(f"{case} timed out after {args.timeout_sec}s. See {log_path}") from exc
    log_path.write_text(proc.stdout, encoding="utf-8")
    mse, mae = parse_metrics(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f"{case} failed with code {proc.returncode}. See {log_path}")
    if mse is None:
        raise RuntimeError(f"{case} did not produce final mse/mae. See {log_path}")
    print(f"[result] {case}: mse={mse:.6f}, mae={mae:.6f}")
    return mse, mae, log_path


def append_summary(args, rows):
    if not rows:
        return
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "summary.csv"
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "time", "model", "data", "model_id", "run_type",
                "train_perturbation", "test_perturbation", "mse", "mae", "log",
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
    print(f"\n[summary] {path}")


def append_failure(args, row):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "failures.csv"
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "time", "model", "data", "model_id", "run_type",
                "train_perturbation", "test_perturbation", "error",
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    print(f"\n[failure] {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", default=".")
    parser.add_argument("--output_dir", default="results/order_sensitivity")
    parser.add_argument("--model", default="DLinear")
    parser.add_argument("--data", default="ETTh1")
    parser.add_argument("--features", default="M")
    parser.add_argument("--target", default="OT")
    parser.add_argument("--root_path", default="./dataset/ETT-small/")
    parser.add_argument("--data_path", default="ETTh1.csv")
    parser.add_argument("--model_id", default="order_ETTh1_96_96")
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--label_len", type=int, default=48)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--enc_in", type=int, default=7)
    parser.add_argument("--dec_in", type=int, default=7)
    parser.add_argument("--c_out", type=int, default=7)
    parser.add_argument("--train_epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=0.0005)
    parser.add_argument("--e_layers", type=int, default=1)
    parser.add_argument("--d_layers", type=int, default=1)
    parser.add_argument("--factor", type=int, default=3)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--d_ff", type=int, default=64)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--moving_avg", type=int, default=25)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--num_kernels", type=int, default=6)
    parser.add_argument("--patch_len", type=int, default=16)
    parser.add_argument("--seg_len", type=int, default=24)
    parser.add_argument("--decomp_method", default="moving_avg")
    parser.add_argument("--use_norm", type=int, default=1)
    parser.add_argument("--down_sampling_layers", type=int, default=2)
    parser.add_argument("--down_sampling_method", default="avg")
    parser.add_argument("--down_sampling_window", type=int, default=2)
    parser.add_argument("--channel_independence", type=int, default=1)
    parser.add_argument("--history_perturb_block_size", type=int, default=16)
    parser.add_argument("--max_train_batches", type=int, default=40)
    parser.add_argument("--max_eval_batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--train_modes", default="none,fixed_shuffle,sample_shuffle,sort_asc")
    parser.add_argument("--eval_modes", default="none,fixed_shuffle,sample_shuffle,reverse,block_shuffle,sort_asc")
    parser.add_argument("--skip_train_adaptation", action="store_true")
    parser.add_argument("--skip_test_time", action="store_true")
    parser.add_argument("--continue_on_error", action="store_true")
    parser.add_argument("--timeout_sec", type=int, default=0)
    args = parser.parse_args()

    now = datetime.now().isoformat(timespec="seconds")
    clean_des = f"order_{args.model}_clean"

    if not args.skip_train_adaptation:
        train_modes = [mode for mode in args.train_modes.split(",") if mode]
        for mode in train_modes:
            des = clean_des if mode == "none" else f"order_{args.model}_{mode}_all"
            cmd = base_command(args, is_training=1, des=des)
            cmd += [
                "--history_perturbation", mode,
                "--history_perturb_split", "all",
                "--history_perturb_target", "x",
                "--history_perturb_seed", str(args.seed),
            ]
            case = f"{args.model}_train_all_{mode}"
            row = {
                "time": now,
                "model": args.model,
                "data": args.data,
                "model_id": args.model_id,
                "run_type": "train_all",
                "train_perturbation": mode,
                "test_perturbation": mode,
            }
            try:
                mse, mae, log_path = run_case(args, case, cmd)
                row.update({"mse": mse, "mae": mae, "log": str(log_path)})
                append_summary(args, [row])
            except RuntimeError as exc:
                append_failure(args, {
                    **row,
                    "error": str(exc),
                })
                if not args.continue_on_error:
                    raise

    if not args.skip_test_time:
        eval_modes = [mode for mode in args.eval_modes.split(",") if mode]
        for mode in eval_modes:
            cmd = base_command(args, is_training=0, des=clean_des)
            cmd += [
                "--history_perturbation", mode,
                "--history_perturb_split", "test",
                "--history_perturb_target", "x",
                "--history_perturb_seed", str(args.seed),
            ]
            case = f"{args.model}_clean_model_test_{mode}"
            row = {
                "time": now,
                "model": args.model,
                "data": args.data,
                "model_id": args.model_id,
                "run_type": "test_time",
                "train_perturbation": "none",
                "test_perturbation": mode,
            }
            try:
                mse, mae, log_path = run_case(args, case, cmd)
                row.update({"mse": mse, "mae": mae, "log": str(log_path)})
                append_summary(args, [row])
            except RuntimeError as exc:
                append_failure(args, {
                    **row,
                    "error": str(exc),
                })
                if not args.continue_on_error:
                    raise


if __name__ == "__main__":
    main()
