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
        "--features", "M",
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
        "--history_perturb_kernel", str(args.kernel),
        "--history_perturb_period", str(args.period),
        "--history_perturb_fft_ratio", str(args.fft_ratio),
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


def cases(args):
    base = [
        ("none", "none", {}),
        ("mean_only", "mean_only", {}),
        ("trend_only", "trend_only", {}),
        ("remove_trend", "remove_trend", {}),
        ("residual_only", "residual_only", {}),
        ("periodic_template", "periodic_template", {}),
        ("remove_periodic", "remove_periodic", {}),
        ("fft_low_pass", "fft_low_pass", {}),
        ("fft_high_pass", "fft_high_pass", {}),
        ("phase_randomize", "phase_randomize", {}),
        ("amplitude_randomize", "amplitude_randomize", {}),
        ("noise_0.1", "gaussian_noise", {"--history_perturb_noise_std": "0.1"}),
        ("noise_0.5", "gaussian_noise", {"--history_perturb_noise_std": "0.5"}),
        ("dropout_0.25", "dropout_mean", {"--history_perturb_dropout": "0.25"}),
        ("dropout_0.5", "dropout_mean", {"--history_perturb_dropout": "0.5"}),
    ]
    selected = set(args.cases.split(",")) if args.cases else None
    for name, mode, extras in base:
        if selected is None or name in selected:
            yield name, mode, extras


def run_case(args, case_name, cmd):
    log_dir = Path(args.output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[case] {case_name}")
    print(" ".join(cmd))
    log_path = log_dir / f"{case_name}.log"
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
        raise RuntimeError(f"{case_name} timed out after {args.timeout_sec}s. See {log_path}") from exc
    log_path.write_text(proc.stdout, encoding="utf-8")
    mse, mae = parse_metrics(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f"{case_name} failed with code {proc.returncode}. See {log_path}")
    if mse is None:
        raise RuntimeError(f"{case_name} did not produce final mse/mae. See {log_path}")
    print(f"[result] {case_name}: mse={mse:.6f}, mae={mae:.6f}")
    return mse, mae, log_path


def append_rows(args, rows):
    if not rows:
        return
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "value_ablation_summary.csv"
    exists = out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["time", "model", "data", "model_id", "run_type", "case", "perturbation", "mse", "mae", "log"],
        )
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
    print(f"\n[summary] {out_path}")


def append_failure(args, row):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "value_ablation_failures.csv"
    exists = out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["time", "model", "data", "model_id", "run_type", "case", "perturbation", "error"],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    print(f"\n[failure] {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", default=".")
    parser.add_argument("--output_dir", default="results/order_sensitivity")
    parser.add_argument("--model", default="DLinear")
    parser.add_argument("--data", default="ETTh1")
    parser.add_argument("--root_path", default="./dataset/ETT-small/")
    parser.add_argument("--data_path", default="ETTh1.csv")
    parser.add_argument("--model_id", default="order_ETTh1_96_96")
    parser.add_argument("--clean_des", default=None)
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--label_len", type=int, default=48)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--enc_in", type=int, default=7)
    parser.add_argument("--dec_in", type=int, default=7)
    parser.add_argument("--c_out", type=int, default=7)
    parser.add_argument("--train_epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--e_layers", type=int, default=1)
    parser.add_argument("--d_layers", type=int, default=1)
    parser.add_argument("--factor", type=int, default=3)
    parser.add_argument("--d_model", type=int, default=32)
    parser.add_argument("--d_ff", type=int, default=32)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--moving_avg", type=int, default=25)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--num_kernels", type=int, default=6)
    parser.add_argument("--patch_len", type=int, default=16)
    parser.add_argument("--seg_len", type=int, default=24)
    parser.add_argument("--channel_independence", type=int, default=1)
    parser.add_argument("--decomp_method", default="moving_avg")
    parser.add_argument("--use_norm", type=int, default=1)
    parser.add_argument("--down_sampling_layers", type=int, default=2)
    parser.add_argument("--down_sampling_method", default="avg")
    parser.add_argument("--down_sampling_window", type=int, default=2)
    parser.add_argument("--max_train_batches", type=int, default=40)
    parser.add_argument("--max_eval_batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--kernel", type=int, default=25)
    parser.add_argument("--period", type=int, default=24)
    parser.add_argument("--fft_ratio", type=float, default=0.2)
    parser.add_argument("--run_type", default="test_time", choices=["test_time", "train_all"])
    parser.add_argument("--cases", default="", help="comma-separated case names to run")
    parser.add_argument("--continue_on_error", action="store_true")
    parser.add_argument("--timeout_sec", type=int, default=0)
    args = parser.parse_args()

    clean_des = args.clean_des or f"order_{args.model}_clean"
    now = datetime.now().isoformat(timespec="seconds")

    for name, mode, extras in cases(args):
        if args.run_type == "test_time":
            des = clean_des
            is_training = 0
            split = "test"
        else:
            des = f"value_{args.model}_{name}_all"
            is_training = 1
            split = "all"

        cmd = base_command(args, is_training=is_training, des=des)
        cmd += [
            "--history_perturbation", mode,
            "--history_perturb_split", split,
            "--history_perturb_target", "x",
            "--history_perturb_seed", str(args.seed),
        ]
        for key, value in extras.items():
            cmd += [key, value]

        case_name = f"{args.model}_{args.run_type}_{name}"
        row = {
            "time": now,
            "model": args.model,
            "data": args.data,
            "model_id": args.model_id,
            "run_type": args.run_type,
            "case": name,
            "perturbation": mode,
        }
        try:
            mse, mae, log_path = run_case(args, case_name, cmd)
            row.update({"mse": mse, "mae": mae, "log": str(log_path)})
            append_rows(args, [row])
        except RuntimeError as exc:
            append_failure(args, {
                **row,
                "error": str(exc),
            })
            if not args.continue_on_error:
                raise


if __name__ == "__main__":
    main()
