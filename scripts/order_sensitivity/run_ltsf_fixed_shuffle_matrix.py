import argparse
import csv
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd


DATASETS = {
    "ETTh1": {
        "data": "ETTh1",
        "root_path": "./dataset/ETT-small/",
        "data_path": "ETTh1.csv",
        "features": "M",
        "target": "OT",
        "freq": "h",
        "enc_in": 7,
    },
    "ETTh2": {
        "data": "ETTh2",
        "root_path": "./dataset/ETT-small/",
        "data_path": "ETTh2.csv",
        "features": "M",
        "target": "OT",
        "freq": "h",
        "enc_in": 7,
    },
    "ETTm1": {
        "data": "ETTm1",
        "root_path": "./dataset/ETT-small/",
        "data_path": "ETTm1.csv",
        "features": "M",
        "target": "OT",
        "freq": "t",
        "enc_in": 7,
    },
    "ETTm2": {
        "data": "ETTm2",
        "root_path": "./dataset/ETT-small/",
        "data_path": "ETTm2.csv",
        "features": "M",
        "target": "OT",
        "freq": "t",
        "enc_in": 7,
    },
    "ECL": {
        "data": "custom",
        "root_path": "./dataset/electricity/",
        "data_path": "electricity.csv",
        "features": "M",
        "target": "OT",
        "freq": "h",
        "enc_in": 321,
    },
    "Weather": {
        "data": "custom",
        "root_path": "./dataset/weather/",
        "data_path": "weather.csv",
        "features": "M",
        "target": "OT",
        # MICN uses TimeFeatureEmbedding, whose freq map follows the repo's
        # coarse aliases. Use minutely time features for the 10-minute data.
        "freq": "t",
        "enc_in": 21,
    },
    "Traffic": {
        "data": "custom",
        "root_path": "./dataset/traffic/",
        "data_path": "traffic.csv",
        "features": "M",
        "target": "OT",
        "freq": "h",
        "enc_in": 862,
    },
}


LOCALITY_TAGS = {
    "DLinear": "linear_decomp",
    "PatchTST": "patch_transformer",
    "iTransformer": "inverted_attention",
    "TimeMixer": "multiscale_mlp",
    "TimesNet": "periodic_2d_conv",
    "MICN": "multiscale_conv",
    "SCINet": "hierarchical_conv",
    "PAttn": "patch_attention",
    "FEDformer": "frequency_domain",
    "TimesFM": "foundation_model",
}


def parse_metrics(output):
    matches = re.findall(r"mse:([0-9.eE+-]+), mae:([0-9.eE+-]+)", output)
    if not matches:
        return None, None
    mse, mae = matches[-1]
    return float(mse), float(mae)


def model_defaults(model, dataset_name, pred_len):
    cfg = {
        "e_layers": 2,
        "d_layers": 1,
        "d_model": 512,
        "d_ff": 512,
        "n_heads": 8,
        "factor": 3,
        "dropout": 0.1,
        "learning_rate": 1e-4,
        "moving_avg": 25,
        "top_k": 5,
        "num_kernels": 6,
        "patch_len": 16,
        "seg_len": 24,
        "decomp_method": "moving_avg",
        "use_norm": 1,
        "down_sampling_layers": 0,
        "down_sampling_method": None,
        "down_sampling_window": 2,
        "channel_independence": 1,
        "label_len": None,
        "batch_size": None,
    }

    if dataset_name.startswith("ETT"):
        cfg.update({"d_model": 512, "d_ff": 512, "batch_size": 32})
    elif dataset_name == "ECL":
        cfg.update({"d_model": 512, "d_ff": 512, "batch_size": 16})
    elif dataset_name == "Traffic":
        cfg.update({"d_model": 512, "d_ff": 512, "batch_size": 8})
    elif dataset_name == "Weather":
        cfg.update({"d_model": 512, "d_ff": 512, "batch_size": 64})

    if model == "DLinear":
        cfg.update({"learning_rate": 1e-4})
    elif model == "PatchTST":
        cfg.update({"e_layers": 1, "patch_len": 16, "learning_rate": 1e-4})
        if dataset_name.startswith("ETT"):
            cfg["n_heads"] = 2 if pred_len == 96 else 8 if pred_len < 720 else 16
        if dataset_name == "Traffic":
            cfg["batch_size"] = 4
    elif model == "iTransformer":
        cfg.update({"learning_rate": 5e-4})
        if dataset_name.startswith("ETT"):
            cfg.update({"e_layers": 2, "d_model": 128, "d_ff": 128})
        elif dataset_name == "Traffic":
            cfg.update({"e_layers": 4, "learning_rate": 1e-3, "batch_size": 8})
        else:
            cfg.update({"e_layers": 3, "d_model": 512, "d_ff": 512})
    elif model == "TimeMixer":
        cfg.update({
            "learning_rate": 1e-2,
            "label_len": 0,
            "down_sampling_layers": 3,
            "down_sampling_method": "avg",
            "down_sampling_window": 2,
        })
        if dataset_name == "Traffic":
            cfg.update({"e_layers": 3, "d_model": 32, "d_ff": 64, "batch_size": 8})
        elif dataset_name == "ECL":
            cfg.update({"e_layers": 3, "d_model": 16, "d_ff": 32, "batch_size": 32})
        else:
            cfg.update({"e_layers": 2 if dataset_name.startswith("ETT") else 3,
                        "d_model": 16, "d_ff": 32,
                        "batch_size": 128 if dataset_name in ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather"] else cfg["batch_size"]})
    elif model == "TimesNet":
        cfg.update({"top_k": 5, "learning_rate": 1e-4})
        if dataset_name.startswith("ETT"):
            cfg.update({"d_model": 16, "d_ff": 32})
        elif dataset_name == "ECL":
            cfg.update({"d_model": 256, "d_ff": 512})
        elif dataset_name == "Weather":
            cfg.update({"d_model": 32, "d_ff": 32, "batch_size": 64})
        elif dataset_name == "Traffic":
            cfg.update({"d_model": 512, "d_ff": 512, "batch_size": 4})
    elif model == "MICN":
        cfg.update({"e_layers": 2, "d_layers": 1, "label_len": 96, "top_k": 5, "learning_rate": 1e-4})
        if dataset_name == "ECL":
            cfg.update({"d_model": 256, "d_ff": 512, "batch_size": 16})
        elif dataset_name == "Weather":
            cfg.update({"d_model": 32, "d_ff": 32, "batch_size": 64})
        elif dataset_name == "Traffic":
            cfg.update({"d_model": 512, "d_ff": 512, "batch_size": 4})
    elif model == "SCINet":
        cfg.update({"d_layers": 1, "d_model": 128, "d_ff": 128, "n_heads": 4, "learning_rate": 5e-4})
        if dataset_name in ["ECL", "Traffic"]:
            cfg["batch_size"] = 8
    elif model == "PAttn":
        cfg.update({"d_model": 512, "d_ff": 512, "factor": 3, "learning_rate": 1e-4})
        cfg["n_heads"] = 2 if pred_len == 96 else 8 if pred_len < 720 else 16
        if dataset_name == "Traffic":
            cfg["batch_size"] = 4
        elif dataset_name == "ECL":
            cfg["batch_size"] = 16
    elif model == "FEDformer":
        cfg.update({"e_layers": 2, "d_layers": 1, "d_model": 512, "d_ff": 2048,
                     "n_heads": 8, "learning_rate": 1e-4, "moving_avg": 25,
                     "label_len": 48})
        if dataset_name.startswith("ETT"):
            cfg["batch_size"] = 32
        elif dataset_name == "ECL":
            cfg["batch_size"] = 16
        elif dataset_name == "Weather":
            cfg["batch_size"] = 64

    return cfg


def build_command(args, dataset_name, model, pred_len, is_training, des, perturbation, split):
    ds = DATASETS[dataset_name]
    cfg = model_defaults(model, dataset_name, pred_len)
    model_id = f"{args.model_id_prefix}_{dataset_name}_{model}_{args.seq_len}_{pred_len}"
    enc_in = ds["enc_in"]
    label_len = cfg["label_len"] if cfg["label_len"] is not None else args.label_len
    batch_size = cfg["batch_size"] if args.batch_size <= 0 else args.batch_size

    cmd = [
        sys.executable,
        "-u",
        "run.py",
        "--task_name",
        "long_term_forecast",
        "--is_training",
        str(is_training),
        "--model_id",
        model_id,
        "--model",
        model,
        "--data",
        ds["data"],
        "--root_path",
        ds["root_path"],
        "--data_path",
        ds["data_path"],
        "--features",
        ds["features"],
        "--target",
        ds["target"],
        "--freq",
        ds["freq"],
        "--seq_len",
        str(args.seq_len),
        "--label_len",
        str(label_len),
        "--pred_len",
        str(pred_len),
        "--enc_in",
        str(enc_in),
        "--dec_in",
        str(enc_in),
        "--c_out",
        str(enc_in),
        "--e_layers",
        str(cfg["e_layers"]),
        "--d_layers",
        str(cfg["d_layers"]),
        "--d_model",
        str(cfg["d_model"]),
        "--d_ff",
        str(cfg["d_ff"]),
        "--n_heads",
        str(cfg["n_heads"]),
        "--factor",
        str(cfg["factor"]),
        "--dropout",
        str(cfg["dropout"]),
        "--moving_avg",
        str(cfg["moving_avg"]),
        "--top_k",
        str(cfg["top_k"]),
        "--num_kernels",
        str(cfg["num_kernels"]),
        "--patch_len",
        str(cfg["patch_len"]),
        "--seg_len",
        str(cfg["seg_len"]),
        "--decomp_method",
        cfg["decomp_method"],
        "--use_norm",
        str(cfg["use_norm"]),
        "--channel_independence",
        str(cfg["channel_independence"]),
        "--batch_size",
        str(batch_size),
        "--train_epochs",
        str(args.train_epochs),
        "--patience",
        str(args.patience),
        "--learning_rate",
        str(cfg["learning_rate"]),
        "--des",
        des,
        "--itr",
        "1",
        "--num_workers",
        str(args.num_workers),
        "--history_perturbation",
        perturbation,
        "--history_perturb_split",
        split,
        "--history_perturb_target",
        "x",
        "--history_perturb_seed",
        str(args.seed),
        "--history_perturb_block_size",
        str(args.block_size),
    ]
    if args.use_gpu:
        cmd += ["--use_gpu", "--gpu", str(args.gpu)]
    else:
        cmd += ["--no_use_gpu"]
    if args.use_amp:
        cmd += ["--use_amp"]
    if args.max_train_batches > 0:
        cmd += ["--max_train_batches", str(args.max_train_batches)]
    if args.max_eval_batches > 0:
        cmd += ["--max_eval_batches", str(args.max_eval_batches)]
    if cfg["down_sampling_method"]:
        cmd += [
            "--down_sampling_layers",
            str(cfg["down_sampling_layers"]),
            "--down_sampling_method",
            cfg["down_sampling_method"],
            "--down_sampling_window",
            str(cfg["down_sampling_window"]),
        ]
    return cmd, model_id


def run_case(args, case_name, cmd):
    log_dir = Path(args.output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{case_name}.log"
    print(f"\n[case] {case_name}")
    print(" ".join(cmd))
    try:
        proc = subprocess.run(
            cmd,
            cwd=args.repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=args.timeout_sec if args.timeout_sec > 0 else None,
        )
    except subprocess.TimeoutExpired as exc:
        log_path.write_text(exc.stdout or "", encoding="utf-8")
        raise RuntimeError(f"timeout after {args.timeout_sec}s; see {log_path}") from exc
    log_path.write_text(proc.stdout, encoding="utf-8")
    mse, mae = parse_metrics(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f"failed with code {proc.returncode}; see {log_path}")
    if mse is None:
        raise RuntimeError(f"metrics not found; see {log_path}")
    print(f"[result] {case_name}: mse={mse:.6f}, mae={mae:.6f}")
    return mse, mae, log_path


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def existing_keys(path):
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    keys = set()
    for _, row in df.iterrows():
        keys.add((
            str(row["dataset"]),
            str(row["model"]),
            int(row["seq_len"]),
            int(row["pred_len"]),
            str(row["run_type"]),
            str(row["train_perturbation"]),
            str(row["test_perturbation"]),
        ))
    return keys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", default=".")
    parser.add_argument("--output_dir", default="results/order_sensitivity/section3_fixed_shuffle_ltsf_paper")
    parser.add_argument("--model_id_prefix", default="section3paper")
    parser.add_argument("--datasets", default="ETTh1")
    parser.add_argument("--models", default="DLinear,PatchTST,iTransformer,TimeMixer,TimesNet,MICN,SCINet,PAttn")
    parser.add_argument("--pred_lens", default="96,192,336,720")
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--label_len", type=int, default=48)
    parser.add_argument("--batch_size", type=int, default=0,
                        help="Override batch size. <=0 uses dataset/model defaults from original scripts.")
    parser.add_argument("--train_epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_eval_batches", type=int, default=0)
    parser.add_argument("--train_modes", default="none,fixed_shuffle,sample_shuffle,block_permute,within_block_shuffle")
    parser.add_argument("--test_modes", default="none,fixed_shuffle,sample_shuffle")
    parser.add_argument("--block_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--timeout_sec", type=int, default=0)
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--skip_done", action="store_true")
    parser.add_argument("--continue_on_error", action="store_true")
    args = parser.parse_args()

    datasets = [x for x in args.datasets.split(",") if x]
    models = [x for x in args.models.split(",") if x]
    pred_lens = [int(x) for x in args.pred_lens.split(",") if x]
    train_modes = [x for x in args.train_modes.split(",") if x]
    test_modes = [x for x in args.test_modes.split(",") if x]
    now = datetime.now().isoformat(timespec="seconds")

    rows = []
    failures = []
    summary_path = Path(args.output_dir) / "section3_ltsf_fixed_shuffle_matrix.csv"
    failure_path = Path(args.output_dir) / "failures.csv"
    done = existing_keys(summary_path) if args.skip_done else set()
    fields = [
        "time",
        "dataset",
        "model",
        "locality_tag",
        "seq_len",
        "pred_len",
        "run_type",
        "train_perturbation",
        "test_perturbation",
        "mse",
        "mae",
        "model_id",
        "log",
    ]

    for dataset_name in datasets:
        if dataset_name not in DATASETS:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        for pred_len in pred_lens:
            for model in models:
                clean_des = f"section3_{dataset_name}_{model}_clean"
                for mode in train_modes:
                    des = clean_des if mode == "none" else f"section3_{dataset_name}_{model}_{mode}"
                    cmd, model_id = build_command(args, dataset_name, model, pred_len, 1, des, mode, "all")
                    case = f"{dataset_name}_{model}_{pred_len}_train_all_{mode}"
                    base_row = {
                        "time": now,
                        "dataset": dataset_name,
                        "model": model,
                        "locality_tag": LOCALITY_TAGS.get(model, "unknown"),
                        "seq_len": args.seq_len,
                        "pred_len": pred_len,
                        "run_type": "train_all",
                        "train_perturbation": mode,
                        "test_perturbation": mode,
                        "model_id": model_id,
                    }
                    key = (dataset_name, model, args.seq_len, pred_len, "train_all", mode, mode)
                    if key in done:
                        print(f"[skip] {case}")
                        continue
                    try:
                        mse, mae, log_path = run_case(args, case, cmd)
                        row = {**base_row, "mse": mse, "mae": mae, "log": str(log_path)}
                        rows.append(row)
                        write_csv(summary_path, fields, [row])
                    except RuntimeError as exc:
                        failure = {**base_row, "error": str(exc)}
                        failures.append(failure)
                        write_csv(failure_path, list(failure.keys()), [failure])
                        print(f"[failure] {case}: {exc}")
                        if not args.continue_on_error:
                            raise

                for mode in test_modes:
                    cmd, model_id = build_command(args, dataset_name, model, pred_len, 0, clean_des, mode, "test")
                    case = f"{dataset_name}_{model}_{pred_len}_clean_test_{mode}"
                    base_row = {
                        "time": now,
                        "dataset": dataset_name,
                        "model": model,
                        "locality_tag": LOCALITY_TAGS.get(model, "unknown"),
                        "seq_len": args.seq_len,
                        "pred_len": pred_len,
                        "run_type": "test_time",
                        "train_perturbation": "none",
                        "test_perturbation": mode,
                        "model_id": model_id,
                    }
                    key = (dataset_name, model, args.seq_len, pred_len, "test_time", "none", mode)
                    if key in done:
                        print(f"[skip] {case}")
                        continue
                    try:
                        mse, mae, log_path = run_case(args, case, cmd)
                        row = {**base_row, "mse": mse, "mae": mae, "log": str(log_path)}
                        rows.append(row)
                        write_csv(summary_path, fields, [row])
                    except RuntimeError as exc:
                        failure = {**base_row, "error": str(exc)}
                        failures.append(failure)
                        write_csv(failure_path, list(failure.keys()), [failure])
                        print(f"[failure] {case}: {exc}")
                        if not args.continue_on_error:
                            raise

    print(f"\n[saved] {summary_path}")
    if failures:
        print(f"[failures] {failure_path}")


if __name__ == "__main__":
    main()
