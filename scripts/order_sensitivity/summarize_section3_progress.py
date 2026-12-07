import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="results/order_sensitivity/section3_fixed_shuffle_ltsf_paper")
    parser.add_argument("--datasets", default="ETTh1,ETTh2,ETTm1,ETTm2,ECL,Traffic,Weather")
    parser.add_argument("--models", default="DLinear,PatchTST,iTransformer,TimeMixer,TimesNet,MICN,SCINet,PAttn")
    parser.add_argument("--pred_lens", default="96,192,336,720")
    parser.add_argument("--train_modes", default="none,fixed_shuffle,sample_shuffle,block_permute,within_block_shuffle")
    parser.add_argument("--test_modes", default="none,fixed_shuffle,sample_shuffle")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    result_path = out_dir / "section3_ltsf_fixed_shuffle_matrix.csv"
    failure_path = out_dir / "failures.csv"

    datasets = [x for x in args.datasets.split(",") if x]
    models = [x for x in args.models.split(",") if x]
    pred_lens = [int(x) for x in args.pred_lens.split(",") if x]
    train_modes = [x for x in args.train_modes.split(",") if x]
    test_modes = [x for x in args.test_modes.split(",") if x]

    expected = len(datasets) * len(models) * len(pred_lens) * (len(train_modes) + len(test_modes))
    if result_path.exists():
        df = pd.read_csv(result_path)
        keys = ["dataset", "model", "seq_len", "pred_len", "run_type", "train_perturbation", "test_perturbation"]
        done = df.drop_duplicates(keys, keep="last")
    else:
        done = pd.DataFrame()

    n_done = len(done)
    print(f"results: {result_path}")
    print(f"completed: {n_done}/{expected} ({(100*n_done/expected if expected else 0):.2f}%)")

    if failure_path.exists():
        failures = pd.read_csv(failure_path)
        print(f"failures: {len(failures)}")
        if len(failures):
            print(failures.tail(10).to_string(index=False))
    else:
        print("failures: 0")

    if n_done:
        print("\nby dataset/model:")
        print(done.groupby(["dataset", "model"]).size().to_string())
        print("\nlatest rows:")
        print(done.tail(12).to_string(index=False))


if __name__ == "__main__":
    main()
