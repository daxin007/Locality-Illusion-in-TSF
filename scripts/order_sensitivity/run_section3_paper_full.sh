#!/usr/bin/env bash
set -euo pipefail

python scripts/order_sensitivity/run_ltsf_fixed_shuffle_matrix.py \
  --datasets ETTh1,ETTh2,ETTm1,ETTm2,ECL,Traffic,Weather \
  --models DLinear,PatchTST,iTransformer,TimeMixer,MICN,SCINet,PAttn \
  --pred_lens 96,192,336,720 \
  --seq_len 96 \
  --label_len 48 \
  --train_epochs 10 \
  --patience 3 \
  --train_modes none,fixed_shuffle,sample_shuffle,block_permute,within_block_shuffle \
  --test_modes none,fixed_shuffle,sample_shuffle \
  --output_dir results/order_sensitivity/section3_fixed_shuffle_ltsf_paper \
  --model_id_prefix section3paper \
  --use_gpu \
  --gpu 0 \
  --num_workers 4 \
  --skip_done \
  --continue_on_error
