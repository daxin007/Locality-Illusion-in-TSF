# Supplementary Code: The Locality Illusion in Long-Term Time Series Forecasting

## Overview

This repository contains the implementation of the Temporal Locality Decoupling framework 
for diagnosing the role of chronological adjacency in long-term time series forecasting (LTSF).

## Structure

- `run.py` — Main entry point for all experiments
- `exp/` — Experiment classes (training, evaluation, perturbation logic)
  - `exp_long_term_forecasting.py` — Core implementation of history perturbation interventions
- `models/` — Model implementations (PatchTST, DLinear, SCINet, FEDformer, GPT4TS, etc.)
- `data_provider/` — Data loading and preprocessing
- `layers/` — Neural network layer components
- `utils/` — Utility functions (metrics, tools, augmentation)
- `scripts/order_sensitivity/` — Experiment runner scripts
  - `run_ltsf_fixed_shuffle_matrix.py` — Main LTSF experiments (7 datasets × 7 models × 4 horizons)
  - `run_experiments_GH.py` — Block size sensitivity and extended model experiments
  - `run_local_motif_supervised.py` — Synthetic local-motif control experiments
  - `run_no_local_adjacency_examples.py` — No-local-adjacency counterexample experiments
  - `run_value_ablation.py` — Value-based ablation experiments

## Key Features

### History Perturbation Interventions
The framework implements five intervention schemes in `exp/exp_long_term_forecasting.py`:
1. **Fixed shuffle** — Single permutation applied consistently across all samples
2. **Sample shuffle** — Independent permutation per sample
3. **Block shuffle** — Block-level position permutation (preserves intra-block order)
4. **Within-block shuffle** — Intra-block permutation (preserves block positions)
5. **Train-test schema mismatch** — Train on clean, test on shuffled

### Models Evaluated
- PatchTST, DLinear, SCINet, iTransformer, TimeMixer, MICN, PAttn
- Extended: FEDformer (frequency-domain), GPT4TS (LLM-based)

## Requirements

See `requirements.txt` for the full dependency list. Key dependencies:
- PyTorch >= 2.0.0
- transformers >= 4.37.0 (for GPT4TS)
- numpy, pandas, scikit-learn
