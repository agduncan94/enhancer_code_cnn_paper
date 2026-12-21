# 2_train_models

## Overview
Trains 5 independent replicates of the DeepSTARR convolutional neural network to jointly predict 2iL and SL mouse ESC STARR-seq log2 fold-change activity from 700 bp DNA sequences.

## Inputs
- `../1_process_data/output/final_output/Sequences_{Train,Validation,Test}_with_seqs.tsv`
- `../1_process_data/output/final_output/Sequences_Test_peaks_only.tsv`

## Usage
```bash
cd 2_train_models
bash train_models.sh
```

## Outputs
```text
output/
├── model_correlation.tsv          # Train/Val/Test/Test-peaks PCCs (best val_loss epoch)
├── figures/                       # Replicate summary plots (plot_replicates.py)
└── deepstarr_rep{1..5}/
    ├── Model_deepstarr_rep*.json
    ├── Model_deepstarr_rep*.h5
    ├── Model_deepstarr_rep*_history
    └── figures/{training,val,test,test_peaks}/{png,svg}/
```

## Notes
- Each replicate is deterministically seeded (`42 + replicate`) across Python, NumPy, and TensorFlow with deterministic ops enabled when supported.
- The replicate with the best held-out test performance is selected for downstream analyses in steps 3–5.
