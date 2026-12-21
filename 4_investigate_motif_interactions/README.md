# 4_investigate_motif_interactions

## Overview
Evaluates pairwise motif spacing and orientation cooperativity (additive, distance-dependent, and distance-independent) using the trained DeepSTARR model across all pairs of important motifs.

## Inputs
- Trained model weights: `../2_train_models/output/deepstarr_rep5/Model_deepstarr_rep5.{json,h5}`
- Important motifs TSV: `../3_investigate_motifs/GIA/output/important_motifs_2il.tsv`

## Usage
TODO: OCT4::SOX2 style analysis needs to be added.
```bash
cd 4_investigate_motif_interactions
bash perform_motif_interaction_analysis.sh
```

The underlying script (`scripts/1_identify_motif_interactions_with_checkpoint_multijob.py`) also accepts `--workers`, `--threads-per-worker`, and `--no-pair-plots`.

## Outputs
- `output/data/motif_per_residue{,_ctrl,_normalized}.tsv`: per-distance cooperativity curves
- `output/data/motif_interaction_summary_table_3_types.tsv`: classified interaction types and directionality
- `output/figures/`: summary barplots and `combined/` per-pair orientation comparison SVGs

## Notes
- Checkpoints progress automatically to `output/motif_interaction_checkpoint.json` and resumes if interrupted.
