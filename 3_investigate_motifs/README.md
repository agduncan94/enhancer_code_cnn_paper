# 3_investigate_motifs

## Overview
Investigates motifs learned by the DeepSTARR model using four complementary analyses:
- **Global Importance Analysis (`GIA/`)**: Inserts JASPAR consensus motifs (and scrambled controls) into random background sequences to quantify motif effect sizes.
- **TF-MoDISco (`tf_modisco/`)**: Computes DeepExplainer SHAP scores on 2iL/SL peaks and discovers de novo motifs with `modisco-lite`.
- **Motif Occurrence (`motif_occurrence/`)**: Scans peaks and size-matched genomic negatives with `lightmotif` and compares enrichment (log2 odds ratio) against GIA effect size.
- **Pluripotent TF Overlap (`tf_overlap/`)**: Counts binary overlaps between STARR-seq peaks and pluripotent TF ChIP-seq BED files.

## Inputs
- Trained model weights: `../2_train_models/output/deepstarr_rep5/Model_deepstarr_rep5.{json,h5}`
- Reference genome and JASPAR 2022 motif files under `../input/common/`
- Peak `.narrowPeak` and `.fa` files under `../input/{2il,sl}/peaks/`

## Usage
Change into each subfolder before running:

```bash
# 1. Global Importance Analysis
cd GIA
bash perform_gia.sh

# 2. Motif Occurrence (uses GIA output/motif_effect_size.tsv)
cd ../motif_occurrence
bash scan_files_for_motif_matches.sh

# 3. Pluripotent TF Overlap
cd ../tf_overlap
bash check_overlap.sh

# 4. TF-MoDISco (requires meme_env for TOMTOM report generation)
cd ../tf_modisco
bash run_tf_modisco_analysis.sh

# Optional: plot TF-MoDISco results (uses hardcoded values in 3_plot_tf_modisco_results.py)
python scripts/3_plot_tf_modisco_results.py \
  --h5 ./output/2iL_modisco_results/modisco_results_2iL_seqlets_50000.h5 \
  --jaspar-meme ../../input/common/motifs/JASPAR2022_CORE_vertebrates_non-redundant_pfms_meme.txt \
  --output-folder ./output/figures
```

## Outputs
- `GIA/output/`: `motif_effect_size.tsv`, `important_motifs_{2il,sl}.tsv`, volcano/scatter plots
- `motif_occurrence/output/`: motif match tables, log2 odds occurrence tables, occurrence vs. effect-size plots
- `tf_overlap/output/`: `overlap_counts/overlap_counts_{2il,sl}.tsv`, `figures/tf_overlap_histogram.{png,svg}`
- `tf_modisco/output/`: `{2iL,SL}_modisco_results/{2iL,SL}_{onehot,shap_scores}.npz`, `.h5` results, HTML reports, MEME PFMs, and curated summary table figure

## Notes
- `GIA` and `tf_modisco` are seeded (`--seed 42`), and dinucleotide shuffling (`0_dinucleotide_shuffle.py`) uses `--seed 1234`.
