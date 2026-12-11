# 3_investigate_motifs
## Overview
This directory contains scripts for investigating the importance of motifs in the DeepSTARR model, including:
- Global Importance Analysis (GIA)
- TF-modisco analysis
- Motif occurrence analysis
- Overlap analysis with pluripotent TFs

Note that the scripts here are convenience scripts that use hardcoded values for file paths and parameters.

## Global Importance Analysis
Global Importance Analysis (GIA) is a method to identify important motifs in the DeepSTARR model and quantify their importance.

```bash
bash perform_gia.sh
```

The results are saved in the following directory structure:

```text
output/
├── important_motifs_2il.tsv  # Important 2iL motifs and consensus sequences
├── important_motifs_sl.tsv   # Important SL motifs and consensus sequences
├── motif_effect_size.tsv     # Effect size of each motif on DeepSTARR
├── figures/                   # GIA figures
└── fastas/                    # Background sequences used for GIA
```

## TF-modisco analysis
TF-modisco is a method to identify important motifs in the DeepSTARR model using SHAP.

```bash
bash run_tf_modisco_analysis.sh
```

```text
output/
├── 2il/                                 # Reports for 2iL peaks
├── sl/                                  # Reports for SL peaks
├── 2iL_onehot.npz
├── 2iL_shap_scores.npz
├── SL_onehot.npz
├── SL_shap_scores.npz
├── modisco_results_2iL_seqlets_50000.h5
├── modisco_results_SL_seqlets_50000.h5
├── motifs_2iL.pfm
└── motifs_SL.pfm
```

TODO
You can then visualize the peaks and their corresponding SHAP scores using the following command (note hardcoded values).
```python
python tf_modisco/3_visualize_peaks_shap.py
```

## Investigate motif occurrence
This script will scan the peaks and their size matched negatives for motif matches using the JASPAR 2022 CORE vertebrate non-redundant PFMs. The motif occurrence will then be compared to the effect of the peaks on the DeepSTARR model.

```bash
bash scan_files_for_motif_matches.sh
```

The results are saved in the following directory structure:

```text
output/
├── motif_occurrence/
│   ├── motif_occurrence_2il.tsv                # Motif occurrence in 2iL peaks and negatives
│   └── motif_occurrence_sl.tsv                 # Motif occurrence in SL peaks and negatives
├── motif_matches/
│   ├── peaks_2il_motif_matches.tsv             # Motif matches in 2iL peaks
│   ├── peaks_sl_motif_matches.tsv              # Motif matches in SL peaks
│   ├── negative_2il_motif_matches.tsv          # Motif matches in size matched negative 2iL peaks
│   └── negative_sl_motif_matches.tsv           # Motif matches in size matched
├── figures/                                    # Motif occurrence and matches figures
├── peaks_2il.motif_importance_and_log_odds.tsv # Important 2iL motifs and consensus sequences
└── peaks_sl.motif_importance_and_log_odds.tsv  # Important SL motifs and consensus sequences
```

## Overlap analysis with pluripotent TFs
```python
python 1_count_overlap_of_peaks_with_pluripotent_tfs.py
```