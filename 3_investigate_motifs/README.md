# 3_investigate_motifs
## Overview
This directory contains scripts for investigating the importance of motifs in the DeepSTARR model, including:
- Global Importance Analysis (GIA)
- TF-modisco analysis
- Motif occurrence analysis
- Overlap analysis with pluripotent TFs

Note that the scripts here are convenience scripts that use hardcoded values for file paths and parameters.

For each script, `cd` into the appropriate directory before running.

## Global Importance Analysis
Global Importance Analysis (GIA) is a method to identify important motifs in the DeepSTARR model and quantify their importance.

```bash
bash perform_gia.sh
```

Note that the volcano plots have hardcoded motifs to highlight. To change the highlighted motifs, edit the code in `1_identify_important_motifs.py`.

## TF-modisco analysis
TF-modisco is a method to identify important motifs in the DeepSTARR model using SHAP.

```bash
bash run_tf_modisco_analysis.sh
```

To create the TF modisco table for figure 2, run the following command after updating the hardcoded values.
```bash
python 3_plot_tf_modisco_results.py
```

## Investigate motif occurrence
This script will scan the peaks and their size matched negatives for motif matches using the JASPAR 2022 CORE vertebrate non-redundant PFMs. The motif occurrence will then be compared to the effect of the peaks on the DeepSTARR model.

```bash
bash scan_files_for_motif_matches.sh
```

## Overlap analysis with pluripotent TFs
The following script will count the overlap of the peaks with pluripotent TFs.

```python
python 1_count_overlap_of_peaks_with_pluripotent_tfs.py
```
