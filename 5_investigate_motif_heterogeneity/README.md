# 5_investigate_motif_heterogeneity

## Overview
Dissects motif heterogeneity across 2iL STARR-seq enhancers using in silico motif perturbation, TF ChIP-seq overlap/enrichment, Phylogenetic Average Motif Scores (PAMS), luciferase assay validation, and per-peak SHAP logo visualization.

## Inputs
- Trained model weights: `../2_train_models/output/deepstarr_rep5/Model_deepstarr_rep5.{json,h5}`
- Important motifs TSV: `../3_investigate_motifs/GIA/output/important_motifs_2il.tsv`
- 2iL peaks `.fa`/`.narrowPeak`, homolog FASTAs (`../input/2il/peaks/homologs_filtered/`), and JASPAR 2022 PFMs
- Bundled data in `data/`: TF ChIP-seq `.bed` files (`data/chip_data/`) and `data/luciferase_data.tsv`

## Usage
Run the main pipeline:
```bash
cd 5_investigate_motif_heterogeneity
bash run_analysis.sh
```

### Additional Standalone Scripts (in `scripts/`)
- **Cluster ChIP-seq TF enrichment** (folder of cluster ID files vs. folder of TF BED files, select clusters using Java Treeview from perturbation heatmap):
  ```bash
  python scripts/3_cluster_enrichment_of_tfs.py \
    ./output_ag_rc_full_val/clusters/ \
    ../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.narrowPeak \
    data/chip_data/ \
    ./output_ag_rc_full_val/cluster_enrichment/
  ```
- **Per-peak SHAP contribution logos** (uses precomputed SHAP `.npz` files from `3_investigate_motifs/tf_modisco/`):
  ```bash
  # TP53 enhancer
  python scripts/6_visualize_enhancer.py \
    ../3_investigate_motifs/tf_modisco/output_ag_rc_full_val/2iL_modisco_results/ \
    starr.seq.mesc.2il.mm10_peak_1466 \
    --fasta ../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.fa \
    --out-dir ./output_ag_rc_full_val/shap_figures/ \
    --highlight 385:402:Tp53 \
    --range 382:405

  # Pou5f1::Sox2 enhancer
  python scripts/6_visualize_enhancer.py \
    ../3_investigate_motifs/tf_modisco/output_ag_rc_full_val/2iL_modisco_results/ \
    starr.seq.mesc.2il.mm10_peak_998 \
    --fasta ../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.fa \
    --out-dir ./output_ag_rc_full_val/shap_figures/ \
    --highlight 208:220:KLF4 \
    --highlight 290:306:Pou5f1::Sox2 \
    --highlight 318:329:Sox2 \
    --range 206:222 \
    --range 288:331

  # YY1 enhancer
  python scripts/6_visualize_enhancer.py \
    ../3_investigate_motifs/tf_modisco/output_ag_rc_full_val/2iL_modisco_results/ \
    starr.seq.mesc.2il.mm10_peak_8631 \
    --fasta ../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.fa \
    --out-dir ./output_ag_rc_full_val/shap_figures/ \
    --highlight 300:307:Unknown \
    --highlight 308:318:Yy1 \
    --range 298:320
  ```

## Outputs
- `output/perturbations/`: `fold_changes_2il_sub.tsv` and Cluster 3.0 `.cdt`/`.gtr`/`.atr` files
- `output/overlap_with_chipseq/`: `starr_chipseq_overlap_table.tsv` and Cluster 3.0 `.cdt` file
- `output/pams/`: `pams_results.tsv` (uncentered z-scores), `pams_results_sorted.tsv`, and `pams_results_sorted_cam.nrm` (median-centered for visualization)
- `output/luciferase/`: `luciferase_activity_barplot.{png,svg}` and `luciferase_ttest_results.tsv` (Bonferroni-corrected)

## Notes
- For PAMS visualization in [Java Treeview](http://jtreeview.sourceforge.net/), `run_analysis.sh` runs Cluster 3.0 median-centering (`-ca m -g 0 -e 0`) without re-clustering. Quantitative analyses use the uncentered `pams_results_sorted.tsv`.
- Clusters for `3_cluster_enrichment_of_tfs.py` were selected in Java Treeview from the clustered perturbation heatmap.
