# Perform heterogeniety experiment

# Run heterogeneity experiment
The following script runs:
1. Predict perturbation effect of each motif on each sequence
2. Get overlap of sequences with TF ChIP-seq peaks
3. Investigate PAMS

```bash
bash run_analysis.sh
```

## Visualize results with Java Treeview
Prerequisite: Java installed
Download Java Treeview from http://jtreeview.sourceforge.net/

## Cluster TF enrichment
To select clusters for TF enrichment analysis, clusters were manually selected based on the heatmap of motif perturbation effects. The clusters are defined in `cluster_selection.txt`. The clusters can be visualized with Java Treeview.


## Visualize three enhancers
python 6_visualize_enhancer.py \
  ../3_investigate_motifs/tf_modisco/output/2iL_modisco_results/ \
  starr.seq.mesc.2il.mm10_peak_1466 \
  --fasta ../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.fa \
  --out-dir ./output/shap_figures/ \
  --highlight 385:402:Tp53 \
  --range 382:405

python 6_visualize_enhancer.py \
  ../3_investigate_motifs/tf_modisco/output/2iL_modisco_results/ \
  starr.seq.mesc.2il.mm10_peak_998 \
  --fasta ../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.fa \
  --out-dir ./output/shap_figures/ \
  --highlight 292:306:Pou5f1::Sox2 \
  --highlight 211:218:KLF4 \
  --highlight 84:95:NR2F1 \
  --highlight 178:200:Unknown \
  --highlight 156:176:ZNF701 \
  --range 82:97 \
  --range 290:308 \
  --range 154:220

python 6_visualize_enhancer.py \
  ../3_investigate_motifs/tf_modisco/output/2iL_modisco_results/ \
  starr.seq.mesc.2il.mm10_peak_8631 \
  --fasta ../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.fa \
  --out-dir ./output/shap_figures/ \
  --highlight 300:305:Unknown \
  --highlight 307:318:Yy1 \
  --highlight 435:457:Unknown \
  --range 432:459 \
  --range 298:320