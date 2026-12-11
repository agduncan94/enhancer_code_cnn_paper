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

