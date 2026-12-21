# Mouse ESC DeepSTARR Analysis

Code to reproduce the analyses and figures for:

> **[Preprint Title Placeholder]**  
> [Authors Placeholder]  
> Preprint: [bioRxiv / DOI link placeholder]

---

## Environments & Dependencies

Create the two environments (`meme` is separated due to dependency conflicts with the main Python 3.9 / TensorFlow environment):

```bash
mamba env create -f environment.yml
mamba env create -f environment_meme.yml
mamba activate mouse_esc_paper
```

**Additional external tools required on `PATH`:**
- [Cluster 3.0](http://bonsai.hgc.jp/~mdehoon/software/cluster/software.htm) (`cluster` CLI, used in `5_investigate_motif_heterogeneity`)
- [Java Treeview](http://jtreeview.sourceforge.net/) (optional, for interactive heatmap/cluster inspection)
- `bedtools`, `deeptools` (`multiBamSummary`), `MEME Suite` (`meme_env`), and `R` (`tidyverse`, `DESeq2`) — included in the YAML files above


## Data Availability

Raw and processed datasets, reference files, and trained model weights are available at:
- **Zenodo**: [DOI / URL placeholder]

Place downloaded input files under `input/`.


## Pipeline Overview

Analyses must be run sequentially from inside each folder (see each folder's `README.md` for full details):

| Step | Folder | Description | Typical Hardware |
| ---- | ------ | ----------- | ---------------- |
| 1 | [1_process_data](1_process_data/README.md) | Prepares 700 bp sequence sets, computes DESeq2 activities, and creates Train/Val/Test splits. | Multi-core CPU |
| 2 | [2_train_models](2_train_models/README.md) | Trains 5 DeepSTARR replicates predicting 2iL and SL STARR-seq activity. | GPU |
| 3 | [3_investigate_motifs](3_investigate_motifs/README.md) | Runs GIA, TF-MoDISco, motif occurrence enrichment, and pluripotent TF overlap. | GPU + CPU |
| 4 | [4_investigate_motif_interactions](4_investigate_motif_interactions/README.md) | Evaluates pairwise motif spacing and orientation interactions. | High-core CPU |
| 5 | [5_investigate_motif_heterogeneity](5_investigate_motif_heterogeneity/README.md) | Runs in silico motif perturbation, ChIP-seq overlap/enrichment, PAMS, luciferase, and SHAP logo visualization. | GPU + High-core CPU |

Helper utilities (e.g., building the supplementary Excel workbook) are located in `helpers/`.
