# Mouse ESC Deep Learning

# NOTE THIS REPO IS UNDER CONSTRUCTION AS I TEST AND UPLOAD MY CODE

This is the repository associated with the paper:
Placeholder

It includes all the codes necessary to perform the analysis and generate figures for the paper.

### Installing dependencies
Download the repository and change into the directory.
```bash
git clone git@github.com:agduncan94/enhancer_code_cnn_paper.git
cd enhancer_code_cnn_paper
```

Create the conda environment and activate it.
```bash
mamba env create -f environment.yml
mamba env create -f environment_meme.yml # Meme has its own environment due to dependency conflicts
mamba activate mouse_esc_paper
```

### Download input data
The input folder contains some of the input data used in the analysis. The remaining input data can be downloaded from the following links:
- Zenodo link (TODO: add link)

### Overview of codes
The analysis folder includes subfolders corresponding to different parts of the analysis. Each folder has their own README.md to explain the step in more detail.

| Folder | Description |
| ----------- | ----------- |
| 1_process_data | This folder contains the code for processing the raw data to prepare for model training. |
| 2_train_models | Trains DeepSTARR models on the STARR-seq data. | 
| 3_investigate_motifs | Identifies important motifs learned by the neural network and produces summary figures. |
| 4_investigate_motif_interactions | Investigates motif co-operativity and produces summary figures. |
| 5_investigate_motif_heterogeneity | Investigates motif composition and produces summary figures. |

The instructions for running each folder is in the `README.md` file of each folder. Note that analyses must be run sequentially due to dependencies.

When codes are completed, run helper/create_supplementary_tables.py to generate the supplementary tables for the paper.