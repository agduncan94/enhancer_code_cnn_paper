# Mouse ESC Deep Learning

# NOTE THIS REPO IS UNDER CONSTRUCTION AS I TEST AND UPLOAD MY CODE

This is the repository associated with the paper:
Placeholder

It includes all the codes necessary to perform the analysis and generate figures for the paper.

### Dependencies
This analysis requires the following dependencies:
* Tensorflow
* Python 3

### Installing dependencies
Download the repository and change into the directory.
```
git clone git@github.com:agduncan94/enhancer_code_cnn_paper.git
cd enhancer_code_cnn_paper
```

Create the conda environment and activate it.
```
conda env create -f environment.yml
conda activate mesc_deepstarr_paper
```

### Overview of codes
The analysis folder includes subfolders corresponding to different parts of the analysis. Each folder has their own README.md to explain the step in more detail.

| Folder | Description |
| ----------- | ----------- |
| 1_process_data | This folder contains the code for processing the raw data to prepare for model training. |
| 2_train_models | Trains DeepSTARR models on the STARR-seq data. | 
| 3_investigate_motifs | Identifies important motifs learned by the neural network and produces summary figures. |
| 4_investigate_motif_interactions | Investigates motif co-operativity and produces summary figures. |
| 5_investigate_motif_heterogeneity | Investigates motif composition and produces summary figures. |

The instructions for running each folder is in the commands.txt file of each folder. Note that analyses must be run sequentially due to dependencies.