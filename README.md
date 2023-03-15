# Mouse ESC Deep Learning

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
conda activate mesc_paper
```

### Overview of codes
The analysis folder includes subfolders corresponding to different parts of the analysis. Each folder has their own README.md to explain the step in more detail.

| Folder | Description |
| ----------- | ----------- |
| analysis/data | This folder contains the data for training the different models. |
| analysis/train_models | Trains 3 different models on the STARR-seq data and produces performance figures. | 
| analysis/investigate_motifs | Identifies important motifs learned by the neural network and produces summary figures. |
| analysis/investigate_tf_cooperativity | Investigates motif co-operativity and produces summary figures. |
| analysis/investigate_tf_composition | Investigates motif composition and produces summary figures. |