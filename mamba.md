Create Mamba Env.

```bash
mamba create -n mouse_esc_paper -c conda-forge -c bioconda \
    python=3.9.18 \
    tensorflow=2.14.0 \
    numpy \
    scipy \
    pandas \
    biopython \
    tqdm \
    matplotlib \
    seaborn \
    bedtools \
    shap \
    h5py \
    numba \
    python-igraph \
    leidenalg \
    pip \
    deeptools \
    adjusttext \
    plotly \
    pybedtools \
    openpyxl -y
```
```bash
pip install lightmotif
pip install modisco
```

```bash
mamba create -n meme_env -c bioconda -c conda-forge meme -y
```
