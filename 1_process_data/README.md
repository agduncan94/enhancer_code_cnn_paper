# 1_process_data

## Overview
Prepares 700 bp sequences (STARR-seq peaks, flanking regions, random genomic regions, and ENCODE open chromatin regions), computes DESeq2 log2 fold-change activities for 2iL and SL, and creates chromosome-split Train (`chr != chr2, chr4`), Validation (`chr4`), and Test (`chr2`) datasets.

## Inputs
- `../input/common/mm10.fa` and `../input/common/mm10.genome`
- `../input/{2il,sl}/peaks/starr.seq.mesc.{2il,sl}.mm10_peaks.narrowPeak`
- `../input/{2il,sl}/bams/starr_seq.{input,output}.{2il,sl}.no_dups.rep{1,2}.bam`

*(Pre-generated outputs can also be downloaded directly from Zenodo; see root [README.md](../README.md).)*

## Usage
```bash
cd 1_process_data
bash process_data.sh output/
```

## Outputs
- `output/final_output/Sequences_Train_with_seqs.tsv`
- `output/final_output/Sequences_Validation_with_seqs.tsv`
- `output/final_output/Sequences_Test_with_seqs.tsv`
- `output/final_output/Sequences_Test_peaks_only.tsv`
- `output/deseq2_results_full.tsv`

## Notes
- All subscripts live in `scripts/` and are called automatically by `process_data.sh`.
- Random region sampling (`bedtools random -seed 1234`) and DESeq2 processing (`set.seed(42)`) are seeded for reproducibility.
