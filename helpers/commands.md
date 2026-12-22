
# Convert narrowPeak to FASTA sequences of fixed length (700 bp) centered at the peak summit.

```bash
bash helpers/resize_peaks_and_convert_to_fasta.sh input/sl/peaks/starr.seq.mesc.sl.mm10_peaks.narrowPeak input/common/mm10.genome input/common/mm10.fa input/2il/peaks/starr.seq.mesc.sl.mm10_peaks.fa input/sl/peaks/starr.seq.mesc.sl.mm10_peaks.bed
bash helpers/resize_peaks_and_convert_to_fasta.sh input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.narrowPeak input/common/mm10.genome input/common/mm10.fa input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.fa input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.bed
```

# Combine supplementary tables into a single Excel file with multiple sheets.
When all analysis is complete, run the following command to create a single Excel file containing all supplementary tables in separate sheets.

```bash
python helpers/create_supplementary_tables.py
```