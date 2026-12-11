#!/bin/bash

# Parameters
MODEL_PREFIX="../../2_train_models/output/deepstarr_rep5/Model_deepstarr_rep5"
PEAKS_FA="../../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.fa"
PEAKS_BED="../../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.narrowPeak"
GIA_IMPORTANT_MOTIFS="../../3_investigate_motifs/GIA/output/important_motifs_2il.tsv"
MOTIF_PATH="../../input/common/motifs/JASPAR2022_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
CHIP_DATA_DIR="data/chip_data/"
OUTPUT_DIR="./output/"

start_time=$(date +%s)
echo "Starting perturbation analysis at $(date)"

echo "Performing perturbation on best matches..."
python 1_scan_for_motifs_and_perturbate.py $MODEL_PREFIX $PEAKS_FA $OUTPUT_DIR $GIA_IMPORTANT_MOTIFS $MOTIF_PATH

echo "Clustering perturbation results..."
cluster -f $OUTPUT_DIR/fold_changes_2il_sub.tsv -m a -ca m -g 1 -e 1 -u $OUTPUT_DIR/fold_changes_2il_sub_ma_cam_g1_e1

echo "Analyzing overlap with TFs..."
python 2_get_overlap_with_tfs.py $PEAKS_BED $CHIP_DATA_DIR $OUTPUT_DIR/fold_changes_2il_sub_ma_cam_g1_e1.cdt $OUTPUT_DIR

echo "Clustering ChIp-seq overlap results..."
cluster -f $OUTPUT_DIR/starr_chipseq_overlap_table.tsv -e 1 -u $OUTPUT_DIR/starr_chipseq_overlap_table_e1


echo "Perform PAMS..."
python 3_compute_pams.py FASTA_FOLDER $OUTPUT_DIR $MOTIF_PATH $GIA_IMPORTANT_MOTIFS

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "Perturbation analysis completed at $(date)"
printf "Elapsed time: %02d:%02d:%02d\n" $((elapsed_time/3600)) $(( (elapsed_time%3600)/60 )) $((elapsed_time%60))
