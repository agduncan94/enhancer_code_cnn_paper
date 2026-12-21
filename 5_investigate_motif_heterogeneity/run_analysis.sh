#!/bin/bash

# Parameters
MODEL_PREFIX="../2_train_models/output_ag_rc_full_val/deepstarr_rep5/Model_deepstarr_rep5"
PEAKS_FA="../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.fa"
PEAKS_BED="../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.narrowPeak"
GIA_IMPORTANT_MOTIFS="../3_investigate_motifs/GIA/output_ag_rc_full_val/important_motifs_2il.tsv"
MOTIF_PATH="../input/common/motifs/JASPAR2022_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
CHIP_DATA_DIR="data/chip_data/"
FASTA_FOLDER="../input/2il/peaks/homologs/"
OUTPUT_DIR="./output_ag_rc_full_val/"

start_time=$(date +%s)
echo "==========================================================================="
echo "5_investigate_motif_heterogeneity | Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "---------------------------------------------------------------------------"
echo "  Model prefix    : ${MODEL_PREFIX}"
echo "  Peaks FASTA     : ${PEAKS_FA}"
echo "  Peaks BED       : ${PEAKS_BED}"
echo "  GIA motifs      : ${GIA_IMPORTANT_MOTIFS}"
echo "  Motif DB        : ${MOTIF_PATH}"
echo "  ChIP-seq dir    : ${CHIP_DATA_DIR}"
echo "  Homologs dir    : ${FASTA_FOLDER}"
echo "  Output dir      : ${OUTPUT_DIR}"
echo "==========================================================================="

# echo "[1/9] Performing motif perturbation on best matches..."
# python scripts/1_scan_for_motifs_and_perturbate.py "$MODEL_PREFIX" "$PEAKS_FA" "$OUTPUT_DIR" "$GIA_IMPORTANT_MOTIFS" "$MOTIF_PATH"

# echo "[2/9] Clustering perturbation results..."
# cluster -f "$OUTPUT_DIR/perturbations/fold_changes_2il_sub.tsv" -m a -ca m -g 1 -e 1 -u "$OUTPUT_DIR/perturbations/fold_changes_2il_sub_ma_cam_g1_e1"

echo "[3/9] Analyzing overlap with TFs..."
python scripts/2_get_overlap_with_tfs.py "$PEAKS_BED" "$CHIP_DATA_DIR" "$OUTPUT_DIR/perturbations/fold_changes_2il_sub_ma_cam_g1_e1.cdt" "$OUTPUT_DIR"

echo "[4/9] Clustering ChIP-seq overlap results..."
cluster -f "$OUTPUT_DIR/overlap_with_chipseq/starr_chipseq_overlap_table.tsv" -e 1 -u "$OUTPUT_DIR/overlap_with_chipseq/starr_chipseq_overlap_table_e1"

# echo "[5/9] Computing PAMS..."
# python scripts/4_compute_pams.py "$FASTA_FOLDER" "$OUTPUT_DIR" "$MOTIF_PATH" "$GIA_IMPORTANT_MOTIFS"

# echo "[6/9] Sorting PAMS results..."
# python scripts/4a_sort_pams_results.py "$OUTPUT_DIR/perturbations/fold_changes_2il_sub_ma_cam_g1_e1.cdt" "$OUTPUT_DIR/pams/pams_results.tsv" "$OUTPUT_DIR/pams/"

# echo "[7/9] Median-centering PAMS results with Cluster 3.0..."
# cluster -f "$OUTPUT_DIR/pams/pams_results_sorted.tsv" -ca m -g 0 -e 0 -u "$OUTPUT_DIR/pams/pams_results_sorted_cam"

# echo "[8/9] Quantifying perturbation vs. ChIP-seq vs. PAMS..."
# python scripts/7_quantify_perturbation_chip_pams.py "$OUTPUT_DIR" --rel-threshold 0.7 --top-k 3

# echo "[9/9] Running luciferase analysis..."
# python scripts/5_plot_luciferase.py

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "==========================================================================="
printf "5_investigate_motif_heterogeneity | Completed in %02d:%02d:%02d | Output: %s\n" \
  $((elapsed_time/3600)) $(((elapsed_time%3600)/60)) $((elapsed_time%60)) "${OUTPUT_DIR}"
echo "==========================================================================="