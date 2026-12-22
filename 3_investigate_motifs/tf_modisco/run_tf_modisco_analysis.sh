#!/bin/bash

OUTPUT_FOLDER="./output"
MODEL_PATH="../../2_train_models/output/deepstarr_rep5/Model_deepstarr_rep5"
MOTIF_PATH="../../input/common/motifs/JASPAR2022_CORE_vertebrates_non-redundant_pfms_meme.named.txt"
PEAK_2IL_PATH="../../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.fa"
PEAK_SL_PATH="../../input/sl/peaks/starr.seq.mesc.sl.mm10_peaks.fa"

NUM_SEQLETS=50000

start_time=$(date +%s)
echo "==========================================================================="
echo "3_investigate_motifs/tf_modisco | Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "---------------------------------------------------------------------------"
echo "  Model prefix    : ${MODEL_PATH}"
echo "  Motif MEME file : ${MOTIF_PATH}"
echo "  2iL peaks FASTA : ${PEAK_2IL_PATH}"
echo "  SL peaks FASTA  : ${PEAK_SL_PATH}"
echo "  Seqlets         : ${NUM_SEQLETS}"
echo "  Output folder   : ${OUTPUT_FOLDER}"
echo "==========================================================================="

echo "[1/3] Calculating SHAP scores for TF-MoDISco..."
python scripts/1_calculate_shap_scores_for_tf_modisco.py "$MODEL_PATH" "$OUTPUT_FOLDER" "$PEAK_2IL_PATH" "$PEAK_SL_PATH"

echo "[2/3] Running TF-MoDISco..."
bash scripts/2_run_tf_modisco.sh "$OUTPUT_FOLDER" "$NUM_SEQLETS" "$MOTIF_PATH"

echo "[3/3] Converting TF-MoDISco report to TSV..."
python scripts/4_export_modisco_report_table.py "$OUTPUT_FOLDER"/2iL_modisco_results/report_2iL_seqlets_50000/report.html "$OUTPUT_FOLDER"/2iL_modisco_results/2il_modisco_patterns.tsv

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "==========================================================================="
printf "3_investigate_motifs/tf_modisco | Completed in %02d:%02d:%02d | Output: %s\n" \
  $((elapsed_time/3600)) $(((elapsed_time%3600)/60)) $((elapsed_time%60)) "${OUTPUT_FOLDER}"
echo "==========================================================================="