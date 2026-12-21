#!/bin/bash

# Trains DeepSTARR models on mESC STARR-seq data and plots the correlation between replicates

INPUT_FOLDER="../1_process_data/output_ag_rc_full_val/final_output/"
OUTPUT_FOLDER="./output_ag_rc_full_val/"
SEQUENCE_LENGTH=700

start_time=$(date +%s)
echo "==========================================================================="
echo "2_train_models | Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "---------------------------------------------------------------------------"
echo "  Input folder    : ${INPUT_FOLDER}"
echo "  Output folder   : ${OUTPUT_FOLDER}"
echo "  Sequence length : ${SEQUENCE_LENGTH} bp"
echo "==========================================================================="

echo "[1/2] Running model training pipeline..."
bash scripts/perform_training.sh "$INPUT_FOLDER" "$OUTPUT_FOLDER" "$SEQUENCE_LENGTH"

echo "[2/2] Plotting replicate correlation..."
python scripts/plot_replicates.py "${OUTPUT_FOLDER}/model_correlation.tsv"

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "==========================================================================="
printf "2_train_models | Completed in %02d:%02d:%02d | Output: %s\n" \
  $((elapsed_time/3600)) $(((elapsed_time%3600)/60)) $((elapsed_time%60)) "${OUTPUT_FOLDER}"
echo "==========================================================================="