#!/bin/bash

MODEL_PATH="../2_train_models/output_ag_rc_full_val/deepstarr_rep5/Model_deepstarr_rep5"
OUTPUT_FOLDER="./output_ag_rc_full_val/"
NUM_SEQS=60
GIA_IMPORTANT_MOTIFS="../3_investigate_motifs/GIA/output_ag_rc_full_val/important_motifs_2il.tsv"

start_time=$(date +%s)
echo "==========================================================================="
echo "4_investigate_motif_interactions | Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "---------------------------------------------------------------------------"
echo "  Model prefix    : ${MODEL_PATH}"
echo "  GIA motifs TSV  : ${GIA_IMPORTANT_MOTIFS}"
echo "  Sequences/pos   : ${NUM_SEQS}"
echo "  Output folder   : ${OUTPUT_FOLDER}"
echo "==========================================================================="

echo "[1/2] Running motif interaction analysis..."
python scripts/1_identify_motif_interactions_with_checkpoint_multijob.py \
  "$MODEL_PATH" "$NUM_SEQS" "$OUTPUT_FOLDER" "$GIA_IMPORTANT_MOTIFS"

echo "[2/2] Summarizing orientation classes..."
python scripts/2_summarize_orientation_classes.py

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "==========================================================================="
printf "4_investigate_motif_interactions | Completed in %02d:%02d:%02d | Output: %s\n" \
  $((elapsed_time/3600)) $(((elapsed_time%3600)/60)) $((elapsed_time%60)) "${OUTPUT_FOLDER}"
echo "==========================================================================="