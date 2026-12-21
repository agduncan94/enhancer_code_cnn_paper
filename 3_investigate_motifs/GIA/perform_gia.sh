#!/bin/bash

# Performs GIA on the trained model using the consensus motifs from JASPAR 2022.

NUM_SEQS=500
CONSENSUS_PATH="../../input/common/motifs/jaspar.2022.core.vertebrate.consensus.sequences.tsv"
MODEL_PATH="../../2_train_models/output_ag_rc_full_val/deepstarr_rep5/Model_deepstarr_rep5"
OUTPUT_FOLDER="./output_ag_rc_full_val/"

start_time=$(date +%s)
echo "==========================================================================="
echo "3_investigate_motifs/GIA | Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "---------------------------------------------------------------------------"
echo "  Model prefix    : ${MODEL_PATH}"
echo "  Sequences/motif : ${NUM_SEQS}"
echo "  Consensus TSV   : ${CONSENSUS_PATH}"
echo "  Output folder   : ${OUTPUT_FOLDER}"
echo "==========================================================================="

mkdir -p "$OUTPUT_FOLDER"

echo "[1/1] Running Global Importance Analysis..."
python scripts/1_identify_important_motifs.py "$MODEL_PATH" "$NUM_SEQS" "$OUTPUT_FOLDER" "$CONSENSUS_PATH"

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "==========================================================================="
printf "3_investigate_motifs/GIA | Completed in %02d:%02d:%02d | Output: %s\n" \
  $((elapsed_time/3600)) $(((elapsed_time%3600)/60)) $((elapsed_time%60)) "${OUTPUT_FOLDER}"
echo "==========================================================================="