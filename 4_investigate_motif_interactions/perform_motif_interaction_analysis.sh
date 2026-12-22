#!/bin/bash

MODEL_PATH="../2_train_models/output/deepstarr_rep5/Model_deepstarr_rep5"
OUTPUT_FOLDER="./output/"
NUM_SEQS=60
GIA_IMPORTANT_MOTIFS="../3_investigate_motifs/GIA/output/important_motifs_2il.tsv"

start_time=$(date +%s)
echo "==========================================================================="
echo "4_investigate_motif_interactions | Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "---------------------------------------------------------------------------"
echo "  Model prefix    : ${MODEL_PATH}"
echo "  GIA motifs TSV  : ${GIA_IMPORTANT_MOTIFS}"
echo "  Sequences/pos   : ${NUM_SEQS}"
echo "  Output folder   : ${OUTPUT_FOLDER}"
echo "==========================================================================="

echo "[1/3] Running motif interaction analysis..."
# python scripts/1_identify_motif_interactions_with_checkpoint_multijob.py \
#   "$MODEL_PATH" "$NUM_SEQS" "$OUTPUT_FOLDER" "$GIA_IMPORTANT_MOTIFS"

echo "[2/3] Summarizing orientation classes and exporting Distance-Dependent profiles..."
python scripts/2_summarize_orientation_classes.py

# echo "[3/3] Clustering Distance-Dependent cooperativity profiles for Java Treeview..."
# cluster -f "${OUTPUT_FOLDER}/data/motif_per_residue_normalized_dd.tsv" -l -g 7 -e 0 -m a -u "${OUTPUT_FOLDER}/data/motif_interaction_clusters_dd"

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "==========================================================================="
printf "4_investigate_motif_interactions | Completed in %02d:%02d:%02d | Output: %s\n" \
  $((elapsed_time/3600)) $(((elapsed_time%3600)/60)) $((elapsed_time%60)) "${OUTPUT_FOLDER}"
echo "==========================================================================="