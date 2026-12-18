#!/bin/bash

# MODEL_PATH="../../2_train_models/output/deepstarr_rep5/Model_deepstarr_rep5"
MODEL_PATH="/home/andrew/enhancer_code_cnn_paper/3_investigate_motifs/deepstarr/model_output/Model_DeepSTARR"
OUTPUT_FOLDER="./output_og_deepstarr/"
NUM_SEQS=60
# GIA_IMPORTANT_MOTIFS="../../3_investigate_motifs/GIA/output/important_motifs_2il.tsv"
GIA_IMPORTANT_MOTIFS="/home/andrew/enhancer_code_cnn_paper/3_investigate_motifs/GIA/archived/og_deepstarr_2il_motifs.tsv"

start_time=$(date +%s)
echo "Starting perturbation analysis at $(date)"

echo "Running motif interaction analysis..."
# python 1_identify_motif_interactions_with_checkpoint.py $MODEL_PATH $NUM_SEQS $OUTPUT_FOLDER $GIA_IMPORTANT_MOTIFS
python 1_identify_motif_interactions_with_checkpoint_multijob.py $MODEL_PATH $NUM_SEQS $OUTPUT_FOLDER $GIA_IMPORTANT_MOTIFS

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "Motif interaction analysis completed at $(date)"
printf "Elapsed time: %02d:%02d:%02d\n" $((elapsed_time/3600)) $(( (elapsed_time%3600)/60 )) $((elapsed_time%60))