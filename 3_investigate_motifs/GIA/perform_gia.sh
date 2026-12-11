#!/bin/bash

NUM_SEQS=500
CONSENSUS_PATH="../../input/common/motifs/jaspar.2022.core.vertebrate.consensus.sequences.tsv"
MODEL_PATH="../../2_train_models/output/deepstarr_rep5/Model_deepstarr_rep5"
OUTPUT_FOLDER="./output/"

start_time=$(date +%s)
echo "Starting GIA analysis at $(date)"

mkdir -p $OUTPUT_FOLDER

echo "Running GIA on DeepSTARR model with $NUM_SEQS sequences and output folder $OUTPUT_FOLDER"
python 1_identify_important_motifs.py $MODEL_PATH $NUM_SEQS $OUTPUT_FOLDER $CONSENSUS_PATH

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "GIA analysis completed at $(date)"
printf "Elapsed time: %02d:%02d:%02d\n" $((elapsed_time/3600)) $(( (elapsed_time%3600)/60 )) $((elapsed_time%60))