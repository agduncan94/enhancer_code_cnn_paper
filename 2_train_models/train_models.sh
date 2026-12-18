#!/bin/bash

# Trains DeepSTARR models on mESC STARR-seq data and plots the correlation between replicates

INPUT_FOLDER="../1_process_data/output_ag/final_output/"
OUTPUT_FOLDER="./output_ag/"
SEQUENCE_LENGTH=700

start_time=$(date +%s)
echo "Starting model training at $(date)"

bash scripts/perform_training.sh $INPUT_FOLDER $OUTPUT_FOLDER $SEQUENCE_LENGTH

python scripts/plot_replicates.py "${OUTPUT_FOLDER}/model_correlation.tsv"

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "Model training completed at $(date)"
printf "Elapsed time: %02d:%02d:%02d\n" $((elapsed_time/3600)) $(( (elapsed_time%3600)/60 )) $((elapsed_time%60))