#!/bin/bash

INPUT_FOLDER="../1_process_data/output/final_output/"
OUTPUT_FOLDER="./output/"
SEQUENCE_LENGTH=700

start_time=$(date +%s)
echo "Starting model training at $(date)"

bash perform_training.sh $INPUT_FOLDER $OUTPUT_FOLDER $SEQUENCE_LENGTH

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "Model training completed at $(date)"
printf "Elapsed time: %02d:%02d:%02d\n" $((elapsed_time/3600)) $(( (elapsed_time%3600)/60 )) $((elapsed_time%60))