#!/bin/bash

# ####################################################################################################################
# perform_training.sh
#
# Run specified deep learning models on STARR-seq data. Can define multiple replicates.
# E.g. usage:
# bash perform_training.sh ../1_process_data/output_original/final_output/ ./output/ 700
# ####################################################################################################################

num_replicates=5
declare -a models=('deepstarr')

input_folder=$1
output_folder=$2
sequence_length=$3

echo "==========================================================================="
echo "Training models on STARR-seq data"
echo "==========================================================================="
echo "Input folder: ${input_folder}"
echo "Output folder: ${output_folder}"
echo "Sequence length: ${sequence_length}"
echo "Models: ${models[@]}"
echo "Replicates: ${num_replicates}"
echo "==========================================================================="

for m in "${models[@]}"
do
	for i in $(seq 1 $num_replicates)
	do
		echo "Training ${m} model - replicate ${i}"
		python perform_training.py "${m}" "${i}" ${input_folder} ${output_folder} ${sequence_length}
	done
done

echo "Plotting model correlations"
python plot_replicates.py "${output_folder}/model_correlation.tsv"

echo "Pipeline completed."