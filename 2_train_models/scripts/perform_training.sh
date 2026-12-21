#!/bin/bash

# Run specified deep learning models on STARR-seq data. Can define multiple replicates.

num_replicates=5
declare -a models=('deepstarr')

input_folder=$1
output_folder=$2
sequence_length=$3

mkdir -p "${output_folder}"

echo "[perform_training] Models: ${models[*]} | Replicates: ${num_replicates} (sequential)"

corr_file="${output_folder}/model_correlation.tsv"
total_runs=$((${#models[@]} * num_replicates))
run_idx=0
for m in "${models[@]}"
do
	for i in $(seq 1 $num_replicates)
	do
		run_idx=$((run_idx + 1))
		echo "[${run_idx}/${total_runs}] Training ${m} model (replicate ${i})..."
		python scripts/perform_training.py "${m}" "${i}" "${input_folder}" "${output_folder}" "${sequence_length}"
	done
done

echo "[plot_replicates] Summarizing replicate correlations..."
python scripts/plot_replicates.py "${corr_file}"