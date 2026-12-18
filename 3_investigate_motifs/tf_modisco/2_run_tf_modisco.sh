#!/bin/bash

OUTPUT_FOLDER=$1
SEQLETS=$2
MOTIF_MEME_PATH=$3
THREADS=${4:-12}

export PATH="$PATH:/opt/mambaforge/envs/meme_env/bin"

if ! command -v modisco >/dev/null 2>&1; then
	echo "Error: 'modisco' command not found on PATH." >&2
	exit 1
fi

echo "Output Folder: ${OUTPUT_FOLDER}"
mkdir -p "$OUTPUT_FOLDER"

export NUMBA_NUM_THREADS=$THREADS
export OMP_NUM_THREADS=$THREADS
export OPENBLAS_NUM_THREADS=$THREADS
export MKL_NUM_THREADS=$THREADS

for task in 2iL SL; do
	task_output_folder="$OUTPUT_FOLDER/${task}_modisco_results"
	mkdir -p "$task_output_folder"
	echo "Task Output Folder: ${task_output_folder}"

	result_file="$task_output_folder/modisco_results_${task}_seqlets_${SEQLETS}.h5"
	echo "Result file for ${task}: $result_file"

	echo "Running TF-MoDISco for ${task} with $SEQLETS SEQLETS per task..."
	modisco motifs \
		-s "$task_output_folder/${task}_onehot.npz" \
		-a "$task_output_folder/${task}_shap_scores.npz" \
		-n "$SEQLETS" -t 15 -g 5 -z 15 -f 5 -w 700 \
		-o "$result_file"

	echo "Generating TF-MoDISco report for ${task}..."
	modisco report \
		-i "$result_file" \
		-o "$task_output_folder/report_${task}_seqlets_${SEQLETS}/" \
		-m "$MOTIF_MEME_PATH"

	echo "Converting TF-MoDISco results to MEME format for ${task}..."
	modisco meme -i "$result_file" -t PFM \
		-o "$task_output_folder/motifs_${task}.pfm"
done