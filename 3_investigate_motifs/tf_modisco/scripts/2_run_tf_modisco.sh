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

echo "[2_run_tf_modisco] Output folder: ${OUTPUT_FOLDER} | Threads: ${THREADS}"
mkdir -p "$OUTPUT_FOLDER"

export NUMBA_NUM_THREADS=$THREADS
export OMP_NUM_THREADS=$THREADS
export OPENBLAS_NUM_THREADS=$THREADS
export MKL_NUM_THREADS=$THREADS

for task in 2iL SL; do
	task_output_folder="$OUTPUT_FOLDER/${task}_modisco_results"
	mkdir -p "$task_output_folder"
	result_file="$task_output_folder/modisco_results_${task}_seqlets_${SEQLETS}.h5"

	echo "[2_run_tf_modisco] Running modisco motifs for ${task} (seqlets=${SEQLETS})..."
	modisco motifs \
		-s "$task_output_folder/${task}_onehot.npz" \
		-a "$task_output_folder/${task}_shap_scores.npz" \
		-n "$SEQLETS" -t 15 -g 5 -z 15 -f 5 -w 700 \
		-o "$result_file"

	echo "[2_run_tf_modisco] Generating report for ${task}..."
	modisco report \
		-i "$result_file" \
		-o "$task_output_folder/report_${task}_seqlets_${SEQLETS}/" \
		-m "$MOTIF_MEME_PATH"

	echo "[2_run_tf_modisco] Exporting MEME PFM for ${task}..."
	modisco meme -i "$result_file" -t PFM \
		-o "$task_output_folder/motifs_${task}.pfm"
done