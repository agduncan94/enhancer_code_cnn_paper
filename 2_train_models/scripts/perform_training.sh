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

start_time=$(date +%s)
echo "==========================================================================="
echo "2_train_models | Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "---------------------------------------------------------------------------"
echo "  Input folder    : ${input_folder}"
echo "  Output folder   : ${output_folder}"
echo "  Sequence length : ${sequence_length} bp"
echo "  Models          : ${models[*]}"
echo "  Replicates      : ${num_replicates}"
echo "==========================================================================="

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
python scripts/plot_replicates.py "${output_folder}/model_correlation.tsv"

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "==========================================================================="
printf "2_train_models | Completed in %02d:%02d:%02d | Output: %s\n" \
  $((elapsed_time/3600)) $(((elapsed_time%3600)/60)) $((elapsed_time%60)) "${output_folder}"
echo "==========================================================================="