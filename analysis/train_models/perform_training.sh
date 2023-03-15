#!/bin/bash

# ####################################################################################################################
# perform_training.sh
#
# Run each model on the same STARR-seq data. Three replicates per model.
# ####################################################################################################################

num_replicates=1
declare -a models=('deepstarr' 'explainn' 'simple_model')

declare -a models=('deepstarr')
for m in "${models[@]}"
do
	for i in $(seq 1 $num_replicates)
	do
		echo "Training ${m} model - replicate ${i}"
		python perform_training.py "${m}" "${i}"
	done
done
