#!/bin/bash

# ####################################################################################################################
# perform_training.sh
#
# Run each model on the same STARR-seq data. Three replicates per model.
# ####################################################################################################################

#num_replicates=3
#declare -a models=('deepstarr' 'explainn' 'linear')

num_replicates=1
declare -a models=('deepstarr' 'explainn')

for m in "${models[@]}"
do
	for i in $(seq 1 $num_replicates)
	do
		echo "Training ${m} model - replicate ${i}"
		python perform_training.py "${m}" "${m}_${i}"
	done
done
