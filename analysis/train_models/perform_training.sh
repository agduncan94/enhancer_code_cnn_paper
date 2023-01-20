#!/bin/bash

# ####################################################################################################################
# perform_training.sh
#
# Run each model on the same STARR-seq data. Three replicates per model.
# ####################################################################################################################

num_replicates=3
models=('deepstarr' 'explainn')

for m in ${!models[@]}:
do
	for i in $(seq 1 $num_replicates):
	do
		python perform_training.py "${m}" "${m}_${i}"
	done
done
