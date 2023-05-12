#!/bin/bash

# ####################################################################################################################
# perform_training.sh
#
# Run each model on the same STARR-seq data. Three replicates per model.
# ####################################################################################################################

#num_replicates=3
#declare -a models=('deepstarr' 'explainn' 'motif_db_deepstarr' 'motif_learned_deepstarr' 'motif_db_linear_model' 'motif_learned_linear_model')

num_replicates=1
#declare -a models=('motif_learned_linear_model' 'motif_learned_deepstarr' 'motif_db_linear_model' 'motif_db_deepstarr')
declare -a models=('motif_learned_linear_model' 'motif_learned_deepstarr')


for m in "${models[@]}"
do
	for i in $(seq 1 $num_replicates)
	do
		echo "Training ${m} model - replicate ${i}"
		python perform_training.py "${m}" "${i}"
	done
done
