#!/bin/bash

OUTPUT_FOLDER="./output2"
MODEL_PATH="../../2_train_models/output/deepstarr_rep5/Model_deepstarr_rep5"
MOTIF_PATH="../../input/common/motifs/JASPAR2022_CORE_vertebrates_non-redundant_pfms_meme.named.txt"
PEAK_2IL_PATH="../../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.fa"
PEAK_SL_PATH="../../input/sl/peaks/starr.seq.mesc.sl.mm10_peaks.fa"

NUM_SEQLETS=50000

start_time=$(date +%s)
echo "Starting TF-MoDISco analysis at $(date)"

echo "Calculating SHAP scores for TF-MoDISco..."
python 1_calculate_shap_scores_for_tf_modisco.py $MODEL_PATH $OUTPUT_FOLDER $PEAK_2IL_PATH $PEAK_SL_PATH

echo "Running TF-MoDISco analysis..."
bash 2_run_tf_modisco.sh $OUTPUT_FOLDER $NUM_SEQLETS $MOTIF_PATH

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "TF-MoDISco analysis completed at $(date)"
printf "Elapsed time: %02d:%02d:%02d\n" $((elapsed_time/3600)) $(( (elapsed_time%3600)/60 )) $((elapsed_time%60))