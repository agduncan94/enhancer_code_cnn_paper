#!/bin/bash

seqlets=50000
output_folder="tf_modisco/output"

mkdir -p $output_folder

# Run tf modisco
echo "Running TF-MoDISco with $seqlets seqlets per task..."
modisco motifs -s $output_folder/2iL_onehot.npz -a $output_folder/2iL_shap_scores.npz -n $seqlets -t 15 -g 5 -z 15 -f 5 -o $output_folder/modisco_results_2il_seqlets_$seqlets.h5

# Report
echo "Generating TF-MoDISco report..."
modisco report -i $output_folder/modisco_results_2il_seqlets_$seqlets.h5 -o $output_folder/report_2il_seqlets_$seqlets/ -m inputs/motifs/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme_named.txt -t

# Save Motifs
modisco meme -i $output_folder/modisco_results_2il_seqlets_$seqlets.h5 -t PFM -o $output_folder/motifs_2il.pfm

# Run tf modisco
echo "Running TF-MoDISco for SL with $seqlets seqlets per task..."
modisco motifs -s $output_folder/SL_onehot.npz -a $output_folder/SL_shap_scores.npz -n $seqlets -t 15 -g 5 -z 15 -f 5 -o $output_folder/modisco_results_sl_seqlets_$seqlets.h5

# Report
echo "Generating TF-MoDISco report for SL..."
modisco report -i $output_folder/modisco_results_sl_seqlets_$seqlets.h5 -o $output_folder/report_sl_seqlets_$seqlets/ -m inputs/motifs/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme_named.txt -t

# Save Motifs
modisco meme -i $output_folder/modisco_results_sl_seqlets_$seqlets.h5 -t PFM -o $output_folder/motifs_sl.pfm