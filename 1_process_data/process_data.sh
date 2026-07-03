#!/bin/bash

# ==========================================================================
# Prepare data for model training and evaluation
# e.g., bash process_data.sh 700 1_processed_data/output/ 1
# ==========================================================================

# Parameters
sequence_length=$1
output_dir=$2
no_resize=$3 # 0 to not resize, 1 to resize
flanking=1 # Number of flanking regions to include per side
random=1 # 0 to not include random regions, 1 to include
open_chromatin=1 # 0 to not include open chromatin regions, 1 to include
num_sliding_windows=1

# If directory exists, exit so that we don't overwrite files
if [ -d "${output_dir}" ]; then
     echo "Output directory already exists. Please remove it or choose a different name."
     exit 1
fi

start_time=$(date +%s)

# Print header with high level info
echo "==========================================================================="
echo "Creating processed data for model training and evaluation"
echo "==========================================================================="
echo "Processing data for sequence length: ${sequence_length} bp"
echo "Output directory: ${output_dir}"
echo "No resize peaks: ${no_resize}"
echo "Include flanking regions: ${flanking}"
echo "Include random regions: ${random}"
echo "Include open chromatin regions: ${open_chromatin}"
echo "Number of sliding windows for flanking regions: ${num_sliding_windows}"
echo "==========================================================================="

# Make output directory
mkdir -p ${output_dir}

# Make final output directory
mkdir -p ${output_dir}/final_output

# Run workflow
echo "Processing STARR-seq peaks..."
bash 1_create_starr_seq_peaks.sh ${sequence_length} ${output_dir} ${no_resize}

echo "Processing flanking regions..."
bash 2_create_flanking_regions.sh ${sequence_length} ${output_dir} ${num_sliding_windows}

echo "Processing random regions..."
bash 3_create_random_regions.sh ${sequence_length} ${output_dir}

echo "Processing open chromatin regions..."
bash 4_create_open_chromatin_regions.sh ${sequence_length} ${output_dir}

echo "Processing data for input sequences..."
Rscript --vanilla --quiet 5_getActivityDataForInputSequences.R ${sequence_length} ${output_dir} ${output_dir}/final_output ${flanking} ${random} ${open_chromatin}

echo "Creating FASTA files..."
splits=("Train" "Validation" "Test")
for split in "${splits[@]}"; do
    echo "Creating FASTA for ${split} set..."
    bedtools getfasta -fi ../input/common/mm10.fa -bed ${output_dir}/final_output/Sequences_${split}.bed -fo ${output_dir}/final_output/Sequences_${split}.fa -nameOnly
done

bedtools getfasta -fi ../input/common/mm10.fa -bed ${output_dir}/final_output/Sequences_Test_peaks_only.bed -fo ${output_dir}/final_output/Sequences_Test_peaks_only.fa -nameOnly

echo "Creating final model data..."
python 6_create_final_model_data.py ${output_dir}/final_output

echo "Data saved to ${output_dir}/final_output"

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "Elapsed time: ${elapsed_time} seconds"

rmdir ${output_dir}/tmp