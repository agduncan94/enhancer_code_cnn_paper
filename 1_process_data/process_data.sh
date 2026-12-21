#!/bin/bash

# Prepare data for model training and evaluation
# Usage:
#   bash process_data.sh ./output/ [keep_intermediate: 0 or 1]

# Command line parameters
output_dir=${1:-"./output_ag_rc_full_val"} # Output directory for processed data
keep_intermediate=${2:-1} # 0 to delete intermediate/ after finishing, 1 to keep

# Common parameters
no_resize=1 # 0 to not resize, 1 to resize
flanking=1 # 0 to not include flanking regions, 1 to include
random=1 # 0 to not include random regions, 1 to include
open_chromatin=1 # 0 to not include open chromatin regions, 1 to include
num_sliding_windows=1
sequence_length=700

inter_dir="${output_dir}/intermediate"
splits_dir="${inter_dir}/splits"
final_dir="${output_dir}/final_output"

start_time=$(date +%s)

# Print header with high level info
echo "==========================================================================="
echo "1_process_data | Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "---------------------------------------------------------------------------"
echo "  Sequence length       : ${sequence_length} bp"
echo "  Output directory      : ${output_dir}"
echo "  Keep intermediate     : ${keep_intermediate}"
echo "  Resize peaks          : ${no_resize}"
echo "  Include flanking      : ${flanking} (windows: ${num_sliding_windows})"
echo "  Include random        : ${random}"
echo "  Include open chromatin: ${open_chromatin}"
echo "==========================================================================="

# Make output directories
mkdir -p "${final_dir}" "${splits_dir}"

# Run workflow
echo "[1/7] Processing STARR-seq peaks..."
bash scripts/1_create_starr_seq_peaks.sh ${sequence_length} "${inter_dir}" ${no_resize}

echo "[2/7] Processing flanking regions..."
bash scripts/2_create_flanking_regions.sh ${sequence_length} "${inter_dir}" ${num_sliding_windows}

echo "[3/7] Processing random regions..."
bash scripts/3_create_random_regions.sh ${sequence_length} "${inter_dir}"

echo "[4/7] Processing open chromatin regions..."
bash scripts/4_create_open_chromatin_regions.sh ${sequence_length} "${inter_dir}"

echo "[5/7] Computing DESeq2 activity and preparing splits..."
Rscript --vanilla --quiet scripts/5_getActivityDataForInputSequences.R ${sequence_length} "${inter_dir}" "${splits_dir}" ${flanking} ${random} ${open_chromatin} "${output_dir}" || exit 1

echo "[6/7] Extracting FASTA sequences for each split..."
splits=("Train" "Validation" "Test")
for split in "${splits[@]}"; do
    echo "      Creating FASTA for ${split} set..."
    bedtools getfasta -fi ../input/common/mm10.fa -bed "${splits_dir}/Sequences_${split}.bed" -fo "${splits_dir}/Sequences_${split}.fa" -nameOnly
done

bedtools getfasta -fi ../input/common/mm10.fa -bed "${splits_dir}/Sequences_Validation_peaks_only.bed" -fo "${splits_dir}/Sequences_Validation_peaks_only.fa" -nameOnly
bedtools getfasta -fi ../input/common/mm10.fa -bed "${splits_dir}/Sequences_Test_peaks_only.bed" -fo "${splits_dir}/Sequences_Test_peaks_only.fa" -nameOnly

echo "[7/7] Creating final model data TSVs..."
python scripts/6_create_final_model_data.py "${splits_dir}" --out-dir "${final_dir}" --rc

if [ "${keep_intermediate}" -eq 0 ]; then
    echo "      Cleaning up intermediate files..."
    rm -rf "${inter_dir}"
else
    mkdir -p "${inter_dir}/beds" "${inter_dir}/counts"
    mv "${inter_dir}"/*.bed "${inter_dir}/beds/" 2>/dev/null || true
    mv "${inter_dir}"/*.raw_counts.tsv "${inter_dir}/counts/" 2>/dev/null || true
    rmdir "${inter_dir}/tmp" 2>/dev/null || true
fi

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "==========================================================================="
printf "1_process_data | Completed in %02d:%02d:%02d | Output: %s\n" \
  $((elapsed_time/3600)) $(( (elapsed_time%3600)/60 )) $((elapsed_time%60)) "${final_dir}"
echo "==========================================================================="
