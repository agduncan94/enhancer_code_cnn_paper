#!/bin/bash

# ==========================================================================
# Create flanking regions for 2iL and SL peaks and count reads
# ==========================================================================

# Parameters
sequence_length=$1
output_dir=$2
num_sliding_windows=$3
default_shift_value=150
cpu_count=14

# Input files
media_conditions=("sl" "2il")
sides=("upstream" "downstream")

# Make temporary directory
tmp_dir="${output_dir}/tmp"
mkdir -p ${tmp_dir}

# Process peaks for each media condition
for media_condition in "${media_conditions[@]}"
do
  starr_peaks="${output_dir}/starr.seq.mesc.${media_condition}.mm10_peaks.bed"
  starr_peaks_combined="${tmp_dir}/starr.seq.mesc.${media_condition}.mm10_peaks.shifted"

  for side in "${sides[@]}"
  do

    for i in $(seq 1 $num_sliding_windows)
    do
      # Determine new filenames with no extension
      starr_peaks_name=$(basename "$starr_peaks")
      starr_peaks_name="${starr_peaks_name%.*}"

      shift_value=$((default_shift_value * i))
      
      starr_peaks_output="${tmp_dir}/${starr_peaks_name}.shifted_${side}_${shift_value}bp.bed"

      # If upstream, shift to the left
      if [ "$side" == "upstream" ]; then
        shift_value=$((shift_value * -1))
      fi

      bedtools shift -s ${shift_value} -g ../input/common/mm10.genome -i $starr_peaks > $starr_peaks_output

      # Get absolute value of shift
      if [ "$shift_value" -lt 0 ]; then
        abs_shift_value=$((shift_value * -1))
      else
        abs_shift_value=$shift_value
      fi

      awk -v side="$side" -v shift_value="$abs_shift_value" -v OFS="\t" '{print $1, $2, $3, $4"_shifted_"side"_"shift_value"bp"}' $starr_peaks_output > $starr_peaks_output.tmp
      mv $starr_peaks_output.tmp $starr_peaks_output

      cat $starr_peaks_output >> ${starr_peaks_combined}.bed
      rm $starr_peaks_output
    done
  done

  # Get read counts for the shifted regions
  multiBamSummary BED-file --BED ${starr_peaks_combined}.bed \
    --bamfiles ../input/2il/bams/starr_seq.input.2il.no_dups.rep1.bam \
              ../input/2il/bams/starr_seq.input.2il.no_dups.rep2.bam \
              ../input/sl/bams/starr_seq.input.sl.no_dups.rep1.bam \
              ../input/sl/bams/starr_seq.input.sl.no_dups.rep2.bam \
              ../input/2il/bams/starr_seq.output.2il.no_dups.rep1.bam \
              ../input/2il/bams/starr_seq.output.2il.no_dups.rep2.bam \
              ../input/sl/bams/starr_seq.output.sl.no_dups.rep1.bam \
              ../input/sl/bams/starr_seq.output.sl.no_dups.rep2.bam \
      --labels 2iL_input_rep1 \
              2iL_input_rep2 \
              SL_input_rep1 \
              SL_input_rep2 \
              2iL_output_rep1 \
              2iL_output_rep2 \
              SL_output_rep1 \
              SL_output_rep2 \
      -o ${starr_peaks_combined}.npz \
      --samFlagExclude 1024 \
      --outRawCounts ${starr_peaks_combined}.raw_counts.tsv \
      -p ${cpu_count}

  # Remove single quotes and hashtags from the file
  awk '{gsub("\047", ""); gsub("#", ""); print $0}' ${starr_peaks_combined}.raw_counts.tsv > ${starr_peaks_combined}.raw_counts.tsv.tmp
  mv ${starr_peaks_combined}.raw_counts.tsv.tmp ${starr_peaks_combined}.raw_counts.tsv

  # Add id column using columns one to three separated by underscore
  awk -v OFS="\t" '{print $0, $1"_"$2"_"$3}' ${starr_peaks_combined}.raw_counts.tsv > ${starr_peaks_combined}.raw_counts.tsv.tmp
  mv ${starr_peaks_combined}.raw_counts.tsv.tmp ${starr_peaks_combined}.raw_counts.tsv

  # Add id column to bed file
  awk -v OFS="\t" '{print $0, $1"_"$2"_"$3}' ${starr_peaks_combined}.bed > ${starr_peaks_combined}.bed.tmp
  mv ${starr_peaks_combined}.bed.tmp ${starr_peaks_combined}.bed

  # Join the two files by the id column
  python 2a_join_by_id.py "${starr_peaks_combined}.raw_counts.tsv" "${starr_peaks_combined}.bed" "${starr_peaks_combined}.raw_counts.named.tsv"

  # Remove files
  rm ${starr_peaks_combined}.npz
  rm ${starr_peaks_combined}.raw_counts.tsv
  mv ${starr_peaks_combined}.raw_counts.named.tsv ${output_dir}/starr.seq.mesc.${media_condition}.mm10_peaks.shifted.raw_counts.tsv
  mv ${starr_peaks_combined}.bed ${output_dir}/starr.seq.mesc.${media_condition}.mm10_peaks.shifted.bed
done