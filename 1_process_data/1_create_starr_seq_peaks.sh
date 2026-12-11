#!/bin/bash

# ==========================================================================
# Resize peaks to sequence length and count reads in the new regions
# ==========================================================================

# Parameters
sequence_length=$1
output_dir=$2
no_resize=$3

reference_genome="../input/common/mm10.genome"
cpu_count=32

# Make temporary directory
tmp_dir="${output_dir}/tmp"
mkdir -p ${tmp_dir}

# Process peaks for each media condition
media_conditions=("sl" "2il")

for media_condition in "${media_conditions[@]}"
do
    starr_peaks="../input/${media_condition}/peaks/starr.seq.mesc.${media_condition}.mm10_peaks.narrowPeak"

    # Determine new filenames with no extension
    starr_peaks_output=$(basename "$starr_peaks")
    starr_peaks_output="${starr_peaks_output%.*}"

    # Do not resize peaks if set to 0
    if [ "$no_resize" -eq 0 ]; then
        echo "Skipping resizing for ${media_condition} peaks."
        cut -f1,2,3,4 $starr_peaks > ${tmp_dir}/${starr_peaks_output}.bed
    else
        # Find the midpoints of the peaks
        awk '{midpoint=(int($2)+int($3))/2;printf("%s\t%d\t%d\t%s\n",$1,midpoint,midpoint,$4)}' $starr_peaks > ${tmp_dir}/${starr_peaks_output}_midpoint.bed

        # Extend the peaks to the new length
        bedtools slop -i ${tmp_dir}/${starr_peaks_output}_midpoint.bed -g $reference_genome -b $((sequence_length/2)) > ${tmp_dir}/${starr_peaks_output}.bed
        rm ${tmp_dir}/${starr_peaks_output}_midpoint.bed
    fi

    # Get read counts for the 2iL peaks
    multiBamSummary BED-file --BED ${tmp_dir}/${starr_peaks_output}.bed \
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
        -o ${tmp_dir}/${starr_peaks_output}.results.npz \
        --samFlagExclude 1024 \
        --outRawCounts ${tmp_dir}/${starr_peaks_output}.raw_counts.tsv \
        -p ${cpu_count}

    # Remove single quotes and hashtags from the file
    awk '{gsub("\047", ""); gsub("#", ""); print $0}' ${tmp_dir}/${starr_peaks_output}.raw_counts.tsv > ${tmp_dir}/${starr_peaks_output}.raw_counts.tsv.tmp
    mv ${tmp_dir}/${starr_peaks_output}.raw_counts.tsv.tmp ${tmp_dir}/${starr_peaks_output}.raw_counts.tsv

    # Add id column using columns one to three separated by underscore
    awk -v OFS="\t" '{print $0, $1"_"$2"_"$3}' ${tmp_dir}/${starr_peaks_output}.raw_counts.tsv > ${tmp_dir}/${starr_peaks_output}.raw_counts.tsv.tmp
    mv ${tmp_dir}/${starr_peaks_output}.raw_counts.tsv.tmp ${tmp_dir}/${starr_peaks_output}.raw_counts.tsv

    # Add id column to bed file using columns one to three separated by underscore
    awk -v OFS="\t" '{print $0, $1"_"$2"_"$3}' ${tmp_dir}/${starr_peaks_output}.bed > ${tmp_dir}/${starr_peaks_output}.bed.tmp
    mv ${tmp_dir}/${starr_peaks_output}.bed.tmp ${tmp_dir}/${starr_peaks_output}.bed

    # Join the two files by the id column
    python 2a_join_by_id.py ${tmp_dir}/${starr_peaks_output}.raw_counts.tsv ${tmp_dir}/${starr_peaks_output}.bed ${tmp_dir}/${starr_peaks_output}.raw_counts.named.tsv
    
    # Clean up files
    rm ${tmp_dir}/${starr_peaks_output}.raw_counts.tsv
    rm ${tmp_dir}/${starr_peaks_output}.results.npz

    # Move the final output to the output directory
    mv ${tmp_dir}/${starr_peaks_output}.raw_counts.named.tsv ${output_dir}/${starr_peaks_output}.raw_counts.tsv
    mv ${tmp_dir}/${starr_peaks_output}.bed ${output_dir}/

done