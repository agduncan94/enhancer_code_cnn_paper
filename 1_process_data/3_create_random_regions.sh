#!/bin/bash

# ==========================================================================
# Create random regions and count reads
# ==========================================================================

# Parameters
sequence_length=$1
output_dir=$2
cpu_count=32

# Make temporary directory
tmp_dir="${output_dir}/tmp"
mkdir -p ${tmp_dir}

# Number of random regions to create (This is higher as we will filter out regions with no read counts)
random_regions=200000

reference_genome="../input/common/mm10.genome"

output_file="${tmp_dir}/starr.seq.mesc.mm10_random_regions.${sequence_length}bp"

# Create random regions in the mouse genome with bedtools
bedtools random -seed 1234 -g ${reference_genome} -l ${sequence_length} -n ${random_regions} > ${output_file}.bed

# Get read counts for the random
multiBamSummary BED-file --BED ${output_file}.bed \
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
    -o ${output_file}.npz \
    --samFlagExclude 1024 \
    --outRawCounts ${output_file}.raw_counts.tsv \
    -p ${cpu_count}

# Filter out regions with insufficient input coverage (read counts less than 5)
echo "Number of random regions before filtering: $(($(wc -l < ${output_file}.raw_counts.tsv)))"
awk 'NR==1; NR > 1 && $4 + $5 > 5 && $8 + $9 > 5 {print $0}' ${output_file}.raw_counts.tsv > ${output_file}.raw_counts.tsv.filtered
echo "Number of random regions after filtering: $(($(wc -l < ${output_file}.raw_counts.tsv.filtered)))"

# Sample 50,000 regions from the filtered file
downsampled_random_regions=50000

echo "Downsampling to ${downsampled_random_regions} random regions..."
awk -v max_regions=${downsampled_random_regions} 'NR==1; NR > 1 && NR <= max_regions + 1 {print $0}' ${output_file}.raw_counts.tsv.filtered > ${output_file}.raw_counts.tsv
echo "Number of random regions after downsampling: $(($(wc -l < ${output_file}.raw_counts.tsv)))"

# Remove the intermediate files
rm ${output_file}.npz

# Remove single quotes and hashtags from the file
awk '{gsub("\047", ""); gsub("#", ""); print $0}' ${output_file}.raw_counts.tsv > ${output_file}.raw_counts.tsv.tmp
mv ${output_file}.raw_counts.tsv.tmp ${output_file}.raw_counts.tsv
rm ${output_file}.raw_counts.tsv.filtered

# Add column of the form "random_region_1", "random_region_2", etc. to the first column, though the first column is the header
awk -v OFS="\t" 'NR==1 {print "name", $0} NR > 1 {print "random_region_"NR-1, $0}' ${output_file}.raw_counts.tsv > ${output_file}.raw_counts.tsv.tmp
mv ${output_file}.raw_counts.tsv.tmp ${output_file}.raw_counts.tsv

# Remove the intermediate files
mv ${output_file}.bed ${output_dir}/starr.seq.mesc.mm10_random_regions.bed
mv ${output_file}.raw_counts.tsv ${output_dir}/starr.seq.mesc.mm10_random_regions.raw_counts.tsv