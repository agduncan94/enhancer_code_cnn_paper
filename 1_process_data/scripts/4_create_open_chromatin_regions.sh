#!/bin/bash

# Create open chromatin regions and count reads

# Parameters
sequence_length=$1
output_dir=$2
cpu_count=${3:-32}
downsampled_open_chromatin=50000

# Make temporary directory
tmp_dir="${output_dir}/tmp"
mkdir -p ${tmp_dir}

reference_genome="../input/common/mm10.genome"
output_file="${tmp_dir}/open.chromatin.regions.${sequence_length}bp"

# Download open chromatin regions (distinct ENCODE datasets; add additional tissues if needed)
forebrain="https://www.encodeproject.org/files/ENCFF845WSI/@@download/ENCFF845WSI.bed.gz"
heart="https://www.encodeproject.org/files/ENCFF377TWI/@@download/ENCFF377TWI.bed.gz"
lung="https://www.encodeproject.org/files/ENCFF199QEJ/@@download/ENCFF199QEJ.bed.gz"

curl -L ${forebrain} -o "${tmp_dir}/forebrain.bed.gz" -s
gzip -df "${tmp_dir}/forebrain.bed.gz"

curl -L ${heart} -o "${tmp_dir}/heart.bed.gz" -s
gzip -df "${tmp_dir}/heart.bed.gz"

curl -L ${lung} -o "${tmp_dir}/lung.bed.gz" -s
gzip -df "${tmp_dir}/lung.bed.gz"

# Combine and merge to reduce
cat "${tmp_dir}/forebrain.bed" "${tmp_dir}/heart.bed" "${tmp_dir}/lung.bed" > ${output_file}.bed
rm "${tmp_dir}/forebrain.bed" "${tmp_dir}/heart.bed" "${tmp_dir}/lung.bed"

# Merge the regions
sort -k1,1 -k2,2n ${output_file}.bed > ${output_file}.sorted.bed
bedtools merge -i ${output_file}.sorted.bed > ${output_file}.merged.bed
rm ${output_file}.bed
rm ${output_file}.sorted.bed

# Resize to 700bp (bedtools merge outputs 3 columns, so add region ID in col 4)
awk -v OFS="\t" '{midpoint=int(($2+$3)/2); print $1, midpoint, midpoint, "open_chromatin_"NR}' ${output_file}.merged.bed > ${output_file}.midpoint.bed

# Extend the peaks to the new length
bedtools slop -i ${output_file}.midpoint.bed -g ${reference_genome} -b $((sequence_length/2)) > ${output_file}.bed
rm ${output_file}.midpoint.bed

# Sample open_chromatin number of regions from the merged file with shuf
#shuf -n ${open_chromatin} ${output_file}.bed > ${output_file}_sampled.bed
#mv ${output_file}_sampled.bed ${output_file}.bed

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
echo "[4_create_open_chromatin_regions] Regions before coverage filter: $(($(wc -l < ${output_file}.raw_counts.tsv) - 1))"
awk 'NR==1; NR > 1 && $4 + $5 > 5 && $8 + $9 > 5 {print $0}' ${output_file}.raw_counts.tsv > ${output_file}.raw_counts.tsv.filtered
echo "[4_create_open_chromatin_regions] Regions after coverage filter: $(($(wc -l < ${output_file}.raw_counts.tsv.filtered) - 1))"

# Sample open_chromatin_regions from the filtered file
echo "[4_create_open_chromatin_regions] Downsampling to ${downsampled_open_chromatin} open chromatin regions..."
awk -v max_regions=${downsampled_open_chromatin} 'NR==1; NR > 1 && NR <= max_regions + 1 {print $0}' ${output_file}.raw_counts.tsv.filtered > ${output_file}.raw_counts.tsv
echo "[4_create_open_chromatin_regions] Regions after downsampling: $(($(wc -l < ${output_file}.raw_counts.tsv) - 1))"

# Remove single quotes and hashtags from the file
awk '{gsub("\047", ""); gsub("#", ""); print $0}' ${output_file}.raw_counts.tsv > ${output_file}.raw_counts.tsv.filtered.tmp
mv ${output_file}.raw_counts.tsv.filtered.tmp ${output_file}.raw_counts.tsv.filtered

# Add new column name of the form "open_chromatin_region_1", "open_chromatin_region_2", etc. to the first column, though the first column is the header
awk -v OFS="\t" 'NR==1 {print "name", $0} NR > 1 {print "open_chromatin_region_"NR-1, $0}' ${output_file}.raw_counts.tsv.filtered > ${output_file}.raw_counts.tsv.filtered.tmp
mv ${output_file}.raw_counts.tsv.filtered.tmp ${output_file}.raw_counts.named.tsv

# Remove the intermediate files
rm ${output_file}.npz
rm ${output_file}.raw_counts.tsv
rm ${output_file}.raw_counts.tsv.filtered
rm ${output_file}.merged.bed
mv ${output_file}.raw_counts.named.tsv ${output_dir}/starr.seq.mesc.mm10_open_chromatin.raw_counts.tsv
mv ${output_file}.bed ${output_dir}/starr.seq.mesc.mm10_open_chromatin.bed