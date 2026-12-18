#!/bin/bash

GENOME_FILE="../../input/common/mm10"
MOTIF_DB_FILE="../../input/common/motifs/JASPAR2022_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
MOTIF_EFFECT_FILE="../GIA/output/motif_effect_size.tsv"
OUTPUT_FOLDER="./output/"

start_time=$(date +%s)
echo "Starting motif occurrence analysis at $(date)"

states=("2il" "sl")

for state in "${states[@]}"; do
    echo "Processing state: $state"

    PEAK_FILE="../../input/${state}/peaks/starr.seq.mesc.${state}.mm10_peaks"
    NEGATIVE_PEAK_FILE="../../input/${state}/peaks/negative.${state}.mm10_peaks"

    echo "Creating size matched negative peaks"
    bedtools shuffle -i ${PEAK_FILE}.narrowPeak -g ${GENOME_FILE}.genome -seed 1234 | awk -v OFS="\t" '{print $1, $2, $3, "negative_" NR}' > ${NEGATIVE_PEAK_FILE}.bed

    echo "Getting fasta sequences for size matched negative peaks"
    bedtools getfasta -fi ${GENOME_FILE}.fa -bed ${NEGATIVE_PEAK_FILE}.bed -fo ${NEGATIVE_PEAK_FILE}.fa

    echo "Scanning peaks for motif matches"
    python 1_scan_for_motif_matches.py ${PEAK_FILE}.fa ${MOTIF_DB_FILE} peaks_${state}_motif_matches.tsv ${OUTPUT_FOLDER}

    echo "Scanning size matched negative peaks for motif matches"
    python 1_scan_for_motif_matches.py ${NEGATIVE_PEAK_FILE}.fa ${MOTIF_DB_FILE} negative_${state}_motif_matches.tsv ${OUTPUT_FOLDER}

    echo "Calculating motif occurrence in the peaks and size matched negative"
    python 2_calculate_motif_occurrence.py ${OUTPUT_FOLDER} ${OUTPUT_FOLDER}/motif_matches/peaks_${state}_motif_matches.tsv ${OUTPUT_FOLDER}/motif_matches/negative_${state}_motif_matches.tsv peaks_${state}_motif_occurrence.tsv --pos-fasta ${PEAK_FILE}.fa --neg-fasta ${NEGATIVE_PEAK_FILE}.fa
done

echo "Comparing motif occurrence and effect"
python 3_compare_motif_occurrence_and_effect.py ${OUTPUT_FOLDER}/motif_occurrence/peaks_2il_motif_occurrence.tsv ${OUTPUT_FOLDER}/motif_occurrence/peaks_sl_motif_occurrence.tsv ${MOTIF_EFFECT_FILE} ${OUTPUT_FOLDER}/ ${MOTIF_DB_FILE}

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "Motif occurrence analysis completed at $(date)"
printf "Elapsed time: %02d:%02d:%02d\n" $((elapsed_time/3600)) $(( (elapsed_time%3600)/60 )) $((elapsed_time%60))