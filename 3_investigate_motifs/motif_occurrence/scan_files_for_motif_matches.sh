#!/bin/bash

GENOME_FILE="../../input/common/mm10"
MOTIF_DB_FILE="../../input/common/motifs/JASPAR2022_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
MOTIF_EFFECT_FILE="../GIA/output/motif_effect_size.tsv"
OUTPUT_FOLDER="./output_ag/"

start_time=$(date +%s)
echo "==========================================================================="
echo "3_investigate_motifs/motif_occurrence | Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "---------------------------------------------------------------------------"
echo "  Genome prefix   : ${GENOME_FILE}"
echo "  Motif DB        : ${MOTIF_DB_FILE}"
echo "  GIA effect TSV  : ${MOTIF_EFFECT_FILE}"
echo "  Output folder   : ${OUTPUT_FOLDER}"
echo "==========================================================================="

states=("2il" "sl")

for state in "${states[@]}"; do
    echo "[${state}] Generating size-matched negative peaks (seed=1234)..."
    PEAK_FILE="../../input/${state}/peaks/starr.seq.mesc.${state}.mm10_peaks"
    NEGATIVE_PEAK_FILE="../../input/${state}/peaks/negative.${state}.mm10_peaks"

    bedtools shuffle -i ${PEAK_FILE}.narrowPeak -g ${GENOME_FILE}.genome -seed 1234 | awk -v OFS="\t" '{print $1, $2, $3, "negative_" NR}' > ${NEGATIVE_PEAK_FILE}.bed

    echo "[${state}] Extracting FASTA sequences for negative peaks..."
    bedtools getfasta -fi ${GENOME_FILE}.fa -bed ${NEGATIVE_PEAK_FILE}.bed -fo ${NEGATIVE_PEAK_FILE}.fa

    echo "[${state}] Scanning peaks for motif matches..."
    python scripts/1_scan_for_motif_matches.py ${PEAK_FILE}.fa ${MOTIF_DB_FILE} peaks_${state}_motif_matches.tsv ${OUTPUT_FOLDER}

    echo "[${state}] Scanning negative peaks for motif matches..."
    python scripts/1_scan_for_motif_matches.py ${NEGATIVE_PEAK_FILE}.fa ${MOTIF_DB_FILE} negative_${state}_motif_matches.tsv ${OUTPUT_FOLDER}

    echo "[${state}] Calculating motif occurrence log odds..."
    python scripts/2_calculate_motif_occurrence.py ${OUTPUT_FOLDER} ${OUTPUT_FOLDER}/motif_matches/peaks_${state}_motif_matches.tsv ${OUTPUT_FOLDER}/motif_matches/negative_${state}_motif_matches.tsv peaks_${state}_motif_occurrence.tsv --pos-fasta ${PEAK_FILE}.fa --neg-fasta ${NEGATIVE_PEAK_FILE}.fa
done

echo "[compare] Comparing motif occurrence and GIA effect sizes..."
python scripts/3_compare_motif_occurrence_and_effect.py ${OUTPUT_FOLDER}/motif_occurrence/peaks_2il_motif_occurrence.tsv ${OUTPUT_FOLDER}/motif_occurrence/peaks_sl_motif_occurrence.tsv ${MOTIF_EFFECT_FILE} ${OUTPUT_FOLDER}/ ${MOTIF_DB_FILE}

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "==========================================================================="
printf "3_investigate_motifs/motif_occurrence | Completed in %02d:%02d:%02d | Output: %s\n" \
  $((elapsed_time/3600)) $(((elapsed_time%3600)/60)) $((elapsed_time%60)) "${OUTPUT_FOLDER}"
echo "==========================================================================="