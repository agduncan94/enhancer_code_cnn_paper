#!/bin/bash

TF_BED_FOLDER="../../input/common/tfs/pluripotent_tfs/"
PEAKS_2IL="../../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.narrowPeak"
PEAKS_SL="../../input/sl/peaks/starr.seq.mesc.sl.mm10_peaks.narrowPeak"
OUTPUT_FOLDER="./output_ag/"

start_time=$(date +%s)
echo "==========================================================================="
echo "3_investigate_motifs/tf_overlap | Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "---------------------------------------------------------------------------"
echo "  STARR-seq 2iL peaks : ${PEAKS_2IL}"
echo "  STARR-seq SL peaks  : ${PEAKS_SL}"
echo "  TF BED folder       : ${TF_BED_FOLDER}"
echo "  Output folder       : ${OUTPUT_FOLDER}"
echo "==========================================================================="

mkdir -p "$OUTPUT_FOLDER"

echo "[1/1] Counting overlaps with pluripotent TFs..."
python scripts/1_count_overlap_of_peaks_with_pluripotent_tfs.py \
  --tf-bed-folder "$TF_BED_FOLDER" \
  --peaks-2il "$PEAKS_2IL" \
  --peaks-sl "$PEAKS_SL" \
  --output-folder "$OUTPUT_FOLDER"

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "==========================================================================="
printf "3_investigate_motifs/tf_overlap | Completed in %02d:%02d:%02d | Output: %s\n" \
  $((elapsed_time/3600)) $(((elapsed_time%3600)/60)) $((elapsed_time%60)) "${OUTPUT_FOLDER}"
echo "==========================================================================="
