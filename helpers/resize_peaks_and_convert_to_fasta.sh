#!/usr/bin/env bash
set -euo pipefail

# Check for required arguments
if [ "$#" -ne 5 ]; then
    echo "Usage: $0 <input.bed> <chromosomes.genome> <mm10.fa> <output.fasta> <output.bed>"
    exit 1
fi

INPUT_BED="$1"
GENOME_FILE="$2"
GENOME_FASTA="$3"
OUTPUT_FASTA="$4"
OUTPUT_BED="$5"

FLANK=350

awk -v OFS="\t" '{
    mid = int(($2 + $3) / 2);
    print $1, mid, mid, $4;
}' "$INPUT_BED" \
| bedtools slop -i - -g "$GENOME_FILE" -b "$FLANK" \
| tee "$OUTPUT_BED" \
| bedtools getfasta -name -fi "$GENOME_FASTA" -bed - -fo "$OUTPUT_FASTA"

echo "FASTA extraction complete: $OUTPUT_FASTA"
echo "BED file with resized peaks complete: $OUTPUT_BED"