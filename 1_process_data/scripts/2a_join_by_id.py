import argparse
import pandas as pd

"""Joins raw read counts with BED region names by chr_start_end."""

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Join raw read counts with BED region names by chr_start_end.")
    parser.add_argument("count_file", help="Path to raw counts TSV file.")
    parser.add_argument("bed_file", help="Path to BED file with chr_start_end ID column.")
    parser.add_argument("merged_file", help="Output path for merged TSV.")
    return parser.parse_args()


def main():
    args = parse_args()

    counts = pd.read_csv(args.count_file, sep="\t", header=0)
    counts = counts.drop(columns=["chr", "start", "end"])

    bed = pd.read_csv(args.bed_file, sep="\t", header=None)
    bed.columns = ["chr", "start", "end", "name", "chr_start_end"]

    duplicates_bed = bed[bed.duplicated(subset=["chr_start_end"], keep=False)]
    if not duplicates_bed.empty:
        print(f"Warning: found {len(duplicates_bed)} duplicate coordinate rows in {args.bed_file}")

    merged = pd.merge(bed, counts, on="chr_start_end", how="inner")
    merged.to_csv(args.merged_file, sep="\t", index=False)


if __name__ == "__main__":
    main()