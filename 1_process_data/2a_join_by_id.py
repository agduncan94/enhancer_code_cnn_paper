import pandas as pd
import numpy as np
import sys

# Get command line arguments
count_file = sys.argv[1]
bed_file = sys.argv[2]

# Read the count file
counts = pd.read_csv(count_file, sep="\t", header=0)
counts = counts.drop(columns=["chr", "start", "end"])

# Read the bed file
bed = pd.read_csv(bed_file, sep="\t", header=None)
bed.columns = ["chr", "start", "end", "name", "chr_start_end"]

# Check for duplicates in the bed file
duplicates_bed = bed[bed.duplicated(subset=["chr_start_end"], keep=False)]

# Merge the counts and bed dataframes
merged = pd.merge(bed, counts, on="chr_start_end", how="inner")

# Save the merged dataframe to a new file
merged_file = sys.argv[3]
merged.to_csv(merged_file, sep="\t", index=False)