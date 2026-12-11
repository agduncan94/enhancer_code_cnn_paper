# ####################################################################################################################
# 1_count_overlap_of_peaks_with_pluripotent_tfs.py
#
# Counts the overlap of DeepSTARR peaks with pluripotent TF ChIP-seq peaks.
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

from pybedtools import BedTool
import sys
import os
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

tf_bed_folder = "../../input/common/tfs/pluripotent_tfs/"
starr_seq_peaks_2il_file = "../../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.narrowPeak"
starr_seq_peaks_sl_file = "../../input/sl/peaks/starr.seq.mesc.sl.mm10_peaks.narrowPeak"
output_folder = "./output/"

# Make output folder if it doesn't exist
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Update font size by 1.25x
plt.rcParams.update({'font.size': 15})
plt.rcParams['figure.constrained_layout.use'] = True

# Print header with parameters
print("===================================================================")
print("Counting Overlaps of STARR-seq Peaks with Pluripotent TFs")
print(f"STARR-seq 2iL Peaks: {starr_seq_peaks_2il_file}")
print(f"STARR-seq SL Peaks: {starr_seq_peaks_sl_file}")
print(f"TF BED Folder: {tf_bed_folder}")
print(f"Output Folder: {output_folder}")
print("===================================================================")

# ====================================================================================================================
# Helper functions
# ====================================================================================================================

def count_overlaps(starr_peaks_file, tf_bed_folder, output_file):
    starr_peaks = BedTool(starr_peaks_file)

    tf_files = {f: BedTool(os.path.join(tf_bed_folder, f))
                for f in os.listdir(tf_bed_folder) if f.endswith('.bed')}
    
    results_df = starr_peaks.to_dataframe(names=['chrom', 'start', 'end', 'name'])

    for tf_file in tqdm(tf_files):
        tf_path = os.path.join(tf_bed_folder, tf_file)
        tf_name = os.path.splitext(tf_file)[0].split("_")[0]

        # bedtools intersect -c: append count column
        annotated = starr_peaks.intersect(tf_path, c=True)

        # Extract the count column
        counts = [int(f.fields[-1]) for f in annotated]

        results_df[tf_name] = counts

    # If counts > 1, set to 1 (binary overlap)
    for tf_file in tf_files:
        tf_name = os.path.splitext(tf_file)[0].split("_")[0]
        results_df[tf_name] = results_df[tf_name].apply(lambda x: 1 if x > 0 else 0)

    results_df.to_csv(output_file, sep="\t", index=False)
    return results_df

# ====================================================================================================================
# Main code
# ====================================================================================================================

print("Counting overlaps of STARR-seq 2iL peaks with pluripotent TFs...")
starr_seq_2il = count_overlaps(starr_seq_peaks_2il_file, tf_bed_folder, os.path.join(output_folder, "overlap_counts_2il.tsv"))
print("Counting overlaps of STARR-seq SL peaks with pluripotent TFs...")
starr_seq_sl = count_overlaps(starr_seq_peaks_sl_file, tf_bed_folder, os.path.join(output_folder, "overlap_counts_sl.tsv"))

# Add a total column counting number of TFs (columns 4 and beyond)
starr_seq_2il['total_tf_overlaps'] = starr_seq_2il.iloc[:, 4:].sum(axis=1)
starr_seq_sl['total_tf_overlaps'] = starr_seq_sl.iloc[:, 4:].sum(axis=1)

# Get histogram bin counts for each dataset
bin_counts_2iL = starr_seq_2il["total_tf_overlaps"].value_counts(normalize=True).sort_index()
bin_counts_SL = starr_seq_sl["total_tf_overlaps"].value_counts(normalize=True).sort_index()

# Get the unique bin positions
bins = sorted(set(bin_counts_2iL.index).union(set(bin_counts_SL.index)))

# Compute offsets for staggered bars
bar_width = 0.4
offset = bar_width / 2

# Plot histogram for both datasets
plt.figure(figsize=(5, 4))

# Plot dataset 1 (2iL) - shifted slightly left
plt.bar(np.array(bins) - offset, [bin_counts_2iL.get(b, 0) for b in bins],
        width=bar_width, color="steelblue", alpha=0.6, label="2iL")

# Plot dataset 2 (SL) - shifted slightly right
plt.bar(np.array(bins) + offset, [bin_counts_SL.get(b, 0) for b in bins],
        width=bar_width, color="orange", alpha=0.6, label="SL")

# Set labels and ensure integer values on the x-axis
plt.xlabel("Number of Unique\nPluripotent TF Bound")
plt.ylabel("Proportion of STARR-seq Peaks")
plt.xticks(bins)  # Ensure correct bin placement

plt.legend()  # Add legend to differentiate datasets
plt.grid(axis="y", linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig(output_folder + "/tf_overlap_histogram.png")
plt.savefig(output_folder + "/tf_overlap_histogram.svg", dpi=300, format='svg')
plt.close()