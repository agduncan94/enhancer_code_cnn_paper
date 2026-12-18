# ####################################################################################################################
# 1_count_overlap_of_peaks_with_pluripotent_tfs.py
#
# Counts the overlap of DeepSTARR peaks with pluripotent TF ChIP-seq peaks.
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pybedtools import BedTool
from tqdm import tqdm

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

plt.rcParams.update({'font.size': 15})
plt.rcParams['figure.constrained_layout.use'] = True

# ====================================================================================================================
# Helper functions
# ====================================================================================================================

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Count the overlap of DeepSTARR peaks with pluripotent TF ChIP-seq peaks."
    )
    parser.add_argument(
        "--tf-bed-folder",
        default="../../input/common/tfs/pluripotent_tfs/",
        help="Directory containing pluripotent TF ChIP-seq .bed files.",
    )
    parser.add_argument(
        "--peaks-2il",
        default="../../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.narrowPeak",
        help="Path to 2iL STARR-seq peaks file.",
    )
    parser.add_argument(
        "--peaks-sl",
        default="../../input/sl/peaks/starr.seq.mesc.sl.mm10_peaks.narrowPeak",
        help="Path to SL STARR-seq peaks file.",
    )
    parser.add_argument(
        "--output-folder",
        default="./output/",
        help="Directory to write overlap tables and figures.",
    )
    return parser.parse_args()


def count_overlaps(starr_peaks_file, tf_bed_folder, output_file):
    """Count binary overlaps between STARR-seq peaks and TF ChIP-seq BED files."""
    starr_peaks = BedTool(starr_peaks_file)
    tf_files = sorted(f for f in os.listdir(tf_bed_folder) if f.endswith(".bed"))

    results_df = starr_peaks.to_dataframe(
        usecols=[0, 1, 2, 3],
        names=["chrom", "start", "end", "name"],
    )

    for tf_file in tqdm(tf_files, desc="Intersecting TF BEDs"):
        tf_path = os.path.join(tf_bed_folder, tf_file)
        tf_name = os.path.splitext(tf_file)[0].split("_")[0]

        # bedtools intersect -c appends the overlap count as the last field
        annotated = starr_peaks.intersect(tf_path, c=True)
        counts = [1 if int(f.fields[-1]) > 0 else 0 for f in annotated]
        results_df[tf_name] = counts

    results_df.to_csv(output_file, sep="\t", index=False)
    return results_df


def plot_overlap_histogram(starr_seq_2il, starr_seq_sl, figure_folder):
    """Plot the proportion of peaks overlapping N pluripotent TFs for 2iL and SL."""
    bin_counts_2il = starr_seq_2il["total_tf_overlaps"].value_counts(normalize=True).sort_index()
    bin_counts_sl = starr_seq_sl["total_tf_overlaps"].value_counts(normalize=True).sort_index()
    bins = sorted(set(bin_counts_2il.index).union(set(bin_counts_sl.index)))

    bar_width = 0.4
    offset = bar_width / 2

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(
        np.array(bins) - offset,
        [bin_counts_2il.get(b, 0) for b in bins],
        width=bar_width,
        color="steelblue",
        alpha=0.6,
        label="2iL",
    )
    ax.bar(
        np.array(bins) + offset,
        [bin_counts_sl.get(b, 0) for b in bins],
        width=bar_width,
        color="orange",
        alpha=0.6,
        label="SL",
    )

    ax.set_xlabel("Number of Unique\nPluripotent TF Bound")
    ax.set_ylabel("Proportion of STARR-seq Peaks")
    ax.set_xticks(bins)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.6)

    fig.savefig(os.path.join(figure_folder, "tf_overlap_histogram.png"), dpi=300)
    fig.savefig(os.path.join(figure_folder, "tf_overlap_histogram.svg"), dpi=300, format="svg")
    plt.close(fig)


# ====================================================================================================================
# Main code
# ====================================================================================================================

def main():
    args = parse_args()
    figure_folder = os.path.join(args.output_folder, "figures")
    count_folder = os.path.join(args.output_folder, "overlap_counts")

    os.makedirs(figure_folder, exist_ok=True)
    os.makedirs(count_folder, exist_ok=True)

    print("===================================================================")
    print("Counting Overlaps of STARR-seq Peaks with Pluripotent TFs")
    print(f"STARR-seq 2iL Peaks: {args.peaks_2il}")
    print(f"STARR-seq SL Peaks: {args.peaks_sl}")
    print(f"TF BED Folder: {args.tf_bed_folder}")
    print(f"Output Folder: {args.output_folder}")
    print("===================================================================")

    print("Counting overlaps of STARR-seq 2iL peaks with pluripotent TFs...")
    starr_seq_2il = count_overlaps(
        args.peaks_2il,
        args.tf_bed_folder,
        os.path.join(count_folder, "overlap_counts_2il.tsv"),
    )
    print("Counting overlaps of STARR-seq SL peaks with pluripotent TFs...")
    starr_seq_sl = count_overlaps(
        args.peaks_sl,
        args.tf_bed_folder,
        os.path.join(count_folder, "overlap_counts_sl.tsv"),
    )

    # Count total overlapping TFs across TF columns (columns 4 and beyond)
    starr_seq_2il["total_tf_overlaps"] = starr_seq_2il.iloc[:, 4:].sum(axis=1)
    starr_seq_sl["total_tf_overlaps"] = starr_seq_sl.iloc[:, 4:].sum(axis=1)

    plot_overlap_histogram(starr_seq_2il, starr_seq_sl, figure_folder)


if __name__ == "__main__":
    main()