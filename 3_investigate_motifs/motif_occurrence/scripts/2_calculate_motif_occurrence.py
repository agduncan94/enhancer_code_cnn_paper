# ####################################################################################################################
# 2_calculate_motif_occurrence.py
#
# Calculate the motif occurrence log2 odds ratio and FDR-adjusted p-value from motif match data.
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import argparse
import os

import numpy as np
import pandas as pd
import scipy.stats as stats
from statsmodels.stats.multitest import multipletests

# ====================================================================================================================
# Helper functions
# ====================================================================================================================


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Calculate motif occurrence log2 odds ratio between positive and negative peaks."
    )
    parser.add_argument("output_folder", help="Base output directory.")
    parser.add_argument("motif_matches_pos_path", help="TSV of motif matches in positive peaks.")
    parser.add_argument("motif_matches_neg_path", help="TSV of motif matches in negative peaks.")
    parser.add_argument("output_name", help="Output filename (saved under <output_folder>/motif_occurrence/).")
    parser.add_argument(
        "--pos-fasta",
        default=None,
        help="Optional FASTA file for positive peaks to determine exact total sequence count.",
    )
    parser.add_argument(
        "--neg-fasta",
        default=None,
        help="Optional FASTA file for negative peaks to determine exact total sequence count.",
    )
    return parser.parse_args()


def count_fasta_sequences(fasta_path):
    """Count the number of FASTA records in a file."""
    with open(fasta_path, "r") as f:
        return sum(1 for line in f if line.startswith(">"))


def calculate_log_odds(pos_matches, pos_total, neg_matches, neg_total):
    """Compute Fisher's exact test p-value and log2 odds ratio."""
    pos_non_matches = max(0, pos_total - pos_matches)
    neg_non_matches = max(0, neg_total - neg_matches)
    contingency_table = [[pos_matches, pos_non_matches], [neg_matches, neg_non_matches]]

    odds_ratio, p_value = stats.fisher_exact(contingency_table)
    return np.log2(odds_ratio), p_value


def collapse_best_match_per_sequence(matches_df, count_col_name):
    """Keep the highest-scoring hit per (sequence_id, motif_id) and count matched sequences per motif."""
    if matches_df.empty:
        return pd.DataFrame(columns=["motif_id", count_col_name])

    idx = matches_df.groupby(["sequence_id", "motif_id"])["score"].idxmax()
    best_df = matches_df.loc[idx]
    return best_df.groupby("motif_id").size().reset_index(name=count_col_name)


# ====================================================================================================================
# Main code
# ====================================================================================================================


def main():
    args = parse_args()
    motif_occurrence_folder = os.path.join(args.output_folder, "motif_occurrence")
    os.makedirs(motif_occurrence_folder, exist_ok=True)

    starr_df = pd.read_csv(args.motif_matches_pos_path, sep="\t")
    starr_neg_df = pd.read_csv(args.motif_matches_neg_path, sep="\t")

    pos_total = (
        count_fasta_sequences(args.pos_fasta)
        if args.pos_fasta
        else starr_df["sequence_id"].nunique()
    )
    neg_total = (
        count_fasta_sequences(args.neg_fasta)
        if args.neg_fasta
        else starr_neg_df["sequence_id"].nunique()
    )

    pos_counts_df = collapse_best_match_per_sequence(starr_df, "pos_matches")
    neg_counts_df = collapse_best_match_per_sequence(starr_neg_df, "neg_matches")

    starr_merged_df = pd.merge(pos_counts_df, neg_counts_df, on="motif_id", how="outer").fillna(0)
    starr_merged_df["pos_matches"] = starr_merged_df["pos_matches"].astype(int)
    starr_merged_df["neg_matches"] = starr_merged_df["neg_matches"].astype(int)

    starr_merged_df[["log_odds", "p_value"]] = starr_merged_df.apply(
        lambda row: calculate_log_odds(
            row["pos_matches"], pos_total, row["neg_matches"], neg_total
        ),
        axis=1,
        result_type="expand",
    )

    _, p_values_corrected, _, _ = multipletests(
        starr_merged_df["p_value"], alpha=0.05, method="fdr_bh"
    )
    starr_merged_df["FDR_p_value"] = p_values_corrected

    output_path = os.path.join(motif_occurrence_folder, args.output_name)
    starr_merged_df.to_csv(output_path, sep="\t", index=False)
    print(
        f"[2_calculate_motif_occurrence] Saved {len(starr_merged_df)} motifs "
        f"(pos={pos_total:,}, neg={neg_total:,}) to {output_path}"
    )


if __name__ == "__main__":
    main()