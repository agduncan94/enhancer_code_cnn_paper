# ####################################################################################################################
# 5_calculate_motif_occurrence.py
#
# Calculate the motif occurrence log odds from motif match data
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import numpy as np
import pandas as pd
import scipy.stats as stats
import statistics
from tqdm import tqdm
from statsmodels.stats.multitest import multipletests
import sys
import os

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

output_folder = sys.argv[1]
motif_matches_pos_path = sys.argv[2]
motif_matches_neg_path = sys.argv[3]
output_name = sys.argv[4]

# Make output folder if it does not exist
motif_occurrence_folder = os.path.join(output_folder, "motif_occurrence")

if not os.path.exists(motif_occurrence_folder):
    os.makedirs(motif_occurrence_folder)

# ====================================================================================================================
# Helper functions
# ====================================================================================================================

# Custom function to calculate log odds
def calculate_log_odds(pos_matches, neg_matches, counts):
    # Define the contingency table
    contingency_table = [[pos_matches, counts - pos_matches], [neg_matches, counts - neg_matches]]

    # Perform Fisher's Exact Test
    odds_ratio, p_value = stats.fisher_exact(contingency_table)
    return np.log2(odds_ratio), p_value

# ====================================================================================================================
# Main code
# ====================================================================================================================

def main():
    # Load motif matches
    starr_df = pd.read_csv(motif_matches_pos_path, sep='\t')
    starr_neg_df = pd.read_csv(motif_matches_neg_path, sep='\t')

    # Drop unnecessary columns
    starr_df = starr_df.drop(columns=['strand', 'start', 'end', 'p_value', 'matched_seq'])
    starr_neg_df = starr_neg_df.drop(columns=['strand', 'start', 'end', 'p_value', 'matched_seq'])

    # Count number of unique sequences in peaks
    counts = starr_df['sequence_id'].nunique()

    # Keep only the highest scoring match per sequence
    idx = starr_df.groupby(['sequence_id', 'motif_id'])['score'].idxmax()
    starr_df = starr_df.loc[idx].reset_index(drop=True)

    idx = starr_neg_df.groupby(['sequence_id', 'motif_id'])['score'].idxmax()
    starr_neg_df = starr_neg_df.loc[idx].reset_index(drop=True)

    # For each motif, count the number of sequences with a match
    starr_df = starr_df.groupby('motif_id').size().reset_index(name='pos_matches')
    starr_neg_df = starr_neg_df.groupby('motif_id').size().reset_index(name='neg_matches')

    # Merge into one dataframe
    starr_merged_df = pd.merge(starr_df, starr_neg_df, on='motif_id', how='outer').fillna(0)
    starr_merged_df = starr_merged_df.reset_index(drop=True)

    starr_merged_df[['log_odds', 'p_value']] = starr_merged_df.apply(lambda row: calculate_log_odds(row['pos_matches'], row['neg_matches'], counts), axis=1, result_type='expand')

    # Apply FDR correction and update dataframe
    _, p_values_corrected, _, _ = multipletests(starr_merged_df['p_value'], alpha=0.05, method='fdr_bh')
    starr_merged_df['FDR_p_value'] = p_values_corrected

    starr_merged_df.to_csv(f'{motif_occurrence_folder}/{output_name}', sep='\t', index=False)

if __name__ == "__main__":
    main()