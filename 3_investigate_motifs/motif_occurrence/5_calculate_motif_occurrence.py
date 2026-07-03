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

output_folder = sys.argv[1]  # e.g., "./output/3_investigate_motifs/1_identify_important_motifs/"
motif_matches_pos_path = sys.argv[2]  # e.g., "../input/motif_scan/relative/starr.seq.mesc.2il.mm10.motif_matches.txt"
motif_matches_neg_path = sys.argv[3]  # e.g., "../input/motif_scan/relative/negative.2il.mm10.motif_matches.txt"
condition = sys.argv[4]  # e.g., "2il" or "sl"

if condition == "2il":
    counts = 12009
elif condition == "sl":
    counts = 7216
cutoff = 0.9

# Make output folder if it does not exist
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# ====================================================================================================================
# Helper functions
# ====================================================================================================================

# Custom function to calculate log odds
def calculate_log_odds(pos_matches, neg_matches):
    # Define the contingency table
    contingency_table = [[pos_matches, counts - pos_matches], [neg_matches, counts - neg_matches]]

    # Perform Fisher's Exact Test
    odds_ratio, p_value = stats.fisher_exact(contingency_table)
    return np.log2(odds_ratio), p_value

# ====================================================================================================================
# Main code
# ====================================================================================================================

# Load motif matches
starr_df = pd.read_csv(motif_matches_pos_path, names=['name', 'id', 'pos', 'strand', 'rel_score', 'abs_score'])
starr_neg_df = pd.read_csv(motif_matches_neg_path, names=['name', 'id', 'pos', 'strand', 'rel_score', 'abs_score'])

# Remove low scoring matches
starr_df = starr_df[starr_df['rel_score'] > cutoff]
starr_neg_df = starr_neg_df[starr_neg_df['rel_score'] > cutoff]

# Keep only the highest scoring match per sequence
idx = starr_df.groupby(['name', 'id'])['abs_score'].idxmax()
starr_df = starr_df.loc[idx].reset_index(drop=True)

idx = starr_neg_df.groupby(['name', 'id'])['abs_score'].idxmax()
starr_neg_df = starr_neg_df.loc[idx].reset_index(drop=True)

# For each motif, count the number of sequences with a match
starr_df = starr_df.groupby('id').size().reset_index(name='pos_matches')
starr_neg_df = starr_neg_df.groupby('id').size().reset_index(name='neg_matches')

# Merge into one dataframe
starr_merged_df = pd.merge(starr_df, starr_neg_df, on='id', how='inner')
starr_merged_df = starr_merged_df.reset_index(drop=True)

starr_merged_df[['log_odds', 'p_value']] = starr_merged_df.apply(lambda row: calculate_log_odds(row['pos_matches'], row['neg_matches']), axis=1, result_type='expand')

# Apply FDR correction and update dataframe
_, p_values_corrected, _, _ = multipletests(starr_merged_df['p_value'], alpha=0.05, method='fdr_bh')
starr_merged_df['FDR_p_value'] = p_values_corrected

starr_merged_df.to_csv(f'{output_folder}/starr_merged_{condition}_df.tsv', sep='\t', index=False)