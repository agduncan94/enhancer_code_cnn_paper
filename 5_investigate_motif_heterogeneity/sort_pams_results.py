# #########################################################################################################################
# sort_pams_results.py
#
# Sorts the PAMS results by the order in the clustered perturbation file.
# #########################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import numpy as np
import pandas as pd
import os
from tqdm import tqdm
import sys
from Bio import motifs
from Bio.Seq import Seq
from Bio import SeqIO
import random

# ===================================================================================================================
# Global settings and parameters
# ===================================================================================================================

# Model and data paths
clustered_permutation_file = sys.argv[1]
pams_file = sys.argv[2]
output_folder = sys.argv[3]

# Make sure the output folder exists
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# ====================================================================================================================
# Main code
# ====================================================================================================================

# Read PAMS tsv
pams_df = pd.read_csv(pams_file, sep="\t")

# Set first column name to sequence_id
pams_df.rename(columns={pams_df.columns[0]: "sequence_id"}, inplace=True)

# Replace .fa.aln in sequence_id column
pams_df["sequence_id"] = pams_df["sequence_id"].str.replace(".fa.aln", "", regex=False)

# Read clustered perturbation file
clustered_perturbation_df = pd.read_csv(clustered_permutation_file, sep="\t")
clustered_perturbation_df = clustered_perturbation_df.drop(index=[0,1]) # Drop the first two rows which are not data

# Reorder the PAMS dataframe to match the order of the clustered perturbation file
pams_df["sequence_id"] = pams_df["sequence_id"].astype(str)
clustered_perturbation_df["sequence_id"] = clustered_perturbation_df["sequence_id"].astype(str)
pams_df = pams_df.set_index("sequence_id").loc[clustered_perturbation_df["sequence_id"]].reset_index()

# Change underscore in PAMS column names to dash
pams_df.columns = [col.replace("_", "-") for col in pams_df.columns]

# Update sequence-id to sequence_id
pams_df.rename(columns={"sequence-id": "sequence_id"}, inplace=True)

# Print clustered_perturbation_df column names
ordered_columns = [col for col in clustered_perturbation_df.columns if col not in ["sequence_id", 'GID', 'NAME', 'GWEIGHT']]

# Sort the PAMS columns in the same order as the clustered perturbation file
pams_df = pams_df[["sequence_id"] + [col for col in ordered_columns]]

# Save the sorted PAMS results
output_file = os.path.join(output_folder, "sorted_pams_results_col_and_row.tsv")
pams_df.to_csv(output_file, index=False, sep="\t")