# #########################################################################################################################
# 2_get_overlap_with_tfs.py
#
# Determines overlap between ChIP-seq peaks and STARR-seq peaks.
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
import pybedtools

# ===================================================================================================================
# Global settings and parameters
# ===================================================================================================================

# Model and data paths
bed_file_path = sys.argv[1]
chip_folder = sys.argv[2]
clustered_perturbation_file = sys.argv[3]
output_folder = sys.argv[4]

# Make sure the output folder exists
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# ====================================================================================================================
# Main code
# ====================================================================================================================

# Load the bed file
starr_bed = pybedtools.BedTool(bed_file_path)

# Get list of ChIP-seq files
chip_files = [f for f in os.listdir(chip_folder) if f.endswith(".bed")]

# Create a table of sequence ids by ChIP-seq file, indicating whether there is an overlap
overlap_table = pd.DataFrame()
for chip_file in tqdm(chip_files, desc="Processing ChIP-seq files"):
    chip_bed = pybedtools.BedTool(os.path.join(chip_folder, chip_file))
    
    # Find overlaps
    overlaps = starr_bed.intersect(chip_bed, u=True)
    
    # Get sequence ids with overlaps
    overlap_ids = set([feature.name for feature in overlaps])
    
    # Create a column for this ChIP-seq file
    #col_name = chip_file.split(".")[0].split("_")[0]
    #col_name = chip_file
    col_name = chip_file.split(".")[0]
    # print column names of starr_bed to dataframe
    starr_bed_df = starr_bed.to_dataframe()

    overlap_table[col_name] = starr_bed.to_dataframe()['name'].apply(lambda x: 1 if x in overlap_ids else 0)

# Add sequence ids as a column
overlap_table.insert(0, 'sequence_id', starr_bed.to_dataframe()['name'])

# Load the clustered perturbation file
clustered_perturbation_df = pd.read_csv(clustered_perturbation_file, sep="\t")
clustered_perturbation_df = clustered_perturbation_df.drop(index=[0,1]) # Drop the first two rows which are not data

# Put the overlap table into the same order as the clustered perturbation file based on sequence_id
overlap_table = overlap_table.set_index('sequence_id').loc[clustered_perturbation_df['sequence_id']].reset_index() 

print(clustered_perturbation_df['sequence_id'].head())
print(overlap_table['sequence_id'].head())

# Save the overlap table
output_file = os.path.join(output_folder, "starr_chipseq_overlap_table_chip_atlas_filtered.tsv")
overlap_table.to_csv(output_file, index=False, sep="\t")
