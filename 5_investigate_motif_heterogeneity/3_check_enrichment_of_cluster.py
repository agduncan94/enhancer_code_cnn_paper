# ####################################################################################################################
# check_enrichment_of_cluster.py
#
# Do Fisher's exact test to check for enrichment of motifs in the cluster of interest compared to the other clusters.
# ####################################################################################################################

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

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

cluster_list = sys.argv[1]
cluster_name = sys.argv[2]
starr_seq_bed_file = sys.argv[3]
tf_bed_file = sys.argv[4]
output_folder = sys.argv[5]

# Make sure the output folder exists
if not os.path.exists(output_folder):
    os.makedirs(output_folder)


# ====================================================================================================================
# Main code
# ====================================================================================================================

# Load the bed file
starr_bed = pybedtools.BedTool(starr_seq_bed_file)

total_sequences = len(starr_bed)
print(f"Total number of sequences in the STARR-seq dataset: {total_sequences}")

# Filter bed file where name not in cluster list
cluster_list = pd.read_csv(cluster_list, header=None)[0].tolist()
starr_bed_cluster = starr_bed.filter(lambda x: x.name in cluster_list).saveas()

filtered_sequences = len(starr_bed_cluster)
print(f"Number of sequences in the cluster of interest: {filtered_sequences}")

# Load the tf bed file
tf_bed = pybedtools.BedTool(tf_bed_file)

# Find overlaps between the cluster of interest and the TF binding sites
overlaps_cluster = starr_bed_cluster.intersect(tf_bed, u=True)
overlap_cluster_ids = set([feature.name for feature in overlaps_cluster])
num_overlap_cluster = len(overlap_cluster_ids)
print(f"Number of sequences in the cluster of interest that overlap with TF binding sites: {num_overlap_cluster}")

# Do Fishers exact test
from scipy.stats import fisher_exact
# Create contingency table
#            | Overlap with TF | No overlap with TF |
# Cluster     | num_overlap_cluster | filtered_sequences - num_overlap_cluster |
# Other       | num_overlap_other   | total_sequences - filtered_sequences - num_overlap_other |

num_overlap_other = len(set([feature.name for feature in starr_bed.intersect(tf_bed, u=True)]) - overlap_cluster_ids)
contingency_table = [[num_overlap_cluster, filtered_sequences - num_overlap_cluster],
                     [num_overlap_other, total_sequences - filtered_sequences - num_overlap_other]]
oddsratio, p_value = fisher_exact(contingency_table)

# Print contingency table pretty
print("Contingency Table:")
print(f"                 | Overlap with TF | No overlap with TF")
print(f"Cluster          | {num_overlap_cluster}               | {filtered_sequences - num_overlap_cluster}")
print(f"Other            | {num_overlap_other}               | {total_sequences - filtered_sequences - num_overlap_other}")

print(f"Fisher's exact test p-value: {p_value}")
print(f"Fisher's exact test odds ratio: {oddsratio}")