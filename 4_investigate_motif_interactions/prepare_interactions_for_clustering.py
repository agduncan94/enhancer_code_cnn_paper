# #########################################################################################################################
# 2_cluster_interactions.py
#
# Clusters motif interactions based on cooperativity profiles using K-means clustering.
# #########################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
import time
import math
import os
import sys

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

#cooperativity_file = "../output/motif_interaction_real_cooperativity.tsv"
cooperativity_file = sys.argv[1]
summary_file = sys.argv[2]
output_dir = sys.argv[3]

if not os.path.exists(output_dir):
	os.makedirs(output_dir)

# Set seed
np.random.seed(42)

plt.rcParams.update({'font.size': 14})
plt.rcParams['figure.constrained_layout.use'] = True

# ====================================================================================================================
# Main code
# ====================================================================================================================

# Read TSV file
data = pd.read_csv(cooperativity_file, sep='\t')

# Get all columns that end in bp
cooperativity_cols = [col for col in data.columns if col.endswith('bp')]

# Read summary file
summary_data = pd.read_csv(summary_file, sep='\t')

# Merge by motif_a_id	motif_b_id	motif_a_name	motif_b_name	motif_a_orientation	motif_b_orientation
data = pd.merge(data, summary_data, on=['motif_a_id', 'motif_b_id', 'motif_a_name', 'motif_b_name', 'motif_a_orientation', 'motif_b_orientation'], how='left')

# Filter to only non_additive interactions
data = data[data['Interaction_Type'] == 'Distance-Dependent']

X = data[cooperativity_cols].values

# Log2 transform
x_log = np.log2(X)

# Save a log2 transformed version of the data for later use
log2_data = data.copy()
log2_data[cooperativity_cols] = x_log

# Add id column
log2_data['id'] = log2_data['motif_a_id'].astype(str) + '_' + log2_data['motif_b_id'].astype(str) + '_' + log2_data['motif_a_name'].astype(str) + '_' + log2_data['motif_b_name'].astype(str) + '_' + log2_data['motif_a_orientation'].astype(str) + '_' + log2_data['motif_b_orientation'].astype(str)
# Drop columns except id and cooperativity_cols
log2_data = log2_data[['id'] + cooperativity_cols]

#log2_data.to_csv(os.path.join(output_dir, "motif_interactions_log2_distance_dependent_and_independent.tsv"), sep='\t', index=False)

# Group summary file by motif_a_id and motif_b_id, count the number of additive, distance-dependent, and independent interactions for each pair
summary_grouped = summary_data.groupby(['motif_a_id', 'motif_b_id']).agg({'Interaction_Type': lambda x: x.value_counts().to_dict()}).reset_index()
summary_grouped['num_additive'] = summary_grouped['Interaction_Type'].apply(lambda x: x.get('Additive', 0))
summary_grouped['num_distance_dependent'] = summary_grouped['Interaction_Type'].apply(lambda x: x.get('Distance-Dependent', 0))
summary_grouped['num_independent'] = summary_grouped['Interaction_Type'].apply(lambda x: x.get('Distance-Independent', 0))
summary_grouped = summary_grouped.drop(columns=['Interaction_Type'])

# create a class column in the form additive_count-distance_dependent_count-independent_count
summary_grouped['class'] = summary_grouped['num_additive'].astype(str) + '-' + summary_grouped['num_distance_dependent'].astype(str) + '-' + summary_grouped['num_independent'].astype(str)

# Plot the proportions of each class as a bar plot
class_counts = summary_grouped['class'].value_counts().reset_index()
class_counts.columns = ['class', 'count']
class_counts['proportion'] = class_counts['count'] / class_counts['count'].sum()
plt.figure(figsize=(6,4))
sns.barplot(data=class_counts, x='class', y='proportion')
plt.xticks(rotation=90)
plt.xlabel('Interaction Class\n(Additive-Distance dependent-Distance independent)')
plt.ylabel('Proportion')
plt.title('Transcription factor pairs')
plt.savefig(os.path.join(output_dir, "interaction_class_proportions.svg"), format="svg", dpi=300)
plt.close()

# Plot counts of each class as a bar plot
plt.figure(figsize=(6,4))
sns.barplot(data=class_counts, x='class', y='count')
plt.xticks(rotation=90)
plt.xlabel('Interaction Class\n(Additive-Distance dependent-Distance independent)')
plt.ylabel('Count')
plt.title('Transcription factor pairs')
plt.savefig(os.path.join(output_dir, "interaction_class_counts.svg"), format="svg", dpi=300)
plt.close()

# Add class column to original summary_data
summary_data = pd.merge(summary_data, summary_grouped[['motif_a_id', 'motif_b_id', 'class']], on=['motif_a_id', 'motif_b_id'], how='left')

# Save interactions for class 3-1-0
class_3_1_0 = summary_data[summary_data['class'] == '3-1-0']
class_3_1_0.to_csv(os.path.join(output_dir, "motif_interactions_class_3-1-0.tsv"), sep='\t', index=False)