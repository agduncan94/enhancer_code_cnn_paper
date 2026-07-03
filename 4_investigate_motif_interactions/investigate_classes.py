# ####################################################################################################################
# investigate_classes.py
#
# Investigate the classes of interactions learned by the model
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

motif_class_file = sys.argv[1] # output/data/motif_interaction_summary_table_3_types.tsv
output_folder = sys.argv[2]

# Make output folder if it doesn't exist
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Set default to constrained layout for all plots
plt.rcParams['figure.constrained_layout.use'] = True

# ====================================================================================================================
# Main analysis
# ====================================================================================================================

# Read in the motif class summary table
motif_class_df = pd.read_csv(motif_class_file, sep='\t')

# Add id column which is motif_a_id + '_' + motif_b_id
motif_class_df['id'] = motif_class_df['motif_a_id'] + '_' + motif_class_df['motif_b_id']

# Add orientaion_id column which is motif_a_orientation + '_' + motif_b_orientation
motif_class_df['orientation_id'] = motif_class_df['motif_a_orientation'].astype(str) + '_' + motif_class_df['motif_b_orientation'].astype(str)

motif_class_pivot = motif_class_df.pivot(index='id', columns='orientation_id', values=['Interaction_Type', 'Directionality'])

motif_class_pivot.columns = [f'{col}_{suffix}' for col, suffix in motif_class_pivot.columns]

motif_class_pivot = motif_class_pivot.reset_index()

print(motif_class_pivot.head())

# Plot the proportion of motif pairs with 1, 2, 3, or 4 unique interaction types across the 4 orientations
motif_class_pivot['num_unique_interaction_types'] = motif_class_pivot[[col for col in motif_class_pivot.columns if 'Interaction_Type' in col]].nunique(axis=1)
interaction_type_counts = motif_class_pivot['num_unique_interaction_types'].value_counts().sort_index()
interaction_type_proportions = interaction_type_counts / interaction_type_counts.sum()
plt.figure(figsize=(5,4))
sns.barplot(x=interaction_type_proportions.index, y=interaction_type_proportions.values)
plt.xlabel('Number of Unique Interaction\nTypes Across Orientations')
plt.ylabel('Proportion of Motif Pairs')
plt.savefig(os.path.join(output_folder, 'proportion_unique_interaction_types.png'))
plt.close()

print(interaction_type_proportions)

# Create a map of interaction type combinations to 0
interaction_type_combinations_map = {}
for interaction_type_1 in motif_class_df['Interaction_Type'].unique():
    for interaction_type_2 in motif_class_df['Interaction_Type'].unique():
        if interaction_type_1 != interaction_type_2:
            interaction_type_combinations_map[(interaction_type_1, interaction_type_2)] = 0

print(interaction_type_combinations_map)

# Count the number of times each interaction type appears with another type across the 4 orientations for each motif pair
interaction_type_combinations = []
for _, row in tqdm(motif_class_pivot.iterrows(), total=motif_class_pivot.shape[0]):
    interaction_types = row[[col for col in motif_class_pivot.columns if 'Interaction_Type' in col]].dropna().values
    unique_interaction_types = np.unique(interaction_types)

    # For each unique interaction type, count what other interaction types it appears with across the 4 orientations
    for interaction_type in unique_interaction_types:
        other_interaction_types = unique_interaction_types[unique_interaction_types != interaction_type]
        for other_interaction_type in other_interaction_types:
            if (interaction_type, other_interaction_type) in interaction_type_combinations_map:
                interaction_type_combinations_map[(interaction_type, other_interaction_type)] += 1
            elif (other_interaction_type, interaction_type) in interaction_type_combinations_map:
                interaction_type_combinations_map[(other_interaction_type, interaction_type)] += 1

    for i in range(len(interaction_types)):
        for j in range(i+1, len(interaction_types)):
            interaction_type_combinations.append((interaction_types[i], interaction_types[j]))

# Create a dataframe of the interaction type combinations and their counts
interaction_type_combinations_df = pd.DataFrame(list(interaction_type_combinations_map.items()), columns=['Interaction_Type_Combination', 'Count'])
interaction_type_combinations_df[['Interaction_Type_1', 'Interaction_Type_2']] = pd.DataFrame(interaction_type_combinations_df['Interaction_Type_Combination'].tolist(), index=interaction_type_combinations_df.index)
interaction_type_combinations_df = interaction_type_combinations_df.drop(columns=['Interaction_Type_Combination'])
interaction_type_combinations_df = interaction_type_combinations_df[['Interaction_Type_1', 'Interaction_Type_2', 'Count']]
print(interaction_type_combinations_df)

# Create a heatmap of the interaction type combinations and their counts
interaction_type_combinations_pivot = interaction_type_combinations_df.pivot(index='Interaction_Type_1', columns='Interaction_Type_2', values='Count').fillna(0)
plt.figure(figsize=(8,6))
sns.heatmap(interaction_type_combinations_pivot, annot=True, fmt='g', cmap='Blues')
plt.xlabel('Interaction Type 2')
plt.ylabel('Interaction Type 1')
plt.title('Count of Co-occurrence of Interaction Types\nAcross Orientations for Each Motif Pair')
plt.show()

# interaction_type_combinations_df = pd.DataFrame(interaction_type_combinations, columns=['Interaction_Type_1', 'Interaction_Type_2'])
# interaction_type_combinations_counts = interaction_type_combinations_df.value_counts().reset_index(name='count')
# print(interaction_type_combinations_counts)

# # Plot as a heatmap
# interaction_type_combinations_pivot = interaction_type_combinations_counts.pivot(index='Interaction_Type_1', columns='Interaction_Type_2', values='count').fillna(0)
# plt.figure(figsize=(8,6))
# sns.heatmap(interaction_type_combinations_pivot, annot=True, fmt='g', cmap='Blues')
# plt.xlabel('Interaction Type 2')
# plt.ylabel('Interaction Type 1')
# plt.title('Count of Co-occurrence of Interaction Types\nAcross Orientations for Each Motif Pair')
# plt.show()