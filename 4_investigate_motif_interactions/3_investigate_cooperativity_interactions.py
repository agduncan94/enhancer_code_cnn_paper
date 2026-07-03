# ####################################################################################################################
# 3_investigate_cooperativity_interactions.py
#
# Investigate Pou5f1::Sox2 style interactions
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import sys
import os
import numpy as np
import pandas as pd

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

motif_pair_orientation_list = sys.argv[1]
motif_interactions = sys.argv[2]
motif_summary_table = sys.argv[3]
output_folder = sys.argv[4]

# Make output folder if it doesn't exist
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# ====================================================================================================================
# Main analysis
# ====================================================================================================================

# Read motif pair orientation data
motif_pair_orientation_df = pd.read_csv(motif_pair_orientation_list, sep='\t', header=None, names=['motif_pair'])

# Read motif interactions data
motif_interactions_df = pd.read_csv(motif_interactions, sep='\t')
distance_columns = [col for col in motif_interactions_df.columns if col.endswith('bp')]

# Log2 normalize the distance columns
for col in distance_columns:
    motif_interactions_df[col] = np.log2(motif_interactions_df[col])

# Add motif_pair column to motif_interactions_df 
motif_interactions_df['motif_pair'] = motif_interactions_df['motif_a_id'] + '_' + motif_interactions_df['motif_b_id'] + '_' + motif_interactions_df['motif_a_name'] + '_' + motif_interactions_df['motif_b_name'] + '_' + motif_interactions_df['motif_a_orientation'].astype(str) + '_' + motif_interactions_df['motif_b_orientation'].astype(str)

# Add column that indicates whether the motif pair from motif_pair_orientation_df is present in motif_interactions_df
motif_interactions_df['is_cooperativity'] = motif_interactions_df['motif_pair'].isin(motif_pair_orientation_df['motif_pair'])

# Add column with the sign of the absolute max cooperativity value across distances
motif_interactions_df['signed_abs_max_coop'] = motif_interactions_df[distance_columns].abs().max(axis=1) * np.sign(motif_interactions_df[distance_columns].max(axis=1))

# Drop distance columns
motif_interactions_df = motif_interactions_df.drop(columns=distance_columns)

# Load motif summary table
motif_summary_df = pd.read_csv(motif_summary_table, sep='\t')

# Add motif_pair column to motif_summary_df
motif_summary_df['motif_pair'] = motif_summary_df['motif_a_id'] + '_' + motif_summary_df['motif_b_id'] + '_' + motif_summary_df['motif_a_name'] + '_' + motif_summary_df['motif_b_name'] + '_' + motif_summary_df['motif_a_orientation'].astype(str) + '_' + motif_summary_df['motif_b_orientation'].astype(str)
                                                                                                                                                                                                                                                                              
# Drop other columns from motif_summary_df
motif_summary_df = motif_summary_df[['motif_pair', 'Interaction_Type']]

# Merge motif_interactions_df with motif_summary_df
merged_df = pd.merge(motif_interactions_df, motif_summary_df, on='motif_pair', how='left')

# Add class column by grouping by motif_a_id and motif_b_id and making a value additive_distance-dependent_distance-independent based on the Interaction_Type column
# For example, 3_1_0 means three additive interactions and one distance-dependent interaction and zero distance-independent interactions
interaction_type_counts = merged_df.groupby(['motif_a_id', 'motif_b_id'])['Interaction_Type'].value_counts().unstack(fill_value=0).reset_index().assign(Class=lambda x: x['Additive'].astype(str) + '_' + x['Distance-Dependent'].astype(str) + '_' + x['Distance-Independent'].astype(str))

# Add class column to merged_df by merging with interaction_type_counts
merged_df = pd.merge(merged_df, interaction_type_counts[['motif_a_id', 'motif_b_id', 'Class']], on=['motif_a_id', 'motif_b_id'], how='left')

# Filter where class is 3_1_0 and sort by descending signed_abs_max_coop
filtered_df = merged_df[merged_df['Class'] == '3_1_0'].sort_values(by='signed_abs_max_coop', ascending=False)

# Filter where is_cooperativity is True
cooperativity_df = filtered_df[filtered_df['is_cooperativity']]

print(cooperativity_df.head())

# Print length
print(f'Number of cooperativity interactions: {len(cooperativity_df)}')

# Remove orientations from motif_pair in merged_df and cooperativity_df
merged_df['motif_pair'] = merged_df['motif_pair'].apply(lambda x: '_'.join(x.split('_')[:-2]))
cooperativity_df['motif_pair'] = cooperativity_df['motif_pair'].apply(lambda x: '_'.join(x.split('_')[:-2]))

# Filter motif_interactions_df for rows where motif_pair is in cooperativity_df
cooperativity_motif_interactions_df = merged_df[merged_df['motif_pair'].isin(cooperativity_df['motif_pair'])]

print(cooperativity_motif_interactions_df.head())
print(f'Number of motif interactions for cooperativity interactions: {len(cooperativity_motif_interactions_df)}')

# Drop columns motif_pair and is_cooperativity from cooperativity_motif_interactions_df
cooperativity_motif_interactions_df = cooperativity_motif_interactions_df.drop(columns=['motif_pair', 'signed_abs_max_coop', 'Class'])

print(cooperativity_motif_interactions_df.head())

# Remove any rows where motif_a_name or motif_b_name have ::
cooperativity_motif_interactions_df = cooperativity_motif_interactions_df[~cooperativity_motif_interactions_df['motif_a_name'].str.contains('::')]
cooperativity_motif_interactions_df = cooperativity_motif_interactions_df[~cooperativity_motif_interactions_df['motif_b_name'].str.contains('::')]

# Print all unique values of motif_a_name and motif_b_name in cooperativity_motif_interactions_df
unique_names = list(cooperativity_motif_interactions_df['motif_a_name'].unique()) + list(cooperativity_motif_interactions_df['motif_b_name'].unique())
unique_names = np.unique(unique_names)

# Write to tsv
with open(os.path.join(output_folder, 'cooperativity_motif_names.tsv'), 'w') as f:
    f.write('motif_name\n')
    for name in unique_names:
        f.write(name + '\n')

tf_name_to_uniprot_id = pd.read_csv('tf_names_to_uniprot_id.tsv', sep='\t')

# Create mapping from column From to Entry
tf_name_to_uniprot_id_dict = dict(zip(tf_name_to_uniprot_id['From'], tf_name_to_uniprot_id['Entry']))

# Add column to cooperativity_motif_interactions_df with the uniprot id for motif_a_name and motif_b_name using the mapping
cooperativity_motif_interactions_df['motif_a_uniprot_id'] = cooperativity_motif_interactions_df['motif_a_name'].map(tf_name_to_uniprot_id_dict)
cooperativity_motif_interactions_df['motif_b_uniprot_id'] = cooperativity_motif_interactions_df['motif_b_name'].map(tf_name_to_uniprot_id_dict)

# Save to file
cooperativity_motif_interactions_df.to_csv(os.path.join(output_folder, 'cooperativity_motif_interactions.tsv'), sep='\t', index=False)
