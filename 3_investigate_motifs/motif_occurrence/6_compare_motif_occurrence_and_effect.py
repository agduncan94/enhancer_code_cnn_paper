# ####################################################################################################################
# 6_compare_motif_occurrence_and_effect.py
#
# Compare motif occurrence log odds with motif effect sizes from STARR-seq data
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import numpy as np
import pandas as pd
import scipy.stats as stats
import statistics
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import sys
import os
from adjustText import adjust_text

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

starr_2il_path = sys.argv[1]  # e.g., "./starr_2il_merged_df.tsv"
starr_sl_path = sys.argv[2]  # e.g., "./starr_sl_merged_df.tsv"
motif_effect_size_path = sys.argv[3]  # e.g., "./motif_effect_size.tsv"
output_folder = sys.argv[4]  # e.g., "./output/3_investigate_motifs/6_compare_motif_occurrence_and_effect/"

# Constants
motif_name_to_id_path = 'inputs/motifs/jaspar.2022.core.vertebrate.motif_name_to_id.txt'

# Make output folder if it does not exist
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Update font size by 1.25x
plt.rcParams.update({'font.size': 15})
plt.rcParams['figure.constrained_layout.use'] = True

# ==============================================================================================================================================
# 2iL STARR-seq analysis
# ==============================================================================================================================================

# Read log odds dataframe
starr_2il_df = pd.read_csv(starr_2il_path, sep='\t')

# Load motif names
motif_names_and_ids = pd.read_csv(motif_name_to_id_path, sep='\t')

# Merge data frames
starr_2il_df = pd.merge(starr_2il_df, motif_names_and_ids, on='id', how='inner')

# Calculate -log10(p_value)
starr_2il_df['neg_log10_p_value'] = -np.log10(starr_2il_df['FDR_p_value'] + 1e-300)

# Define colors based on FDR-corrected p-value
def get_color(row):
    if row['FDR_p_value'] < 0.05:
        return 'red' if row['log_odds'] > 0 else 'blue'
    else:
        return 'grey'

starr_2il_df['color'] = starr_2il_df.apply(get_color, axis=1)

# Create the volcano plot
plt.figure(figsize=(6, 6))
sns.scatterplot(data=starr_2il_df, x='log_odds', y='neg_log10_p_value', hue='color', palette=['blue', 'grey', 'red'], legend=False, s=5)

# Add a horizontal line for significance threshold
plt.axhline(y=-np.log10(0.05), color='r', linestyle='--')

# Add plot labels and title
plt.xlabel('Log Odds')
plt.ylabel('-Log10(FDR-corrected p-value)')
plt.title('STARR-seq 2iL Motif Analysis')

# Add text annotations for points based on the 'id' column
texts = []
for i, row in starr_2il_df.iterrows():
    if row['FDR_p_value'] < 0.05 and abs(row['log_odds']) > 2:  # Label only significant points
        texts.append(plt.annotate(row['id'], (row['log_odds'], row['neg_log10_p_value']), fontsize=12, ha='right'))

adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black'))

# Save the figure to a PNG file
plt.savefig(f'{output_folder}/starr_seq_2il_log_odds_volcano.png')
plt.savefig(f'{output_folder}/starr_seq_2il_log_odds_volcano.svg', format='svg', dpi=300)

# ==============================================================================================================================================
# SL STARR-seq analysis
# ==============================================================================================================================================

# Read log odds dataframe
starr_sl_df = pd.read_csv(starr_sl_path, sep='\t')

# Load motif names
motif_names_and_ids = pd.read_csv(motif_name_to_id_path, sep='\t')

# Merge data frames
starr_sl_df = pd.merge(starr_sl_df, motif_names_and_ids, on='id', how='inner')

# Calculate -log10(p_value)
starr_sl_df['neg_log10_p_value'] = -np.log10(starr_sl_df['FDR_p_value'] + 1e-300)

# Define colors based on FDR-corrected p-value
def get_color(row):
    if row['FDR_p_value'] < 0.05:
        return 'red' if row['log_odds'] > 0 else 'blue'
    else:
        return 'grey'

starr_sl_df['color'] = starr_sl_df.apply(get_color, axis=1)

# Create the volcano plot
plt.figure(figsize=(6, 6))
sns.scatterplot(data=starr_sl_df, x='log_odds', y='neg_log10_p_value', hue='color', palette=['blue', 'grey', 'red'], legend=False, s=5)

# Add a horizontal line for significance threshold
plt.axhline(y=-np.log10(0.05), color='r', linestyle='--')

# Add plot labels and title
plt.xlabel('Log Odds')
plt.ylabel('-Log10(FDR-corrected p-value)')
plt.title('STARR-seq SL Motif Analysis')

# Add text annotations for points based on the 'id' column
texts = []
for i, row in starr_sl_df.iterrows():
    if row['FDR_p_value'] < 0.05 and abs(row['log_odds']) > 2:  # Label only significant points
        texts.append(plt.annotate(row['id'], (row['log_odds'], row['neg_log10_p_value']), fontsize=12, ha='right'))

adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black'))

# Save the figure to a PNG file
plt.savefig(f'{output_folder}/starr_seq_sl_log_odds_volcano.png')
plt.savefig(f'{output_folder}/starr_seq_sl_log_odds_volcano.svg', format='svg', dpi=300)

# ==============================================================================================================================================
# Compare log odds between 2iL and SL STARR-seq
# ==============================================================================================================================================

# Merge into one dataframe
starr_seq_df = pd.merge(starr_2il_df, starr_sl_df, on='name', how='inner')
print(starr_seq_df.head())

# Plot log odds
plt.clf()
plt.scatter(starr_seq_df['log_odds_x'], starr_seq_df['log_odds_y'], s=5)
plt.axhline(0, color='darkgray', linestyle='--')
plt.axvline(0, color='darkgray', linestyle='--')
plt.title('2iL Log Odds vs. SL Log Odds')
plt.xlabel('2iL Log Odds')
plt.ylabel('SL Log Odds')

# Add text annotations for points based on the 'name' column
texts = []
for i, row in starr_seq_df.iterrows():
    if abs(row['log_odds_x']) > 2 or abs(row['log_odds_y']) > 2:  # Label only significant points
        texts.append(plt.annotate(row['name'], (row['log_odds_x'], row['log_odds_y']), fontsize=12, ha='right'))

adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black'))

plt.savefig(f'{output_folder}/starr_seq_log_odds_2il_and_sl.png')
plt.savefig(f'{output_folder}/starr_seq_log_odds_2il_and_sl.svg', format='svg', dpi=300)

# ==============================================================================================================================================
# Compare log odds with effect size 2iL STARR-seq
# ==============================================================================================================================================

# Read effect size dataframe
starr_seq_effect_df = pd.read_csv(motif_effect_size_path, sep='\t')
#starr_seq_effect_df = pd.read_csv('jaspar.2022.vert.nr.tfbs.effect.size.tsv', sep='\t')
starr_seq_effect_df.rename(columns={'motif_id': 'id'}, inplace=True)
          
starr_seq_2il_combined_df = pd.merge(starr_2il_df, starr_seq_effect_df, on='id', how='inner')
print(starr_seq_2il_combined_df.head())

# Map group names to colors
group_colors = {'Neutral': 'tab:grey', 'Activator': 'tab:red', 'Repressor': 'tab:cyan'}
colors_2il = starr_seq_2il_combined_df['type_2il'].map(group_colors)

# Plot log odds vs effect size
plt.clf()
plt.scatter(starr_seq_2il_combined_df['log_odds'], starr_seq_2il_combined_df['motif_cd_2il'], c=colors_2il, s=20, edgecolors="black")
plt.axhline(0, color='darkgray', linestyle='--')
plt.axvline(0, color='darkgray', linestyle='--')
plt.title('STARR-seq 2iL Enhancers')
plt.xlabel('Motif Enrichment\n(Log Odds)')
plt.ylabel('Motif Effect Size (Cohen\'s D)')

# Add text annotations for points based on the 'name' column
texts = []
for i, row in starr_seq_2il_combined_df.iterrows():
    # Label repressors with abs log odds > 2
    if row['type_2il'] == 'Repressor' and abs(row['log_odds']) > 1.5:
        texts.append(plt.annotate(row['name_x'], (row['log_odds'], row['motif_cd_2il']), fontsize=12, ha='right'))
    # Label activators with abs log odds > 2
    if row['type_2il'] == 'Activator' and abs(row['log_odds']) > 1 and row['motif_cd_2il'] > 1:
        texts.append(plt.annotate(row['name_x'], (row['log_odds'], row['motif_cd_2il']), fontsize=12, ha='right'))
    # Label neutrals with abs effect size > 2
    if row['type_2il'] == 'Neutral' and abs(row['log_odds']) > 4:
        texts.append(plt.annotate(row['name_x'], (row['log_odds'], row['motif_cd_2il']), fontsize=12, ha='right'))
    # Label activators with enrichment < 0
    if row['type_2il'] == 'Activator' and row['log_odds'] < 0:
        print(f"Activator with negative log odds: {row['name_x']} (log_odds={row['log_odds']}, effect_size={row['motif_cd_2il']})")
        #texts.append(plt.annotate(row['name_x'], (row['log_odds'], row['motif_cd_2il']), fontsize=12, ha='right'))

adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black'))

plt.savefig(f'{output_folder}/starr_seq_log_odds_vs_effect_size_2il.png')
plt.savefig(f'{output_folder}/starr_seq_log_odds_vs_effect_size_2il.svg', format='svg', dpi=300)

starr_seq_2il_combined_df.to_csv(f'{output_folder}/starr_seq_2il.motif_importance_and_log_odds.tsv', sep='\t', index=False)

# ==============================================================================================================================================
# Compare log odds with effect size SL STARR-seq
# ==============================================================================================================================================

starr_seq_sl_combined_df = pd.merge(starr_sl_df, starr_seq_effect_df, on='id', how='inner')

# Map group names to colors
colors_sl = starr_seq_sl_combined_df['type_sl'].map(group_colors)

# Plot log odds vs effect size
plt.clf()
plt.scatter(starr_seq_sl_combined_df['log_odds'], starr_seq_sl_combined_df['motif_cd_sl'], c=colors_sl, s=20, edgecolors="black")
plt.axhline(0, color='darkgray', linestyle='--')
plt.axvline(0, color='darkgray', linestyle='--')
plt.title('STARR-seq SL Enhancers')
plt.xlabel('Motif Enrichment\n(Log Odds)')
plt.ylabel('Motif Effect Size (Cohen\'s D)')

# Add text annotations for points based on the 'name' column
texts = []
for i, row in starr_seq_sl_combined_df.iterrows():
    if abs(row['log_odds']) > 2 or abs(row['motif_cd_sl']) > 2:  # Label only significant points
        texts.append(plt.annotate(row['name_x'], (row['log_odds'], row['motif_cd_sl']), fontsize=12, ha='right'))

adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black'))

plt.savefig(f'{output_folder}/starr_seq_log_odds_vs_effect_size_sl.png')
plt.savefig(f'{output_folder}/starr_seq_log_odds_vs_effect_size_sl.svg', format='svg', dpi=300)

starr_seq_sl_combined_df.to_csv(f'{output_folder}/starr_seq_sl.motif_importance_and_log_odds.tsv', sep='\t', index=False)

# Count number of activators, repressors, and neutrals for 2il and sl
print("2iL STARR-seq:")
print(starr_seq_2il_combined_df['type_2il'].value_counts())
print("\nSL STARR-seq:")
print(starr_seq_sl_combined_df['type_sl'].value_counts())